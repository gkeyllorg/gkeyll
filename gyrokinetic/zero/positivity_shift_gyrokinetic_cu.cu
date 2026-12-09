/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_basis_ser_3x_p1_inv_wht_priv.h>
#include <gkyl_positivity_shift_gyrokinetic.h>
#include <gkyl_positivity_shift_gyrokinetic_1x2v_priv.h>
#include <gkyl_positivity_shift_gyrokinetic_priv.h>
#include <gkyl_array_ops.h>
#include <float.h>
}

// CUDA kernel to set device pointers to kernels.
__global__ static void
gkyl_pos_shift_gk_set_cu_ker_ptrs(
  struct gkyl_positivity_shift_gyrokinetic_kernels *kernels, struct gkyl_basis cbasis,
  struct gkyl_basis pbasis, enum gkyl_positivity_shift_type stype
)
{
  int cdim = cbasis.ndim, pdim = pbasis.ndim;
  enum gkyl_basis_type cbasis_type = cbasis.b_type, pbasis_type = pbasis.b_type;
  int poly_order = pbasis.poly_order;

  switch (pbasis_type) {
    case GKYL_BASIS_MODAL_GKHYBRID:
    case GKYL_BASIS_MODAL_SERENDIPITY:
      kernels->is_m0_positive =
        pos_shift_gk_kern_list_m0_pos_check_ser[cdim - 1].kernels[poly_order - 1];
      kernels->shift = stype == GKYL_POSITIVITY_SHIFT_TYPE_SHIFT_ONLY ?
                         pos_shift_gk_kern_list_shift_ser[pdim - 2].kernels[poly_order - 1] :
                         pos_shift_gk_kern_list_MRSlimiter_ser[pdim - 2].kernels[poly_order - 1];
      kernels->m0 = pos_shift_gk_kern_list_m0_ser[pdim - 2].kernels[poly_order - 1];
      kernels->conf_phase_mul_op =
        choose_mul_conf_phase_kern(pbasis_type, cdim, pdim - cdim, poly_order);
      break;
    default:
      assert(false);
      break;
  }

  switch (cbasis_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      kernels->conf_inv_op = choose_ser_inv_kern(cdim, poly_order);
      kernels->conf_mul_op = choose_ser_mul_kern(cdim, poly_order);
      break;
    default:
      assert(false);
      break;
  }
};

void
pos_shift_gk_choose_shift_kernel_cu(
  struct gkyl_positivity_shift_gyrokinetic_kernels *kernels, struct gkyl_basis cbasis,
  struct gkyl_basis pbasis, enum gkyl_positivity_shift_type stype
)
{
  gkyl_pos_shift_gk_set_cu_ker_ptrs<<<1, 1>>>(kernels, cbasis, pbasis, stype);
}

// Function borrowed from array_reduce_cu.cu.
__device__ static __forceinline__ double
pos_shift_atomicMax_double(double *address, double val)
{
  unsigned long long int ret = __double_as_longlong(*address);
  while (val > __longlong_as_double(ret)) {
    unsigned long long int old = ret;
    if ((ret = atomicCAS((unsigned long long int *)address, old, __double_as_longlong(val))) ==
        old) {
      break;
    }
  }
  return __longlong_as_double(ret);
}

__global__ void
gkyl_positivity_shift_gyrokinetic_advance_int_array_clear_cu_ker(struct gkyl_array *out, int val)
{
  int *out_d = (int *)out->data;
  unsigned long start_id = threadIdx.x + blockIdx.x * blockDim.x;
  unsigned long nelm = out->size * out->ncomp;
  for (unsigned long linc = start_id; linc < nelm; linc += blockDim.x * gridDim.x) {
    out_d[linc] = val;
  }
}

#ifndef GKYL_DETERMINISTIC_REDUCTIONS_GPU
__global__ static void
gkyl_positivity_shift_gyrokinetic_advance_shift_cu_ker(
  struct gkyl_positivity_shift_gyrokinetic_kernels *kers, const struct gkyl_rect_grid grid,
  const struct gkyl_range conf_range, const struct gkyl_range vel_range,
  const struct gkyl_range phase_range, double *ffloor, double ffloor_fac, double cellav_fac,
  double mass, const struct gkyl_array *GKYL_RESTRICT bmag,
  const struct gkyl_array *GKYL_RESTRICT jacobtot,
  const struct gkyl_array *GKYL_RESTRICT jacobtot_inv, const struct gkyl_array *vmap,
  const struct gkyl_array *jacobvel, struct gkyl_array *GKYL_RESTRICT shiftedf,
  struct gkyl_array *GKYL_RESTRICT distf, struct gkyl_array *GKYL_RESTRICT m0,
  struct gkyl_array *GKYL_RESTRICT delta_m0
)
{
  int pidx[GKYL_MAX_DIM];
  double distf_max = -DBL_MAX;
  int cdim = conf_range.ndim, pdim = phase_range.ndim;

  const int num_cbasis = 20; // MF 2024/09/03: Hardcoded to p=2 3x ser for now.
  // Largest phase basis with a shift kernel (3x2v p1 GK hybrid).
  // gkyl_positivity_shift_gyrokinetic_new asserts that the bases fit in num_pbasis and
  // num_cbasis; change the asserts with these sizes.
  const int num_pbasis = 48;

  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < phase_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, tid, pidx);

    int vidx[2];
    for (int d = cdim; d < pdim; d++) {
      vidx[d - cdim] = pidx[d];
    }

    long clinidx = gkyl_range_idx(&conf_range, pidx);
    long vlinidx = gkyl_range_idx(&vel_range, vidx);
    long plinidx = gkyl_range_idx(&phase_range, pidx);

    int *shiftedf_c = (int *)gkyl_array_fetch(shiftedf, clinidx);
    const double *bmag_c = (const double *)gkyl_array_cfetch(bmag, clinidx);
    const double *jacobtot_inv_c = (const double *)gkyl_array_cfetch(jacobtot_inv, clinidx);
    const double *jacobtot_c = (const double *)gkyl_array_cfetch(jacobtot, clinidx);
    const double *vmap_c = (const double *)gkyl_array_cfetch(vmap, vlinidx);
    const double *jacobvel_c = (const double *)gkyl_array_cfetch(jacobvel, plinidx);
    double *m0_c = (double *)gkyl_array_fetch(m0, clinidx);
    double *delta_m0_c = (double *)gkyl_array_fetch(delta_m0, clinidx);
    double *distf_c = (double *)gkyl_array_fetch(distf, plinidx);

    // Contribution to the old number density from this v-space cell.
    double m0phase_in_c[num_cbasis];
    for (unsigned int k = 0; k < delta_m0->ncomp; ++k) {
      m0phase_in_c[k] = 0.0;
    }
    kers->m0(grid.dx, vmap_c, mass, 0.0, bmag_c, NULL, distf_c, m0phase_in_c);

    // Add to the old number density.
    for (unsigned int k = 0; k < delta_m0->ncomp; ++k) {
      atomicAdd(&delta_m0_c[k], m0phase_in_c[k]);
    }

    // Divide a copy by jacobtot and jacobvel so that we test and shift just f. The copy
    // matters: the weak products with geo_int.jacobtot_inv and geo_int.jacobtot undo each other
    // only to roundoff, and only because jacobtot_inv is the weak inverse of jacobtot (until the
    // 1x and 2x deflation in gk_geometry.c made it so, the round trip scaled the cell average by
    // 1 + O(1e-6) in the WHAM mirror). Writing the copy back in cells that need no shift would
    // apply that round trip to the whole distribution every step, a particle and energy source
    // the M0 accounting below never sees. Cells that need no shift are left untouched.
    double fshift_c[num_pbasis];
    kers->conf_phase_mul_op(jacobtot_inv_c, distf_c, fshift_c);
    for (int k = 0; k < distf->ncomp; k++) {
      fshift_c[k] /= jacobvel_c[0];
    }
    // Shift f to enforce positivity if needed.
    bool shifted_node = kers->shift(ffloor[0], fshift_c);

    if (shifted_node) {
      // Multiply by jacobtot and jacobvel to compute M0.
      kers->conf_phase_mul_op(jacobtot_c, fshift_c, distf_c);
      for (int k = 0; k < distf->ncomp; k++) {
        distf_c[k] *= jacobvel_c[0];
      }

      // Compute the new number density local to this phase-space cell.
      double m0phase_out_c[num_cbasis];
      for (unsigned int k = 0; k < m0->ncomp; ++k) {
        m0phase_out_c[k] = 0.0;
      }
      kers->m0(grid.dx, vmap_c, mass, 0.0, bmag_c, NULL, distf_c, m0phase_out_c);

      if (m0phase_in_c[0] > 0.0 && m0phase_out_c[0] > 0.0) {
        // Rescale f in this cell so it keeps the same cell-averaged density.
        double m0ratio = m0phase_in_c[0] / m0phase_out_c[0];

        for (unsigned int k = 0; k < distf->ncomp; ++k) {
          distf_c[k] *= m0ratio;
        }

        // Add contribution from this phase-space cell to the new number density.
        for (unsigned int k = 0; k < m0->ncomp; ++k) {
          atomicAdd(&m0_c[k], m0ratio * m0phase_out_c[k]);
        }
      } else {
        // Add contribution from this phase-space cell to the new number density.
        for (unsigned int k = 0; k < m0->ncomp; ++k) {
          atomicAdd(&m0_c[k], m0phase_out_c[k]);
        }

        atomicOr(shiftedf_c, shifted_node);
      }
    } else {
      // Add contribution from this phase-space cell to the new number density.
      for (unsigned int k = 0; k < m0->ncomp; ++k) {
        atomicAdd(&m0_c[k], m0phase_in_c[k]);
      }
    }

    distf_max = fmax(distf_max, distf_c[0]);
  }

  pos_shift_atomicMax_double(ffloor, ffloor_fac * distf_max * cellav_fac);
}
#endif

#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
#include <gkyl_positivity_shift_gyrokinetic_deterministic_priv.h>
#endif

__global__ static void
gkyl_positivity_shift_gyrokinetic_advance_scalef_cu_ker(
  struct gkyl_positivity_shift_gyrokinetic_kernels *kers, const struct gkyl_range conf_range,
  const struct gkyl_range phase_range, const struct gkyl_array *GKYL_RESTRICT shiftedf,
  const struct gkyl_array *GKYL_RESTRICT m0, const struct gkyl_array *GKYL_RESTRICT delta_m0,
  struct gkyl_array *GKYL_RESTRICT distf
)
{
  int pidx[GKYL_MAX_DIM];

  const int num_cbasis = 20; // MF 2024/09/03: Hardcoded to p=2 3x ser for now.

  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < phase_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, tid, pidx);

    long clinidx = gkyl_range_idx(&conf_range, pidx);
    const int *shiftedf_c = (const int *)gkyl_array_cfetch(shiftedf, clinidx);

    if (shiftedf_c[0]) {
      const double *delta_m0_c = (const double *)gkyl_array_cfetch(delta_m0, clinidx);
      if (kers->is_m0_positive(delta_m0_c)) {
        // Rescale f so it has the same m0 at this conf-space cell.
        const double *m0_c = (const double *)gkyl_array_cfetch(m0, clinidx);
        double m0ratio_c[num_cbasis];
        kers->conf_inv_op(m0_c, m0ratio_c);
        kers->conf_mul_op(delta_m0_c, m0ratio_c, m0ratio_c);

        long plinidx = gkyl_range_idx(&phase_range, pidx);
        double *distf_c = (double *)gkyl_array_fetch(distf, plinidx);
        kers->conf_phase_mul_op(m0ratio_c, distf_c, distf_c);
      }
    }
  }
}

__global__ static void
gkyl_positivity_shift_gyrokinetic_advance_m0fix_cu_ker(
  struct gkyl_positivity_shift_gyrokinetic_kernels *kers, const struct gkyl_range conf_range,
  const struct gkyl_array *GKYL_RESTRICT shiftedf, struct gkyl_array *GKYL_RESTRICT m0,
  struct gkyl_array *GKYL_RESTRICT delta_m0
)
{
  int cidx[GKYL_MAX_CDIM];

  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < conf_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, tid, cidx);

    long clinidx = gkyl_range_idx(&conf_range, cidx);

    const int *shiftedf_c = (const int *)gkyl_array_cfetch(shiftedf, clinidx);
    double *delta_m0_c = (double *)gkyl_array_fetch(delta_m0, clinidx);

    if (shiftedf_c[0]) {
      double *m0_c = (double *)gkyl_array_fetch(m0, clinidx);
      if (kers->is_m0_positive(delta_m0_c)) {
        for (int k = 0; k < m0->ncomp; k++) {
          m0_c[k] = delta_m0_c[k];
          delta_m0_c[k] = 0.0;
        }
      } else {
        for (int k = 0; k < m0->ncomp; k++) {
          delta_m0_c[k] = m0_c[k] - delta_m0_c[k];
        }
      }
    } else {
      for (int k = 0; k < m0->ncomp; k++) {
        delta_m0_c[k] = 0.0;
      }
    }
  }
}

template <int PDIM>
__device__ static __forceinline__ bool
pos_shift_conf_pos_check_p1(const double *m0)
{
  if constexpr (PDIM == 2 || PDIM == 3) {
    return positivity_shift_gyrokinetic_conf_pos_check_1x_ser_p1(m0);
  } else if constexpr (PDIM == 4) {
    return positivity_shift_gyrokinetic_conf_pos_check_2x_ser_p1(m0);
  } else {
    return positivity_shift_gyrokinetic_conf_pos_check_3x_ser_p1(m0);
  }
}

template <int PDIM>
__device__ static __forceinline__ bool
pos_shift_shift_only_p1(double ffloor, double *distf)
{
  if constexpr (PDIM == 2) {
    return positivity_shift_gyrokinetic_shift_only_1x1v_ser_p1(ffloor, distf);
  } else if constexpr (PDIM == 3) {
    return positivity_shift_gyrokinetic_shift_only_1x2v_ser_p1(ffloor, distf);
  } else if constexpr (PDIM == 4) {
    return positivity_shift_gyrokinetic_shift_only_2x2v_ser_p1(ffloor, distf);
  } else {
    return positivity_shift_gyrokinetic_shift_only_3x2v_ser_p1(ffloor, distf);
  }
}

template <int PDIM>
__device__ static __forceinline__ void
pos_shift_m0_p1(
  const double *dxv, const double *vmap, double mass, const double *bmag, const double *f,
  double *GKYL_RESTRICT out
)
{
  if constexpr (PDIM == 2) {
    mom_gyrokinetic_M0_1x1v_ser_p1(dxv, vmap, mass, 0.0, bmag, NULL, f, out);
  } else if constexpr (PDIM == 3) {
    mom_gyrokinetic_M0_1x2v_ser_p1(dxv, vmap, mass, 0.0, bmag, NULL, f, out);
  } else if constexpr (PDIM == 4) {
    mom_gyrokinetic_M0_2x2v_ser_p1(dxv, vmap, mass, 0.0, bmag, NULL, f, out);
  } else {
    mom_gyrokinetic_M0_3x2v_ser_p1(dxv, vmap, mass, 0.0, bmag, NULL, f, out);
  }
}

template <int PDIM>
__device__ static __forceinline__ void
pos_shift_conf_inv_p1(const double *a, double *ainv)
{
  if constexpr (PDIM == 2 || PDIM == 3) {
    ser_1x_p1_inv(a, ainv);
  } else if constexpr (PDIM == 4) {
    ser_2x_p1_inv(a, ainv);
  } else {
    gkyl_ser_3x_p1_inv_wht(a, ainv);
  }
}

template <int PDIM>
__device__ static __forceinline__ void
pos_shift_conf_mul_p1(const double *a, const double *b, double *ab)
{
  if constexpr (PDIM == 2 || PDIM == 3) {
    binop_mul_1d_ser_p1(a, b, ab);
  } else if constexpr (PDIM == 4) {
    binop_mul_2d_ser_p1(a, b, ab);
  } else {
    binop_mul_3d_ser_p1(a, b, ab);
  }
}

template <int PDIM, bool IS_GKHYB>
__device__ static __forceinline__ void
pos_shift_conf_phase_mul_p1(const double *a, const double *b, double *ab)
{
  if constexpr (IS_GKHYB) {
    if constexpr (PDIM == 2) {
      binop_cross_mul_1x1v_gkhyb_p1(a, b, ab);
    } else if constexpr (PDIM == 3) {
      binop_cross_mul_1x2v_gkhyb_p1(a, b, ab);
    } else if constexpr (PDIM == 4) {
      binop_cross_mul_2x2v_gkhyb_p1(a, b, ab);
    } else {
      binop_cross_mul_3x2v_gkhyb_p1(a, b, ab);
    }
  } else {
    if constexpr (PDIM == 2) {
      binop_cross_mul_1d_2d_ser_p1(a, b, ab);
    } else if constexpr (PDIM == 3) {
      binop_cross_mul_1d_3d_ser_p1(a, b, ab);
    } else if constexpr (PDIM == 4) {
      binop_cross_mul_2d_4d_ser_p1(a, b, ab);
    } else {
      binop_cross_mul_3d_5d_ser_p1(a, b, ab);
    }
  }
}

template <int PDIM, bool IS_GKHYB>
__global__ static void
gkyl_positivity_shift_gyrokinetic_advance_shift_p1_cu_ker(
  const struct gkyl_rect_grid grid, const struct gkyl_range conf_range,
  const struct gkyl_range vel_range, const struct gkyl_range phase_range, double *ffloor,
  double ffloor_fac, double cellav_fac, double mass, const struct gkyl_array *GKYL_RESTRICT bmag,
  const struct gkyl_array *GKYL_RESTRICT jacobtot,
  const struct gkyl_array *GKYL_RESTRICT jacobtot_inv, const struct gkyl_array *vmap,
  const struct gkyl_array *jacobvel, struct gkyl_array *GKYL_RESTRICT shiftedf,
  struct gkyl_array *GKYL_RESTRICT distf, struct gkyl_array *GKYL_RESTRICT m0,
  struct gkyl_array *GKYL_RESTRICT delta_m0
)
{
  constexpr int CDIM = (PDIM == 2 || PDIM == 3) ? 1 : (PDIM == 4 ? 2 : 3);
  constexpr int VDIM = PDIM - CDIM;
  constexpr int NUM_CBASIS = (CDIM == 1) ? 2 : (CDIM == 2 ? 4 : 8);
  constexpr int NUM_PBASIS = IS_GKHYB ?
                               ((PDIM == 2) ? 6 : (PDIM == 3 ? 12 : (PDIM == 4 ? 24 : 48))) :
                               ((PDIM == 2) ? 4 : (PDIM == 3 ? 8 : (PDIM == 4 ? 16 : 32)));

  int pidx[GKYL_MAX_DIM];
  double distf_max = -DBL_MAX;

  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < phase_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, tid, pidx);

    int vidx[2];
    for (int d = 0; d < VDIM; d++) {
      vidx[d] = pidx[CDIM + d];
    }

    long clinidx = gkyl_range_idx(&conf_range, pidx);
    long vlinidx = gkyl_range_idx(&vel_range, vidx);
    long plinidx = gkyl_range_idx(&phase_range, pidx);

    int *shiftedf_c = (int *)gkyl_array_fetch(shiftedf, clinidx);
    const double *bmag_c = (const double *)gkyl_array_cfetch(bmag, clinidx);
    const double *jacobtot_inv_c = (const double *)gkyl_array_cfetch(jacobtot_inv, clinidx);
    const double *jacobtot_c = (const double *)gkyl_array_cfetch(jacobtot, clinidx);
    const double *vmap_c = (const double *)gkyl_array_cfetch(vmap, vlinidx);
    const double *jacobvel_c = (const double *)gkyl_array_cfetch(jacobvel, plinidx);
    double *m0_c = (double *)gkyl_array_fetch(m0, clinidx);
    double *delta_m0_c = (double *)gkyl_array_fetch(delta_m0, clinidx);
    double *distf_c = (double *)gkyl_array_fetch(distf, plinidx);

    double m0phase_in_c[NUM_CBASIS];
    for (int k = 0; k < NUM_CBASIS; ++k) {
      m0phase_in_c[k] = 0.0;
    }
    pos_shift_m0_p1<PDIM>(grid.dx, vmap_c, mass, bmag_c, distf_c, m0phase_in_c);

    for (int k = 0; k < NUM_CBASIS; ++k) {
      atomicAdd(&delta_m0_c[k], m0phase_in_c[k]);
    }

    double fshift_c[NUM_PBASIS];
    pos_shift_conf_phase_mul_p1<PDIM, IS_GKHYB>(jacobtot_inv_c, distf_c, fshift_c);
    double jv = jacobvel_c[0];
    for (int k = 0; k < NUM_PBASIS; ++k) {
      fshift_c[k] /= jv;
    }
    bool shifted_node = pos_shift_shift_only_p1<PDIM>(ffloor[0], fshift_c);

    if (shifted_node) {
      double m0phase_in_0 = m0phase_in_c[0];
      pos_shift_conf_phase_mul_p1<PDIM, IS_GKHYB>(jacobtot_c, fshift_c, distf_c);
      for (int k = 0; k < NUM_PBASIS; ++k) {
        distf_c[k] *= jv;
      }

      // Reuse m0phase_in_c storage for m0phase_out_c to minimize thread stack usage.
      for (int k = 0; k < NUM_CBASIS; ++k) {
        m0phase_in_c[k] = 0.0;
      }
      pos_shift_m0_p1<PDIM>(grid.dx, vmap_c, mass, bmag_c, distf_c, m0phase_in_c);

      if (m0phase_in_0 > 0.0 && m0phase_in_c[0] > 0.0) {
        double m0ratio = m0phase_in_0 / m0phase_in_c[0];

        for (int k = 0; k < NUM_PBASIS; ++k) {
          distf_c[k] *= m0ratio;
        }
        for (int k = 0; k < NUM_CBASIS; ++k) {
          atomicAdd(&m0_c[k], m0ratio * m0phase_in_c[k]);
        }
      } else {
        for (int k = 0; k < NUM_CBASIS; ++k) {
          atomicAdd(&m0_c[k], m0phase_in_c[k]);
        }
        atomicOr(shiftedf_c, shifted_node);
      }
    } else {
      for (int k = 0; k < NUM_CBASIS; ++k) {
        atomicAdd(&m0_c[k], m0phase_in_c[k]);
      }
    }

    distf_max = fmax(distf_max, distf_c[0]);
  }

  pos_shift_atomicMax_double(ffloor, ffloor_fac * distf_max * cellav_fac);
}

template <int PDIM, bool IS_GKHYB>
__global__ static void
gkyl_positivity_shift_gyrokinetic_advance_scalef_p1_cu_ker(
  const struct gkyl_range conf_range, const struct gkyl_range phase_range,
  const struct gkyl_array *GKYL_RESTRICT shiftedf, const struct gkyl_array *GKYL_RESTRICT m0,
  const struct gkyl_array *GKYL_RESTRICT delta_m0, struct gkyl_array *GKYL_RESTRICT distf
)
{
  constexpr int CDIM = (PDIM == 2 || PDIM == 3) ? 1 : (PDIM == 4 ? 2 : 3);
  constexpr int NUM_CBASIS = (CDIM == 1) ? 2 : (CDIM == 2 ? 4 : 8);
  int pidx[GKYL_MAX_DIM];

  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < phase_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, tid, pidx);

    long clinidx = gkyl_range_idx(&conf_range, pidx);
    const int *shiftedf_c = (const int *)gkyl_array_cfetch(shiftedf, clinidx);

    if (shiftedf_c[0]) {
      const double *delta_m0_c = (const double *)gkyl_array_cfetch(delta_m0, clinidx);
      if (pos_shift_conf_pos_check_p1<PDIM>(delta_m0_c)) {
        const double *m0_c = (const double *)gkyl_array_cfetch(m0, clinidx);
        double m0ratio_c[NUM_CBASIS];
        pos_shift_conf_inv_p1<PDIM>(m0_c, m0ratio_c);
        pos_shift_conf_mul_p1<PDIM>(delta_m0_c, m0ratio_c, m0ratio_c);

        long plinidx = gkyl_range_idx(&phase_range, pidx);
        double *distf_c = (double *)gkyl_array_fetch(distf, plinidx);
        pos_shift_conf_phase_mul_p1<PDIM, IS_GKHYB>(m0ratio_c, distf_c, distf_c);
      }
    }
  }
}

template <int CDIM>
__global__ static void
gkyl_positivity_shift_gyrokinetic_advance_m0fix_p1_cu_ker(
  const struct gkyl_range conf_range, const struct gkyl_array *GKYL_RESTRICT shiftedf,
  struct gkyl_array *GKYL_RESTRICT m0, struct gkyl_array *GKYL_RESTRICT delta_m0
)
{
  constexpr int PDIM_TAG = (CDIM == 1) ? 2 : (CDIM == 2 ? 4 : 5);
  constexpr int NUM_CBASIS = (CDIM == 1) ? 2 : (CDIM == 2 ? 4 : 8);
  int cidx[GKYL_MAX_CDIM];

  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < conf_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, tid, cidx);

    long clinidx = gkyl_range_idx(&conf_range, cidx);

    const int *shiftedf_c = (const int *)gkyl_array_cfetch(shiftedf, clinidx);
    double *delta_m0_c = (double *)gkyl_array_fetch(delta_m0, clinidx);

    if (shiftedf_c[0]) {
      double *m0_c = (double *)gkyl_array_fetch(m0, clinidx);
      if (pos_shift_conf_pos_check_p1<PDIM_TAG>(delta_m0_c)) {
        for (int k = 0; k < NUM_CBASIS; k++) {
          m0_c[k] = delta_m0_c[k];
          delta_m0_c[k] = 0.0;
        }
      } else {
        for (int k = 0; k < NUM_CBASIS; k++) {
          delta_m0_c[k] = m0_c[k] - delta_m0_c[k];
        }
      }
    } else {
      for (int k = 0; k < NUM_CBASIS; k++) {
        delta_m0_c[k] = 0.0;
      }
    }
  }
}

template <int PDIM, bool IS_GKHYB>
static void
pos_shift_gk_launch_advance_p1(
  gkyl_positivity_shift_gyrokinetic *up, const struct gkyl_range *conf_rng,
  const struct gkyl_range *phase_rng, struct gkyl_array *GKYL_RESTRICT distf,
  struct gkyl_array *GKYL_RESTRICT m0, struct gkyl_array *GKYL_RESTRICT delta_m0, int nblocks_phase,
  int nthreads_phase, int nblocks_conf, int nthreads_conf
)
{
  constexpr int CDIM = (PDIM == 2 || PDIM == 3) ? 1 : (PDIM == 4 ? 2 : 3);

  gkyl_positivity_shift_gyrokinetic_advance_shift_p1_cu_ker<PDIM, IS_GKHYB>
    <<<nblocks_phase, nthreads_phase, 0, gkyl_cu_active_stream()>>>(
      up->grid, *conf_rng, up->vel_map->local_vel, *phase_rng, up->ffloor, up->ffloor_fac,
      up->cellav_fac, up->mass, up->gk_geom->geo_int.bmag->on_dev,
      up->gk_geom->geo_int.jacobtot->on_dev, up->gk_geom->geo_int.jacobtot_inv->on_dev,
      up->vel_map->vmap->on_dev, up->vel_map->jacobvel->on_dev, up->shiftedf->on_dev, distf->on_dev,
      m0->on_dev, delta_m0->on_dev
    );

  gkyl_positivity_shift_gyrokinetic_advance_scalef_p1_cu_ker<PDIM, IS_GKHYB>
    <<<nblocks_phase, nthreads_phase, 0, gkyl_cu_active_stream()>>>(
      *conf_rng, *phase_rng, up->shiftedf->on_dev, m0->on_dev, delta_m0->on_dev, distf->on_dev
    );

  gkyl_positivity_shift_gyrokinetic_advance_m0fix_p1_cu_ker<CDIM>
    <<<nblocks_conf, nthreads_conf, 0, gkyl_cu_active_stream()>>>(
      *conf_rng, up->shiftedf->on_dev, m0->on_dev, delta_m0->on_dev
    );
}

void
gkyl_positivity_shift_gyrokinetic_advance_cu(
  gkyl_positivity_shift_gyrokinetic *up, const struct gkyl_range *conf_rng,
  const struct gkyl_range *phase_rng, struct gkyl_array *GKYL_RESTRICT distf,
  struct gkyl_array *GKYL_RESTRICT m0, struct gkyl_array *GKYL_RESTRICT delta_m0
)
{
  if (up == nullptr || conf_rng == nullptr || phase_rng == nullptr || conf_rng->volume <= 0 ||
      phase_rng->volume <= 0) {
    return;
  }
#ifndef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  if (up->cbasis.ndim == 1 && up->pbasis.ndim == 3 &&
      up->cbasis.b_type == GKYL_BASIS_MODAL_SERENDIPITY && up->cbasis.poly_order == 1 &&
      up->pbasis.b_type == GKYL_BASIS_MODAL_GKHYBRID && up->pbasis.poly_order == 1 &&
      (up->shift_type == GKYL_POSITIVITY_SHIFT_TYPE_SHIFT_ONLY ||
       up->shift_type == GKYL_POSITIVITY_SHIFT_TYPE_MRS_LIMITER)) {
    // The velocity map range only indexes vmap: the kernel traverses the velocity cells of
    // phase_rng (possibly a sub-range of the map), as the host updater does.
    gkyl_positivity_shift_gyrokinetic_advance_1x2v_p1_cu(
      up->shift_type == GKYL_POSITIVITY_SHIFT_TYPE_MRS_LIMITER, up->grid, conf_rng,
      &up->vel_map->local_vel, phase_rng, up->ffloor, up->ffloor_fac, up->cellav_fac, up->mass,
      up->gk_geom->geo_int.bmag->on_dev, up->gk_geom->geo_int.jacobtot->on_dev,
      up->gk_geom->geo_int.jacobtot_inv->on_dev, up->vel_map->vmap->on_dev,
      up->vel_map->jacobvel->on_dev, up->shiftedf->on_dev, distf->on_dev, m0->on_dev,
      delta_m0->on_dev
    );
    return;
  }
#endif

  int nthreads_phase = (phase_rng->nthreads > 0 && phase_rng->nthreads <= 1024) ?
                         phase_rng->nthreads :
                         GKYL_DEFAULT_NUM_THREADS;
  int nblocks_phase = gkyl_cu_nblocks_capped(phase_rng->volume, nthreads_phase, 65535);
  int nthreads_conf = (conf_rng->nthreads > 0 && conf_rng->nthreads <= 1024) ?
                        conf_rng->nthreads :
                        GKYL_DEFAULT_NUM_THREADS;
  int nblocks_conf = gkyl_cu_nblocks_capped(conf_rng->volume, nthreads_conf, 65535);

  gkyl_array_clear_range(m0, 0.0, conf_rng);
  gkyl_array_clear_range(delta_m0, 0.0, conf_rng);

  // Set shiftedf boolean (int) to 0s.
  gkyl_positivity_shift_gyrokinetic_advance_int_array_clear_cu_ker<<<
    nblocks_conf, nthreads_conf, 0, gkyl_cu_active_stream()>>>(up->shiftedf->on_dev, 0);

#ifndef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  if (gkyl_positivity_shift_gyrokinetic_advance_fast_cu(
        up, conf_rng, phase_rng, distf, m0, delta_m0
      )) {
    return;
  }

  if (pos_shift_gk_is_direct_p1(up->cbasis, up->pbasis, up->shift_type)) {
    bool is_gkhyb = up->pbasis.b_type == GKYL_BASIS_MODAL_GKHYBRID;
    switch (up->pbasis.ndim) {
      case 2:
        if (is_gkhyb) {
          pos_shift_gk_launch_advance_p1<2, true>(
            up, conf_rng, phase_rng, distf, m0, delta_m0, nblocks_phase, nthreads_phase,
            nblocks_conf, nthreads_conf
          );
        } else {
          pos_shift_gk_launch_advance_p1<2, false>(
            up, conf_rng, phase_rng, distf, m0, delta_m0, nblocks_phase, nthreads_phase,
            nblocks_conf, nthreads_conf
          );
        }
        return;
      case 3:
        if (is_gkhyb) {
          pos_shift_gk_launch_advance_p1<3, true>(
            up, conf_rng, phase_rng, distf, m0, delta_m0, nblocks_phase, nthreads_phase,
            nblocks_conf, nthreads_conf
          );
        } else {
          pos_shift_gk_launch_advance_p1<3, false>(
            up, conf_rng, phase_rng, distf, m0, delta_m0, nblocks_phase, nthreads_phase,
            nblocks_conf, nthreads_conf
          );
        }
        return;
      case 4:
        if (is_gkhyb) {
          pos_shift_gk_launch_advance_p1<4, true>(
            up, conf_rng, phase_rng, distf, m0, delta_m0, nblocks_phase, nthreads_phase,
            nblocks_conf, nthreads_conf
          );
        } else {
          pos_shift_gk_launch_advance_p1<4, false>(
            up, conf_rng, phase_rng, distf, m0, delta_m0, nblocks_phase, nthreads_phase,
            nblocks_conf, nthreads_conf
          );
        }
        return;
      case 5:
        if (is_gkhyb) {
          pos_shift_gk_launch_advance_p1<5, true>(
            up, conf_rng, phase_rng, distf, m0, delta_m0, nblocks_phase, nthreads_phase,
            nblocks_conf, nthreads_conf
          );
        } else {
          pos_shift_gk_launch_advance_p1<5, false>(
            up, conf_rng, phase_rng, distf, m0, delta_m0, nblocks_phase, nthreads_phase,
            nblocks_conf, nthreads_conf
          );
        }
        return;
    }
  }
#endif

  // Shift f is needed & scale f locally if initial local contribution to M0 was >0.
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  long num_vel = 1;
  for (int d = conf_rng->ndim; d < phase_rng->ndim; ++d) {
    num_vel *= phase_rng->upper[d] - phase_rng->lower[d] + 1;
  }
  pos_shift_gk_deterministic_cu_ker<<<
    conf_rng->volume, POS_SHIFT_GK_BLOCK_SIZE, 0, gkyl_cu_active_stream()>>>(
    up->kernels, up->grid, *conf_rng, up->vel_map->local_vel, *phase_rng, up->ffloor, up->mass,
    up->gk_geom->geo_int.bmag->on_dev, up->gk_geom->geo_int.jacobtot->on_dev,
    up->gk_geom->geo_int.jacobtot_inv->on_dev, up->vel_map->vmap->on_dev,
    up->vel_map->jacobvel->on_dev, up->shiftedf->on_dev, distf->on_dev, m0->on_dev,
    delta_m0->on_dev, up->max_buffer_dev, num_vel
  );
  pos_shift_gk_update_floor_cu_ker<<<1, 1, 0, gkyl_cu_active_stream()>>>(
    up->ffloor, up->max_buffer_dev, conf_rng->volume, up->ffloor_fac, up->cellav_fac
  );
#else
  gkyl_positivity_shift_gyrokinetic_advance_shift_cu_ker<<<
    nblocks_phase, nthreads_phase, 0, gkyl_cu_active_stream()>>>(
    up->kernels, up->grid, *conf_rng, up->vel_map->local_vel, *phase_rng, up->ffloor,
    up->ffloor_fac, up->cellav_fac, up->mass, up->gk_geom->geo_int.bmag->on_dev,
    up->gk_geom->geo_int.jacobtot->on_dev, up->gk_geom->geo_int.jacobtot_inv->on_dev,
    up->vel_map->vmap->on_dev, up->vel_map->jacobvel->on_dev, up->shiftedf->on_dev, distf->on_dev,
    m0->on_dev, delta_m0->on_dev
  );
#endif

  // If a shift took place, rescale f so it keeps the same M0.
  gkyl_positivity_shift_gyrokinetic_advance_scalef_cu_ker<<<
    nblocks_phase, nthreads_phase, 0, gkyl_cu_active_stream()>>>(
    up->kernels, *conf_rng, *phase_rng, up->shiftedf->on_dev, m0->on_dev, delta_m0->on_dev,
    distf->on_dev
  );

  // Ensure m0 and delta_m0 are correct based on whether a shift took place.
  gkyl_positivity_shift_gyrokinetic_advance_m0fix_cu_ker<<<
    nblocks_conf, nthreads_conf, 0, gkyl_cu_active_stream()>>>(
    up->kernels, *conf_rng, up->shiftedf->on_dev, m0->on_dev, delta_m0->on_dev
  );
}

__global__ static void
gkyl_positivity_shift_gyrokinetic_quasineutrily_scale_cu_ker(
  struct gkyl_positivity_shift_gyrokinetic_kernels *kers, const struct gkyl_range conf_rng,
  const struct gkyl_range phase_rng, const struct gkyl_array *GKYL_RESTRICT delta_m0s,
  const struct gkyl_array *GKYL_RESTRICT delta_m0s_tot,
  const struct gkyl_array *GKYL_RESTRICT delta_m0r_tot, const struct gkyl_array *GKYL_RESTRICT m0s,
  struct gkyl_array *GKYL_RESTRICT fs
)
{
  int pidx[GKYL_MAX_DIM];

  const int num_cbasis = 20; // MF 2024/09/03: Hardcoded to p=2 3x ser for now.

  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < phase_rng.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&phase_rng, tid, pidx);

    long clinidx = gkyl_range_idx(&conf_rng, pidx);

    const double *delta_m0r_tot_c = (const double *)gkyl_array_cfetch(delta_m0r_tot, clinidx);
    const double *delta_m0s_tot_c = (const double *)gkyl_array_cfetch(delta_m0s_tot, clinidx);

    // First condition in this if-statement is equivalent to
    //   max((delta_m0r_tot_c[0]-delta_m0s_tot_c[0])/abs(delta_m0r_tot_c[0]-delta_m0s_tot_c[0]))
    // and the second condition is to avoid division by 0.
    if (delta_m0r_tot_c[0] > delta_m0s_tot_c[0] && delta_m0s_tot_c[0] > 0.0) {
      const double *delta_m0s_c = (const double *)gkyl_array_cfetch(delta_m0s, clinidx);
      const double *m0s_c = (const double *)gkyl_array_cfetch(m0s, clinidx);

      // Compute the scaling factor (n_s+h)/n_s with h=(Delta n_r,tot - Delta_n_s,tot) * Delta n_s/Delta_n_s,tot
      //   - Delta n_s = shift in density of this species due to positivity shift.
      //   - Delta n_s,tot = sum of Delta n for species with same charge sign.
      //   - Delta n_r,tot = sum of Delta n for species with opposite charge sign.
      double delta_m0fac_c[num_cbasis];
      for (int k = 0; k < delta_m0r_tot->ncomp; k++) {
        delta_m0fac_c[k] = delta_m0r_tot_c[k] - delta_m0s_tot_c[k];
      }

      kers->conf_mul_op(delta_m0fac_c, delta_m0s_c, delta_m0fac_c);

      double inv_c[num_cbasis];
      kers->conf_inv_op(delta_m0s_tot_c, inv_c);

      kers->conf_mul_op(delta_m0fac_c, inv_c, delta_m0fac_c);

      for (int k = 0; k < m0s->ncomp; k++) {
        delta_m0fac_c[k] += m0s_c[k];
      }

      kers->conf_inv_op(m0s_c, inv_c);

      kers->conf_mul_op(delta_m0fac_c, inv_c, delta_m0fac_c);

      // Scale the distribution function.
      long plinidx = gkyl_range_idx(&phase_rng, pidx);
      double *fs_c = (double *)gkyl_array_fetch(fs, plinidx);
      kers->conf_phase_mul_op(delta_m0fac_c, fs_c, fs_c);
    }
  }
}

template <int PDIM, bool IS_GKHYB>
__global__ static void
gkyl_positivity_shift_gyrokinetic_quasineutrality_scale_p1_cu_ker(
  const struct gkyl_range conf_rng, const struct gkyl_range phase_rng,
  const struct gkyl_array *GKYL_RESTRICT delta_m0s,
  const struct gkyl_array *GKYL_RESTRICT delta_m0s_tot,
  const struct gkyl_array *GKYL_RESTRICT delta_m0r_tot, const struct gkyl_array *GKYL_RESTRICT m0s,
  struct gkyl_array *GKYL_RESTRICT fs
)
{
  constexpr int CDIM = (PDIM == 2 || PDIM == 3) ? 1 : (PDIM == 4 ? 2 : 3);
  constexpr int NUM_CBASIS = (CDIM == 1) ? 2 : (CDIM == 2 ? 4 : 8);
  int pidx[GKYL_MAX_DIM];

  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < phase_rng.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&phase_rng, tid, pidx);

    long clinidx = gkyl_range_idx(&conf_rng, pidx);

    const double *delta_m0r_tot_c = (const double *)gkyl_array_cfetch(delta_m0r_tot, clinidx);
    const double *delta_m0s_tot_c = (const double *)gkyl_array_cfetch(delta_m0s_tot, clinidx);

    if (delta_m0r_tot_c[0] > delta_m0s_tot_c[0] && delta_m0s_tot_c[0] > 0.0) {
      const double *delta_m0s_c = (const double *)gkyl_array_cfetch(delta_m0s, clinidx);
      const double *m0s_c = (const double *)gkyl_array_cfetch(m0s, clinidx);

      double delta_m0fac_c[NUM_CBASIS];
      for (int k = 0; k < NUM_CBASIS; k++) {
        delta_m0fac_c[k] = delta_m0r_tot_c[k] - delta_m0s_tot_c[k];
      }

      pos_shift_conf_mul_p1<PDIM>(delta_m0fac_c, delta_m0s_c, delta_m0fac_c);

      double inv_c[NUM_CBASIS];
      // Avoid duplicating the inlined conf_inv_op expansion twice in the same kernel frame.
#pragma unroll 1
      for (int pass = 0; pass < 2; ++pass) {
        const double *denom = (pass == 0) ? delta_m0s_tot_c : m0s_c;
        pos_shift_conf_inv_p1<PDIM>(denom, inv_c);
        pos_shift_conf_mul_p1<PDIM>(delta_m0fac_c, inv_c, delta_m0fac_c);
        if (pass == 0) {
          for (int k = 0; k < NUM_CBASIS; k++) {
            delta_m0fac_c[k] += m0s_c[k];
          }
        }
      }

      long plinidx = gkyl_range_idx(&phase_rng, pidx);
      double *fs_c = (double *)gkyl_array_fetch(fs, plinidx);
      pos_shift_conf_phase_mul_p1<PDIM, IS_GKHYB>(delta_m0fac_c, fs_c, fs_c);
    }
  }
}

void
gkyl_positivity_shift_gyrokinetic_quasineutrality_scale_cu(
  gkyl_positivity_shift_gyrokinetic *up, const struct gkyl_range *conf_rng,
  const struct gkyl_range *phase_rng, const struct gkyl_array *GKYL_RESTRICT delta_m0s,
  const struct gkyl_array *GKYL_RESTRICT delta_m0s_tot,
  const struct gkyl_array *GKYL_RESTRICT delta_m0r_tot, const struct gkyl_array *GKYL_RESTRICT m0s,
  struct gkyl_array *GKYL_RESTRICT fs
)
{
  if (up == nullptr || conf_rng == nullptr || phase_rng == nullptr || conf_rng->volume <= 0 ||
      phase_rng->volume <= 0) {
    return;
  }
  int nthreads = (phase_rng->nthreads > 0 && phase_rng->nthreads <= 1024) ?
                   phase_rng->nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(phase_rng->volume, nthreads, 65535);
  if (nblocks <= 0) {
    return;
  }
  if (pos_shift_gk_is_direct_p1(up->cbasis, up->pbasis, GKYL_POSITIVITY_SHIFT_TYPE_SHIFT_ONLY)) {
    bool is_gkhyb = up->pbasis.b_type == GKYL_BASIS_MODAL_GKHYBRID;
    switch (up->pbasis.ndim) {
      case 2:
        if (is_gkhyb) {
          gkyl_positivity_shift_gyrokinetic_quasineutrality_scale_p1_cu_ker<2, true>
            <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
              *conf_rng, *phase_rng, delta_m0s->on_dev, delta_m0s_tot->on_dev,
              delta_m0r_tot->on_dev, m0s->on_dev, fs->on_dev
            );
        } else {
          gkyl_positivity_shift_gyrokinetic_quasineutrality_scale_p1_cu_ker<2, false>
            <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
              *conf_rng, *phase_rng, delta_m0s->on_dev, delta_m0s_tot->on_dev,
              delta_m0r_tot->on_dev, m0s->on_dev, fs->on_dev
            );
        }
        return;
      case 3:
        if (is_gkhyb) {
          gkyl_positivity_shift_gyrokinetic_quasineutrality_scale_p1_cu_ker<3, true>
            <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
              *conf_rng, *phase_rng, delta_m0s->on_dev, delta_m0s_tot->on_dev,
              delta_m0r_tot->on_dev, m0s->on_dev, fs->on_dev
            );
        } else {
          gkyl_positivity_shift_gyrokinetic_quasineutrality_scale_p1_cu_ker<3, false>
            <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
              *conf_rng, *phase_rng, delta_m0s->on_dev, delta_m0s_tot->on_dev,
              delta_m0r_tot->on_dev, m0s->on_dev, fs->on_dev
            );
        }
        return;
      case 4:
        if (is_gkhyb) {
          gkyl_positivity_shift_gyrokinetic_quasineutrality_scale_p1_cu_ker<4, true>
            <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
              *conf_rng, *phase_rng, delta_m0s->on_dev, delta_m0s_tot->on_dev,
              delta_m0r_tot->on_dev, m0s->on_dev, fs->on_dev
            );
        } else {
          gkyl_positivity_shift_gyrokinetic_quasineutrality_scale_p1_cu_ker<4, false>
            <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
              *conf_rng, *phase_rng, delta_m0s->on_dev, delta_m0s_tot->on_dev,
              delta_m0r_tot->on_dev, m0s->on_dev, fs->on_dev
            );
        }
        return;
      case 5:
        if (is_gkhyb) {
          gkyl_positivity_shift_gyrokinetic_quasineutrality_scale_p1_cu_ker<5, true>
            <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
              *conf_rng, *phase_rng, delta_m0s->on_dev, delta_m0s_tot->on_dev,
              delta_m0r_tot->on_dev, m0s->on_dev, fs->on_dev
            );
        } else {
          gkyl_positivity_shift_gyrokinetic_quasineutrality_scale_p1_cu_ker<5, false>
            <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
              *conf_rng, *phase_rng, delta_m0s->on_dev, delta_m0s_tot->on_dev,
              delta_m0r_tot->on_dev, m0s->on_dev, fs->on_dev
            );
        }
        return;
    }
  }
  gkyl_positivity_shift_gyrokinetic_quasineutrily_scale_cu_ker<<<
    nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->kernels, *conf_rng, *phase_rng, delta_m0s->on_dev, delta_m0s_tot->on_dev,
    delta_m0r_tot->on_dev, m0s->on_dev, fs->on_dev
  );
}

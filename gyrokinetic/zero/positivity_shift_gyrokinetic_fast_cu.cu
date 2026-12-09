/* -*- c++ -*- */

#pragma nv_diag_suppress 177

// Self-contained non-RDC (-rdc=false) positivity-shift fast path for 2x2v and
// 3x2v gkhyb p1 shift-only runs.
//
// The stock shift/scalef/m0fix kernels reach the M0 moment, the shift limiter,
// the configuration weak inverse/product and the conf-phase weak product
// through device function pointers. nvlink bounds each indirect call's stack by
// every compatible address-taken function of the library. Here the canonical
// generated kernels are embedded in a private namespace with GKYL_CU_DH forced
// to __device__ __forceinline__ and called directly, following the proven
// 1x2v fast path in positivity_shift_gyrokinetic_1x2v_cu.cu.
//
// The three passes and their exact shift/scaling/conservation semantics mirror
// positivity_shift_gyrokinetic_cu.cu (shift, rescale, m0 fix). Compiled with
// -rdc=false (NVCC_NORDC_FLAGS).

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis_ser_3x_p1_inv_wht_priv.h>
#include <gkyl_binop_cross_mul_gkhyb.h>
#include <gkyl_binop_mul_ser.h>
#include <gkyl_mom_gyrokinetic_kernels.h>
#include <gkyl_positivity_shift_gyrokinetic_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

// Pre-include the kernel declarations so the canonical .c includes below are
// no-ops inside the namespace.
extern "C" {
#include <gkyl_mom_gyrokinetic_kernels.h>
#include <gkyl_positivity_shift_gyrokinetic_kernels.h>
}

// The private header carries GKYL_CU_D device tables/selectors; this TU only
// needs the struct and declarations, so compile those host-side.
#undef GKYL_CU_D
#define GKYL_CU_D
extern "C" {
#include <gkyl_positivity_shift_gyrokinetic_priv.h>
}
#undef GKYL_CU_D
#define GKYL_CU_D __device__

namespace gk_pos_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/bin_op/binop_cross_mul_2x2v_gkhyb_p1.c"
#include "../../core/ker/bin_op/binop_cross_mul_3x2v_gkhyb_p1.c"
#include "../../core/ker/bin_op/binop_mul_2d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_3d_ser_p1.c"
#include "../ker/mom_gyrokinetic/mom_gyrokinetic_2x2v_ser_p1.c"
#include "../ker/mom_gyrokinetic/mom_gyrokinetic_3x2v_ser_p1.c"
#include "../ker/positivity_shift_gyrokinetic/positivity_shift_gyrokinetic_2x_ser_p1.c"
#include "../ker/positivity_shift_gyrokinetic/positivity_shift_gyrokinetic_3x_ser_p1.c"
#include "../ker/positivity_shift_gyrokinetic/positivity_shift_gyrokinetic_2x2v_ser_p1.c"
#include "../ker/positivity_shift_gyrokinetic/positivity_shift_gyrokinetic_3x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gk_pos_inl

namespace
{

constexpr int GK_POS_THREADS = 128;

template <int CDIM>
__device__ __forceinline__ bool
pos_conf_pos_check(const double *m0)
{
  namespace inl = gk_pos_inl;
  if constexpr (CDIM == 2) {
    return inl::positivity_shift_gyrokinetic_conf_pos_check_2x_ser_p1(m0);
  } else {
    return inl::positivity_shift_gyrokinetic_conf_pos_check_3x_ser_p1(m0);
  }
}

template <int CDIM>
__device__ __forceinline__ bool
pos_shift_only(double ffloor, double *distf)
{
  namespace inl = gk_pos_inl;
  if constexpr (CDIM == 2) {
    return inl::positivity_shift_gyrokinetic_shift_only_2x2v_ser_p1(ffloor, distf);
  } else {
    return inl::positivity_shift_gyrokinetic_shift_only_3x2v_ser_p1(ffloor, distf);
  }
}

template <int CDIM>
__device__ __forceinline__ void
pos_m0(
  const double *dxv, const double *vmap, double mass, const double *bmag, const double *f,
  double *GKYL_RESTRICT out
)
{
  namespace inl = gk_pos_inl;
  if constexpr (CDIM == 2) {
    inl::mom_gyrokinetic_M0_2x2v_ser_p1(dxv, vmap, mass, 0.0, bmag, NULL, f, out);
  } else {
    inl::mom_gyrokinetic_M0_3x2v_ser_p1(dxv, vmap, mass, 0.0, bmag, NULL, f, out);
  }
}

template <int CDIM>
__device__ __forceinline__ void
pos_conf_inv(const double *a, double *ainv)
{
  if constexpr (CDIM == 2) {
    ser_2x_p1_inv(a, ainv);
  } else {
    gkyl_ser_3x_p1_inv_wht(a, ainv);
  }
}

template <int CDIM>
__device__ __forceinline__ void
pos_conf_mul(const double *a, const double *b, double *ab)
{
  namespace inl = gk_pos_inl;
  if constexpr (CDIM == 2) {
    inl::binop_mul_2d_ser_p1(a, b, ab);
  } else {
    inl::binop_mul_3d_ser_p1(a, b, ab);
  }
}

template <int CDIM>
__device__ __forceinline__ void
pos_conf_phase_mul(const double *a, const double *b, double *ab)
{
  namespace inl = gk_pos_inl;
  if constexpr (CDIM == 2) {
    inl::binop_cross_mul_2x2v_gkhyb_p1(a, b, ab);
  } else {
    inl::binop_cross_mul_3x2v_gkhyb_p1(a, b, ab);
  }
}

template <int CDIM>
__host__ __device__ constexpr int
pos_ncbasis()
{
  return CDIM == 2 ? 4 : 8;
}

template <int CDIM>
__host__ __device__ constexpr int
pos_npbasis()
{
  return CDIM == 2 ? 24 : 48;
}

// Pass 1: shift f in cells with negative corners and accumulate the old/new M0
// contributions. Mirrors gkyl_positivity_shift_gyrokinetic_advance_shift_p1_cu_ker
// with PDIM = CDIM + 2 and IS_GKHYB = true.
template <int CDIM>
__global__ static void
gk_pos_shift_ker(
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
  constexpr int NCB = pos_ncbasis<CDIM>();
  constexpr int NPB = pos_npbasis<CDIM>();
  int pidx[GKYL_MAX_DIM];
  double distf_max = -DBL_MAX;

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < (unsigned long)phase_range.volume;
       tid += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, (long)tid, pidx);

    int vidx[2];
    for (int d = 0; d < 2; d++) {
      vidx[d] = pidx[CDIM + d];
    }

    const long clinidx = gkyl_range_idx(&conf_range, pidx);
    const long vlinidx = gkyl_range_idx(&vel_range, vidx);
    const long plinidx = gkyl_range_idx(&phase_range, pidx);

    int *shiftedf_c = (int *)gkyl_array_fetch(shiftedf, clinidx);
    const double *bmag_c = (const double *)gkyl_array_cfetch(bmag, clinidx);
    const double *jacobtot_inv_c = (const double *)gkyl_array_cfetch(jacobtot_inv, clinidx);
    const double *jacobtot_c = (const double *)gkyl_array_cfetch(jacobtot, clinidx);
    const double *vmap_c = (const double *)gkyl_array_cfetch(vmap, vlinidx);
    const double *jacobvel_c = (const double *)gkyl_array_cfetch(jacobvel, plinidx);
    double *m0_c = (double *)gkyl_array_fetch(m0, clinidx);
    double *delta_m0_c = (double *)gkyl_array_fetch(delta_m0, clinidx);
    double *distf_c = (double *)gkyl_array_fetch(distf, plinidx);

    double m0phase_in_c[NCB];
    for (int k = 0; k < NCB; ++k) {
      m0phase_in_c[k] = 0.0;
    }
    pos_m0<CDIM>(grid.dx, vmap_c, mass, bmag_c, distf_c, m0phase_in_c);

    for (int k = 0; k < NCB; ++k) {
      atomicAdd(&delta_m0_c[k], m0phase_in_c[k]);
    }

    double fshift_c[NPB];
    pos_conf_phase_mul<CDIM>(jacobtot_inv_c, distf_c, fshift_c);
    const double jv = jacobvel_c[0];
    for (int k = 0; k < NPB; ++k) {
      fshift_c[k] /= jv;
    }
    const bool shifted_node = pos_shift_only<CDIM>(ffloor[0], fshift_c);

    if (shifted_node) {
      const double m0phase_in_0 = m0phase_in_c[0];
      pos_conf_phase_mul<CDIM>(jacobtot_c, fshift_c, distf_c);
      for (int k = 0; k < NPB; ++k) {
        distf_c[k] *= jv;
      }

      for (int k = 0; k < NCB; ++k) {
        m0phase_in_c[k] = 0.0;
      }
      pos_m0<CDIM>(grid.dx, vmap_c, mass, bmag_c, distf_c, m0phase_in_c);

      if (m0phase_in_0 > 0.0 && m0phase_in_c[0] > 0.0) {
        const double m0ratio = m0phase_in_0 / m0phase_in_c[0];
        for (int k = 0; k < NPB; ++k) {
          distf_c[k] *= m0ratio;
        }
        for (int k = 0; k < NCB; ++k) {
          atomicAdd(&m0_c[k], m0ratio * m0phase_in_c[k]);
        }
      } else {
        for (int k = 0; k < NCB; ++k) {
          atomicAdd(&m0_c[k], m0phase_in_c[k]);
        }
        atomicOr(shiftedf_c, shifted_node);
      }
    } else {
      for (int k = 0; k < NCB; ++k) {
        atomicAdd(&m0_c[k], m0phase_in_c[k]);
      }
    }

    distf_max = fmax(distf_max, distf_c[0]);
  }

  // Same atomic max as the stock updater (array_reduce_cu.cu helper).
  unsigned long long int ret = __double_as_longlong(*ffloor);
  const double val = ffloor_fac * distf_max * cellav_fac;
  while (val > __longlong_as_double(ret)) {
    const unsigned long long int old = ret;
    ret = atomicCAS((unsigned long long int *)ffloor, old, __double_as_longlong(val));
    if (ret == old) {
      break;
    }
  }
}

// Pass 2: cells that shifted and whose delta_m0 is positive are rescaled to keep
// the same cell-averaged density.
template <int CDIM>
__global__ static void
gk_pos_scalef_ker(
  const struct gkyl_range conf_range, const struct gkyl_range phase_range,
  const struct gkyl_array *GKYL_RESTRICT shiftedf, const struct gkyl_array *GKYL_RESTRICT m0,
  const struct gkyl_array *GKYL_RESTRICT delta_m0, struct gkyl_array *GKYL_RESTRICT distf
)
{
  constexpr int NCB = pos_ncbasis<CDIM>();
  int pidx[GKYL_MAX_DIM];

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < (unsigned long)phase_range.volume;
       tid += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, (long)tid, pidx);

    const long clinidx = gkyl_range_idx(&conf_range, pidx);
    const int *shiftedf_c = (const int *)gkyl_array_cfetch(shiftedf, clinidx);

    if (shiftedf_c[0]) {
      const double *delta_m0_c = (const double *)gkyl_array_cfetch(delta_m0, clinidx);
      if (pos_conf_pos_check<CDIM>(delta_m0_c)) {
        const double *m0_c = (const double *)gkyl_array_cfetch(m0, clinidx);
        double m0ratio_c[NCB];
        pos_conf_inv<CDIM>(m0_c, m0ratio_c);
        pos_conf_mul<CDIM>(delta_m0_c, m0ratio_c, m0ratio_c);

        const long plinidx = gkyl_range_idx(&phase_range, pidx);
        double *distf_c = (double *)gkyl_array_fetch(distf, plinidx);
        pos_conf_phase_mul<CDIM>(m0ratio_c, distf_c, distf_c);
      }
    }
  }
}

// Pass 3: reconcile m0 and delta_m0 after the shift.
template <int CDIM>
__global__ static void
gk_pos_m0fix_ker(
  const struct gkyl_range conf_range, const struct gkyl_array *GKYL_RESTRICT shiftedf,
  struct gkyl_array *GKYL_RESTRICT m0, struct gkyl_array *GKYL_RESTRICT delta_m0
)
{
  constexpr int NCB = pos_ncbasis<CDIM>();
  int cidx[GKYL_MAX_CDIM];

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < (unsigned long)conf_range.volume;
       tid += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, (long)tid, cidx);

    const long clinidx = gkyl_range_idx(&conf_range, cidx);
    const int *shiftedf_c = (const int *)gkyl_array_cfetch(shiftedf, clinidx);
    double *delta_m0_c = (double *)gkyl_array_fetch(delta_m0, clinidx);

    if (shiftedf_c[0]) {
      double *m0_c = (double *)gkyl_array_fetch(m0, clinidx);
      if (pos_conf_pos_check<CDIM>(delta_m0_c)) {
        for (int k = 0; k < NCB; k++) {
          m0_c[k] = delta_m0_c[k];
          delta_m0_c[k] = 0.0;
        }
      } else {
        for (int k = 0; k < NCB; k++) {
          delta_m0_c[k] = m0_c[k] - delta_m0_c[k];
        }
      }
    } else {
      for (int k = 0; k < NCB; k++) {
        delta_m0_c[k] = 0.0;
      }
    }
  }
}

} // namespace

extern "C" bool
gkyl_positivity_shift_gyrokinetic_has_fast_cu(const struct gkyl_positivity_shift_gyrokinetic *up)
{
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  (void)up;
  return false;
#else
  if (up == nullptr || up->shift_type != GKYL_POSITIVITY_SHIFT_TYPE_SHIFT_ONLY) {
    return false;
  }
  if (up->cbasis.b_type != GKYL_BASIS_MODAL_SERENDIPITY || up->cbasis.poly_order != 1 ||
      up->pbasis.poly_order != 1 || up->pbasis.b_type != GKYL_BASIS_MODAL_GKHYBRID) {
    return false;
  }
  return (up->cbasis.ndim == 2 && up->pbasis.ndim == 4) ||
         (up->cbasis.ndim == 3 && up->pbasis.ndim == 5);
#endif
}

extern "C" bool
gkyl_positivity_shift_gyrokinetic_advance_fast_cu(
  gkyl_positivity_shift_gyrokinetic *up, const struct gkyl_range *conf_rng,
  const struct gkyl_range *phase_rng, struct gkyl_array *GKYL_RESTRICT distf,
  struct gkyl_array *GKYL_RESTRICT m0, struct gkyl_array *GKYL_RESTRICT delta_m0
)
{
  if (conf_rng == nullptr || phase_rng == nullptr || conf_rng->volume <= 0 ||
      phase_rng->volume <= 0) {
    return true;
  }
  if (up == nullptr || distf == nullptr || m0 == nullptr || delta_m0 == nullptr) {
    return false;
  }
  if (!gkyl_positivity_shift_gyrokinetic_has_fast_cu(up)) {
    return false;
  }
  if (conf_rng->ndim != up->cbasis.ndim || phase_rng->ndim != up->pbasis.ndim) {
    return false;
  }
  const int nblocks_phase = gkyl_cu_nblocks_capped(phase_rng->volume, GK_POS_THREADS, 65535);
  const int nblocks_conf = gkyl_cu_nblocks_capped(conf_rng->volume, GK_POS_THREADS, 65535);
  if (nblocks_phase <= 0 || nblocks_conf <= 0) {
    return true;
  }

  const struct gk_geometry *geom = up->gk_geom;
  const struct gkyl_velocity_map *vmap = up->vel_map;
  if (geom == nullptr || vmap == nullptr) {
    return false;
  }

  if (up->cbasis.ndim == 2) {
    gk_pos_shift_ker<2><<<nblocks_phase, GK_POS_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->grid, *conf_rng, vmap->local_vel, *phase_rng, up->ffloor, up->ffloor_fac, up->cellav_fac,
      up->mass, geom->geo_int.bmag->on_dev, geom->geo_int.jacobtot->on_dev,
      geom->geo_int.jacobtot_inv->on_dev, vmap->vmap->on_dev, vmap->jacobvel->on_dev,
      up->shiftedf->on_dev, distf->on_dev, m0->on_dev, delta_m0->on_dev
    );
    gk_pos_scalef_ker<2><<<nblocks_phase, GK_POS_THREADS, 0, gkyl_cu_active_stream()>>>(
      *conf_rng, *phase_rng, up->shiftedf->on_dev, m0->on_dev, delta_m0->on_dev, distf->on_dev
    );
    gk_pos_m0fix_ker<2><<<nblocks_conf, GK_POS_THREADS, 0, gkyl_cu_active_stream()>>>(
      *conf_rng, up->shiftedf->on_dev, m0->on_dev, delta_m0->on_dev
    );
  } else {
    gk_pos_shift_ker<3><<<nblocks_phase, GK_POS_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->grid, *conf_rng, vmap->local_vel, *phase_rng, up->ffloor, up->ffloor_fac, up->cellav_fac,
      up->mass, geom->geo_int.bmag->on_dev, geom->geo_int.jacobtot->on_dev,
      geom->geo_int.jacobtot_inv->on_dev, vmap->vmap->on_dev, vmap->jacobvel->on_dev,
      up->shiftedf->on_dev, distf->on_dev, m0->on_dev, delta_m0->on_dev
    );
    gk_pos_scalef_ker<3><<<nblocks_phase, GK_POS_THREADS, 0, gkyl_cu_active_stream()>>>(
      *conf_rng, *phase_rng, up->shiftedf->on_dev, m0->on_dev, delta_m0->on_dev, distf->on_dev
    );
    gk_pos_m0fix_ker<3><<<nblocks_conf, GK_POS_THREADS, 0, gkyl_cu_active_stream()>>>(
      *conf_rng, up->shiftedf->on_dev, m0->on_dev, delta_m0->on_dev
    );
  }
  return true;
}

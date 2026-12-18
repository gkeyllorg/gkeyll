/* -*- c++ -*- */

extern "C" {
#include <gkyl_positivity_shift_gyrokinetic.h>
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

#include <gkyl_segmented_reduce_cu_priv.h>

// Largest number of conf-space coefficients (p=2 3x serendipity).
enum { POS_SHIFT_GK_MAX_CBASIS = 20 };

// Shift f to the floor in each phase-space cell and sum, in each conf-space cell (segment), the
// density after the shift (acc[0, nc)), the density before it (acc[nc, 2nc)) and the number of
// cells whose shift could not be rescaled locally (acc[2nc]). The floor is read-only here; the max
// of f's 0th coefficient after the shift goes to max_dev, from which the next floor is set.
struct pos_shift_gk_op {
  struct gkyl_positivity_shift_gyrokinetic_kernels *kernels;
  struct gkyl_rect_grid grid;
  struct gkyl_range conf_rng, vel_rng, phase_rng;
  double mass;
  const double *ffloor;
  double *max_dev;
  const struct gkyl_array *bmag, *jacobtot, *jacobtot_inv, *vmap, *jacobvel;
  struct gkyl_array *distf, *m0, *delta_m0, *shiftedf;

  struct seg_ctx {
    int cidx[GKYL_MAX_CDIM]; // Conf-space index.
    long clin; // Conf-space linear index.
    const double *bmag_c, *jacobtot_c, *jacobtot_inv_c; // Geometry of the cell.
  };

  __device__ seg_ctx segment(long seg) const
  {
    seg_ctx ctx;
    gkyl_sub_range_inv_idx(&conf_rng, seg, ctx.cidx);
    ctx.clin = gkyl_range_idx(&conf_rng, ctx.cidx);
    ctx.bmag_c = (const double *)gkyl_array_cfetch(bmag, ctx.clin);
    ctx.jacobtot_c = (const double *)gkyl_array_cfetch(jacobtot, ctx.clin);
    ctx.jacobtot_inv_c = (const double *)gkyl_array_cfetch(jacobtot_inv, ctx.clin);
    return ctx;
  }

  __device__ void accumulate(const seg_ctx &ctx, long vel, double *acc) const
  {
    int cdim = conf_rng.ndim, pidx[GKYL_MAX_DIM];
    seg_reduce_phase_idx(&phase_rng, cdim, ctx.cidx, vel, pidx);
    long plin = gkyl_range_idx(&phase_rng, pidx);
    const double *vmap_c =
      (const double *)gkyl_array_cfetch(vmap, gkyl_range_idx(&vel_rng, pidx + cdim));
    const double *jacobvel_c = (const double *)gkyl_array_cfetch(jacobvel, plin);
    double *distf_c = (double *)gkyl_array_fetch(distf, plin);
    int nc = m0->ncomp;

    // Density of this cell before the shift.
    double m0_old[POS_SHIFT_GK_MAX_CBASIS] = {0.0};
    kernels->m0(grid.dx, vmap_c, mass, 0.0, ctx.bmag_c, NULL, distf_c, m0_old);
    for (int k = 0; k < nc; ++k) {
      acc[nc + k] += m0_old[k];
    }

    // Shift f itself (divided by jacobtot and jacobvel), then restore the factors.
    kernels->conf_phase_mul_op(ctx.jacobtot_inv_c, distf_c, distf_c);
    for (int k = 0; k < distf->ncomp; ++k) {
      distf_c[k] /= jacobvel_c[0];
    }
    bool shifted = kernels->shift(ffloor[0], distf_c);
    kernels->conf_phase_mul_op(ctx.jacobtot_c, distf_c, distf_c);
    for (int k = 0; k < distf->ncomp; ++k) {
      distf_c[k] *= jacobvel_c[0];
    }

    if (shifted) {
      double m0_new[POS_SHIFT_GK_MAX_CBASIS] = {0.0};
      kernels->m0(grid.dx, vmap_c, mass, 0.0, ctx.bmag_c, NULL, distf_c, m0_new);
      if (m0_old[0] > 0.0 && m0_new[0] > 0.0) {
        // Rescale f in this cell so it keeps the same cell-averaged density.
        double m0ratio = m0_old[0] / m0_new[0];
        for (int k = 0; k < distf->ncomp; ++k) {
          distf_c[k] *= m0ratio;
        }
        for (int k = 0; k < nc; ++k) {
          acc[k] += m0ratio * m0_new[k];
        }
      } else {
        for (int k = 0; k < nc; ++k) {
          acc[k] += m0_new[k];
        }
        acc[2 * nc] += 1.0; // The conf-space cell is rescaled later (scalef kernel).
      }
    } else {
      for (int k = 0; k < nc; ++k) {
        acc[k] += m0_old[k];
      }
    }

    // Exact, so the result does not depend on the order of the updates.
    pos_shift_atomicMax_double(max_dev, distf_c[0]);
  }

  __device__ void write(const seg_ctx &ctx, int comp, double value) const
  {
    int nc = m0->ncomp;
    if (comp < nc) {
      ((double *)gkyl_array_fetch(m0, ctx.clin))[comp] = value;
    } else if (comp < 2 * nc) {
      ((double *)gkyl_array_fetch(delta_m0, ctx.clin))[comp - nc] = value;
    } else {
      *(int *)gkyl_array_fetch(shiftedf, ctx.clin) = value > 0.0;
    }
  }
};

// Set the floor from the max of f once every phase-space cell has used the old floor (as the CPU
// does), and reset the max for the next call.
__global__ static void
pos_shift_gk_set_floor_cu_ker(double *ffloor, double *max_dev, double ffloor_fac, double cellav_fac)
{
  ffloor[0] = ffloor_fac * max_dev[0] * cellav_fac;
  max_dev[0] = -DBL_MAX;
}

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

void
gkyl_positivity_shift_gyrokinetic_advance_cu(
  gkyl_positivity_shift_gyrokinetic *up, const struct gkyl_range *conf_rng,
  const struct gkyl_range *phase_rng, struct gkyl_array *GKYL_RESTRICT distf,
  struct gkyl_array *GKYL_RESTRICT m0, struct gkyl_array *GKYL_RESTRICT delta_m0
)
{
  int nblocks_phase = phase_rng->nblocks, nthreads_phase = phase_rng->nthreads;
  int nblocks_conf = conf_rng->nblocks, nthreads_conf = conf_rng->nthreads;

  // Shift f if needed, scale f locally if its local M0 was >0, and compute the new and old M0
  // and shiftedf in every cell of conf_rng (so they need no clearing).
  struct pos_shift_gk_op op = {
    up->kernels,
    up->grid,
    *conf_rng,
    up->vel_map->local_vel,
    *phase_rng,
    up->mass,
    up->ffloor,
    up->max_dev,
    up->gk_geom->geo_int.bmag->on_dev,
    up->gk_geom->geo_int.jacobtot->on_dev,
    up->gk_geom->geo_int.jacobtot_inv->on_dev,
    up->vel_map->vmap->on_dev,
    up->vel_map->jacobvel->on_dev,
    distf->on_dev,
    m0->on_dev,
    delta_m0->on_dev,
    up->shiftedf->on_dev
  };
  long num_vel = seg_reduce_num_vel(phase_rng, conf_rng->ndim);
  seg_reduce_sum<2 * POS_SHIFT_GK_MAX_CBASIS + 1>(
    up->red, op, conf_rng->volume, num_vel, 2 * m0->ncomp + 1
  );
  pos_shift_gk_set_floor_cu_ker<<<1, 1>>>(up->ffloor, up->max_dev, up->ffloor_fac, up->cellav_fac);

  // If a shift took place, rescale f so it keeps the same M0.
  gkyl_positivity_shift_gyrokinetic_advance_scalef_cu_ker<<<nblocks_phase, nthreads_phase>>>(
    up->kernels, *conf_rng, *phase_rng, up->shiftedf->on_dev, m0->on_dev, delta_m0->on_dev,
    distf->on_dev
  );

  // Ensure m0 and delta_m0 are correct based on whether a shift took place.
  gkyl_positivity_shift_gyrokinetic_advance_m0fix_cu_ker<<<nblocks_conf, nthreads_conf>>>(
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

void
gkyl_positivity_shift_gyrokinetic_quasineutrality_scale_cu(
  gkyl_positivity_shift_gyrokinetic *up, const struct gkyl_range *conf_rng,
  const struct gkyl_range *phase_rng, const struct gkyl_array *GKYL_RESTRICT delta_m0s,
  const struct gkyl_array *GKYL_RESTRICT delta_m0s_tot,
  const struct gkyl_array *GKYL_RESTRICT delta_m0r_tot, const struct gkyl_array *GKYL_RESTRICT m0s,
  struct gkyl_array *GKYL_RESTRICT fs
)
{
  int nblocks = phase_rng->nblocks, nthreads = phase_rng->nthreads;
  gkyl_positivity_shift_gyrokinetic_quasineutrily_scale_cu_ker<<<nblocks, nthreads>>>(
    up->kernels, *conf_rng, *phase_rng, delta_m0s->on_dev, delta_m0s_tot->on_dev,
    delta_m0r_tot->on_dev, m0s->on_dev, fs->on_dev
  );
}

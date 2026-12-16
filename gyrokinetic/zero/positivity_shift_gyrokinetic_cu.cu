/* -*- c++ -*- */

extern "C" {
#include <gkyl_positivity_shift_gyrokinetic.h>
#include <gkyl_positivity_shift_gyrokinetic_priv.h>
#include <gkyl_positivity_shift_gyrokinetic_drag_priv.h>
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
      kernels->int_four_moments = pos_shift_gk_int_four_moments_ser[pdim - 2];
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

    // Shift f if needed.
    bool shifted_node = false;

    // Divide by jacobtot and jacobvel so that we are shifting just f.
    kers->conf_phase_mul_op(jacobtot_inv_c, distf_c, distf_c);
    for (int k = 0; k < distf->ncomp; k++) {
      distf_c[k] /= jacobvel_c[0];
    }
    // Shift f to enforce positivity if needed.
    shifted_node = kers->shift(ffloor[0], distf_c);
    // Multiply by jacobtot and jacobvel to compute M0.
    kers->conf_phase_mul_op(jacobtot_c, distf_c, distf_c);
    for (int k = 0; k < distf->ncomp; k++) {
      distf_c[k] *= jacobvel_c[0];
    }

    if (shifted_node) {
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

void
gkyl_positivity_shift_gyrokinetic_advance_cu(
  gkyl_positivity_shift_gyrokinetic *up, const struct gkyl_range *conf_rng,
  const struct gkyl_range *phase_rng, struct gkyl_array *GKYL_RESTRICT distf,
  struct gkyl_array *GKYL_RESTRICT m0, struct gkyl_array *GKYL_RESTRICT delta_m0
)
{
  int nblocks_phase = phase_rng->nblocks, nthreads_phase = phase_rng->nthreads;
  int nblocks_conf = conf_rng->nblocks, nthreads_conf = conf_rng->nthreads;

  gkyl_array_clear_range(m0, 0.0, conf_rng);
  gkyl_array_clear_range(delta_m0, 0.0, conf_rng);

  // Set shiftedf boolean (int) to 0s.
  gkyl_positivity_shift_gyrokinetic_advance_int_array_clear_cu_ker<<<nblocks_conf, nthreads_conf>>>(
    up->shiftedf->on_dev, 0
  );

  // Shift f is needed & scale f locally if initial local contribution to M0 was >0.
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  long num_vel = 1;
  for (int d = conf_rng->ndim; d < phase_rng->ndim; ++d) {
    num_vel *= phase_rng->upper[d] - phase_rng->lower[d] + 1;
  }
  pos_shift_gk_deterministic_cu_ker<<<conf_rng->volume, POS_SHIFT_GK_BLOCK_SIZE>>>(
    up->kernels, up->grid, *conf_rng, up->vel_map->local_vel, *phase_rng, up->ffloor, up->mass,
    up->gk_geom->geo_int.bmag->on_dev, up->gk_geom->geo_int.jacobtot->on_dev,
    up->gk_geom->geo_int.jacobtot_inv->on_dev, up->vel_map->vmap->on_dev,
    up->vel_map->jacobvel->on_dev, up->shiftedf->on_dev, distf->on_dev, m0->on_dev,
    delta_m0->on_dev, up->max_buffer_dev, num_vel
  );
  pos_shift_gk_update_floor_cu_ker<<<1, 1>>>(
    up->ffloor, up->max_buffer_dev, conf_rng->volume, up->ffloor_fac, up->cellav_fac
  );
#else
  gkyl_positivity_shift_gyrokinetic_advance_shift_cu_ker<<<nblocks_phase, nthreads_phase>>>(
    up->kernels, up->grid, *conf_rng, up->vel_map->local_vel, *phase_rng, up->ffloor,
    up->ffloor_fac, up->cellav_fac, up->mass, up->gk_geom->geo_int.bmag->on_dev,
    up->gk_geom->geo_int.jacobtot->on_dev, up->gk_geom->geo_int.jacobtot_inv->on_dev,
    up->vel_map->vmap->on_dev, up->vel_map->jacobvel->on_dev, up->shiftedf->on_dev, distf->on_dev,
    m0->on_dev, delta_m0->on_dev
  );
#endif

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

// Each destination gathers its retained polynomial and up to two incoming polynomials.
__device__ static void
pos_shift_gk_drag_gather(
  const struct gkyl_range *phase_rng, const struct gkyl_range *vel_rng, int *pidx, int cdim,
  int dir, double flow, double alpha_dt, const struct gkyl_array *vmap,
  const struct gkyl_array *distf, struct gkyl_array *buffer
)
{
  int *vidx = &pidx[cdim];
  int origin = vidx[dir];
  double *next = (double *)gkyl_array_fetch(buffer, gkyl_range_idx(phase_rng, pidx));
  const int offsets[] = {0, -1, 1};
  for (int side : offsets) {
    vidx[dir] = origin + side;
    if (vidx[dir] < vel_rng->lower[dir] || vidx[dir] > vel_rng->upper[dir]) {
      continue;
    }
    const double *map = (const double *)gkyl_array_cfetch(vmap, gkyl_range_idx(vel_rng, vidx));
    const double *fc = (const double *)gkyl_array_cfetch(distf, gkyl_range_idx(phase_rng, pidx));
    int step = 0;
    double rate = pos_shift_gk_outflow(
      map, dir, flow, vidx[dir], vel_rng->lower[dir], vel_rng->upper[dir], &step
    );
    double fraction = fc[0] != 0.0 ? fmin(1.0, alpha_dt * rate) : 0.0;
    if (side == 0) {
      for (unsigned k = 0; k < distf->ncomp; ++k) {
        next[k] = (1.0 - fraction) * fc[k];
      }
    } else if (step == -side && fraction > 0.0) {
      for (unsigned k = 0; k < distf->ncomp; ++k) {
        next[k] += fraction * fc[k];
      }
    }
  }
}

__global__ static void
pos_shift_gk_drag_cu_ker(
  const struct gkyl_positivity_shift_gyrokinetic_kernels *kernels, struct gkyl_rect_grid grid,
  double mass, struct gkyl_range conf_rng, struct gkyl_range phase_rng, struct gkyl_range vel_rng,
  const struct gkyl_array *bmag, const struct gkyl_array *vmap,
  const struct gkyl_array *shifted_moms, const struct gkyl_array *injected_moms,
  struct gkyl_array *deltaf, struct gkyl_array *distf, struct gkyl_array *buffer
)
{
  // A block owns the velocity stencil of one configuration cell throughout both sweeps.
  int pidx[GKYL_MAX_DIM];
  gkyl_sub_range_inv_idx(&conf_rng, blockIdx.x, pidx);
  long clin = gkyl_range_idx(&conf_rng, pidx);
  const double *shifted = (const double *)gkyl_array_cfetch(shifted_moms, clin);
  if (!(shifted[0] > 0.0)) {
    return;
  }
  const double *injected = (const double *)gkyl_array_cfetch(injected_moms, clin);
  const double *bmag_c = (const double *)gkyl_array_cfetch(bmag, clin);
  int *vidx = &pidx[conf_rng.ndim];
  int lane = threadIdx.x;
  extern __shared__ double loss[];
  double *outflow = loss + blockDim.x;
  for (int dir = 0; dir < vel_rng.ndim; ++dir) {
    double excess = injected[2 + dir];
    if (!(excess > 32.0 * DBL_EPSILON * fabs(shifted[2 + dir]))) {
      continue;
    }
    double flow = dir == 0 ? shifted[1] / shifted[0] : 0.0;
    double energy_loss = 0.0, max_outflow = 0.0;
    for (long i = lane; i < vel_rng.volume; i += blockDim.x) {
      gkyl_sub_range_inv_idx(&vel_rng, i, vidx);
      const double *fc = (const double *)gkyl_array_cfetch(distf, gkyl_range_idx(&phase_rng, pidx));
      pos_shift_gk_drag_response(
        kernels, &grid, mass, bmag_c, &vel_rng, vmap, vidx, dir, flow, fc, &energy_loss,
        &max_outflow
      );
    }
    loss[lane] = energy_loss;
    outflow[lane] = max_outflow;
    __syncthreads();
    for (int active = blockDim.x; active > 1; active = (active + 1) / 2) {
      int stride = (active + 1) / 2;
      if (lane < active - stride) {
        loss[lane] += loss[lane + stride];
        outflow[lane] = fmax(outflow[lane], outflow[lane + stride]);
      }
      __syncthreads();
    }
    double total_loss = loss[0], peak = outflow[0];
    // Finish reading the reduction before its storage is reused by the next direction.
    __syncthreads();
    if (!(total_loss > 0.0 && peak > 0.0)) {
      continue;
    }
    double alpha_dt = fmin(excess / total_loss, 1.0 / peak);
    for (long i = lane; i < vel_rng.volume; i += blockDim.x) {
      gkyl_sub_range_inv_idx(&vel_rng, i, vidx);
      pos_shift_gk_drag_gather(
        &phase_rng, &vel_rng, pidx, conf_rng.ndim, dir, flow, alpha_dt, vmap, distf, buffer
      );
    }
    // All neighbor reads must finish before replacing any donor polynomial.
    __syncthreads();
    for (long i = lane; i < vel_rng.volume; i += blockDim.x) {
      gkyl_sub_range_inv_idx(&vel_rng, i, vidx);
      long plin = gkyl_range_idx(&phase_rng, pidx);
      const double *next = (const double *)gkyl_array_cfetch(buffer, plin);
      double *fc = (double *)gkyl_array_fetch(distf, plin);
      double *df = (double *)gkyl_array_fetch(deltaf, plin);
      for (unsigned k = 0; k < distf->ncomp; ++k) {
        df[k] += next[k] - fc[k];
        fc[k] = next[k];
      }
    }
    __syncthreads();
  }
}

void
gkyl_positivity_shift_gyrokinetic_drag_cu(
  gkyl_positivity_shift_gyrokinetic *up, const struct gkyl_range *conf_rng,
  const struct gkyl_range *phase_rng, struct gkyl_array *deltaf, struct gkyl_array *distf,
  struct gkyl_array *buffer
)
{
  long num_vel = up->vel_map->local_vel.volume;
  if (conf_rng->volume == 0 || num_vel == 0) {
    return;
  }
  int nthreads = num_vel < phase_rng->nthreads ? (int)num_vel : phase_rng->nthreads;
  size_t shared_bytes = 2 * nthreads * sizeof(double);
  pos_shift_gk_drag_cu_ker<<<conf_rng->volume, nthreads, shared_bytes>>>(
    up->kernels, up->grid, up->mass, *conf_rng, *phase_rng, up->vel_map->local_vel,
    up->gk_geom->geo_corn.bmag->on_dev, up->vel_map->vmap->on_dev, up->shifted_moms->on_dev,
    up->injected_moms->on_dev, deltaf->on_dev, distf->on_dev, buffer->on_dev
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

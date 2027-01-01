/* -*- c++ -*- */

#include <math.h>
#include <time.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_calc_em_vars.h>
#include <gkyl_dg_calc_em_vars_priv.h>
#include <gkyl_util.h>
}

__global__ void
gkyl_dg_calc_em_vars_limiter_cu_kernel(
  struct gkyl_dg_calc_em_vars *up, struct gkyl_range conf_range, struct gkyl_array *em
)
{
  int idxc[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idxc);
    em_vars_limiter_cell(up, &conf_range, idxc, em);
  }
}

__global__ void
gkyl_dg_calc_em_vars_divide_vol_cu_kernel(
  struct gkyl_dg_calc_em_vars *up, struct gkyl_range mem_range, const struct gkyl_array *em
)
{
  int idxc[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < mem_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&mem_range, linc1, idxc);
    long loc = gkyl_range_idx(&mem_range, idxc);
    em_vars_divide_vol_cell(
      up, (const double *)gkyl_array_cfetch(up->vol_nodal, loc),
      (const double *)gkyl_array_cfetch(em, loc), (double *)gkyl_array_fetch(up->q, loc)
    );
  }
}

__global__ void
gkyl_dg_calc_em_vars_limiter_vol_cu_kernel(
  struct gkyl_dg_calc_em_vars *up, struct gkyl_range conf_range, struct gkyl_array *em
)
{
  int idxc[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idxc);
    em_vars_limiter_vol_cell(up, &conf_range, idxc, em);
  }
}

// Host-side wrapper for slope limiter of em variables
void
gkyl_dg_calc_em_vars_limiter_cu(
  struct gkyl_dg_calc_em_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *em
)
{
  int nblocks = conf_range->nblocks;
  int nthreads = conf_range->nthreads;
  if (up->vol_nodal) {
    // The field divided by the volume element, in the cells of the limiter and their neighbors.
    assert(em->ncomp == up->q->ncomp);
    gkyl_dg_calc_em_vars_divide_vol_cu_kernel<<<up->mem_range.nblocks, up->mem_range.nthreads>>>(
      up->on_dev, up->mem_range, em->on_dev
    );
    gkyl_dg_calc_em_vars_limiter_vol_cu_kernel<<<nblocks, nthreads>>>(
      up->on_dev, *conf_range, em->on_dev
    );
    return;
  }
  gkyl_dg_calc_em_vars_limiter_cu_kernel<<<nblocks, nthreads>>>(up->on_dev, *conf_range, em->on_dev);
}

// CUDA kernel to set device pointers to em vars kernel functions
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_calc_em_vars_set_cu_dev_ptrs(struct gkyl_dg_calc_em_vars *up, int cdim, bool has_vol)
{
  if (has_vol) {
    up->to_nodal = em_to_nodal_kernels[cdim - 1];
    up->to_modal = em_to_modal_kernels[cdim - 1];
  }
  for (int d = 0; d < cdim; ++d) {
    up->em_limiter[d] = em_limiter_kernels[d][cdim - 1];
  }
}

gkyl_dg_calc_em_vars *
gkyl_dg_calc_em_vars_cu_dev_inew(const struct gkyl_dg_calc_em_vars_inp *inp)
{
  const struct gkyl_basis *cbasis = inp->cbasis;
  const struct gkyl_range *mem_range = inp->mem_range;
  double limiter_fac = inp->limiter_fac;
  struct gkyl_dg_calc_em_vars *up =
    (struct gkyl_dg_calc_em_vars *)gkyl_malloc(sizeof(gkyl_dg_calc_em_vars));

  int nc = cbasis->num_basis;
  int cdim = cbasis->ndim;
  assert(cbasis->poly_order == 1 && inp->node_geom->center);
  assert(8 * nc <= DG_CALC_EM_VARS_LIMITER_MAX_NCOMP);
  up->cdim = cdim;
  up->mem_range = *mem_range;

  up->c = inp->c;
  // The device copy of the updater holds the device arrays; the host updater holds the arrays.
  struct gkyl_array *center_frame_ho = gkyl_array_acquire(inp->node_geom->center);
  up->center_frame = center_frame_ho->on_dev;
  up->center_stride = inp->node_geom->stride;
  struct gkyl_array *vol_nodal_ho = 0, *q_ho = 0;
  if (inp->vol_nodal) {
    assert(inp->vol_nodal->ncomp == 1 << cdim);
    vol_nodal_ho = gkyl_array_acquire(inp->vol_nodal);
    q_ho = gkyl_array_cu_dev_new(GKYL_DOUBLE, 8 * nc, mem_range->volume);
  }
  up->vol_nodal = vol_nodal_ho ? vol_nodal_ho->on_dev : 0;
  up->q = q_ho ? q_ho->on_dev : 0;

  // Limiter factor for relationship between slopes and cell average differences
  // By default, this factor is 1/sqrt(3) because cell_avg(f) = f0/sqrt(2^cdim)
  // and a cell slope estimate from two adjacent cells is (for the x variation):
  // integral(psi_1 [cell_avg(f_{i+1}) - cell_avg(f_{i})]*x) = sqrt(2^cdim)/sqrt(3)*[cell_avg(f_{i+1}) - cell_avg(f_{i})]
  // where psi_1 is the x cell slope basis in our orthonormal expansion psi_1 = sqrt(3)/sqrt(2^cdim)*x
  // This factor can be made smaller (larger) to increase (decrease) the diffusion from the slope limiter
  if (limiter_fac == 0.0) {
    up->limiter_fac = 0.5773502691896258;
  } else {
    up->limiter_fac = limiter_fac;
  }

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  struct gkyl_dg_calc_em_vars *up_cu =
    (struct gkyl_dg_calc_em_vars *)gkyl_cu_malloc(sizeof(gkyl_dg_calc_em_vars));
  gkyl_cu_memcpy(up_cu, up, sizeof(gkyl_dg_calc_em_vars), GKYL_CU_MEMCPY_H2D);

  dg_calc_em_vars_set_cu_dev_ptrs<<<1, 1>>>(up_cu, cdim, vol_nodal_ho != 0);

  // set parent on_dev pointer
  up->on_dev = up_cu;

  up->center_frame = center_frame_ho;
  up->vol_nodal = vol_nodal_ho;
  up->q = q_ho;

  return up;
}

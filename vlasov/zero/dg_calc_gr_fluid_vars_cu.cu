/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_calc_gr_fluid_vars.h>
#include <gkyl_dg_calc_gr_fluid_vars_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_euler_priv.h>
#include <gkyl_wv_gr_mhd_priv.h>
}

#include <cassert>

// Every kernel has one thread per configuration cell.

__global__ static void
gkyl_dg_calc_gr_fluid_vars_advance_cu_kernel(
  const struct gkyl_dg_calc_gr_fluid_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    if (!gkyl_dg_array_mask_eval_idx_ker(up->mask, idx)) {
      continue;
    }
    long loc = gkyl_range_idx(&conf_range, idx);
    gr_fluid_vars_advance_cell(
      up, (const struct gkyl_gr_node_geom *)gkyl_array_cfetch(up->vol_gr_geom, loc),
      (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, loc),
      (const double *)gkyl_array_cfetch(fluid, loc), (double *)gkyl_array_fetch(prim, loc)
    );
  }
}

void
gkyl_dg_calc_gr_fluid_vars_advance_cu(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  gkyl_dg_calc_gr_fluid_vars_advance_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, prim->on_dev
  );
}

__global__ static void
gkyl_dg_calc_gr_fluid_vars_prim_out_cu_kernel(
  const struct gkyl_dg_calc_gr_fluid_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    if (!gkyl_dg_array_mask_eval_idx_ker(up->mask, idx)) {
      gr_fluid_vars_zero_cell(prim_out->ncomp, (double *)gkyl_array_fetch(prim_out, loc));
      continue;
    }
    gr_fluid_vars_prim_out_cell(
      up, (const struct gkyl_gr_node_geom *)gkyl_array_cfetch(up->vol_gr_geom, loc),
      (const double *)gkyl_array_cfetch(fluid, loc), (double *)gkyl_array_fetch(prim_out, loc)
    );
  }
}

void
gkyl_dg_calc_gr_fluid_vars_prim_out_cu(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  gkyl_dg_calc_gr_fluid_vars_prim_out_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, prim_out->on_dev
  );
}

__global__ static void
gkyl_dg_calc_gr_fluid_vars_integrated_cu_kernel(
  const struct gkyl_dg_calc_gr_fluid_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *integ
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    if (!gkyl_dg_array_mask_eval_idx_ker(up->mask, idx)) {
      gr_fluid_vars_zero_cell(integ->ncomp, (double *)gkyl_array_fetch(integ, loc));
      continue;
    }
    gr_fluid_vars_integrated_cell(
      up, (const struct gkyl_gr_node_geom *)gkyl_array_cfetch(up->vol_gr_geom, loc),
      (const double *)gkyl_array_cfetch(fluid, loc), (double *)gkyl_array_fetch(integ, loc)
    );
  }
}

void
gkyl_dg_calc_gr_fluid_vars_integrated_cu(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *integ
)
{
  gkyl_dg_calc_gr_fluid_vars_integrated_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, integ->on_dev
  );
}

__global__ static void
gkyl_dg_calc_gr_fluid_vars_max_speed_cu_kernel(
  const struct gkyl_dg_calc_gr_fluid_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *speed
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    double *s = (double *)gkyl_array_fetch(speed, loc);
    if (!gkyl_dg_array_mask_eval_idx_ker(up->mask, idx)) {
      gr_fluid_vars_zero_cell(1, s);
      continue;
    }
    s[0] = gr_fluid_vars_max_speed_cell(
      up, (const struct gkyl_gr_node_geom *)gkyl_array_cfetch(up->vol_gr_geom, loc),
      (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, loc),
      (const double *)gkyl_array_cfetch(fluid, loc)
    );
  }
}

void
gkyl_dg_calc_gr_fluid_vars_max_speed_cu(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *speed
)
{
  gkyl_dg_calc_gr_fluid_vars_max_speed_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, speed->on_dev
  );
}

__global__ static void
gkyl_dg_calc_gr_fluid_vars_eqn_source_cu_kernel(
  const struct gkyl_dg_calc_gr_fluid_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *rhs
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    if (!gkyl_dg_array_mask_eval_idx_ker(up->mask, idx)) {
      continue;
    }
    long loc = gkyl_range_idx(&conf_range, idx);
    gr_fluid_vars_eqn_source_cell(
      up, (const double *)gkyl_array_cfetch(fluid, loc), (double *)gkyl_array_fetch(rhs, loc)
    );
  }
}

void
gkyl_dg_calc_gr_fluid_vars_eqn_source_cu(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *rhs
)
{
  gkyl_dg_calc_gr_fluid_vars_eqn_source_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, rhs->on_dev
  );
}

__global__ static void
gkyl_dg_calc_gr_fluid_vars_set_cu_dev_ptrs(struct gkyl_dg_calc_gr_fluid_vars *up)
{
  gr_fluid_vars_set_kernels(up);
}

struct gkyl_dg_calc_gr_fluid_vars *
gkyl_dg_calc_gr_fluid_vars_cu_dev_inew(const struct gkyl_dg_calc_gr_fluid_vars_inp *inp)
{
  struct gkyl_dg_calc_gr_fluid_vars *up =
    (struct gkyl_dg_calc_gr_fluid_vars *)gkyl_malloc(sizeof(*up));
  gr_fluid_vars_set(up, inp);
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // The device copy holds the device pointers of the arrays of the node geometry and the equation of
  // state of the device copy of the equation object (its tables in device memory).
  assert(gkyl_wv_eqn_is_cu_dev(inp->wv_eqn));
  struct gkyl_dg_calc_gr_fluid_vars up_dev = *up;
  up_dev.wv_eqn = inp->wv_eqn->on_dev;
  if (up->sys == DG_CALC_GR_FLUID_VARS_EULER) {
    up_dev.eos = container_of(inp->wv_eqn, struct wv_gr_euler, sr.eqn)->sr.eos_dev;
  } else if (up->sys == DG_CALC_GR_FLUID_VARS_MHD) {
    up_dev.eos = container_of(inp->wv_eqn, struct wv_gr_mhd, sr.eqn)->sr.eos_dev;
  }
  up_dev.vol_gr_geom = up->vol_gr_geom->on_dev;
  up_dev.vol_map = up->vol_map->on_dev;
  struct gkyl_dg_array_mask_inp mask_inp = {GKYL_DG_ARRAY_MASK_NONE, true};
  mask_inp.use_gpu = true;
  up->mask = inp->mask ? gkyl_dg_array_mask_acquire(inp->mask) : gkyl_dg_array_mask_new(mask_inp);
  up_dev.mask = up->mask->on_dev;
  struct gkyl_dg_calc_gr_fluid_vars *up_cu =
    (struct gkyl_dg_calc_gr_fluid_vars *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, &up_dev, sizeof(up_dev), GKYL_CU_MEMCPY_H2D);
  gkyl_dg_calc_gr_fluid_vars_set_cu_dev_ptrs<<<1, 1>>>(up_cu);

  up->on_dev = up_cu;
  return up;
}

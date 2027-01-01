/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_calc_mhd_vars.h>
#include <gkyl_dg_calc_mhd_vars_priv.h>
#include <gkyl_util.h>
}

__global__ static void
gkyl_dg_calc_mhd_vars_advance_cu_kernel(
  const struct gkyl_dg_calc_mhd_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    mhd_vars_advance_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      (const double *)gkyl_array_cfetch(fluid, loc), (double *)gkyl_array_fetch(prim, loc)
    );
  }
}

void
gkyl_dg_calc_mhd_vars_advance_cu(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  gkyl_dg_calc_mhd_vars_advance_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, prim->on_dev
  );
}

__global__ static void
gkyl_dg_calc_mhd_vars_max_speed_cu_kernel(
  const struct gkyl_dg_calc_mhd_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *speed
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    double *s = (double *)gkyl_array_fetch(speed, loc);
    s[0] = mhd_vars_max_speed_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      (const double *)gkyl_array_cfetch(fluid, loc)
    );
  }
}

void
gkyl_dg_calc_mhd_vars_max_speed_cu(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *speed
)
{
  gkyl_dg_calc_mhd_vars_max_speed_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, speed->on_dev
  );
}

__global__ static void
gkyl_dg_calc_mhd_vars_eqn_source_cu_kernel(
  const struct gkyl_dg_calc_mhd_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *rhs
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    mhd_vars_eqn_source_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      (const double *)gkyl_array_cfetch(fluid, loc), (double *)gkyl_array_fetch(rhs, loc)
    );
  }
}

void
gkyl_dg_calc_mhd_vars_eqn_source_cu(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *rhs
)
{
  gkyl_dg_calc_mhd_vars_eqn_source_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, rhs->on_dev
  );
}

__global__ static void
gkyl_dg_calc_mhd_vars_prim_out_cu_kernel(
  const struct gkyl_dg_calc_mhd_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    mhd_vars_prim_out_cell(
      up, (const double *)gkyl_array_cfetch(fluid, loc), (double *)gkyl_array_fetch(prim_out, loc)
    );
  }
}

void
gkyl_dg_calc_mhd_vars_prim_out_cu(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  gkyl_dg_calc_mhd_vars_prim_out_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, prim_out->on_dev
  );
}

__global__ static void
dg_calc_mhd_vars_set_cu_dev_ptrs(struct gkyl_dg_calc_mhd_vars *up, int cdim)
{
  up->to_nodal = mhd_vars_to_nodal_kernels[cdim - 1];
  up->to_modal = mhd_vars_to_modal_kernels[cdim - 1];
  dg_calc_mhd_vars_set_funcs(up);
}

struct gkyl_dg_calc_mhd_vars *
gkyl_dg_calc_mhd_vars_cu_dev_inew(const struct gkyl_dg_calc_mhd_vars_inp *inp)
{
  struct gkyl_dg_calc_mhd_vars *up = (struct gkyl_dg_calc_mhd_vars *)gkyl_malloc(sizeof(*up));
  dg_calc_mhd_vars_set(up, inp);
  up->wv_eqn = gkyl_wv_eqn_acquire(inp->wv_eqn);
  up->to_nodal = 0;
  up->to_modal = 0;
  up->speed_func = 0;
  up->prim_func = 0;
  up->vol_map = gkyl_array_acquire(inp->node_geom->vol_map);
  up->map_stride = inp->node_geom->map_stride;
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // The device copy reads the equation of state whose tables are in device memory (SR).
  struct gkyl_dg_calc_mhd_vars up_dev = *up;
  up_dev.wv_eqn = inp->wv_eqn->on_dev;
  up_dev.vol_map = up->vol_map->on_dev;
  if (up->is_sr) {
    up_dev.eos = container_of(inp->wv_eqn, struct wv_sr_mhd, eqn)->eos_dev;
  }
  struct gkyl_dg_calc_mhd_vars *up_cu =
    (struct gkyl_dg_calc_mhd_vars *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, &up_dev, sizeof(up_dev), GKYL_CU_MEMCPY_H2D);
  dg_calc_mhd_vars_set_cu_dev_ptrs<<<1, 1>>>(up_cu, inp->cbasis->ndim);

  up->on_dev = up_cu;
  return up;
}

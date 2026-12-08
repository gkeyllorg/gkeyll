/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_calc_sr_ultra_rel_fluid_vars.h>
#include <gkyl_dg_calc_sr_ultra_rel_fluid_vars_priv.h>
#include <gkyl_util.h>
}

// Every kernel has one thread per configuration cell.

__global__ static void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance_cu_kernel(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    sr_ultra_rel_fluid_vars_advance_cell(
      up, (const double *)gkyl_array_cfetch(fluid, loc), (double *)gkyl_array_fetch(prim, loc)
    );
  }
}

void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance_cu(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance_cu_kernel<<<
    conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, prim->on_dev
  );
}

__global__ static void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_prim_out_cu_kernel(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    sr_ultra_rel_fluid_vars_prim_out_cell(
      up, (const double *)gkyl_array_cfetch(fluid, loc), (double *)gkyl_array_fetch(prim_out, loc)
    );
  }
}

void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_prim_out_cu(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_prim_out_cu_kernel<<<
    conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, prim_out->on_dev
  );
}

__global__ static void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_positivity_cu_kernel(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, struct gkyl_range conf_range, double eps,
  struct gkyl_array *fluid
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    up->positivity(eps, (double *)gkyl_array_fetch(fluid, loc));
  }
}

void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_positivity_cu(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  double eps, struct gkyl_array *fluid
)
{
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_positivity_cu_kernel<<<
    conf_range->nblocks, conf_range->nthreads>>>(up->on_dev, *conf_range, eps, fluid->on_dev);
}

__global__ static void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter_cu_kernel(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, struct gkyl_range conf_range,
  struct gkyl_array *fluid
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    sr_ultra_rel_fluid_vars_limiter_cell(up, &conf_range, idx, fluid);
  }
}

void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter_cu(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  struct gkyl_array *fluid
)
{
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter_cu_kernel<<<
    conf_range->nblocks, conf_range->nthreads>>>(up->on_dev, *conf_range, fluid->on_dev);
}

__global__ static void
dg_calc_sr_ultra_rel_fluid_vars_set_cu_dev_ptrs(
  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, int cdim
)
{
  up->to_nodal = sr_ultra_rel_fluid_vars_to_nodal_kernels[cdim - 1];
  up->to_modal = sr_ultra_rel_fluid_vars_to_modal_kernels[cdim - 1];
  up->positivity = sr_ultra_rel_fluid_vars_positivity_kernels[cdim - 1];
  for (int d = 0; d < 3; ++d) {
    up->limiter[d] = sr_ultra_rel_fluid_vars_limiter_kernels[cdim - 1][d];
  }
}

struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *
gkyl_dg_calc_sr_ultra_rel_fluid_vars_cu_dev_inew(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp *inp
)
{
  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up =
    (struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *)gkyl_malloc(sizeof(*up));
  int cdim = inp->cbasis->ndim;
  up->wv_eqn = gkyl_wv_eqn_acquire(inp->wv_eqn);
  up->gas_gamma = gkyl_wv_sr_ultra_rel_euler_gas_gamma(inp->wv_eqn);
  up->num_nodes = 1 << cdim;
  up->to_nodal = 0;
  up->to_modal = 0;
  up->positivity = 0;
  up->cdim = cdim;
  up->geom = inp->geom ? gkyl_wave_geom_acquire(inp->geom) : 0;
  up->limiter_fac = inp->limiter_fac == 0.0 ? 1.0 / sqrt(3.0) : inp->limiter_fac;
  for (int d = 0; d < 3; ++d) {
    up->limiter[d] = 0;
  }
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // The device copy holds the device pointers of the equation object and of the geometry.
  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars up_dev = *up;
  up_dev.wv_eqn = inp->wv_eqn->on_dev;
  up_dev.geom = inp->geom ? inp->geom->on_dev : 0;
  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up_cu =
    (struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, &up_dev, sizeof(up_dev), GKYL_CU_MEMCPY_H2D);
  dg_calc_sr_ultra_rel_fluid_vars_set_cu_dev_ptrs<<<1, 1>>>(up_cu, cdim);

  up->on_dev = up_cu;
  return up;
}

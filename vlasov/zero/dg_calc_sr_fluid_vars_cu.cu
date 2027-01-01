/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_calc_sr_fluid_vars.h>
#include <gkyl_dg_calc_sr_fluid_vars_priv.h>
#include <gkyl_util.h>
}

// Every kernel has one thread per configuration cell.

__global__ static void
gkyl_dg_calc_sr_fluid_vars_advance_cu_kernel(
  const struct gkyl_dg_calc_sr_fluid_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    sr_fluid_vars_advance_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      (const double *)gkyl_array_cfetch(fluid, loc), (double *)gkyl_array_fetch(prim, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_advance_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  gkyl_dg_calc_sr_fluid_vars_advance_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, prim->on_dev
  );
}

__global__ static void
gkyl_dg_calc_sr_fluid_vars_prim_out_cu_kernel(
  const struct gkyl_dg_calc_sr_fluid_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    sr_fluid_vars_prim_out_cell(
      up, (const double *)gkyl_array_cfetch(fluid, loc), (double *)gkyl_array_fetch(prim_out, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_prim_out_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  gkyl_dg_calc_sr_fluid_vars_prim_out_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, prim_out->on_dev
  );
}

__global__ static void
gkyl_dg_calc_sr_fluid_vars_em_source_cu_kernel(
  const struct gkyl_dg_calc_sr_fluid_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *qmem, const struct gkyl_array *omega_p_sq,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *cflrate,
  struct gkyl_array *rhs
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    sr_fluid_vars_em_source_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      (const double *)gkyl_array_cfetch(qmem, loc),
      (const double *)gkyl_array_cfetch(omega_p_sq, loc),
      (const double *)gkyl_array_cfetch(fluid, loc), (const double *)gkyl_array_cfetch(prim, loc),
      (double *)gkyl_array_fetch(cflrate, loc), (double *)gkyl_array_fetch(rhs, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_em_source_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *qmem, const struct gkyl_array *omega_p_sq,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *cflrate,
  struct gkyl_array *rhs
)
{
  gkyl_dg_calc_sr_fluid_vars_em_source_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, qmem->on_dev, omega_p_sq->on_dev, fluid->on_dev, prim->on_dev,
    cflrate->on_dev, rhs->on_dev
  );
}

__global__ static void
gkyl_dg_calc_sr_fluid_vars_accel_source_cu_kernel(
  const struct gkyl_dg_calc_sr_fluid_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *accel, const struct gkyl_array *fluid, const struct gkyl_array *prim,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    sr_fluid_vars_accel_source_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      (const double *)gkyl_array_cfetch(accel, loc), (const double *)gkyl_array_cfetch(fluid, loc),
      (const double *)gkyl_array_cfetch(prim, loc), (double *)gkyl_array_fetch(cflrate, loc),
      (double *)gkyl_array_fetch(rhs, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_accel_source_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *accel, const struct gkyl_array *fluid, const struct gkyl_array *prim,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  gkyl_dg_calc_sr_fluid_vars_accel_source_cu_kernel<<<
    conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, accel->on_dev, fluid->on_dev, prim->on_dev, cflrate->on_dev,
    rhs->on_dev
  );
}

__global__ static void
gkyl_dg_calc_sr_fluid_vars_temp_source_cu_kernel(
  const struct gkyl_dg_calc_sr_fluid_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *rate, const struct gkyl_array *theta_q, const struct gkyl_array *fluid,
  const struct gkyl_array *prim, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    sr_fluid_vars_temp_source_cell(
      up, (const double *)gkyl_array_cfetch(rate, loc),
      (const double *)gkyl_array_cfetch(theta_q, loc), (const double *)gkyl_array_cfetch(fluid, loc),
      (const double *)gkyl_array_cfetch(prim, loc), (double *)gkyl_array_fetch(cflrate, loc),
      (double *)gkyl_array_fetch(rhs, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_temp_source_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *rate, const struct gkyl_array *theta_q, const struct gkyl_array *fluid,
  const struct gkyl_array *prim, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  gkyl_dg_calc_sr_fluid_vars_temp_source_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, rate->on_dev, theta_q->on_dev, fluid->on_dev, prim->on_dev,
    cflrate->on_dev, rhs->on_dev
  );
}

__global__ static void
gkyl_dg_calc_sr_fluid_vars_temp_source_implicit_cu_kernel(
  const struct gkyl_dg_calc_sr_fluid_vars *up, struct gkyl_range conf_range, double dt,
  const struct gkyl_array *rate, const struct gkyl_array *theta_q, struct gkyl_array *fluid
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    sr_fluid_vars_temp_source_implicit_cell(
      up, dt, (const double *)gkyl_array_cfetch(rate, loc),
      (const double *)gkyl_array_cfetch(theta_q, loc), (double *)gkyl_array_fetch(fluid, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_temp_source_implicit_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *rate, const struct gkyl_array *theta_q, struct gkyl_array *fluid
)
{
  gkyl_dg_calc_sr_fluid_vars_temp_source_implicit_cu_kernel<<<
    conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, dt, rate->on_dev, theta_q->on_dev, fluid->on_dev
  );
}

__global__ static void
gkyl_dg_calc_sr_fluid_vars_mass_flux_cu_kernel(
  const struct gkyl_dg_calc_sr_fluid_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *mass_flux
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    sr_fluid_vars_mass_flux_cell(
      up, (const double *)gkyl_array_cfetch(fluid, loc),
      (const double *)gkyl_array_cfetch(prim, loc), (double *)gkyl_array_fetch(mass_flux, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_mass_flux_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *mass_flux
)
{
  gkyl_dg_calc_sr_fluid_vars_mass_flux_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, prim->on_dev, mass_flux->on_dev
  );
}

__global__ static void
gkyl_dg_calc_sr_fluid_vars_mass_flux_physical_cu_kernel(
  const struct gkyl_dg_calc_sr_fluid_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *mass_flux
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    sr_fluid_vars_mass_flux_physical_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      (const double *)gkyl_array_cfetch(fluid, loc), (const double *)gkyl_array_cfetch(prim, loc),
      (double *)gkyl_array_fetch(mass_flux, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_mass_flux_physical_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *mass_flux
)
{
  gkyl_dg_calc_sr_fluid_vars_mass_flux_physical_cu_kernel<<<
    conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, prim->on_dev, mass_flux->on_dev
  );
}

// One thread per ghost cell.
__global__ static void
gkyl_dg_calc_sr_fluid_vars_bc_inflow_cu_kernel(
  const struct gkyl_dg_calc_sr_fluid_vars *up, int dir, int shift, struct gkyl_range ghost_range,
  const struct gkyl_array *fixed, struct gkyl_array *fluid
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < ghost_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&ghost_range, linc, idx);
    long loc = gkyl_range_idx(&ghost_range, idx);
    // the boundary cell next to the ghost cell
    idx[dir] += shift;
    long loc_skin = gkyl_range_idx(&ghost_range, idx);
    sr_fluid_vars_bc_inflow_cell(
      up, (const double *)gkyl_array_cfetch(fixed, loc),
      (const double *)gkyl_array_cfetch(fluid, loc_skin), (double *)gkyl_array_fetch(fluid, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_bc_inflow_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, int dir, enum gkyl_edge_loc edge,
  const struct gkyl_range *ghost_range, const struct gkyl_array *fixed, struct gkyl_array *fluid
)
{
  gkyl_dg_calc_sr_fluid_vars_bc_inflow_cu_kernel<<<ghost_range->nblocks, ghost_range->nthreads>>>(
    up->on_dev, dir, edge == GKYL_LOWER_EDGE ? 1 : -1, *ghost_range, fixed->on_dev, fluid->on_dev
  );
}

// One thread per ghost cell.
__global__ static void
gkyl_dg_calc_sr_fluid_vars_bc_open_cu_kernel(
  const struct gkyl_dg_calc_sr_fluid_vars *up, int dir, int sign, struct gkyl_range ghost_range,
  const struct gkyl_array *held, struct gkyl_array *fluid
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < ghost_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&ghost_range, linc, idx);
    long loc = gkyl_range_idx(&ghost_range, idx);
    // the boundary cell next to the ghost cell
    idx[dir] -= sign;
    long loc_skin = gkyl_range_idx(&ghost_range, idx);
    sr_fluid_vars_bc_open_cell(
      up, dir, sign, (const double *)gkyl_array_cfetch(held, loc),
      (const double *)gkyl_array_cfetch(fluid, loc_skin), (double *)gkyl_array_fetch(fluid, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_bc_open_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, int dir, enum gkyl_edge_loc edge,
  const struct gkyl_range *ghost_range, const struct gkyl_array *held, struct gkyl_array *fluid
)
{
  gkyl_dg_calc_sr_fluid_vars_bc_open_cu_kernel<<<ghost_range->nblocks, ghost_range->nthreads>>>(
    up->on_dev, dir, edge == GKYL_UPPER_EDGE ? 1 : -1, *ghost_range, held->on_dev, fluid->on_dev
  );
}

__global__ static void
dg_calc_sr_fluid_vars_set_cu_dev_ptrs(struct gkyl_dg_calc_sr_fluid_vars *up, int cdim)
{
  up->to_nodal = sr_fluid_vars_to_nodal_kernels[cdim - 1];
  up->to_modal = sr_fluid_vars_to_modal_kernels[cdim - 1];
}

struct gkyl_dg_calc_sr_fluid_vars *
gkyl_dg_calc_sr_fluid_vars_cu_dev_inew(const struct gkyl_dg_calc_sr_fluid_vars_inp *inp)
{
  struct gkyl_dg_calc_sr_fluid_vars *up =
    (struct gkyl_dg_calc_sr_fluid_vars *)gkyl_malloc(sizeof(*up));
  int cdim = inp->cbasis->ndim;
  up->wv_eqn = gkyl_wv_eqn_acquire(inp->wv_eqn);
  up->eos = container_of(inp->wv_eqn, struct wv_sr_euler, eqn)->eos;
  up->num_nodes = 1;
  for (int d = 0; d < cdim; ++d) {
    up->num_nodes *= inp->cbasis->poly_order + 1;
  }
  up->to_nodal = 0;
  up->to_modal = 0;
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);
  up->vol_map = gkyl_array_acquire(inp->node_geom->vol_map);
  up->map_stride = inp->node_geom->map_stride;

  // The device copy reads the equation of state whose tables are in device memory, and the
  // device copy of the equation object.
  struct gkyl_dg_calc_sr_fluid_vars up_dev = *up;
  up_dev.eos = container_of(inp->wv_eqn, struct wv_sr_euler, eqn)->eos_dev;
  up_dev.wv_eqn = inp->wv_eqn->on_dev;
  up_dev.vol_map = up->vol_map->on_dev;
  struct gkyl_dg_calc_sr_fluid_vars *up_cu =
    (struct gkyl_dg_calc_sr_fluid_vars *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, &up_dev, sizeof(up_dev), GKYL_CU_MEMCPY_H2D);
  dg_calc_sr_fluid_vars_set_cu_dev_ptrs<<<1, 1>>>(up_cu, cdim);

  up->on_dev = up_cu;
  return up;
}

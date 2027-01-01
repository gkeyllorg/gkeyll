#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_calc_sr_fluid_vars.h>
#include <gkyl_dg_calc_sr_fluid_vars_priv.h>
#include <gkyl_util.h>

struct gkyl_dg_calc_sr_fluid_vars *
gkyl_dg_calc_sr_fluid_vars_inew(const struct gkyl_dg_calc_sr_fluid_vars_inp *inp)
{
  assert(inp->wv_eqn->type == GKYL_EQN_SR_EULER);
  assert(inp->cbasis->poly_order == 1);
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_calc_sr_fluid_vars_cu_dev_inew(inp);
  }
#endif

  struct gkyl_dg_calc_sr_fluid_vars *up = gkyl_malloc(sizeof(*up));
  int cdim = inp->cbasis->ndim;
  up->wv_eqn = gkyl_wv_eqn_acquire(inp->wv_eqn);
  up->eos = container_of(inp->wv_eqn, struct wv_sr_euler, eqn)->eos;
  up->num_nodes = 1;
  for (int d = 0; d < cdim; ++d) {
    up->num_nodes *= inp->cbasis->poly_order + 1;
  }
  up->to_nodal = sr_fluid_vars_to_nodal_kernels[cdim - 1];
  up->to_modal = sr_fluid_vars_to_modal_kernels[cdim - 1];
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->vol_map = gkyl_array_acquire(inp->node_geom->vol_map);
  up->map_stride = inp->node_geom->map_stride;
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_dg_calc_sr_fluid_vars_advance(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(prim)) {
    return gkyl_dg_calc_sr_fluid_vars_advance_cu(up, conf_range, fluid, prim);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    sr_fluid_vars_advance_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(prim, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_em_source(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *qmem, const struct gkyl_array *omega_p_sq,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *cflrate,
  struct gkyl_array *rhs
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(rhs)) {
    return gkyl_dg_calc_sr_fluid_vars_em_source_cu(
      up, conf_range, qmem, omega_p_sq, fluid, prim, cflrate, rhs
    );
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    sr_fluid_vars_em_source_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      gkyl_array_cfetch(qmem, loc), gkyl_array_cfetch(omega_p_sq, loc),
      gkyl_array_cfetch(fluid, loc), gkyl_array_cfetch(prim, loc), gkyl_array_fetch(cflrate, loc),
      gkyl_array_fetch(rhs, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_accel_source(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *accel, const struct gkyl_array *fluid, const struct gkyl_array *prim,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(rhs)) {
    return gkyl_dg_calc_sr_fluid_vars_accel_source_cu(
      up, conf_range, accel, fluid, prim, cflrate, rhs
    );
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    sr_fluid_vars_accel_source_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      gkyl_array_cfetch(accel, loc), gkyl_array_cfetch(fluid, loc), gkyl_array_cfetch(prim, loc),
      gkyl_array_fetch(cflrate, loc), gkyl_array_fetch(rhs, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_temp_source(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *rate, const struct gkyl_array *theta_q, const struct gkyl_array *fluid,
  const struct gkyl_array *prim, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(rhs)) {
    return gkyl_dg_calc_sr_fluid_vars_temp_source_cu(
      up, conf_range, rate, theta_q, fluid, prim, cflrate, rhs
    );
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    sr_fluid_vars_temp_source_cell(
      up, gkyl_array_cfetch(rate, loc), gkyl_array_cfetch(theta_q, loc),
      gkyl_array_cfetch(fluid, loc), gkyl_array_cfetch(prim, loc), gkyl_array_fetch(cflrate, loc),
      gkyl_array_fetch(rhs, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_temp_source_implicit(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *rate, const struct gkyl_array *theta_q, struct gkyl_array *fluid
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid)) {
    return gkyl_dg_calc_sr_fluid_vars_temp_source_implicit_cu(
      up, conf_range, dt, rate, theta_q, fluid
    );
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    sr_fluid_vars_temp_source_implicit_cell(
      up, dt, gkyl_array_cfetch(rate, loc), gkyl_array_cfetch(theta_q, loc),
      gkyl_array_fetch(fluid, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_mass_flux(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *mass_flux
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(mass_flux)) {
    return gkyl_dg_calc_sr_fluid_vars_mass_flux_cu(up, conf_range, fluid, prim, mass_flux);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    sr_fluid_vars_mass_flux_cell(
      up, gkyl_array_cfetch(fluid, loc), gkyl_array_cfetch(prim, loc),
      gkyl_array_fetch(mass_flux, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_mass_flux_physical(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *mass_flux
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(mass_flux)) {
    return gkyl_dg_calc_sr_fluid_vars_mass_flux_physical_cu(up, conf_range, fluid, prim, mass_flux);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    sr_fluid_vars_mass_flux_physical_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      gkyl_array_cfetch(fluid, loc), gkyl_array_cfetch(prim, loc), gkyl_array_fetch(mass_flux, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_bc_inflow(
  const struct gkyl_dg_calc_sr_fluid_vars *up, int dir, enum gkyl_edge_loc edge,
  const struct gkyl_range *ghost_range, const struct gkyl_array *fixed, struct gkyl_array *fluid
)
{
  assert(ghost_range->lower[dir] == ghost_range->upper[dir]);
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid)) {
    return gkyl_dg_calc_sr_fluid_vars_bc_inflow_cu(up, dir, edge, ghost_range, fixed, fluid);
  }
#endif
  // the boundary cell next to a ghost cell
  int shift = edge == GKYL_LOWER_EDGE ? 1 : -1;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, ghost_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(ghost_range, iter.idx);
    int idx_skin[GKYL_MAX_DIM];
    for (int d = 0; d < ghost_range->ndim; ++d) {
      idx_skin[d] = iter.idx[d];
    }
    idx_skin[dir] += shift;
    long loc_skin = gkyl_range_idx(ghost_range, idx_skin);
    sr_fluid_vars_bc_inflow_cell(
      up, gkyl_array_cfetch(fixed, loc), gkyl_array_cfetch(fluid, loc_skin),
      gkyl_array_fetch(fluid, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_bc_open(
  const struct gkyl_dg_calc_sr_fluid_vars *up, int dir, enum gkyl_edge_loc edge,
  const struct gkyl_range *ghost_range, const struct gkyl_array *held, struct gkyl_array *fluid
)
{
  assert(ghost_range->lower[dir] == ghost_range->upper[dir]);
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid)) {
    return gkyl_dg_calc_sr_fluid_vars_bc_open_cu(up, dir, edge, ghost_range, held, fluid);
  }
#endif
  // the outward normal, and the boundary cell next to a ghost cell
  int sign = edge == GKYL_UPPER_EDGE ? 1 : -1;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, ghost_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(ghost_range, iter.idx);
    int idx_skin[GKYL_MAX_DIM];
    for (int d = 0; d < ghost_range->ndim; ++d) {
      idx_skin[d] = iter.idx[d];
    }
    idx_skin[dir] -= sign;
    long loc_skin = gkyl_range_idx(ghost_range, idx_skin);
    sr_fluid_vars_bc_open_cell(
      up, dir, sign, gkyl_array_cfetch(held, loc), gkyl_array_cfetch(fluid, loc_skin),
      gkyl_array_fetch(fluid, loc)
    );
  }
}

void
gkyl_dg_calc_sr_fluid_vars_prim_out(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(prim_out)) {
    return gkyl_dg_calc_sr_fluid_vars_prim_out_cu(up, conf_range, fluid, prim_out);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    sr_fluid_vars_prim_out_cell(up, gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(prim_out, loc));
  }
}

void
gkyl_dg_calc_sr_fluid_vars_release(struct gkyl_dg_calc_sr_fluid_vars *up)
{
  gkyl_wv_eqn_release(up->wv_eqn);
  gkyl_array_release(up->vol_map);
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_calc_sr_fluid_vars *
gkyl_dg_calc_sr_fluid_vars_cu_dev_inew(const struct gkyl_dg_calc_sr_fluid_vars_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_dg_calc_sr_fluid_vars_advance_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  assert(false);
}

void
gkyl_dg_calc_sr_fluid_vars_prim_out_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  assert(false);
}

void
gkyl_dg_calc_sr_fluid_vars_em_source_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *qmem, const struct gkyl_array *omega_p_sq,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *cflrate,
  struct gkyl_array *rhs
)
{
  assert(false);
}

void
gkyl_dg_calc_sr_fluid_vars_accel_source_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *accel, const struct gkyl_array *fluid, const struct gkyl_array *prim,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  assert(false);
}

void
gkyl_dg_calc_sr_fluid_vars_temp_source_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *rate, const struct gkyl_array *theta_q, const struct gkyl_array *fluid,
  const struct gkyl_array *prim, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  assert(false);
}

void
gkyl_dg_calc_sr_fluid_vars_temp_source_implicit_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *rate, const struct gkyl_array *theta_q, struct gkyl_array *fluid
)
{
  assert(false);
}

void
gkyl_dg_calc_sr_fluid_vars_mass_flux_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *mass_flux
)
{
  assert(false);
}

void
gkyl_dg_calc_sr_fluid_vars_mass_flux_physical_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *mass_flux
)
{
  assert(false);
}

void
gkyl_dg_calc_sr_fluid_vars_bc_inflow_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, int dir, enum gkyl_edge_loc edge,
  const struct gkyl_range *ghost_range, const struct gkyl_array *fixed, struct gkyl_array *fluid
)
{
  assert(false);
}

void
gkyl_dg_calc_sr_fluid_vars_bc_open_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, int dir, enum gkyl_edge_loc edge,
  const struct gkyl_range *ghost_range, const struct gkyl_array *held, struct gkyl_array *fluid
)
{
  assert(false);
}

#endif

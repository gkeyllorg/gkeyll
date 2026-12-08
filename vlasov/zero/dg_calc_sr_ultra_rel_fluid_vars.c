#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_calc_sr_ultra_rel_fluid_vars.h>
#include <gkyl_dg_calc_sr_ultra_rel_fluid_vars_priv.h>
#include <gkyl_util.h>

struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *
gkyl_dg_calc_sr_ultra_rel_fluid_vars_inew(const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp *inp
)
{
  assert(inp->wv_eqn->type == GKYL_EQN_SR_ULTRA_REL_EULER);
  assert(inp->cbasis->poly_order == 1);
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_calc_sr_ultra_rel_fluid_vars_cu_dev_inew(inp);
  }
#endif

  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up = gkyl_malloc(sizeof(*up));
  int cdim = inp->cbasis->ndim;
  up->wv_eqn = gkyl_wv_eqn_acquire(inp->wv_eqn);
  up->gas_gamma = gkyl_wv_sr_ultra_rel_euler_gas_gamma(inp->wv_eqn);
  up->num_nodes = 1 << cdim;
  up->to_nodal = sr_ultra_rel_fluid_vars_to_nodal_kernels[cdim - 1];
  up->to_modal = sr_ultra_rel_fluid_vars_to_modal_kernels[cdim - 1];
  up->positivity = sr_ultra_rel_fluid_vars_positivity_kernels[cdim - 1];
  up->cdim = cdim;
  up->geom = inp->geom ? gkyl_wave_geom_acquire(inp->geom) : 0;
  up->limiter_fac = inp->limiter_fac == 0.0 ? 1.0 / sqrt(3.0) : inp->limiter_fac;
  for (int d = 0; d < 3; ++d) {
    up->limiter[d] = sr_ultra_rel_fluid_vars_limiter_kernels[cdim - 1][d];
  }
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(prim)) {
    return gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance_cu(up, conf_range, fluid, prim);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    sr_ultra_rel_fluid_vars_advance_cell(
      up, gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(prim, loc)
    );
  }
}

void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_prim_out(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(prim_out)) {
    return gkyl_dg_calc_sr_ultra_rel_fluid_vars_prim_out_cu(up, conf_range, fluid, prim_out);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    sr_ultra_rel_fluid_vars_prim_out_cell(
      up, gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(prim_out, loc)
    );
  }
}

void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_positivity(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  double eps, struct gkyl_array *fluid
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid)) {
    return gkyl_dg_calc_sr_ultra_rel_fluid_vars_positivity_cu(up, conf_range, eps, fluid);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    up->positivity(eps, (double *)gkyl_array_fetch(fluid, loc));
  }
}

void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  struct gkyl_array *fluid
)
{
  assert(up->geom);
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid)) {
    return gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter_cu(up, conf_range, fluid);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    sr_ultra_rel_fluid_vars_limiter_cell(up, conf_range, iter.idx, fluid);
  }
}

void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_release(struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up)
{
  gkyl_wv_eqn_release(up->wv_eqn);
  if (up->geom) {
    gkyl_wave_geom_release(up->geom);
  }
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *
gkyl_dg_calc_sr_ultra_rel_fluid_vars_cu_dev_inew(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp *inp
)
{
  assert(false);
  return 0;
}

void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance_cu(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  assert(false);
}

void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_prim_out_cu(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  assert(false);
}

void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_positivity_cu(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  double eps, struct gkyl_array *fluid
)
{
  assert(false);
}

void
gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter_cu(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  struct gkyl_array *fluid
)
{
  assert(false);
}

#endif

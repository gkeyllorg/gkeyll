#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_calc_gr_fluid_vars.h>
#include <gkyl_dg_calc_gr_fluid_vars_priv.h>
#include <gkyl_util.h>

void
gr_fluid_vars_set(
  struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_dg_calc_gr_fluid_vars_inp *inp
)
{
  enum gkyl_eqn_type type = inp->wv_eqn->type;
  assert(
    type == GKYL_EQN_GR_EULER || type == GKYL_EQN_GR_ULTRA_REL_EULER || type == GKYL_EQN_GR_MHD
  );
  assert(inp->cbasis->poly_order == 1);
  // The node geometry of a relativistic fluid, an element per cell, at the nodes of the kernels.
  assert(inp->node_geom->vol_gr_geom && inp->node_geom->num_quad == inp->cbasis->poly_order + 1);
  assert(inp->node_geom->stride == 1 && inp->node_geom->map_stride == 1);
  int cdim = inp->cbasis->ndim;
  up->wv_eqn = gkyl_wv_eqn_acquire(inp->wv_eqn);
  bool is_ultra_rel = type == GKYL_EQN_GR_ULTRA_REL_EULER;
  up->sys = type == GKYL_EQN_GR_MHD ? DG_CALC_GR_FLUID_VARS_MHD :
            is_ultra_rel            ? DG_CALC_GR_FLUID_VARS_ULTRA_REL :
                                      DG_CALC_GR_FLUID_VARS_EULER;
  up->cdim = cdim;
  up->num_equations = inp->wv_eqn->num_equations;
  // MHD writes [rho, v^x, v^y, v^z, p], the Euler systems one variable per equation.
  up->num_prim_out = up->sys == DG_CALC_GR_FLUID_VARS_MHD ? 5 : up->num_equations;
  up->num_nodes = 1;
  for (int d = 0; d < cdim; ++d) {
    up->num_nodes *= inp->cbasis->poly_order + 1;
  }
  up->energy_comp = is_ultra_rel ? 0 : 4;
  up->rest_fac = is_ultra_rel ? 0.0 : 1.0;
  const struct gkyl_dg_node_geom *ng = inp->node_geom;
  up->vol_gr_geom = gkyl_array_acquire(ng->vol_gr_geom);
  up->vol_map = gkyl_array_acquire(ng->vol_map);
  up->eos = (struct sr_euler_eos){0};
  up->gas_gamma = 0.0;
  if (up->sys == DG_CALC_GR_FLUID_VARS_MHD) {
    up->eos = container_of(inp->wv_eqn, struct wv_gr_mhd, sr.eqn)->sr.eos;
  } else if (is_ultra_rel) {
    up->gas_gamma = container_of(inp->wv_eqn, struct wv_gr_ultra_rel_euler, sr.eqn)->sr.gas_gamma;
  } else {
    up->eos = container_of(inp->wv_eqn, struct wv_gr_euler, sr.eqn)->sr.eos;
  }
}

struct gkyl_dg_calc_gr_fluid_vars *
gkyl_dg_calc_gr_fluid_vars_inew(const struct gkyl_dg_calc_gr_fluid_vars_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_calc_gr_fluid_vars_cu_dev_inew(inp);
  }
#endif
  struct gkyl_dg_calc_gr_fluid_vars *up = gkyl_malloc(sizeof(*up));
  gr_fluid_vars_set(up, inp);
  gr_fluid_vars_set_kernels(up);
  up->mask = inp->mask ? gkyl_dg_array_mask_acquire(inp->mask) :
                         gkyl_dg_array_mask_new((struct gkyl_dg_array_mask_inp){
                           .type = GKYL_DG_ARRAY_MASK_NONE,
                           .default_value = true,
                         });
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

int
gkyl_dg_calc_gr_fluid_vars_num_integrated(const struct gkyl_dg_calc_gr_fluid_vars *up)
{
  return up->num_equations + 1;
}

int
gkyl_dg_calc_gr_fluid_vars_num_prim_out(const struct gkyl_dg_calc_gr_fluid_vars *up)
{
  return up->num_prim_out;
}

void
gkyl_dg_calc_gr_fluid_vars_advance(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(prim)) {
    return gkyl_dg_calc_gr_fluid_vars_advance_cu(up, conf_range, fluid, prim);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    if (!gkyl_dg_array_mask_eval_idx_ker(up->mask, iter.idx)) {
      continue;
    }
    long loc = gkyl_range_idx(conf_range, iter.idx);
    gr_fluid_vars_advance_cell(
      up, gkyl_array_cfetch(up->vol_gr_geom, loc), gkyl_array_cfetch(up->vol_map, loc),
      gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(prim, loc)
    );
  }
}

void
gkyl_dg_calc_gr_fluid_vars_prim_out(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(prim_out)) {
    return gkyl_dg_calc_gr_fluid_vars_prim_out_cu(up, conf_range, fluid, prim_out);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    if (!gkyl_dg_array_mask_eval_idx_ker(up->mask, iter.idx)) {
      gr_fluid_vars_zero_cell(prim_out->ncomp, gkyl_array_fetch(prim_out, loc));
      continue;
    }
    gr_fluid_vars_prim_out_cell(
      up, gkyl_array_cfetch(up->vol_gr_geom, loc), gkyl_array_cfetch(fluid, loc),
      gkyl_array_fetch(prim_out, loc)
    );
  }
}

void
gkyl_dg_calc_gr_fluid_vars_integrated(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *integ
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(integ)) {
    return gkyl_dg_calc_gr_fluid_vars_integrated_cu(up, conf_range, fluid, integ);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    if (!gkyl_dg_array_mask_eval_idx_ker(up->mask, iter.idx)) {
      gr_fluid_vars_zero_cell(integ->ncomp, gkyl_array_fetch(integ, loc));
      continue;
    }
    gr_fluid_vars_integrated_cell(
      up, gkyl_array_cfetch(up->vol_gr_geom, loc), gkyl_array_cfetch(fluid, loc),
      gkyl_array_fetch(integ, loc)
    );
  }
}

void
gkyl_dg_calc_gr_fluid_vars_max_speed(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *speed
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(speed)) {
    return gkyl_dg_calc_gr_fluid_vars_max_speed_cu(up, conf_range, fluid, speed);
  }
#endif
  assert(up->sys == DG_CALC_GR_FLUID_VARS_MHD);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    double *s = gkyl_array_fetch(speed, loc);
    if (!gkyl_dg_array_mask_eval_idx_ker(up->mask, iter.idx)) {
      gr_fluid_vars_zero_cell(1, s);
      continue;
    }
    s[0] = gr_fluid_vars_max_speed_cell(
      up, gkyl_array_cfetch(up->vol_gr_geom, loc), gkyl_array_cfetch(up->vol_map, loc),
      gkyl_array_cfetch(fluid, loc)
    );
  }
}

void
gkyl_dg_calc_gr_fluid_vars_eqn_source(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *rhs
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(rhs)) {
    return gkyl_dg_calc_gr_fluid_vars_eqn_source_cu(up, conf_range, fluid, rhs);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    if (!gkyl_dg_array_mask_eval_idx_ker(up->mask, iter.idx)) {
      continue;
    }
    long loc = gkyl_range_idx(conf_range, iter.idx);
    gr_fluid_vars_eqn_source_cell(up, gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(rhs, loc));
  }
}

void
gkyl_dg_calc_gr_fluid_vars_release(struct gkyl_dg_calc_gr_fluid_vars *up)
{
  gkyl_array_release(up->vol_gr_geom);
  gkyl_array_release(up->vol_map);
  gkyl_dg_array_mask_release(up->mask);
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_wv_eqn_release(up->wv_eqn);
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_calc_gr_fluid_vars *
gkyl_dg_calc_gr_fluid_vars_cu_dev_inew(const struct gkyl_dg_calc_gr_fluid_vars_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_dg_calc_gr_fluid_vars_advance_cu(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  assert(false);
}

void
gkyl_dg_calc_gr_fluid_vars_prim_out_cu(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  assert(false);
}

void
gkyl_dg_calc_gr_fluid_vars_integrated_cu(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *integ
)
{
  assert(false);
}

void
gkyl_dg_calc_gr_fluid_vars_max_speed_cu(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *speed
)
{
  assert(false);
}

void
gkyl_dg_calc_gr_fluid_vars_glm_source_cu(
  const struct gkyl_dg_calc_gr_fluid_vars *up, const struct gkyl_range *conf_range, double rate,
  const struct gkyl_array *fluid, struct gkyl_array *rhs
)
{
  assert(false);
}

#endif

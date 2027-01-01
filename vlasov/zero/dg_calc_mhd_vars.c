#include <assert.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_calc_mhd_vars.h>
#include <gkyl_dg_calc_mhd_vars_priv.h>
#include <gkyl_util.h>

struct gkyl_dg_calc_mhd_vars *
gkyl_dg_calc_mhd_vars_inew(const struct gkyl_dg_calc_mhd_vars_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_calc_mhd_vars_cu_dev_inew(inp);
  }
#endif
  struct gkyl_dg_calc_mhd_vars *up = gkyl_malloc(sizeof(*up));
  dg_calc_mhd_vars_set(up, inp);
  up->wv_eqn = gkyl_wv_eqn_acquire(inp->wv_eqn);
  int cdim = inp->cbasis->ndim;
  up->to_nodal = mhd_vars_to_nodal_kernels[cdim - 1];
  up->to_modal = mhd_vars_to_modal_kernels[cdim - 1];
  dg_calc_mhd_vars_set_funcs(up);
  up->vol_map = gkyl_array_acquire(inp->node_geom->vol_map);
  up->map_stride = inp->node_geom->map_stride;
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_dg_calc_mhd_vars_advance(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  assert(up->is_sr);
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(prim)) {
    return gkyl_dg_calc_mhd_vars_advance_cu(up, conf_range, fluid, prim);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    mhd_vars_advance_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(prim, loc)
    );
  }
}

void
gkyl_dg_calc_mhd_vars_max_speed(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *speed
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(speed)) {
    return gkyl_dg_calc_mhd_vars_max_speed_cu(up, conf_range, fluid, speed);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    double *s = gkyl_array_fetch(speed, loc);
    s[0] = mhd_vars_max_speed_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      gkyl_array_cfetch(fluid, loc)
    );
  }
}

void
gkyl_dg_calc_mhd_vars_eqn_source(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *rhs
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(rhs)) {
    return gkyl_dg_calc_mhd_vars_eqn_source_cu(up, conf_range, fluid, rhs);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    mhd_vars_eqn_source_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(rhs, loc)
    );
  }
}

void
gkyl_dg_calc_mhd_vars_prim_out(
  const struct gkyl_dg_calc_mhd_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(prim_out)) {
    return gkyl_dg_calc_mhd_vars_prim_out_cu(up, conf_range, fluid, prim_out);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    mhd_vars_prim_out_cell(up, gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(prim_out, loc));
  }
}

void
gkyl_dg_calc_mhd_vars_release(struct gkyl_dg_calc_mhd_vars *up)
{
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_wv_eqn_release(up->wv_eqn);
  gkyl_array_release(up->vol_map);
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_calc_mhd_vars *
gkyl_dg_calc_mhd_vars_cu_dev_inew(const struct gkyl_dg_calc_mhd_vars_inp *inp)
{
  assert(false);
  return 0;
}

#endif

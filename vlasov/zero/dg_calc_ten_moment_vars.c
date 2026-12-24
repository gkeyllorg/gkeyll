#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_calc_ten_moment_vars.h>
#include <gkyl_dg_calc_ten_moment_vars_priv.h>
#include <gkyl_util.h>

struct gkyl_dg_calc_ten_moment_vars *
gkyl_dg_calc_ten_moment_vars_inew(const struct gkyl_dg_calc_ten_moment_vars_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_calc_ten_moment_vars_cu_dev_inew(inp);
  }
#endif
  struct gkyl_dg_calc_ten_moment_vars *up = gkyl_malloc(sizeof(*up));
  dg_calc_ten_moment_vars_set(up, inp);
  int cdim = inp->cbasis->ndim;
  up->to_nodal = ten_moment_vars_to_nodal_kernels[cdim - 1];
  up->to_modal = ten_moment_vars_to_modal_kernels[cdim - 1];
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_dg_calc_ten_moment_vars_pressure_source(
  const struct gkyl_dg_calc_ten_moment_vars *up, const struct gkyl_range *conf_range, double qbym,
  double k0, double dt, const struct gkyl_array *em, const struct gkyl_array *jacob_em,
  const struct gkyl_array *ext_em, const struct gkyl_array *fluid_old, struct gkyl_array *fluid
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid)) {
    return gkyl_dg_calc_ten_moment_vars_pressure_source_cu(
      up, conf_range, qbym, k0, dt, em, jacob_em, ext_em, fluid_old, fluid
    );
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    ten_moment_vars_pressure_source_cell(
      up, false, qbym, k0, dt, em ? gkyl_array_cfetch(em, loc) : 0,
      jacob_em ? gkyl_array_cfetch(jacob_em, loc) : 0, ext_em ? gkyl_array_cfetch(ext_em, loc) : 0,
      gkyl_array_cfetch(fluid_old, loc), gkyl_array_fetch(fluid, loc)
    );
  }
}

void
gkyl_dg_calc_ten_moment_vars_pressure_start(
  const struct gkyl_dg_calc_ten_moment_vars *up, const struct gkyl_range *conf_range, double qbym,
  double k0, double dt, const struct gkyl_array *em, const struct gkyl_array *jacob_em,
  const struct gkyl_array *ext_em, const struct gkyl_array *fluid_old, struct gkyl_array *fluid
)
{
  assert(!gkyl_array_is_cu_dev(fluid)); // host only
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    ten_moment_vars_pressure_source_cell(
      up, true, qbym, k0, dt, em ? gkyl_array_cfetch(em, loc) : 0,
      jacob_em ? gkyl_array_cfetch(jacob_em, loc) : 0, ext_em ? gkyl_array_cfetch(ext_em, loc) : 0,
      gkyl_array_cfetch(fluid_old, loc), gkyl_array_fetch(fluid, loc)
    );
  }
}

void
gkyl_dg_calc_ten_moment_vars_pressure_blend(
  const struct gkyl_dg_calc_ten_moment_vars *up, const struct gkyl_range *conf_range, double k0,
  double dt, double w, const struct gkyl_array *fluid_old, struct gkyl_array *fluid
)
{
  assert(!gkyl_array_is_cu_dev(fluid)); // host only
  if (!(k0 > 0.0)) {
    return;
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    ten_moment_vars_pressure_blend_cell(
      up, k0, dt, w, gkyl_array_cfetch(fluid_old, loc), gkyl_array_fetch(fluid, loc)
    );
  }
}

void
gkyl_dg_calc_ten_moment_vars_prim_out(
  const struct gkyl_dg_calc_ten_moment_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(prim_out)) {
    return gkyl_dg_calc_ten_moment_vars_prim_out_cu(up, conf_range, fluid, prim_out);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    ten_moment_vars_prim_out_cell(
      up, gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(prim_out, loc)
    );
  }
}

void
gkyl_dg_calc_ten_moment_vars_release(struct gkyl_dg_calc_ten_moment_vars *up)
{
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_calc_ten_moment_vars *
gkyl_dg_calc_ten_moment_vars_cu_dev_inew(const struct gkyl_dg_calc_ten_moment_vars_inp *inp)
{
  assert(false);
  return 0;
}

#endif

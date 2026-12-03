#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_pkpm_temp_source.h>
#include <gkyl_pkpm_temp_source_priv.h>

void
pkpm_temp_source_setup(struct gkyl_pkpm_temp_source *up, const struct gkyl_pkpm_temp_source_inp *inp)
{
  assert(
    (inp->conf_basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
     inp->conf_basis->b_type == GKYL_BASIS_MODAL_TENSOR) &&
    inp->conf_basis->poly_order == 1
  );
  up->cdim = inp->conf_basis->ndim;
  up->num_nodes = inp->conf_basis->num_basis;
  up->energy_fac = inp->energy_fac > 0.0 ? inp->energy_fac : 1.5;
}

struct gkyl_pkpm_temp_source *
gkyl_pkpm_temp_source_inew(const struct gkyl_pkpm_temp_source_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_pkpm_temp_source_cu_dev_inew(inp);
  }
#endif
  struct gkyl_pkpm_temp_source *up = gkyl_malloc(sizeof(*up));
  pkpm_temp_source_setup(up, inp);
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[up->cdim - 1];
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[up->cdim - 1];
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_pkpm_temp_source_advance(
  const struct gkyl_pkpm_temp_source *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *rate, const struct gkyl_array *vtsq, const struct gkyl_array *fluid,
  struct gkyl_array *rhs, struct gkyl_array *cflrate, struct gkyl_array *shape_rate
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(rhs)) {
    return gkyl_pkpm_temp_source_advance_cu(
      up, conf_range, rate, vtsq, fluid, rhs, cflrate, shape_rate
    );
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    pkpm_temp_source_advance_cell(
      up, gkyl_array_cfetch(rate, loc), gkyl_array_cfetch(vtsq, loc), gkyl_array_cfetch(fluid, loc),
      gkyl_array_fetch(rhs, loc), gkyl_array_fetch(cflrate, loc), gkyl_array_fetch(shape_rate, loc)
    );
  }
}

void
gkyl_pkpm_temp_source_implicit_advance(
  const struct gkyl_pkpm_temp_source *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *rate, const struct gkyl_array *vtsq, struct gkyl_array *fluid,
  struct gkyl_array *shape, struct gkyl_array *temp_ratio
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid)) {
    return gkyl_pkpm_temp_source_implicit_advance_cu(
      up, conf_range, dt, rate, vtsq, fluid, shape, temp_ratio
    );
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    pkpm_temp_source_implicit_advance_cell(
      up, dt, gkyl_array_cfetch(rate, loc), gkyl_array_cfetch(vtsq, loc),
      gkyl_array_fetch(fluid, loc), gkyl_array_fetch(shape, loc), gkyl_array_fetch(temp_ratio, loc)
    );
  }
}

void
gkyl_pkpm_temp_source_release(struct gkyl_pkpm_temp_source *up)
{
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_pkpm_temp_source *
gkyl_pkpm_temp_source_cu_dev_inew(const struct gkyl_pkpm_temp_source_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_pkpm_temp_source_advance_cu(
  const struct gkyl_pkpm_temp_source *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *rate, const struct gkyl_array *vtsq, const struct gkyl_array *fluid,
  struct gkyl_array *rhs, struct gkyl_array *cflrate, struct gkyl_array *shape_rate
)
{
  assert(false);
}

void
gkyl_pkpm_temp_source_implicit_advance_cu(
  const struct gkyl_pkpm_temp_source *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *rate, const struct gkyl_array *vtsq, struct gkyl_array *fluid,
  struct gkyl_array *shape, struct gkyl_array *temp_ratio
)
{
  assert(false);
}

#endif

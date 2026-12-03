#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_pkpm_bgk_collisions.h>
#include <gkyl_pkpm_bgk_collisions_priv.h>

void
pkpm_bgk_collisions_setup(
  struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_pkpm_bgk_collisions_inp *inp
)
{
  assert(
    (inp->conf_basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
     inp->conf_basis->b_type == GKYL_BASIS_MODAL_TENSOR) &&
    inp->conf_basis->poly_order == 1
  );
  assert(inp->phase_basis->b_type == GKYL_BASIS_MODAL_SER_HYBRID);
  assert(inp->phase_basis->num_basis == PKPM_NUM_VEL_MODES * inp->conf_basis->num_basis);

  up->cdim = inp->conf_basis->ndim;
  up->vdim = inp->phase_basis->ndim - up->cdim;
  up->num_nodes = inp->conf_basis->num_basis;
  up->num_phase_basis = inp->phase_basis->num_basis;
}

struct gkyl_pkpm_bgk_collisions *
gkyl_pkpm_bgk_collisions_inew(const struct gkyl_pkpm_bgk_collisions_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_pkpm_bgk_collisions_cu_dev_inew(inp);
  }
#endif
  struct gkyl_pkpm_bgk_collisions *up = gkyl_malloc(sizeof(*up));
  pkpm_bgk_collisions_setup(up, inp);
  int cdim = up->cdim, vdim = up->vdim;
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[cdim - 1];
  up->phase_to_modal = dg_conf_nodal_phase_to_modal_kernels[cdim - 1].kernels[vdim - 1];
  up->conf_phase_mul = choose_mul_conf_phase_kern(GKYL_BASIS_MODAL_SER_HYBRID, cdim, vdim, 1);
  up->conf_phase_mul_accumulate =
    choose_mul_conf_phase_accumulate_kern(GKYL_BASIS_MODAL_SER_HYBRID, cdim, vdim, 1);
  assert(up->phase_to_modal && up->conf_phase_mul && up->conf_phase_mul_accumulate);
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_pkpm_bgk_collisions_advance(
  const struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *vel_range, const struct gkyl_range *phase_range,
  const struct gkyl_array *rate, const struct gkyl_array *jacob, const struct gkyl_array *f_lte,
  const struct gkyl_array *f, struct gkyl_array *rhs, struct gkyl_array *cflrate
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(rhs)) {
    return gkyl_pkpm_bgk_collisions_advance_cu(
      up, conf_range, vel_range, phase_range, rate, jacob, f_lte, f, rhs, cflrate
    );
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, phase_range);
  while (gkyl_range_iter_next(&iter)) {
    long ploc = gkyl_range_idx(phase_range, iter.idx);
    long cloc = gkyl_range_idx(conf_range, iter.idx);
    long vloc = gkyl_range_idx(vel_range, &iter.idx[up->cdim]);
    const double *jacob_d = gkyl_array_cfetch(jacob, cloc);
    pkpm_bgk_collisions_advance_cell(
      up, gkyl_array_cfetch(rate, cloc), jacob_d[0], gkyl_array_cfetch(f_lte, vloc),
      gkyl_array_cfetch(f, ploc), gkyl_array_fetch(rhs, ploc), gkyl_array_fetch(cflrate, ploc)
    );
  }
}

void
gkyl_pkpm_bgk_collisions_implicit_advance(
  const struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *vel_range, const struct gkyl_range *phase_range,
  const struct gkyl_array *shape, const struct gkyl_array *jacob, const struct gkyl_array *f_lte,
  struct gkyl_array *f
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(f)) {
    return gkyl_pkpm_bgk_collisions_implicit_advance_cu(
      up, conf_range, vel_range, phase_range, shape, jacob, f_lte, f
    );
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, phase_range);
  while (gkyl_range_iter_next(&iter)) {
    long ploc = gkyl_range_idx(phase_range, iter.idx);
    long cloc = gkyl_range_idx(conf_range, iter.idx);
    long vloc = gkyl_range_idx(vel_range, &iter.idx[up->cdim]);
    const double *jacob_d = gkyl_array_cfetch(jacob, cloc);
    pkpm_bgk_collisions_implicit_advance_cell(
      up, gkyl_array_cfetch(shape, cloc), jacob_d[0], gkyl_array_cfetch(f_lte, vloc),
      gkyl_array_fetch(f, ploc)
    );
  }
}

void
gkyl_pkpm_bgk_collisions_shape(
  const struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *rate, const struct gkyl_array *rate_other,
  const struct gkyl_array *temp_ratio, const struct gkyl_array *temp_ratio_other,
  struct gkyl_array *shape
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(shape)) {
    return gkyl_pkpm_bgk_collisions_shape_cu(
      up, conf_range, dt, rate, rate_other, temp_ratio, temp_ratio_other, shape
    );
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    pkpm_bgk_collisions_shape_cell(
      up->num_nodes, dt, gkyl_array_cfetch(rate, loc),
      rate_other ? gkyl_array_cfetch(rate_other, loc) : 0,
      temp_ratio ? gkyl_array_cfetch(temp_ratio, loc) : 0,
      temp_ratio_other ? gkyl_array_cfetch(temp_ratio_other, loc) : 0, gkyl_array_fetch(shape, loc)
    );
  }
}

void
gkyl_pkpm_bgk_collisions_release(struct gkyl_pkpm_bgk_collisions *up)
{
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_pkpm_bgk_collisions *
gkyl_pkpm_bgk_collisions_cu_dev_inew(const struct gkyl_pkpm_bgk_collisions_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_pkpm_bgk_collisions_advance_cu(
  const struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *vel_range, const struct gkyl_range *phase_range,
  const struct gkyl_array *rate, const struct gkyl_array *jacob, const struct gkyl_array *f_lte,
  const struct gkyl_array *f, struct gkyl_array *rhs, struct gkyl_array *cflrate
)
{
  assert(false);
}

void
gkyl_pkpm_bgk_collisions_implicit_advance_cu(
  const struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *vel_range, const struct gkyl_range *phase_range,
  const struct gkyl_array *shape, const struct gkyl_array *jacob, const struct gkyl_array *f_lte,
  struct gkyl_array *f
)
{
  assert(false);
}

void
gkyl_pkpm_bgk_collisions_shape_cu(
  const struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *rate, const struct gkyl_array *rate_other,
  const struct gkyl_array *temp_ratio, const struct gkyl_array *temp_ratio_other,
  struct gkyl_array *shape
)
{
  assert(false);
}

#endif

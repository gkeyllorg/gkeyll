#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_fluid_coll_static.h>
#include <gkyl_fluid_coll_static_priv.h>

void
fluid_coll_static_setup(
  struct gkyl_fluid_coll_static *up, const struct gkyl_fluid_coll_static_inp *inp
)
{
  assert(
    (inp->conf_basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
     inp->conf_basis->b_type == GKYL_BASIS_MODAL_TENSOR) &&
    inp->conf_basis->poly_order == 1
  );
  assert(inp->num_partners >= 1 && inp->num_partners <= GKYL_MAX_SPECIES);
  // the layouts are those of the kernels of the source solve
  assert(GKYL_FLUID_COLL_STATIC_NUM_COEF == FLUID_EM_COUPLING_NUM_FRIC);
  assert(GKYL_FLUID_COLL_STATIC_NUM_AVG == FLUID_EM_COUPLING_NUM_FRIC_AVG);
  up->num_nodes = inp->conf_basis->num_basis;
  up->mass = inp->mass;
  up->num_partners = inp->num_partners;
  up->prim = gkyl_array_acquire(inp->prim);
  for (int i = 0; i < up->num_partners; ++i) {
    up->partner_mass[i] = inp->partner_mass[i];
    up->partner_prim[i] = gkyl_array_acquire(inp->partner_prim[i]);
    up->coef[i] = gkyl_array_acquire(inp->coef[i]);
  }
}

struct gkyl_fluid_coll_static *
gkyl_fluid_coll_static_inew(const struct gkyl_fluid_coll_static_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_fluid_coll_static_cu_dev_inew(inp);
  }
#endif

  struct gkyl_fluid_coll_static *up = gkyl_malloc(sizeof(*up));
  fluid_coll_static_setup(up, inp);
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[inp->conf_basis->ndim - 1];
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_fluid_coll_static_coefs(
  const struct gkyl_fluid_coll_static *up, const struct gkyl_range *conf_range,
  struct gkyl_array *fric
)
{
#ifdef GKYL_HAVE_CUDA
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    return gkyl_fluid_coll_static_coefs_cu(up, conf_range, fric);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    fluid_coll_static_coefs_cell(up, gkyl_array_fetch(fric, loc), loc);
  }
}

void
gkyl_fluid_coll_static_rhs(
  const struct gkyl_fluid_coll_static *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *fric, struct gkyl_array *state,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
#ifdef GKYL_HAVE_CUDA
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    return gkyl_fluid_coll_static_rhs_cu(up, conf_range, jacob, fric, state, cflrate, rhs);
  }
#endif
  // the Jacobian of a right-hand side that carries none: 1 at every node
  const double jacob_unit[FLUID_COLL_STATIC_MAX_NODES] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *jacob_d = jacob ? gkyl_array_cfetch(jacob, loc) : jacob_unit;
    fluid_coll_static_rhs_cell(
      up, jacob_d, gkyl_array_cfetch(fric, loc), gkyl_array_fetch(state, loc),
      gkyl_array_fetch(cflrate, loc), gkyl_array_fetch(rhs, loc), loc
    );
  }
}

void
gkyl_fluid_coll_static_transfer(
  const struct gkyl_fluid_coll_static *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, const struct gkyl_array *avg, struct gkyl_array *transfer
)
{
#ifdef GKYL_HAVE_CUDA
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    return gkyl_fluid_coll_static_transfer_cu(up, conf_range, dt, jacob, avg, transfer);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *jacob_d = gkyl_array_cfetch(jacob, loc);
    fluid_coll_static_transfer_cell(
      up, dt, jacob_d, gkyl_array_cfetch(avg, loc), gkyl_array_fetch(transfer, loc), loc
    );
  }
}

void
gkyl_fluid_coll_static_release(struct gkyl_fluid_coll_static *up)
{
  gkyl_array_release(up->prim);
  for (int i = 0; i < up->num_partners; ++i) {
    gkyl_array_release(up->partner_prim[i]);
    gkyl_array_release(up->coef[i]);
  }
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_fluid_coll_static *
gkyl_fluid_coll_static_cu_dev_inew(const struct gkyl_fluid_coll_static_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_fluid_coll_static_coefs_cu(
  const struct gkyl_fluid_coll_static *up, const struct gkyl_range *conf_range,
  struct gkyl_array *fric
)
{
  assert(false);
}

void
gkyl_fluid_coll_static_rhs_cu(
  const struct gkyl_fluid_coll_static *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *fric, struct gkyl_array *state,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  assert(false);
}

void
gkyl_fluid_coll_static_transfer_cu(
  const struct gkyl_fluid_coll_static *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, const struct gkyl_array *avg, struct gkyl_array *transfer
)
{
  assert(false);
}

#endif

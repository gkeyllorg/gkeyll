#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_pkpm_coll_cross.h>
#include <gkyl_pkpm_coll_cross_priv.h>

void
pkpm_coll_cross_setup(struct gkyl_pkpm_coll_cross *up, const struct gkyl_pkpm_coll_cross_inp *inp)
{
  assert(
    (inp->conf_basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
     inp->conf_basis->b_type == GKYL_BASIS_MODAL_TENSOR) &&
    inp->conf_basis->poly_order == 1
  );
  assert(inp->num_species >= 0 && inp->num_species <= GKYL_MAX_SPECIES);
  up->num_nodes = inp->conf_basis->num_basis;
  up->heat_fac = inp->heat_fac;
  up->num_species = inp->num_species;
  for (int s = 0; s < up->num_species; ++s) {
    struct gkyl_pkpm_coll_cross_species *species = &up->species[s];
    *species = inp->species[s];
    species->prim = gkyl_array_acquire(species->prim);
    species->temp_ratio = gkyl_array_acquire(species->temp_ratio);
    for (int i = 0; i < species->num_partners; ++i) {
      assert(species->partner[i] >= 0 && species->partner[i] < up->num_species);
      species->coef[i] = gkyl_array_acquire(species->coef[i]);
    }
  }
}

struct gkyl_pkpm_coll_cross *
gkyl_pkpm_coll_cross_inew(const struct gkyl_pkpm_coll_cross_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_pkpm_coll_cross_cu_dev_inew(inp);
  }
#endif

  struct gkyl_pkpm_coll_cross *up = gkyl_malloc(sizeof(*up));
  pkpm_coll_cross_setup(up, inp);
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[inp->conf_basis->ndim - 1];
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[inp->conf_basis->ndim - 1];
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_pkpm_coll_cross_prim(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double mass,
  const struct gkyl_array *jacob, const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(prim)) {
    return gkyl_pkpm_coll_cross_prim_cu(up, conf_range, mass, jacob, fluid, prim);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *jacob_d = gkyl_array_cfetch(jacob, loc);
    pkpm_coll_cross_prim_cell(
      up, mass, jacob_d[0], gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(prim, loc)
    );
  }
}

void
gkyl_pkpm_coll_cross_kinetic_moms(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *prim, struct gkyl_array *moms,
  struct gkyl_array *prim_moms
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(moms)) {
    return gkyl_pkpm_coll_cross_kinetic_moms_cu(up, conf_range, jacob, prim, moms, prim_moms);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *jacob_d = gkyl_array_cfetch(jacob, loc);
    pkpm_coll_cross_kinetic_moms_cell(
      up, jacob_d[0], gkyl_array_cfetch(prim, loc), gkyl_array_fetch(moms, loc),
      gkyl_array_fetch(prim_moms, loc)
    );
  }
}

void
gkyl_pkpm_coll_cross_kinetic_prim(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *moms, const struct gkyl_array *prim_moms,
  struct gkyl_array *prim
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(prim)) {
    return gkyl_pkpm_coll_cross_kinetic_prim_cu(up, conf_range, jacob, moms, prim_moms, prim);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *jacob_d = gkyl_array_cfetch(jacob, loc);
    pkpm_coll_cross_kinetic_prim_cell(
      up, jacob_d[0], gkyl_array_cfetch(moms, loc), gkyl_array_cfetch(prim_moms, loc),
      gkyl_array_fetch(prim, loc)
    );
  }
}

void
gkyl_pkpm_coll_cross_coef(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double mass_self,
  double mass_other, const struct gkyl_array *nu_self, const struct gkyl_array *nu_other,
  const struct gkyl_array *prim_self, const struct gkyl_array *prim_other, struct gkyl_array *coef
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(coef)) {
    return gkyl_pkpm_coll_cross_coef_cu(
      up, conf_range, mass_self, mass_other, nu_self, nu_other, prim_self, prim_other, coef
    );
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    pkpm_coll_cross_coef_cell(
      up->num_nodes, mass_self, mass_other, gkyl_array_cfetch(nu_self, loc),
      gkyl_array_cfetch(nu_other, loc), gkyl_array_cfetch(prim_self, loc),
      gkyl_array_cfetch(prim_other, loc), gkyl_array_fetch(coef, loc)
    );
  }
}

void
gkyl_pkpm_coll_cross_kinetic_rate(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double mass_self,
  double mass_other, const struct gkyl_array *nu_self, const struct gkyl_array *nu_other,
  const struct gkyl_array *prim_self, const struct gkyl_array *prim_other, struct gkyl_array *nu_kin
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(nu_kin)) {
    return gkyl_pkpm_coll_cross_kinetic_rate_cu(
      up, conf_range, mass_self, mass_other, nu_self, nu_other, prim_self, prim_other, nu_kin
    );
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    pkpm_coll_cross_kinetic_rate_cell(
      up->num_nodes, up->heat_fac, mass_self, mass_other, gkyl_array_cfetch(nu_self, loc),
      gkyl_array_cfetch(nu_other, loc), gkyl_array_cfetch(prim_self, loc),
      gkyl_array_cfetch(prim_other, loc), gkyl_array_fetch(nu_kin, loc)
    );
  }
}

void
gkyl_pkpm_coll_cross_floor(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range,
  struct gkyl_array *nu_kin
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(nu_kin)) {
    return gkyl_pkpm_coll_cross_floor_cu(up, conf_range, nu_kin);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    double *nu_kin_d = gkyl_array_fetch(nu_kin, loc);
    for (int q = 0; q < up->num_nodes; ++q) {
      nu_kin_d[q] = fmax(nu_kin_d[q], 0.0);
    }
  }
}

void
gkyl_pkpm_coll_cross_advance(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid[]
)
{
#ifdef GKYL_HAVE_CUDA
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    return gkyl_pkpm_coll_cross_advance_cu(up, conf_range, dt, jacob, fluid);
  }
#endif
  double *fluid_d[GKYL_MAX_SPECIES];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *jacob_d = gkyl_array_cfetch(jacob, loc);
    for (int s = 0; s < up->num_species; ++s) {
      fluid_d[s] = gkyl_array_fetch(fluid[s], loc);
    }
    pkpm_coll_cross_advance_cell(up, dt, jacob_d[0], fluid_d, loc);
  }
}

void
gkyl_pkpm_coll_cross_release(struct gkyl_pkpm_coll_cross *up)
{
  for (int s = 0; s < up->num_species; ++s) {
    gkyl_array_release(up->species[s].prim);
    gkyl_array_release(up->species[s].temp_ratio);
    for (int i = 0; i < up->species[s].num_partners; ++i) {
      gkyl_array_release(up->species[s].coef[i]);
    }
  }
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_pkpm_coll_cross *
gkyl_pkpm_coll_cross_cu_dev_inew(const struct gkyl_pkpm_coll_cross_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_pkpm_coll_cross_prim_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double mass,
  const struct gkyl_array *jacob, const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  assert(false);
}

void
gkyl_pkpm_coll_cross_kinetic_moms_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *prim, struct gkyl_array *moms,
  struct gkyl_array *prim_moms
)
{
  assert(false);
}

void
gkyl_pkpm_coll_cross_kinetic_prim_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *moms, const struct gkyl_array *prim_moms,
  struct gkyl_array *prim
)
{
  assert(false);
}

void
gkyl_pkpm_coll_cross_coef_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double mass_self,
  double mass_other, const struct gkyl_array *nu_self, const struct gkyl_array *nu_other,
  const struct gkyl_array *prim_self, const struct gkyl_array *prim_other, struct gkyl_array *coef
)
{
  assert(false);
}

void
gkyl_pkpm_coll_cross_kinetic_rate_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double mass_self,
  double mass_other, const struct gkyl_array *nu_self, const struct gkyl_array *nu_other,
  const struct gkyl_array *prim_self, const struct gkyl_array *prim_other, struct gkyl_array *nu_kin
)
{
  assert(false);
}

void
gkyl_pkpm_coll_cross_floor_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range,
  struct gkyl_array *nu_kin
)
{
  assert(false);
}

void
gkyl_pkpm_coll_cross_advance_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid[]
)
{
  assert(false);
}

#endif

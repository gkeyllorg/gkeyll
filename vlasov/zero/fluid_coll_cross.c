#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_fluid_coll_cross.h>
#include <gkyl_fluid_coll_cross_priv.h>

void
fluid_coll_cross_setup(struct gkyl_fluid_coll_cross *up, const struct gkyl_fluid_coll_cross_inp *inp)
{
  assert(
    (inp->conf_basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
     inp->conf_basis->b_type == GKYL_BASIS_MODAL_TENSOR) &&
    inp->conf_basis->poly_order == 1
  );
  assert(inp->num_species >= 2 && inp->num_species <= GKYL_MAX_SPECIES);
  up->num_nodes = inp->conf_basis->num_basis;
  up->num_species = inp->num_species;
  up->num_pairs = 0;
  for (int s = 0; s < up->num_species; ++s) {
    const struct gkyl_fluid_coll_cross_species *species = &inp->species[s];
    up->mass[s] = species->mass;
    up->is_sr[s] = species->sr_eqn != 0;
    if (up->is_sr[s]) {
      assert(species->sr_eqn->type == GKYL_EQN_SR_EULER);
      up->eos[s] = container_of(species->sr_eqn, struct wv_sr_euler, eqn)->eos;
    } else {
      up->eos[s] = (struct sr_euler_eos){};
    }
    up->temp_ratio[s] = gkyl_array_acquire(species->temp_ratio);
    up->prim_nodal[s] = 0;
    if (!up->is_sr[s]) {
      up->prim_nodal[s] = gkyl_array_acquire(species->prim);
    }
    up->num_partners[s] = species->num_partners;
    for (int i = 0; i < species->num_partners; ++i) {
      int r = species->partner[i];
      assert(r >= 0 && r < up->num_species && r != s);
      // Every pair once, from its first species; the partner lists it back with the same model.
      const struct gkyl_fluid_coll_cross_species *other = &inp->species[r];
      int back = -1;
      for (int j = 0; j < other->num_partners; ++j) {
        back = other->partner[j] == s ? j : back;
      }
      assert(back >= 0 && other->model[back] == species->model[i]);
      // The Greene closure is that of Newtonian species; the Coulomb matrix is tabulated in units
      // of the speed of light, that of special relativistic species (c = 1).
      bool is_greene = species->model[i] == GKYL_FLUID_COLL_CROSS_GREENE;
      assert(is_greene ? !species->sr_eqn && !other->sr_eqn : species->sr_eqn && other->sr_eqn);
      up->partner[s][i] = r;
      if (s < r) {
        // the coefficient of the pair is that of its first species
        int p = up->num_pairs++;
        up->pair[p][0] = s;
        up->pair[p][1] = r;
        up->model[p] = species->model[i];
        up->coef[p] = gkyl_array_acquire(species->coef[i]);
        up->partner_pair[s][i] = p;
        up->partner_pair[r][back] = p;
      }
    }
  }
  up->all_greene = true;
  for (int p = 0; p < up->num_pairs; ++p) {
    up->all_greene = up->all_greene && up->model[p] == GKYL_FLUID_COLL_CROSS_GREENE;
  }
  if (!up->all_greene && up->num_species > FLUID_COLL_CROSS_NEWTON_MAX_SPECIES) {
    gkyl_exit(
      "gkyl_fluid_coll_cross: the Newton step (a pair not of the Greene closure) takes at most "
      "FLUID_COLL_CROSS_NEWTON_MAX_SPECIES (4) species."
    );
  }
}

// The methods of the species and of the pairs on the host.
static void
fluid_coll_cross_set_methods(struct gkyl_fluid_coll_cross *up, int cdim)
{
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[cdim - 1];
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[cdim - 1];
  for (int s = 0; s < up->num_species; ++s) {
    up->prim[s] = up->is_sr[s] ? fluid_coll_cross_prim_sr : fluid_coll_cross_prim_newtonian;
    up->state[s] = up->is_sr[s] ? fluid_coll_cross_state_sr : fluid_coll_cross_state_newtonian;
  }
  for (int p = 0; p < up->num_pairs; ++p) {
    up->matrix[p] = up->model[p] == GKYL_FLUID_COLL_CROSS_GREENE ? fluid_coll_cross_matrix_greene :
                                                                   fluid_coll_cross_matrix_coulomb;
  }
  up->advance_cell = up->all_greene ? fluid_coll_cross_advance_cell_greene :
                                      fluid_coll_cross_advance_cell_newton;
  up->advance_cell_at = up->all_greene ? fluid_coll_cross_advance_cell_greene_at :
                                         fluid_coll_cross_advance_cell_newton_at;
  up->greene_solve = fluid_coll_cross_greene_solve(up->num_species);
}

struct gkyl_fluid_coll_cross *
gkyl_fluid_coll_cross_inew(const struct gkyl_fluid_coll_cross_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_fluid_coll_cross_cu_dev_inew(inp);
  }
#endif

  struct gkyl_fluid_coll_cross *up = gkyl_malloc(sizeof(*up));
  fluid_coll_cross_setup(up, inp);
  fluid_coll_cross_set_methods(up, inp->conf_basis->ndim);
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_fluid_coll_cross_advance(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid[]
)
{
#ifdef GKYL_HAVE_CUDA
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    return gkyl_fluid_coll_cross_advance_cu(up, conf_range, dt, jacob, fluid);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *jacob_d = gkyl_array_cfetch(jacob, loc);
    double *fluid_d[GKYL_MAX_SPECIES];
    for (int s = 0; s < up->num_species; ++s) {
      fluid_d[s] = gkyl_array_fetch(fluid[s], loc);
    }
    up->advance_cell(up, dt, jacob_d, fluid_d, loc);
  }
}

void
gkyl_fluid_coll_cross_advance_at(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid_rate[],
  struct gkyl_array *const fluid[]
)
{
#ifdef GKYL_HAVE_CUDA
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    return gkyl_fluid_coll_cross_advance_at_cu(up, conf_range, dt, jacob, fluid_rate, fluid);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *jacob_d = gkyl_array_cfetch(jacob, loc);
    double *fluid_d[GKYL_MAX_SPECIES];
    const double *fluid_rate_d[GKYL_MAX_SPECIES];
    for (int s = 0; s < up->num_species; ++s) {
      fluid_d[s] = gkyl_array_fetch(fluid[s], loc);
      fluid_rate_d[s] = gkyl_array_cfetch(fluid_rate[s], loc);
    }
    up->advance_cell_at(up, dt, jacob_d, fluid_rate_d, fluid_d, loc);
  }
}

void
gkyl_fluid_coll_cross_transfer(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, const struct gkyl_array *const prim[],
  struct gkyl_array *const transfer[]
)
{
  assert(up->all_greene);
#ifdef GKYL_HAVE_CUDA
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    return gkyl_fluid_coll_cross_transfer_cu(up, conf_range, dt, jacob, prim, transfer);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *jacob_d = gkyl_array_cfetch(jacob, loc);
    const double *prim_d[GKYL_MAX_SPECIES];
    double *transfer_d[GKYL_MAX_SPECIES];
    for (int s = 0; s < up->num_species; ++s) {
      prim_d[s] = gkyl_array_cfetch(prim[s], loc);
      transfer_d[s] = gkyl_array_fetch(transfer[s], loc);
    }
    fluid_coll_cross_transfer_cell(up, dt, jacob_d, prim_d, transfer_d, loc);
  }
}

void
gkyl_fluid_coll_cross_transfer_avg(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, const struct gkyl_array *const prim[],
  const struct gkyl_array *const avg[], struct gkyl_array *const transfer[]
)
{
  assert(up->all_greene && !GKYL_IS_CU_ALLOC(up->flags));
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *jacob_d = gkyl_array_cfetch(jacob, loc);
    const double *prim_d[GKYL_MAX_SPECIES], *avg_d[GKYL_MAX_SPECIES];
    double *transfer_d[GKYL_MAX_SPECIES];
    for (int s = 0; s < up->num_species; ++s) {
      prim_d[s] = gkyl_array_cfetch(prim[s], loc);
      avg_d[s] = gkyl_array_cfetch(avg[s], loc);
      transfer_d[s] = gkyl_array_fetch(transfer[s], loc);
    }
    fluid_coll_cross_transfer_avg_cell(up, dt, jacob_d, prim_d, avg_d, transfer_d, loc);
  }
}

void
gkyl_fluid_coll_cross_exchange(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *const fluid[],
  struct gkyl_array *const exch[]
)
{
  assert(!GKYL_IS_CU_ALLOC(up->flags)); // a diagnostic of written states, on the host
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *jacob_d = gkyl_array_cfetch(jacob, loc);
    const double *fluid_d[GKYL_MAX_SPECIES];
    double *exch_d[GKYL_MAX_SPECIES];
    for (int s = 0; s < up->num_species; ++s) {
      fluid_d[s] = gkyl_array_cfetch(fluid[s], loc);
      exch_d[s] = exch[s] ? gkyl_array_fetch(exch[s], loc) : 0;
    }
    fluid_coll_cross_exchange_cell(up, jacob_d, fluid_d, exch_d, loc);
  }
}

void
gkyl_fluid_coll_cross_release(struct gkyl_fluid_coll_cross *up)
{
  for (int s = 0; s < up->num_species; ++s) {
    gkyl_array_release(up->temp_ratio[s]);
    if (up->prim_nodal[s]) {
      gkyl_array_release(up->prim_nodal[s]);
    }
  }
  for (int p = 0; p < up->num_pairs; ++p) {
    gkyl_array_release(up->coef[p]);
  }
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_fluid_coll_cross *
gkyl_fluid_coll_cross_cu_dev_inew(const struct gkyl_fluid_coll_cross_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_fluid_coll_cross_advance_cu(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid[]
)
{
  assert(false);
}

void
gkyl_fluid_coll_cross_advance_at_cu(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid_rate[],
  struct gkyl_array *const fluid[]
)
{
  assert(false);
}

void
gkyl_fluid_coll_cross_transfer_cu(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, const struct gkyl_array *const prim[],
  struct gkyl_array *const transfer[]
)
{
  assert(false);
}

#endif

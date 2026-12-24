#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_calc_fluid_em_coupling.h>
#include <gkyl_dg_calc_fluid_em_coupling_priv.h>
#include <gkyl_util.h>

void
dg_calc_fluid_em_coupling_setup(
  struct gkyl_dg_calc_fluid_em_coupling *up, const struct gkyl_dg_calc_fluid_em_coupling_inp *inp
)
{
  up->conf_range = *inp->conf_range;

  // Boolean for whether or not self-consistent EM fields are static
  up->is_field_static = inp->is_field_static;

  // Needed constants for the source solve
  assert(inp->num_species > 0 && inp->num_species <= GKYL_MAX_SPECIES);
  up->num_species = inp->num_species;
  up->epsilon0 = inp->epsilon0;
  for (int n = 0; n < inp->num_species; ++n) {
    up->qbym[n] = inp->qbym[n];
    up->has_energy[n] = inp->has_energy ? inp->has_energy[n] : true;
    up->app_accel[n] = gkyl_array_acquire(inp->app_accel[n]);
  }
  // Special relativistic species: their equation of state, which gives the isentrope of the solve.
  // The device updater takes instead the copy whose tables are in device memory
  // (gkyl_dg_calc_fluid_em_coupling_cu_dev_inew).
  up->num_sr = 0;
  for (int n = 0; n < inp->num_species; ++n) {
    up->is_sr[n] = inp->sr_eqn && inp->sr_eqn[n];
    up->sr_eos[n] = (struct sr_euler_eos){0};
    if (up->is_sr[n]) {
      assert(inp->sr_eqn[n]->type == GKYL_EQN_SR_EULER && up->has_energy[n]);
      up->sr_eos[n] = container_of(inp->sr_eqn[n], struct wv_sr_euler, eqn)->eos;
      up->num_sr += 1;
    }
  }
  up->ext_em = gkyl_array_acquire(inp->ext_em);
  up->app_current = gkyl_array_acquire(inp->app_current);
  up->curl_current = gkyl_array_acquire(inp->curl_current);
  up->sigma = inp->sigma ? gkyl_array_acquire(inp->sigma) : 0;
  up->jacob = inp->jacob ? gkyl_array_acquire(inp->jacob) : 0;
  up->jacob_em = inp->jacob_em ? gkyl_array_acquire(inp->jacob_em) : 0;
  // Collisions with static species: Newtonian species only (the solve of a relativistic species
  // has no friction).
  up->has_fric = inp->fric != 0;
  assert(!(up->has_fric && up->num_sr > 0));
  for (int n = 0; n < inp->num_species; ++n) {
    up->fric[n] = up->has_fric && inp->fric[n] ? gkyl_array_acquire(inp->fric[n]) : 0;
    up->fric_avg[n] = inp->fric_avg && inp->fric_avg[n] ? gkyl_array_acquire(inp->fric_avg[n]) : 0;
  }
  // Collisions among the species: Newtonian species with an energy only.
  up->has_coll = inp->mass != 0;
  up->dt_share = 0.0;
  up->num_pairs = up->has_coll ? inp->num_pairs : 0;
  for (int p = 0; p < up->num_pairs; ++p) {
    up->pair[p][0] = inp->pair[p][0];
    up->pair[p][1] = inp->pair[p][1];
    up->coef[p] = gkyl_array_acquire(inp->coef[p]);
  }
  for (int n = 0; n < (up->has_coll ? inp->num_species : 0); ++n) {
    assert(up->has_energy[n] && !up->is_sr[n]);
    up->mass[n] = inp->mass[n];
    up->force[n] = gkyl_array_acquire(inp->force[n]);
    up->share[n] = gkyl_array_acquire(inp->share[n]);
  }
}

struct gkyl_dg_calc_fluid_em_coupling *
gkyl_dg_calc_fluid_em_coupling_inew(const struct gkyl_dg_calc_fluid_em_coupling_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_calc_fluid_em_coupling_cu_dev_inew(inp);
  }
#endif
  gkyl_dg_calc_fluid_em_coupling *up = gkyl_malloc(sizeof(gkyl_dg_calc_fluid_em_coupling));
  dg_calc_fluid_em_coupling_setup(up, inp);
  up->fluid_em_coupling = choose_fluid_em_coupling_kern(
    inp->conf_basis->b_type, inp->conf_basis->ndim, inp->conf_basis->poly_order
  );
  up->fluid_em_coupling_sr = choose_fluid_em_coupling_sr_kern(
    inp->conf_basis->b_type, inp->conf_basis->ndim, inp->conf_basis->poly_order
  );
  up->fluid_em_coupling_fric = choose_fluid_em_coupling_fric_kern(
    inp->conf_basis->b_type, inp->conf_basis->ndim, inp->conf_basis->poly_order
  );

  up->fluid_em_coupling_coll = ser_fluid_em_coupling_coll_kernels[inp->conf_basis->ndim - 1];
  up->fluid_em_coupling_start = ser_fluid_em_coupling_start_kernels[inp->conf_basis->ndim - 1];
  up->fluid_em_coupling_blend = ser_fluid_em_coupling_blend_kernels[inp->conf_basis->ndim - 1];

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host

  return up;
}

void
gkyl_dg_calc_fluid_em_coupling_advance(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt, struct gkyl_array *const fluid[],
  struct gkyl_array *em
)
{
#ifdef GKYL_HAVE_CUDA
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    return gkyl_dg_calc_fluid_em_coupling_advance_cu(up, dt, fluid, em);
  }
#endif
  // Solve the nodes of every cell.
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->conf_range, iter.idx);
    dg_calc_fluid_em_coupling_cell(up, dt, fluid, em, loc);
  }
}

void
gkyl_dg_calc_fluid_em_coupling_start(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt, struct gkyl_array *const fluid[],
  struct gkyl_array *em
)
{
  assert(!GKYL_IS_CU_ALLOC(up->flags)); // host only
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->conf_range, iter.idx);
    const double *app_accels[GKYL_MAX_SPECIES], *frics[GKYL_MAX_SPECIES];
    const double *forces[GKYL_MAX_SPECIES], *coefs[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES];
    double *fluids[GKYL_MAX_SPECIES], *avgs[GKYL_MAX_SPECIES];
    for (int n = 0; n < up->num_species; ++n) {
      app_accels[n] = (const double *)gkyl_array_cfetch(up->app_accel[n], loc);
      fluids[n] = (double *)gkyl_array_fetch(fluid[n], loc);
      frics[n] = up->fric[n] ? (const double *)gkyl_array_cfetch(up->fric[n], loc) : 0;
      forces[n] = up->has_coll ? (const double *)gkyl_array_cfetch(up->force[n], loc) : 0;
      avgs[n] = up->fric_avg[n] ? (double *)gkyl_array_fetch(up->fric_avg[n], loc) : 0;
    }
    for (int p = 0; p < up->num_pairs; ++p) {
      coefs[p] = (const double *)gkyl_array_cfetch(up->coef[p], loc);
    }
    up->fluid_em_coupling_start(
      up->num_species, up->has_coll ? up->mass : 0, up->qbym, up->has_energy, up->is_sr, up->sr_eos,
      up->epsilon0, up->is_field_static, dt, up->dt_share > 0.0 ? up->dt_share : dt, app_accels,
      (const double *)gkyl_array_cfetch(up->ext_em, loc),
      (const double *)gkyl_array_cfetch(up->app_current, loc),
      (const double *)gkyl_array_cfetch(up->curl_current, loc),
      up->sigma ? (const double *)gkyl_array_cfetch(up->sigma, loc) : 0,
      up->jacob ? (const double *)gkyl_array_cfetch(up->jacob, loc) : 0,
      up->jacob_em ? (const double *)gkyl_array_cfetch(up->jacob_em, loc) : 0, up->num_pairs,
      up->pair, coefs, up->has_fric || up->has_coll ? frics : 0, up->has_coll ? forces : 0,
      up->has_fric || up->has_coll ? avgs : 0, fluids, (double *)gkyl_array_fetch(em, loc)
    );
  }
}

void
gkyl_dg_calc_fluid_em_coupling_blend(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double w, struct gkyl_array *const fluid_old[],
  struct gkyl_array *const fluid[], const struct gkyl_array *em_old, struct gkyl_array *em
)
{
  assert(!GKYL_IS_CU_ALLOC(up->flags)); // host only
  int ncomp[GKYL_MAX_SPECIES];
  for (int n = 0; n < up->num_species; ++n) {
    ncomp[n] = fluid[n]->ncomp / (1 << up->conf_range.ndim); // p = 1: 2^cdim basis functions
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->conf_range, iter.idx);
    const double *fluids_old[GKYL_MAX_SPECIES];
    double *fluids[GKYL_MAX_SPECIES];
    for (int n = 0; n < up->num_species; ++n) {
      fluids_old[n] = (const double *)gkyl_array_cfetch(fluid_old[n], loc);
      fluids[n] = (double *)gkyl_array_fetch(fluid[n], loc);
    }
    up->fluid_em_coupling_blend(
      up->num_species, ncomp, up->has_energy, up->is_sr, up->sr_eos,
      up->jacob ? (const double *)gkyl_array_cfetch(up->jacob, loc) : 0, w, fluids_old, fluids,
      em_old ? (const double *)gkyl_array_cfetch(em_old, loc) : 0,
      em_old ? (double *)gkyl_array_fetch(em, loc) : 0
    );
  }
}

void
gkyl_dg_calc_fluid_em_coupling_set_share_dt(
  struct gkyl_dg_calc_fluid_em_coupling *up, double dt_share
)
{
  up->dt_share = dt_share;
}

void
gkyl_dg_calc_fluid_em_coupling_release(gkyl_dg_calc_fluid_em_coupling *up)
{
  for (int n = 0; n < up->num_species; ++n) {
    gkyl_array_release(up->app_accel[n]);
  }
  gkyl_array_release(up->ext_em);
  gkyl_array_release(up->app_current);
  gkyl_array_release(up->curl_current);
  if (up->sigma) {
    gkyl_array_release(up->sigma);
  }
  if (up->jacob) {
    gkyl_array_release(up->jacob);
  }
  if (up->jacob_em) {
    gkyl_array_release(up->jacob_em);
  }
  for (int n = 0; n < up->num_species; ++n) {
    if (up->fric[n]) {
      gkyl_array_release(up->fric[n]);
    }
    if (up->fric_avg[n]) {
      gkyl_array_release(up->fric_avg[n]);
    }
  }
  for (int p = 0; p < up->num_pairs; ++p) {
    gkyl_array_release(up->coef[p]);
  }
  for (int n = 0; n < (up->has_coll ? up->num_species : 0); ++n) {
    gkyl_array_release(up->force[n]);
    gkyl_array_release(up->share[n]);
  }
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }

  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_calc_fluid_em_coupling *
gkyl_dg_calc_fluid_em_coupling_cu_dev_inew(const struct gkyl_dg_calc_fluid_em_coupling_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_dg_calc_fluid_em_coupling_advance_cu(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt, struct gkyl_array *const fluid[],
  struct gkyl_array *em
)
{
  assert(false);
}

#endif

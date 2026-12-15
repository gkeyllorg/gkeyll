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
  for (int n = 0; n < (up->has_fric ? inp->num_species : 0); ++n) {
    up->fric[n] = gkyl_array_acquire(inp->fric[n]);
    up->fric_avg[n] = gkyl_array_acquire(inp->fric_avg[n]);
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
  for (int n = 0; n < (up->has_fric ? up->num_species : 0); ++n) {
    gkyl_array_release(up->fric[n]);
    gkyl_array_release(up->fric_avg[n]);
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

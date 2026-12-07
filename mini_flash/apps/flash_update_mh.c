#include <gkyl_app_priv.h>
#include <gkyl_flash_priv.h>
#include <gkyl_flash.h>

// Take a single time step of the hybrid Euler-PKPM system with the MUSCL-Hancock
// fluid scheme and suggested time step dt0. Both pieces are evaluated from
// (f^n, U^n):
//   - fluid: one MUSCL-Hancock step (second order in time), then the kinetic
//     closure fluxes as an operator-split source using u^n;
//   - kinetic: one forward Euler step.
// The time step is set before the update from the fluid and kinetic CFL
// conditions and is never larger than dt0. If the fluid state at t^n is
// unphysical (NaN wave speeds), nothing is updated and success is false.
struct gkyl_update_status
gkyl_flash_update_mh(gkyl_flash_app *app, double dt0)
{
  app->stat.nfeuler += 1;
  struct timespec tm = gkyl_wall_clock();

  struct gkyl_update_status st = {.success = true};
  int ns = app->num_species;

  // Fluid time step. A NaN max_dt signals an unphysical state; check it
  // explicitly because fmin silently drops NaN.
  double dt_flu = DBL_MAX;
  for (int i = 0; i < ns; ++i) {
    struct flash_fluid_species *fs = &app->fluid_species[i];
    double dt1 = flash_fluid_species_max_dt(app, fs, fs->fluid);
    if (isnan(dt1)) {
      st.success = false;
      st.dt_actual = 0.0;
      st.dt_suggested = dt0;
      app->stat.fwd_euler_tm += gkyl_time_diff_now_sec(tm);
      return st;
    }
    dt_flu = fmin(dt_flu, dt1);
  }

  flash_field_calc_bvar(app, app->field, app->field->em);

  // PKPM variables, coupling fluxes and kinetic RHS (stored in f1) from (f^n, U^n).
  double dt_kin = DBL_MAX;
  for (int i = 0; i < ns; ++i) {
    struct flash_species *s = &app->species[i];
    const struct gkyl_array *fluid = app->fluid_species[i].fluid;

    // Compute PKPM moments, [rho, p_par, p_perp].
    flash_species_calc_pkpm_moms(app, s, s->f);

    // Interpolate fluid momentum density vector onto kinetic grid.
    flash_species_interp_rhou_to_dg(app, s, fluid);

    // Coupling moments, pressure force div(p_par b_hat) and primitive variables.
    flash_species_calc_pkpm_vars(app, s, s->f);

    // Acceleration variables and Laguerre coupling sources.
    flash_species_calc_pkpm_update_vars(app, s, s->f);

    // Flux contributions to the Euler system from the kinetic closure.
    flash_species_calc_coupling_fluxes(app, s, s->f);

    dt_kin = fmin(dt_kin, flash_species_rhs(app, s, s->f, s->f1));
  }

  // No "close enough" bump to dt0: the MUSCL-Hancock CFL limit is strict.
  double dt_max = fmin(dt_flu, dt_kin);
  double dt = dt0 < dt_max ? dt0 : dt_max;
  st.dt_actual = dt;
  st.dt_suggested = dt_max;

  for (int i = 0; i < ns; ++i) {
    struct flash_species *s = &app->species[i];
    struct flash_fluid_species *fs = &app->fluid_species[i];

    // Fluid: U^{n+1} in fluid1, then copy back.
    flash_fluid_species_update_mh(app, dt, s, fs, fs->fluid, fs->fluid1);
    gkyl_array_copy_range(fs->fluid, fs->fluid1, &fs->local_ext);

    // Kinetic: f^{n+1} = f^n + dt*RHS(f^n, U^n).
    gkyl_array_accumulate(gkyl_array_scale(s->f1, dt), 1.0, s->f);
    gkyl_array_copy_range(s->f, s->f1, &s->local_ext);

    flash_species_apply_bc(app, s, s->f);
    flash_fluid_species_apply_bc(app, fs, fs->fluid);
  }

  app->stat.fwd_euler_tm += gkyl_time_diff_now_sec(tm);

  return st;
}

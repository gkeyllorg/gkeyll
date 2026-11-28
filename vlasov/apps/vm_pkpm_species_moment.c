#include <assert.h>
#include <gkyl_vlasov_priv.h>

// initialize species moment object with the given mass factor (1.0 for the moments of
// the normalized distributions)
void
vm_pkpm_species_moment_init_mass(
  struct gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_species_moment *sm,
  bool is_diag, double mass
)
{
  sm->mcalc = gkyl_dg_updater_moment_pkpm_inew(&(struct gkyl_dg_updater_moment_pkpm_inp){
    .phase_grid = &s->kinetic->grid,
    .conf_basis = &app->basis,
    .phase_basis = &s->kinetic->basis,
    .conf_range = &app->local,
    .vel_range = &s->kinetic->local_vel,
    .vel_map = s->kinetic->vel_map,
    .mass = mass,
    .is_diag = is_diag,
    .use_gpu = app->use_gpu,
  });
  int num_mom = gkyl_dg_updater_moment_pkpm_num_mom(sm->mcalc);

  sm->marr = mkarr(app->use_gpu, num_mom * app->basis.num_basis, app->local_ext.volume);
  sm->marr_host = sm->marr;
  if (app->use_gpu) {
    sm->marr_host = mkarr(false, num_mom * app->basis.num_basis, app->local_ext.volume);
  }
}

// initialize species moment object with the species mass
void
vm_pkpm_species_moment_init(
  struct gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_species_moment *sm,
  bool is_diag
)
{
  vm_pkpm_species_moment_init_mass(app, s, sm, is_diag, s->mass);
}

void
vm_pkpm_species_moment_calc(
  const struct vm_pkpm_species_moment *sm, const struct gkyl_range phase_rng,
  const struct gkyl_range conf_rng, const struct gkyl_array *fin
)
{
  gkyl_dg_updater_moment_pkpm_advance(sm->mcalc, &phase_rng, &conf_rng, fin, sm->marr);
}

// compute moments of an arbitrary phase-space array into a separate output array
// (for the moments of the configuration pass's right-hand side, keeping marr untouched)
void
vm_pkpm_species_moment_calc_into(
  const struct vm_pkpm_species_moment *sm, const struct gkyl_range phase_rng,
  const struct gkyl_range conf_rng, const struct gkyl_array *fin, struct gkyl_array *mout
)
{
  gkyl_dg_updater_moment_pkpm_advance(sm->mcalc, &phase_rng, &conf_rng, fin, mout);
}

// Diagnostic moments of the normalized state: the moments [rho, M1, p_par, p_perp, q_par,
// q_perp, r_parpar, r_parperp] of the normalized distributions [F, G] (mass-weighted)
// times n xi^k, k = [0, 1, 2, 2, 3, 3, 4, 4], n = rho/m from the fluid array (leading block) and xi the
// nodal thermal speed (weak products projected onto p=1). prim_io is used as scratch
// (it is rebuilt by the diagnostics afterwards); xi must be current.
void
vm_pkpm_species_moment_diag_calc(
  struct gkyl_vlasov_app *app, struct vlasov_species *s, const struct gkyl_range phase_rng,
  const struct gkyl_range conf_rng, const struct gkyl_array *fin, const struct gkyl_array *fluid
)
{
  int nc = app->basis.num_basis;
  int num_mom = gkyl_dg_updater_moment_pkpm_num_mom(s->kinetic->pkpm.moms_diag.mcalc);
  static const int xi_pow[8] = {0, 1, 2, 2, 3, 3, 4, 4};
  // n = rho/m from the PHYSICAL density; the moments of the evolved J [F, G] carry one factor
  // of the position-map Jacobian, divided out at the end.
  gkyl_vlasov_position_map_divide_jacobpos_conf(
    app->pos_map, &conf_rng, fluid->ncomp, fluid, s->fluid->pkpm.fluid_no_J
  );
  gkyl_array_set_offset(s->fluid->pkpm.rho, 1.0 / s->mass, s->fluid->pkpm.fluid_no_J, 0);
  gkyl_dg_updater_moment_pkpm_advance(
    s->kinetic->pkpm.moms_diag.mcalc, &phase_rng, &conf_rng, fin, s->fluid->pkpm.prim_io
  );
  for (int c = 0; c < num_mom; ++c) {
    gkyl_dg_mul_op_range(
      &app->basis, c, s->kinetic->pkpm.moms_diag.marr, 0, s->fluid->pkpm.rho, c,
      s->fluid->pkpm.prim_io, &conf_rng
    );
    for (int k = xi_pow[c]; k > 0; k -= 2) {
      gkyl_dg_mul_op_range(
        &app->basis, 0, s->fluid->pkpm.scratch, c, s->kinetic->pkpm.moms_diag.marr, k > 1 ? 1 : 0,
        s->fluid->pkpm.xi, &conf_rng
      );
      gkyl_array_set_offset_range(
        s->kinetic->pkpm.moms_diag.marr, 1.0, s->fluid->pkpm.scratch, c * nc, &conf_rng
      );
    }
  }
  gkyl_vlasov_position_map_divide_jacobpos_conf(
    app->pos_map, &conf_rng, s->kinetic->pkpm.moms_diag.marr->ncomp,
    s->kinetic->pkpm.moms_diag.marr, s->kinetic->pkpm.moms_diag.marr
  );
}

// release memory for moment data object
void
vm_pkpm_species_moment_release(
  const struct gkyl_vlasov_app *app, const struct vm_pkpm_species_moment *sm
)
{
  if (app->use_gpu) {
    gkyl_array_release(sm->marr_host);
  }

  gkyl_dg_updater_moment_pkpm_release(sm->mcalc);
  gkyl_array_release(sm->marr);
}

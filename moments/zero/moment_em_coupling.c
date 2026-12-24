#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_fv_proj.h>
#include <gkyl_moment_em_coupling.h>
#include <gkyl_moment_em_coupling_priv.h>
#include <gkyl_mat.h>
#include <gkyl_wv_euler.h>

gkyl_moment_em_coupling *
gkyl_moment_em_coupling_new(struct gkyl_moment_em_coupling_inp inp)
{
  gkyl_moment_em_coupling *mom_em = gkyl_malloc(sizeof(gkyl_moment_em_coupling));

  mom_em->grid = *(inp.grid);
  mom_em->ndim = mom_em->grid.ndim;
  mom_em->nfluids = inp.nfluids;
  for (int i = 0; i < mom_em->nfluids; i++) {
    mom_em->param[i] = inp.param[i];
  }

  mom_em->epsilon0 = inp.epsilon0;
  mom_em->mu0 = inp.mu0;

  for (int i = 0; i < mom_em->nfluids; i++) {
    // A neutral species need not give a mass.
    mom_em->qbym[i] = inp.param[i].charge != 0.0 ? inp.param[i].charge / inp.param[i].mass : 0.0;
    mom_em->is_sr[i] = inp.param[i].type == GKYL_EQN_SR_EULER;
    if (mom_em->is_sr[i]) {
      if (!inp.param[i].equation) {
        gkyl_exit("gkyl_moment_em_coupling_new: a special relativistic species needs its equation "
                  "object.");
      }
      mom_em->sr_eos[i] = container_of(inp.param[i].equation, struct wv_sr_euler, eqn)->eos;
    }
  }

  mom_em->static_field = inp.static_field;
  mom_em->t_ramp_E = inp.t_ramp_E;
  if (mom_em->t_ramp_E != 0.0) {
    mom_em->ramp_app_E = true;
  } else {
    mom_em->ramp_app_E = false;
  }
  mom_em->t_ramp_curr = inp.t_ramp_curr;
  if (mom_em->t_ramp_curr != 0.0) {
    mom_em->ramp_app_curr = true;
  } else {
    mom_em->ramp_app_curr = false;
  }

  mom_em->has_collision = inp.has_collision;
  mom_em->use_rel = inp.use_rel;

  if (mom_em->has_collision) {
    for (int i = 0; i < mom_em->nfluids; i++) {
      if (inp.param[i].type != GKYL_EQN_EULER) {
        gkyl_exit("gkyl_moment_em_coupling_new: the collisions are those of Euler fluids.");
      }
      if (!(inp.param[i].mass > 0.0)) {
        gkyl_exit("gkyl_moment_em_coupling_new: a species with collisions needs its mass.");
      }
      const struct gkyl_wv_eqn *eqn = inp.param[i].equation;
      mom_em->coll_cv[i] = eqn ? 1.0 / (gkyl_wv_euler_gas_gamma(eqn) - 1.0) : 1.5;
      for (int j = 0; j < mom_em->nfluids; j++) {
        if (inp.nu_base[i][j] != inp.nu_base[j][i] || inp.nu_base[i][j] < 0.0) {
          gkyl_exit("gkyl_moment_em_coupling_new: nu_base must be symmetric and not negative.");
        }
        mom_em->nu_base[i][j] = inp.nu_base[i][j];
      }
    }
  } else {
    for (int i = 0; i < mom_em->nfluids; i++) {
      for (int j = 0; j < mom_em->nfluids; j++) {
        mom_em->nu_base[i][j] = 0.0;
      }
    }
  }

  mom_em->use_explicit_em_coupling = inp.use_explicit_em_coupling;

  mom_em->has_nT_sources = inp.has_nT_sources;

  mom_em->has_volume_sources = inp.has_volume_sources;
  if (mom_em->has_volume_sources) {
    mom_em->volume_gas_gamma = inp.volume_gas_gamma;
    mom_em->volume_U0 = inp.volume_U0;
    mom_em->volume_R0 = inp.volume_R0;
  }

  mom_em->has_reactive_sources = inp.has_reactive_sources;
  if (mom_em->has_reactive_sources) {
    mom_em->reactivity_gas_gamma = inp.reactivity_gas_gamma;
    mom_em->reactivity_specific_heat_capacity = inp.reactivity_specific_heat_capacity;
    mom_em->reactivity_energy_of_formation = inp.reactivity_energy_of_formation;
    mom_em->reactivity_ignition_temperature = inp.reactivity_ignition_temperature;
    mom_em->reactivity_reaction_rate = inp.reactivity_reaction_rate;
  }

  mom_em->has_einstein_medium_sources = inp.has_einstein_medium_sources;
  if (mom_em->has_einstein_medium_sources) {
    mom_em->medium_gas_gamma = inp.medium_gas_gamma;
    mom_em->medium_kappa = inp.medium_kappa;
  }

  mom_em->has_gr_twofluid_sources = inp.has_gr_twofluid_sources;
  if (mom_em->has_gr_twofluid_sources) {
    mom_em->gr_twofluid_mass_elc = inp.gr_twofluid_mass_elc;
    mom_em->gr_twofluid_mass_ion = inp.gr_twofluid_mass_ion;
    mom_em->gr_twofluid_charge_elc = inp.gr_twofluid_charge_elc;
    mom_em->gr_twofluid_charge_ion = inp.gr_twofluid_charge_ion;
    mom_em->gr_twofluid_gas_gamma_elc = inp.gr_twofluid_gas_gamma_elc;
    mom_em->gr_twofluid_gas_gamma_ion = inp.gr_twofluid_gas_gamma_ion;
    mom_em->gr_twofluid_e_fact = inp.gr_twofluid_e_fact;
  }

  mom_em->has_vacuum_einstein_sources = inp.has_vacuum_einstein_sources;
  if (mom_em->has_vacuum_einstein_sources) {
    mom_em->vacuum_einstein_excision_threshold = inp.vacuum_einstein_excision_threshold;
    mom_em->vacuum_einstein_spacetime_slicing = inp.vacuum_einstein_spacetime_slicing;
    mom_em->vacuum_einstein_spacetime_evolution = inp.vacuum_einstein_spacetime_evolution;
  }

  mom_em->has_vacuum_einstein_conformal_sources = inp.has_vacuum_einstein_conformal_sources;
  if (mom_em->has_vacuum_einstein_conformal_sources) {
    mom_em->vacuum_einstein_conformal_excision_threshold =
      inp.vacuum_einstein_conformal_excision_threshold;
    mom_em->vacuum_einstein_conformal_spacetime_slicing =
      inp.vacuum_einstein_conformal_spacetime_slicing;
    mom_em->vacuum_einstein_conformal_spacetime_evolution =
      inp.vacuum_einstein_conformal_spacetime_evolution;
  }

  return mom_em;
}

void
gkyl_moment_em_coupling_bulk_velocity(
  const gkyl_moment_em_coupling *mom_em, const struct gkyl_range *range,
  struct gkyl_array *const fluid[], struct gkyl_array *vel
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    double *fluid_s[GKYL_MAX_SPECIES];
    for (int i = 0; i < mom_em->nfluids; ++i) {
      fluid_s[i] = gkyl_array_fetch(fluid[i], loc);
    }
    fluid_bulk_velocity(mom_em, fluid_s, gkyl_array_fetch(vel, loc));
  }
}

void
gkyl_moment_em_coupling_implicit_advance(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  const struct gkyl_range *update_range, struct gkyl_array *fluid[GKYL_MAX_SPECIES],
  const struct gkyl_array *app_accel[GKYL_MAX_SPECIES],
  const struct gkyl_array *p_rhs[GKYL_MAX_SPECIES], struct gkyl_array *em,
  const struct gkyl_array *app_current, const struct gkyl_array *ext_em,
  const struct gkyl_array *nT_sources[GKYL_MAX_SPECIES], const struct gkyl_array *background,
  struct gkyl_array *const *coll_share, enum gkyl_moment_step_part part
)
{
  int nfluids = mom_em->nfluids;
  double *coll_share_s[GKYL_MAX_SPECIES];
  double *fluid_s[GKYL_MAX_SPECIES];
  const double *app_accel_s[GKYL_MAX_SPECIES];
  const double *p_rhs_s[GKYL_MAX_SPECIES];
  const double *nT_sources_s[GKYL_MAX_SPECIES];

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_range);

  while (gkyl_range_iter_next(&iter)) {
    long cell_idx = gkyl_range_idx(update_range, iter.idx);

    for (int i = 0; i < nfluids; i++) {
      fluid_s[i] = gkyl_array_fetch(fluid[i], cell_idx);
      app_accel_s[i] = gkyl_array_cfetch(app_accel[i], cell_idx);
      p_rhs_s[i] = gkyl_array_cfetch(p_rhs[i], cell_idx);
      nT_sources_s[i] = gkyl_array_cfetch(nT_sources[i], cell_idx);
      coll_share_s[i] = coll_share ? gkyl_array_fetch(coll_share[i], cell_idx) : 0;
    }

    double *em_arr = em ? gkyl_array_fetch(em, cell_idx) : 0;
    const double *app_current_arr = app_current ? gkyl_array_cfetch(app_current, cell_idx) : 0;
    const double *ext_em_arr = ext_em ? gkyl_array_cfetch(ext_em, cell_idx) : 0;

    implicit_source_coupling_update(
      mom_em, t_curr, dt, fluid_s, app_accel_s, p_rhs_s, em_arr, app_current_arr, ext_em_arr,
      nT_sources_s, background ? gkyl_array_cfetch(background, cell_idx) : 0,
      coll_share ? coll_share_s : 0, part
    );
  }
}

void
gkyl_moment_em_coupling_take_share(
  const gkyl_moment_em_coupling *mom_em, const struct gkyl_range *update_range, double dt_share,
  double dt_sweep, bool is_trial, struct gkyl_array *fluid[GKYL_MAX_SPECIES],
  const struct gkyl_array *fluid_old[GKYL_MAX_SPECIES],
  struct gkyl_array *coll_share[GKYL_MAX_SPECIES]
)
{
  assert(mom_em->has_collision);
  int nfluids = mom_em->nfluids;
  double *fluid_s[GKYL_MAX_SPECIES], *share_s[GKYL_MAX_SPECIES];
  const double *fluid_old_s[GKYL_MAX_SPECIES];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(update_range, iter.idx);
    for (int i = 0; i < nfluids; ++i) {
      fluid_s[i] = gkyl_array_fetch(fluid[i], loc);
      fluid_old_s[i] = gkyl_array_cfetch(fluid_old[i], loc);
      share_s[i] = gkyl_array_fetch(coll_share[i], loc);
    }
    implicit_fluid_em_coll_take_share(
      mom_em, dt_share, dt_sweep, is_trial, fluid_s, fluid_old_s, share_s
    );
  }
}

void
gkyl_moment_em_coupling_explicit_advance(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  const struct gkyl_range *update_range, struct gkyl_array *fluid[GKYL_MAX_SPECIES],
  const struct gkyl_array *app_accel[GKYL_MAX_SPECIES],
  const struct gkyl_array *p_rhs[GKYL_MAX_SPECIES], struct gkyl_array *em,
  const struct gkyl_array *app_current, const struct gkyl_array *app_current1,
  const struct gkyl_array *app_current2, const struct gkyl_array *ext_em,
  const struct gkyl_array *nT_sources[GKYL_MAX_SPECIES], gkyl_fv_proj *proj_app_curr, int nstrang
)
{
  int nfluids = mom_em->nfluids;
  double *fluid_s[GKYL_MAX_SPECIES];
  const double *app_accel_s[GKYL_MAX_SPECIES];
  const double *p_rhs_s[GKYL_MAX_SPECIES];
  const double *nT_sources_s[GKYL_MAX_SPECIES];

  double dt_local = 2.0 * dt;

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_range);

  while (gkyl_range_iter_next(&iter)) {
    long cell_idx = gkyl_range_idx(update_range, iter.idx);

    for (int i = 0; i < nfluids; i++) {
      fluid_s[i] = gkyl_array_fetch(fluid[i], cell_idx);
      app_accel_s[i] = gkyl_array_cfetch(app_accel[i], cell_idx);
    }

    double *em_arr = em ? em_arr = gkyl_array_fetch(em, cell_idx) : 0;
    const double *app_current_arr = app_current ? gkyl_array_cfetch(app_current, cell_idx) : 0;
    const double *app_current1_arr = app_current1 ? gkyl_array_cfetch(app_current1, cell_idx) : 0;
    const double *app_current2_arr = app_current2 ? gkyl_array_cfetch(app_current2, cell_idx) : 0;
    const double *ext_em_arr = ext_em ? gkyl_array_cfetch(ext_em, cell_idx) : 0;

    if (mom_em->use_rel) {
      explicit_source_coupling_update(
        mom_em, t_curr, dt_local, fluid_s, app_accel_s, em_arr, app_current_arr, app_current1_arr,
        app_current2_arr, ext_em_arr, nstrang
      );
    }
  }
}

void
gkyl_moment_em_coupling_release(gkyl_moment_em_coupling *mom_em)
{
  gkyl_free(mom_em);
}
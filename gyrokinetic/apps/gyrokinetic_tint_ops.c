// Collections of operations common in time steppers.
#include <gkyl_gyrokinetic_priv.h>

void
gyrokinetic_tint_ops_pre_process_step(
  gkyl_gyrokinetic_app *app, double tcurr, const struct gkyl_gyrokinetic_fdot_args *args
)
{
  // Adapt sources using the previous accepted average rates.
  struct gkyl_array **rates[app->num_species];
  for (int i = 0; i < app->num_species; ++i) {
    rates[i] = app->species[i].step_moms.rate;
  }
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    gk_species_source_adapt(app, gks, &gks->src, gks->lte.f_lte, rates, tcurr);
  }
  // Start a new whole-step integral without disturbing the previous accepted rates.
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_stepped_moms *sm = &app->species[i].step_moms;
    gk_stepped_moms_clear(sm, sm->f, 0.0);
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    struct gk_stepped_moms *sm = &app->neut_species[i].step_moms;
    gk_stepped_moms_clear(sm, sm->f, 0.0);
  }
}

void
gyrokinetic_tint_ops_save_old_step_diagnostics(
  gkyl_gyrokinetic_app *app, double dt, const struct gkyl_gyrokinetic_fdot_args *args
)
{
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    gk_species_calc_integ_mom_dt(app, gks, args->fin[i], dt, gks->fdot_mom_old);
  }
  gk_field_calc_energy_dt(app, app->field, dt, true);
}

void
gyrokinetic_tint_ops_save_new_step_diagnostics(
  gkyl_gyrokinetic_app *app, double dt, const struct gkyl_gyrokinetic_fdot_args *args
)
{
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    gk_species_calc_integ_mom_dt(app, gks, args->fout[i], dt, gks->fdot_mom_new);
  }
}

void
gyrokinetic_tint_ops_prepare_substep_init(gkyl_gyrokinetic_app *app)
{
  app->num_scale_before_field = app->num_scale_after_field = 0;

  int num_fixed_frac = 0;
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_scaling *sca = &app->species[i].sca;
    if (sca->type == GKYL_GK_SPECIES_SCALING_FIXED_FRACTION) {
      int ref = sca->ref_species_idx;
      if (ref < 0 || ref >= app->num_species) {
        gkyl_exit("Fixed-fraction scaling requires an existing reference species.");
      }
      if (app->species[ref].sca.type == GKYL_GK_SPECIES_SCALING_BOLTZMANN ||
          app->species[ref].sca.type == GKYL_GK_SPECIES_SCALING_ADIABATIC) {
        gkyl_exit("Fixed-fraction cannot use Boltzmann or adiabatic species as reference.");
      }
      ++num_fixed_frac;
    } else if (sca->type == GKYL_GK_SPECIES_SCALING_BOLTZMANN ||
               sca->type == GKYL_GK_SPECIES_SCALING_ADIABATIC) {
      app->scale_after_field[app->num_scale_after_field++] = i;
    }
  }

  // Order fixed-fraction chains, with each reference preceding its dependents.
  bool ordered[GKYL_MAX_SPECIES] = {false};
  while (app->num_scale_before_field < num_fixed_frac) {
    int num_ordered = app->num_scale_before_field;
    for (int i = 0; i < app->num_species; ++i) {
      struct gk_scaling *sca = &app->species[i].sca;
      if (sca->type == GKYL_GK_SPECIES_SCALING_FIXED_FRACTION && !ordered[i]) {
        int ref = sca->ref_species_idx;
        if (app->species[ref].sca.type != GKYL_GK_SPECIES_SCALING_FIXED_FRACTION || ordered[ref]) {
          app->scale_before_field[app->num_scale_before_field++] = i;
          ordered[i] = true;
        }
      }
    }
    if (app->num_scale_before_field == num_ordered) {
      gkyl_exit("Fixed-fraction scaling references form a cycle.");
    }
  }
}

void
gyrokinetic_tint_ops_prepare_substep(
  gkyl_gyrokinetic_app *app, double t_end, double dt, struct gkyl_gyrokinetic_fdot_args *args
)
{
  // Scaling needs this step's averages, but accepted rates remain untouched until finalization.
  struct gkyl_array **rates[app->num_species];
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_stepped_moms *sm = &app->species[i].step_moms;
    gk_stepped_moms_set(sm, sm->fnew, 1.0 / dt, args->smom_out[i]);
    rates[i] = sm->fnew;
  }
  // Fixed-fraction densities contribute to the field source.
  for (int n = 0; n < app->num_scale_before_field; ++n) {
    int i = app->scale_before_field[n];
    struct gk_species *gks = &app->species[i];
    gk_species_scaling_apply(app, gks, &gks->sca, args->fout[i], rates);
  }
  gyrokinetic_calc_field(app, t_end, (const struct gkyl_array **)args->fout);

  // Reconstruct field-dependent densities, then scale neutrals using prepared recycling data.
  for (int n = 0; n < app->num_scale_after_field; ++n) {
    int i = app->scale_after_field[n];
    struct gk_species *gks = &app->species[i];
    gk_species_scaling_apply(app, gks, &gks->sca, args->fout[i], rates);
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    struct gk_neut_species *gkns = &app->neut_species[i];
    gk_neut_species_scaling_apply(app, gkns, &gkns->sca, args->fout_neut[i], rates);
  }
  gyrokinetic_apply_bc(app, t_end, args->fout, args->fout_neut);
}

void
gyrokinetic_tint_ops_post_process_step(
  gkyl_gyrokinetic_app *app, double t_end, double dt, struct gkyl_gyrokinetic_fdot_args *args
)
{
  gyrokinetic_tint_ops_prepare_substep(app, t_end, dt, args);
  gyrokinetic_tint_ops_save_new_step_diagnostics(app, dt, args);
  gk_field_calc_energy_dt(app, app->field, dt, false);

  // Publish average rates only after acceptance, leaving integral states intact.
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_stepped_moms *sm = &app->species[i].step_moms;
    gk_stepped_moms_set(sm, sm->rate, 1.0 / dt, args->smom_out[i]);
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    struct gk_stepped_moms *sm = &app->neut_species[i].step_moms;
    gk_stepped_moms_set(sm, sm->rate, 1.0 / dt, args->smom_out_neut[i]);
  }
}

double
gyrokinetic_tint_ops_dt_reduce(gkyl_gyrokinetic_app *app, double dt_local)
{
  struct timespec wtm = gkyl_wall_clock();
  double dt_global;
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MIN, 1, &dt_local, &dt_global);
  app->stat.dfdt_dt_reduce_tm += gkyl_time_diff_now_sec(wtm);
  return dt_global;
}

void
gyrokinetic_tint_ops_dt_update(
  double dt_requested, double dt_bound, struct gkyl_update_status *status
)
{
  // Avoid retaking a step when the global bound is less than 1% below the request.
  double dt_max_rel_diff = 0.01;
  double dt_rel_diff = (dt_requested - dt_bound) / dt_requested;
  if (dt_rel_diff > 0 && dt_rel_diff < dt_max_rel_diff) {
    dt_bound = dt_requested;
  }
  status->dt_actual = fmin(dt_requested, dt_bound);
  status->dt_suggested = dt_bound;
}

void
gyrokinetic_tint_ops_step_f(
  gkyl_gyrokinetic_app *app, double dt, const struct gkyl_gyrokinetic_fdot_args *args
)
{
  // All species rates must be ready before advancing any state, including static aliases.
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    gk_species_step_f(gks, args->fout[i], dt, args->fin[i]);
    gk_stepped_moms_step_f(&gks->step_moms, args->smom_out[i], dt, args->smom_in[i]);
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    struct gk_neut_species *gkns = &app->neut_species[i];
    gk_neut_species_step_f(gkns, args->fout_neut[i], dt, args->fin_neut[i]);
    gk_stepped_moms_step_f(&gkns->step_moms, args->smom_out_neut[i], dt, args->smom_in_neut[i]);
  }
}

void
gyrokinetic_tint_ops_forward_euler(
  gkyl_gyrokinetic_app *app, double tcurr, double dt, struct gkyl_gyrokinetic_fdot_args *fdot_args,
  enum gkyl_time_stepping_type method, struct gkyl_update_status *st
)
{
  struct timespec wst_fe = gkyl_wall_clock();
  // Take a forward Euler step with the suggested time-step dt. This may
  // not be the actual time-step taken. However, the function will never
  // take a time-step larger than dt even if it is allowed by
  // stability. The actual time-step and dt_suggested are returned in
  // the status object.
  app->stat.nfeuler += 1;

  // Compute the time rate of change of the distributions, df/dt.
  double dt_local = gyrokinetic_dfdt(app, tcurr, dt, fdot_args, method);
  double dt_global = gyrokinetic_tint_ops_dt_reduce(app, dt_local);
  gyrokinetic_tint_ops_dt_update(dt, dt_global, st);

  struct timespec wst = gkyl_wall_clock();

  gyrokinetic_tint_ops_step_f(app, st->dt_actual, fdot_args);

  app->stat.fwd_euler_step_f_tm += gkyl_time_diff_now_sec(wst);
  app->stat.fwd_euler_tm += gkyl_time_diff_now_sec(wst_fe);
}

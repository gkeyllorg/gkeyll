#include <gkyl_gyrokinetic_multib_priv.h>

static void
gyrokinetic_multib_forward_euler(
  struct gkyl_gyrokinetic_multib_app *app, double tcurr, double dt,
  struct gkyl_gyrokinetic_multib_fdot_args *fdot_args, struct gkyl_update_status *st
)
{
  const struct gkyl_array **fin = fdot_args->fin;
  struct gkyl_array **fout = fdot_args->fout;
  struct gkyl_array ***smom_in = fdot_args->smom_in;
  struct gkyl_array ***smom_out = fdot_args->smom_out;

  struct timespec wst_fe = gkyl_wall_clock();
  // Take a forward Euler step with the suggested time-step dt. This may
  // not be the actual time-step taken. However, the function will never
  // take a time-step larger than dt even if it is allowed by
  // stability. The actual time-step and dt_suggested are returned in
  // the status object.
  app->stat.nfeuler += 1;

  double dtmin = DBL_MAX;

  // Compute the time rate of change of the distributions, df/dt.
  for (int b = 0; b < app->num_local_blocks; ++b) {
    int li = b * app->num_species;
    struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
    struct gkyl_gyrokinetic_fdot_args *sb_args = &sbapp->fdot_args;
    for (int i = 0; i < app->num_species; ++i) {
      sb_args->fin[i] = fin[li + i];
      sb_args->fout[i] = fout[li + i];
      sb_args->smom_in[i] = smom_in[li + i];
      sb_args->smom_out[i] = smom_out[li + i];
    }
    gyrokinetic_rhs(sbapp, tcurr, dt, sb_args, st);
    dtmin = fmin(dtmin, st->dt_actual);
  }

  struct timespec wtm = gkyl_wall_clock();
  // Compute minimum time-step across all processors.
  double dtmin_local = dtmin, dtmin_global;
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MIN, 1, &dtmin_local, &dtmin_global);
  st->dt_actual = dtmin_global;
  app->stat.dfdt_dt_reduce_tm += gkyl_time_diff_now_sec(wtm);

  struct timespec wst = gkyl_wall_clock();
  // Advance distributions and moment integrals with the same forward Euler step.
  double dta = st->dt_actual;
  for (int b = 0; b < app->num_local_blocks; ++b) {
    struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
    int li = b * app->num_species;
    for (int i = 0; i < app->num_species; ++i) {
      struct gk_species *gks = &sbapp->species[i];
      gk_species_step_f(gks, fout[li + i], dta, fin[li + i]);
      gk_stepped_moms_step_f(&gks->step_moms, smom_out[li + i], dta, smom_in[li + i]);
    }
  }

  app->stat.fwd_euler_step_f_tm += gkyl_time_diff_now_sec(wst);
  app->stat.fwd_euler_tm += gkyl_time_diff_now_sec(wst_fe);
}

struct gkyl_update_status
gyrokinetic_multib_update_ssp_rk3(struct gkyl_gyrokinetic_multib_app *app, double dt0)
{
  // Take time-step using the RK3 method. Also sets the status object
  // which has the actual and suggested dts used. These can be different
  // from the actual time-step.
  int ns = app->num_species;
  int nblocks_local = app->num_local_blocks;

  struct gkyl_gyrokinetic_multib_fdot_args *fdot_args = &app->fdot_args;
  const struct gkyl_array **fin = fdot_args->fin;
  struct gkyl_array **fout = fdot_args->fout;
  struct gkyl_array ***smom_in = fdot_args->smom_in;
  struct gkyl_array ***smom_out = fdot_args->smom_out;

  struct gkyl_update_status st = {.success = true};

  enum {
    SSPRK_3_3_STAGE_0 = 0,
    SSPRK_3_3_STAGE_1,
    SSPRK_3_3_STAGE_2,
    SSPRK_3_3_STAGE_COMPLETE
  } state = SSPRK_3_3_STAGE_0; // Time-stepper state.

  double tcurr = app->tcurr, dt = dt0;
  while (state != SSPRK_3_3_STAGE_COMPLETE) {
    switch (state) {
      case SSPRK_3_3_STAGE_0:
        for (int b = 0; b < nblocks_local; ++b) {
          struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
          int li = b * ns;
          for (int i = 0; i < ns; ++i) {
            struct gk_species *gks = &sbapp->species[i];
            fin[li + i] = gks->f;
            fout[li + i] = gks->fstates[1];
            // Stepped moments.
            gk_stepped_moms_clear(&gks->step_moms, gks->step_moms.fstates[0], 0.0);
            smom_in[li + i] = gks->step_moms.fstates[0];
            smom_out[li + i] = gks->step_moms.fstates[1];
          }
        }

        gyrokinetic_multib_forward_euler(app, tcurr, dt, fdot_args, &st);
        dt = st.dt_actual;

        for (int b = 0; b < nblocks_local; ++b) {
          struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
          gyrokinetic_tinteg_ops_save_old_step_diagnostics(sbapp, dt, &sbapp->fdot_args);
        }

        // Compute the fields and apply BCs.
        gyrokinetic_multib_calc_field_and_apply_bc(app, tcurr + dt, fout);

        state = SSPRK_3_3_STAGE_1;
        break;

      case SSPRK_3_3_STAGE_1:
        for (int b = 0; b < nblocks_local; ++b) {
          struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
          int li = b * ns;
          for (int i = 0; i < ns; ++i) {
            struct gk_species *gks = &sbapp->species[i];
            fin[li + i] = gks->fstates[1];
            fout[li + i] = gks->fstates[2];
            // Stepped moments.
            smom_in[li + i] = gks->step_moms.fstates[1];
            smom_out[li + i] = gks->step_moms.fstates[2];
          }
        }

        gyrokinetic_multib_forward_euler(app, tcurr + dt, dt, fdot_args, &st);

        if (st.dt_actual < dt) {
          // Restore the initial field; the saved state already has valid ghost cells.
          for (int b = 0; b < nblocks_local; ++b) {
            struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
            int li = b * ns;
            for (int i = 0; i < ns; ++i) {
              struct gk_species *gks = &sbapp->species[i];
              fin[li + i] = gks->f;
              smom_in[li + i] = gks->step_moms.fstates[0];
            }
          }
          gyrokinetic_multib_calc_field(app, tcurr, fin);

          // Collect stats.
          double dt_rel_diff = (dt - st.dt_actual) / st.dt_actual;
          app->stat.stage_2_dt_diff[0] = fmin(app->stat.stage_2_dt_diff[0], dt_rel_diff);
          app->stat.stage_2_dt_diff[1] = fmax(app->stat.stage_2_dt_diff[1], dt_rel_diff);
          app->stat.nstage_2_fail += 1;

          dt = st.dt_actual;
          state = SSPRK_3_3_STAGE_0; // Restart from stage 0.

        } else {
          struct timespec wst = gkyl_wall_clock();
          for (int b = 0; b < nblocks_local; ++b) {
            struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
            for (int i = 0; i < ns; ++i) {
              struct gk_species *gks = &sbapp->species[i];
              gk_species_combine(
                gks, gks->fstates[1], 3.0 / 4.0, gks->f, 1.0 / 4.0, gks->fstates[2], &gks->local_ext
              );
              gk_stepped_moms_combine(
                &gks->step_moms, gks->step_moms.fstates[1], 3.0 / 4.0, gks->step_moms.fstates[0],
                1.0 / 4.0, gks->step_moms.fstates[2]
              );
            }
          }
          app->stat.time_stepper_arithmetic_tm += gkyl_time_diff_now_sec(wst);

          for (int b = 0; b < nblocks_local; ++b) {
            struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
            int li = b * ns;
            // Compute the fields and apply BCs.
            for (int i = 0; i < ns; ++i) {
              struct gk_species *gks = &sbapp->species[i];
              fout[li + i] = gks->fstates[1];
              smom_out[li + i] = gks->step_moms.fstates[1];
            }
          }
          gyrokinetic_multib_calc_field_and_apply_bc(app, tcurr + dt / 2, fout);

          state = SSPRK_3_3_STAGE_2;
        }
        break;

      case SSPRK_3_3_STAGE_2:
        for (int b = 0; b < nblocks_local; ++b) {
          struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
          int li = b * ns;
          for (int i = 0; i < ns; ++i) {
            struct gk_species *gks = &sbapp->species[i];
            fin[li + i] = gks->fstates[1];
            fout[li + i] = gks->fstates[2];
            // Stepped moments.
            smom_in[li + i] = gks->step_moms.fstates[1];
            smom_out[li + i] = gks->step_moms.fstates[2];
          }
        }

        gyrokinetic_multib_forward_euler(app, tcurr + dt / 2, dt, fdot_args, &st);

        if (st.dt_actual < dt) {
          // Restore the initial field; the saved state already has valid ghost cells.
          for (int b = 0; b < nblocks_local; ++b) {
            struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
            int li = b * ns;
            for (int i = 0; i < ns; ++i) {
              struct gk_species *gks = &sbapp->species[i];
              fin[li + i] = gks->f;
              smom_in[li + i] = gks->step_moms.fstates[0];
            }
          }
          gyrokinetic_multib_calc_field(app, tcurr, fin);

          // Collect stats.
          double dt_rel_diff = (dt - st.dt_actual) / st.dt_actual;
          app->stat.stage_3_dt_diff[0] = fmin(app->stat.stage_3_dt_diff[0], dt_rel_diff);
          app->stat.stage_3_dt_diff[1] = fmax(app->stat.stage_3_dt_diff[1], dt_rel_diff);
          app->stat.nstage_3_fail += 1;

          dt = st.dt_actual;
          state = SSPRK_3_3_STAGE_0; // Restart from stage 0.

          app->stat.nstage_2_fail += 1;
        } else {
          struct timespec wst = gkyl_wall_clock();
          for (int b = 0; b < nblocks_local; ++b) {
            struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
            for (int i = 0; i < ns; ++i) {
              struct gk_species *gks = &sbapp->species[i];
              // Step f.
              gk_species_combine(
                gks, gks->fstates[1], 1.0 / 3.0, gks->f, 2.0 / 3.0, gks->fstates[2], &gks->local_ext
              );
              gk_species_copy_range(gks, gks->f, gks->fstates[1], &gks->local_ext);
              // Step moment integrals with the same RK combination as f.
              gk_stepped_moms_combine(
                &gks->step_moms, gks->step_moms.fstates[1], 1.0 / 3.0, gks->step_moms.fstates[0],
                2.0 / 3.0, gks->step_moms.fstates[2]
              );
              gk_stepped_moms_copy(
                &gks->step_moms, gks->step_moms.fstates[0], gks->step_moms.fstates[1]
              );
            }
          }
          app->stat.time_stepper_arithmetic_tm += gkyl_time_diff_now_sec(wst);

          // Apply positivity shift if requested.
          for (int b = 0; b < nblocks_local; ++b) {
            struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
            for (int c = 0; c < app->num_species_char; ++c) {
              int i = app->species_idx_char[c];
              struct gk_species *gks = &sbapp->species[i];
              gk_species_positivity_apply(sbapp, gks, &gks->positivity, gks->fstates[2], gks->f);
            }
          }

          for (int b = 0; b < nblocks_local; ++b) {
            struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
            int li = b * ns;
            for (int i = 0; i < ns; ++i) {
              struct gk_species *gks = &sbapp->species[i];
              fout[li + i] = sbapp->fdot_args.fout[i] = gks->f;
              smom_out[li + i] = sbapp->fdot_args.smom_out[i] = gks->step_moms.fstates[0];
            }
          }

          //          // Enforce quasineutrality of the positivity shifts.
          //          gyrokinetic_multib_post_positivity_quasineut(app, fout);

          // Compute the fields and apply BCs
          gyrokinetic_multib_calc_field_and_apply_bc(app, tcurr + dt, fout);

          for (int b = 0; b < nblocks_local; ++b) {
            struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
            // Sample final distribution moments after the field update.
            gyrokinetic_tinteg_ops_save_new_step_diagnostics(sbapp, dt, &sbapp->fdot_args);

            // Store the field energies divided by dt for the energy rate and balance diagnostics.
            gk_field_calc_energy_dt(sbapp, sbapp->field, dt, false);
          }

          state = SSPRK_3_3_STAGE_COMPLETE;
        }
        break;

      case SSPRK_3_3_STAGE_COMPLETE: // can't happen: suppresses warning
        break;
    }
  }

  // Publish average rates only after acceptance, leaving integral states intact.
  for (int b = 0; b < nblocks_local; ++b) {
    struct gkyl_gyrokinetic_app *sbapp = app->singleb_apps[b];
    for (int i = 0; i < ns; ++i) {
      struct gk_stepped_moms *sm = &sbapp->species[i].step_moms;
      gk_stepped_moms_set(sm, sm->rate, 1.0 / dt, smom_out[b * ns + i]);
    }
  }

  return st;
}

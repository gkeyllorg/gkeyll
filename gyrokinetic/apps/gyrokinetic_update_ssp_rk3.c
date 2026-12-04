#include <gkyl_gyrokinetic_priv.h>

struct gkyl_update_status
gyrokinetic_step_ssp_rk3(gkyl_gyrokinetic_app *app, double tcurr, double dt0)
{
  // Take time-step using the RK3 method. Also sets the status object
  // which has the actual and suggested dts used. These can be different
  // from the actual time-step.
  struct gkyl_gyrokinetic_fdot_args *fdot_args = &app->fdot_args;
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

  double dt = dt0;

  while (state != SSPRK_3_3_STAGE_COMPLETE) {
    switch (state) {
      case SSPRK_3_3_STAGE_0:
        for (int i = 0; i < app->num_species; ++i) {
          struct gk_species *gks = &app->species[i];
          fin[i] = gks->f;
          fout[i] = gks->fstates[1];
          // Stepped moments.
          smom_in[i] = gks->step_moms.fstates[0];
          smom_out[i] = gks->step_moms.fstates[1];
        }

        gyrokinetic_tinteg_ops_forward_euler(
          app, tcurr, dt, fdot_args, GKYL_TIME_STEPPING_TYPE_RKSSP_3_3, &st
        );
        dt = st.dt_actual;

        gyrokinetic_tinteg_ops_save_old_step_diagnostics(app, dt, fdot_args);

        // Compute the fields and apply BCs.
        gyrokinetic_calc_field_and_apply_bc(app, tcurr + dt, fout);

        state = SSPRK_3_3_STAGE_1;
        break;

      case SSPRK_3_3_STAGE_1:
        for (int i = 0; i < app->num_species; ++i) {
          struct gk_species *gks = &app->species[i];
          fin[i] = gks->fstates[1];
          fout[i] = gks->fstates[2];
          // Stepped moments.
          smom_in[i] = gks->step_moms.fstates[1];
          smom_out[i] = gks->step_moms.fstates[2];
        }

        gyrokinetic_tinteg_ops_forward_euler(
          app, tcurr + dt, dt, fdot_args, GKYL_TIME_STEPPING_TYPE_RKSSP_3_3, &st
        );

        if (st.dt_actual < dt) {
          // Restore the initial field; the saved state already has valid ghost cells.
          for (int i = 0; i < app->num_species; ++i) {
            struct gk_species *gks = &app->species[i];
            fin[i] = gks->f;
            smom_in[i] = gks->step_moms.fstates[0];
          }
          gyrokinetic_calc_field(app, tcurr, fin);

          // Collect stats.
          double dt_rel_diff = (dt - st.dt_actual) / st.dt_actual;
          app->stat.stage_2_dt_diff[0] = fmin(app->stat.stage_2_dt_diff[0], dt_rel_diff);
          app->stat.stage_2_dt_diff[1] = fmax(app->stat.stage_2_dt_diff[1], dt_rel_diff);
          app->stat.nstage_2_fail += 1;

          dt = st.dt_actual;
          state = SSPRK_3_3_STAGE_0; // Restart from stage 0.

        } else {
          struct timespec wst = gkyl_wall_clock();
          for (int i = 0; i < app->num_species; ++i) {
            struct gk_species *gks = &app->species[i];
            gk_species_combine(
              gks, gks->fstates[1], 3.0 / 4.0, gks->f, 1.0 / 4.0, gks->fstates[2], &gks->local_ext
            );
            gk_stepped_moms_combine(
              &gks->step_moms, gks->step_moms.fstates[1], 3.0 / 4.0, gks->step_moms.fstates[0],
              1.0 / 4.0, gks->step_moms.fstates[2]
            );
          }
          app->stat.time_stepper_arithmetic_tm += gkyl_time_diff_now_sec(wst);

          // Compute the fields and apply BCs.
          for (int i = 0; i < app->num_species; ++i) {
            struct gk_species *gks = &app->species[i];
            fout[i] = gks->fstates[1];
            smom_out[i] = gks->step_moms.fstates[1];
          }
          gyrokinetic_calc_field_and_apply_bc(app, tcurr + dt / 2, fout);

          state = SSPRK_3_3_STAGE_2;
        }
        break;

      case SSPRK_3_3_STAGE_2:
        for (int i = 0; i < app->num_species; ++i) {
          struct gk_species *gks = &app->species[i];
          fin[i] = gks->fstates[1];
          fout[i] = gks->fstates[2];
          // Stepped moments.
          smom_in[i] = gks->step_moms.fstates[1];
          smom_out[i] = gks->step_moms.fstates[2];
        }

        gyrokinetic_tinteg_ops_forward_euler(
          app, tcurr + dt / 2, dt, fdot_args, GKYL_TIME_STEPPING_TYPE_RKSSP_3_3, &st
        );

        if (st.dt_actual < dt) {
          // Restore the initial field; the saved state already has valid ghost cells.
          for (int i = 0; i < app->num_species; ++i) {
            struct gk_species *gks = &app->species[i];
            fin[i] = gks->f;
            smom_in[i] = gks->step_moms.fstates[0];
          }
          gyrokinetic_calc_field(app, tcurr, fin);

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
          for (int i = 0; i < app->num_species; ++i) {
            struct gk_species *gks = &app->species[i];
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

          app->stat.time_stepper_arithmetic_tm += gkyl_time_diff_now_sec(wst);

          // Apply positivity shift if requested.
          for (int c = 0; c < app->num_species_char; ++c) {
            int i = app->species_idx_char[c];
            struct gk_species *gks = &app->species[i];
            gk_species_positivity_apply(app, gks, &gks->positivity, gks->fstates[2], gks->f);
          }

          for (int i = 0; i < app->num_species; ++i) {
            struct gk_species *gks = &app->species[i];
            fout[i] = gks->f;
            smom_out[i] = gks->step_moms.fstates[0];
          }

          // Enforce quasineutrality of the positivity shifts.
          gyrokinetic_post_positivity_quasineut(app, fout);

          state = SSPRK_3_3_STAGE_COMPLETE;
        }
        break;

      case SSPRK_3_3_STAGE_COMPLETE: // can't happen: suppresses warning
        break;
    }
  }

  return st;
}

struct gkyl_update_status
gyrokinetic_update_ssp_rk3(gkyl_gyrokinetic_app *app, double dt0)
{
  struct gkyl_gyrokinetic_fdot_args *args = &app->fdot_args;
  gyrokinetic_tinteg_ops_pre_process_step(app, app->tcurr, args);

  struct gkyl_update_status st = app->step_methods[0]->step(app, app->tcurr, dt0);

  if (st.success) {
    gyrokinetic_tinteg_ops_post_process_step(app, app->tcurr + st.dt_actual, st.dt_actual, args);
  }
  return st;
}

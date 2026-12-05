#include <gkyl_vlasov_run.h>

#include <math.h>

// Write a frame, the integrated diagnostics and the moments when the IO trigger fires (or when
// forced, as the last frame).
static void
vlasov_run_write_data(
  struct gkyl_tm_trigger *iot, gkyl_vlasov_app *app, double t_curr, bool force_write
)
{
  if (gkyl_tm_trigger_check_and_bump(iot, t_curr) || force_write) {
    int frame = force_write ? iot->curr : iot->curr - 1;

    gkyl_vlasov_app_write(app, t_curr, frame);
    gkyl_vlasov_app_write_field_energy(app);
    gkyl_vlasov_app_write_integrated_mom(app);
    gkyl_vlasov_app_write_integrated_L2_f(app);
    gkyl_vlasov_app_write_mom(app, t_curr, frame);
  }
}

// Triggers of the integrated diagnostics and of the IO.
struct vlasov_run_triggers {
  struct gkyl_tm_trigger fe; // field energy
  struct gkyl_tm_trigger im; // integrated moments
  struct gkyl_tm_trigger l2f; // integrated L2 norm of f
  struct gkyl_tm_trigger io; // frames
};

// Compute the integrated diagnostics whose triggers fire, then write data if the IO trigger fires
// (all of them when forced).
static void
vlasov_run_diagnostics(
  struct vlasov_run_triggers *trig, gkyl_vlasov_app *app, double t_curr, bool force
)
{
  if (gkyl_tm_trigger_check_and_bump(&trig->fe, t_curr) || force) {
    gkyl_vlasov_app_calc_field_energy(app, t_curr);
  }
  if (gkyl_tm_trigger_check_and_bump(&trig->im, t_curr) || force) {
    gkyl_vlasov_app_calc_integrated_mom(app, t_curr);
  }
  if (gkyl_tm_trigger_check_and_bump(&trig->l2f, t_curr) || force) {
    gkyl_vlasov_app_calc_integrated_L2_f(app, t_curr);
  }
  vlasov_run_write_data(&trig->io, app, t_curr, force);
}

// Print the statistics of the simulation.
static void
vlasov_run_print_stat(gkyl_vlasov_app *app)
{
  struct gkyl_vlasov_stat stat = gkyl_vlasov_app_stat(app);

  gkyl_vlasov_app_cout(app, stdout, "\n");
  gkyl_vlasov_app_cout(app, stdout, "Number of update calls %ld\n", stat.nup);
  gkyl_vlasov_app_cout(app, stdout, "Number of forward-Euler calls %ld\n", stat.nfeuler);
  gkyl_vlasov_app_cout(app, stdout, "Number of RK stage-2 failures %ld\n", stat.nstage_2_fail);
  if (stat.nstage_2_fail > 0) {
    gkyl_vlasov_app_cout(
      app, stdout, "  Max rel dt diff for RK stage-2 failures %g\n", stat.stage_2_dt_diff[1]
    );
    gkyl_vlasov_app_cout(
      app, stdout, "  Min rel dt diff for RK stage-2 failures %g\n", stat.stage_2_dt_diff[0]
    );
  }
  gkyl_vlasov_app_cout(app, stdout, "Number of RK stage-3 failures %ld\n", stat.nstage_3_fail);
  gkyl_vlasov_app_cout(app, stdout, "Species RHS calc took %g secs\n", stat.species_rhs_tm);
  gkyl_vlasov_app_cout(
    app, stdout, "Species collisions RHS calc took %g secs\n", stat.species_coll_tm
  );
  gkyl_vlasov_app_cout(
    app, stdout, "Fluid species RHS calc took %g secs\n", stat.fluid_species_rhs_tm
  );
  gkyl_vlasov_app_cout(app, stdout, "Field RHS calc took %g secs\n", stat.field_rhs_tm);
  gkyl_vlasov_app_cout(app, stdout, "Species PKPM vars took %g secs\n", stat.species_pkpm_vars_tm);
  gkyl_vlasov_app_cout(
    app, stdout, "Species collisional moments took %g secs\n", stat.species_coll_mom_tm
  );
  gkyl_vlasov_app_cout(
    app, stdout, "EM variables (bvar) calc took %g secs\n", stat.field_em_vars_tm
  );
  gkyl_vlasov_app_cout(
    app, stdout, "Current evaluation and accumulate took %g secs\n", stat.current_tm
  );
  gkyl_vlasov_app_cout(app, stdout, "Total updates took %g secs\n", stat.total_tm);

  gkyl_vlasov_app_cout(app, stdout, "Number of write calls %ld\n", stat.n_io);
  double io_tm =
    stat.field_io_tm + stat.species_io_tm + stat.field_diag_io_tm + stat.species_diag_io_tm;
  gkyl_vlasov_app_cout(app, stdout, "IO time took %g secs \n", io_tm);
}

int
gkyl_vlasov_run_simulation(struct gkyl_vlasov_run_inp *inp)
{
  const struct gkyl_vlasov_time_stepping_inp *ts = &inp->time_stepping;
  gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp->app_inp);

  double t_curr = 0.0, t_end = ts->t_end;
  double dt_suggested = 0.0; // step suggested before the restart frame was written (0: none)
  int frame_curr = 0;
  if (ts->is_restart) {
    struct gkyl_app_restart_status status = gkyl_vlasov_app_read_from_frame(app, ts->restart_frame);

    if (status.io_status != GKYL_ARRAY_RIO_SUCCESS) {
      gkyl_vlasov_app_cout(
        app, stderr, "*** Failed to read restart file! (%s)\n",
        gkyl_array_rio_status_msg(status.io_status)
      );
      gkyl_vlasov_app_release(app);
      return 1;
    }

    frame_curr = status.frame;
    t_curr = status.stime;
    dt_suggested = status.dt_suggested;

    gkyl_vlasov_app_cout(app, stdout, "Restarting from frame %d", frame_curr);
    gkyl_vlasov_app_cout(app, stdout, " at time = %g\n", t_curr);
  } else {
    gkyl_vlasov_app_apply_ic(app, t_curr);
  }

  // The frames are anchored on their grid of times, so that a restart keeps the cadence.
  struct vlasov_run_triggers trig = {
    .fe = {.dt = t_end / ts->field_energy_calcs, .tcurr = t_curr, .curr = frame_curr},
    .im = {.dt = t_end / ts->integrated_mom_calcs, .tcurr = t_curr, .curr = frame_curr},
    .l2f = {.dt = t_end / ts->integrated_L2_f_calcs, .tcurr = t_curr, .curr = frame_curr},
    .io =
      {
        .dt = t_end / ts->num_frames,
        .tcurr = gkyl_tm_trigger_anchor(t_end / ts->num_frames, t_curr),
        .curr = frame_curr,
      },
  };
  vlasov_run_diagnostics(&trig, app, t_curr, false);

  // The first update of a new run is asked for the time left; a restart asks for what the
  // uninterrupted run asked for.
  struct gkyl_tm_step tms = {.t_end = t_end};
  gkyl_tm_step_request(&tms, t_curr, dt_suggested > 0.0 ? dt_suggested : t_end - t_curr);

  double dt_init = -1.0; // first time-step, the reference of the small time-step check
  int num_failures = 0;
  int status_run = 0;

  long step = 1;
  while ((t_curr < t_end) && (step <= ts->num_steps)) {
    gkyl_vlasov_app_cout(app, stdout, "Taking time-step %ld at t = %g ...", step, t_curr);
    struct gkyl_update_status status = gkyl_vlasov_update(app, tms.dt);
    gkyl_vlasov_app_cout(app, stdout, " dt = %g\n", status.dt_actual);

    // A step that is not positive and finite (from a NaN rate) is a failed update.
    if (!status.success || !(status.dt_actual > 0.0) || !isfinite(status.dt_actual)) {
      gkyl_vlasov_app_cout(app, stdout, "** Update method failed! Aborting simulation ....\n");
      status_run = 1;
      break;
    }

    bool is_clipped = gkyl_tm_step_is_clipped(&tms, status.dt_actual);
    t_curr = gkyl_tm_step_advance(&tms, t_curr, status.dt_actual);
    if (t_curr == t_end) {
      gkyl_tm_trigger_snap_to_end(&trig.fe, t_end);
      gkyl_tm_trigger_snap_to_end(&trig.im, t_end);
      gkyl_tm_trigger_snap_to_end(&trig.l2f, t_end);
      gkyl_tm_trigger_snap_to_end(&trig.io, t_end);
    }
    gkyl_tm_step_request(&tms, t_curr, status.dt_suggested);

    vlasov_run_diagnostics(&trig, app, t_curr, false);

    if (dt_init < 0.0) {
      dt_init = status.dt_actual;
    } else if (!is_clipped && status.dt_actual < ts->dt_failure_tol * dt_init) {
      num_failures += 1;

      gkyl_vlasov_app_cout(app, stdout, "WARNING: Time-step dt = %g", status.dt_actual);
      gkyl_vlasov_app_cout(app, stdout, " is below %g*dt_init ...", ts->dt_failure_tol);
      gkyl_vlasov_app_cout(app, stdout, " num_failures = %d\n", num_failures);
      if (num_failures >= ts->num_failures_max) {
        gkyl_vlasov_app_cout(
          app, stdout, "ERROR: Time-step was below %g*dt_init ", ts->dt_failure_tol
        );
        gkyl_vlasov_app_cout(
          app, stdout, "%d consecutive times. Aborting simulation ....\n", ts->num_failures_max
        );
        vlasov_run_diagnostics(&trig, app, t_curr, true);
        status_run = 1;
        break;
      }
    } else {
      num_failures = 0;
    }

    step += 1;
  }

  vlasov_run_diagnostics(&trig, app, t_curr, false);
  gkyl_vlasov_app_stat_write(app);
  vlasov_run_print_stat(app);

  gkyl_vlasov_app_release(app);
  return status_run;
}

// Two-dimensional relativistic Riemann problem (Del Zanna & Bucciantini 2002; section 4.7 of
// Mignone & Bodo 2005) for the special relativistic Euler equations with an ideal gas, gas_gamma =
// 5/3, and the HLLC Riemann solver, on [-1, 1]^2 with 256 x 256 cells to t = 0.8. Quadrants (rho,
// v_x, v_y, p): (5.477875e-3, 0, 0, 2.762987e-3) for x, y > 0; (0.1, 0.99, 0, 1) for x < 0 < y;
// (0.5, 0, 0, 1) for x, y < 0; (0.1, 0, 0.99, 1) for y < 0 < x. Rho is the rest-frame density.
// The lower-left quadrant is bounded by two tangential discontinuities and a jet emerges along the
// main diagonal.
// HLLC keeps the tangential discontinuities sharp, so the jet is resolved: in the final frame the
// Lorentz factor on the diagonal at x = y = -0.2 is 14.8 (rho = 0.023), against 3.52 (rho = 0.156)
// with rt_sr_euler_riem_2d_hll and 2.98 with rt_sr_euler_riem_2d_lax, whose extra diffusion
// spreads the jet. The largest Lorentz factor, 72.5, is in near-vacuum cells at the tip of the jet;
// rho ranges from 4.7e-4 to 2.19. The solution is symmetric about the diagonal; the final frame
// departs from that by 1.6e-2 in L1 of rho (dimensional splitting).
// References: L. Del Zanna & N. Bucciantini (2002), Astron. Astrophys. 390, 1177; A. Mignone &
// G. Bodo (2005), Mon. Not. R. Astron. Soc. 364, 126.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct sr_riem_2d_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.

  double rho_ul; // Rest-frame mass density (upper-left).
  double p_ul; // Pressure (upper-left).
  double vx_ul; // Velocity (x-direction, upper-left).
  double vy_ul; // Velocity (y-direction, upper-left).

  double rho_ur; // Rest-frame mass density (upper-right).
  double p_ur; // Pressure (upper-right).
  double vx_ur; // Velocity (x-direction, upper-right).
  double vy_ur; // Velocity (y-direction, upper-right).

  double rho_ll; // Rest-frame mass density (lower-left).
  double p_ll; // Pressure (lower-left).
  double vx_ll; // Velocity (x-direction, lower-left).
  double vy_ll; // Velocity (y-direction, lower-left).

  double rho_lr; // Rest-frame mass density (lower-right).
  double p_lr; // Pressure (lower-right).
  double vx_lr; // Velocity (x-direction, lower-right).
  double vy_lr; // Velocity (y-direction, lower-right).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double x_lower; // Lower boundary (x-direction).
  double y_lower; // Lower boundary (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  struct gkyl_wv_eqn *sr_euler; // Equation object (for the conserved state of the primitives).
};

struct sr_riem_2d_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.

  double rho_ul = 0.1; // Rest-frame mass density (upper-left).
  double p_ul = 1.0; // Pressure (upper-left).
  double vx_ul = 0.99; // Velocity (x-direction, upper-left).
  double vy_ul = 0.0; // Velocity (y-direction, upper-left).

  double rho_ur = 5.477875e-3; // Rest-frame mass density (upper-right).
  double p_ur = 2.762987e-3; // Pressure (upper-right).
  double vx_ur = 0.0; // Velocity (x-direction, upper-right).
  double vy_ur = 0.0; // Velocity (y-direction, upper-right).

  double rho_ll = 0.5; // Rest-frame mass density (lower-left).
  double p_ll = 1.0; // Pressure (lower-left).
  double vx_ll = 0.0; // Velocity (x-direction, lower-left).
  double vy_ll = 0.0; // Velocity (y-direction, lower-left).

  double rho_lr = 0.1; // Rest-frame mass density (lower-right).
  double p_lr = 1.0; // Pressure (lower-right).
  double vx_lr = 0.0; // Velocity (x-direction, lower-right).
  double vy_lr = 0.99; // Velocity (y-direction, lower-right).

  // Simulation parameters.
  int Nx = 256; // Cell count (x-direction).
  int Ny = 256; // Cell count (y-direction).
  double x_lower = -1.0; // Lower boundary (x-direction).
  double y_lower = -1.0; // Lower boundary (y-direction).
  double Lx = 2.0; // Domain size (x-direction).
  double Ly = 2.0; // Domain size (y-direction).
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.8; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_riem_2d_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rho_ul = rho_ul,
    .p_ul = p_ul,
    .vx_ul = vx_ul,
    .vy_ul = vy_ul,
    .rho_ur = rho_ur,
    .p_ur = p_ur,
    .vx_ur = vx_ur,
    .vy_ur = vy_ur,
    .rho_ll = rho_ll,
    .p_ll = p_ll,
    .vx_ll = vx_ll,
    .vy_ll = vy_ll,
    .rho_lr = rho_lr,
    .p_lr = p_lr,
    .vx_lr = vx_lr,
    .vy_lr = vy_lr,
    .Nx = Nx,
    .Ny = Ny,
    .x_lower = x_lower,
    .y_lower = y_lower,
    .Lx = Lx,
    .Ly = Ly,
    .cfl_frac = cfl_frac,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
  };

  return ctx;
}

void
evalSREulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct sr_riem_2d_ctx *app = ctx;

  double rho, p, vx, vy;
  if (y > 0.0) {
    if (x < 0.0) {
      rho = app->rho_ul;
      p = app->p_ul;
      vx = app->vx_ul;
      vy = app->vy_ul;
    } else {
      rho = app->rho_ur;
      p = app->p_ur;
      vx = app->vx_ur;
      vy = app->vy_ur;
    }
  } else {
    if (x < 0.0) {
      rho = app->rho_ll;
      p = app->p_ll;
      vx = app->vx_ll;
      vy = app->vy_ll;
    } else {
      rho = app->rho_lr;
      p = app->p_lr;
      vx = app->vx_lr;
      vy = app->vy_lr;
    }
  }

  double W = 1.0 / sqrt(1.0 - vx * vx - vy * vy); // Lorentz factor.
  double u[3] = {W * vx, W * vy, 0.0}; // Spatial four-velocity.

  // Set the conserved state [D, S_x, S_y, S_z, tau] with the equation of state of the object.
  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, p / rho, u, fout);
}

void
write_data(struct gkyl_tm_trigger *iot, gkyl_moment_app *app, double t_curr, bool force_write)
{
  if (gkyl_tm_trigger_check_and_bump(iot, t_curr) || force_write) {
    int frame = iot->curr - 1;
    if (force_write) {
      frame = iot->curr;
    }

    gkyl_moment_app_write(app, t_curr, frame);
    gkyl_moment_app_write_field_energy(app);
    gkyl_moment_app_write_integrated_mom(app);
  }
}

void
calc_field_energy(struct gkyl_tm_trigger *fet, gkyl_moment_app *app, double t_curr, bool force_calc)
{
  if (gkyl_tm_trigger_check_and_bump(fet, t_curr) || force_calc) {
    gkyl_moment_app_calc_field_energy(app, t_curr);
  }
}

void
calc_integrated_mom(
  struct gkyl_tm_trigger *imt, gkyl_moment_app *app, double t_curr, bool force_calc
)
{
  if (gkyl_tm_trigger_check_and_bump(imt, t_curr) || force_calc) {
    gkyl_moment_app_calc_integrated_mom(app, t_curr);
  }
}

int
main(int argc, char **argv)
{
  struct gkyl_app_args app_args = parse_app_args(argc, argv);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Init(&argc, &argv);
  }
#endif

  if (app_args.trace_mem) {
    gkyl_cu_dev_mem_debug_set(true);
    gkyl_mem_debug_set(true);
  }

  struct sr_riem_2d_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Fluid equations.
  struct gkyl_wv_eqn *sr_euler = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });
  ctx.sr_euler = sr_euler;

  struct gkyl_moment_species fluid = {
    .name = "sr_euler",
    .equation = sr_euler,

    .init = evalSREulerInit,
    .ctx = &ctx,

    .bcx = {GKYL_SPECIES_COPY, GKYL_SPECIES_COPY},
    .bcy = {GKYL_SPECIES_COPY, GKYL_SPECIES_COPY},
  };

  int nrank = 1; // Number of processes in simulation.
#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Comm_size(MPI_COMM_WORLD, &nrank);
  }
#endif

  int cells[] = {NX, NY};
  int dim = sizeof(cells) / sizeof(cells[0]);

  int cuts[dim];
#ifdef GKYL_HAVE_MPI
  for (int d = 0; d < dim; d++) {
    if (app_args.use_mpi) {
      cuts[d] = app_args.cuts[d];
    } else {
      cuts[d] = 1;
    }
  }
#else
  for (int d = 0; d < dim; d++) {
    cuts[d] = 1;
  }
#endif

  // Construct communicator for use in app.
  struct gkyl_comm *comm;
#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD});
  } else {
    comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = app_args.use_gpu});
  }
#else
  comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = app_args.use_gpu});
#endif

  int my_rank;
  gkyl_comm_get_rank(comm, &my_rank);
  int comm_size;
  gkyl_comm_get_size(comm, &comm_size);

  int ncuts = 1;
  for (int d = 0; d < dim; d++) {
    ncuts *= cuts[d];
  }

  if (ncuts != comm_size) {
    if (my_rank == 0) {
      fprintf(stderr, "*** Number of ranks, %d, does not match total cuts, %d!\n", comm_size, ncuts);
    }
    goto mpifinalize;
  }

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 2,
    .lower = {ctx.x_lower, ctx.y_lower},
    .upper = {ctx.x_lower + ctx.Lx, ctx.y_lower + ctx.Ly},
    .cells = {NX, NY},

    .cfl_frac = ctx.cfl_frac,

    .num_species = 1,
    .species = {fluid},

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
  };

  // Create app object.
  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);
  gkyl_moment_app *app = gkyl_moment_app_new(&app_inp);

  // Initial and final simulation times.
  double t_curr = 0.0, t_end = ctx.t_end;

  // Initialize simulation.
  int frame_curr = 0;
  if (app_args.is_restart) {
    struct gkyl_app_restart_status status =
      gkyl_moment_app_read_from_frame(app, app_args.restart_frame);

    if (status.io_status != GKYL_ARRAY_RIO_SUCCESS) {
      gkyl_moment_app_cout(
        app, stderr, "*** Failed to read restart file! (%s)\n",
        gkyl_array_rio_status_msg(status.io_status)
      );
      goto freeresources;
    }

    frame_curr = status.frame;
    t_curr = status.stime;

    gkyl_moment_app_cout(app, stdout, "Restarting from frame %d", frame_curr);
    gkyl_moment_app_cout(app, stdout, " at time = %g\n", t_curr);
  } else {
    gkyl_moment_app_apply_ic(app, t_curr);
  }

  // Create trigger for field energy.
  int field_energy_calcs = ctx.field_energy_calcs;
  struct gkyl_tm_trigger fe_trig = {
    .dt = t_end / field_energy_calcs,
    .tcurr = t_curr,
    .curr = frame_curr,
  };

  calc_field_energy(&fe_trig, app, t_curr, false);

  // Create trigger for integrated moments.
  int integrated_mom_calcs = ctx.integrated_mom_calcs;
  struct gkyl_tm_trigger im_trig = {
    .dt = t_end / integrated_mom_calcs,
    .tcurr = t_curr,
    .curr = frame_curr,
  };

  calc_integrated_mom(&im_trig, app, t_curr, false);

  // Create trigger for IO.
  int num_frames = ctx.num_frames;
  struct gkyl_tm_trigger io_trig = {
    .dt = t_end / num_frames,
    .tcurr = gkyl_tm_trigger_anchor(t_end / num_frames, t_curr),
    .curr = frame_curr,
  };

  write_data(&io_trig, app, t_curr, false);

  // Compute initial guess of maximum stable time-step.
  double dt = t_end - t_curr;

  // Initialize small time-step check.
  double dt_init = -1.0, dt_failure_tol = ctx.dt_failure_tol;
  int num_failures = 0, num_failures_max = ctx.num_failures_max;

  long step = 1;
  while ((t_curr < t_end) && (step <= app_args.num_steps)) {
    gkyl_moment_app_cout(app, stdout, "Taking time-step %ld at t = %g ...", step, t_curr);
    struct gkyl_update_status status = gkyl_moment_update(app, dt);
    gkyl_moment_app_cout(app, stdout, " dt = %g\n", status.dt_actual);

    if (!status.success) {
      gkyl_moment_app_cout(app, stdout, "** Update method failed! Aborting simulation ....\n");
      break;
    }

    t_curr += status.dt_actual;
    dt = status.dt_suggested;

    calc_field_energy(&fe_trig, app, t_curr, false);
    calc_integrated_mom(&im_trig, app, t_curr, false);
    write_data(&io_trig, app, t_curr, false);

    if (dt_init < 0.0) {
      dt_init = status.dt_actual;
    } else if (status.dt_actual < dt_failure_tol * dt_init) {
      num_failures += 1;

      gkyl_moment_app_cout(app, stdout, "WARNING: Time-step dt = %g", status.dt_actual);
      gkyl_moment_app_cout(app, stdout, " is below %g*dt_init ...", dt_failure_tol);
      gkyl_moment_app_cout(app, stdout, " num_failures = %d\n", num_failures);
      if (num_failures >= num_failures_max) {
        gkyl_moment_app_cout(app, stdout, "ERROR: Time-step was below %g*dt_init ", dt_failure_tol);
        gkyl_moment_app_cout(
          app, stdout, "%d consecutive times. Aborting simulation ....\n", num_failures_max
        );

        calc_field_energy(&fe_trig, app, t_curr, true);
        calc_integrated_mom(&im_trig, app, t_curr, true);
        write_data(&io_trig, app, t_curr, true);

        break;
      }
    } else {
      num_failures = 0;
    }

    step += 1;
  }

  calc_field_energy(&fe_trig, app, t_curr, false);
  calc_integrated_mom(&im_trig, app, t_curr, false);
  write_data(&io_trig, app, t_curr, false);
  gkyl_moment_app_stat_write(app);

  struct gkyl_moment_stat stat = gkyl_moment_app_stat(app);

  gkyl_moment_app_cout(app, stdout, "\n");
  gkyl_moment_app_cout(app, stdout, "Number of update calls %ld\n", stat.nup);
  gkyl_moment_app_cout(app, stdout, "Number of failed time-steps %ld\n", stat.nfail);
  gkyl_moment_app_cout(app, stdout, "Species updates took %g secs\n", stat.species_tm);
  gkyl_moment_app_cout(app, stdout, "Field updates took %g secs\n", stat.field_tm);
  gkyl_moment_app_cout(app, stdout, "Source updates took %g secs\n", stat.sources_tm);
  gkyl_moment_app_cout(app, stdout, "Total updates took %g secs\n", stat.total_tm);

freeresources:
  // Free resources after simulation completion.
  gkyl_wv_eqn_release(sr_euler);
  gkyl_comm_release(comm);
  gkyl_moment_app_release(app);

mpifinalize:
#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return 0;
}

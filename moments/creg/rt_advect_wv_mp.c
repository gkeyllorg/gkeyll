// Discontinuous initial data test, with monotonicity-preserving reconstruction, for the linear advection equation.
// Input parameters match the initial conditions in Section 4.1, Example 2, from the article:
// A. Suresh and H. T. Huynh (1997), "Accurate Monotonicity-Preserving Schemes with Runge-Kutta Time Stepping",
// Journal of Computational Physics, Volume 136 (1): 83-99.
// https://www.sciencedirect.com/science/article/pii/S0021999197957454

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_advect.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct advect_wv_mp_ctx {
  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  double v_advect; // Advection velocity.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct advect_wv_mp_ctx
create_ctx(void)
{
  // Simulation parameters.
  int Nx = 200; // Cell count (x-direction).
  double Lx = 2.0; // Domain size (x-direction).
  double v_advect = 1.0; // Advection velocity.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 20.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct advect_wv_mp_ctx ctx = {
    .Nx = Nx,
    .Lx = Lx,
    .v_advect = v_advect,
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
evalInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];

  double f = 0.0;

  if (-0.8 <= x && x <= -0.6) {
    f =
      exp(-log(2.0) * (x + 0.7) * (x + 0.7) / 0.0009); // Advected quantity (between -0.8 and -0.6).
  } else if (-0.4 <= x && x <= -0.2) {
    f = 1.0; // Advected quantity (between -0.4 and -0.2).
  } else if (0 <= x && x <= 0.2) {
    f = 1.0 - fabs(10.0 * (x - 0.1)); // Advected quantity (between 0 and 0.2).
  } else if (0.4 <= x && x <= 0.6) {
    f = sqrt(1.0 - 100.0 * (x - 0.5) * (x - 0.5)); // Advected quantity (between 0.4 and 0.6).
  }

  // Set advected quantity.
  fout[0] = f;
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

  // Construct communicator for use in app (before any device object: on GPUs under MPI the
  // communicator selects this rank's device).
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  struct advect_wv_mp_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Linear advection equation.
  struct gkyl_wv_eqn *advect = gkyl_wv_advect_new(ctx.v_advect, false);

  struct gkyl_moment_species fluid = {
    .name = "q",
    .equation = advect,

    .init = evalInit,
    .ctx = &ctx,
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {-0.5 * ctx.Lx},
    .upper = {0.5 * ctx.Lx},
    .cells = {NX},

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},
    .cfl_frac = ctx.cfl_frac,

    .scheme_type = GKYL_MOMENT_MP,
    .mp_recon = app_args.mp_recon,

    .num_species = 1,
    .species = {fluid},

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
  };

  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);
  struct gkyl_moment_run_inp run_inp = {
    .app_inp = app_inp,
    .time_stepping =
      {
        .t_end = ctx.t_end,
        .num_frames = ctx.num_frames,
        .field_energy_calcs = ctx.field_energy_calcs,
        .integrated_mom_calcs = ctx.integrated_mom_calcs,
        .dt_failure_tol = ctx.dt_failure_tol,
        .num_failures_max = ctx.num_failures_max,
        .is_restart = app_args.is_restart,
        .restart_frame = app_args.restart_frame,
        .num_steps = app_args.num_steps,
      },
  };
  int status = gkyl_moment_run_simulation(&run_inp);

  gkyl_moment_comms_release(comm);
  gkyl_wv_eqn_release(advect);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

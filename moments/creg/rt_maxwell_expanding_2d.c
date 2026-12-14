#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct maxwell_expanding_2d_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.

  double gas_gamma; // Adiabatic index.
  double U0; // (Initial) comoving plasma velocity.
  double R0; // (Initial) radial distance from expansion/contraction center.

  double E0; // Reference electric field strength.
  double k_wave_x; // Wave number (x-direction).
  double k_wave_y; // Wave number (y-direction).

  // Derived physical quantities (using normalized code units).
  double k_norm; // Wave number normalization factor.
  double k_xn; // Normalized wave number (x-direction).
  double k_yn; // Normalized wave number (y-direction).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct maxwell_expanding_2d_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.

  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double U0 = 2.0; // (Initial) comoving plasma velocity.
  double R0 = 1.0; // (Initial) radial distance from expansion/contraction center.

  double E0 = 1.0 / sqrt(3.0); // Reference electric field strength.
  double k_wave_x = 2.0; // Wave number (x-direction).
  double k_wave_y = 2.0; // Wave number (y-direction).

  // Derived physical quantities (using normalized code units).
  double k_norm =
    sqrt((k_wave_x * k_wave_x) + (k_wave_y * k_wave_y)); // Wave number normalization factor.
  double k_xn = k_wave_x / k_norm; // Normalized wave number (x-direction).
  double k_yn = k_wave_y / k_norm; // Normalized wave number (y-direction).

  // Simulation parameters.
  int Nx = 128; // Cell count (x-direction).
  int Ny = 128; // Cell count (y-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double Ly = 1.0; // Domain size (y-direction).
  double cfl_frac = 0.95; // CFL coefficient.

  double t_end = 2.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct maxwell_expanding_2d_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .gas_gamma = gas_gamma,
    .U0 = U0,
    .R0 = R0,
    .E0 = E0,
    .k_wave_x = k_wave_x,
    .k_wave_y = k_wave_y,
    .k_norm = k_norm,
    .k_xn = k_xn,
    .k_yn = k_yn,
    .Nx = Nx,
    .Ny = Ny,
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
evalEulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // Set fluid mass density.
  fout[0] = 1.0;
  // Set fluid momentum density.
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  // Set fluid total energy density.
  fout[4] = 1.0;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct maxwell_expanding_2d_ctx *app = ctx;

  double pi = app->pi;

  double E0 = app->E0;
  double k_wave_x = app->k_wave_x;
  double k_wave_y = app->k_wave_y;
  double k_xn = app->k_xn;
  double k_yn = app->k_yn;

  double Lx = app->Lx;
  double Ly = app->Ly;

  double phi = (((2.0 * pi) / Lx) * (k_wave_x * x)) + (((2.0 * pi) / Ly) * (k_wave_y * y));

  double Ex = -E0 * cos(phi); // Total electric field (x-direction).
  double Ey = E0 * cos(phi); // Total electric field (y-direction).
  double Ez = E0 * cos(phi); // Total electric field (z-direction).

  double Bx = E0 * cos(phi) * ((2.0 * pi) / Ly) * k_yn; // Total magnetic field (x-direction).
  double By = -E0 * cos(phi) * ((2.0 * pi) / Lx) * k_xn; // Total magnetic field (y-direction).
  double Bz =
    E0 * cos(phi) * ((2.0 * pi) / Ly) * (-k_xn - k_yn); // Total magnetic field (z-direction).

  // Set electric field.
  fout[0] = Ex, fout[1] = Ey;
  fout[2] = Ez;
  // Set magnetic field.
  fout[3] = Bx, fout[4] = By;
  fout[5] = Bz;
  // Set correction potentials.
  fout[6] = 0.0;
  fout[7] = 0.0;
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

  struct maxwell_expanding_2d_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Fluid equations.
  struct gkyl_wv_eqn *euler = gkyl_wv_euler_new(ctx.gas_gamma, app_args.use_gpu);

  struct gkyl_moment_species fluid = {
    .name = "euler",
    .equation = euler,

    .init = evalEulerInit,
    .ctx = &ctx,

    .has_volume_sources = true,
    .volume_gas_gamma = ctx.gas_gamma,
    .volume_U0 = ctx.U0,
    .volume_R0 = ctx.R0,
  };

  // Field.
  struct gkyl_moment_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .limiter = GKYL_NO_LIMITER,
    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 2,
    .lower = {0.0, 0.0},
    .upper = {ctx.Lx, ctx.Ly},
    .cells = {NX, NY},

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
          },
      },
    .cfl_frac = ctx.cfl_frac,

    .num_species = 1,
    .species = {fluid},

    .field = field,

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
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
  gkyl_wv_eqn_release(euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// Shock tube test on a plane-symmetric Gowdy spacetime for the coupled fluid-Einstein equations, assuming an ultra-relativistic equation of state.
// Input parameters taken from the initial conditions in Section 9 (Riemann problem 1), from the article:
// A. P. Barnes, P. G. Lefloch, B. G. Schmidt and J. M. Stewart (2004), "The Glimm scheme for perfect fluids on plane-symmetric Gowdy spacetimes",
// Classical and Quantum Gravity, Volume 21 (22): 5043.
// https://iopscience.iop.org/article/10.1088/0264-9381/21/22/003

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_medium.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct gr_einstein_plane_shock_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double kappa; // Stress-energy prefactor in the Einstein field equations.

  double exp_2a; // Exponential appearing in dt and dx metric terms.

  // Derived physical quantities (using normalized code units).
  double rhol; // Left fluid mass density.
  double rhor; // Right fluid mass density.

  double Etot_l; // Left fluid total energy density.
  double Etot_r; // Right fluid total energy density.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct gr_einstein_plane_shock_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.
  double kappa = 8.0 * pi; // Stress-energy prefactor in the Einstein field equations.

  double exp_2a = exp(-4.0); // Exponential appearing in dt and dx metric terms.

  // Derived physical quantities (using normalized code units).
  double rhol = 100.0 / kappa; // Left fluid mass density.
  double rhor = 1.0 / kappa; // Right fluid mass density.

  double Etot_l = rhol; // Left fluid total energy density.
  double Etot_r = rhor; // Right fluid total energy density.

  // Simulation parameters.
  int Nx = 4096; // Cell count (x-direction).
  double Lx = 2.0; // Domain size (x-direction).
  double cfl_frac = 0.95; // CFL coefficient.

  double t_end = 0.5; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct gr_einstein_plane_shock_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .kappa = kappa,
    .exp_2a = exp_2a,
    .rhol = rhol,
    .rhor = rhor,
    .Etot_l = Etot_l,
    .Etot_r = Etot_r,
    .Nx = Nx,
    .Lx = Lx,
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
evalGRMediumInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct gr_einstein_plane_shock_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double kappa = app->kappa;

  double exp_2a = app->exp_2a;

  double Etot_l = app->Etot_l;
  double Etot_r = app->Etot_r;

  double Etot = 0.0;

  if (x < 0.0) {
    Etot = Etot_l; // Fluid total energy density (left).
  } else {
    Etot = Etot_r; // Fluid total energy density (right).
  }

  double a_dt = 0.0; // Time derivative of metric term a.
  double a_dx = 0.0; // Space derivative of metric term a.
  double b_dt = 0.0; // Time derivative of metric term b.
  double b_dx =
    -sqrt((kappa * exp_2a * Etot) / 3.0) *
    tan((0.5 * x * sqrt(3.0 * kappa * exp_2a * Etot))); // Space derivative of metric term b.
  double c_dt = 0.0; // Time derivative of metric term c.
  double c_dx = 0.0; // Space derivative of metric term c.

  double b_dx_plus = -sqrt((kappa * exp_2a * Etot) / 3.0) *
                     tan((0.5 * (x + (0.5 * pow(10.0, -8.0))) * sqrt(3.0 * kappa * exp_2a * Etot)));
  double b_dx_minus =
    -sqrt((kappa * exp_2a * Etot) / 3.0) *
    tan((0.5 * (x - (0.5 * pow(10.0, -8.0))) * sqrt(3.0 * kappa * exp_2a * Etot)));

  double a_dt_dx = 0.0; // Mixed space-time derivative of metric term a.
  double a_dx_dx = 0.0; // Second space derivative of metric term a.
  double b_dt_dx = 0.0; // Mixed space-time derivative of metric term b.
  double b_dx_dx =
    (b_dx_plus - b_dx_minus) / pow(10.0, -8.0); // Second space derivative of metric term b.
  double c_dt_dx = 0.0; // Mixed space-time derivative of metric term c.
  double c_dx_dx = 0.0; // Second space derivative of metric term c.

  double mom_x = 0.0; // Fluid momentum (x-direction).

  // Set exponential appearing in dt and dx metric terms.
  fout[0] = exp_2a;
  // Set first time and space derivatives of metric terms.
  fout[1] = a_dt;
  fout[2] = a_dx;
  fout[3] = b_dt;
  fout[4] = b_dx;
  fout[5] = c_dt;
  fout[6] = c_dx;
  // Set second time and space derivatives of metric terms.
  fout[7] = a_dt_dx;
  fout[8] = a_dx_dx;
  fout[9] = b_dt_dx;
  fout[10] = b_dx_dx;
  fout[11] = c_dt_dx;
  fout[12] = c_dx_dx;
  // Set fluid total energy density.
  fout[13] = Etot;
  // Set fluid momentum density.
  fout[14] = mom_x;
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

  struct gr_einstein_plane_shock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Fluid equations.
  struct gkyl_wv_eqn *gr_medium = gkyl_wv_gr_medium_new(ctx.gas_gamma, ctx.kappa, app_args.use_gpu);

  struct gkyl_moment_species fluid = {
    .name = "gr_medium",
    .equation = gr_medium,

    .init = evalGRMediumInit,
    .ctx = &ctx,

    .has_einstein_medium = true,
    .medium_gas_gamma = ctx.gas_gamma,
    .medium_kappa = ctx.kappa,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {-0.5 * ctx.Lx},
    .upper = {0.5 * ctx.Lx},
    .cells = {NX},
    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .cfl_frac = ctx.cfl_frac,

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
  gkyl_wv_eqn_release(gr_medium);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

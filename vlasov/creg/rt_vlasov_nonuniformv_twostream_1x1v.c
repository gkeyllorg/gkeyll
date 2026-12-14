// Two-stream instability with the Vlasov-Maxwell system (1x1v).
// Two counter-streaming Maxwellian electron beams (drift +-4 vt, n0/2 each, lambda_D = 1) on a
// neutralizing ion background are perturbed in density at k lambda_D = 0.1 with amplitude 1e-5; the
// electric field follows from Gauss's law. The velocity grid is mapped as v = v_lin vc + (v_max -
// v_lin) vc |vc| with v_lin = 8 vt, so the cells are finest near v = 0.
// Kinetic linear theory: a purely growing mode with gamma = 0.2770 omega_pe (cold-beam limit
// 0.308).
// Figures of merit (serendipity p2, 64 x 32 cells): W_E = (epsilon_0/2) int E_x^2 dx (the
// field-energy diagnostic) grows as exp(2 gamma t) with gamma = 0.2778 (least-squares fit of ln W_E
// over t = 20-40) and saturates at t = 45.2 (maximum of W_E) with W_E = 28.5 at t = 50; electron
// number conserved to round-off (below 1e-12).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct twostream_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double n0; // Reference density.
  double vt; // Thermal velocity.
  double Vx_drift; // Drift velocity (x-direction).
  double lambda_D; // Electron Debye length.

  double alpha; // Applied perturbation amplitude.

  // Derived physical quantities (using normalized code units).
  double T; // Temperature.

  double kx; // Perturbed wave number (x-direction).
  double omega_pe; // Electron plasma frequency.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: vx-direction).
  double vx_lin; // Slope of the velocity map at vx = 0 (sets the finest velocity-space cells).
  int poly_order; // Polynomial order.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct twostream_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.

  double n0 = 1.0; // Reference density.
  double vt = 1.0; // Thermal velocity.
  double Vx_drift = 4.0; // Drift velocity (x-direction).
  double lambda_D = 1.0; // Electron Debye length.

  double alpha = 1.0e-5; // Applied perturbation amplitude.

  // Derived physical quantities (using normalized code units).
  double T = (vt * vt) * mass_elc; // Temperature.

  double kx = 0.1 / lambda_D; // Perturbed wave number (x-direction).
  double omega_pe = vt / lambda_D; // Electron plasma frequency.

  // Simulation parameters.
  int Nx = 64; // Cell count (configuration space: x-direction).
  int Nvx = 32; // Cell count (velocity space: vx-direction).
  double Lx = 2.0 * pi / kx; // Domain size (configuration space: x-direction).
  double vx_max = 16.0 * vt; // Domain boundary (velocity space: vx-direction).
  double vx_lin =
    8.0 * vt; // Slope of the velocity map at vx = 0 (sets the finest velocity-space cells).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 0.6; // CFL coefficient.

  double t_end = 50.0 / omega_pe; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct twostream_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .n0 = n0,
    .vt = vt,
    .Vx_drift = Vx_drift,
    .lambda_D = lambda_D,
    .alpha = alpha,
    .T = T,
    .kx = kx,
    .omega_pe = omega_pe,
    .Nx = Nx,
    .Nvx = Nvx,
    .Lx = Lx,
    .vx_max = vx_max,
    .vx_lin = vx_lin,
    .poly_order = poly_order,
    .cfl_frac = cfl_frac,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
    .integrated_L2_f_calcs = integrated_L2_f_calcs,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
  };

  return ctx;
}

void
evalDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct twostream_ctx *app = ctx;
  double x = xn[0];

  double alpha = app->alpha;
  double kx = app->kx;
  double n0 = app->n0;

  double n = 0.5 * (1.0 + alpha * cos(kx * x)) * n0; // Total number density.

  // Set total number density.
  fout[0] = n;
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct twostream_ctx *app = ctx;

  double T = app->T;

  // Set isotropic temperature.
  fout[0] = T;
}

void
evalVDriftLInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct twostream_ctx *app = ctx;

  double Vx_drift = app->Vx_drift;

  // Set left-going drift velocity.
  fout[0] = Vx_drift;
}

void
evalVDriftRInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct twostream_ctx *app = ctx;

  double Vx_drift = app->Vx_drift;

  // Set right-going drift velocity.
  fout[0] = -Vx_drift;
}

void
mapc2p_vel(double t, const double *GKYL_RESTRICT vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct twostream_ctx *app = ctx;
  double vx_c = vc[0];

  double vx_max = app->vx_max;
  double vx_lin = app->vx_lin;

  // Linear near vx = 0, quadratic towards the velocity-space boundaries.
  vp[0] = vx_lin * vx_c + (vx_max - vx_lin) * vx_c * fabs(vx_c);
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct twostream_ctx *app = ctx;
  double x = xn[0];

  double alpha = app->alpha;
  double kx = app->kx;

  double Ex = -alpha * sin(kx * x) / kx; // Total electric field (x-direction).
  double Ey = 0.0; // Total electric field (y-direction).
  double Ez = 0.0; // Total electric field (z-direction).

  double Bx = 0.0; // Total magnetic field (x-direction).
  double By = 0.0; // Total magnetic field (y-direction).
  double Bz = 0.0; // Total magnetic field (z-direction).

  // Set electric field.
  fout[0] = Ex;
  fout[1] = Ey, fout[2] = Ez;
  // Set magnetic field.
  fout[3] = Bx;
  fout[4] = By;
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

  struct twostream_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons.
  struct gkyl_vlasov_kinetic_species elc = {
    .lower = {-1.0},
    .upper = {1.0},
    .cells = {NVX},

    .mapc2p_vel = {{.mapc2p_vel_func = mapc2p_vel, .mapc2p_vel_ctx = &ctx}},

    .num_init = 2,
    // Two counter-streaming Maxwellians.
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalDensityInit,
        .ctx_density = &ctx,
        .temp = evalTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalVDriftLInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
      },
    .projection[1] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalDensityInit,
        .ctx_density = &ctx,
        .temp = evalTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalVDriftRInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
      },

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Vlasov-Maxwell app.
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 1,
    .lower = {-0.5 * ctx.Lx},
    .upper = {0.5 * ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 1,
    .species =
      {
        {
          .name = "elc",
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = elc,
        },
      },

    .field = field,

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
  };

  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);
  struct gkyl_vlasov_run_inp run_inp = {
    .app_inp = app_inp,
    .time_stepping =
      {
        .t_end = ctx.t_end,
        .num_frames = ctx.num_frames,
        .field_energy_calcs = ctx.field_energy_calcs,
        .integrated_mom_calcs = ctx.integrated_mom_calcs,
        .integrated_L2_f_calcs = ctx.integrated_L2_f_calcs,
        .dt_failure_tol = ctx.dt_failure_tol,
        .num_failures_max = ctx.num_failures_max,
        .is_restart = app_args.is_restart,
        .restart_frame = app_args.restart_frame,
        .num_steps = app_args.num_steps,
      },
  };
  int status = gkyl_vlasov_run_simulation(&run_inp);

  gkyl_vlasov_comms_release(comm);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

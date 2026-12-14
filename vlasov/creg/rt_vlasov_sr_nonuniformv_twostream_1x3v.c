// Relativistic two-stream instability with the Vlasov-Maxwell system (1x3v).
// Two counter-streaming Maxwell-Juttner electron beams (drift +-0.9 c, T = 0.04 mc^2, n0/2 each) on
// a neutralizing ion background are perturbed in density at k = 0.3 omega_pe/c with amplitude 1e-5;
// the electric field follows from Gauss's law. The 3V beams keep py and pz on 4 cells each. The
// momentum grid is mapped as p = p_lin pc + (p_max - p_lin) pc |pc| in each direction (p_lin = 4 in
// px, 0.4 in py and pz), so the cells are finest near p = 0.
// Kinetic linear theory for the 1D Maxwell-Juttner beams at k = 0.3: a purely growing mode with
// gamma = 0.1561 omega_pe, omega_pe = sqrt(n0 e^2 / (epsilon0 m)) = 1 with n0 the rest-frame
// density.
// Figures of merit (serendipity p2, 8 x 16 x 4 x 4 cells): the field energy W_E grows as exp(2
// gamma t) with gamma = 0.1529 (least-squares fit of ln W_E over t = 30-60) and saturates at t =
// 76.0 (maximum of W_E, 1.66); W_E = 1.36 at t = 80; electron number conserved to round-off (below
// 5e-14).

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

struct twostream_sr_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double n0; // Reference density.
  double T; // Temperature (units of mc^2).
  double Vx_drift; // Drift velocity (x-direction).

  double alpha; // Applied perturbation amplitude.
  double kx; // Perturbed wave number (x-direction).

  // Derived physical quantities (using normalized code units).
  double gamma; // Gamma factor.
  double Vx_drift_SR; // Relativistic drift velocity (x-direction).

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  int Nvy; // Cell count (velocity space: vy-direction).
  int Nvz; // Cell count (velocity space: vz-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: vx-direction).
  double vy_max; // Domain boundary (velocity space: vy-direction).
  double vz_max; // Domain boundary (velocity space: vz-direction).
  double vx_lin; // Slope of the velocity map at vx = 0 (sets the finest velocity-space cells).
  double vy_lin; // Slope of the velocity map at vy = 0 (sets the finest velocity-space cells).
  double vz_lin; // Slope of the velocity map at vz = 0 (sets the finest velocity-space cells).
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

struct twostream_sr_ctx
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
  double T = 0.04; // Temperature (units of mc^2).
  double Vx_drift = 0.9; // Drift velocity (x-direction).

  double alpha = 1.0e-5; // Applied perturbation amplitude.
  double kx = 0.3; // Perturbed wave number (x-direction); close to the fastest-growing mode.

  // Derived physical quantities (using normalized code units).
  double gamma = 1.0 / sqrt(1.0 - (Vx_drift * Vx_drift)); // Gamma factor.
  double Vx_drift_SR = gamma * Vx_drift; // Relativistic drift velocity (x-direction).

  // Simulation parameters.
  int Nx = 8; // Cell count (configuration space: x-direction).
  int Nvx = 16; // Cell count (velocity space: vx-direction).
  int Nvy = 4; // Cell count (velocity space: vy-direction).
  int Nvz = 4; // Cell count (velocity space: vz-direction).
  double Lx = 2.0 * pi / kx; // Domain size (configuration space: x-direction).
  double vx_max = 8.0; // Domain boundary (velocity space: vx-direction).
  double vy_max = 2.0; // Domain boundary (velocity space: vy-direction).
  double vz_max = 2.0; // Domain boundary (velocity space: vz-direction).
  double vx_lin =
    4.0; // Slope of the velocity map at vx = 0 (sets the finest velocity-space cells).
  double vy_lin =
    0.4; // Slope of the velocity map at vy = 0 (sets the finest velocity-space cells).
  double vz_lin =
    0.4; // Slope of the velocity map at vz = 0 (sets the finest velocity-space cells).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 80.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct twostream_sr_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .n0 = n0,
    .T = T,
    .Vx_drift = Vx_drift,
    .alpha = alpha,
    .kx = kx,
    .gamma = gamma,
    .Vx_drift_SR = Vx_drift_SR,
    .Nx = Nx,
    .Nvx = Nvx,
    .Nvy = Nvy,
    .Nvz = Nvz,
    .Lx = Lx,
    .vx_max = vx_max,
    .vy_max = vy_max,
    .vz_max = vz_max,
    .vx_lin = vx_lin,
    .vy_lin = vy_lin,
    .vz_lin = vz_lin,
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
  struct twostream_sr_ctx *app = ctx;
  double x = xn[0];

  double alpha = app->alpha;
  double kx = app->kx;
  double n0 = app->n0;

  // Set total number density.
  fout[0] = 0.5 * (1.0 + alpha * cos(kx * x)) * n0;
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct twostream_sr_ctx *app = ctx;

  double T = app->T;

  // Set isotropic temperature.
  fout[0] = T;
}

void
evalVDriftLInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct twostream_sr_ctx *app = ctx;

  double Vx_drift_SR = app->Vx_drift_SR;

  // Set left-going relativistic drift velocity.
  fout[0] = Vx_drift_SR;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalVDriftRInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct twostream_sr_ctx *app = ctx;

  double Vx_drift_SR = app->Vx_drift_SR;

  // Set right-going relativistic velocity.
  fout[0] = -Vx_drift_SR;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
mapc2p_vx(double t, const double *GKYL_RESTRICT vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct twostream_sr_ctx *app = ctx;
  double vx_c = vc[0];

  double vx_max = app->vx_max;
  double vx_lin = app->vx_lin;

  // Quadratic velocity map: finest cells at the origin, stretching to the domain boundary.
  vp[0] = vx_lin * vx_c + (vx_max - vx_lin) * vx_c * fabs(vx_c);
}

void
mapc2p_vy(double t, const double *GKYL_RESTRICT vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct twostream_sr_ctx *app = ctx;
  double vy_c = vc[0];

  double vy_max = app->vy_max;
  double vy_lin = app->vy_lin;

  // Quadratic velocity map: finest cells at the origin, stretching to the domain boundary.
  vp[0] = vy_lin * vy_c + (vy_max - vy_lin) * vy_c * fabs(vy_c);
}

void
mapc2p_vz(double t, const double *GKYL_RESTRICT vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct twostream_sr_ctx *app = ctx;
  double vz_c = vc[0];

  double vz_max = app->vz_max;
  double vz_lin = app->vz_lin;

  // Quadratic velocity map: finest cells at the origin, stretching to the domain boundary.
  vp[0] = vz_lin * vz_c + (vz_max - vz_lin) * vz_c * fabs(vz_c);
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct twostream_sr_ctx *app = ctx;
  double x = xn[0];

  double alpha = app->alpha;
  double kx = app->kx;
  double gamma = app->gamma;

  double Ex = -alpha * gamma * sin(kx * x) / kx; // Total electric field (x-direction).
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

  struct twostream_sr_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);
  int NVY = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvy);
  int NVZ = APP_ARGS_CHOOSE(app_args.vcells[2], ctx.Nvz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons.
  struct gkyl_vlasov_kinetic_species elc = {
    .model_id = GKYL_MODEL_SR,
    .lower = {-1.0, -1.0, -1.0},
    .upper = {1.0, 1.0, 1.0},
    .cells = {NVX, NVY, NVZ},

    .mapc2p_vel =
      {
        {.mapc2p_vel_func = mapc2p_vx, .mapc2p_vel_ctx = &ctx},
        {.mapc2p_vel_func = mapc2p_vy, .mapc2p_vel_ctx = &ctx},
        {.mapc2p_vel_func = mapc2p_vz, .mapc2p_vel_ctx = &ctx},
      },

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
        .use_last_converged = true,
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
        .use_last_converged = true,
      },

    .num_diag_moments = 2,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1},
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
    .vdim = 3,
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

// Relativistic two-stream instability of a pair plasma with Compton radiation drag (Vlasov-Maxwell,
// 2x1v).
// Electrons and positrons (n0 each) counter-stream at +-0.5 c with T = 0.1 mc^2; an applied current
// cancels the pair current. A spectrum of modes k = (n kx, m ky) with kx = 2 pi / Lx, ky = 2 pi /
// Ly, n = -16..16 (n != 0), m = -16..16, with random amplitudes and phases from a fixed-seed
// generator (pcg64; the C and Lua inputs therefore differ in their seed spectrum), seeds the
// electron density at amplitude 1e-3, the electric field following from Gauss's law. The Compton
// drag -(p - p0)/t_cool with t_cool = 3000 would remove 2.8% of a beam's momentum over the run; the
// applied current holds the mean plasma current, so the drag is balanced by a mean inductive field
// and the beams' momentum is set by the instability. The momentum grid is uniform near p = 0 (cells
// of width 0.07) and continues quadratically to |p| = 32.
// Kinetic linear theory for the 1D Maxwell-Juttner pair beams: the fastest seeded mode is k = 1.0
// with gamma = 0.120 omega_pe (omega_pe = sqrt(n0 e^2 / (epsilon0 m)) = 1, n0 the rest-frame
// density per species); k = 0.5 grows at 0.085 and k >= 2 is stable. The theory applies to the ky =
// 0 modes; the total field energy also contains the oblique modes.
// Figures of merit (serendipity p2, 16 x 16 x 64 cells): the field energy grows at gamma = 0.100
// over t = 34-64 and saturates at t = 81; at t = 85 the electron momentum is 1.044 of its initial
// value and the electron kinetic energy (integral of (gamma - 1) f) 1.18 (instability heating);
// number conserved to round-off (below 2e-13).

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

struct rad_twostream_sr_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Positron mass.
  double charge_ion; // Positron charge.

  double n0; // Reference density.
  double T; // Temperature (units of mc^2).
  double Vx_drift; // Drift velocity (x-direction).
  double t_cool; // Cooling time.

  double alpha; // Applied perturbation amplitude.
  int mode_init; // Initial mode to perturb.
  int mode_final; // Final mode to perturb.

  // Derived physical quantities (using normalized code units).
  double gamma; // Gamma factor.
  double Vx_drift_SR; // Relativistic drift velocity (x-direction).

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Ny; // Cell count (configuration space: y-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double Ly; // Domain size (configuration space: y-direction).
  double kx; // Smallest wavenumber (largest wavelength) in the x-domain.
  double ky; // Smallest wavenumber (largest wavelength) in the y-domain.
  double vx_max; // Domain boundary (velocity space: vx-direction).
  double nonuniform_v_pow; // Power of the nonlinear part of the velocity map.
  double pmin; // Velocity-space cell size scale near vx = 0.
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

struct rad_twostream_sr_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_ion = 1.0; // Positron mass.
  double charge_ion = 1.0; // Positron charge.

  double n0 = 1.0; // Reference density.
  double T = 0.1; // Temperature (units of mc^2).
  double Vx_drift = 0.5; // Drift velocity (x-direction).
  double t_cool = 3000.0; // Cooling time.

  double alpha = 1.0e-3; // Applied perturbation amplitude.
  int mode_init = -16; // Initial mode to perturb.
  int mode_final = 16; // Final mode to perturb.

  // Derived physical quantities (using normalized code units).
  double gamma = 1.0 / sqrt(1.0 - (Vx_drift * Vx_drift)); // Gamma factor.
  double Vx_drift_SR = gamma * Vx_drift; // Relativistic drift velocity (x-direction).

  // Simulation parameters.
  int Nx = 16; // Cell count (configuration space: x-direction).
  int Ny = 16; // Cell count (configuration space: y-direction).
  int Nvx = 64; // Cell count (velocity space: vx-direction).
  // Domain size (configuration space: x-direction); two wavelengths of the fastest growing mode.
  double Lx = 4.0 * pi;
  double Ly = 10.0; // Domain size (configuration space: y-direction).
  double kx = 2.0 * pi / Lx; // Smallest wavenumber (largest wavelength) in the x-domain.
  double ky = 2.0 * pi / Ly; // Smallest wavenumber (largest wavelength) in the y-domain.
  double vx_max = 32.0; // Domain boundary (velocity space: vx-direction).
  double nonuniform_v_pow = 2.0; // Quadratic velocity map.
  double pmin = 0.07; // Velocity-space cell size scale near vx = 0.
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 85.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct rad_twostream_sr_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .n0 = n0,
    .T = T,
    .Vx_drift = Vx_drift,
    .t_cool = t_cool,
    .alpha = alpha,
    .mode_init = mode_init,
    .mode_final = mode_final,
    .gamma = gamma,
    .Vx_drift_SR = Vx_drift_SR,
    .Nx = Nx,
    .Ny = Ny,
    .Nvx = Nvx,
    .Lx = Lx,
    .Ly = Ly,
    .kx = kx,
    .ky = ky,
    .vx_max = vx_max,
    .nonuniform_v_pow = nonuniform_v_pow,
    .pmin = pmin,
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
evalDensityElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct rad_twostream_sr_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double pi = app->pi;
  double alpha = app->alpha;
  int mode_init = app->mode_init, mode_final = app->mode_final;
  double kx = app->kx, ky = app->ky;

  // Perturb a spectrum of modes with random amplitudes and phases. The generator is
  // re-seeded on every call so that the same spectrum is used at every point.
  pcg64_random_t rng = gkyl_pcg64_init(0);
  double n = app->n0;
  for (int i = mode_init; i <= mode_final; ++i) {
    if (i != 0) {
      for (int j = mode_init; j <= mode_final; ++j) {
        double amp = gkyl_pcg64_rand_double(&rng), phase = gkyl_pcg64_rand_double(&rng);
        n += alpha * amp * cos(kx * i * x + ky * j * y + 2.0 * pi * phase);
      }
    }
  }

  // Set electron number density.
  fout[0] = n;
}

void
evalDensityIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct rad_twostream_sr_ctx *app = ctx;

  // Set positron number density.
  fout[0] = app->n0;
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct rad_twostream_sr_ctx *app = ctx;

  // Set isotropic temperature.
  fout[0] = app->T;
}

void
evalVDriftElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct rad_twostream_sr_ctx *app = ctx;

  // Set electron relativistic drift velocity.
  fout[0] = app->Vx_drift_SR;
}

void
evalVDriftIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct rad_twostream_sr_ctx *app = ctx;

  // Set positron relativistic drift velocity.
  fout[0] = -app->Vx_drift_SR;
}

void
mapc2p_vel(double t, const double *GKYL_RESTRICT vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct rad_twostream_sr_ctx *app = ctx;
  double vx_c = vc[0];

  double vx_max = app->vx_max;
  double nonuniform_v_pow = app->nonuniform_v_pow;
  double pmin = app->pmin;
  int ncells = app->Nvx;

  // Linear map near vx = 0 that transitions to a power-law map at large |vx|.
  if (vx_c < 0.0) {
    vp[0] = -(pmin * (-vx_c) * ncells + vx_max * pow(vx_c, nonuniform_v_pow));
  } else {
    vp[0] = pmin * vx_c * ncells + vx_max * pow(vx_c, nonuniform_v_pow);
  }
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct rad_twostream_sr_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double pi = app->pi;
  double alpha = app->alpha;
  double gamma = app->gamma;
  int mode_init = app->mode_init, mode_final = app->mode_final;
  double kx = app->kx, ky = app->ky;

  // Electric field from Gauss's law for the electron density perturbation (same random spectrum).
  pcg64_random_t rng = gkyl_pcg64_init(0);
  double Ex = 0.0; // Total electric field (x-direction).
  double Ey = 0.0; // Total electric field (y-direction).
  for (int i = mode_init; i <= mode_final; ++i) {
    if (i != 0) {
      for (int j = mode_init; j <= mode_final; ++j) {
        double amp = gkyl_pcg64_rand_double(&rng), phase = gkyl_pcg64_rand_double(&rng);
        double k2 = (kx * i) * (kx * i) + (ky * j) * (ky * j);
        double s = alpha * gamma * amp * sin(kx * i * x + ky * j * y + 2.0 * pi * phase) / k2;
        Ex -= (kx * i) * s;
        Ey -= (ky * j) * s;
      }
    }
  }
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

void
evalAppCurrent(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct rad_twostream_sr_ctx *app = ctx;

  // Background current balancing the current of the counter-streaming pairs.
  fout[0] = 2.0 * app->n0 * app->Vx_drift_SR;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalSigma(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double y = xn[1];

  // Hyperbolic tangent profile of the resistive layer that damps the fields around y = 0.
  fout[0] = -(tanh(y - 1.0) - tanh(y + 1.0));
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

  struct rad_twostream_sr_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);
  ctx.Nvx = NVX; // The velocity map depends on the number of velocity-space cells.

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons.
  struct gkyl_vlasov_kinetic_species elc = {
    .model_id = GKYL_MODEL_SR,
    .lower = {-1.0},
    .upper = {1.0},
    .cells = {NVX},

    .mapc2p_vel = {{.mapc2p_vel_func = mapc2p_vel, .mapc2p_vel_ctx = &ctx}},

    .num_init = 1,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalDensityElcInit,
        .ctx_density = &ctx,
        .temp = evalTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalVDriftElcInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
        .use_last_converged = true,
      },

    .radiation = {.radiation_id = GKYL_VM_COMPTON_RADIATION, .t_cool = ctx.t_cool, .p0 = 0.0},

    .num_diag_moments = 2,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1},
  };

  // Positrons.
  struct gkyl_vlasov_kinetic_species ion = {
    .model_id = GKYL_MODEL_SR,
    .lower = {-1.0},
    .upper = {1.0},
    .cells = {NVX},

    .mapc2p_vel = {{.mapc2p_vel_func = mapc2p_vel, .mapc2p_vel_ctx = &ctx}},

    .num_init = 1,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalDensityIonInit,
        .ctx_density = &ctx,
        .temp = evalTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalVDriftIonInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
        .use_last_converged = true,
      },

    .radiation = {.radiation_id = GKYL_VM_COMPTON_RADIATION, .t_cool = ctx.t_cool, .p0 = 0.0},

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

    .app_current = evalAppCurrent,
    .app_current_ctx = &ctx,

    .sigma = evalSigma,
    .sigma_ctx = &ctx,
  };

  // Vlasov-Maxwell app.
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 1,
    .lower = {-0.5 * ctx.Lx, -0.5 * ctx.Ly},
    .upper = {0.5 * ctx.Lx, 0.5 * ctx.Ly},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
          },
      },

    .num_species = 2,
    .species =
      {
        {
          .name = "elc",
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = elc,
        },
        {
          .name = "ion",
          .charge = ctx.charge_ion,
          .mass = ctx.mass_ion,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = ion,
        },
      },

    .field = field,

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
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

// Two-stream instability of a charged dark-matter pair plasma with the Vlasov-Poisson system
// including self-gravity and a screened (massive dark photon) electrostatic interaction (1x1v). The
// configuration follows rt_vp_dark_plasma_two_stream_1x1v: electrons and positrons (m = 1, |q| = 1,
// vt = 1) each consist of two counter-streaming Maxwellian beams at +-5 vt with density n0/2, the
// electron beams seeded with random-amplitude, random-phase density noise of amplitude 1e-4 in
// modes 1-32, the positrons unperturbed. Here the electrostatic potential is screened, -nabla^2 phi
// + mu_sq phi = rho_c/epsilon0 with mu_sq = 0.04 (screening length 5 lambda_D), and the
// gravitational coupling is alpha_g = 1e-3 (lambda_J = sqrt(1000) lambda_D = 31.6 lambda_D, omega_J
// = 0.0316 omega_pe) so that lambda_D < 1/mu < lambda_J are separated. The box is 10 pi lambda_J
// long (fundamental k lambda_J = 0.2) and the run lasts 10 Jeans times.
// Kinetic linear theory for the screened counter-streaming beams (dielectric 1 + mu_sq/k^2 + beam
// terms): box modes 2-36 are electrostatically unstable, the fastest being mode 24 (k lambda_D =
// 0.15) with gamma = 0.231 omega_pe (half the unscreened 0.473), so the electrostatic energy grows
// at up to 2 gamma = 0.463.
// Figures of merit (serendipity p2, 128 x 64 cells; the noise comes from the C library's rand(),
// whose sequence differs between platforms, and the ranges below cover the glibc and macOS
// realizations): the electrostatic energy grows at 0.44-0.45 over t = 20-40 (fit of ln E) and peaks
// at 2.6e3-2.7e3 near t = 50; the magnitude of the gravitational energy peaks near t = 280 at a
// strongly realization-dependent 4.5e3-1.05e4; electron and positron numbers conserved to round-off
// (below 2e-12) and total energy (the sum of the kinetic energies, the electrostatic energy
// (epsilon0/2) int (|grad phi|^2 + mu_sq phi^2) and the gravitational energy -int |grad phi_g|^2/(2
// alpha_g)) to 1e-5.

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

struct dark_plasma_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double alpha_g; // Gravitational coupling 4 pi G epsilon0 m^2/q^2.
  double mu_sq; // Inverse screening length squared (dark photon mass).
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_pos; // Positron mass.
  double charge_pos; // Positron charge.

  double n0; // Reference number density.
  double T; // Temperature.
  double Vx_drift; // Beam drift velocity (x-direction).

  double delta_n; // Applied perturbation amplitude.
  int mode_init; // Initial wave mode to perturb with noise.
  int mode_final; // Final wave mode to perturb with noise.

  // Derived physical quantities (using normalized code units).
  double vte; // Electron thermal velocity.
  double omega_pe; // Electron plasma frequency.
  double lambda_D; // Electron Debye length.
  double lambda_J; // Jeans length.
  double omega_J; // Jeans frequency.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double kx; // Perturbed wave number (x-direction).
  double vx_max; // Domain boundary (velocity space: vx-direction).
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

struct dark_plasma_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double alpha_g = 1.0e-3; // Gravitational coupling 4 pi G epsilon0 m^2/q^2.
  double mu_sq = 4.0e-2; // Inverse screening length squared (dark photon mass).
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_pos = 1.0; // Positron mass.
  double charge_pos = 1.0; // Positron charge.

  double n0 = 1.0; // Reference number density.
  double T = 1.0; // Temperature.
  double Vx_drift = 5.0; // Beam drift velocity (x-direction).

  double delta_n = 1.0e-4; // Applied perturbation amplitude.
  int mode_init = 1; // Initial wave mode to perturb with noise.
  int mode_final = 32; // Final wave mode to perturb with noise.

  // Derived physical quantities (using normalized code units).
  double vte = sqrt(T / mass_elc); // Electron thermal velocity.
  double omega_pe =
    sqrt((charge_elc * charge_elc) * n0 / (epsilon0 * mass_elc)); // Electron plasma frequency.
  double lambda_D = vte / omega_pe; // Electron Debye length.
  double lambda_J = lambda_D / sqrt(alpha_g); // Jeans length.
  double omega_J = vte / lambda_J; // Jeans frequency.

  // Simulation parameters.
  int Nx = 128; // Cell count (configuration space: x-direction).
  int Nvx = 64; // Cell count (velocity space: vx-direction).
  double kx =
    0.2 / lambda_J; // Perturbed wave number (x-direction); the fundamental mode of the box.
  double Lx = 2.0 * pi / kx; // Domain size (configuration space: x-direction).
  double vx_max = 32.0 * vte; // Domain boundary (velocity space: vx-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 10.0 / omega_J; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct dark_plasma_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .alpha_g = alpha_g,
    .mu_sq = mu_sq,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_pos = mass_pos,
    .charge_pos = charge_pos,
    .n0 = n0,
    .T = T,
    .Vx_drift = Vx_drift,
    .delta_n = delta_n,
    .mode_init = mode_init,
    .mode_final = mode_final,
    .vte = vte,
    .omega_pe = omega_pe,
    .lambda_D = lambda_D,
    .lambda_J = lambda_J,
    .omega_J = omega_J,
    .Nx = Nx,
    .Nvx = Nvx,
    .Lx = Lx,
    .kx = kx,
    .vx_max = vx_max,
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
evalElcDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct dark_plasma_ctx *app = ctx;
  double x = xn[0];

  double pi = app->pi;
  double n0 = app->n0;
  double delta_n = app->delta_n;
  double kx = app->kx;

  // Random-amplitude, random-phase noise in modes mode_init-mode_final. The
  // generator is re-seeded at every point so every point sees the same noise.
  srand(0);
  double perturb = 0.0;
  for (int i = app->mode_init; i <= app->mode_final; i++) {
    double amplitude = (double)rand() / RAND_MAX;
    double phase = 2.0 * pi * (double)rand() / RAND_MAX;
    perturb += delta_n * amplitude * cos(i * kx * x + phase);
  }

  // Set electron beam number density.
  fout[0] = 0.5 * (1.0 + perturb) * n0;
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct dark_plasma_ctx *app = ctx;

  // Set isotropic temperature.
  fout[0] = app->T;
}

void
evalVDriftLeftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct dark_plasma_ctx *app = ctx;

  // Set left-going beam drift velocity.
  fout[0] = -app->Vx_drift;
}

void
evalVDriftRightInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct dark_plasma_ctx *app = ctx;

  // Set right-going beam drift velocity.
  fout[0] = app->Vx_drift;
}

void
evalPosDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct dark_plasma_ctx *app = ctx;

  // Set positron beam number density.
  fout[0] = 0.5 * app->n0;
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

  struct dark_plasma_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons: two counter-streaming beams with density noise.
  struct gkyl_vlasov_kinetic_species elc = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 2,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalElcDensityInit,
        .ctx_density = &ctx,
        .temp = evalTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalVDriftRightInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
      },
    .projection[1] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalElcDensityInit,
        .ctx_density = &ctx,
        .temp = evalTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalVDriftLeftInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
      },

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Positrons: two unperturbed counter-streaming beams.
  struct gkyl_vlasov_kinetic_species pos = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 2,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalPosDensityInit,
        .ctx_density = &ctx,
        .temp = evalTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalVDriftRightInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
      },
    .projection[1] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalPosDensityInit,
        .ctx_density = &ctx,
        .temp = evalTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalVDriftLeftInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
      },

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Field: screened electrostatics and self-gravity.
  struct gkyl_vlasov_field field = {
    .field_id = GKYL_FIELD_PHI,
    .epsilon0 = ctx.epsilon0,
    .alpha_g = ctx.alpha_g,
    .mu_sq = ctx.mu_sq,

    .poisson_bcs = {.lo_type = {GKYL_POISSON_PERIODIC}, .up_type = {GKYL_POISSON_PERIODIC}},
  };

  // Vlasov-Poisson app.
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
          .name = "pos",
          .charge = ctx.charge_pos,
          .mass = ctx.mass_pos,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = pos,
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

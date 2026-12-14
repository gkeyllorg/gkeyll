// Weibel instability of two counter-streaming electron beams (non-relativistic Vlasov-Maxwell).
// 2x3v: the oblique mode at 45 degrees (k0 = 1) is seeded through a density perturbation with the
// electric field from Gauss's law in the ratio E_y/E_x of the growing eigenmode, as in the 2x2v
// driver, with a passive third velocity dimension; the driver runs the tensor p = 1 hybrid basis
// (p = 2 in velocity space). Ions are a neutralizing background.
// Weak LBO self-collisions act on the electrons.
// Linear growth rate of the field amplitude (collisionless theory): gamma = 0.1828 (measured 0.1692
// over t = 30-60 as half the slope of ln W_B, W_B the magnetic energy from the field-energy time
// series); W_B is still growing at t_end = 80 (the run ends before saturation).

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

struct weibel_2x3v_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double n0; // Reference number density.
  double uy_drift; // Drift velocity of the beams (y-direction).
  double T_elc; // Electron temperature.
  double nu; // Collision frequency (units of the plasma frequency).

  double theta; // Perturbation angle.
  double k0; // Perturbed wave number.
  double alpha; // Ratio E_y / E_x of the growing eigenmode (linear theory).
  double perturb_n; // Perturbation density.

  // Derived physical quantities (using normalized code units).
  double vte; // Electron thermal velocity.
  double omega_pe; // Electron plasma frequency.
  double kx; // Perturbed wave number (x-direction).
  double ky; // Perturbed wave number (y-direction).

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Ny; // Cell count (configuration space: y-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  int Nvy; // Cell count (velocity space: vy-direction).
  int Nvz; // Cell count (velocity space: vz-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double Ly; // Domain size (configuration space: y-direction).
  double vx_max; // Domain boundary (velocity space: vx-direction).
  double vy_max; // Domain boundary (velocity space: vy-direction).
  double vz_max; // Domain boundary (velocity space: vz-direction).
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

struct weibel_2x3v_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.

  double n0 = 1.0; // Reference number density.
  double uy_drift = 0.3; // Drift velocity of the beams (y-direction).
  double T_elc = 0.01; // Electron temperature.
  double nu = 1.0e-4; // Collision frequency (units of the plasma frequency).

  double theta = (45.0 / 180.0) * pi; // Perturbation angle.
  double k0 = 1.0; // Perturbed wave number.
  double alpha = 1.6202; // Ratio E_y / E_x of the growing eigenmode (linear theory).
  double perturb_n = 2.0e-6; // Perturbation density.

  // Derived physical quantities (using normalized code units).
  double vte = sqrt(T_elc / mass_elc); // Electron thermal velocity.
  double omega_pe =
    sqrt(n0 * charge_elc * charge_elc / (epsilon0 * mass_elc)); // Electron plasma frequency.
  double kx = k0 * cos(theta); // Perturbed wave number (x-direction).
  double ky = k0 * sin(theta); // Perturbed wave number (y-direction).

  // Simulation parameters.
  int Nx = 4; // Cell count (configuration space: x-direction).
  int Ny = 4; // Cell count (configuration space: y-direction).
  int Nvx = 12; // Cell count (velocity space: vx-direction).
  int Nvy = 12; // Cell count (velocity space: vy-direction).
  int Nvz = 4; // Cell count (velocity space: vz-direction).
  double Lx = 2.0 * pi / kx; // Domain size (configuration space: x-direction).
  double Ly = 2.0 * pi / ky; // Domain size (configuration space: y-direction).
  double vx_max = 1.0; // Domain boundary (velocity space: vx-direction).
  double vy_max = 1.0; // Domain boundary (velocity space: vy-direction).
  double vz_max = 1.0; // Domain boundary (velocity space: vz-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 80.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct weibel_2x3v_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .n0 = n0,
    .uy_drift = uy_drift,
    .T_elc = T_elc,
    .nu = nu,
    .theta = theta,
    .k0 = k0,
    .alpha = alpha,
    .perturb_n = perturb_n,
    .vte = vte,
    .omega_pe = omega_pe,
    .kx = kx,
    .ky = ky,
    .Nx = Nx,
    .Ny = Ny,
    .Nvx = Nvx,
    .Nvy = Nvy,
    .Nvz = Nvz,
    .Lx = Lx,
    .Ly = Ly,
    .vx_max = vx_max,
    .vy_max = vy_max,
    .vz_max = vz_max,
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
  struct weibel_2x3v_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double n0 = app->n0;
  double perturb_n = app->perturb_n;
  double kx = app->kx;
  double ky = app->ky;

  double n = 0.5 * (1.0 + perturb_n * cos((kx * x) + (ky * y))) * n0; // Beam number density.

  // Set beam number density.
  fout[0] = n;
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct weibel_2x3v_ctx *app = ctx;

  double T_elc = app->T_elc;

  // Set isotropic temperature.
  fout[0] = T_elc;
}

void
evalVDrift1Init(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct weibel_2x3v_ctx *app = ctx;

  double uy_drift = app->uy_drift;

  // Set drift velocity of the first beam.
  fout[0] = 0.0;
  fout[1] = uy_drift;
  fout[2] = 0.0;
}

void
evalVDrift2Init(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct weibel_2x3v_ctx *app = ctx;

  double uy_drift = app->uy_drift;

  // Set drift velocity of the second beam.
  fout[0] = 0.0;
  fout[1] = -uy_drift;
  fout[2] = 0.0;
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct weibel_2x3v_ctx *app = ctx;

  double nu = app->nu;
  double omega_pe = app->omega_pe;

  // Set collision frequency.
  fout[0] = nu * omega_pe;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct weibel_2x3v_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double alpha = app->alpha;
  double perturb_n = app->perturb_n;
  double kx = app->kx;
  double ky = app->ky;

  double Ex = -perturb_n * sin((kx * x) + (ky * y)) /
              (kx + (ky * alpha)); // Total electric field (x-direction).
  double Ey = alpha * Ex; // Total electric field (y-direction).
  double Ez = 0.0; // Total electric field (z-direction).

  double Bx = 0.0; // Total magnetic field (x-direction).
  double By = 0.0; // Total magnetic field (y-direction).
  double Bz = (kx * Ey) - (ky * Ex); // Total magnetic field (z-direction).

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

  struct weibel_2x3v_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);
  int NVY = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvy);
  int NVZ = APP_ARGS_CHOOSE(app_args.vcells[2], ctx.Nvz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons.
  struct gkyl_vlasov_kinetic_species elc = {
    .lower = {-ctx.vx_max, -ctx.vy_max, -ctx.vz_max},
    .upper = {ctx.vx_max, ctx.vy_max, ctx.vz_max},
    .cells = {NVX, NVY, NVZ},

    .num_init = 2,
    // Two counter-streaming Maxwellians.
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalDensityInit,
        .ctx_density = &ctx,
        .temp = evalTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalVDrift1Init,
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
        .V_drift = evalVDrift2Init,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
        .use_last_converged = true,
      },
    .collisions = {.collision_id = GKYL_LBO_COLLISIONS, .self_nu = evalNu, .self_nu_ctx = &ctx},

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

    .cdim = 2,
    .vdim = 3,
    .lower = {0.0, 0.0},
    .upper = {ctx.Lx, ctx.Ly},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = GKYL_BASIS_MODAL_TENSOR,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
          },
      },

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

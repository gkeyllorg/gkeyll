// Electrostatic shock with the Vlasov-Maxwell system of equations.
// Half domain: a plasma flowing toward a reflecting wall at x = 0 piles up against its own
// reflection and launches a shock back upstream. The inflow boundary at x = Lx holds the upstream
// Maxwellians fixed (reservoir). Ions slower than the shock potential are reflected ahead of it.
// Weak LBO self-collisions act on both species.
// Figures of merit at t_end from frame 1 (serendipity p2; units lambda_D, n0, the upstream Te and
// c_s = sqrt(Te/mi)): the shock front, located at the maximum of E_x away from the inflow
// boundary, sits at x_f = 54 lambda_D; the mean ion density between the wall and x_f/2 is 2.46
// n0; the potential drop across the front, phi(x_f - 10) - phi(x_f + 10) with phi = -int E_x dx,
// is e*dphi/Te = 1.53; the ions moving away from the wall (v > 0) average 0.29 n0 over x_f + 10 <=
// x <= x_f + 50, at a mean velocity of 2.8 c_s.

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

struct es_shock_ctx {
  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.

  double n0; // Reference number density.
  double Te_over_Ti; // Electron temperature / ion temperature.
  double mach_num; // Mach number of the inflow (relative to the ion sound speed).

  // Derived physical quantities (using normalized code units).
  double Te; // Electron temperature.
  double Ti; // Ion temperature.

  double vte; // Electron thermal velocity.
  double vti; // Ion thermal velocity.
  double cs; // Ion sound speed.
  double Vx_drift; // Drift velocity of the inflow (x-direction).

  double lambda_D; // Electron Debye length.
  double omega_pe; // Electron plasma frequency.

  double nu_ee; // Electron-electron collision frequency.
  double nu_ii; // Ion-ion collision frequency.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx_elc; // Cell count (electron velocity space: vx-direction).
  int Nvx_ion; // Cell count (ion velocity space: vx-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max_elc; // Domain boundary (electron velocity space: vx-direction).
  double vx_max_ion; // Domain boundary (ion velocity space: vx-direction).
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

struct es_shock_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0 / 25.0; // Permeability of free space (speed of light = 5 vte).
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_ion = 100.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.

  double n0 = 1.0; // Reference number density.
  double Te_over_Ti = 4.0; // Electron temperature / ion temperature.
  double mach_num = 2.0; // Mach number of the inflow (relative to the ion sound speed).

  // Derived physical quantities (using normalized code units).
  double Te = 1.0 * charge_ion; // Electron temperature.
  double Ti = Te / Te_over_Ti; // Ion temperature.

  double vte = sqrt(Te / mass_elc); // Electron thermal velocity.
  double vti = sqrt(Ti / mass_ion); // Ion thermal velocity.
  double cs = sqrt(Te / mass_ion); // Ion sound speed.
  double Vx_drift = -mach_num * cs; // Drift velocity of the inflow (x-direction).

  double lambda_D = sqrt(epsilon0 * Te / (n0 * charge_ion * charge_ion)); // Electron Debye length.
  double omega_pe =
    sqrt(n0 * charge_ion * charge_ion / (epsilon0 * mass_elc)); // Electron plasma frequency.

  double nu_ee = 0.002 * omega_pe; // Electron-electron collision frequency.
  double nu_ii =
    nu_ee * sqrt(mass_elc / mass_ion) * pow(Ti / Te, 1.5); // Ion-ion collision frequency.

  // Simulation parameters.
  int Nx = 96; // Cell count (configuration space: x-direction).
  int Nvx_elc = 16; // Cell count (electron velocity space: vx-direction).
  int Nvx_ion = 32; // Cell count (ion velocity space: vx-direction).
  double Lx = 192.0 * lambda_D; // Domain size (configuration space: x-direction).
  double vx_max_elc = 6.0 * vte; // Domain boundary (electron velocity space: vx-direction).
  double vx_max_ion = 6.0 * cs; // Domain boundary (ion velocity space: vx-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 600.0 / omega_pe; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct es_shock_ctx ctx = {
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .n0 = n0,
    .Te_over_Ti = Te_over_Ti,
    .mach_num = mach_num,
    .Te = Te,
    .Ti = Ti,
    .vte = vte,
    .vti = vti,
    .cs = cs,
    .Vx_drift = Vx_drift,
    .lambda_D = lambda_D,
    .omega_pe = omega_pe,
    .nu_ee = nu_ee,
    .nu_ii = nu_ii,
    .Nx = Nx,
    .Nvx_elc = Nvx_elc,
    .Nvx_ion = Nvx_ion,
    .Lx = Lx,
    .vx_max_elc = vx_max_elc,
    .vx_max_ion = vx_max_ion,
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
  struct es_shock_ctx *app = ctx;

  double n0 = app->n0;

  // Set electron total number density.
  fout[0] = n0;
}

void
evalElcTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct es_shock_ctx *app = ctx;

  double Te = app->Te;

  // Set electron isotropic temperature.
  fout[0] = Te;
}

void
evalElcVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct es_shock_ctx *app = ctx;

  double Vx_drift = app->Vx_drift;

  // Set electron drift velocity.
  fout[0] = Vx_drift;
}

void
evalElcNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct es_shock_ctx *app = ctx;

  double nu_ee = app->nu_ee;

  // Set electron collision frequency.
  fout[0] = nu_ee;
}

void
evalIonDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct es_shock_ctx *app = ctx;

  double n0 = app->n0;

  // Set ion total number density.
  fout[0] = n0;
}

void
evalIonTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct es_shock_ctx *app = ctx;

  double Ti = app->Ti;

  // Set ion isotropic temperature.
  fout[0] = Ti;
}

void
evalIonVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct es_shock_ctx *app = ctx;

  double Vx_drift = app->Vx_drift;

  // Set ion drift velocity.
  fout[0] = Vx_drift;
}

void
evalIonNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct es_shock_ctx *app = ctx;

  double nu_ii = app->nu_ii;

  // Set ion collision frequency.
  fout[0] = nu_ii;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double Ex = 0.0; // Total electric field (x-direction).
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

  struct es_shock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX_ELC = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx_elc);
  int NVX_ION = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx_ion);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Elcs.
  struct gkyl_vlasov_kinetic_species elc = {
    .lower = {-ctx.vx_max_elc},
    .upper = {ctx.vx_max_elc},
    .cells = {NVX_ELC},

    .num_init = 1,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalElcDensityInit,
        .ctx_density = &ctx,
        .temp = evalElcTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalElcVDriftInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
      },
    .collisions = {.collision_id = GKYL_LBO_COLLISIONS, .self_nu = evalElcNu, .self_nu_ctx = &ctx},

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Ions.
  struct gkyl_vlasov_kinetic_species ion = {
    .lower = {-ctx.vx_max_ion},
    .upper = {ctx.vx_max_ion},
    .cells = {NVX_ION},

    .num_init = 1,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalIonDensityInit,
        .ctx_density = &ctx,
        .temp = evalIonTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalIonVDriftInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
      },
    .collisions = {.collision_id = GKYL_LBO_COLLISIONS, .self_nu = evalIonNu, .self_nu_ctx = &ctx},

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},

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

    .bcx = {.lower = {.type = GKYL_FIELD_SYM_WALL}, .upper = {.type = GKYL_FIELD_COPY}},
  };

  // Vlasov-Maxwell app.
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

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

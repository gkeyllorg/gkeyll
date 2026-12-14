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

struct hartmann_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double n0; // Reference number density.
  double coll_fac; // Collision factor.

  double beta; // Plasma beta.
  double grav; // Gravitational acceleration.

  // Derived physical quantities (using normalized code units).
  double light_speed; // Speed of light.
  double vAe; // Electron Alfven velocity.
  double B0; // Reference magnetic field strength.
  double omega_pi; // Ion plasma frequency.
  double di; // Ion skin depth.

  double T_elc; // Electron temperature.
  double T_ion; // Ion temperature.

  double rho_elc; // Electron mass density.
  double rho_ion; // Ion mass density.

  double E_elc; // Electron total energy density.
  double E_ion; // Ion total energy density.

  double tau; // Collision time.
  double lambda; // Collision wavelength.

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

struct hartmann_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_ion = 1.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.
  double mass_elc = 1.0 / sqrt(1836.153); // Electron mass.
  double charge_elc = -1.0; // Electron charge.

  double n0 = 1.0; // Reference number density.
  double coll_fac = 1e5; // Collision factor.

  double beta = 0.1; // Plasma beta.
  double grav = 0.01; // Gravitational acceleration.

  // Derived physical quantities (using normalized code units).
  double light_speed = 1.0 / sqrt(epsilon0 * mu0); // Speed of light.
  double vAe = light_speed; // Electron Alfven velocity.
  double B0 = vAe * sqrt(mu0 * n0 * mass_elc); // Reference magnetic field strength.
  double omega_pi =
    sqrt(charge_ion * charge_ion * n0 / (epsilon0 * mass_ion)); // Ion plasma frequency.
  double di = light_speed / omega_pi; // Ion skin depth.

  double T_elc = beta * (B0 * B0) / (2.0 * n0 * mu0); // Electron temperature.
  double T_ion = beta * (B0 * B0) / (2.0 * n0 * mu0); // Ion temperature.

  double rho_elc = n0 * mass_elc; // Electron mass density.
  double rho_ion = n0 * mass_ion; // Ion mass density.

  double E_elc = n0 * T_elc / (gas_gamma - 1.0); // Electron total energy density.
  double E_ion = n0 * T_ion / (gas_gamma - 1.0); // Ion total energy density.

  double tau = coll_fac * 6.0 * sqrt(2.0 * pi * mass_elc * T_elc * pi * T_elc * pi * T_elc) *
               epsilon0 * epsilon0 /
               (charge_ion * charge_ion * charge_ion * charge_ion * n0); // Collision time.
  double lambda =
    1.0 / mu0 * (mass_elc / (charge_ion * charge_ion * n0 * tau)); // Collision wavelength.

  // Simulation parameters.
  int Nx = 256; // Cell count (x-direction).
  double Lx = 256.0 * di; // Domain size (x-direction).
  double cfl_frac = 0.001; // CFL coefficient.

  double t_end = 1.0 * tau; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct hartmann_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .n0 = n0,
    .coll_fac = coll_fac,
    .beta = beta,
    .grav = grav,
    .light_speed = light_speed,
    .vAe = vAe,
    .B0 = B0,
    .omega_pi = omega_pi,
    .di = di,
    .T_elc = T_elc,
    .T_ion = T_ion,
    .rho_elc = rho_elc,
    .rho_ion = rho_ion,
    .E_elc = E_elc,
    .E_ion = E_ion,
    .tau = tau,
    .lambda = lambda,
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
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hartmann_ctx *app = ctx;

  double rho_elc = app->rho_elc;
  double E_elc = app->E_elc;

  double rhoe = rho_elc; // Electron mass density.
  double mome_x = 0.0; // Electron momentum density (x-direction).
  double mome_y = 0.0; // Electron momentum density (y-direction).
  double mome_z = 0.0; // Electron momentum density (z-direction).
  double Ee_tot = E_elc; // Electron total energy density.

  // Set electron mass density.
  fout[0] = rhoe;
  // Set electron momentum density.
  fout[1] = mome_x;
  fout[2] = mome_y;
  fout[3] = mome_z;
  // Set electron total energy density.
  fout[4] = Ee_tot;
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hartmann_ctx *app = ctx;

  double rho_ion = app->rho_ion;
  double E_ion = app->E_ion;

  double rhoi = rho_ion; // Ion mass density.
  double momi_x = 0.0; // Ion momentum density (x-direction).
  double momi_y = 0.0; // Ion momentum density (y-direction).
  double momi_z = 0.0; // Ion momentum density (z-direction).
  double Ei_tot = E_ion; // Ion total energy density.

  // Set ion mass density.
  fout[0] = rhoi;
  // Set ion momentum density.
  fout[1] = momi_x;
  fout[2] = momi_y;
  fout[3] = momi_z;
  // Set ion total energy density.
  fout[4] = Ei_tot;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hartmann_ctx *app = ctx;

  double B0 = app->B0;

  double Ex = 0.0; // Total electric field (x-direction).
  double Ey = 0.0; // Total electric field (y-direction).
  double Ez = 0.0; // Total electric field (z-direction).

  double Bx = B0; // Total magnetic field (x-direction).
  double By = 0.0; // Total magnetic field (y-direction).
  double Bz = 0.0; // Total magnetic field (z-direction).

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

void
evalAppAccel(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hartmann_ctx *app = ctx;

  double grav = app->grav;

  double accel_x = 0.0; // Applied acceleration (x-direction).
  double accel_y = grav; // Applied acceleration (y-direction).
  double accel_z = 0.0; // Applied acceleration (z-direction).

  // Set applied acceleration.
  fout[0] = accel_x;
  fout[1] = accel_y;
  fout[2] = accel_z;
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

  struct hartmann_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Electron/ion equations.
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_new(ctx.gas_gamma, app_args.use_gpu);
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_euler_new(ctx.gas_gamma, app_args.use_gpu);

  struct gkyl_moment_species elc = {
    .name = "elc",
    .charge = ctx.charge_elc,
    .mass = ctx.mass_elc,
    .equation = elc_euler,

    .init = evalElcInit,
    .ctx = &ctx,

    .app_accel = evalAppAccel,
    .app_accel_ctx = &ctx,

    .type_brag = GKYL_BRAG_MAG_FULL,

    .bcx = {.lower = {.type = GKYL_SPECIES_NO_SLIP}, .upper = {.type = GKYL_SPECIES_NO_SLIP}},
  };

  struct gkyl_moment_species ion = {
    .name = "ion",
    .charge = ctx.charge_ion,
    .mass = ctx.mass_ion,
    .equation = ion_euler,

    .init = evalIonInit,
    .ctx = &ctx,

    .app_accel = evalAppAccel,
    .app_accel_ctx = &ctx,

    .type_brag = GKYL_BRAG_MAG_FULL,

    .bcx = {.lower = {.type = GKYL_SPECIES_NO_SLIP}, .upper = {.type = GKYL_SPECIES_NO_SLIP}},
  };

  // Field.
  struct gkyl_moment_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .is_static = true,
    .init = evalFieldInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_FIELD_PEC_WALL}, .upper = {.type = GKYL_FIELD_PEC_WALL}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},
    .cfl_frac = ctx.cfl_frac,

    .has_braginskii = true,
    .coll_fac = ctx.coll_fac,

    .num_species = 2,
    .species = {elc, ion},

    .field = field,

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
  gkyl_wv_eqn_release(elc_euler);
  gkyl_wv_eqn_release(ion_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

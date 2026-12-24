// Friction between electron and ion Euler fluids (1x, uniform, periodic) with a static field
// (E = B = 0): the collisions of the source solve (has_collision, nu_base), which also equilibrate
// the temperatures. The electrons (m_i/m_e = 200) and the ions have the density 1 and p/rho = 1
// (T_e = 1/200, T_i = 1), and the velocities +/- 0.1 along x. The momentum exchange
// -K (u_e - u_i), K = nu_base rho_e rho_i = nu_ei rho_e (nu_ei = 0.15, the rate of the electrons
// on the ions), damps the relative velocity at nu_ei (1 + rho_e/rho_i) = 0.15075.
//
// Figures of merit at t = 5 (128 cells, 1057 steps, nu_ei dt = 7e-4): the relative velocity falls
// from 0.2 to 0.0941197, within 1e-8 of exp(-0.15075 t), the total momentum and energy (the
// integrated moments) are kept to round-off (below 1e-13), and the densities do not change. The
// temperatures relax from T_e = 0.005 and T_i = 1 to 0.012421 and 0.992630: T_i - T_e decays at
// 0.002995, against 4 K/(n (m_e + m_i)) = 0.002985 of the equilibration alone (the rest is the
// frictional heating of the electrons).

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

struct friction_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double n_elc; // Electron number density.
  double n_ion; // Ion number density.

  double u_elc; // Electron velocity (x-direction).
  double u_ion; // Ion velocity (x-direction).

  double nu_ei; // Electron-ion collision frequency (that of the momentum of the electrons).

  // Derived physical quantities (using normalized code units).
  double rho_elc; // Electron mass density.
  double rho_ion; // Ion mass density.

  double mom_elc; // Electron momentum (x-direction).
  double mom_ion; // Ion momentum (x-direction).

  double E_elc; // Electron total energy.
  double E_ion; // Ion total energy;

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

struct friction_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_ion = 1.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.
  double mass_elc = 1.0 / 200.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.

  double n_elc = 1.0; // Electron number density.
  double n_ion = 1.0; // Ion number density.

  double u_elc = 0.1; // Electron velocity (x-direction).
  double u_ion = -0.1; // Ion velocity (x-direction).

  double nu_ei = 0.15; // Electron-ion collision frequency (that of the momentum of the electrons).

  // Derived physical quantities (using normalized code units).
  double rho_elc = n_elc * mass_elc; // Electron mass density.
  double rho_ion = n_ion * mass_ion; // Ion mass density;

  double mom_elc = (n_elc * mass_elc) * u_elc; // Electron momentum (x-direction).
  double mom_ion = (n_ion * mass_ion) * u_ion; // Ion momenutm (x-direction).

  double E_elc = ((n_elc * mass_elc) / (gas_gamma - 1.0)) +
                 (0.5 * (n_elc * mass_elc) * (u_elc * u_elc)); // Electron total energy density.
  double E_ion = ((n_ion * mass_ion) / (gas_gamma - 1.0)) +
                 (0.5 * (n_ion * mass_ion) * (u_ion * u_ion)); // Ion total energy density.

  // Simulation parameters.
  int Nx = 128; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 5.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct friction_ctx ctx = {
    .gas_gamma = gas_gamma,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .n_elc = n_elc,
    .n_ion = n_ion,
    .u_elc = u_elc,
    .u_ion = u_ion,
    .nu_ei = nu_ei,
    .rho_elc = rho_elc,
    .rho_ion = rho_ion,
    .mom_elc = mom_elc,
    .mom_ion = mom_ion,
    .E_elc = E_elc,
    .E_ion = E_ion,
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
  double x = xn[0];
  struct friction_ctx *app = ctx;

  double rho_elc = app->rho_elc;
  double mom_elc = app->mom_elc;
  double E_elc = app->E_elc;

  // Set electron mass density.
  fout[0] = rho_elc;
  // Set electron momentum density.
  fout[1] = mom_elc;
  fout[2] = 0.0;
  fout[3] = 0.0;
  // Set electron total energy density.
  fout[4] = E_elc;
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct friction_ctx *app = ctx;

  double rho_ion = app->rho_ion;
  double mom_ion = app->mom_ion;
  double E_ion = app->E_ion;

  // Set ion mass density.
  fout[0] = rho_ion;
  // Set ion momentum density.
  fout[1] = mom_ion;
  fout[2] = 0.0;
  fout[3] = 0.0;
  // Set ion total energy density.
  fout[4] = E_ion;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // Set electric field.
  fout[0] = 0.0, fout[1] = 0.0;
  fout[2] = 0.0;
  // Set magnetic field.
  fout[3] = 0.0, fout[4] = 0.0;
  fout[5] = 0.0;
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

  struct friction_ctx ctx = create_ctx(); // Context for initialization functions.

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
  };

  struct gkyl_moment_species ion = {
    .name = "ion",
    .charge = ctx.charge_ion,
    .mass = ctx.mass_ion,
    .equation = ion_euler,

    .init = evalIonInit,
    .ctx = &ctx,
  };

  // Field.
  struct gkyl_moment_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .mag_error_speed_fact = 1.0,

    .is_static = true,
    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {-0.5 * ctx.Lx},
    .upper = {0.5 * ctx.Lx},
    .cells = {NX},

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},
    .cfl_frac = ctx.cfl_frac,

    .num_species = 2,
    .species = {elc, ion},

    .field = field,

    // K = nu_base rho_e rho_i = nu_ei rho_e.
    .has_collision = true,
    .nu_base = {{0.0, ctx.nu_ei / ctx.rho_ion}, {ctx.nu_ei / ctx.rho_ion, 0.0}},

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

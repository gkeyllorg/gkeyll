// MHD limit of the Brio-Wu shock tube (M. Brio and C. C. Wu (1988), J. Comput. Phys. 75, 400) with
// the 5-moment equations of ions and electrons and Maxwell's equations, with the finite-volume
// solver: the states of moments/creg/rt_mhd_brio_wu.c, gas_gamma = 2, total mass density 1 (left)
// and 0.125 (right), total pressure 1 and 0.1, B = (0.75, 1, 0) and (0.75, -1, 0), at rest, the
// jump at x = 0.5, with the mass density and the pressure divided between ions and electrons of the
// same number density and pressure (m_i / m_e = 1836.2). mu_0 = 1 and epsilon_0 = 1e-4: the speed
// of light is 100, 80 times the Alfven speed of the left state, and q_i / m_i = 1000 puts the ion
// skin depth of the left state at 1e-3 of the interval [0, 1]. As q_i / m_i grows the solution
// tends to that of ideal MHD, rt_mhd_brio_wu.c. (The two-fluid shock tube with the ion skin depth
// as wide as the interval, which resolves the dispersive waves of the two fluids, is
// moments/creg/rt_5m_riem.c.) HLLC fluxes, [0, 1] with 4000 cells and copy edges, to t = 0.1,
// cfl_frac 0.95.
//
// Figures of merit (42106 steps): L1 differences of the cell averages from those of
// moments/creg/rt_mhd_brio_wu.c at 10000 cells (-x 10000) averaged onto these cells, over the L1
// norms of the latter: total mass density 1.6e-2, total pressure 3.3e-2, B_y 3.5e-2, mass-weighted
// u_x 1.6e-1 and u_y 2.2e-1. The electron and ion number densities differ by at most 0.18 of the
// ion density, and by 1.6e-3 on average. DG counterpart:
// vlasov/creg/rt_dg_5m_brio_wu_mhd_limit_1x.c. Lua twin:
// moments/luareg/rt_5m_brio_wu_mhd_limit.lua.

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

struct brio_wu_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_ion; // Proton mass.
  double charge_ion; // Proton charge.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double rhol; // Left total mass density.
  double rhor; // Right total mass density.
  double pl; // Left electron/ion pressure.
  double pr; // Right electron/ion pressure.

  double Bx; // Total magnetic field (x-direction).
  double Byl; // Left total magnetic field (y-direction).
  double Byr; // Right total magnetic field (y-direction).

  bool has_collision; // Whether to include collisions.
  double nu_base_ei; // Base electron-ion collision frequency.

  // Derived physical quantities (using normalized code units).
  double rhol_ion; // Left ion mass density.
  double rhor_ion; // Right ion mass density.
  double rhol_elc; // Left electron mass density.
  double rhor_elc; // Right electron mass density.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct brio_wu_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 2.0; // Adiabatic index.
  double epsilon0 = 1.0e-4; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_ion = 1.0; // Proton mass.
  double charge_ion = 1000.0; // Proton charge.
  double mass_elc = 1.0 / 1836.2; // Electron mass.
  double charge_elc = -charge_ion; // Electron charge.

  double rhol = 1.0; // Left total mass density.
  double rhor = 0.125; // Right total mass density.
  double pl = 0.5; // Left electron/ion pressure.
  double pr = 0.05; // Right electron/ion pressure.

  double Bx = 0.75; // Total magnetic field (x-direction).
  double Byl = 1.0; // Left total magnetic field (y-direction).
  double Byr = -1.0; // Right total magnetic field (y-direction).

  bool has_collision = false; // Whether to include collisions.
  double nu_base_ei = 0.5; // Base electron-ion collision frequency.

  // Derived physical quantities (using normalized code units).
  double rhol_ion = rhol * mass_ion / (mass_ion + mass_elc); // Left ion mass density.
  double rhor_ion = rhor * mass_ion / (mass_ion + mass_elc); // Right ion mass density.
  double rhol_elc = rhol * mass_elc / (mass_ion + mass_elc); // Left electron mass density.
  double rhor_elc = rhor * mass_elc / (mass_ion + mass_elc); // Right electron mass density.

  // Simulation parameters.
  int Nx = 4000; // Cell count (x-direction).
  double cfl_frac = 0.95; // CFL coefficient.

  double t_end = 0.1; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct brio_wu_ctx ctx = {
    .gas_gamma = gas_gamma,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .rhol = rhol,
    .rhor = rhor,
    .pl = pl,
    .pr = pr,
    .Bx = Bx,
    .Byl = Byl,
    .Byr = Byr,
    .has_collision = has_collision,
    .nu_base_ei = nu_base_ei,
    .rhol_ion = rhol_ion,
    .rhor_ion = rhor_ion,
    .rhol_elc = rhol_elc,
    .rhor_elc = rhor_elc,
    .Nx = Nx,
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
  struct brio_wu_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;

  double rhol_elc = app->rhol_elc;
  double rhor_elc = app->rhor_elc;

  double pl = app->pl;
  double pr = app->pr;

  double rho = 0.0;
  double p = 0.0;

  if (x < 0.5) {
    rho = rhol_elc; // Electron mass density (left).
    p = pl; // Electron pressure (left).
  } else {
    rho = rhor_elc; // Electron mass density (right).
    p = pr; // Electron pressure (right).
  }

  double rhoe = rho; // Electron mass density.
  double mome_x = 0.0; // Electron momentum density (x-direction).
  double mome_y = 0.0; // Electron momentum density (y-direction).
  double mome_z = 0.0; // Electron momentum density (z-direction).
  double Ee_tot = p / (gas_gamma - 1.0); // Electron total energy density.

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
  double x = xn[0];
  struct brio_wu_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;

  double rhol_ion = app->rhol_ion;
  double rhor_ion = app->rhor_ion;

  double pl = app->pl;
  double pr = app->pr;

  double rho = 0.0;
  double p = 0.0;

  if (x < 0.5) {
    rho = rhol_ion; // Ion mass density (left).
    p = pl; // Ion pressure (left).
  } else {
    rho = rhor_ion; // Ion mass density (right).
    p = pr; // Ion pressure (right).
  }

  double rhoi = rho; // Ion mass density.
  double momi_x = 0.0; // Ion momentum density (x-direction).
  double momi_y = 0.0; // Ion momentum density (y-direction).
  double momi_z = 0.0; // Ion momentum density (z-direction).
  double Ei_tot = p / (gas_gamma - 1.0); // Ion total energy density.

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
  double x = xn[0];
  struct brio_wu_ctx *app = ctx;

  double Bx = app->Bx; // Total magnetic field (x-direction).
  double Byl = app->Byl;
  double Byr = app->Byr;

  double Ex = 0.0; // Total electric field (x-direction).
  double Ey = 0.0; // Total electric field (y-direction).
  double Ez = 0.0; // Total electric field (z-direction).

  double By = 0.0;
  double Bz = 0.0; // Total magnetic field (z-direction).

  if (x < 0.5) {
    By = Byl; // Total magnetic field (y-direction, left).
  } else {
    By = Byr; // Total magnetic field (y-direction, right).
  }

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

  struct brio_wu_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Electron/ion equations.
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_moment_species elc = {
    .name = "elc",
    .charge = ctx.charge_elc,
    .mass = ctx.mass_elc,
    .equation = elc_euler,

    .init = evalElcInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  struct gkyl_moment_species ion = {
    .name = "ion",
    .charge = ctx.charge_ion,
    .mass = ctx.mass_ion,
    .equation = ion_euler,

    .init = evalIonInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Field.
  struct gkyl_moment_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_FIELD_COPY}, .upper = {.type = GKYL_FIELD_COPY}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {0.0},
    .upper = {1.0},
    .cells = {NX},
    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .cfl_frac = ctx.cfl_frac,

    .num_species = 2,
    .species = {elc, ion},

    .has_collision = ctx.has_collision,
    .nu_base = {{0.0, ctx.nu_base_ei}, {ctx.nu_base_ei, 0.0}},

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

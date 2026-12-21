// MHD limit of the Brio-Wu shock tube (M. Brio and C. C. Wu (1988), J. Comput. Phys. 75, 400) with
// the 5-moment equations of ions and electrons and Maxwell's equations, with two DG 5-moment
// (Euler) fluids and the Maxwell field of the Vlasov app (1x, serendipity p1): the states of
// moments/creg/rt_mhd_brio_wu.c, gas_gamma = 2, total mass density 1 (left) and 0.125 (right),
// total pressure 1 and 0.1, B = (0.75, 1, 0) and (0.75, -1, 0), at rest, the jump at x = 0.5, with
// the mass density and the pressure divided between ions and electrons of the same number density
// and pressure (m_i / m_e = 1836.2). mu_0 = 1 and epsilon_0 = 1e-4: the speed of light is 100, 80
// times the Alfven speed of the left state, and q_i / m_i = 1000 puts the ion skin depth of the
// left state at 1e-3 of the interval [0, 1]. As q_i / m_i grows the solution tends to that of ideal
// MHD, rt_mhd_brio_wu.c. (The two-fluid shock tube with the ion skin depth as wide as the interval,
// which resolves the dispersive waves of the two fluids, is vlasov/creg/rt_dg_5m_riem_1x.c.) The
// fluid-field coupling is the staggered operator split with the implicit fluid-Maxwell source step;
// the fluids use the HLLC flux with the vertex positivity limiter, and the field the central flux
// plus a quarter of the upwind penalty of its Riemann solver (upwind_tau = 0.25), with no slope
// limiter. [0, 1] with 1000 cells and copy edges, to t = 0.1, cfl_frac 0.9.
//
// Figures of merit (33334 steps): L1 differences of the cell averages from those of
// moments/creg/rt_mhd_brio_wu.c at 10000 cells (-x 10000) averaged onto these cells, over the L1
// norms of the latter: total mass density 1.5e-2, total pressure 2.8e-2, B_y 3.0e-2, mass-weighted
// u_x 1.3e-1 and u_y 1.8e-1. The electron and ion number densities differ by at most 0.097 of the
// ion density, and by 4.6e-4 on average. The finite-volume counterpart
// moments/creg/rt_5m_brio_wu_mhd_limit.c (4000 cells) is at 1.6e-2, 3.3e-2, 3.5e-2, 1.6e-1 and
// 2.2e-1 from the same reference. Lua twin: vlasov/luareg/rt_dg_5m_brio_wu_mhd_limit_1x_ser_p1.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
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

  // Derived physical quantities (using normalized code units).
  double rhol_ion; // Left ion mass density.
  double rhor_ion; // Right ion mass density.
  double rhol_elc; // Left electron mass density.
  double rhor_elc; // Right electron mass density.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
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

  // Derived physical quantities (using normalized code units).
  double rhol_ion = rhol * mass_ion / (mass_ion + mass_elc); // Left ion mass density.
  double rhor_ion = rhor * mass_ion / (mass_ion + mass_elc); // Right ion mass density.
  double rhol_elc = rhol * mass_elc / (mass_ion + mass_elc); // Left electron mass density.
  double rhor_elc = rhor * mass_elc / (mass_ion + mass_elc); // Right electron mass density.

  // Simulation parameters.
  int Nx = 1000; // Cell count (configuration space: x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.1; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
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
    .rhol_ion = rhol_ion,
    .rhor_ion = rhor_ion,
    .rhol_elc = rhol_elc,
    .rhor_elc = rhor_elc,
    .Nx = Nx,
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
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct brio_wu_ctx *app = ctx;
  double x = xn[0];

  double gas_gamma = app->gas_gamma;
  double rhol = app->rhol_elc;
  double rhor = app->rhor_elc;
  double pl = app->pl;
  double pr = app->pr;

  double rho = 0.0;
  double p = 0.0;

  if (x < 0.5) {
    rho = rhol; // Mass density (left).
    p = pl; // Pressure (left).
  } else {
    rho = rhor; // Mass density (right).
    p = pr; // Pressure (right).
  }

  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p / (gas_gamma - 1.0);
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct brio_wu_ctx *app = ctx;
  double x = xn[0];

  double gas_gamma = app->gas_gamma;
  double rhol = app->rhol_ion;
  double rhor = app->rhor_ion;
  double pl = app->pl;
  double pr = app->pr;

  double rho = 0.0;
  double p = 0.0;

  if (x < 0.5) {
    rho = rhol; // Mass density (left).
    p = pl; // Pressure (left).
  } else {
    rho = rhor; // Mass density (right).
    p = pr; // Pressure (right).
  }

  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p / (gas_gamma - 1.0);
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct brio_wu_ctx *app = ctx;
  double x = xn[0];

  double Bx = app->Bx;
  double Byl = app->Byl;
  double Byr = app->Byr;

  double By = 0.0;

  if (x < 0.5) {
    By = Byl; // Total magnetic field (y-direction, left).
  } else {
    By = Byr; // Total magnetic field (y-direction, right).
  }

  // Set electric field.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  // Set magnetic field.
  fout[3] = Bx;
  fout[4] = By;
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

  struct brio_wu_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .upwind_tau = 0.25,

    .init = evalFieldInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_FIELD_COPY}, .upper = {.type = GKYL_FIELD_COPY}},
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electron/ion equations (HLLC fluxes).
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_euler_inp euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_inew(&euler_inp);
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_euler_inew(&euler_inp);

  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_euler,
    .init = evalElcInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  struct gkyl_vlasov_fluid_species ion = {
    .equation = ion_euler,
    .init = evalIonInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {0.0},
    .upper = {1.0},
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
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .fluid = elc,
        },
        {
          .name = "ion",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_ion,
          .mass = ctx.mass_ion,
          .fluid = ion,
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
  gkyl_wv_eqn_release(elc_euler);
  gkyl_wv_eqn_release(ion_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

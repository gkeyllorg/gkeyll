// MHD limit of a special relativistic two-fluid Riemann problem with two DG SR Euler fluids and the
// Maxwell field of the Vlasov app (1x, serendipity p1; c = 1), the counterpart of
// rt_dg_5m_riem_mhd_limit_1x.c: the relativistic Brio-Wu shock tube, test 1 of D. Balsara (2001),
// "Total variation diminishing scheme for relativistic magnetohydrodynamics", Astrophys. J. Suppl.
// 132, 83, with the gas divided between ions and electrons. Ideal gases with gas_gamma = 2 at rest,
// the total rest-frame mass density 1 (left) and 0.125 (right) in ions and electrons of the same
// number density (m_i / m_e = 1836.2), the pressure 0.5 (left) and 0.05 (right) of each species, B
// = (0.5, 1, 0) (left) and (0.5, -1, 0) (right), no electric field, the jump at x = 0.5. q_i / m_i
// = 1000: the plasma frequency of the left state, omega_p^2 = sum_s q_s^2 n^2 / (epsilon_0 (rho_s +
// 2 p_s)), is 1.22e3 (skin depth 8.2e-4). As q_i / m_i grows the solution tends to that of SR MHD
// with the total density and pressure, vlasov/creg/rt_dg_sr_mhd_riem_1x.c (finite volume:
// moments/creg/rt_sr_mhd_brio_wu.c, the same states on 1024 cells). The fluid-field coupling is the
// staggered operator split with the implicit fluid-Maxwell source step; the fluids use the HLLC
// flux with the vertex positivity limiter, and the field the central flux plus a quarter of the
// upwind penalty of its Riemann solver (upwind_tau = 0.25), with no slope limiter. [0, 1] with 1024
// cells and copy edges, to t = 0.4, cfl_frac 0.9.
//
// Figures of merit (1366 steps): L1 differences of the cell averages of the one-fluid state (D,
// S_x, S_y, tau and B_y; D and tau the sums of the species, S with the momentum E x B and tau with
// the energy of the field) from those of rt_dg_sr_mhd_riem_1x.c, over the mean magnitudes of the
// latter: 1.5e-2, 4.6e-2, 1.2e-1, 3.6e-2, 2.3e-2 (from those of moments/creg/rt_sr_mhd_brio_wu.c:
// 1.5e-2, 4.6e-2, 1.2e-1, 3.6e-2, 2.2e-2). The electron and ion number densities differ by at most
// 0.55 of the ion density, and by 1.4e-2 on average. Lua twin:
// vlasov/luareg/rt_dg_sr_5m_riem_mhd_limit_1x_ser_p1.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct riem_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double rhol; // Left total rest-frame mass density.
  double rhor; // Right total rest-frame mass density.
  double pl; // Left electron/ion pressure.
  double pr; // Right electron/ion pressure.

  double Bx; // Magnetic field (x-direction).
  double Byl; // Left magnetic field (y-direction).
  double Byr; // Right magnetic field (y-direction).

  // Derived physical quantities (using normalized code units, c = 1).
  double rhol_ion; // Left rest-frame ion mass density.
  double rhor_ion; // Right rest-frame ion mass density.
  double rhol_elc; // Left rest-frame electron mass density.
  double rhor_elc; // Right rest-frame electron mass density.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double x0; // Initial position of the discontinuity.
  int poly_order; // Polynomial order.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  // Equation objects (for the conserved state of the primitives).
  struct gkyl_wv_eqn *elc_euler;
  struct gkyl_wv_eqn *ion_euler;
};

struct riem_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 2.0; // Adiabatic index.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_ion = 1.0; // Ion mass.
  double charge_ion = 1000.0; // Ion charge.
  double mass_elc = 1.0 / 1836.2; // Electron mass.
  double charge_elc = -charge_ion; // Electron charge.

  double rhol = 1.0; // Left total rest-frame mass density.
  double rhor = 0.125; // Right total rest-frame mass density.
  double pl = 0.5; // Left electron/ion pressure.
  double pr = 0.05; // Right electron/ion pressure.

  double Bx = 0.5; // Magnetic field (x-direction).
  double Byl = 1.0; // Left magnetic field (y-direction).
  double Byr = -1.0; // Right magnetic field (y-direction).

  // Derived physical quantities (using normalized code units, c = 1).
  double rhol_ion = rhol * mass_ion / (mass_ion + mass_elc); // Left rest-frame ion mass density.
  double rhor_ion = rhor * mass_ion / (mass_ion + mass_elc); // Right rest-frame ion mass density.
  double rhol_elc =
    rhol * mass_elc / (mass_ion + mass_elc); // Left rest-frame electron mass density.
  double rhor_elc =
    rhor * mass_elc / (mass_ion + mass_elc); // Right rest-frame electron mass density.

  // Simulation parameters.
  int Nx = 1024; // Cell count (configuration space: x-direction).
  double Lx = 1.0; // Domain size (configuration space: x-direction).
  double x0 = 0.5; // Initial position of the discontinuity.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.4; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct riem_ctx ctx = {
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
    .Lx = Lx,
    .x0 = x0,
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
  struct riem_ctx *app = ctx;
  double x = xn[0];

  double rho = 0.0;
  double p = 0.0;

  if (x < app->x0) {
    rho = app->rhol_elc; // Rest-frame mass density (left).
    p = app->pl; // Pressure (left).
  } else {
    rho = app->rhor_elc; // Rest-frame mass density (right).
    p = app->pr; // Pressure (right).
  }

  // Set electron D, S and tau (at rest).
  double u[3] = {0.0, 0.0, 0.0};
  gkyl_wv_sr_euler_cons_vars(app->elc_euler, rho, p / rho, u, fout);
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct riem_ctx *app = ctx;
  double x = xn[0];

  double rho = 0.0;
  double p = 0.0;

  if (x < app->x0) {
    rho = app->rhol_ion; // Rest-frame mass density (left).
    p = app->pl; // Pressure (left).
  } else {
    rho = app->rhor_ion; // Rest-frame mass density (right).
    p = app->pr; // Pressure (right).
  }

  // Set ion D, S and tau (at rest).
  double u[3] = {0.0, 0.0, 0.0};
  gkyl_wv_sr_euler_cons_vars(app->ion_euler, rho, p / rho, u, fout);
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct riem_ctx *app = ctx;
  double x = xn[0];

  double By = 0.0;

  if (x < app->x0) {
    By = app->Byl; // Magnetic field (y-direction, left).
  } else {
    By = app->Byr; // Magnetic field (y-direction, right).
  }

  // Set electric field.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  // Set magnetic field.
  fout[3] = app->Bx;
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

  struct riem_ctx ctx = create_ctx(); // Context for initialization functions.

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

  // Electron/ion equations (ideal gas, HLLC fluxes).
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_sr_euler_inp euler_inp = {
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_sr_euler_inew(&euler_inp);
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_sr_euler_inew(&euler_inp);
  ctx.elc_euler = elc_euler;
  ctx.ion_euler = ion_euler;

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

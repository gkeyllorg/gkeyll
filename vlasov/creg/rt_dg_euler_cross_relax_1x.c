// Cross-species relaxation of two DG Euler fluids (1x, no field): the momentum and energy exchange
// between fluid species.
// Homogeneous electrons (T = 1, drifting at half the ion thermal speed) and ions (mass 100, T =
// 0.5, at rest), both with gamma = 5/3, with constant collision frequencies nu_ei = 5 and nu_ie =
// (m_e / m_i) nu_ei, so that m_e n_e nu_ei = m_i n_i nu_ie. Run for 10 electron-ion collision times
// in 20 steps, with (nu_ei + nu_ie) dt between 0.30 and 0.54.
// The pair exchanges momentum and energy through the fluid states, in one backward-Euler step in
// each SSP-RK3 stage (the exchange of the PKPM species, see rt_pkpm_hybrid_cross_relax_1x.c).
// Figures of merit (2 cells, to t = 2): mass is conserved exactly and the total momentum and total
// energy to round-off. Each step multiplies the drift difference by R((nu_ei + nu_ie) dt) to
// round-off (below 2e-14) and the temperature difference by R(2 (nu_ei m_e + nu_ie m_i) / (m_e +
// m_i) dt) to 5e-4 (the frictional heating), with R(z) = [1/3 + (2/3) (3/4 + (1/4)/(1 + z))/(1 +
// z/4)]/(1 + 2 z/3), the factor of the three backward-Euler stage steps of a step with z = nu dt.
// The temperatures end at 0.91914 (electrons) and 0.58127 (ions).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_euler.h>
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

struct cross_relax_ctx {
  // Physical constants (using normalized code units).
  double mass_elc; // Electron mass.
  double mass_ion; // Ion mass.

  double n0; // Reference number density.
  double Te; // Electron temperature.
  double Ti; // Ion temperature.
  double gas_gamma; // Adiabatic index of the fluid species.
  double nu_ei; // Electron-ion collision frequency.
  double nu_ie; // Ion-electron collision frequency.

  // Derived physical quantities (using normalized code units).
  double vti; // Ion thermal velocity.
  double ue; // Electron drift velocity.
  double ui; // Ion drift velocity.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  double Lx; // Domain size (configuration space: x-direction).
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

struct cross_relax_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double mass_elc = 1.0; // Electron mass.
  double mass_ion = 100.0; // Ion mass.

  double n0 = 1.0; // Reference number density.
  double Te = 1.0; // Electron temperature.
  double Ti = 0.5; // Ion temperature.
  double gas_gamma = 5.0 / 3.0; // Adiabatic index of the fluid species.
  double nu_ei = 5.0; // Electron-ion collision frequency.
  double nu_ie = (mass_elc / mass_ion) * nu_ei; // Ion-electron collision frequency.

  // Derived physical quantities (using normalized code units).
  double vti = sqrt(Ti / mass_ion); // Ion thermal velocity.
  double ue = 0.5 * vti; // Electron drift velocity.
  double ui = 0.0; // Ion drift velocity.

  // Simulation parameters.
  int Nx = 2; // Cell count (configuration space: x-direction).
  double Lx = 0.8; // Domain size (configuration space: x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 2.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct cross_relax_ctx ctx = {
    .mass_elc = mass_elc,
    .mass_ion = mass_ion,
    .n0 = n0,
    .Te = Te,
    .Ti = Ti,
    .gas_gamma = gas_gamma,
    .nu_ei = nu_ei,
    .nu_ie = nu_ie,
    .vti = vti,
    .ue = ue,
    .ui = ui,
    .Nx = Nx,
    .Lx = Lx,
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
evalElcFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double mass_elc = app->mass_elc;
  double n0 = app->n0;
  double Te = app->Te;
  double ue = app->ue;

  double rho = mass_elc * n0; // Electron mass density.
  // Electron total energy density.
  double E = 0.5 * rho * ue * ue + n0 * Te / (app->gas_gamma - 1.0);

  // Set electron fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = rho * ue;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E;
}

void
evalIonFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double mass_ion = app->mass_ion;
  double n0 = app->n0;
  double Ti = app->Ti;
  double ui = app->ui;

  double rho = mass_ion * n0; // Ion mass density.
  // Ion total energy density.
  double E = 0.5 * rho * ui * ui + n0 * Ti / (app->gas_gamma - 1.0);

  // Set ion fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = rho * ui;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E;
}

void
evalNuEI(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  // Set electron-ion collision frequency.
  fout[0] = app->nu_ei;
}

void
evalNuIE(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  // Set ion-electron collision frequency.
  fout[0] = app->nu_ie;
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

  struct cross_relax_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons (adiabatic fluid, HLLC fluxes): they collide with the ions through the exchange.
  struct gkyl_wv_euler_inp elc_euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_inew(&elc_euler_inp);
  struct gkyl_vlasov_fluid_species elc_fluid = {
    .equation = elc_euler,
    .init = evalElcFluidInit,
    .ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 1,
        .collide_with = {"ion"},
        .cross_nu = {evalNuEI},
        .cross_nu_ctx = {&ctx},
      },
  };

  // Ions (adiabatic fluid, HLLC fluxes): they collide with the electrons through the exchange.
  struct gkyl_wv_euler_inp ion_euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_euler_inew(&ion_euler_inp);
  struct gkyl_vlasov_fluid_species ion_fluid = {
    .equation = ion_euler,
    .init = evalIonFluidInit,
    .ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
        .cross_nu = {evalNuIE},
        .cross_nu_ctx = {&ctx},
      },
  };

  // Vlasov app with two fluid species and no field.
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 2,
    .species =
      {{
         .name = "elc",
         .charge = 0.0,
         .mass = ctx.mass_elc,
         .type = GKYL_SPECIES_FLUID,
         .fluid = elc_fluid,
       },
       {
         .name = "ion",
         .charge = 0.0,
         .mass = ctx.mass_ion,
         .type = GKYL_SPECIES_FLUID,
         .fluid = ion_fluid,
       }},

    .skip_field = true,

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

// Relaxation of a DG Euler fluid on a static fluid (1x, no field): the collisions with a species
// that does not change.
// Homogeneous electrons (density 1, T = 1, drifting at half their thermal speed) and neutrals (mass
// 100, density 1000, T = 0.5, drifting at 0.1 of the electron thermal speed), both with gamma =
// 5/3, with constant collision frequencies nu_en = 5 and nu_ne = (m_e n_e / (m_n n_n)) nu_en, so
// that m_e n_e nu_en = m_n n_n nu_ne. The neutrals are a static fluid: they keep their initial
// state and are written in frame 0 only. Their collisions are sources of the electrons, a friction
// and a relaxation of the internal energy (see rt_dg_euler_cross_relax_1x.c, in which both species
// evolve and exchange in the stages). They are taken in the source steps of the staggered operator
// split, which a run without a field takes for them alone; each source step integrates them
// exactly, with the rates of the state before it. What the electrons exchange with the neutrals
// leaves the run: the electron momentum and energy are not conserved.
// Figures of merit (2 cells, to t = 2, 22 steps with nu_en dt between 0.37 and 0.49): the electron
// mass is conserved exactly. The drift difference u_e - u_n is exp(-nu_en t) of its initial value
// at every step to round-off (below 5e-15), and ends at 4.5400e-5 of it. The electron temperature
// equals that of the source steps of the uniform state, each over the time tau,
//   e' = exp(-lam tau) e + [(1 - exp(-lam tau)) / lam] (C + P),   e = (3/2) n_e T_e,
//   lam = 2 nu_en m_e / (m_e + m_n),   C = 3 n_e nu_en m_e T_n / (m_e + m_n),
// with P = n_e nu_en m_e m_n / (m_e + m_n) times the average of |u_e - u_n|^2 over the step, to
// round-off (below 1e-14). It follows the solution of the equations to 1.9e-5 (the frictional
// heating enters at its average over each step) and ends at 0.95395.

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

struct cross_relax_static_ctx {
  // Physical constants (using normalized code units).
  double mass_elc; // Electron mass.
  double mass_neut; // Neutral mass.

  double n0; // Electron number density.
  double nn; // Neutral number density.
  double Te; // Electron temperature.
  double Tn; // Neutral temperature.
  double gas_gamma; // Adiabatic index of the fluid species.
  double nu_en; // Electron-neutral collision frequency.
  double nu_ne; // Neutral-electron collision frequency.

  // Derived physical quantities (using normalized code units).
  double vte; // Electron thermal velocity.
  double ue; // Electron drift velocity.
  double un; // Neutral drift velocity.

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

struct cross_relax_static_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double mass_elc = 1.0; // Electron mass.
  double mass_neut = 100.0; // Neutral mass.

  double n0 = 1.0; // Electron number density.
  double nn = 1000.0; // Neutral number density.
  double Te = 1.0; // Electron temperature.
  double Tn = 0.5; // Neutral temperature.
  double gas_gamma = 5.0 / 3.0; // Adiabatic index of the fluid species.
  double nu_en = 5.0; // Electron-neutral collision frequency.
  // Neutral-electron collision frequency.
  double nu_ne = (mass_elc * n0 / (mass_neut * nn)) * nu_en;

  // Derived physical quantities (using normalized code units).
  double vte = sqrt(Te / mass_elc); // Electron thermal velocity.
  double ue = 0.5 * vte; // Electron drift velocity.
  double un = 0.1 * vte; // Neutral drift velocity.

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

  struct cross_relax_static_ctx ctx = {
    .mass_elc = mass_elc,
    .mass_neut = mass_neut,
    .n0 = n0,
    .nn = nn,
    .Te = Te,
    .Tn = Tn,
    .gas_gamma = gas_gamma,
    .nu_en = nu_en,
    .nu_ne = nu_ne,
    .vte = vte,
    .ue = ue,
    .un = un,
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
  struct cross_relax_static_ctx *app = ctx;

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
evalNeutFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_static_ctx *app = ctx;

  double mass_neut = app->mass_neut;
  double nn = app->nn;
  double Tn = app->Tn;
  double un = app->un;

  double rho = mass_neut * nn; // Neutral mass density.
  // Neutral total energy density.
  double E = 0.5 * rho * un * un + nn * Tn / (app->gas_gamma - 1.0);

  // Set neutral fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = rho * un;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E;
}

void
evalNuEN(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_static_ctx *app = ctx;

  // Set electron-neutral collision frequency.
  fout[0] = app->nu_en;
}

void
evalNuNE(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_static_ctx *app = ctx;

  // Set neutral-electron collision frequency.
  fout[0] = app->nu_ne;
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

  struct cross_relax_static_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons (adiabatic fluid, HLLC fluxes): they collide with the neutrals through the exchange.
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
        .collide_with = {"neut"},
        .cross_nu = {evalNuEN},
        .cross_nu_ctx = {&ctx},
      },
  };

  // Neutrals (adiabatic fluid, static): the electrons collide with them through the exchange.
  struct gkyl_wv_euler_inp neut_euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *neut_euler = gkyl_wv_euler_inew(&neut_euler_inp);
  struct gkyl_vlasov_fluid_species neut_fluid = {
    .equation = neut_euler,
    .init = evalNeutFluidInit,
    .ctx = &ctx,
    .is_static = true,

    .collisions =
      {
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
        .cross_nu = {evalNuNE},
        .cross_nu_ctx = {&ctx},
      },
  };

  // Vlasov app with two fluid species (one static) and no field.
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
      {
        {
          .name = "elc",
          .charge = 0.0,
          .mass = ctx.mass_elc,
          .type = GKYL_SPECIES_FLUID,
          .fluid = elc_fluid,
        },
        {
          .name = "neut",
          .charge = 0.0,
          .mass = ctx.mass_neut,
          .type = GKYL_SPECIES_FLUID,
          .fluid = neut_fluid,
        },
      },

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
  gkyl_wv_eqn_release(neut_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

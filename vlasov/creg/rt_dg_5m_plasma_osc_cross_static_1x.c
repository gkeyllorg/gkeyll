// Plasma oscillation onto Ohm's law with static species: DG 5-moment (Euler) electrons between a
// static ion beam and static neutrals, with the Maxwell field of the Vlasov app (1x, uniform). The
// electrons (density 1, temperature 0.01) start at rest. The ions (m_i / m_e = 25, the same
// density) are a static fluid with the uniform velocity u_i = 1e-4 along x, whose current drives
// E_x (there is no field at t = 0). The neutrals (mass 100, density 1000, at rest) are a static
// fluid, with which the electrons collide at the constant frequency nu_en = 0.4 (and nu_ne = (m_e
// n_e / (m_n n_n)) nu_en, so that m_e n_e nu_en = m_n n_n nu_ne). A static species keeps its
// initial state and is written in frame 0 only: the ions give the field the current of their fixed
// state, and the collisions with the neutrals are sources of the electrons, a friction and a
// relaxation of the internal energy. The electron velocity and the field obey
//   d u_e / dt = -(e / m_e) E_x - nu_en u_e,   d E_x / dt = e n (u_e - u_i) / epsilon_0,
// an oscillation at omega_d = sqrt(omega_pe^2 - nu_en^2 / 4) = 0.97980 damped at nu_en / 2 = 0.2,
// onto the state in which the electrons carry the return current, u_e = u_i, in the field of Ohm's
// law, E_x = -(m_e nu_en / e) u_i. The fluid-field coupling is the staggered operator split with
// the implicit fluid-Maxwell source step, in which the current of the static ions is a known
// current and the friction is integrated exactly with the electric force at its time-centred value
// (see rt_dg_5m_plasma_osc_cross_static_explicit_1x.c for explicit sources).
//
// Figures of merit at t = 60 (4 cells, 401 steps, nu_en dt = 0.06): u_e and E_x of every step equal
// those of the split of the uniform state to round-off (below 1e-14 of u_i and below 2e-14 of (m_e
// nu_en / e) u_i): the source step of (u_e, E_x) between the midpoints of consecutive steps, and
// half a source step to the time of the output. Its oscillation decays at 0.19925 with the
// frequency 0.97804 (the eigenvalues of the step), which the run gives to these digits (the
// two-step recurrence of u_e). The state of Ohm's law is a steady state of the source step at any
// dt; the run ends at u_e = 1.0000023 u_i and E_x = -1.0000162 (m_e nu_en / e) u_i, with what is
// left of the oscillation. The electron density does not change, and the frictional heating raises
// the electron temperature by 1.3e-5 of its value.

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

struct plasma_osc_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.
  double mass_neut; // Neutral mass.
  double charge_neut; // Neutral charge.
  double n0; // Number density of the electrons and of the ions.
  double n_neut; // Number density of the neutrals.
  double T0; // Temperature of every species.
  double u_ion; // Ion velocity.
  double nu_en; // Electron-neutral collision frequency.

  // Derived physical quantities (using normalized code units).
  double nu_ne; // Neutral-electron collision frequency.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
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

struct plasma_osc_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_ion = 25.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.
  double mass_neut = 100.0; // Neutral mass.
  double charge_neut = 0.0; // Neutral charge.
  double n0 = 1.0; // Number density of the electrons and of the ions.
  double n_neut = 1000.0; // Number density of the neutrals.
  double T0 = 0.01; // Temperature of every species.
  double u_ion = 1.0e-4; // Ion velocity.
  double nu_en = 0.4; // Electron-neutral collision frequency.

  // Derived physical quantities (using normalized code units).
  double nu_ne =
    (mass_elc * n0 / (mass_neut * n_neut)) * nu_en; // Neutral-electron collision frequency.

  // Simulation parameters.
  int Nx = 4; // Cell count (x-direction).
  double Lx = 1.8; // Domain size (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 60.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct plasma_osc_ctx ctx = {
    .gas_gamma = gas_gamma,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_neut = mass_neut,
    .charge_neut = charge_neut,
    .n0 = n0,
    .n_neut = n_neut,
    .T0 = T0,
    .u_ion = u_ion,
    .nu_en = nu_en,
    .nu_ne = nu_ne,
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
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct plasma_osc_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mass_elc = app->mass_elc;
  double n0 = app->n0;
  double T0 = app->T0;

  double rho = n0 * mass_elc; // Mass density.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n0 * T0 / (gas_gamma - 1.0);
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct plasma_osc_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mass_ion = app->mass_ion;
  double n0 = app->n0;
  double T0 = app->T0;
  double u_ion = app->u_ion;

  double rho = n0 * mass_ion; // Mass density.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * u_ion;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * u_ion * u_ion;
}

void
evalNeutInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct plasma_osc_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mass_neut = app->mass_neut;
  double n_neut = app->n_neut;
  double T0 = app->T0;

  double rho = n_neut * mass_neut; // Mass density.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n_neut * T0 / (gas_gamma - 1.0);
}

void
evalNuElcNeut(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct plasma_osc_ctx *app = ctx;

  double nu_en = app->nu_en;

  // Set collision frequency of the elc species with the neut species.
  fout[0] = nu_en;
}

void
evalNuNeutElc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct plasma_osc_ctx *app = ctx;

  double nu_ne = app->nu_ne;

  // Set collision frequency of the neut species with the elc species.
  fout[0] = nu_ne;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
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

  struct plasma_osc_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons (HLLC fluxes), at rest: they collide with the neutrals.
  struct gkyl_wv_euler_inp elc_euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_inew(&elc_euler_inp);
  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_euler,
    .init = evalElcInit,
    .ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 1,
        .collide_with = {"neut"},
        .cross_nu = {evalNuElcNeut},
        .cross_nu_ctx = {&ctx},
      },
  };

  // Ions (static): a uniform beam, whose current drives the field.
  struct gkyl_wv_euler_inp ion_euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_euler_inew(&ion_euler_inp);
  struct gkyl_vlasov_fluid_species ion = {
    .equation = ion_euler,
    .init = evalIonInit,
    .ctx = &ctx,
    .is_static = true,
  };

  // Neutrals (static), at rest: the electrons collide with them.
  struct gkyl_wv_euler_inp neut_euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *neut_euler = gkyl_wv_euler_inew(&neut_euler_inp);
  struct gkyl_vlasov_fluid_species neut = {
    .equation = neut_euler,
    .init = evalNeutInit,
    .ctx = &ctx,
    .is_static = true,

    .collisions =
      {
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
        .cross_nu = {evalNuNeutElc},
        .cross_nu_ctx = {&ctx},
      },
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

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 3,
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
        {
          .name = "neut",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_neut,
          .mass = ctx.mass_neut,
          .fluid = neut,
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
  gkyl_wv_eqn_release(neut_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// Ohm's law of a driven electron-ion pair with species that take no part in it: DG 5-moment
// (Euler) electrons and ions with the Maxwell field of the Vlasov app (1x, uniform, periodic),
// next to four spectators that do not collide with them. A uniform applied acceleration pushes
// the electrons along x and an opposite one the ions (equal and opposite forces per unit volume,
// the forces of the transport step as a pressure gradient would give them), the electric field
// E_x = E0 pulls them back, and the collisions of the pair (constant frequencies nu_ei and
// nu_ie = (m_e / m_i) nu_ei, so that m_e n nu_ei = m_i n nu_ie = K) balance what remains:
//   rho_e a_e - e E0 + K (u_i - u_e) = 0,   rho_i a_i + e E0 + K (u_e - u_i) = 0.
// An applied current cancels the current of the pair, J_app = e n (u_e - u_i), so that E_x stays
// at E0. The state of this balance is the initial state, with no total momentum. The spectators
// start at rest: a neutral isothermal Euler fluid, a neutral ten-moment fluid, a neutral kinetic
// species (1x1v) and a charged Euler fluid ("dust") that an applied acceleration -q E0 / m holds
// at rest in the field. The fluids are all in the implicit fluid-Maxwell source step of the
// staggered split, which takes the collisions of the pair with the Lorentz force (the source step
// takes the collisions of every pair, and a species that does not collide does not change that).
// Figures of merit (4 cells, 16 in v, to t = 2000 in 200 steps of 10 = 50 / nu_ei): E_x stays at
// E0 to round-off (|E_x / E0 - 1| below 6e-15) and the flows at their values, u_e = 2.8846e-4 and
// u_i = -1.1538e-5, to 2e-14 of them; the spectators stay at rest (|u| below 1e-18). The pair gains
// the heat of the drive, K (u_e - u_i)^2 t = 4.5e-6 per unit length, to 1.4e-11 of it. The same run
// with the pair alone gives the same pair and field to 1e-13 (the spectators do not change its
// step). The pair writes the fields of the exchange (write_coll_exchange: x-elc_coll_exchange_N
// and x-ion_coll_exchange_N, [R (3), R^0, Q], the closure at the written state): the friction
// R_e,x = K (u_i - u_e) = -7.5e-6 closes Ohm's law, rho_e a_e + q_e n E_x + R_e,x = 0 to 7e-14 of
// e n E0, the gains of the pair are opposite (R_e + R_i = 0, R^0_e + R^0_i = 0 exactly), and
// their heating Q_e + Q_i is the heat of the drive, K (u_e - u_i)^2 = 2.25e-9, to round-off; the
// states are those of the run without the fields, bit for bit.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_iso_euler.h>
#include <gkyl_wv_ten_moment.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct ohm_spectators_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.
  double mass_dust; // Mass of the charged spectator.
  double charge_dust; // Charge of the charged spectator.
  double mass_neut; // Mass of the neutral spectators.
  double n0; // Number density of the electrons and of the ions.
  double n_spec; // Number density of the spectators.
  double T0; // Temperature of every species.
  double nu_ei; // Electron-ion collision frequency.
  double E0; // Electric field.
  double accel_elc; // Applied acceleration of the electrons.

  // Derived physical quantities (using normalized code units).
  double nu_ie; // Ion-electron collision frequency.
  double accel_ion; // Applied acceleration of the ions (equal and opposite force).
  double accel_dust; // Applied acceleration that holds the charged spectator at rest.
  double u_elc; // Electron velocity of the balance.
  double u_ion; // Ion velocity of the balance.
  double J_app; // Applied current.
  double vt_iso; // Thermal speed of the isothermal spectator.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: vx-direction).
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

struct ohm_spectators_ctx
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
  double mass_dust = 10.0; // Mass of the charged spectator.
  double charge_dust = 1.0; // Charge of the charged spectator.
  double mass_neut = 4.0; // Mass of the neutral spectators.
  double n0 = 1.0; // Number density of the electrons and of the ions.
  double n_spec = 0.5; // Number density of the spectators.
  double T0 = 1.0e-3; // Temperature of every species.
  double nu_ei = 0.025; // Electron-ion collision frequency.
  double E0 = -1.0e-6; // Electric field.
  double accel_elc = 6.5e-6; // Applied acceleration of the electrons.

  // Derived physical quantities (using normalized code units).
  double nu_ie = (mass_elc / mass_ion) * nu_ei; // Ion-electron collision frequency.
  double accel_ion =
    -(mass_elc / mass_ion) * accel_elc; // Applied acceleration of the ions (opposite force).
  double accel_dust = -charge_dust * E0 / mass_dust; // Holds the charged spectator at rest.
  // The balance of the electrons with K = m_e n nu_ei, rho_e a_e - e E0 + K (u_i - u_e) = 0, with
  // no total momentum.
  double K = mass_elc * n0 * nu_ei;
  double du = (mass_elc * n0 * accel_elc + charge_elc * n0 * E0) / K; // u_e - u_i
  double u_elc = du * mass_ion / (mass_elc + mass_ion); // Electron velocity of the balance.
  double u_ion = -du * mass_elc / (mass_elc + mass_ion); // Ion velocity of the balance.
  double J_app = -(charge_elc * n0 * u_elc + charge_ion * n0 * u_ion); // Applied current.
  double vt_iso = sqrt(T0 / mass_neut); // Thermal speed of the isothermal spectator.

  // Simulation parameters.
  int Nx = 4; // Cell count (configuration space: x-direction).
  int Nvx = 16; // Cell count (velocity space: vx-direction).
  double Lx = 120.0; // Domain size (configuration space: x-direction).
  double vx_max = 6.0 * sqrt(T0 / mass_neut); // Domain boundary (velocity space: vx-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 2000.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct ohm_spectators_ctx ctx = {
    .gas_gamma = gas_gamma,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_dust = mass_dust,
    .charge_dust = charge_dust,
    .mass_neut = mass_neut,
    .n0 = n0,
    .n_spec = n_spec,
    .T0 = T0,
    .nu_ei = nu_ei,
    .E0 = E0,
    .accel_elc = accel_elc,
    .nu_ie = nu_ie,
    .accel_ion = accel_ion,
    .accel_dust = accel_dust,
    .u_elc = u_elc,
    .u_ion = u_ion,
    .J_app = J_app,
    .vt_iso = vt_iso,
    .Nx = Nx,
    .Nvx = Nvx,
    .Lx = Lx,
    .vx_max = vx_max,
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

// Fluid state [rho, rho u_x, 0, 0, E] of a species of density n, mass m and velocity u along x.
static void
euler_state(const struct ohm_spectators_ctx *app, double n, double m, double u, double *fout)
{
  double rho = n * m; // Mass density.
  fout[0] = rho;
  fout[1] = rho * u;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n * app->T0 / (app->gas_gamma - 1.0) + 0.5 * rho * u * u;
}

void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_spectators_ctx *app = ctx;
  euler_state(app, app->n0, app->mass_elc, app->u_elc, fout);
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_spectators_ctx *app = ctx;
  euler_state(app, app->n0, app->mass_ion, app->u_ion, fout);
}

void
evalDustInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_spectators_ctx *app = ctx;
  euler_state(app, app->n_spec, app->mass_dust, 0.0, fout);
}

void
evalIsoInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_spectators_ctx *app = ctx;
  // Set mass density and momentum density.
  fout[0] = app->n_spec * app->mass_neut;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
}

void
evalTenMomentInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_spectators_ctx *app = ctx;
  double rho = app->n_spec * app->mass_neut; // Mass density.
  double p = app->n_spec * app->T0; // Pressure.
  // Set mass density, momentum density and the second moment [Pxx, Pxy, Pxz, Pyy, Pyz, Pzz].
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = p;
  fout[8] = 0.0;
  fout[9] = p;
}

void
evalKinInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_spectators_ctx *app = ctx;
  double v = xn[1];
  double vtsq = app->T0 / app->mass_neut;
  // Maxwellian at rest.
  fout[0] = app->n_spec * exp(-0.5 * v * v / vtsq) / sqrt(2.0 * M_PI * vtsq);
}

void
evalAccelElc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_spectators_ctx *app = ctx;
  fout[0] = app->accel_elc;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalAccelIon(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_spectators_ctx *app = ctx;
  fout[0] = app->accel_ion;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalAccelDust(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_spectators_ctx *app = ctx;
  fout[0] = app->accel_dust;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalNuElcIon(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_spectators_ctx *app = ctx;
  fout[0] = app->nu_ei;
}

void
evalNuIonElc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_spectators_ctx *app = ctx;
  fout[0] = app->nu_ie;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_spectators_ctx *app = ctx;
  fout[0] = app->E0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
evalAppCurrent(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ohm_spectators_ctx *app = ctx;
  fout[0] = app->J_app;
  fout[1] = 0.0;
  fout[2] = 0.0;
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

  struct ohm_spectators_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Field, with the applied current that cancels the current of the pair.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .app_current = evalAppCurrent,
    .app_current_ctx = &ctx,
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  struct gkyl_wv_euler_inp euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };

  // Electrons and ions: the pair, pushed by opposite forces and held by E0 and their collisions.
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_inew(&euler_inp);
  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_euler,
    .init = evalElcInit,
    .ctx = &ctx,
    .app_accel = evalAccelElc,
    .app_accel_ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 1,
        .collide_with = {"ion"},
        .cross_nu = {evalNuElcIon},
        .cross_nu_ctx = {&ctx},
        .write_coll_exchange = true,
      },
  };

  struct gkyl_wv_eqn *ion_euler = gkyl_wv_euler_inew(&euler_inp);
  struct gkyl_vlasov_fluid_species ion = {
    .equation = ion_euler,
    .init = evalIonInit,
    .ctx = &ctx,
    .app_accel = evalAccelIon,
    .app_accel_ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
        .cross_nu = {evalNuIonElc},
        .cross_nu_ctx = {&ctx},
        .write_coll_exchange = true,
      },
  };

  // Charged spectator, held at rest in E0 by an applied acceleration.
  struct gkyl_wv_eqn *dust_euler = gkyl_wv_euler_inew(&euler_inp);
  struct gkyl_vlasov_fluid_species dust = {
    .equation = dust_euler,
    .init = evalDustInit,
    .ctx = &ctx,
    .app_accel = evalAccelDust,
    .app_accel_ctx = &ctx,
  };

  // Neutral isothermal Euler and ten-moment spectators.
  struct gkyl_wv_eqn *iso_euler = gkyl_wv_iso_euler_inew(&(struct gkyl_wv_iso_euler_inp){
    .vt = ctx.vt_iso,
    .rp_type = WV_ISO_EULER_RP_ROE,
    .use_gpu = app_args.use_gpu,
  });
  struct gkyl_vlasov_fluid_species iso = {.equation = iso_euler, .init = evalIsoInit, .ctx = &ctx};

  struct gkyl_wv_eqn *ten_moment = gkyl_wv_ten_moment_inew(&(struct gkyl_wv_ten_moment_inp){
    .k0 = 0.0,
    .use_gpu = app_args.use_gpu,
  });
  struct gkyl_vlasov_fluid_species tm = {
    .equation = ten_moment,
    .init = evalTenMomentInit,
    .ctx = &ctx,
  };

  // Neutral kinetic spectator.
  struct gkyl_vlasov_kinetic_species kin = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalKinInit, .ctx_func = &ctx},
  };

  // Vlasov app.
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

    .num_species = 6,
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
          .name = "dust",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_dust,
          .mass = ctx.mass_dust,
          .fluid = dust,
        },
        {
          .name = "iso",
          .type = GKYL_SPECIES_FLUID,
          .charge = 0.0,
          .mass = ctx.mass_neut,
          .fluid = iso,
        },
        {
          .name = "tm",
          .type = GKYL_SPECIES_FLUID,
          .charge = 0.0,
          .mass = ctx.mass_neut,
          .fluid = tm,
        },
        {
          .name = "kin",
          .type = GKYL_SPECIES_VLASOV,
          .charge = 0.0,
          .mass = ctx.mass_neut,
          .kinetic = kin,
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

  gkyl_wv_eqn_release(elc_euler);
  gkyl_wv_eqn_release(ion_euler);
  gkyl_wv_eqn_release(dust_euler);
  gkyl_wv_eqn_release(iso_euler);
  gkyl_wv_eqn_release(ten_moment);
  gkyl_vlasov_comms_release(comm);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

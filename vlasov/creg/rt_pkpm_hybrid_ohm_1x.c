// Ohm's law of a driven pair of PKPM electrons and a DG Euler fluid for the ions, with species that
// take no part in it (1x, uniform, periodic): the PKPM counterpart of rt_dg_5m_ohm_spectators_1x.c.
// A uniform applied acceleration pushes the electrons along the magnetic field (B_x = B0 sets b)
// and an opposite one the ions (equal and opposite forces per unit volume, forces of the transport
// step as a pressure gradient would give them), the electric field E_x = E0 pulls them back, and
// the collisions of the pair (constant frequencies nu_ei and nu_ie = (m_e / m_i) nu_ei, so that
// m_e n nu_ei = m_i n nu_ie = K) balance what remains:
//   rho_e a_e - e E0 + K (u_i - u_e) = 0,   rho_i a_i + e E0 + K (u_e - u_i) = 0.
// An applied current cancels the current of the pair, so that E_x stays at E0. The state of this
// balance is the initial state, with no total momentum. The electrons have implicit BGK
// self-collisions (nu_ee) and start with T_perp / T_par = 1.3. The spectators start at rest: a
// neutral PKPM species with implicit BGK self-collisions and a charged Euler fluid ("dust") that an
// applied acceleration -q E0 / m holds at rest in the field. The fluid states are all in the
// implicit fluid-Maxwell source step of the staggered split, which takes the collisions of the
// pair with the Lorentz force. The source step changes the electron temperature at fixed
// normalized distributions; the kinetic operator of the electrons takes the heating of the
// exchange in its rate, nu_ee + nu_ei [1 + 2 (vtsq_ei - vtsq_e) / vtsq_e], so that the pressure
// anisotropy decays at nu_ee + nu_ei.
// Figures of merit (4 cells, 48 in w, to t = 2000 in 200 steps of 10): E_x stays at E0 to round-off
// (|E_x / E0 - 1| below 8e-14) and the flows at their values, u_e = 2.8846e-4 and
// u_i = -1.1538e-5, to 4e-14 of them; the spectators stay at rest (|u| below 1e-18). The pair gains
// the heat of the drive, K (u_e - u_i)^2 t = 4.5e-6 per unit length, to 1.3e-11 of it. Each step
// multiplies the electron pressure anisotropy by R((nu_ee + nu_ei) dt) to 1.1e-6 (the heating of
// the drive in the rate), R(z) = [1/3 + (2/3) (3/4 + (1/4)/(1 + z))/(1 + z/4)]/(1 + 2 z/3) the
// factor of the three backward-Euler stage steps of a step with z = nu dt. The constraints
// [M0(F), M1(F), (M2(F) + 2 M0(G))/3, int M0_perp dw] of both PKPM species hold to 5e-15 of
// [1, 0, 1, 0], and the first harmonic stays zero. The pair writes the fields of the exchange
// (write_coll_exchange: x-elc_coll_exchange_N and x-ion_coll_exchange_N, [R (3), R^0, Q], the
// closure at the written state): the friction R_e,x = K (u_i - u_e) = -7.5e-6 closes Ohm's law,
// rho_e a_e + q_e n E_x + R_e,x = 0 to 1.1e-14 of e n E0, the gains of the pair are opposite
// (exactly), and their heating Q_e + Q_i is the heat of the drive, K (u_e - u_i)^2 = 2.25e-9, to
// round-off; the states are those of the run without the fields, bit for bit.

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

struct pkpm_ohm_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index of the Euler fluids.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.
  double mass_dust; // Mass of the charged spectator.
  double charge_dust; // Charge of the charged spectator.
  double mass_neut; // Mass of the neutral spectator.
  double n0; // Number density of the electrons and of the ions.
  double n_spec; // Number density of the spectators.
  double T0; // Temperature of every species.
  double Tperp_over_Tpar; // Initial electron anisotropy.
  double nu_ee; // Electron self-collision frequency.
  double nu_ei; // Electron-ion collision frequency.
  double nu_nn; // Self-collision frequency of the neutral spectator.
  double E0; // Electric field.
  double B0; // Magnetic field along x (sets the field direction b).
  double accel_elc; // Applied acceleration of the electrons.

  // Derived physical quantities (using normalized code units).
  double Tpar_over_T; // T_par / T of the electrons.
  double Tperp_over_T; // T_perp / T of the electrons.
  double nu_ie; // Ion-electron collision frequency.
  double accel_ion; // Applied acceleration of the ions (equal and opposite force).
  double accel_dust; // Applied acceleration that holds the charged spectator at rest.
  double u_elc; // Electron velocity of the balance.
  double u_ion; // Ion velocity of the balance.
  double J_app; // Applied current.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: normalized parallel velocity w).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: w = v_par/xi).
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

struct pkpm_ohm_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index of the Euler fluids.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_ion = 25.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.
  double mass_dust = 10.0; // Mass of the charged spectator.
  double charge_dust = 1.0; // Charge of the charged spectator.
  double mass_neut = 4.0; // Mass of the neutral spectator.
  double n0 = 1.0; // Number density of the electrons and of the ions.
  double n_spec = 0.5; // Number density of the spectators.
  double T0 = 1.0e-3; // Temperature of every species.
  double Tperp_over_Tpar = 1.3; // Initial electron anisotropy.
  double nu_ee = 0.01; // Electron self-collision frequency.
  double nu_ei = 0.025; // Electron-ion collision frequency.
  double nu_nn = 0.01; // Self-collision frequency of the neutral spectator.
  double E0 = -1.0e-6; // Electric field.
  double B0 = 0.01; // Magnetic field along x (sets the field direction b).
  double accel_elc = 6.5e-6; // Applied acceleration of the electrons.

  // Derived physical quantities (using normalized code units).
  double Tpar_over_T = 3.0 / (1.0 + 2.0 * Tperp_over_Tpar); // T_par / T of the electrons.
  double Tperp_over_T = Tperp_over_Tpar * Tpar_over_T; // T_perp / T of the electrons.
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

  // Simulation parameters.
  int Nx = 4; // Cell count (configuration space: x-direction).
  int Nvx = 48; // Cell count (velocity space: normalized parallel velocity w).
  double Lx = 120.0; // Domain size (configuration space: x-direction).
  double vx_max = 7.0; // Domain boundary (velocity space: w = v_par/xi).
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

  struct pkpm_ohm_ctx ctx = {
    .pi = pi,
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
    .Tperp_over_Tpar = Tperp_over_Tpar,
    .nu_ee = nu_ee,
    .nu_ei = nu_ei,
    .nu_nn = nu_nn,
    .E0 = E0,
    .B0 = B0,
    .accel_elc = accel_elc,
    .Tpar_over_T = Tpar_over_T,
    .Tperp_over_T = Tperp_over_T,
    .nu_ie = nu_ie,
    .accel_ion = accel_ion,
    .accel_dust = accel_dust,
    .u_elc = u_elc,
    .u_ion = u_ion,
    .J_app = J_app,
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

// Fluid state [rho, rho u_x, 0, 0, E] of a species of density n, mass m and velocity u along x, with
// the internal energy (3/2) n T0 (gas_gamma = 5/3, and that of a PKPM species).
static void
fluid_state(const struct pkpm_ohm_ctx *app, double n, double m, double u, double *fout)
{
  double rho = n * m; // Mass density.
  fout[0] = rho;
  fout[1] = rho * u;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n * app->T0 / (app->gas_gamma - 1.0) + 0.5 * rho * u * u;
}

void
evalElcDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pkpm_ohm_ctx *app = ctx;
  double w = xn[1];
  double Tpar_over_T = app->Tpar_over_T;

  // Bi-Maxwellian in w = v_par/xi: F has variance T_par/T and G = (T_perp/T) F.
  double F = exp(-w * w / (2.0 * Tpar_over_T)) / sqrt(2.0 * app->pi * Tpar_over_T);

  // Set normalized distribution functions [F, G].
  fout[0] = F;
  fout[1] = app->Tperp_over_T * F;

  // No first harmonic: the blocks [M0_perp (x, y, z), N_perp (x, y, z)] vanish.
  for (int i = 2; i < 8; ++i) {
    fout[i] = 0.0;
  }
}

void
evalNeutDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pkpm_ohm_ctx *app = ctx;
  double w = xn[1];

  // Unit Maxwellian in w.
  double F = exp(-0.5 * w * w) / sqrt(2.0 * app->pi);

  // Set normalized distribution functions [F, G].
  fout[0] = F;
  fout[1] = F;

  // No first harmonic.
  for (int i = 2; i < 8; ++i) {
    fout[i] = 0.0;
  }
}

void
evalElcFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pkpm_ohm_ctx *app = ctx;
  fluid_state(app, app->n0, app->mass_elc, app->u_elc, fout);
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pkpm_ohm_ctx *app = ctx;
  fluid_state(app, app->n0, app->mass_ion, app->u_ion, fout);
}

void
evalDustInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pkpm_ohm_ctx *app = ctx;
  fluid_state(app, app->n_spec, app->mass_dust, 0.0, fout);
}

void
evalNeutFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pkpm_ohm_ctx *app = ctx;
  fluid_state(app, app->n_spec, app->mass_neut, 0.0, fout);
}

void
evalAccelElc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pkpm_ohm_ctx *app = ctx;
  fout[0] = app->accel_elc;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalAccelIon(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pkpm_ohm_ctx *app = ctx;
  fout[0] = app->accel_ion;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalAccelDust(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pkpm_ohm_ctx *app = ctx;
  fout[0] = app->accel_dust;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalNuElc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pkpm_ohm_ctx *app = ctx;
  fout[0] = app->nu_ee;
}

void
evalNuElcIon(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pkpm_ohm_ctx *app = ctx;
  fout[0] = app->nu_ei;
}

void
evalNuIonElc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pkpm_ohm_ctx *app = ctx;
  fout[0] = app->nu_ie;
}

void
evalNuNeut(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pkpm_ohm_ctx *app = ctx;
  fout[0] = app->nu_nn;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pkpm_ohm_ctx *app = ctx;
  fout[0] = app->E0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = app->B0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
evalAppCurrent(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pkpm_ohm_ctx *app = ctx;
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

  struct pkpm_ohm_ctx ctx = create_ctx(); // Context for initialization functions.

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

  // Electrons (PKPM, implicit BGK collisions), pushed by the applied acceleration.
  struct gkyl_vlasov_kinetic_species elc_kinetic = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalElcDistInit, .ctx_func = &ctx},

    .collisions =
      {
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalNuElc,
        .self_nu_ctx = &ctx,
        .num_cross_collisions = 1,
        .collide_with = {"ion"},
        .cross_nu = {evalNuElcIon},
        .cross_nu_ctx = {&ctx},
        .is_implicit = true,
        .write_coll_exchange = true,
      },
  };
  struct gkyl_vlasov_fluid_species elc_fluid = {
    .init = evalElcFluidInit,
    .ctx = &ctx,
    .app_accel = evalAccelElc,
    .app_accel_ctx = &ctx,
  };

  struct gkyl_wv_euler_inp euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };

  // Ions (adiabatic fluid), pushed by the opposite force.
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

  // Neutral PKPM spectator with implicit BGK self-collisions.
  struct gkyl_vlasov_kinetic_species neut_kinetic = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalNeutDistInit, .ctx_func = &ctx},

    .collisions =
      {
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalNuNeut,
        .self_nu_ctx = &ctx,
        .is_implicit = true,
      },
  };
  struct gkyl_vlasov_fluid_species neut_fluid = {.init = evalNeutFluidInit, .ctx = &ctx};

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

    .num_species = 4,
    .species =
      {
        {
          .name = "elc",
          .type = GKYL_SPECIES_PKPM,
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .kinetic = elc_kinetic,
          .fluid = elc_fluid,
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
          .name = "neut",
          .type = GKYL_SPECIES_PKPM,
          .charge = 0.0,
          .mass = ctx.mass_neut,
          .kinetic = neut_kinetic,
          .fluid = neut_fluid,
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
  gkyl_wv_eqn_release(ion_euler);
  gkyl_wv_eqn_release(dust_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// Propagation into a plasma wave beach with kinetic electrons and the Maxwell field (1x2v), the
// kinetic counterpart of vlasov/creg/rt_dg_5m_mom_beach_1x.c, about a held background density.
// The setup follows entry JE8 of Ammar's Simulation Journal
// (https://ammar-hakim.org/sj/je/je8/je8-plasmabeach.html), adapted from Section III. A. of D. N.
// Smithe (2007), "Finite-difference time-domain simulation of fusion plasmas at radiofrequency time
// scales", Physics of Plasmas 14 (5): 056104: the plasma frequency falls as omega_p deltaT = 25 (1
// - x)^5 with deltaT = 0.01 / c, here on a uniform background with omega_p deltaT = 0.025, and an
// antenna current J_y = -J_0 sin(omega_drive t) on 1 - 1/400 < x < 1 drives a wave with
// omega_drive deltaT = pi / 10 toward the cutoff omega_p = omega_drive at x = 0.584. The upper
// boundary of the field, next to the antenna, is absorbing (GKYL_FIELD_ABSORB). The electron
// current is explicit in the SSP-RK3 stages, so the time step resolves the plasma frequency of
// every cell (omega_p dt = 0.9 in the cell at x = 0), where the 5-moment beach, with its implicit
// source step, takes a quarter of the steps. The Maxwellian electrons (1 eV, velocity grid +-6
// v_te) are held about their initial state
// (First_Fourier_Harmonic_Notes/background_density_gradient.tex): the app derives the body force
// that holds them and subtracts what the discretization leaves. Without the hold the pressure
// gradient pushes the electrons until their space charge stops them. The response is linear in the
// antenna current: J_0 = 1 A/m^3 (1e-12 in the 5-moment beach) puts the electron drift at 2.4e-5
// v_te, above the round-off of the current of a distribution function.
//
// Figures of merit at t = 5e-9 (100 x 8 x 8 cells, serendipity p2, 4062 steps), from the cell
// averages: on 0.3 < x < 0.95, E_y is that of the 5-moment beach, per unit antenna current, times
// 1.1105 to 3.9e-3 in L2. The factor is the 10/9 of its current that the 3-point quadrature of
// the applied current gives the antenna, which covers a quarter of the last cell. The maximum of
// |E_y| is 0.992 V/m at x = 0.625, 2.11 times the amplitude mu_0 c J_0 / 800 the antenna radiates
// to each side in free space (1.90 times that of the projected current, as in the 5-moment beach),
// and |E_y| stays below 0.3% of the maximum for x < 0.485, beyond the cutoff. |E_x| stays below
// 2e-7 V/m, the density at its initial value to within 2e-10 and |u_x| below 1e-10 v_te.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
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

struct beach_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using non-normalized physical units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double Te; // Electron temperature.
  double J0; // Reference current density (Amps / m^3).
  double omega_p_floor; // Plasma frequency of the uniform background (times deltaT).

  // Derived physical quantities (using non-normalized physical units).
  double light_speed; // Speed of light.
  double vte; // Electron thermal velocity.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  int Nvy; // Cell count (velocity space: vy-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: vx-direction).
  double vy_max; // Domain boundary (velocity space: vy-direction).
  double Lx100; // Domain size over 100 (x-direction).
  double
    x_last_edge; // Lower edge of the antenna, which reaches the upper boundary (low density side).
  int poly_order; // Polynomial order.
  double cfl_frac; // CFL coefficient.

  double deltaT; // Arbitrary constant, with units of time.
  double factor; // Numerical factor for calculation of electron number density.
  double omega_drive; // Drive current angular frequency.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct beach_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using non-normalized physical units).
  double epsilon0 = 8.854187817620389850536563031710750260608e-12; // Permittivity of free space.
  double mu0 = 12.56637061435917295385057353311801153679e-7; // Permeability of free space.
  double mass_elc = 9.10938215e-31; // Electron mass.
  double charge_elc = -1.602176487e-19; // Electron charge.

  double Te = 1.0 * (-charge_elc); // Electron temperature (1 eV).
  double J0 = 1.0; // Reference current density (Amps / m^3).
  double omega_p_floor = 0.025; // Plasma frequency of the uniform background (times deltaT).

  // Derived physical quantities (using non-normalized physical units).
  double light_speed = 1.0 / sqrt(mu0 * epsilon0); // Speed of light.
  double vte = sqrt(Te / mass_elc); // Electron thermal velocity.

  // Simulation parameters.
  int Nx = 100; // Cell count (configuration space: x-direction).
  int Nvx = 8; // Cell count (velocity space: vx-direction).
  int Nvy = 8; // Cell count (velocity space: vy-direction).
  double Lx = 1.0; // Domain size (configuration space: x-direction).
  double vx_max = 6.0 * vte; // Domain boundary (velocity space: vx-direction).
  double vy_max = 6.0 * vte; // Domain boundary (velocity space: vy-direction).
  double Lx100 = Lx / 100.0; // Domain size over 100 (x-direction).
  double x_last_edge =
    Lx -
    Lx / 400.0; // Lower edge of the antenna, which reaches the upper boundary (low density side).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double deltaT = Lx100 / light_speed; // Arbitrary constant, with units of time.
  double factor =
    deltaT * deltaT * charge_elc * charge_elc /
    (mass_elc * epsilon0); // Numerical factor for calculation of electron number density.
  double omega_drive = pi / 10.0 / deltaT; // Drive current angular frequency.

  double t_end = 5.0e-9; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct beach_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .Te = Te,
    .J0 = J0,
    .omega_p_floor = omega_p_floor,
    .light_speed = light_speed,
    .vte = vte,
    .Nx = Nx,
    .Nvx = Nvx,
    .Nvy = Nvy,
    .Lx = Lx,
    .vx_max = vx_max,
    .vy_max = vy_max,
    .Lx100 = Lx100,
    .x_last_edge = x_last_edge,
    .poly_order = poly_order,
    .cfl_frac = cfl_frac,
    .deltaT = deltaT,
    .factor = factor,
    .omega_drive = omega_drive,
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

// Electron distribution function: a Maxwellian at rest with the plasma frequency profile (times
// deltaT) on the uniform background. The initial condition and the held background.
void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct beach_ctx *app = ctx;
  double x = xn[0], vx = xn[1], vy = xn[2];

  double pi = app->pi;
  double factor = app->factor;
  double omega_p_floor = app->omega_p_floor;
  double vte = app->vte;

  // Plasma frequency profile (times deltaT), on the uniform background.
  double omegaPdt = 25.0 * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x);
  double ne =
    (omegaPdt * omegaPdt + omega_p_floor * omega_p_floor) / factor; // Electron number density.

  // Set electron distribution function.
  fout[0] = ne / (2.0 * pi * vte * vte) * exp(-(vx * vx + vy * vy) / (2.0 * vte * vte));
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // Set electric field, magnetic field and correction potentials.
  for (int i = 0; i < 8; ++i) {
    fout[i] = 0.0;
  }
}

void
evalAppCurrent(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct beach_ctx *app = ctx;
  double x = xn[0];

  double J0 = app->J0;
  double x_last_edge = app->x_last_edge;
  double omega_drive = app->omega_drive;

  // Applied current (y-direction): the antenna next to the upper boundary.
  double app_y = 0.0;
  if (x > x_last_edge) {
    app_y = -J0 * sin(omega_drive * t);
  }

  // Set applied current.
  fout[0] = 0.0;
  fout[1] = app_y;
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

  struct beach_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);
  int NVY = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvy);

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .app_current = evalAppCurrent,
    .app_current_ctx = &ctx,
    .app_current_evolve = true,

    .bcx = {.lower = {.type = GKYL_FIELD_COPY}, .upper = {.type = GKYL_FIELD_ABSORB}},
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons.
  struct gkyl_vlasov_kinetic_species elc = {
    .lower = {-ctx.vx_max, -ctx.vy_max},
    .upper = {ctx.vx_max, ctx.vy_max},
    .cells = {NVX, NVY},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalElcInit, .ctx_func = &ctx},
    // The initial state is held as the background.
    .background = {.proj_id = GKYL_PROJ_FUNC, .func = evalElcInit, .ctx_func = &ctx},

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Vlasov-Maxwell app.
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 2,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .num_species = 1,
    .species =
      {
        {
          .name = "elc",
          .type = GKYL_SPECIES_VLASOV,
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .kinetic = elc,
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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

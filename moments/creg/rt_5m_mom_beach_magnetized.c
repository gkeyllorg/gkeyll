// Propagation into a plasma wave beach for the 5-moment equations in a magnetic field along the
// direction of propagation: the magnetized counterpart of moments/creg/rt_5m_mom_beach.c with the
// parameters of vlasov/creg/rt_pkpm_beach_1x.c, and the counterpart of
// vlasov/creg/rt_dg_5m_mom_beach_magnetized_1x.c. The plasma frequency omega_p deltaT = 25 (1 -
// x)^5 (deltaT = 0.01 / c) sits on a uniform background with omega_p deltaT = 0.025, and the
// antenna current J_y = -J_0 sin(omega_drive t) on 1 - 1/400 < x < 1 drives a wave with
// omega_drive deltaT = pi / 10 into the density gradient. The external field B_x gives Omega_ce =
// 0.5 omega_drive: the wave splits into its two circular polarizations, with the cutoff of the
// right-handed one at x = 0.612 (omega_p^2 = omega (omega - Omega_ce)) and of the left-handed one
// at x = 0.566 (omega_p^2 = omega (omega + Omega_ce)), and its plane of polarization rotates. J_0
// is such that the wave the antenna radiates to each side in free space has a magnetic field of
// 0.02 B_x. The upper boundary of the field, next to the antenna, is absorbing
// (GKYL_FIELD_ABSORB). The electron fluid (1 eV, HLLC flux) is held about its initial state by the
// applied acceleration (T_e / m_e) d ln n / dx, which acts in the source step of the Strang split
// while the pressure gradient acts in the transport step.
//
// Figures of merit at t = 5e-9 (200 cells, 316 steps): the maximum of |E_perp| = sqrt(E_y^2 +
// E_z^2) is 2.81e5 V/m at x = 0.6275, 1.76 times the amplitude mu_0 c J_0 / 800 the antenna
// radiates to each side in free space; the maxima of |E_y| and |E_z| are 1.34 and 1.18 times that
// amplitude. In the wave E_x reaches 3.2e3 V/m and the density changes by up to 2.7% (at x =
// 0.8075). For x < 0.3 the residual of the hold dominates, as in moments/creg/rt_5m_mom_beach.c:
// |E_x| reaches 69.5 V/m at x = 0.0275 (omega_p dt = 10.3), and the density changes by up to 3.3e-3
// in the cells next to the copy boundary at x = 0 and by at most 4.7e-7 for 0.05 < x < 0.3.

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

struct mom_beach_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using non-normalized physical units).
  double gas_gamma; // Adiabatic index.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double omega_c_frac; // Electron cyclotron frequency over the drive frequency.
  double dB_B0; // Amplitude of the wave the antenna radiates in free space, over B0.
  double omega_p_floor; // Plasma frequency of the uniform background (times deltaT).

  // Derived physical quantities (using non-normalized physical units).
  double light_speed; // Speed of light.
  double B0; // External magnetic field (x-direction).
  double J0; // Antenna current density.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  double Lx100; // Domain size over 100 (x-direction).
  double
    x_last_edge; // Lower edge of the antenna, which reaches the upper boundary (low density side).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  double deltaT; // Arbitrary constant, with units of time.
  double factor; // Numerical factor for calculation of electron number density.
  double omega_drive; // Drive current angular frequency.
};

struct mom_beach_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using non-normalized physical units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double epsilon0 = 8.854187817620389850536563031710750260608e-12; // Permittivity of free space.
  double mu0 = 12.56637061435917295385057353311801153679e-7; // Permeability of free space.
  double mass_elc = 9.10938215e-31; // Electron mass.
  double charge_elc = -1.602176487e-19; // Electron charge.

  double omega_c_frac = 0.5; // Electron cyclotron frequency over the drive frequency.
  double dB_B0 = 0.02; // Amplitude of the wave the antenna radiates in free space, over B0.
  double omega_p_floor = 0.025; // Plasma frequency of the uniform background (times deltaT).

  // Derived physical quantities (using non-normalized physical units).
  double light_speed = 1.0 / sqrt(mu0 * epsilon0); // Speed of light.

  // Simulation parameters.
  int Nx = 200; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double Lx100 = Lx / 100.0; // Domain size over 100 (x-direction).
  double x_last_edge =
    Lx -
    Lx / 400.0; // Lower edge of the antenna, which reaches the upper boundary (low density side).
  double cfl_frac = 0.95; // CFL coefficient.
  double t_end = 5.0e-9; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  double deltaT = Lx100 / light_speed; // Arbitrary constant, with units of time.
  double factor =
    deltaT * deltaT * charge_elc * charge_elc /
    (mass_elc * epsilon0); // Numerical factor for calculation of electron number density.
  double omega_drive = pi / 10.0 / deltaT; // Drive current angular frequency.

  double B0 = omega_c_frac * omega_drive * mass_elc / fabs(charge_elc); // External magnetic field.
  // A current sheet of width Lx - x_last_edge radiates B = mu0 J0 (Lx - x_last_edge) / 2 to each
  // side in free space.
  double J0 = 2.0 * dB_B0 * B0 / (mu0 * (Lx - x_last_edge)); // Antenna current density.

  struct mom_beach_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .omega_c_frac = omega_c_frac,
    .dB_B0 = dB_B0,
    .omega_p_floor = omega_p_floor,
    .light_speed = light_speed,
    .B0 = B0,
    .J0 = J0,
    .Nx = Nx,
    .Lx = Lx,
    .Lx100 = Lx100,
    .x_last_edge = x_last_edge,
    .cfl_frac = cfl_frac,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
    .deltaT = deltaT,
    .factor = factor,
    .omega_drive = omega_drive,
  };

  return ctx;
}

void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct mom_beach_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mass_elc = app->mass_elc;
  double charge_elc = app->charge_elc;

  double factor = app->factor;
  double omega_p_floor = app->omega_p_floor;

  // Plasma frequency profile (times deltaT), on the uniform background.
  double omegaPdt = 25.0 * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x);
  double ne =
    (omegaPdt * omegaPdt + omega_p_floor * omega_p_floor) / factor; // Electron number density.

  double rhoe = mass_elc * ne; // Electron mass density.
  double mome_x = 0.0; // Electron momentum density (x-direction).
  double mome_y = 0.0; // Electron momentum density (y-direction).
  double mome_z = 0.0; // Electron momentum density (z-direction).
  double Ee_tot = ne * (-charge_elc) / (gas_gamma - 1.0); // Electron total energy density.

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
evalElcAppAccel(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct mom_beach_ctx *app = ctx;

  double mass_elc = app->mass_elc;
  double charge_elc = app->charge_elc;
  double omega_p_floor = app->omega_p_floor;

  // Plasma frequency profile (times deltaT) and its derivative.
  double omegaPdt = 25.0 * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x);
  double omegaPdt_x = -125.0 * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x);
  double dlogn_dx =
    2.0 * omegaPdt * omegaPdt_x / (omegaPdt * omegaPdt + omega_p_floor * omega_p_floor);

  // Set applied acceleration: (T_e / m_e) d ln n / dx at T_e = 1 eV holds the initial pressure
  // gradient.
  fout[0] = (-charge_elc / mass_elc) * dlogn_dx;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double Ex = 0.0; // Total electric field (x-direction).
  double Ey = 0.0; // Total electric field (y-direction).
  double Ez = 0.0; // Total electric field (z-direction).

  double Bx = 0.0; // Total magnetic field (x-direction).
  double By = 0.0; // Total magnetic field (y-direction).
  double Bz = 0.0; // Total magnetic field (z-direction).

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

void
evalExternalField(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct mom_beach_ctx *app = ctx;

  double B0 = app->B0;

  // Set external electric and magnetic fields.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = B0;
  fout[4] = 0.0;
  fout[5] = 0.0;
}

void
evalAppCurrent(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct mom_beach_ctx *app = ctx;

  double J0 = app->J0;
  double x_last_edge = app->x_last_edge;
  double omega_drive = app->omega_drive;

  double app_x = 0.0; // Applied current (x-direction).
  double app_y = 0.0;
  double app_z = 0.0; // Applied current (z-direction).

  if (x > x_last_edge) {
    app_y = -J0 * sin(omega_drive * t); // Applied current (y-direction, right).
  } else {
    app_y = 0.0; // Applied current (y-direction, left).
  }

  // Set applied current.
  fout[0] = app_x;
  fout[1] = app_y;
  fout[2] = app_z;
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

  struct mom_beach_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Electron equations.
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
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

    .app_accel = evalElcAppAccel,
    .app_accel_ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Field.
  struct gkyl_moment_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .init = evalFieldInit,
    .ctx = &ctx,
    .ext_em = evalExternalField,
    .ext_em_ctx = &ctx,
    .app_current = evalAppCurrent,
    .app_current_ctx = &ctx,
    .app_current_evolve = true,

    .bcx = {.lower = {.type = GKYL_FIELD_COPY}, .upper = {.type = GKYL_FIELD_ABSORB}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},
    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .cfl_frac = ctx.cfl_frac,

    .num_species = 1,
    .species = {elc},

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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

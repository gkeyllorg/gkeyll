// Propagation into a plasma wave beach with a DG 5-moment (Euler) electron fluid in a magnetic field
// along the direction of propagation and the Maxwell field of the Vlasov app (1x): the magnetized
// counterpart of vlasov/creg/rt_dg_5m_mom_beach_1x.c with the parameters of
// vlasov/creg/rt_pkpm_beach_1x.c, and the counterpart of
// moments/creg/rt_5m_mom_beach_magnetized.c. The plasma frequency falls as omega_p deltaT = 25 (1 -
// x)^5 with deltaT = 0.01 / c, on a uniform background with omega_p deltaT = 0.025, and an antenna
// current J_y = -J_0 sin(omega_drive t) on 1 - 1/400 < x < 1 drives a wave with omega_drive deltaT
// = pi / 10 into the density gradient. The external field B_x gives Omega_ce = 0.5 omega_drive: the
// wave splits into its two circular polarizations, with the cutoff of the right-handed one at x =
// 0.612 (omega_p^2 = omega (omega - Omega_ce)) and of the left-handed one at x = 0.566 (omega_p^2 =
// omega (omega + Omega_ce)), and its plane of polarization rotates. J_0 is such that the wave the
// antenna radiates to each side in free space has a magnetic field of 0.02 B_x. The upper boundary
// of the field, next to the antenna, is absorbing (GKYL_FIELD_ABSORB). The fluid-field coupling is
// the staggered operator split with the implicit fluid-Maxwell source step. The electron fluid (1
// eV, HLLC flux) is held about its initial state, evaluated at the nodes: the app derives the body
// force that holds it, v_te^2 d ln n/dx away from the boundary cells, and subtracts what the
// discretization leaves.
//
// Figures of merit at t = 5e-9 (200 cells, serendipity p1, 1000 steps), from the cell averages: the
// maximum of |E_perp| = sqrt(E_y^2 + E_z^2) is 2.76e5 V/m at x = 0.6275, 1.72 times the amplitude
// mu_0 c J_0 / 800 the antenna radiates to each side in free space; the maxima of |E_y| and |E_z|
// are 1.32 and 1.15 times that amplitude. In the wave E_x reaches 3.3e3 V/m and the density changes
// by up to 3.9% (at x = 0.9175); for x < 0.3 |E_x| is at most 0.039 V/m and the density changes by
// at most 8e-8. On the same cells the PKPM counterpart vlasov/creg/rt_pkpm_beach_1x.c gives 1.74,
// 1.33 and 1.17 times that amplitude, and the finite-volume counterpart (HLLC flux, one value per
// cell instead of two) 1.76, 1.34 and 1.18.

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

struct mom_beach_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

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

struct mom_beach_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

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
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double deltaT = Lx100 / light_speed; // Arbitrary constant, with units of time.
  double factor =
    deltaT * deltaT * charge_elc * charge_elc /
    (mass_elc * epsilon0); // Numerical factor for calculation of electron number density.
  double omega_drive = pi / 10.0 / deltaT; // Drive current angular frequency.

  double B0 = omega_c_frac * omega_drive * mass_elc / fabs(charge_elc); // External magnetic field.
  // A current sheet of width Lx - x_last_edge radiates B = mu0 J0 (Lx - x_last_edge) / 2 to each
  // side in free space.
  double J0 = 2.0 * dB_B0 * B0 / (mu0 * (Lx - x_last_edge)); // Antenna current density.

  double t_end = 5.0e-9; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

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

void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct mom_beach_ctx *app = ctx;
  double x = xn[0];

  double gas_gamma = app->gas_gamma;
  double mass_elc = app->mass_elc;
  double charge_elc = app->charge_elc;
  double factor = app->factor;
  double omega_p_floor = app->omega_p_floor;

  // Plasma frequency profile (times deltaT), on the uniform background.
  double omegaPdt = 25.0 * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x);
  double ne =
    (omegaPdt * omegaPdt + omega_p_floor * omega_p_floor) / factor; // Electron number density.

  // Set electron mass density, momentum density and total energy density (temperature 1 eV).
  fout[0] = mass_elc * ne;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = ne * (-charge_elc) / (gas_gamma - 1.0);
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
  struct mom_beach_ctx *app = ctx;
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

  struct mom_beach_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Field.
  struct gkyl_vlasov_field field = {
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

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electron equations (HLLC fluxes).
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_euler_inp euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_inew(&euler_inp);

  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_euler,
    .init = evalElcInit,
    .ctx = &ctx,
    // The initial state is held as the background, evaluated at the nodes (continuous).
    .background = evalElcInit,
    .background_ctx = &ctx,
    .eval_on_nodes = true,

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

    .num_species = 1,
    .species =
      {
        {
          .name = "elc",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .fluid = elc,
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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

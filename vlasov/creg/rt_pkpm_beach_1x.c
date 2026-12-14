// Propagation into a plasma wave beach with PKPM electrons in a magnetic field along the direction
// of propagation (1x, normalized parallel velocity w = v_par/xi), the magnetized counterpart of
// vlasov/creg/rt_dg_5m_mom_beach_1x.c. The plasma frequency falls as omega_p deltaT = 25 (1 - x)^5
// with deltaT = 0.01 / c, on a uniform background with omega_p deltaT = 0.025, and an antenna
// current J_y = -J_0 sin(omega_drive t) on 1 - 1/400 < x < 1 drives a wave with omega_drive deltaT
// = pi / 10 into the density gradient. The external field B_x gives Omega_ce = 0.5 omega_drive: the
// wave splits into its two circular polarizations, with the cutoff of the right-handed one at x =
// 0.612 (omega_p^2 = omega (omega - Omega_ce)) and of the left-handed one at x = 0.566 (omega_p^2 =
// omega (omega + Omega_ce)), and its plane of polarization rotates. J_0 is such that the wave the
// antenna radiates to each side in free space has a magnetic field of 0.02 B_x, so the magnetic
// unit vector changes in time up to the edge. The upper boundary of the field, next to the antenna,
// is absorbing (GKYL_FIELD_ABSORB). The fluid-field coupling is the staggered operator split with
// the implicit fluid-Maxwell source step, which takes the applied current. LBO self-collisions at
// nu_ee = 0.01 omega_drive act on the electrons. The electrons (1 eV) are held about their initial
// state (the fluid state evaluated at the nodes;
// First_Fourier_Harmonic_Notes/background_density_gradient.tex): the app derives the body force
// along b that holds the parallel pressure gradient, v_te^2 d ln n/dx away from the boundary
// cells, and subtracts what the discretization leaves. Without the hold the pressure gradient
// pushes the electrons until their space charge stops them.
//
// Figures of merit at t = 5e-9 (200 x 8 cells, serendipity p1, 1000 steps), from the cell averages:
// the maximum of |E_perp| = sqrt(E_y^2 + E_z^2) is 2.79e5 V/m at x = 0.6275, 1.74 times the
// amplitude mu_0 c J_0 / 800 the antenna radiates to each side in free space; the maxima of |E_y|
// and |E_z| are 1.33 and 1.17 times that amplitude. |E_perp| stays below 0.7% of its maximum for x
// < 0.466, beyond both cutoffs; for x < 0.3 |E_x| stays below 0.02 V/m and the density changes by
// less than 1e-8; in the wave E_x reaches 3.5e3 V/m. The norm of the first-harmonic blocks of the
// distribution is at most 0.31 of that of F (at x = 0.9225), and 0.21 in the cell at the absorbing
// edge. On the same cells the 5-moment counterpart vlasov/creg/rt_dg_5m_mom_beach_magnetized_1x.c
// gives 1.72, 1.32 and 1.15 times that amplitude for |E_perp|, |E_y| and |E_z|.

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
  double pi;

  // Physical constants (using non-normalized physical units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double Te; // Electron temperature (energy units).
  double omega_c_frac; // Electron cyclotron frequency over the drive frequency.
  double dB_B0; // Amplitude of the wave the antenna radiates in free space, over B0.
  double omega_p_floor; // Plasma frequency of the uniform background (times deltaT).

  // Derived physical quantities (using non-normalized physical units).
  double light_speed; // Speed of light.
  double B0; // External magnetic field (x-direction).
  double J0; // Antenna current density.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: normalized parallel velocity w).
  double Lx; // Domain size (configuration space: x-direction).
  double Lx100; // Domain size over 100 (x-direction).
  double x_last_edge; // Lower edge of the antenna, which reaches the upper boundary.
  double vx_max; // Domain boundary (velocity space: w = v_par/xi).
  int poly_order; // Polynomial order.
  double cfl_frac; // CFL coefficient.

  double deltaT; // Arbitrary constant, with units of time.
  double factor; // Numerical factor for calculation of electron number density.
  double omega_drive; // Drive current angular frequency.
  double nu_ee; // Electron-electron collision frequency.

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
  double pi = M_PI;

  // Physical constants (using non-normalized physical units).
  double epsilon0 = 8.854187817620389850536563031710750260608e-12; // Permittivity of free space.
  double mu0 = 12.56637061435917295385057353311801153679e-7; // Permeability of free space.
  double mass_elc = 9.10938215e-31; // Electron mass.
  double charge_elc = -1.602176487e-19; // Electron charge.

  double Te = 1.602176487e-19; // Electron temperature (1 eV).
  double omega_c_frac = 0.5; // Electron cyclotron frequency over the drive frequency.
  double dB_B0 = 0.02; // Amplitude of the wave the antenna radiates in free space, over B0.
  double omega_p_floor = 0.025; // Plasma frequency of the uniform background (times deltaT).

  // Derived physical quantities (using non-normalized physical units).
  double light_speed = 1.0 / sqrt(mu0 * epsilon0); // Speed of light.

  // Simulation parameters.
  int Nx = 200; // Cell count (configuration space: x-direction).
  int Nvx = 8; // Cell count (velocity space: normalized parallel velocity w).
  double Lx = 1.0; // Domain size (configuration space: x-direction).
  double Lx100 = Lx / 100.0; // Domain size over 100 (x-direction).
  double x_last_edge =
    Lx - Lx / 400.0; // Lower edge of the antenna, which reaches the upper boundary.
  double vx_max = 8.0; // Domain boundary (velocity space: w = v_par/xi).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double deltaT = Lx100 / light_speed; // Arbitrary constant, with units of time.
  double factor =
    deltaT * deltaT * charge_elc * charge_elc /
    (mass_elc * epsilon0); // Numerical factor for calculation of electron number density.
  double omega_drive = pi / 10.0 / deltaT; // Drive current angular frequency.
  double nu_ee = 0.01 * omega_drive; // Electron-electron collision frequency.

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

  struct beach_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .Te = Te,
    .omega_c_frac = omega_c_frac,
    .dB_B0 = dB_B0,
    .omega_p_floor = omega_p_floor,
    .light_speed = light_speed,
    .B0 = B0,
    .J0 = J0,
    .Nx = Nx,
    .Nvx = Nvx,
    .Lx = Lx,
    .Lx100 = Lx100,
    .x_last_edge = x_last_edge,
    .vx_max = vx_max,
    .poly_order = poly_order,
    .cfl_frac = cfl_frac,
    .deltaT = deltaT,
    .factor = factor,
    .omega_drive = omega_drive,
    .nu_ee = nu_ee,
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
evalElcDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct beach_ctx *app = ctx;
  double w = xn[1];

  double pi = app->pi;

  double F = exp(-0.5 * w * w) / sqrt(2.0 * pi); // Normalized Maxwellian in w = v_par/xi.

  // Set normalized electron distribution functions [F, G] (G = (T_perp/T) F = F).
  fout[0] = F;
  fout[1] = F;

  // No first harmonic: the blocks [M0_perp (x, y, z), N_perp (x, y, z)] vanish.
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
evalElcFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct beach_ctx *app = ctx;
  double x = xn[0];

  double mass_elc = app->mass_elc;
  double Te = app->Te;
  double omega_p_floor = app->omega_p_floor;
  double factor = app->factor;

  // Plasma frequency profile (times deltaT), on the uniform background.
  double omegaPdt = 25.0 * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x) * (1.0 - x);
  double ne =
    (omegaPdt * omegaPdt + omega_p_floor * omega_p_floor) / factor; // Electron number density.

  // Set electron fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = mass_elc * ne;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 1.5 * ne * Te;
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
evalExternalFieldInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct beach_ctx *app = ctx;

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

void
evalElcNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct beach_ctx *app = ctx;

  double nu_ee = app->nu_ee;

  // Set electron collision frequency.
  fout[0] = nu_ee;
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

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons.
  struct gkyl_vlasov_kinetic_species elc_kinetic = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalElcDistInit, .ctx_func = &ctx},
    // The initial state is held as the background.
    .background = {.proj_id = GKYL_PROJ_FUNC, .func = evalElcDistInit, .ctx_func = &ctx},

    .collisions = {.collision_id = GKYL_LBO_COLLISIONS, .self_nu = evalElcNu, .self_nu_ctx = &ctx},

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  struct gkyl_vlasov_fluid_species elc_fluid = {
    .init = evalElcFluidInit,
    .ctx = &ctx,
    // The initial state is held as the background, evaluated at the nodes (continuous).
    .background = evalElcFluidInit,
    .background_ctx = &ctx,
    .eval_on_nodes = true,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .ext_em = evalExternalFieldInit,
    .ext_em_ctx = &ctx,

    .app_current = evalAppCurrent,
    .app_current_ctx = &ctx,
    .app_current_evolve = true,

    .bcx = {.lower = {.type = GKYL_FIELD_COPY}, .upper = {.type = GKYL_FIELD_ABSORB}},
  };

  // PKPM app.
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 1,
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
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .type = GKYL_SPECIES_PKPM,
          .kinetic = elc_kinetic,
          .fluid = elc_fluid,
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

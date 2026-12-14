// Electric-field screening by pair creation (special-relativistic Vlasov-Maxwell, 1x1v): the
// setup of Tolman, Philippov and Timokhin (2022, ApJL 933, L37) as adapted in the Gkeyll
// relativistic Vlasov paper. An electron-positron plasma (n = 1 per species, T = mc^2) sits in a
// uniform electric field E0 = 50 while cold pairs (T = 0.1 mc^2) drifting at u = 5 are injected at
// 0.5 per species per unit time. The injected pairs screen the field, which then oscillates at the
// relativistic plasma frequency with an amplitude damped by the fresh pairs spun up at every zero
// crossing. The momentum grid is linear (cell 0.4) near the origin and exponential out to p = 412
// so the particles accelerated during screening (p ~ 2 sqrt(xi)/3 = 330, xi = E0^3/S = 2.5e5) stay
// on the grid. Reference: a Lagrangian k = 0 solution of the same equations (uniform plasma: every
// particle's momentum shifts by q times the integral of E dt, so f is the initial state plus the
// injected pairs, each shifted by that amount, and dE/dt = -J). Figures of merit (16 x 96 cells,
// 7217 steps): with the field magnitude |E| = sqrt(2 W_E / (epsilon_0 Lx)) from the field energy,
// screening at t = 8.42 (reference 8.42, cold-beam estimate (sqrt(n0^2 + S E0) - n0)/S = 8.2), peak
// field 20.24, 12.35 and 9.44 at t = 12.2, 19.5 and 24.8 (reference 20.24, 12.35 and 9.44),
// envelope decay rate 0.0614 (least-squares fit of ln|E| over the first three peaks) against 0.0614
// for the reference and 0.0624 for the PIC fit of Tolman et al. (a = 0.43 xi^-0.47 per t0 = mc/(e
// E0)); |E| tracks the reference to 3e-7 E0 over the run; the injected mass is exact (16.000 per
// species at t = 30).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <limits.h>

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

struct escreen_sr_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_pos; // Positron mass.
  double charge_pos; // Positron charge.

  double n0; // Initial number density of each species.
  double T0; // Initial temperature (units of mc^2).
  double E0; // Initial electric field.
  double n_src; // Pair injection rate (number density per unit time, each species).
  double T_src; // Temperature of the injected pairs (units of mc^2).
  double u_src; // Drift (four-) velocity of the injected pairs (x-direction).

  double perturb; // Relative amplitude of the seeded density modes.
  int num_modes; // Number of seeded density modes.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Npx; // Cell count (momentum space: px-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double px_max; // Domain boundary (momentum space: px-direction).
  double px_lin; // Momentum map: cell size of the linear part of the map at the origin.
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

struct escreen_sr_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_pos = 1.0; // Positron mass.
  double charge_pos = 1.0; // Positron charge.

  double n0 = 1.0; // Initial number density of each species.
  double T0 = 1.0; // Initial temperature (units of mc^2).
  double E0 = 50.0; // Initial electric field.
  double n_src = 0.5; // Pair injection rate (number density per unit time, each species).
  double T_src = 0.1; // Temperature of the injected pairs (units of mc^2).
  double u_src = 5.0; // Drift (four-) velocity of the injected pairs (x-direction).

  double perturb = 1.0e-3; // Relative amplitude of the seeded density modes.
  int num_modes = 4; // Number of seeded density modes.

  // Simulation parameters.
  int Nx = 16; // Cell count (configuration space: x-direction).
  int Npx = 96; // Cell count (momentum space: px-direction).
  double Lx = 1.0; // Domain size (configuration space: x-direction).
  double px_max = 400.0; // Domain boundary (momentum space: px-direction).
  double px_lin = 0.14; // Momentum map: cell size of the linear part of the map at the origin.
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 30.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct escreen_sr_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_pos = mass_pos,
    .charge_pos = charge_pos,
    .n0 = n0,
    .T0 = T0,
    .E0 = E0,
    .n_src = n_src,
    .T_src = T_src,
    .u_src = u_src,
    .perturb = perturb,
    .num_modes = num_modes,
    .Nx = Nx,
    .Npx = Npx,
    .Lx = Lx,
    .px_max = px_max,
    .px_lin = px_lin,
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

// Seeded density modes: sum_j (perturb / j) cos(j k x + 2 pi j 0.3), j = 1 .. num_modes.
static double
density_modes(const struct escreen_sr_ctx *app, double x)
{
  double pi = app->pi;
  double kx = 2.0 * pi / app->Lx;
  double sum = 0.0;
  for (int j = 1; j <= app->num_modes; j++) {
    sum += (app->perturb / j) * cos((j * kx * x) + (2.0 * pi * j * 0.3));
  }
  return sum;
}

// The electric field that balances the seeded charge density through Gauss's law.
static double
field_modes(const struct escreen_sr_ctx *app, double x)
{
  double pi = app->pi;
  double kx = 2.0 * pi / app->Lx;
  double sum = 0.0;
  for (int j = 1; j <= app->num_modes; j++) {
    sum += (app->perturb / j) * sin((j * kx * x) + (2.0 * pi * j * 0.3)) / (j * kx);
  }
  return 2.0 * app->n0 * sum;
}

void
evalElcDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct escreen_sr_ctx *app = ctx;
  double x = xn[0];

  // Electron number density with the seeded modes removed.
  fout[0] = app->n0 * (1.0 - density_modes(app, x));
}

void
evalPosDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct escreen_sr_ctx *app = ctx;
  double x = xn[0];

  // Positron number density with the seeded modes added.
  fout[0] = app->n0 * (1.0 + density_modes(app, x));
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct escreen_sr_ctx *app = ctx;

  // Initial temperature.
  fout[0] = app->T0;
}

void
evalVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // The initial plasma is at rest.
  fout[0] = 0.0;
}

void
evalDensitySource(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct escreen_sr_ctx *app = ctx;

  // Pair injection rate. The LTE projection takes the rest-frame density, so divide by the
  // Lorentz factor of the drift to inject n_src pairs per unit time in the lab frame.
  fout[0] = app->n_src / sqrt(1.0 + (app->u_src * app->u_src));
}

void
evalTempSource(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct escreen_sr_ctx *app = ctx;

  // Temperature of the injected pairs.
  fout[0] = app->T_src;
}

void
evalVDriftSource(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct escreen_sr_ctx *app = ctx;

  // Drift (four-) velocity of the injected pairs.
  fout[0] = app->u_src;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct escreen_sr_ctx *app = ctx;
  double x = xn[0];

  double Ex = app->E0 + field_modes(app, x); // Total electric field (x-direction).

  // Set electric field.
  fout[0] = Ex, fout[1] = 0.0, fout[2] = 0.0;
  // Set magnetic field.
  fout[3] = 0.0, fout[4] = 0.0, fout[5] = 0.0;
  // Set auxiliary fields.
  fout[6] = 0.0, fout[7] = 0.0;
}

void
mapc2p_px(double t, const double *GKYL_RESTRICT vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct escreen_sr_ctx *app = ctx;
  double px_c = vc[0];

  double px_max = app->px_max;
  double px_lin = app->px_lin;
  int Npx = app->Npx;

  // Linear-to-exponential momentum map: cells of size px_lin at the origin, growing
  // exponentially to the domain boundary px_max.
  if (px_c < 0.0) {
    vp[0] = (px_lin * px_c * Npx) - exp(-px_c * log(px_max)) + 1.0;
  } else {
    vp[0] = (px_lin * px_c * Npx) + exp(px_c * log(px_max)) - 1.0;
  }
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

  struct escreen_sr_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NPX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Npx);
  ctx.Npx = NPX; // The momentum map uses the cell count.

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons.
  struct gkyl_vlasov_kinetic_species elc = {
    .model_id = GKYL_MODEL_SR,
    .lower = {-1.0},
    .upper = {1.0},
    .cells = {NPX},
    .mapc2p_vel = {{.mapc2p_vel_func = mapc2p_px, .mapc2p_vel_ctx = &ctx}},

    .num_init = 1,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalElcDensityInit,
        .ctx_density = &ctx,
        .temp = evalTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalVDriftInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
        .use_last_converged = true,
      },

    // Pair injection.
    .source =
      {
        .source_id = GKYL_PROJ_SOURCE,
        .num_sources = 1,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_VLASOV_LTE,
            .density = evalDensitySource,
            .ctx_density = &ctx,
            .temp = evalTempSource,
            .ctx_temp = &ctx,
            .V_drift = evalVDriftSource,
            .ctx_V_drift = &ctx,
            .correct_all_moms = true,
            .use_last_converged = true,
          },
      },

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_LTE},
  };

  // Positrons.
  struct gkyl_vlasov_kinetic_species pos = {
    .model_id = GKYL_MODEL_SR,
    .lower = {-1.0},
    .upper = {1.0},
    .cells = {NPX},
    .mapc2p_vel = {{.mapc2p_vel_func = mapc2p_px, .mapc2p_vel_ctx = &ctx}},

    .num_init = 1,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalPosDensityInit,
        .ctx_density = &ctx,
        .temp = evalTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalVDriftInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
        .use_last_converged = true,
      },

    // Pair injection.
    .source =
      {
        .source_id = GKYL_PROJ_SOURCE,
        .num_sources = 1,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_VLASOV_LTE,
            .density = evalDensitySource,
            .ctx_density = &ctx,
            .temp = evalTempSource,
            .ctx_temp = &ctx,
            .V_drift = evalVDriftSource,
            .ctx_V_drift = &ctx,
            .correct_all_moms = true,
            .use_last_converged = true,
          },
      },

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_LTE},
  };

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Vlasov-Maxwell app.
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
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = elc,
        },
        {
          .name = "pos",
          .charge = ctx.charge_pos,
          .mass = ctx.mass_pos,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = pos,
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

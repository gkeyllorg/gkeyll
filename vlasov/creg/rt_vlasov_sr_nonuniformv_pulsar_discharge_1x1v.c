// Pulsar polar-cap discharge with an adaptive pair source (special-relativistic Vlasov-Maxwell,
// 1x1v), a scaled 1D version of the setup of Chernoglazov, Philippov and Timokhin (2024, ApJL
// 974, L32) without photons: a positron atmosphere 100 exp(-x) held by gravity (acceleration -T
// where the atmosphere density exceeds 0.5) over a magnetospheric pair plasma, electrons with the
// Goldreich-Julian charge density -(1 + 0.8 x/L) and a flow that carries the applied
// super-Goldreich-Julian current J0 = 2 on top of the positron flux, so that E = 0 satisfies
// Gauss's law for the perturbation field and the plasma carries J0 at t = 0. Fixed-function
// boundaries keep the star-side and magnetospheric states in the ghost cells. As the atmosphere
// settles the electron flux can no longer carry J0 and a gap opens above the atmosphere,
// dE/dt = -(j + J0); once particles pass p > 25 (a proxy for curvature-photon emission) each
// species injects pairs at 0.5 (n_e + n_p above the threshold) per unit time, those bred by
// particles moving away from the star drifting at p = 2 and those bred by particles moving toward
// the star at p = -2, with T = 0.2 mc^2 and the rescaled densities smoothed by ten passes of the
// Gaussian filter; the cascade screens the gap into a sustained discharge. The momentum grid is
// linear (cell 0.34) at the origin and exponential out to p = 226. Figures of merit (serendipity
// p2, 256 x 192 cells): as the gap opens the field energy W_E = (epsilon_0/2) int E^2 dx (the
// field-energy diagnostic) reaches 0.754, 2.94 and 8.52 at t = 10, 15 and 20; the cascade starts
// when the electron pair-source rate (integrated source M0) first exceeds 1e-3 per unit time, at
// t = 29.8; 368 pairs per unit area (the time integral of that rate) are created by t = 60, when
// the discharge injects 23.9 pairs per unit time, the electron density above the threshold (p > 25
// after filtering, written as elc_source_M0_adapt) peaks at 1.83 and the gap field at x = 10 is
// -2.27.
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

struct pulsar_sr_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_pos; // Positron mass.
  double charge_pos; // Positron charge.

  double T; // Temperature of the plasma and of the injected pairs (units of mc^2).
  double J0; // Applied current (x-direction).
  double grav; // Strength of gravity (inverse scale height of the atmosphere).
  double n_atm; // Atmosphere density at the star.
  double n_mag; // Positron density of the magnetospheric plasma.
  double v_mag; // Flow velocity of the magnetospheric positrons (units of c).
  double rate_src; // Pair injection rate per unit density above the threshold (each species).
  double p_thresh; // Momentum above which particles breed pairs.
  double f_thresh; // Distribution function below which the threshold moment is not accumulated.
  double u_src; // Drift (four-) velocity of the injected pairs (x-direction).
  int num_filters; // Number of Gaussian filter passes on the rescaled source density.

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

struct pulsar_sr_ctx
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

  double T = 0.2; // Temperature of the plasma and of the injected pairs (units of mc^2).
  double J0 = 2.0; // Applied current (x-direction).
  double grav = 1.0; // Strength of gravity (inverse scale height of the atmosphere).
  double n_atm = 100.0; // Atmosphere density at the star.
  double n_mag = 5.0; // Positron density of the magnetospheric plasma.
  double v_mag = 0.8; // Flow velocity of the magnetospheric positrons (units of c).
  double rate_src = 0.5; // Pair injection rate per unit density above the threshold (each species).
  double p_thresh = 25.0; // Momentum above which particles breed pairs.
  double f_thresh =
    1.0e-3; // Distribution function below which the threshold moment is not accumulated.
  double u_src = 2.0; // Drift (four-) velocity of the injected pairs (x-direction).
  int num_filters = 10; // Number of Gaussian filter passes on the rescaled source density.

  // Simulation parameters.
  int Nx = 256; // Cell count (configuration space: x-direction).
  int Npx = 192; // Cell count (momentum space: px-direction).
  double Lx = 50.0; // Domain size (configuration space: x-direction).
  double px_max = 200.0; // Domain boundary (momentum space: px-direction).
  double px_lin = 0.14; // Momentum map: cell size of the linear part of the map at the origin.
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 60.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct pulsar_sr_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_pos = mass_pos,
    .charge_pos = charge_pos,
    .T = T,
    .J0 = J0,
    .grav = grav,
    .n_atm = n_atm,
    .n_mag = n_mag,
    .v_mag = v_mag,
    .rate_src = rate_src,
    .p_thresh = p_thresh,
    .f_thresh = f_thresh,
    .u_src = u_src,
    .num_filters = num_filters,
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

// Lab-frame positron density: the atmosphere over the magnetospheric plasma.
// The volatile intermediates keep clang from fusing the products and sums into FMAs, so the
// C driver and its Lua twin evaluate the same floating-point operations.
static double
pos_density(const struct pulsar_sr_ctx *app, double x)
{
  volatile double n_atm = app->n_atm * exp(-app->grav * x);
  return n_atm + app->n_mag;
}

// Lab-frame electron density: the positron density plus the Goldreich-Julian charge density
// -(1 + 0.8 x/L), so that Gauss's law holds for the perturbation field E = 0 at t = 0.
static double
elc_density(const struct pulsar_sr_ctx *app, double x)
{
  volatile double gj = (0.8 * x) / app->Lx;
  volatile double n_gj = 1.0 + gj;
  return n_gj + pos_density(app, x);
}

void
evalElcDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pulsar_sr_ctx *app = ctx;
  double x = xn[0];

  // The electron flux carries the applied current on top of the positron flux.
  double n = elc_density(app, x);
  volatile double flux_pos = app->n_mag * app->v_mag;
  volatile double beta = (app->J0 + flux_pos) / n;
  volatile double beta_sq = beta * beta;

  // Rest-frame electron density for the LTE projection.
  fout[0] = n * sqrt(1.0 - beta_sq);
}

void
evalElcVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pulsar_sr_ctx *app = ctx;
  double x = xn[0];

  // The electron flux carries the applied current on top of the positron flux.
  volatile double flux_pos = app->n_mag * app->v_mag;
  volatile double beta = (app->J0 + flux_pos) / elc_density(app, x);
  volatile double beta_sq = beta * beta;

  // Electron drift (four-) velocity.
  fout[0] = beta / sqrt(1.0 - beta_sq);
}

void
evalPosDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pulsar_sr_ctx *app = ctx;
  double x = xn[0];

  // The magnetospheric positron flux is shared with the atmosphere.
  double n = pos_density(app, x);
  volatile double beta = (app->n_mag * app->v_mag) / n;
  volatile double beta_sq = beta * beta;

  // Rest-frame positron density for the LTE projection.
  fout[0] = n * sqrt(1.0 - beta_sq);
}

void
evalPosVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pulsar_sr_ctx *app = ctx;
  double x = xn[0];

  // The magnetospheric positron flux is shared with the atmosphere.
  volatile double beta = (app->n_mag * app->v_mag) / pos_density(app, x);
  volatile double beta_sq = beta * beta;

  // Positron drift (four-) velocity.
  fout[0] = beta / sqrt(1.0 - beta_sq);
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pulsar_sr_ctx *app = ctx;

  // Temperature.
  fout[0] = app->T;
}

void
evalAppliedAccel(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pulsar_sr_ctx *app = ctx;
  double x = xn[0];

  double n_atm = app->n_atm * exp(-app->grav * x);

  // Gravity acts where the atmosphere is denser than 0.5.
  double accel = 0.0;
  if (n_atm > 0.5) {
    accel = -app->grav * app->T;
  }

  fout[0] = accel, fout[1] = 0.0, fout[2] = 0.0;
}

void
evalDensitySource(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pulsar_sr_ctx *app = ctx;

  // Pair injection rate per unit density above the threshold. The LTE projection takes the
  // rest-frame density, so divide by the Lorentz factor of the drift to inject rate_src pairs
  // per unit time in the lab frame.
  volatile double u_sq = app->u_src * app->u_src;
  fout[0] = app->rate_src / sqrt(1.0 + u_sq);
}

void
evalVDriftSourceUp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pulsar_sr_ctx *app = ctx;

  // Drift (four-) velocity of the pairs bred by particles moving away from the star.
  fout[0] = app->u_src;
}

void
evalVDriftSourceLo(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pulsar_sr_ctx *app = ctx;

  // Drift (four-) velocity of the pairs bred by particles moving toward the star.
  fout[0] = -app->u_src;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // Set electric field.
  fout[0] = 0.0, fout[1] = 0.0, fout[2] = 0.0;
  // Set magnetic field.
  fout[3] = 0.0, fout[4] = 0.0, fout[5] = 0.0;
  // Set auxiliary fields.
  fout[6] = 0.0, fout[7] = 0.0;
}

void
evalAppliedCurrent(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pulsar_sr_ctx *app = ctx;

  // Applied current (x-direction).
  fout[0] = app->J0, fout[1] = 0.0, fout[2] = 0.0;
}

void
mapc2p_px(double t, const double *GKYL_RESTRICT vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct pulsar_sr_ctx *app = ctx;
  double px_c = vc[0];

  double px_max = app->px_max;
  double px_lin = app->px_lin;
  int Npx = app->Npx;

  // Linear-to-exponential momentum map: cells of size px_lin at the origin, growing
  // exponentially to the domain boundary px_max.
  volatile double lin = px_lin * px_c * Npx;
  if (px_c < 0.0) {
    volatile double ex = exp(-px_c * log(px_max));
    vp[0] = lin - ex + 1.0;
  } else {
    volatile double ex = exp(px_c * log(px_max));
    vp[0] = lin + ex - 1.0;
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

  struct pulsar_sr_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NPX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Npx);
  ctx.Npx = NPX; // The momentum map uses the cell count.

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons.
  struct gkyl_vlasov_kinetic_species elc = {
    .model_id = GKYL_MODEL_SR,
    .bcx = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
    .app_accel = evalAppliedAccel,
    .app_accel_ctx = &ctx,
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
        .V_drift = evalElcVDriftInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
        .use_last_converged = true,
      },

    // Adaptive pair injection, rescaled by the density above the threshold in both species.
    .source =
      {
        .source_id = GKYL_PROJ_ADAPT_DENSITY_SOURCE,
        // Particles moving away from the star breed outgoing pairs, particles moving
        // toward the star breed pairs that bombard the surface.
        .num_cross_source = 2,
        .source_with = {"pos", "pos"},
        .source_with_v_thresh = {ctx.p_thresh, ctx.p_thresh},
        .source_with_f_thresh = {ctx.f_thresh, ctx.f_thresh},
        .source_with_upper_half = {true, false},
        .source_with_proj = {0, 1},
        .write_source = true,
        .filter = true,
        .num_filters = ctx.num_filters,
        .num_sources = 2,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_VLASOV_LTE,
            .density = evalDensitySource,
            .ctx_density = &ctx,
            .temp = evalTempInit,
            .ctx_temp = &ctx,
            .V_drift = evalVDriftSourceUp,
            .ctx_V_drift = &ctx,
            .correct_all_moms = true,
            .use_last_converged = true,
          },
        .projection[1] =
          {
            .proj_id = GKYL_PROJ_VLASOV_LTE,
            .density = evalDensitySource,
            .ctx_density = &ctx,
            .temp = evalTempInit,
            .ctx_temp = &ctx,
            .V_drift = evalVDriftSourceLo,
            .ctx_V_drift = &ctx,
            .correct_all_moms = true,
            .use_last_converged = true,
          },
      },

    // The LTE moments are left out: the source diagnostics would divide by the zero
    // source before any particle has passed the threshold.
    .num_diag_moments = 2,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1},
  };

  // Positrons.
  struct gkyl_vlasov_kinetic_species pos = {
    .model_id = GKYL_MODEL_SR,
    .bcx = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
    .app_accel = evalAppliedAccel,
    .app_accel_ctx = &ctx,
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
        .V_drift = evalPosVDriftInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
        .use_last_converged = true,
      },

    // Adaptive pair injection, rescaled by the density above the threshold in both species.
    .source =
      {
        .source_id = GKYL_PROJ_ADAPT_DENSITY_SOURCE,
        // Particles moving away from the star breed outgoing pairs, particles moving
        // toward the star breed pairs that bombard the surface.
        .num_cross_source = 2,
        .source_with = {"elc", "elc"},
        .source_with_v_thresh = {ctx.p_thresh, ctx.p_thresh},
        .source_with_f_thresh = {ctx.f_thresh, ctx.f_thresh},
        .source_with_upper_half = {true, false},
        .source_with_proj = {0, 1},
        .write_source = true,
        .filter = true,
        .num_filters = ctx.num_filters,
        .num_sources = 2,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_VLASOV_LTE,
            .density = evalDensitySource,
            .ctx_density = &ctx,
            .temp = evalTempInit,
            .ctx_temp = &ctx,
            .V_drift = evalVDriftSourceUp,
            .ctx_V_drift = &ctx,
            .correct_all_moms = true,
            .use_last_converged = true,
          },
        .projection[1] =
          {
            .proj_id = GKYL_PROJ_VLASOV_LTE,
            .density = evalDensitySource,
            .ctx_density = &ctx,
            .temp = evalTempInit,
            .ctx_temp = &ctx,
            .V_drift = evalVDriftSourceLo,
            .ctx_V_drift = &ctx,
            .correct_all_moms = true,
            .use_last_converged = true,
          },
      },

    // The LTE moments are left out: the source diagnostics would divide by the zero
    // source before any particle has passed the threshold.
    .num_diag_moments = 2,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1},
  };

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .app_current = evalAppliedCurrent,
    .app_current_ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_FIELD_COPY}, .upper = {.type = GKYL_FIELD_COPY}},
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

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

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

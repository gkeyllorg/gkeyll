// Stationary supersonic inflow through the horizon for general relativistic ideal MHD (magnetized
// Michel inflow), gas_gamma = 5/3, with the finite-volume solver (1x, geometric source in two half
// steps around the hyperbolic update), on the slab through the x axis of a Schwarzschild hole of
// mass M = 1 in Cartesian Kerr-Schild coordinates (H = M/x, alpha = (1 + 2H)^(-1/2), beta^x =
// 2H/(1 + 2H), gamma_xx = 1 + 2H, sqrt(gamma) = (1 + 2H)^(1/2)). The gas is the stationary inflow
// of rt_gr_euler_ks_inflow (upstream state at x = 10: rho = 1, p = 0.05, u^x = -0.4) and the field
// is along the flow, sqrt(gamma) B^x = B0 = 0.2: without divergence, current or electric field, it
// exerts no force, and the state is an exact stationary solution of GR MHD with psi = 0. Upstream,
// the Alfven speed along the field (0.185) is below the sound speed (0.272), and both are below
// the flow speed relative to the static observers (0.408; 0.227 relative to the infalling normal
// observers of the chart): every characteristic enters at x = 10 and leaves at x = 1. Domain
// [1, 10], 64 cells, held at the inflow edge (fixed function), copy at x = 1, to t = 20; HLL
// fluxes with GLM cleaning (c_h set each step, no damping), whose correction potential is driven
// by the variation of the lapse along the field (the source of gkyl_gr_mhd_source).
// The state is sqrt(gamma) [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi], momentum index down, field
// index up. Finite-volume GR MHD twin of rt_gr_euler_ks_inflow.
// Figures of merit (64 cells, to t = 20): the cell averages of D differ from the exact ones by
// 1.61e-3 in L1, relative to the L1 norm of the exact D; by the same measure S_x 2.93e-3, tau
// 2.87e-3 and sqrt(gamma) B^x 6.19e-3; max |sqrt(gamma) psi| = 5.4e-3 (2.7e-2 B0), and S_y, S_z,
// B^y, B^z stay zero. The errors halve with the cell count (128 cells: D 7.9e-4, B^x 3.13e-3),
// as in rt_gr_euler_ks_inflow: the stationary state is kept only to first order, because the
// source is split from a hyperbolic step whose second-order corrections do not see the variation
// of the metric across the cell (the residual of one split step is proportional to dt).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_mhd.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct test_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.
  double mass_bh; // Black-hole mass.
  double x_lo; // Lower edge (inside the horizon).
  double x_up; // Upper edge (inflow).
  double rho_up; // Rest-mass density at the upper edge.
  double p_up; // Pressure at the upper edge.
  double ux_up; // Four-velocity u^x at the upper edge.
  double mag0; // Densitized field sqrt(gamma) B^x.
  double kappa; // Entropy constant K, p = K rho^gas_gamma.
  double mdot; // Mass flux, rho u^x = -mdot.
  double bern; // Bernoulli constant, h u_t = -bern.
  double rho_sonic; // Sonic density.
  double x_eval; // Position of the state being evaluated.
  const struct gkyl_wv_eqn *eqn; // Equation object (for the conserved variables).
  const struct gkyl_gr_spacetime *spacetime; // Spacetime (for the conserved variables).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

// Lapse, shift beta^x and gamma_xx on the slab through the x axis of a Schwarzschild hole of mass
// m in Cartesian Kerr-Schild coordinates (H = m/x).
static void
axis_metric(double m, double x, double *lapse, double *shift, double *gxx)
{
  double hh = m / x;
  *gxx = 1.0 + 2.0 * hh;
  *lapse = 1.0 / sqrt(*gxx);
  *shift = 2.0 * hh / *gxx;
}

// Velocity v^x of the Eulerian observer for the four-velocity with u^x (u^y = u^z = 0): u^t is the
// root of g_tt (u^t)^2 + 2 g_tx u^t u^x + g_xx (u^x)^2 = -1 continuous through the horizon.
static double
axis_eulerian_vel(double m, double x, double ux)
{
  double hh = m / x;
  double a = -(1.0 - 2.0 * hh), b = 4.0 * hh * ux, c = (1.0 + 2.0 * hh) * ux * ux + 1.0;
  double ut = 2.0 * c / (-b + sqrt(b * b - 4.0 * a * c));
  double lapse, shift, gxx;
  axis_metric(m, x, &lapse, &shift, &gxx);
  return (ux / ut + shift) / lapse;
}

// Root of an increasing function f in (lo, hi) by bisection.
static double
bisect(double (*f)(double, const void *), const void *ctx, double lo, double hi)
{
  for (int i = 0; i < 100; ++i) {
    double mid = 0.5 * (lo + hi);
    if (f(mid, ctx) < 0.0) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

// Specific enthalpy of the gas on the adiabat at rest-mass density rho.
static double
enthalpy(const struct test_ctx *app, double rho)
{
  return 1.0 +
         app->gas_gamma / (app->gas_gamma - 1.0) * app->kappa * pow(rho, app->gas_gamma - 1.0);
}

// Minus the sonic function Mdot^2/rho^2 - c_s^2 (B/h)^2, increasing through the sonic density.
static double
minus_sonic(double rho, const void *ctx)
{
  const struct test_ctx *app = ctx;
  double h = enthalpy(app, rho);
  double cs2 = app->gas_gamma * app->kappa * pow(rho, app->gas_gamma - 1.0) / h;
  return cs2 * app->bern * app->bern / (h * h) - app->mdot * app->mdot / (rho * rho);
}

// Stationary-flow function (B/h)^2 - Mdot^2/rho^2 - (1 - 2M/x) at rho for x = app->x_eval.
static double
inflow_func(double rho, const void *ctx)
{
  const struct test_ctx *app = ctx;
  double h = enthalpy(app, rho);
  return app->bern * app->bern / (h * h) - app->mdot * app->mdot / (rho * rho) -
         (1.0 - 2.0 * app->mass_bh / app->x_eval);
}

void
evalInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct test_ctx app = *(const struct test_ctx *)ctx;
  double x = xn[0];

  // Supersonic root below the sonic density.
  app.x_eval = x;
  double rho = bisect(inflow_func, &app, 1.0e-8 * app.rho_up, app.rho_sonic);
  double p = app.kappa * pow(rho, app.gas_gamma);
  double vx = axis_eulerian_vel(app.mass_bh, x, -app.mdot / rho);
  double lapse, shift, gxx;
  axis_metric(app.mass_bh, x, &lapse, &shift, &gxx);
  // On the axis gamma = diag(gxx, 1, 1).
  double vel[3] = {vx, 0.0, 0.0}, mag[3] = {app.mag0 / sqrt(gxx), 0.0, 0.0};
  struct gkyl_gr_metric_point mp;
  app.spacetime->metric_point_func(app.spacetime, 0.0, x, 0.0, 0.0, &mp);
  gkyl_wv_gr_mhd_cons_vars(app.eqn, &mp, rho, p, vel, mag, 0.0, fout);
}

struct test_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double mass_bh = 1.0; // Black-hole mass.
  double x_lo = 1.0; // Lower edge (inside the horizon).
  double x_up = 10.0; // Upper edge (inflow).
  double rho_up = 1.0; // Rest-mass density at the upper edge.
  double p_up = 0.05; // Pressure at the upper edge.
  double ux_up = -0.4; // Four-velocity u^x at the upper edge.
  double mag0 = 0.2; // Densitized field sqrt(gamma) B^x.
  double kappa = p_up / pow(rho_up, gas_gamma); // Entropy constant K, p = K rho^gas_gamma.
  double mdot = -rho_up * ux_up; // Mass flux, rho u^x = -mdot.
  double bern =
    (1.0 + gas_gamma / (gas_gamma - 1.0) * p_up / rho_up) *
    sqrt(1.0 - 2.0 * mass_bh / x_up + ux_up * ux_up); // Bernoulli constant, h u_t = -bern.

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 20.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct test_ctx ctx = {
    .gas_gamma = gas_gamma,
    .mass_bh = mass_bh,
    .x_lo = x_lo,
    .x_up = x_up,
    .rho_up = rho_up,
    .p_up = p_up,
    .ux_up = ux_up,
    .mag0 = mag0,
    .kappa = kappa,
    .mdot = mdot,
    .bern = bern,
    .Nx = Nx,
    .cfl_frac = cfl_frac,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
  };

  // Sonic density: the first sign change of minus_sonic above 1e-8 rho_up.
  double rho_hi = ctx.rho_up;
  while (minus_sonic(rho_hi, &ctx) < 0.0) {
    rho_hi = 2.0 * rho_hi;
  }
  ctx.rho_sonic = bisect(minus_sonic, &ctx, 1.0e-8 * ctx.rho_up, rho_hi);

  return ctx;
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

  struct test_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app (before any device object: on GPUs under MPI the
  // communicator selects this rank's device).
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Geometry: Schwarzschild in Cartesian Kerr-Schild coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, ctx.mass_bh, 0.0, 0.0, 0.0, 0.0);

  // Fluid equations.
  struct gkyl_wv_eqn *gr_mhd = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_SR_MHD_RP_HLL,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_alpha = 0.0,
    .use_gpu = app_args.use_gpu,
  });
  ctx.eqn = gr_mhd;
  ctx.spacetime = spacetime;

  struct gkyl_moment_species fluid = {
    .name = "gr_mhd",
    .equation = gr_mhd,

    .init = evalInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {ctx.x_lo},
    .upper = {ctx.x_up},
    .cells = {NX},
    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .cfl_frac = ctx.cfl_frac,
    .spacetime = {.metric = spacetime},

    .num_species = 1,
    .species = {fluid},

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
  gkyl_wv_eqn_release(gr_mhd);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

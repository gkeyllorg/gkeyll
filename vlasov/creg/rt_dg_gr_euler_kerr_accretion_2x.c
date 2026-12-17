// Accretion onto a Kerr black hole of mass M = 1 and spin a = 0.9 for the general relativistic Euler
// equations of an ideal gas, gas_gamma = 5/3, with the DG solver (2x, polynomial order 1, positivity
// limiter, geometric source inside each stage) and the Lax flux with the largest speed in the curved
// coordinates, in the spheroidal chart (r, theta) with parameter a: Kerr-Schild coordinates in which
// the horizon is the surface r = r+ = M + sqrt(M^2 - a^2) = 1.4359, with phi the coordinate of the
// symmetry.
// The grid is logarithmic in r on [1.15, 10] (the inner edge is inside the horizon, where every
// characteristic leaves: copy) and, in theta on [0, pi], finer at the equator than at the poles,
// theta = pi (xi + sin(2 pi xi)/(4 pi)); the edges theta = 0 and pi are the axis. The initial state,
// held at the outer edge (fixed function), is Michel's transonic accretion flow of a Schwarzschild
// hole of the same mass read at the radius r (sonic radius 20, rest-mass density 1 there; p = K
// rho^gas_gamma, r^2 rho u^r = -Mdot, h u_t = -B): it is not a solution of the Kerr spacetime, and
// the flow relaxes to a steady one by t = 100.
// The state is sqrt(gamma) [D, S_r, S_theta, S_phi, tau], momentum index down in the basis of the
// chart. Variant of rt_dg_gr_euler_kerr_accretion_tetrad_2x with the other Riemann solver.
// At t = 100 the rest-mass flux through the cells of each radius, the sum over theta of (alpha v^r -
// beta^r) sqrt(gamma) D dtheta of the cell averages, is -126.58 on average, with (max - min)/|mean|
// over the radii 6.7e-4; sqrt(gamma) S_phi, zero at t = 0 and conserved, stays below 1e-14.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_gr_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct test_ctx {
  // Physical constants (using normalized code units, c = 1).
  double pi; // Pi.
  double gas_gamma; // Adiabatic index.
  double mass_bh; // Black-hole mass.
  double spin_bh; // Black-hole spin parameter a = J / M.
  double r_lo; // Lower edge (inside the horizon).
  double r_up; // Upper edge (inflow).
  double r_sonic; // Sonic radius.
  double rho_sonic; // Rest-mass density at the sonic radius.
  double kappa; // Entropy constant K, p = K rho^gas_gamma.
  double mdot; // Mass flux, r^2 rho u^r = -mdot.
  double bern; // Bernoulli constant, h u_t = -bern.
  double r_eval; // Radius of the state being evaluated.

  // Simulation parameters.
  int Nr; // Cell count (r-direction).
  int Ntheta; // Cell count (theta-direction).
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

// Minus the sonic function Mdot^2/(rho^2 r^4) - c_s^2 (B/h)^2 at the radius app->r_eval,
// increasing through the sonic density.
static double
minus_sonic(double rho, const void *ctx)
{
  const struct test_ctx *app = ctx;
  double h = enthalpy(app, rho);
  double cs2 = app->gas_gamma * app->kappa * pow(rho, app->gas_gamma - 1.0) / h;
  return cs2 * app->bern * app->bern / (h * h) -
         app->mdot * app->mdot / (rho * rho * pow(app->r_eval, 4));
}

// Stationary-flow function (B/h)^2 - Mdot^2/(rho^2 r^4) - (1 - 2M/r) at rho for r = app->r_eval.
static double
flow_func(double rho, const void *ctx)
{
  const struct test_ctx *app = ctx;
  double h = enthalpy(app, rho);
  return app->bern * app->bern / (h * h) -
         app->mdot * app->mdot / (rho * rho * pow(app->r_eval, 4)) -
         (1.0 - 2.0 * app->mass_bh / app->r_eval);
}

// Rest-mass density of the supersonic branch of the flow at the radius r.
static double
michel_rho(const struct test_ctx *ctx, double r)
{
  struct test_ctx app = *ctx;
  app.r_eval = r;
  // Sonic density of this radius.
  double rho_hi = app.rho_sonic, rho_lo = app.rho_sonic;
  while (minus_sonic(rho_hi, &app) < 0.0) {
    rho_hi = 2.0 * rho_hi;
  }
  while (minus_sonic(rho_lo, &app) > 0.0) {
    rho_lo = 0.5 * rho_lo;
  }
  double rho_s = bisect(minus_sonic, &app, rho_lo, rho_hi);

  // Supersonic root below the sonic density.
  return bisect(flow_func, &app, 1.0e-14 * rho_s, rho_s);
}

void
evalInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  const struct test_ctx *app = ctx;
  double gas_gamma = app->gas_gamma, mass_bh = app->mass_bh;
  double r = xn[0];
  double sin_th = sin(xn[1]);

  double rho = michel_rho(app, r);
  double p = app->kappa * pow(rho, gas_gamma);
  double ur = -app->mdot / (rho * r * r);

  // Velocity v^r of the Eulerian observer: u^t is the root of g_tt (u^t)^2 + 2 g_tr u^t u^r +
  // g_rr (u^r)^2 = -1 continuous through the horizon.
  double hh = mass_bh / r;
  double grr = 1.0 + 2.0 * hh;
  double a = -(1.0 - 2.0 * hh), b = 4.0 * hh * ur, c = grr * ur * ur + 1.0;
  double ut = 2.0 * c / (-b + sqrt(b * b - 4.0 * a * c));
  double vr = (ur / ut + 2.0 * hh / grr) * sqrt(grr);

  // Conserved state sqrt(gamma) [D, S_r, S_theta, S_phi, tau].
  double lorentz = 1.0 / sqrt(1.0 - grr * vr * vr);
  double rhw2 = (rho + gas_gamma / (gas_gamma - 1.0) * p) * lorentz * lorentz;
  double sqrt_det = r * r * sin_th * sqrt(grr);
  fout[0] = sqrt_det * rho * lorentz;
  fout[1] = sqrt_det * rhw2 * grr * vr;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = sqrt_det * (rhw2 - p - rho * lorentz);
}

// Radius of the computational coordinate xi in [0, 1]: r = r_lo (r_up/r_lo)^xi.
void
mapc2p_pos_r(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  const struct test_ctx *app = ctx;
  xp[0] = app->r_lo * pow(app->r_up / app->r_lo, xc[0]);
}

// Polar angle of the computational coordinate xi in [0, 1], finer at the equator than at the
// poles: theta = pi (xi + sin(2 pi xi)/(4 pi)).
void
mapc2p_pos_theta(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  const struct test_ctx *app = ctx;
  xp[0] = app->pi * (xc[0] + 0.5 * sin(2.0 * app->pi * xc[0]) / (2.0 * app->pi));
}

struct test_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double pi = M_PI; // Pi.
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double mass_bh = 1.0; // Black-hole mass.
  double spin_bh = 0.9; // Black-hole spin parameter a = J / M.
  double r_lo = 1.15; // Lower edge (inside the horizon).
  double r_up = 10.0; // Upper edge (inflow).
  double r_sonic = 20.0; // Sonic radius.
  double rho_sonic = 1.0; // Rest-mass density at the sonic radius.
  double u2_sonic =
    mass_bh / (2.0 * r_sonic); // Square of the four-velocity u^r at the sonic radius.
  double cs2_sonic =
    u2_sonic / (1.0 - 3.0 * u2_sonic); // Square of the sound speed at the sonic radius.
  double kappa = cs2_sonic / (gas_gamma - cs2_sonic * gas_gamma / (gas_gamma - 1.0)) /
                 pow(rho_sonic, gas_gamma - 1.0); // Entropy constant K, p = K rho^gas_gamma.
  double mdot = r_sonic * r_sonic * rho_sonic * sqrt(u2_sonic); // Mass flux, r^2 rho u^r = -mdot.
  double bern = (1.0 + gas_gamma / (gas_gamma - 1.0) * kappa * pow(rho_sonic, gas_gamma - 1.0)) *
                sqrt(1.0 - 3.0 * u2_sonic); // Bernoulli constant, h u_t = -bern.

  // Simulation parameters.
  int Nr = 32; // Cell count (r-direction).
  int Ntheta = 16; // Cell count (theta-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 100.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct test_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .mass_bh = mass_bh,
    .spin_bh = spin_bh,
    .r_lo = r_lo,
    .r_up = r_up,
    .r_sonic = r_sonic,
    .rho_sonic = rho_sonic,
    .kappa = kappa,
    .mdot = mdot,
    .bern = bern,
    .Nr = Nr,
    .Ntheta = Ntheta,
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

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Spacetime: a black hole in Kerr-Schild coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, ctx.mass_bh, ctx.spin_bh, 0.0, 0.0, 0.0);

  // Fluid equations.
  struct gkyl_wv_eqn *gr_euler = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_EULER_RP_LAX,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = gr_euler,
    .init = evalInit,
    .ctx = &ctx,
    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
  };

  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {0.0, 0.0},
    .upper = {1.0, 1.0},
    .cells = {NR, NTHETA},

    // Geometry: the chart, the mapping of the grid and the kind of its edges.
    .geometry =
      {
        .chart = GKYL_CHART_SPHEROIDAL,
        .spheroidal_parameter = ctx.spin_bh,
        // Computational coordinates (xi, eta) in [0, 1]^2 to the coordinates of the chart.
        .mapc2p_pos[0] = {.mapc2p_pos_func = mapc2p_pos_r, .mapc2p_pos_ctx = &ctx},
        .mapc2p_pos[1] = {.mapc2p_pos_func = mapc2p_pos_theta, .mapc2p_pos_ctx = &ctx},
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_AXIS, .upper = GKYL_TOPOLOGY_AXIS},
          },
      },

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .spacetime = {.metric = spacetime},

    .num_species = 1,
    .species = {{.name = "gr_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

    .skip_field = true,

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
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
  gkyl_wv_eqn_release(gr_euler);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

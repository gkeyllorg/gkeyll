// Transonic spherical accretion onto a Schwarzschild black hole of mass M = 1 for the general
// relativistic Euler equations of an ultra-relativistic gas, p = (gas_gamma - 1) e, gas_gamma = 4/3,
// with the DG solver (2x, polynomial order 1, positivity limiter, geometric source inside each
// stage) and the Lax flux with the largest speed in the curved coordinates, in the spherical chart
// (r, theta) of Kerr-Schild coordinates (alpha = (1 + 2M/r)^(-1/2), beta^r = 2M/(r + 2M), gamma_rr =
// 1 + 2M/r, sqrt(gamma) = r^2 sin(theta) sqrt(gamma_rr)).
// With n = e^(1/gas_gamma), stationary spherical flow conserves r^2 n u^r = -Ndot and n^(gas_gamma -
// 1) u_t = -B, with u_t^2 = 1 - 2M/r + (u^r)^2 (the flow of F. C. Michel (1972), "Accretion of
// matter by condensed objects", Astrophysics and Space Science 15 (1): 153-160, for this gas). The
// sound speed is sqrt(gas_gamma - 1), so the sonic point, where (u^r)^2 = M/(2r) = (gas_gamma -
// 1)/(3 gas_gamma - 2), is at r = 3M for every accretion rate; e = 1 there, and the flow is subsonic
// outside it and supersonic inside: the state at r is the root n of (B/n^(gas_gamma - 1))^2 -
// Ndot^2/(n^2 r^4) - (1 - 2M/r) above the sonic value of that radius for r > 3M and below it for r <
// 3M (bisection). The grid is logarithmic in r on [1.0, 10] and, in theta on [0, pi], finer at the
// equator than at the poles, theta = pi (xi + sin(2 pi xi)/(4 pi)); the edges theta = 0 and pi are
// the axis; the inner edge is inside the horizon (r = 2), where every characteristic leaves (copy),
// and the outer edge holds the exact state (fixed function); to t = 60.
// The state is sqrt(gamma) [E, S_r, S_theta, S_phi], momentum index down in the basis of the chart.
// Variant of rt_dg_gr_ultra_rel_euler_sph_michel_tetrad_2x with the other Riemann solver.
// At t = 60 the L1 difference between the cell averages and the cell averages of the exact solution,
// over the L1 norm of the latter (weights dr dtheta), is 1.2e-4 (sqrt(gamma) E) and 1.2e-4
// (sqrt(gamma) S_r), and the same to two digits over the cells next to the axis alone. The cell
// average of S_theta / r stays below 1e-13 of that of S_r.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>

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
  double r_lo; // Lower edge (inside the horizon).
  double r_up; // Upper edge (inflow).
  double r_sonic; // Sonic radius.
  double ndot; // Flux of n = e^(1/gas_gamma), r^2 n u^r = -ndot.
  double bern; // Bernoulli constant, n^(gas_gamma - 1) u_t = -bern.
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

// Stationary-flow function (B/n^(gas_gamma - 1))^2 - Ndot^2/(n^2 r^4) - (1 - 2M/r) at n for r =
// app->r_eval, increasing up to the sonic value of this radius and decreasing above it.
static double
flow_func(double n, const void *ctx)
{
  const struct test_ctx *app = ctx;
  return app->bern * app->bern / pow(n, 2.0 * app->gas_gamma - 2.0) -
         app->ndot * app->ndot / (n * n * pow(app->r_eval, 4)) -
         (1.0 - 2.0 * app->mass_bh / app->r_eval);
}

static double
minus_flow_func(double n, const void *ctx)
{
  return -flow_func(n, ctx);
}

// n = e^(1/gas_gamma) of the transonic flow at the radius r.
static double
michel_n(const struct test_ctx *ctx, double r)
{
  struct test_ctx app = *ctx;
  app.r_eval = r;
  double n_s = pow(
    app.ndot * app.ndot / ((app.gas_gamma - 1.0) * app.bern * app.bern * pow(r, 4)),
    1.0 / (4.0 - 2.0 * app.gas_gamma)
  );

  // Supersonic root below the sonic value inside the sonic radius.
  if (r < app.r_sonic) {
    return bisect(flow_func, &app, 1.0e-14 * n_s, n_s);
  }

  // Subsonic root above the sonic value outside it.
  double n_hi = 2.0 * n_s;
  while (flow_func(n_hi, &app) > 0.0) {
    n_hi = 2.0 * n_hi;
  }
  return bisect(minus_flow_func, &app, n_s, n_hi);
}

void
evalInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  const struct test_ctx *app = ctx;
  double gas_gamma = app->gas_gamma, mass_bh = app->mass_bh;
  double r = xn[0];
  double sin_th = sin(xn[1]);

  double n = michel_n(app, r);
  double e = pow(n, gas_gamma);
  double ur = -app->ndot / (n * r * r);

  // u^t is the root of g_tt (u^t)^2 + 2 g_tr u^t u^r + g_rr (u^r)^2 = -1 continuous through the
  // horizon; the Lorentz factor of the Eulerian observer is alpha u^t and u_r = g_tr u^t + g_rr u^r.
  double hh = mass_bh / r;
  double grr = 1.0 + 2.0 * hh;
  double a = -(1.0 - 2.0 * hh), b = 4.0 * hh * ur, c = grr * ur * ur + 1.0;
  double ut = 2.0 * c / (-b + sqrt(b * b - 4.0 * a * c));
  double lorentz = ut / sqrt(grr);
  double ur_cov = 2.0 * hh * ut + grr * ur;

  // Conserved state sqrt(gamma) [E, S_r, S_theta, S_phi].
  double sqrt_det = r * r * sin_th * sqrt(grr);
  fout[0] = sqrt_det * (gas_gamma * e * lorentz * lorentz - (gas_gamma - 1.0) * e);
  fout[1] = sqrt_det * gas_gamma * e * lorentz * ur_cov;
  fout[2] = 0.0;
  fout[3] = 0.0;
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
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.
  double mass_bh = 1.0; // Black-hole mass.
  double r_lo = 1.0; // Lower edge (inside the horizon).
  double r_up = 10.0; // Upper edge (inflow).
  double e_sonic = 1.0; // Rest-frame energy density at the sonic radius.
  double u2_sonic = (gas_gamma - 1.0) /
                    (3.0 * gas_gamma - 2.0); // Square of the four-velocity u^r at the sonic radius.
  double r_sonic = mass_bh / (2.0 * u2_sonic); // Sonic radius.
  double n_sonic = pow(e_sonic, 1.0 / gas_gamma); // n = e^(1/gas_gamma) at the sonic radius.
  double ndot = r_sonic * r_sonic * n_sonic * sqrt(u2_sonic); // Flux of n, r^2 n u^r = -ndot.
  double bern = pow(n_sonic, gas_gamma - 1.0) *
                sqrt(1.0 - 3.0 * u2_sonic); // Bernoulli constant, n^(gas_gamma - 1) u_t = -bern.

  // Simulation parameters.
  int Nr = 32; // Cell count (r-direction).
  int Ntheta = 16; // Cell count (theta-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 60.0; // Final simulation time.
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
    .r_lo = r_lo,
    .r_up = r_up,
    .r_sonic = r_sonic,
    .ndot = ndot,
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
    gkyl_gr_blackhole_new(false, ctx.mass_bh, 0.0, 0.0, 0.0, 0.0);

  // Fluid equations.
  struct gkyl_wv_eqn *gr_ultra_rel_euler =
    gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){
      .gas_gamma = ctx.gas_gamma,
      .rp_type = WV_GR_ULTRA_REL_EULER_RP_LAX,
      .use_gpu = app_args.use_gpu,
    });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = gr_ultra_rel_euler,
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
        .chart = GKYL_CHART_SPH,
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
    .species = {{.name = "gr_ultra_rel_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(gr_ultra_rel_euler);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

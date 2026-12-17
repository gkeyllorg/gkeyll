// Transonic spherical accretion onto a Schwarzschild black hole of mass M = 1 for the general
// relativistic Euler equations of an ultra-relativistic gas, p = (gas_gamma - 1) e, gas_gamma =
// 4/3, with the DG solver (2x, polynomial order 1, positivity limiter, geometric source inside each
// stage) and the Lax flux with the largest speed in the curved coordinates, on a grid mapped
// (mapc2p) into the cylindrical chart (R, Z) of Kerr-Schild coordinates, with r = sqrt(R^2 + Z^2)
// (alpha = (1 + 2M/r)^(-1/2), beta^R = 2M R/(r (r + 2M)), beta^Z = 2M Z/(r (r + 2M)) and dl^2 =
// dR^2 + dZ^2 + R^2 dphi^2 + (2M/r) dr^2, so sqrt(gamma) = R sqrt(1 + 2M/r)).
// With n = e^(1/gas_gamma), stationary spherical flow conserves r^2 n u^r = -Ndot and n^(gas_gamma
// - 1) u_t = -B, with u_t^2 = 1 - 2M/r + (u^r)^2 (the flow of F. C. Michel (1972), "Accretion of
// matter by condensed objects", Astrophysics and Space Science 15 (1): 153-160, for this gas). The
// sound speed is sqrt(gas_gamma - 1), so the sonic point, where (u^r)^2 = M/(2r) = (gas_gamma -
// 1)/(3 gas_gamma - 2), is at r = 3M for every accretion rate; e = 1 there, and the flow is
// subsonic outside it and supersonic inside: the state at r is the root n of (B/n^(gas_gamma -
// 1))^2 - Ndot^2/(n^2 r^4) - (1 - 2M/r) above the sonic value of that radius for r > 3M and below
// it for r < 3M (bisection).
// The map takes the computational square (xi, eta) in [0, 1]^2, along the ray at the polar angle
// theta = pi (1 - eta), to the radius r_in (rho_out/r_in)^xi, with rho_out the distance along the
// ray to the curve R^8 + Z^8 = L^8: the inner edge xi = 0 is the circle r = r_in = 1.8, inside the
// horizon (r = 2), and the outer edge xi = 1 is the square of half width L = 10 with rounded
// corners. The edges eta = 0 and 1 are the axis; at the inner edge every characteristic leaves
// (copy), and the outer edge holds the exact state (fixed function); to t = 60.
// The state is sqrt(gamma) [E, S_R, S_Z, S_phi], momentum index down in the basis of the chart (S_R
// = S_r R/r and S_Z = S_r Z/r for the radial flow). Variant of
// rt_dg_gr_ultra_rel_euler_sph_michel_2x on a grid mapped into the cylindrical chart.
// At t = 60 the L1 difference between the cell averages and those of frame 0, over the L1 norm of
// the latter (weights d xi d eta), is 3.8e-4 (sqrt(gamma) E), 1.9e-3 (sqrt(gamma) S_R) and 3.4e-3
// (sqrt(gamma) S_Z), and 2.5e-3 for sqrt(gamma) E over the cells next to the axis alone; with
// 64 x 32 cells the three figures are 7.1e-5, 2.8e-4 and 4.8e-4. sqrt(gamma) S_phi stays 0.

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
  double r_in; // Radius of the inner edge (inside the horizon).
  double half_width; // Half width L of the outer edge, R^q + Z^q = L^q.
  double edge_exponent; // Exponent q of the outer edge (an even integer, for a smooth map).
  double r_sonic; // Sonic radius.
  double ndot; // Flux of n = e^(1/gas_gamma), r^2 n u^r = -ndot.
  double bern; // Bernoulli constant, n^(gas_gamma - 1) u_t = -bern.
  double r_eval; // Radius of the state being evaluated.

  // Simulation parameters.
  int Nxi; // Cell count (xi-direction).
  int Neta; // Cell count (eta-direction).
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
  double R = xn[0], Z = xn[1];
  double r = sqrt(R * R + Z * Z);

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

  // Conserved state sqrt(gamma) [E, S_R, S_Z, S_phi], with S_R = S_r R/r and S_Z = S_r Z/r and
  // sqrt(gamma) = R sqrt(gamma_rr) in the cylindrical chart.
  double sqrt_det = R * sqrt(grr);
  double s_r = gas_gamma * e * lorentz * ur_cov;
  fout[0] = sqrt_det * (gas_gamma * e * lorentz * lorentz - (gas_gamma - 1.0) * e);
  fout[1] = sqrt_det * s_r * R / r;
  fout[2] = sqrt_det * s_r * Z / r;
  fout[3] = 0.0;
}

// Horizon-conforming map: the computational coordinates (xi, eta) in [0, 1]^2 to the coordinates
// (R, Z) of the cylindrical chart, on the ray at the polar angle theta = pi (1 - eta) from the Z
// axis (eta = 0 on the negative Z axis, so that the map keeps the orientation), at the radius
// r_in (rho_out/r_in)^xi, with rho_out = L (sin^q(theta) + cos^q(theta))^(-1/q) the distance along
// the ray to the curve R^q + Z^q = L^q. The edge xi = 0 is the circle r = r_in and the edge xi = 1
// the half of that curve with R >= 0, the square |R|, |Z| <= L with rounded corners.
void
mapc2p(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  const struct test_ctx *app = ctx;
  double theta = app->pi * (1.0 - xc[1]);
  double sin_th = sin(theta), cos_th = cos(theta);
  double q = app->edge_exponent;
  double rho_out = app->half_width / pow(pow(sin_th, q) + pow(cos_th, q), 1.0 / q);
  double rho = app->r_in * pow(rho_out / app->r_in, xc[0]);
  xp[0] = rho * sin_th;
  xp[1] = rho * cos_th;
}

struct test_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double pi = M_PI; // Pi.
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.
  double mass_bh = 1.0; // Black-hole mass.
  double r_in = 1.8; // Radius of the inner edge (inside the horizon).
  double half_width = 10.0; // Half width L of the outer edge, R^q + Z^q = L^q.
  double edge_exponent = 8.0; // Exponent q of the outer edge (an even integer, for a smooth map).
  double e_sonic = 1.0; // Rest-frame energy density at the sonic radius.
  double u2_sonic = (gas_gamma - 1.0) /
                    (3.0 * gas_gamma - 2.0); // Square of the four-velocity u^r at the sonic radius.
  double r_sonic = mass_bh / (2.0 * u2_sonic); // Sonic radius.
  double n_sonic = pow(e_sonic, 1.0 / gas_gamma); // n = e^(1/gas_gamma) at the sonic radius.
  double ndot = r_sonic * r_sonic * n_sonic * sqrt(u2_sonic); // Flux of n, r^2 n u^r = -ndot.
  double bern = pow(n_sonic, gas_gamma - 1.0) *
                sqrt(1.0 - 3.0 * u2_sonic); // Bernoulli constant, n^(gas_gamma - 1) u_t = -bern.

  // Simulation parameters.
  int Nxi = 32; // Cell count (xi-direction).
  int Neta = 16; // Cell count (eta-direction).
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
    .r_in = r_in,
    .half_width = half_width,
    .edge_exponent = edge_exponent,
    .r_sonic = r_sonic,
    .ndot = ndot,
    .bern = bern,
    .Nxi = Nxi,
    .Neta = Neta,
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

  int NXI = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nxi);
  int NETA = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Neta);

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
    .cells = {NXI, NETA},

    // Geometry: the chart, the mapping of the grid and the kind of its edges.
    .geometry =
      {
        .chart = GKYL_CHART_CYL,
        // Computational coordinates (xi, eta) in [0, 1]^2 to the coordinates (R, Z) of the chart.
        .mapc2p = mapc2p,
        .c2p_ctx = &ctx,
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

// Stationary supersonic inflow through the horizon for the general relativistic Euler equations of
// an ultra-relativistic gas, p = (gas_gamma - 1) e, gas_gamma = 4/3, with the DG solver (1x,
// polynomial order 1, positivity limiter, geometric source inside each stage) and the Lax flux with
// the largest speed in the curved coordinates, on the slab through the x axis of a Schwarzschild
// hole of mass M = 1 in Cartesian Kerr-Schild coordinates (the metric of the axis, independent of y
// and z: with H = M/x, alpha = (1 + 2H)^(-1/2), beta^x = 2H/(1 + 2H), gamma_xx = 1 + 2H, sqrt(-g) =
// 1). With n = e^(1/gas_gamma), stationary flow conserves n u^x = -Ndot and n^(gas_gamma - 1) u_t =
// -B, with u_t^2 = 1 - 2M/x + (u^x)^2; the state at x is the root n in (0, n_s) of (B/n^(gas_gamma
// - 1))^2 - Ndot^2/n^2 - (1 - 2M/x), n_s the sonic value (bisection). Upstream state at x = 10: e =
// 1, u^x = -0.8. The flow is supersonic everywhere and crosses the horizon x = 2; domain [1, 10],
// 64 cells, held at the inflow edge (fixed function), copy at x = 1 (every characteristic leaves
// there), to t = 20. The state is sqrt(gamma) [E, S_x, S_y, S_z], momentum index down. Variant of
// rt_dg_gr_ultra_rel_euler_ks_inflow_tetrad_1x with the other Riemann solver; DG twin of
// moments/creg/rt_gr_ultra_rel_ks_inflow.c. Figures of merit (64 cells, polynomial order 1, to t =
// 20): the cell averages of E differ from the exact ones by 3.29e-6 in L1, relative to the L1 norm
// of the exact E; by the same measure S_x 4.12e-6. The finite-volume twin on the same 64 cells
// gives 1.78e-3 for E.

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
  double gas_gamma; // Adiabatic index.
  double mass_bh; // Black-hole mass.
  double x_lo; // Lower edge (inside the horizon).
  double x_up; // Upper edge (inflow).
  double e_up; // Rest-frame energy density at the upper edge.
  double ux_up; // Four-velocity u^x at the upper edge.
  double ndot; // Flux of n = e^(1/gas_gamma), n u^x = -ndot.
  double bern; // Bernoulli constant, n^(gas_gamma - 1) u_t = -bern.
  double n_sonic; // Sonic value of n.
  double x_eval; // Position of the state being evaluated.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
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

// Conserved state sqrt(gamma) [E, S_x, S_y, S_z] of e, p and v^x with gamma_xx = gxx.
static void
cons_state(double gas_gamma, double gxx, double e, double p, double vx, double *q)
{
  double lorentz = 1.0 / sqrt(1.0 - gxx * vx * vx);
  double ew2 = (e + p) * lorentz * lorentz;
  double sqrt_det = sqrt(gxx);
  q[0] = sqrt_det * (ew2 - p);
  q[1] = sqrt_det * ew2 * gxx * vx;
  q[2] = 0.0;
  q[3] = 0.0;
}

// Stationary-flow function (B/n^(gas_gamma - 1))^2 - Ndot^2/n^2 - (1 - 2M/x) at n for
// x = app->x_eval.
static double
inflow_func(double n, const void *ctx)
{
  const struct test_ctx *app = ctx;
  double ht = pow(n, app->gas_gamma - 1.0);
  return app->bern * app->bern / (ht * ht) - app->ndot * app->ndot / (n * n) -
         (1.0 - 2.0 * app->mass_bh / app->x_eval);
}

void
evalInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct test_ctx app = *(const struct test_ctx *)ctx;
  double x = xn[0];

  // Supersonic root below the sonic value.
  app.x_eval = x;
  double n = bisect(inflow_func, &app, 1.0e-8 * pow(app.e_up, 1.0 / app.gas_gamma), app.n_sonic);
  double e = pow(n, app.gas_gamma);
  double vx = axis_eulerian_vel(app.mass_bh, x, -app.ndot / n);
  double lapse, shift, gxx;
  axis_metric(app.mass_bh, x, &lapse, &shift, &gxx);
  cons_state(app.gas_gamma, gxx, e, (app.gas_gamma - 1.0) * e, vx, fout);
}

struct test_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.
  double mass_bh = 1.0; // Black-hole mass.
  double x_lo = 1.0; // Lower edge (inside the horizon).
  double x_up = 10.0; // Upper edge (inflow).
  double e_up = 1.0; // Rest-frame energy density at the upper edge.
  double ux_up = -0.8; // Four-velocity u^x at the upper edge.
  double ndot = -pow(e_up, 1.0 / gas_gamma) * ux_up; // Flux of n = e^(1/gas_gamma), n u^x = -ndot.
  double bern = pow(e_up, (gas_gamma - 1.0) / gas_gamma) *
                sqrt(
                  1.0 - 2.0 * mass_bh / x_up + ux_up * ux_up
                ); // Bernoulli constant, n^(gas_gamma - 1) u_t = -bern.
  double n_sonic = pow(
    (gas_gamma - 1.0) * bern * bern / (ndot * ndot), 1.0 / (2.0 * gas_gamma - 4.0)
  ); // Sonic value of n.

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 20.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct test_ctx ctx = {
    .gas_gamma = gas_gamma,
    .mass_bh = mass_bh,
    .x_lo = x_lo,
    .x_up = x_up,
    .e_up = e_up,
    .ux_up = ux_up,
    .ndot = ndot,
    .bern = bern,
    .n_sonic = n_sonic,
    .Nx = Nx,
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

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Geometry: Schwarzschild in Cartesian Kerr-Schild coordinates.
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

    .cdim = 1,
    .vdim = 0,
    .lower = {ctx.x_lo},
    .upper = {ctx.x_up},
    .cells = {NX},
    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .spacetime = {.metric = spacetime},

    .num_species = 1,
    .species = {{.name = "gr_ultra_rel_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

    .skip_field = true,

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
  gkyl_wv_eqn_release(gr_ultra_rel_euler);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

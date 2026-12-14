// Non-zero tangential velocity Riemann problem for the general relativistic Euler equations, assuming an ultra-relativistic equation of state.
// Input parameters taken from the initial conditions in Figure 3 (Riemann problem 1), from the article:
// P. Mach and M. Piętka (2010), "Exact solution of the hydrodynamical Riemann problem with nonzero tangential velocities and the ultrarelativistic equation of state",
// Physical Review E, Volume 81 (4): 046313.
// https://arxiv.org/abs/0905.0349
// Uses the Lax flux with the largest speed in the curved coordinates.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>
#include <gkyl_gr_minkowski.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct ultra_rel_shock_ctx {
  struct gkyl_wv_eqn *equation; // Equation object (builds the initial state).
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.

  double el; // Left fluid rest-frame energy density.
  double ul; // Left fluid normal velocity.
  double vl; // Left fluid tangential velocity.

  double er; // Right fluid rest-frame energy density.
  double ur; // Right fluid normal velocity.
  double vr; // Right fluid tangential velocity.

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime;

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct ultra_rel_shock_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.

  double el = 1.0; // Left fluid rest-frame energy density.
  double ul = 0.5; // Left fluid normal velocity.
  double vl = 1.0 / 3.0; // Left fluid tangential velocity.

  double er = 20.0; // Right fluid rest-frame energy density.
  double ur = 0.5; // Right fluid normal velocity.
  double vr = 0.5; // Right fluid tangential velocity.

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);

  // Simulation parameters.
  int Nx = 4096; // Cell count (x-direction).
  double Lx = 2.0; // Domain size (x-direction).
  double cfl_frac = 0.95; // CFL coefficient.

  double t_end = 1.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct ultra_rel_shock_ctx ctx = {
    .gas_gamma = gas_gamma,
    .el = el,
    .ul = ul,
    .vl = vl,
    .er = er,
    .ur = ur,
    .vr = vr,
    .spacetime = spacetime,
    .Nx = Nx,
    .Lx = Lx,
    .cfl_frac = cfl_frac,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
  };

  return ctx;
}

void
evalGREulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct ultra_rel_shock_ctx *app = ctx;

  double el = app->el;
  double ul = app->ul;
  double vl = app->vl;

  double er = app->er;
  double ur = app->ur;
  double vr = app->vr;

  double e = 0.0;
  double u = 0.0;
  double v = 0.0;

  if (x < 0.0) {
    e = el; // Fluid rest-frame energy density (left).
    u = ul; // Fluid normal velocity (left).
    v = vl; // Fluid tangential velocity (left).
  } else {
    e = er; // Fluid rest-frame energy density (right).
    u = ur; // Fluid normal velocity (right).
    v = vr; // Fluid tangential velocity (right).
  }

  struct gkyl_gr_spacetime *spacetime = app->spacetime;

  // The state is sqrt(gamma) (E, S_i); cells in the excision region start empty.
  for (int i = 0; i < 4; i++) {
    fout[i] = 0.0;
  }
  bool in_excision_region;
  spacetime->excision_region_func(spacetime, 0.0, x, 0.0, 0.0, &in_excision_region);
  if (!in_excision_region) {
    struct gkyl_gr_metric_point mp;
    spacetime->metric_point_func(spacetime, 0.0, x, 0.0, 0.0, &mp);
    double vel[3] = {u, v, 0.0};
    gkyl_wv_gr_ultra_rel_euler_cons_vars(app->equation, &mp, e, vel, fout);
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

  // Construct communicator for use in app (before any device object: on GPUs under MPI the
  // communicator selects this rank's device).
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  struct ultra_rel_shock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Fluid equations.
  struct gkyl_wv_eqn *gr_ultra_rel_euler =
    gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){
      .gas_gamma = ctx.gas_gamma,
      .rp_type = WV_GR_ULTRA_REL_EULER_RP_LAX,
    });
  ctx.equation = gr_ultra_rel_euler;

  struct gkyl_moment_species fluid = {
    .name = "gr_ultra_rel_euler",
    .equation = gr_ultra_rel_euler,

    .init = evalGREulerInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {-0.5 * ctx.Lx},
    .upper = {0.5 * ctx.Lx},
    .cells = {NX},
    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .cfl_frac = ctx.cfl_frac,
    .spacetime = {.metric = ctx.spacetime},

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
  gkyl_wv_eqn_release(gr_ultra_rel_euler);
  gkyl_gr_spacetime_release(ctx.spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

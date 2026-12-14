// 2D star in a rotating background on the spacetime of a spinning (Kerr) black hole, for the general relativistic Euler equations,
// assuming a stiff equation of state.
// Input parameters describe a star (a disc of ultra-relativistic gas at rest, centred on the black hole) inside a lighter gas in rigid rotation.
// The spacetime is that of the black hole from the start.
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
#include <gkyl_gr_blackhole.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct ultra_rel_blackhole_collapse_ctx {
  struct gkyl_wv_eqn *equation; // Equation object (builds the initial state).
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.

  double eb; // Background fluid rest-frame energy density.
  double omega_b; // Background fluid angular velocity.

  double es; // Star fluid rest-frame energy density.
  double omega_s; // Star fluid angular velocity.

  // Spacetime parameters (using geometric units).
  double mass; // Mass of the black hole.
  double spin; // Spin of the black hole.

  double pos_x; // Position of the black hole (x-direction).
  double pos_y; // Position of the black hole (y-direction).
  double pos_z; // Position of the black hole (z-direction).

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime;

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  double r_star; // Star radius.
};

struct ultra_rel_blackhole_collapse_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 2.0; // Adiabatic index.

  double eb = 1.0; // Background fluid rest-frame energy density.
  double omega_b = 0.2; // Background fluid angular velocity.

  double es = 10.0; // Star fluid rest-frame energy density.
  double omega_s = 0.0; // Star fluid angular velocity.

  // Spacetime parameters (using geometric units).
  double mass = 0.3; // Mass of the black hole.
  double spin = 0.9; // Spin of the black hole.

  double pos_x = 2.5; // Position of the black hole (x-direction).
  double pos_y = 2.5; // Position of the black hole (y-direction).
  double pos_z = 0.0; // Position of the black hole (z-direction).

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, mass, spin, pos_x, pos_y, pos_z);

  // Simulation parameters.
  int Nx = 256; // Cell count (x-direction).
  int Ny = 256; // Cell count (y-direction).
  double Lx = 5.0; // Domain size (x-direction).
  double Ly = 5.0; // Domain size (y-direction).
  double cfl_frac = 0.95; // CFL coefficient.

  double t_end = 2.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  double r_star = 1.5; // Star radius.

  struct ultra_rel_blackhole_collapse_ctx ctx = {
    .gas_gamma = gas_gamma,
    .eb = eb,
    .omega_b = omega_b,
    .es = es,
    .omega_s = omega_s,
    .mass = mass,
    .spin = spin,
    .pos_x = pos_x,
    .pos_y = pos_y,
    .pos_z = pos_z,
    .spacetime = spacetime,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
    .cfl_frac = cfl_frac,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
    .r_star = r_star,
  };

  return ctx;
}

void
evalGREulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct ultra_rel_blackhole_collapse_ctx *app = ctx;

  double eb = app->eb;
  double omega_b = app->omega_b;

  double es = app->es;
  double omega_s = app->omega_s;

  double Lx = app->Lx;
  double Ly = app->Ly;

  double r_star = app->r_star;

  double e = 0.0;
  double u = 0.0;
  double v = 0.0;

  double r = sqrt((x - (0.5 * Lx)) * (x - (0.5 * Lx)) + (y - (0.5 * Ly)) * (y - (0.5 * Ly)));

  if (r <= r_star) {
    e = es; // Fluid rest-frame energy density (star).
    u = -omega_s * (y - (0.5 * Ly)); // Fluid velocity (star).
    v = omega_s * (x - (0.5 * Lx));
  } else {
    e = eb; // Fluid rest-frame energy density (background).
    u = -omega_b * (y - (0.5 * Ly)); // Fluid velocity (background).
    v = omega_b * (x - (0.5 * Lx));
  }

  struct gkyl_gr_spacetime *spacetime = app->spacetime;

  // The state is sqrt(gamma) (E, S_i); cells in the excision region start empty.
  for (int i = 0; i < 4; i++) {
    fout[i] = 0.0;
  }
  bool in_excision_region;
  spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);
  if (!in_excision_region) {
    struct gkyl_gr_metric_point mp;
    spacetime->metric_point_func(spacetime, 0.0, x, y, 0.0, &mp);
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

  struct ultra_rel_blackhole_collapse_ctx ctx =
    create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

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
    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 2,
    .lower = {0.0, 0.0},
    .upper = {ctx.Lx, ctx.Ly},
    .cells = {NX, NY},
    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .scheme_type = GKYL_MOMENT_WAVE_PROP,
    .mp_recon = app_args.mp_recon,

    .cfl_frac = ctx.cfl_frac,
    .spacetime = {.metric = ctx.spacetime, .use_excision = true},

    .num_species = 1,
    .species = {fluid},

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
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

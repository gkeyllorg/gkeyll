// 2D ring-accretion problem onto a non-static (Kerr) black hole, for the general relativistic Euler equations.
// Input parameters describe an asymmetrical ring of cold relativistic gas accreting onto a spinning black hole.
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
#include <gkyl_wv_gr_euler.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_blackhole.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct blackhole_spinning_ctx {
  struct gkyl_wv_eqn *equation; // Equation object (builds the initial state).
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.

  double rhob; // Background fluid mass density.
  double ub; // Background fluid velocity.
  double pb; // Background fluid pressure.

  double rhol; // Left ring fluid mass density.
  double ul; // Left ring fluid velocity.
  double pl; // Left ring fluid pressure.

  double rhor; // Right ring fluid mass density.
  double ur; // Right ring fluid velocity.
  double pr; // Right ring fluid pressure.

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

  double r_inner; // Ring inner radius.
  double r_outer; // Ring outer radius.
};

struct blackhole_spinning_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.

  double rhob = 0.01; // Background fluid mass density.
  double ub = 0.0; // Background fluid velocity.
  double pb = 0.01; // Background fluid pressure.

  double rhol = 1.0; // Left ring fluid mass density.
  double ul = 0.0; // Left ring fluid velocity.
  double pl = 0.1; // Left ring fluid pressure.

  double rhor = 2.0; // Right ring fluid mass density.
  double ur = 0.0; // Right ring fluid velocity.
  double pr = 0.1; // Right ring fluid pressure.

  // Spacetime parameters (using geometric units).
  double mass = 0.3; // Mass of the black hole.
  double spin = -0.99; // Spin of the black hole.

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

  double t_end = 5.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  double r_inner = 1.2; // Ring inner radius.
  double r_outer = 2.4; // Ring outer radius.

  struct blackhole_spinning_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .rhob = rhob,
    .ub = ub,
    .pb = pb,
    .rhol = rhol,
    .ul = ul,
    .pl = pl,
    .rhor = rhor,
    .ur = ur,
    .pr = pr,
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
    .r_inner = r_inner,
    .r_outer = r_outer,
  };

  return ctx;
}

void
evalGREulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct blackhole_spinning_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;

  double rhob = app->rhob;
  double ub = app->ub;
  double pb = app->pb;

  double rhol = app->rhol;
  double ul = app->ul;
  double pl = app->pl;

  double rhor = app->rhor;
  double ur = app->ur;
  double pr = app->pr;

  double r_inner = app->r_inner;
  double r_outer = app->r_outer;

  double Lx = app->Lx;
  double Ly = app->Ly;

  double rho = 0.0;
  double u = 0.0;
  double p = 0.0;

  double r = sqrt((x - (0.5 * Lx)) * (x - (0.5 * Lx)) + (y - (0.5 * Ly)) * (y - (0.5 * Ly)));

  if (r > r_inner && r < r_outer) {
    if (x < (0.5 * Lx)) {
      rho = rhol; // Fluid mass density (left ring).
      u = ul; // Fluid velocity (left ring).
      p = pl; // Fluid pressure (left ring).
    } else {
      rho = rhor; // Fluid mass density (right ring).
      u = ur; // Fluid velocity (right ring).
      p = pr; // Fluid pressure (right ring).
    }
  } else {
    rho = rhob; // Fluid mass density (background).
    u = ub; // Fluid velocity (background).
    p = pb; // Fluid pressure (background).
  }

  struct gkyl_gr_spacetime *spacetime = app->spacetime;

  // The state is sqrt(gamma) (D, S_i, tau); cells in the excision region start empty.
  for (int i = 0; i < 5; i++) {
    fout[i] = 0.0;
  }
  bool in_excision_region;
  spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);
  if (!in_excision_region) {
    struct gkyl_gr_metric_point mp;
    spacetime->metric_point_func(spacetime, 0.0, x, y, 0.0, &mp);
    double vel[3] = {u, 0.0, 0.0};
    gkyl_wv_gr_euler_cons_vars(app->equation, &mp, rho, p, vel, fout);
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

  struct blackhole_spinning_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Fluid equations.
  struct gkyl_wv_eqn *gr_euler = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_EULER_RP_LAX,
  });
  ctx.equation = gr_euler;

  struct gkyl_moment_species fluid = {
    .name = "gr_euler",
    .equation = gr_euler,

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
  gkyl_wv_eqn_release(gr_euler);
  gkyl_gr_spacetime_release(ctx.spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

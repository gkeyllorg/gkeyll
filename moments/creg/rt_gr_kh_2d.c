// 2D relativistic Kelvin-Helmholtz instability test for the general relativistic Euler equations.
// Input parameters lightly adapted from the initial conditions in Section 4.3.2, from the article:
// J. M. Stone, K. Tomida, C. J. White and K. G. Felker (2020), "The Athena++ Adaptive Mesh Refinement Framework: Design and Magnetohydrodynamic Solvers",
// The Astrophysical Journal Supplement Series, Volume 249 (1): 1-40.
// https://arxiv.org/abs/2005.06651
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

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct kh_2d_ctx {
  struct gkyl_wv_eqn *equation; // Equation object (builds the initial state).
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.

  double rho_u; // Upper fluid mass density.
  double u_u; // Upper fluid x-velocity.
  double v_u; // Upper fluid y-velocity.
  double p_u; // Upper fluid pressure.

  double rho_l; // Lower fluid mass density.
  double u_l; // Lower fluid x-velocity.
  double v_l; // Lower fluid y-velocity.
  double p_l; // Lower fluid pressure.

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

  double y_loc; // Fluid boundary (y-direction).
};

struct kh_2d_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.

  double rho_u = 1.5; // Upper fluid mass density.
  double u_u = 0.25; // Upper fluid x-velocity.
  double v_u = 1.0 / 400.0; // Upper fluid y-velocity.
  double p_u = 20.0; // Upper fluid pressure.

  double rho_l = 0.5; // Lower fluid mass density.
  double u_l = 0.25; // Lower fluid x-velocity.
  double v_l = 1.0 / 400.0; // Lower fluid y-velocity.
  double p_l = 20.0; // Lower fluid pressure.

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);

  // Simulation parameters.
  int Nx = 256; // Cell count (x-direction).
  int Ny = 128; // Cell count (y-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double Ly = 0.5; // Domain size (y-direction).
  double cfl_frac = 0.95; // CFL coefficient.

  double t_end = 5.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  double y_loc = 0.0; // Fluid boundary (y-direction).

  struct kh_2d_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .rho_u = rho_u,
    .u_u = u_u,
    .v_u = v_u,
    .p_u = p_u,
    .rho_l = rho_l,
    .u_l = u_l,
    .v_l = v_l,
    .p_l = p_l,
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
    .y_loc = y_loc,
  };

  return ctx;
}

void
evalGREulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct kh_2d_ctx *app = ctx;

  double pi = app->pi;

  double gas_gamma = app->gas_gamma;

  double rho_u = app->rho_u;
  double u_u = app->u_u;
  double v_u = app->v_u;
  double p_u = app->p_u;

  double rho_l = app->rho_l;
  double u_l = app->u_l;
  double v_l = app->v_l;
  double p_l = app->p_l;

  double y_loc = app->y_loc;

  double rho = 0.0;
  double u = 0.0;
  double v = 0.0;
  double p = 0.0;

  if (y > y_loc) {
    rho = rho_u; // Fluid mass density (upper).
    u = u_u * tanh(100.0 * y); // Fluid x-velocity (upper).
    v = v_u * sin(2.0 * pi * x) * exp(-100.0 * y * y); // Fluid y-velocity (upper).
    p = p_u; // Fluid pressure (upper).
  } else {
    rho = rho_l; // Fluid mass density (lower).
    u = u_l * tanh(100.0 * y); // Fluid x-velocity (lower).
    v = v_l * sin(2.0 * pi * x) * exp(-100.0 * y * y); // Fluid y-velocity (lower).
    p = p_l; // Fluid pressure (lower).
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
    double vel[3] = {u, v, 0.0};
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

  struct kh_2d_ctx ctx = create_ctx(); // Context for initialization functions.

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
    .limiter = GKYL_MIN_MOD,
    .ctx = &ctx,

    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 2,
    .lower = {0.0, -0.5 * ctx.Ly},
    .upper = {ctx.Lx, 0.5 * ctx.Ly},
    .cells = {NX, NY},

    .scheme_type = GKYL_MOMENT_WAVE_PROP,
    .mp_recon = app_args.mp_recon,

    .cfl_frac = ctx.cfl_frac,
    .spacetime = {.metric = ctx.spacetime},

    .num_species = 1,
    .species = {fluid},
    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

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

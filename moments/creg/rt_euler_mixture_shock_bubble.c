#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler_mixture.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct shock_bubble_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma1; // First species adiabatic index.
  double gas_gamma2; // Second species adiabatic index.

  double rho_pre; // Pre-shock fluid mass density.
  double u_pre; // Pre-shock fluid velocity (x-direction).
  double alpha1_pre; // Pre-shock volume fraction (first species).

  double rho_post; // Post-shock fluid mass density.
  double u_post; // Post-shock fluid velocity (x-direction).
  double alpha1_post; // Post-shock volume fraction (first species).

  double rho_bub; // Bubble fluid mass density.
  double u_bub; // Bubble fluid velocity (x-direction).
  double alpha1_bub; // Bubble volume fraction (first species).

  // Derived physical quantities (using normalized code units).
  double p_pre; // Pre-shock fluid pressure.
  double p_post; // Post-shock fluid pressure.
  double p_bub; // Bubble fluid pressure.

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

  double x_loc; // Shock location (x-direction).
  double bub_loc_x; // Bubble location (x-direction).
  double bub_loc_y; // Bubble location (y-direction).
  double bub_rad; // Bubble radius.
};

struct shock_bubble_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma1 = 1.4; // First species adiabatic index.
  double gas_gamma2 = 1.648; // Second species adiabatic index.

  double rho_pre = 1.0; // Pre-shock fluid mass density.
  double u_pre = 0.0; // Pre-shock fluid velocity (x-direction).
  double alpha1_pre = 0.99999; // Pre-shock volume fraction (first species).

  double rho_post = 1.3764; // Post-shock fluid mass density.
  double u_post = -0.3336; // Post-shock fluid velocity (x-direction).
  double alpha1_post = 0.99999; // Post-shock volume fraction (first species).

  double rho_bub = 0.1818; // Bubble fluid mass density.
  double u_bub = 0.0; // Bubble fluid velocity (x-direction).
  double alpha1_bub = 0.00001; // Bubble volume fraction (first species).

  // Derived physical quantities (using normalized code units).
  double p_pre = 1.0 / gas_gamma1; // Pre-shock fluid pressure.
  double p_post = 1.5698 / gas_gamma1; // Post-shock fluid pressure.
  double p_bub = 1.0 / gas_gamma1; // Bubble fluid pressure.

  // Simulation parameters.
  int Nx = 89; // Cell count (x-direction).
  int Ny = 89; // Cell count (y-direction).
  double Lx = 0.325; // Domain size (x-direction).
  double Ly = 0.089; // Domain size (y-direction).
  double cfl_frac = 0.95; // CFL coefficient.

  double t_end = 0.4; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  double x_loc = 0.225; // Shock location (x-direction).
  double bub_loc_x = 0.175; // Bubble location (x-direction).
  double bub_loc_y = 0.5 * Ly; // Bubble location (y-direction).
  double bub_rad = 0.025; // Bubble radius.

  struct shock_bubble_ctx ctx = {
    .gas_gamma1 = gas_gamma1,
    .gas_gamma2 = gas_gamma2,
    .rho_pre = rho_pre,
    .u_pre = u_pre,
    .alpha1_pre = alpha1_pre,
    .rho_post = rho_post,
    .u_post = u_post,
    .alpha1_post = alpha1_post,
    .rho_bub = rho_bub,
    .u_bub = u_bub,
    .alpha1_bub = alpha1_bub,
    .p_pre = p_pre,
    .p_post = p_post,
    .p_bub = p_bub,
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
    .x_loc = x_loc,
    .bub_loc_x = bub_loc_x,
    .bub_loc_y = bub_loc_y,
    .bub_rad = bub_rad,
  };

  return ctx;
}

void
evalEulerMixtureInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct shock_bubble_ctx *app = ctx;

  double gas_gamma1 = app->gas_gamma1;
  double gas_gamma2 = app->gas_gamma2;

  double rho_pre = app->rho_pre;
  double u_pre = app->u_pre;
  double alpha1_pre = app->alpha1_pre;

  double rho_post = app->rho_post;
  double u_post = app->u_post;
  double alpha1_post = app->alpha1_post;

  double rho_bub = app->rho_bub;
  double u_bub = app->u_bub;
  double alpha1_bub = app->alpha1_bub;

  double p_pre = app->p_pre;
  double p_post = app->p_post;
  double p_bub = app->p_bub;

  double x_loc = app->x_loc;
  double bub_loc_x = app->bub_loc_x;
  double bub_loc_y = app->bub_loc_y;
  double bub_rad = app->bub_rad;

  double rho1 = 0.0;
  double rho2 = 0.0;
  double alpha1 = 0.0;

  double vx_total = 0.0;
  double vy_total = 0.0;
  double vz_total = 0.0;
  double p_total = 0.0;

  double r = sqrt(((x - bub_loc_x) * (x - bub_loc_x)) + ((y - bub_loc_y) * (y - bub_loc_y)));

  if (x > x_loc) {
    rho1 = rho_post; // First species fluid mass density (post-shock).
    rho2 = rho_bub; // Second species fluid mass density (bubble).
    alpha1 = alpha1_post; // First species volume fraction (post-shock).

    vx_total = u_post; // Total mixture velocity (post-shock).
    p_total = p_post; // Total mixture pressure (post-shock).
  } else {
    rho1 = rho_pre; // First species fluid mass density (pre-shock).
    rho2 = rho_bub; // Second species fluid mass density (bubble).
    alpha1 = alpha1_pre; // First species volume fraction (pre-shock).

    vx_total = u_pre; // Total mixture velocity (pre-shock).
    p_total = p_pre; // Total mixture pressure (pre-shock).
  }

  if (r < bub_rad) {
    rho1 = rho_pre; // First species fluid mass density (pre-shock).
    rho2 = rho_bub; // Second species fluid mass density (bubble).
    alpha1 = alpha1_bub; // First species volume fraction (bubble).

    vx_total = u_bub; // Total mixture velocity (bubble).
    p_total = p_bub; // Total mixture pressure (bubble).
  }

  double rho_total = (alpha1 * rho1) + ((1.0 - alpha1) * rho2); // Total mixture density.

  double momx_total = rho_total * vx_total; // Total mixture momentum density (x-direction).
  double momy_total = rho_total * vy_total; // Total mixture momentum density (y-direction).
  double momz_total = rho_total * vz_total; // Total mixture momentum density (z-direction).

  double E1 = (p_total / (gas_gamma1 - 1.0)) +
              (0.5 * rho1 * (vx_total * vx_total)); // First species total energy.
  double E2 = (p_total / (gas_gamma2 - 1.0)) +
              (0.5 * rho2 * (vx_total * vx_total)); // Second species total energy.
  double E_total = (alpha1 * E1) + ((1.0 - alpha1) * E2); // Total mixture energy.

  double vol_frac1 = rho_total * alpha1; // Mixture weighted volume fraction (first species).
  double mass_frac1 = alpha1 * rho1; // Mixture volume-weighted mass density (first species).
  double mass_frac2 =
    (1.0 - alpha1) * rho2; // Mixture volume-weighted mass density (second species).

  // Set fluid mixture total mass density.
  fout[0] = rho_total;
  // Set fluid mixture total momentum density.
  fout[1] = momx_total;
  fout[2] = momy_total;
  fout[3] = momz_total;
  // Set fluid mixture total energy density.
  fout[4] = E_total;
  // Set fluid mixture weighted volume fraction (first species).
  fout[5] = vol_frac1;
  // Set fluid mixture volume-weighted mass densities (first and second species).
  fout[6] = mass_frac1;
  fout[7] = mass_frac2;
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

  struct shock_bubble_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Fluid equations.
  double *gas_gamma_s = gkyl_malloc(sizeof(double[2]));
  gas_gamma_s[0] = ctx.gas_gamma1;
  gas_gamma_s[1] = ctx.gas_gamma2;
  struct gkyl_wv_eqn *euler_mixture = gkyl_wv_euler_mixture_new(2, gas_gamma_s, app_args.use_gpu);

  struct gkyl_moment_species fluid = {
    .name = "euler_mixture",
    .equation = euler_mixture,

    .init = evalEulerMixtureInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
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

    .cfl_frac = ctx.cfl_frac,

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
  gkyl_wv_eqn_release(euler_mixture);
  gkyl_free(gas_gamma_s);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

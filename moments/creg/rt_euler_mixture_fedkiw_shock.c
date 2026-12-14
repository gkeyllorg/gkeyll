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

struct fedkiw_shock_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma1; // First species adiabatic index.
  double gas_gamma2; // Second species adiabatic index.

  double rhol; // Left fluid mass density.
  double ul; // Left fluid velocity.
  double pl; // Left fluid pressure.
  double alpha1_l; // Left fluid volume fraction (first species).

  double rhoc; // Central fluid mass density.
  double uc; // Central fluid velocity.
  double pc; // Central fluid pressure.
  double alpha1_c; // Central fluid volume fraction (first species).

  double rhor; // Right fluid mass density.
  double ur; // Right fluid velocity.
  double pr; // Right fluid pressure.
  double alpha1_r; // Central fluid volume fraction (first species).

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

struct fedkiw_shock_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma1 = 1.4; // First species adiabatic index.
  double gas_gamma2 = 1.67; // Second species adiabatic index.

  double rhol = 1.3333; // Left fluid mass density.
  double ul = 0.3535 * sqrt(pow(10.0, 5.0)); // Left fluid velocity.
  double pl = 1.5 * pow(10.0, 5.0); // Left fluid pressure.
  double alpha1_l = 0.99999; // Left fluid volume fraction (first species).

  double rhoc = 1.0; // Central fluid mass density.
  double uc = 0.0; // Central fluid velocity.
  double pc = 1.0 * pow(10.0, 5.0); // Central fluid pressure.
  double alpha1_c = 0.99999; // Central fluid volume fraction (first species).

  double rhor = 0.1379; // Right fluid mass density.
  double ur = 0.0; // Right fluid velocity.
  double pr = 1.0 * pow(10.0, 5.0); // Right fluid pressure.
  double alpha1_r = 0.00001; // Right fluid volume fraction (first species).

  // Simulation parameters.
  int Nx = 2048; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double cfl_frac = 0.95; // CFL coefficient.

  double t_end = 0.0012; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct fedkiw_shock_ctx ctx = {
    .gas_gamma1 = gas_gamma1,
    .gas_gamma2 = gas_gamma2,
    .rhol = rhol,
    .ul = ul,
    .pl = pl,
    .alpha1_l = alpha1_l,
    .rhoc = rhoc,
    .uc = uc,
    .pc = pc,
    .alpha1_c = alpha1_c,
    .rhor = rhor,
    .ur = ur,
    .pr = pr,
    .alpha1_r = alpha1_r,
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
evalEulerMixtureInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct fedkiw_shock_ctx *app = ctx;

  double gas_gamma1 = app->gas_gamma1;
  double gas_gamma2 = app->gas_gamma2;

  double rhol = app->rhol;
  double ul = app->ul;
  double pl = app->pl;
  double alpha1_l = app->alpha1_l;

  double rhoc = app->rhoc;
  double uc = app->uc;
  double pc = app->pc;
  double alpha1_c = app->alpha1_c;

  double rhor = app->rhor;
  double ur = app->ur;
  double pr = app->pr;
  double alpha1_r = app->alpha1_r;

  double rho1 = 0.0;
  double rho2 = 0.0;
  double alpha1 = 0.0;

  double vx_total = 0.0;
  double vy_total = 0.0;
  double vz_total = 0.0;
  double p_total = 0.0;

  if (x < 0.05) {
    rho1 = rhol; // First species fluid mass density (left).
    rho2 = rhor; // Second species fluid mass density (right).
    alpha1 = alpha1_l; // First species volume fraction (left).

    vx_total = ul; // Total mixture velocity (left).
    p_total = pl; // Total mixture pressure (left).
  } else if (x < 0.5) {
    rho1 = rhoc; // First species fluid mass density (central).
    rho2 = rhor; // Second species fluid mass density (right).
    alpha1 = alpha1_c; // First species volume fraction (central).

    vx_total = uc; // Total mixture velocity (central).
    p_total = pc; // Total mixture pressure (central).
  } else {
    rho1 = rhoc; // First species fluid mass density (central).
    rho2 = rhor; // Second species fluid mass density (right).
    alpha1 = alpha1_r; // First species volume fraction (right).

    vx_total = ur; // Total mixture velocity (right).
    p_total = pr; // Total mixture pressure (right).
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

  struct fedkiw_shock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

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
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},
    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .cfl_frac = ctx.cfl_frac,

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
  gkyl_wv_eqn_release(euler_mixture);
  gkyl_free(gas_gamma_s);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

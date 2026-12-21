// Strong shock with a stationary contact for the Euler equations with the finite-volume solver, the
// HLLC flux: density 1 moving at -18.281207 with gamma = 5/3, with pressure 1000 left of x = 0.8
// and 0.01 right of it, to t = 0.012 (the left half of the Woodward-Colella blast wave in the frame
// in which its contact is at rest). A rarefaction moves to the left, a Mach 189 shock to the right
// and the contact stays at x = 0.8. The finite-volume twin of
// vlasov/creg/rt_dg_euler_stationary_contact_1x.c.
//
// Figures of merit (200 cells, 158 steps): L1 differences of rho, rho u and E, over their mean
// magnitudes, against this test at 16 times the cells, averaged to the 100 cells of the DG twin:
// 8.4e-3, 1.1e-2 and 4.5e-3 (1.5e-2, 2.8e-2 and 8.7e-3 there); the density lies in [0.609, 4.00]
// (exact 0.6157 and 3.9997 at the contact).
// Lua twin: moments/luareg/rt_euler_stationary_contact.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct stationary_contact_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.

  double rhol; // Left fluid mass density.
  double ul; // Left fluid velocity.
  double pl; // Left fluid pressure.

  double rhor; // Right fluid mass density.
  double ur; // Right fluid velocity.
  double pr; // Right fluid pressure.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double x_min; // Lower domain boundary (x-direction).
  double Lx; // Domain size (x-direction).
  double x_loc; // Interface of the two states.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct stationary_contact_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.

  double rhol = 1.0; // Left fluid mass density.
  double ul = -18.281207; // Left fluid velocity.
  double pl = 1000.0; // Left fluid pressure.

  double rhor = 1.0; // Right fluid mass density.
  double ur = -18.281207; // Right fluid velocity.
  double pr = 0.01; // Right fluid pressure.

  // Simulation parameters.
  int Nx = 200; // Cell count (x-direction).
  double x_min = 0.0; // Lower domain boundary (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double x_loc = 0.8; // Interface of the two states.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.012; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct stationary_contact_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rhol = rhol,
    .ul = ul,
    .pl = pl,
    .rhor = rhor,
    .ur = ur,
    .pr = pr,
    .Nx = Nx,
    .x_min = x_min,
    .Lx = Lx,
    .x_loc = x_loc,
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
evalEulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct stationary_contact_ctx *app = ctx;
  double x = xn[0];

  double gas_gamma = app->gas_gamma;

  double rho = 0.0;
  double u = 0.0;
  double p = 0.0;

  if (x < app->x_loc) {
    rho = app->rhol; // Fluid mass density (left).
    u = app->ul; // Fluid velocity (left).
    p = app->pl; // Fluid pressure (left).
  } else {
    rho = app->rhor; // Fluid mass density (right).
    u = app->ur; // Fluid velocity (right).
    p = app->pr; // Fluid pressure (right).
  }

  // Set fluid mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * u;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p / (gas_gamma - 1.0) + 0.5 * rho * u * u;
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

  struct stationary_contact_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_eqn *euler = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_moment_species fluid = {
    .name = "euler",
    .equation = euler,
    .init = evalEulerInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {ctx.x_min},
    .upper = {ctx.x_min + ctx.Lx},
    .cells = {NX},

    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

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
  gkyl_wv_eqn_release(euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

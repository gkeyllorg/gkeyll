// Supersonic flow over a blunt body test for the Euler equations.
// Input parameters match the initial conditions found in Entry JE24 of Ammar's Simulation Journal (https://ammar-hakim.org/sj/je/je24/je24-euler-embedded-bc.html#supersonic-flow-over-blunt-body).
// Problem setup is similar to Section V. C. of the article:
// P. V. Tota and Z. J. Wang (2007), "Meshfree Euler Solver using local Radial Basis Functions for inviscid Compressible Flows",
// 18th AIAA Computational Fluid Dynamics Conference (25th June 2007 - 28th June 2007, Miami, Florida).
// https://arc.aiaa.org/doi/10.2514/6.2007-4581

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

struct bump_in_channel_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.

  double rhol; // Left fluid mass density.
  double pl; // Left fluid pressure.

  double rhor; // Right fluid mass density.
  double pr; // Right fluid pressure.

  // Derived physical quantities (using normalized code units).
  double cs; // Fluid sound speed;

  double ul; // Left fluid velocity.
  double ur; // Right fluid velocity;

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  double inlet_xlen; // Length of inlet (x-direction).
  double bump_xlen; // Length of bump (x-direction).
  double height; // Height of channel.
  double R; // Radius of bump.

  double half_xlen; // Mid-point of bump (x-direction).

  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
};

struct bump_in_channel_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.

  double rhol = 1.0; // Left fluid mass density.
  double pl = 1.0; // Left fluid pressure.

  double rhor = 1e-5; // Right fluid mass density.
  double pr = 1e-5; // Right fluid pressure.

  // Derived physical quantities (using normalized code units).
  double cs = sqrt(gas_gamma); // Fluid sound speed;

  double ul = 2.0 * cs; // Left fluid velocity;
  double ur = 0.0; // Right fluid velocity;

  // Simulation parameters.
  int Nx = 150; // Cell count (x-direction).
  int Ny = 75; // Cell count (y-direction).
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 10.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  double inlet_xlen = 1.0; // Length of inlet (x-direction).
  double bump_xlen = 2.0; // Length of bump (x-direction).
  double height = 2.0; // Height of channel.
  double R = 5.0; // Radius of bump.

  double half_xlen = inlet_xlen + 0.5 * bump_xlen; // Mid-point of bump (x-direction).

  double Lx = 2.0 * half_xlen; // Domain size (x-direction).
  double Ly = height; // Domain size (y-direction).

  struct bump_in_channel_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rhol = rhol,
    .pl = pl,
    .rhor = rhor,
    .pr = pr,
    .cs = cs,
    .ul = ul,
    .ur = ur,
    .Nx = Nx,
    .Ny = Ny,
    .cfl_frac = cfl_frac,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
    .inlet_xlen = inlet_xlen,
    .bump_xlen = bump_xlen,
    .height = height,
    .R = R,
    .half_xlen = half_xlen,
    .Lx = Lx,
    .Ly = Ly,
  };

  return ctx;
}

void
evalEulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct bump_in_channel_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;

  double rhol = app->rhol;
  double ul = app->ul;
  double pl = app->pl;

  double rhor = app->rhor;
  double ur = app->ur;
  double pr = app->pr;

  double half_xlen = app->half_xlen;

  double rho = 0.0;
  double u = 0.0;
  double p = 0.0;

  if (x < -half_xlen * (1.0 - 0.25)) {
    rho = rhol; // Fluid mass density (left).
    u = ul; // Fluid velocity (left).
    p = pl; // Fluid pressure (left).
  } else {
    rho = rhor; // Fluid mass density (right).
    u = ur; // Fluid velocity (right).
    p = pr; // Fluid pressure (right).
  }

  double mom_x = rho * u; // Fluid momentum density (x-direction).
  double mom_y = 0.0; // Fluid momentum density (y-direction).
  double mom_z = 0.0; // Fluid momentum density (z-direction).
  double Etot = (p / (gas_gamma - 1.0)) + (0.5 * rho * u * u); // Fluid total energy density.

  // Set fluid mass density.
  fout[0] = rho;
  // Set fluid momentum density.
  fout[1] = mom_x;
  fout[2] = mom_y;
  fout[3] = mom_z;
  // Set fluid total energy density.
  fout[4] = Etot;
}

static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  double x = zc[0], y = zc[1];
  struct bump_in_channel_ctx *app = ctx;

  double bump_xlen = app->bump_xlen;
  double height = app->height;
  double R = app->R;

  double zeta_min = sqrt((R * R) - ((0.5 * bump_xlen) * (0.5 * bump_xlen)));

  // Set physical coordinates (x, y) from computational coordinates (x, y).
  xp[0] = x;
  xp[1] = y;

  if (fabs(x) < 0.5 * bump_xlen) {
    double eta = x;
    double zeta = sqrt((R * R) - (eta * eta));
    double yb = zeta - zeta_min;

    xp[1] = (height - yb) * y / height + yb;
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

  struct bump_in_channel_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Fluid equations.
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
    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 2,
    .lower = {-0.5 * ctx.Lx, 0.0},
    .upper = {0.5 * ctx.Lx, ctx.Ly},
    .cells = {NX, NY},

    .geometry =
      {
        .mapc2p = mapc2p,
        .c2p_ctx = &ctx,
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
  gkyl_wv_eqn_release(euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

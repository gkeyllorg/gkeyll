// Vortex waltz with the incompressible Euler equations (2x). Two Gaussian vortices of unit peak
// vorticity and width 0.8, separated by 3 on a periodic 10 x 10 box (entry JE13 of A. Hakim's
// simulation journal, ammar-hakim.org/sj/je/je13), co-rotate and merge. Point vortices of the same
// circulation Gamma = pi w^2 would co-rotate with the period T = 2 pi^2 d^2 / Gamma = 88.4 in an
// unbounded plane, and the energy int |grad phi|^2 is an exact invariant. Figures of merit
// (serendipity p2, 64 x 64 cells, 1523 steps): at t = 100 the vortices have merged into one core
// whose two vorticity maxima are 0.65 apart (3.0 at t = 0); over the run the energy changes by
// -1.8e-6 and the enstrophy int zeta^2 by -8.4% (upwind dissipation of the filaments).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_canonical_pb_fluid.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct vortex_waltz_ctx {
  double x1; // Center of the first vortex (x).
  double y1; // Center of the first vortex (y).
  double x2; // Center of the second vortex (x).
  double y2; // Center of the second vortex (y).
  double w; // Width of the Gaussian vortices.

  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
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

struct vortex_waltz_ctx
create_ctx(void)
{
  double x1 = 3.5; // Center of the first vortex (x).
  double y1 = 5.0; // Center of the first vortex (y).
  double x2 = 6.5; // Center of the second vortex (x).
  double y2 = 5.0; // Center of the second vortex (y).
  double w = 0.8; // Width of the Gaussian vortices.

  int Nx = 64; // Cell count (x-direction).
  int Ny = 64; // Cell count (y-direction).
  double Lx = 10.0; // Domain size (x-direction).
  double Ly = 10.0; // Domain size (y-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 100.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct vortex_waltz_ctx ctx = {
    .x1 = x1,
    .y1 = y1,
    .x2 = x2,
    .y2 = y2,
    .w = w,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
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

void
evalInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct vortex_waltz_ctx *app = ctx;
  double x = xn[0], y = xn[1];
  double w = app->w;
  // Volatile intermediates keep the compiler from fusing the products and sums under -ffast-math,
  // so the C and Lua initial conditions agree to the last bit.
  volatile double dx1 = (x - app->x1) * (x - app->x1);
  volatile double dy1 = (y - app->y1) * (y - app->y1);
  volatile double dx2 = (x - app->x2) * (x - app->x2);
  volatile double dy2 = (y - app->y2) * (y - app->y2);
  double r1 = dx1 + dy1;
  double r2 = dx2 + dy2;

  // Vorticity of two co-rotating Gaussian vortices.
  fout[0] = exp(-r1 / (w * w)) + exp(-r2 / (w * w));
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

  struct vortex_waltz_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Fluid equations.
  struct gkyl_wv_eqn *eqn = gkyl_wv_can_pb_incompress_euler_new();

  struct gkyl_vlasov_fluid_species fluid = {.equation = eqn, .init = evalInit, .ctx = &ctx};

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Vlasov-Maxwell app.
  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {0.0, 0.0},
    .upper = {ctx.Lx, ctx.Ly},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
          },
      },

    .num_species = 1,
    .species = {{.name = "fluid", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(eqn);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

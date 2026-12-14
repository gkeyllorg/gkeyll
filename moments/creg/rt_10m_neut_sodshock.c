// Neutral Sod-type shock tube for the 10-moment equations, set up to mirror the
// PKPM neutral sod-shock (rt_pkpm_neut_sodshock_p1.c): same domain [0, Lx],
// contact discontinuity at x = 0.5, same Sod state (left n=1, p=1; right
// n=0.125, p=0.1), copy boundary conditions, and a machine-learned heat-flux
// closure trained on that PKPM run. With no Maxwell field the closure's B->0
// fallback gives a parallel direction b = x, matching the PKPM B = (B0,0,0).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_ten_moment.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>
#include <gkyl_kann_net.h>
#include <gkyl_knutils.h>

struct sodshock_ctx {
  // Physical constants (using normalized code units).
  double rhol; // Left fluid mass density.
  double ul; // Left fluid velocity.
  double pl; // Left fluid pressure.

  double rhor; // Right fluid mass density.
  double ur; // Right fluid velocity.
  double pr; // Right fluid pressure.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  double k0; // Closure parameter.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  // Neural network parameters.
  bool use_nn_closure; // Use neural network-based closure?
  int poly_order; // Polynomial order of learned DG coefficients.
  const char *nn_closure_file; // File path of neural network to use.
};

struct sodshock_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double rhol = 1.0; // Left fluid mass density.
  double ul = 0.0; // Left fluid velocity.
  double pl = 1.0; // Left fluid pressure.

  double rhor = 0.125; // Right fluid mass density.
  double ur = 0.0; // Right fluid velocity.
  double pr = 0.1; // Right fluid pressure.

  // Simulation parameters.
  int Nx = 128; // Cell count (x-direction; matches the PKPM training resolution).
  double Lx = 1.0; // Domain size (x-direction).
  double k0 =
    10.0; // Integrating-factor relaxation rate (k0 = nu/vth), matching the PKPM collision frequency nu = 10.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.1; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  // Neural network parameters.
  bool use_nn_closure = true; // Use neural network-based closure?
  int poly_order = 1; // Polynomial order of learned DG coefficients.
  const char *nn_closure_file =
    "rt_pkpm_neut_sodshock_p1_moms_nn_1"; // File path of neural network to use (trained by rt_pkpm_neut_sodshock_p1).

  struct sodshock_ctx ctx = {
    .rhol = rhol,
    .ul = ul,
    .pl = pl,
    .rhor = rhor,
    .ur = ur,
    .pr = pr,
    .Nx = Nx,
    .Lx = Lx,
    .k0 = k0,
    .cfl_frac = cfl_frac,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
    .use_nn_closure = use_nn_closure,
    .poly_order = poly_order,
    .nn_closure_file = nn_closure_file,
  };

  return ctx;
}

void
eval10mInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct sodshock_ctx *app = ctx;

  double rhol = app->rhol;
  double ul = app->ul;
  double pl = app->pl;

  double rhor = app->rhor;
  double ur = app->ur;
  double pr = app->pr;

  double rho = 0.0;
  double u = 0.0;
  double p = 0.0;

  if (x < 0.5) {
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

  double pr_xx = p + 0.5 * (rho * u * u); // Fluid pressure tensor (xx-component).
  double pr_xy = 0.0; // Fluid pressure tensor (xy-component).
  double pr_xz = 0.0; // Fluid pressure tensor (xz-component).
  double pr_yy = p; // Fluid pressure tensor (yy-component).
  double pr_yz = 0.0; // Fluid pressure tensor (yz-component).
  double pr_zz = p; // Fluid pressure tensor (zz-component).

  // Set fluid mass density.
  fout[0] = rho;
  // Set fluid momentum density.
  fout[1] = mom_x;
  fout[2] = mom_y;
  fout[3] = mom_z;
  // Set fluid pressure tensor.
  fout[4] = pr_xx;
  fout[5] = pr_xy;
  fout[6] = pr_xz;
  fout[7] = pr_yy;
  fout[8] = pr_yz;
  fout[9] = pr_zz;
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

  struct sodshock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  struct gkyl_kann_net **ann = gkyl_malloc(sizeof(struct gkyl_kann_net *) * 1);
  if (ctx.use_nn_closure) {
    const char *fmt_10m = "%s-%s.dat";
    int sz_10m = gkyl_calc_strlen(fmt_10m, ctx.nn_closure_file, "neut");
    char fileNm_10m[sz_10m + 1];
    snprintf(fileNm_10m, sizeof fileNm_10m, fmt_10m, ctx.nn_closure_file, "neut");
    FILE *file_10m = fopen(fileNm_10m, "r");
    if (file_10m != NULL) {
      ann[0] = gkyl_kann_net_load(fileNm_10m, app_args.use_gpu);
      fclose(file_10m);
    } else {
      ann[0] = 0;
      ctx.use_nn_closure = false;
      fprintf(stderr, "Neural network for 10m species not found! Disabling NN-based closure.\n");
    }
  }

  // Fluid equations.
  struct gkyl_wv_eqn *ten_moment = gkyl_wv_ten_moment_new(
    ctx.k0, false, ctx.use_nn_closure, ctx.poly_order, ann[0], app_args.use_gpu
  );

  struct gkyl_moment_species fluid = {
    .name = "neut",
    .equation = ten_moment,

    .init = eval10mInit,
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
  if (ctx.use_nn_closure) {
    for (int i = 0; i < app_inp.num_species; i++) {
      gkyl_kann_net_release(ann[i]);
    }
  }
  gkyl_wv_eqn_release(ten_moment);
  gkyl_free(ann);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

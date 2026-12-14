#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_embed_geo.h>
#include <gkyl_wv_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct embedded_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic idex.

  double rho0; // Reference fluid mass density.
  double rho1;
  double u0;
  double u1;
  double p0;
  double p1;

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
};

struct embedded_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.

  double rho0 = 3.85714285 * 1.4; // Reference fluid mass density.
  double rho1 = 1.4; // Reference fluid mass density.
  double u0 = 2.22222222;
  double u1 = 0.0;
  double p0 = 10.3333333 * 1.0;
  double p1 = 1.0;

  // Simulation parameters.
  int Nx = 150; // Cell count (x-direction).
  int Ny = 150; // Cell count (y-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double Ly = 1.0; // Domain size (y-direction).
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.16; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct embedded_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rho0 = rho0,
    .rho1 = rho1,
    .u0 = u0,
    .u1 = u1,
    .p0 = p0,
    .p1 = p1,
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
  };

  return ctx;
}

static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  double x = zc[0], y = zc[1];

  double r1 = 0.15;
  double r2 = r1 / 0.8;

  double cx1 = 0.4, cy1 = 0.25;
  double cx2 = 0.5, cy2 = 0.75;

  if ((x <= cx1 + r2) && (x >= cx1 - r2) && (y <= cy1 + r2) && (y >= cy1 - r2)) {
    double xc = (x - cx1) / r2, yc = (y - cy1) / r2;
    double d = fmax(fabs(xc), fabs(yc));
    d = fmax(d, 1.0e-10);
    double D = r2 * d / sqrt(2.0);
    double R = r1;

    if (d > r1 / r2) {
      R = r1 * pow((1.0 - r1 / r2) / (1.0 - d), r2 / r1 + 0.5);
      // Scale D outside circle to correctly extend to grid edge.
      D =
        D * ((1.0 - sqrt(2.0)) / (r1 / r2 - 1.0) * d + (1.0 - sqrt(2) * r1 / r2) / (1.0 - r1 / r2));
    }

    if ((xc > 0.0) && (fabs(yc) <= fabs(xc))) {
      xp[1] = yc * D / d;
      xp[0] = D - sqrt(R * R - D * D) + sqrt(R * R - xp[1] * xp[1]) + cx1;
      xp[1] = xp[1] + cy1;
    } else if ((xc < 0.0) && (fabs(yc) <= fabs(xc))) {
      xp[1] = yc * D / d;
      xp[0] = -(D - sqrt(R * R - D * D) + sqrt(R * R - xp[1] * xp[1])) + cx1;
      xp[1] = xp[1] + cy1;
    } else if ((yc > 0.0) && (fabs(xc) <= fabs(yc))) {
      xp[0] = xc * D / d;
      xp[1] = D - sqrt(R * R - D * D) + sqrt(R * R - xp[0] * xp[0]) + cy1;
      xp[0] = xp[0] + cx1;
    } else {
      xp[0] = xc * D / d;
      xp[1] = -(D - sqrt(R * R - D * D) + sqrt(R * R - xp[0] * xp[0])) + cy1;
      xp[0] = xp[0] + cx1;
    }
  } else if ((x <= cx2 + r2) && (x >= cx2 - r2) && (y <= cy2 + r2) && (y >= cy2 - r2)) {
    double xc = (x - cx2) / r2, yc = (y - cy2) / r2;
    double d = fmax(fabs(xc), fabs(yc));
    d = fmax(d, 1.0e-10);
    double D = r2 * d / sqrt(2.0);
    double R = r1;

    if (d > r1 / r2) {
      R = r1 * pow((1.0 - r1 / r2) / (1.0 - d), r2 / r1 + 0.5);
      // Scale D outside circle to correctly extend to grid edge.
      D =
        D * ((1.0 - sqrt(2.0)) / (r1 / r2 - 1.0) * d + (1.0 - sqrt(2) * r1 / r2) / (1.0 - r1 / r2));
    }

    if ((xc > 0.0) && (fabs(yc) <= fabs(xc))) {
      xp[1] = yc * D / d;
      xp[0] = D - sqrt(R * R - D * D) + sqrt(R * R - xp[1] * xp[1]) + cx2;
      xp[1] = xp[1] + cy2;
    } else if ((xc < 0.0) && (fabs(yc) <= fabs(xc))) {
      xp[1] = yc * D / d;
      xp[0] = -(D - sqrt(R * R - D * D) + sqrt(R * R - xp[1] * xp[1])) + cx2;
      xp[1] = xp[1] + cy2;
    } else if ((yc > 0.0) && (fabs(xc) <= fabs(yc))) {
      xp[0] = xc * D / d;
      xp[1] = D - sqrt(R * R - D * D) + sqrt(R * R - xp[0] * xp[0]) + cy2;
      xp[0] = xp[0] + cx2;
    } else {
      xp[0] = xc * D / d;
      xp[1] = -(D - sqrt(R * R - D * D) + sqrt(R * R - xp[0] * xp[0])) + cy2;
      xp[0] = xp[0] + cx2;
    }
  } else {
    xp[0] = x;
    xp[1] = y;
  }
}

void
evalPhiInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT phi, void *ctx)
{
  double x = xn[0], y = xn[1];
  double xp[2] = {0.0};
  mapc2p(0.0, xn, xp, ctx);

  struct embedded_ctx *app = ctx;

  double xc1 = 0.4;
  double yc1 = 0.25;

  double xc2 = 0.5;
  double yc2 = 0.75;

  double r = 0.15;

  if ((((xp[0] - xc1) * (xp[0] - xc1) + (xp[1] - yc1) * (xp[1] - yc1)) < r * r) ||
      (((xp[0] - xc2) * (xp[0] - xc2) + (xp[1] - yc2) * (xp[1] - yc2)) < r * r)) {
    phi[0] = -1.0;
  } else {
    phi[0] = 1.0;
  }
}

void
evalEulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  double xp[2] = {0.0};
  mapc2p(0.0, xn, xp, ctx);

  struct embedded_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;

  double rho0 = app->rho0;

  double Lx = app->Lx;
  double Ly = app->Ly;

  double xc1 = 0.4;
  double yc1 = 0.25;

  double xc2 = 0.5;
  double yc2 = 0.75;

  double rho = app->rho0; // Fluid mass density.
  double u = app->u0;
  double p = app->p0;

  double r = 0.15;

  if (xp[0] > 0.2) {
    rho = app->rho1;
    u = app->u1;
    p = app->p1;
  }

  if ((((xp[0] - xc1) * (xp[0] - xc1) + (xp[1] - yc1) * (xp[1] - yc1)) < r * r) ||
      (((xp[0] - xc2) * (xp[0] - xc2) + (xp[1] - yc2) * (xp[1] - yc2)) < r * r)) {
    rho = 0.01;
    u = 0.0;
    p = 0.01;
  }

  double mom_x = rho * u; // Fluid momentum density (x-direction).
  double mom_y = 0.0; // Fluid momentum density (y-direction).
  double mom_z = 0.0; // Fluid momentum density (z-direction).
  double Etot = p / (gas_gamma - 1.0) + 0.5 * rho * u * u; // Fluid total energy density.

  // Set fluid mass density.
  fout[0] = rho;
  // Set fluid momentum density.
  fout[1] = mom_x;
  fout[2] = mom_y;
  fout[3] = mom_z;
  // Set fluid total energy density.
  fout[4] = Etot;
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

  struct embedded_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  struct gkyl_wv_embed_geo *embed_geo =
    gkyl_wv_embed_geo_new(GKYL_EMBED_REFLECT, evalPhiInit, NULL, &ctx);

  // Fluid equations.
  struct gkyl_wv_eqn *euler = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .embed_geo = embed_geo,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_moment_species fluid = {
    .name = "euler",
    .equation = euler,

    .init = evalEulerInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 2,
    .lower = {0.0, 0.0},
    .upper = {ctx.Lx, ctx.Ly},
    .cells = {NX, NY},

    .geometry =
      {
        .mapc2p = mapc2p,
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .scheme_type = GKYL_MOMENT_WAVE_PROP,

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
  gkyl_wv_embed_geo_release(embed_geo);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

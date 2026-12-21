// MHD blast wave (Gardiner & Stone, JCP 205 (2005); after Balsara & Spicer, JCP 149 (1999)): an
// overpressured disk expands into a plasma of beta 0.2 threaded by an oblique field.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_mhd.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct blast_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double mu0; // Permeability of free space.

  double rho; // Fluid mass density.
  double p_in; // Fluid pressure (disk).
  double p_out; // Fluid pressure (ambient).
  double r0; // Radius of the disk.
  double B0; // Magnetic field strength.
  double theta; // Angle of the magnetic field to the x-axis.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double cfl_frac; // CFL coefficient.
  double glm_alpha; // Damping of the GLM correction potential.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct blast_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double mu0 = 1.0; // Permeability of free space.

  double rho = 1.0; // Fluid mass density.
  double p_in = 10.0; // Fluid pressure (disk).
  double p_out = 0.1; // Fluid pressure (ambient).
  double r0 = 0.1; // Radius of the disk.
  double B0 = 1.0; // Magnetic field strength.
  double theta = pi / 4.0; // Angle of the magnetic field to the x-axis.

  // Simulation parameters.
  int Nx = 128; // Cell count (x-direction).
  int Ny = 192; // Cell count (y-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double Ly = 1.5; // Domain size (y-direction).
  double cfl_frac = 0.7; // CFL coefficient (GLM with dimensional splitting: stable for <= 0.7).
  double glm_alpha = 0.4; // Damping of the GLM correction potential.

  double t_end = 0.2; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct blast_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .mu0 = mu0,
    .rho = rho,
    .p_in = p_in,
    .p_out = p_out,
    .r0 = r0,
    .B0 = B0,
    .theta = theta,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
    .cfl_frac = cfl_frac,
    .glm_alpha = glm_alpha,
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
evalMHDInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct blast_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mu0 = app->mu0;
  double r = sqrt(x * x + y * y);

  double rho = app->rho; // Fluid mass density.
  double u = 0.0; // Fluid velocity (x-direction).
  double v = 0.0; // Fluid velocity (y-direction).
  double w = 0.0; // Fluid velocity (z-direction).
  double p = r < app->r0 ? app->p_in : app->p_out; // Fluid pressure.

  double Bx = app->B0 * cos(app->theta); // Magnetic field (x-direction).
  double By = app->B0 * sin(app->theta); // Magnetic field (y-direction).
  double Bz = 0.0; // Magnetic field (z-direction).

  double mom_x = rho * u; // Fluid momentum density (x-direction).
  double mom_y = rho * v; // Fluid momentum density (y-direction).
  double mom_z = rho * w; // Fluid momentum density (z-direction).
  double Etot = (p / (gas_gamma - 1.0)) + (0.5 * rho * ((u * u) + (v * v) + (w * w))) +
                (0.5 * ((Bx * Bx) + (By * By) + (Bz * Bz)) / mu0); // Fluid total energy density.

  // Set fluid mass density.
  fout[0] = rho;
  // Set fluid momentum density.
  fout[1] = mom_x;
  fout[2] = mom_y;
  fout[3] = mom_z;
  // Set fluid total energy density.
  fout[4] = Etot;
  // Set magnetic field.
  fout[5] = Bx;
  fout[6] = By;
  fout[7] = Bz;
  // Set correction potential.
  fout[8] = 0.0;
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

  struct blast_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Fluid equations.
  struct gkyl_wv_eqn *mhd = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
    .gas_gamma = ctx.gas_gamma,
    .mu0 = ctx.mu0,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_alpha = ctx.glm_alpha,
  });

  struct gkyl_moment_species fluid = {
    .name = "mhd",
    .equation = mhd,

    .init = evalMHDInit,
    .ctx = &ctx,
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 2,
    .lower = {-0.5 * ctx.Lx, -0.5 * ctx.Ly},
    .upper = {0.5 * ctx.Lx, 0.5 * ctx.Ly},
    .cells = {NX, NY},

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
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
  gkyl_wv_eqn_release(mhd);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

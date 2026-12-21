// Brio-Wu shock tube for ideal MHD (M. Brio and C. C. Wu (1988), J. Comput. Phys. 75, 400),
// gas_gamma = 2, B_x = 0.75: a fast rarefaction, a slow compound wave, a contact, a slow shock and
// a fast rarefaction. HLLD fluxes (Miyoshi & Kusano 2005), no divergence treatment (B_x is uniform
// in 1D); 400 cells, copy boundaries, to t = 0.1. Variant of rt_mhd_brio_wu (Roe fluxes) with the
// HLLD Riemann solver. Lua twin: luareg/rt_mhd_brio_wu_hlld.lua.
//
// Figures of merit (156 steps): the L1 differences of the density and of B_y from the last frame of
// rt_mhd_brio_wu, over the mean magnitude of each there, are 1.5e-3 and 1.6e-3.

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

struct brio_wu_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double mu0; // Permeability of free space.

  double rhol; // Left fluid mass density.
  double ul; // Left fluid velocity.
  double pl; // Left fluid pressure.
  double Bx_l; // Left magnetic field (x-direction).
  double By_l; // Left magnetic field (y-direction).

  double rhor; // Right fluid mass density.
  double ur; // Right fluid velocity.
  double pr; // Right fluid pressure.
  double Bx_r; // Right magnetic field (x-direction).
  double By_r; // Right magnetic field (y-direction).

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

struct brio_wu_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 2.0; // Adiabatic index.
  double mu0 = 1.0; // Permeability of free space.

  double rhol = 1.0; // Left fluid mass density.
  double ul = 0.0; // Left fluid velocity.
  double pl = 1.0; // Left fluid pressure.
  double Bx_l = 0.75; // Left magnetic field (x-direction).
  double By_l = 1.0; // Left magnetic field (y-direction).

  double rhor = 0.125; // Right fluid mass density.
  double ur = 0.0; // Right fluid velocity.
  double pr = 0.1; // Right fluid pressure.
  double Bx_r = 0.75; // Right magnetic field (x-direction).
  double By_r = -1.0; // Right magnetic field (y-direction).

  // Simulation parameters.
  int Nx = 400; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double cfl_frac = 0.95; // CFL coefficient.

  double t_end = 0.1; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct brio_wu_ctx ctx = {
    .gas_gamma = gas_gamma,
    .mu0 = mu0,
    .rhol = rhol,
    .ul = ul,
    .pl = pl,
    .Bx_l = Bx_l,
    .By_l = By_l,
    .rhor = rhor,
    .ur = ur,
    .pr = pr,
    .Bx_r = Bx_r,
    .By_r = By_r,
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
evalMHDInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct brio_wu_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mu0 = app->mu0;

  double rhol = app->rhol;
  double ul = app->ul;
  double pl = app->pl;
  double Bx_l = app->Bx_l;
  double By_l = app->By_l;

  double rhor = app->rhor;
  double ur = app->ur;
  double pr = app->pr;
  double Bx_r = app->Bx_r;
  double By_r = app->By_r;

  double rho = 0.0;
  double u = 0.0;
  double p = 0.0;

  double Bx = 0.0;
  double By = 0.0;
  double Bz = 0.0; // Magnetic field (x-direction).

  if (x < 0.5) {
    rho = rhol; // Fluid mass density (left).
    u = ul; // Fluid velocity (left).
    p = pl; // Fluid pressure (left).

    Bx = Bx_l; // Magnetic field (x-direction, left).
    By = By_l; // Magnetic field (y-direction, left).
  } else {
    rho = rhor; // Fluid mass density (right).
    u = ur; // Fluid velocity (right).
    p = pr; // Fluid pressure (right).

    Bx = Bx_r; // Magnetic field (x-direction, right).
    By = By_r; // Magnetic field (y-direction, right).
  }

  double mom_x = rho * u; // Fluid momentum density (x-direction).
  double mom_y = 0.0; // Fluid momentum density (y-direction).
  double mom_z = 0.0; // Fluid momentum density (z-direction).
  double Etot = (p / (gas_gamma - 1.0)) + (0.5 * rho * u * u) +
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

  struct brio_wu_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Fluid equations.
  struct gkyl_wv_eqn *mhd = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
    .gas_gamma = ctx.gas_gamma,
    .mu0 = ctx.mu0,
    .rp_type = WV_MHD_RP_HLLD,
    .divergence_constraint = GKYL_MHD_DIVB_NONE,
  });

  struct gkyl_moment_species fluid = {
    .name = "mhd",
    .equation = mhd,

    .init = evalMHDInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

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
  gkyl_wv_eqn_release(mhd);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

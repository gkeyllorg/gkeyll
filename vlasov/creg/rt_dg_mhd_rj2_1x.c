// Ryu-Jones shock tube 2a with the DG MHD solver (1x, polynomial order 1, characteristic slope
// limiter and positivity limiter; D. Ryu and T. W. Jones (1995), Astrophys. J. 442, 228), gas_gamma
// = 5/3, all three components of the field and the velocity: fast and slow shocks, rotational
// discontinuities and a contact; copy boundaries, to t = 0.2, the Roe flux (Cargo & Gallice) and no
// divergence treatment (B_x is uniform in 1D). The DG twin of moments/creg/rt_mhd_rj2.c.
//
// Figures of merit (serendipity p1, 256 cells, 494 steps): L1 errors of rho, the momentum along x,
// y and z, E, B_y and B_z, over their mean magnitudes, relative to a finite-volume run of the twin
// with 4096 cells averaged to the cells here: 1.8e-3, 2.6e-3, 2.3e-2, 5.4e-3, 1.5e-3, 1.8e-3 and
// 3.0e-3 (the twin: 2.0e-3, 2.8e-3, 3.0e-2, 7.4e-3, 1.6e-3, 2.2e-3 and 4.1e-3 with 256 cells, 0.4
// times that with 512). Lua twin: vlasov/luareg/rt_dg_mhd_rj2_1x_ser_p1.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_mhd.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct rj2_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double mu0; // Permeability of free space.

  double rhol; // Left fluid mass density.
  double ul; // Left fluid velocity (x-direction).
  double vl; // Left fluid velocity (y-direction).
  double wl; // Left fluid velocity (z-direction).
  double pl; // Left fluid pressure.

  double Bx_l; // Left magnetic field (x-direction).
  double By_l; // Left magnetic field (y-direction).
  double Bz_l; // Left magnetic field (z-direction).

  double rhor; // Right fluid mass density.
  double ur; // Right fluid velocity (x-direction).
  double vr; // Right fluid velocity (y-direction).
  double wr; // Right fluid velocity (z-direction).
  double pr; // Right fluid pressure.

  double Bx_r; // Right magnetic field (x-direction).
  double By_r; // Right magnetic field (y-direction).
  double Bz_r; // Right magnetic field (z-direction).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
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

struct rj2_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double mu0 = 1.0; // Permeability of free space.

  double rhol = 1.08; // Left fluid mass density.
  double ul = 1.2; // Left fluid velocity (x-direction).
  double vl = 0.01; // Left fluid velocity (y-direction).
  double wl = 0.5; // Left fluid velocity (z-direction).
  double pl = 0.95; // Left fluid pressure.

  double Bx_l = 2.0 / sqrt(4.0 * pi); // Left magnetic field (x-direction).
  double By_l = 3.6 / sqrt(4.0 * pi); // Left magnetic field (y-direction).
  double Bz_l = 2.0 / sqrt(4.0 * pi); // Left magnetic field (z-direction).

  double rhor = 1.0; // Right fluid mass density.
  double ur = 0.0; // Right fluid velocity (x-direction).
  double vr = 0.0; // Right fluid velocity (y-direction).
  double wr = 0.0; // Right fluid velocity (z-direction).
  double pr = 1.0; // Right fluid pressure.

  double Bx_r = 2.0 / sqrt(4.0 * pi); // Right magnetic field (x-direction).
  double By_r = 4.0 / sqrt(4.0 * pi); // Right magnetic field (y-direction).
  double Bz_r = 2.0 / sqrt(4.0 * pi); // Right magnetic field (z-direction).

  // Simulation parameters.
  int Nx = 256; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.2; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct rj2_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .mu0 = mu0,
    .rhol = rhol,
    .ul = ul,
    .vl = vl,
    .wl = wl,
    .pl = pl,
    .Bx_l = Bx_l,
    .By_l = By_l,
    .Bz_l = Bz_l,
    .rhor = rhor,
    .ur = ur,
    .vr = vr,
    .wr = wr,
    .pr = pr,
    .Bx_r = Bx_r,
    .By_r = By_r,
    .Bz_r = Bz_r,
    .Nx = Nx,
    .Lx = Lx,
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
evalMHDInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct rj2_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mu0 = app->mu0;

  double rhol = app->rhol;
  double ul = app->ul;
  double vl = app->vl;
  double wl = app->wl;
  double pl = app->pl;

  double Bx_l = app->Bx_l;
  double By_l = app->By_l;
  double Bz_l = app->Bz_l;

  double rhor = app->rhor;
  double ur = app->ur;
  double vr = app->vr;
  double wr = app->wr;
  double pr = app->pr;

  double Bx_r = app->Bx_r;
  double By_r = app->By_r;
  double Bz_r = app->Bz_r;

  double rho = 0.0;
  double u = 0.0;
  double v = 0.0;
  double w = 0.0;
  double p = 0.0;

  double Bx = 0.0;
  double By = 0.0;
  double Bz = 0.0; // Magnetic field (z-direction).

  if (x < 0.5) {
    rho = rhol; // Fluid mass density (left).
    u = ul; // Fluid velocity (x-direction, left).
    v = vl; // Fluid velocity (y-direction, left).
    w = wl; // Fluid velocity (z-direction, left).
    p = pl; // Fluid pressure (left).

    Bx = Bx_l; // Magnetic field (x-direction, left).
    By = By_l; // Magnetic field (y-direction, left).
    Bz = Bz_l; // Magnetic field (z-direction, left).
  } else {
    rho = rhor; // Fluid mass density (right).
    u = ur; // Fluid velocity (x-direction, right).
    v = vr; // Fluid velocity (y-direction, right).
    w = wr; // Fluid velocity (z-direction, right).
    p = pr; // Fluid pressure (right).

    Bx = Bx_r; // Magnetic field (x-direction, right).
    By = By_r; // Magnetic field (y-direction, right).
    Bz = Bz_r; // Magnetic field (z-direction, right).
  }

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
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  struct rj2_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Fluid equations.
  struct gkyl_wv_eqn *mhd = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
    .gas_gamma = ctx.gas_gamma,
    .mu0 = ctx.mu0,
    .divergence_constraint = GKYL_MHD_DIVB_NONE,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = mhd,
    .init = evalMHDInit,
    .ctx = &ctx,
    .limit_fluid = true,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,
    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .num_species = 1,
    .species = {{.name = "mhd", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

    .skip_field = true,

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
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
  gkyl_wv_eqn_release(mhd);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

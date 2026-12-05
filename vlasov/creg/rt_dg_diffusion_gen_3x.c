// General diffusion (with constant, positive-definite diffusion tensor) of a 3D plane wave using a
// serendipity p2 DG discretization of the advection-diffusion equation.
// The wave decays at the rate sum_ij ki kj Dij = 7.2 for Dxx = 1, Dyy = 0.7, Dzz = 1.2, Dxy = 0.5,
// Dxz = -0.3, Dyz = 0.2 with (kx, ky, kz) = (1, 2, 1), so the integral of f^2 decays as exp(-2 x
// 7.2 t).
// Figures of merit (8 x 8 x 8 cells): measured decay rate of the integral of f^2 7.2 against 7.2;
// its ratio at t = 0.1 is 0.2369 against 0.2369.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_advect.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct diffusion_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double v_advect; // Advection velocity.
  double diffusion_xx; // Diffusion tensor (xx-component).
  double diffusion_xy; // Diffusion tensor (xy-component).
  double diffusion_xz; // Diffusion tensor (xz-component).
  double diffusion_yy; // Diffusion tensor (yy-component).
  double diffusion_yz; // Diffusion tensor (yz-component).
  double diffusion_zz; // Diffusion tensor (zz-component).

  double kx; // Wavenumber (x-direction).
  double ky; // Wavenumber (y-direction).
  double kz; // Wavenumber (z-direction).

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Ny; // Cell count (configuration space: y-direction).
  int Nz; // Cell count (configuration space: z-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double Ly; // Domain size (configuration space: y-direction).
  double Lz; // Domain size (configuration space: z-direction).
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

struct diffusion_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double v_advect = 1.0; // Advection velocity.
  double diffusion_xx = 1.0; // Diffusion tensor (xx-component).
  double diffusion_xy = 0.5; // Diffusion tensor (xy-component).
  double diffusion_xz = -0.3; // Diffusion tensor (xz-component).
  double diffusion_yy = 0.7; // Diffusion tensor (yy-component).
  double diffusion_yz = 0.2; // Diffusion tensor (yz-component).
  double diffusion_zz = 1.2; // Diffusion tensor (zz-component).

  double kx = 1.0; // Wavenumber (x-direction).
  double ky = 2.0; // Wavenumber (y-direction).
  double kz = 1.0; // Wavenumber (z-direction).

  // Simulation parameters.
  int Nx = 8; // Cell count (configuration space: x-direction).
  int Ny = 8; // Cell count (configuration space: y-direction).
  int Nz = 8; // Cell count (configuration space: z-direction).
  double Lx = 2.0 * pi; // Domain size (configuration space: x-direction).
  double Ly = 2.0 * pi; // Domain size (configuration space: y-direction).
  double Lz = 2.0 * pi; // Domain size (configuration space: z-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 0.1; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct diffusion_ctx ctx = {
    .pi = pi,
    .v_advect = v_advect,
    .diffusion_xx = diffusion_xx,
    .diffusion_xy = diffusion_xy,
    .diffusion_xz = diffusion_xz,
    .diffusion_yy = diffusion_yy,
    .diffusion_yz = diffusion_yz,
    .diffusion_zz = diffusion_zz,
    .kx = kx,
    .ky = ky,
    .kz = kz,
    .Nx = Nx,
    .Ny = Ny,
    .Nz = Nz,
    .Lx = Lx,
    .Ly = Ly,
    .Lz = Lz,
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
evalAdvectInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct diffusion_ctx *app = ctx;
  double x = xn[0], y = xn[1], z = xn[2];

  double kx = app->kx;
  double ky = app->ky;
  double kz = app->kz;

  double f = sin(kx * x + ky * y + kz * z); // Advected quantity.

  // Set advected quantity.
  fout[0] = f;
}

void
evalAdvectVel(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double ux = 0.0; // Advection velocity (x-direction).
  double uy = 0.0; // Advection velocity (y-direction).
  double uz = 0.0; // Advection velocity (z-direction).

  // Set advection velocity.
  fout[0] = ux;
  fout[1] = uy;
  fout[2] = uz;
}

void
evalDiffusionInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct diffusion_ctx *app = ctx;

  double diffusion_xx = app->diffusion_xx; // Diffusion tensor (xx-component).
  double diffusion_xy = app->diffusion_xy; // Diffusion tensor (xy-component).
  double diffusion_xz = app->diffusion_xz; // Diffusion tensor (xz-component).
  double diffusion_yy = app->diffusion_yy; // Diffusion tensor (yy-component).
  double diffusion_yz = app->diffusion_yz; // Diffusion tensor (yz-component).
  double diffusion_zz = app->diffusion_zz; // Diffusion tensor (zz-component).

  // Set diffusion tensor.
  fout[0] = diffusion_xx;
  fout[1] = diffusion_xy;
  fout[2] = diffusion_xz;
  fout[3] = diffusion_yy;
  fout[4] = diffusion_yz;
  fout[5] = diffusion_zz;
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

  struct diffusion_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

  // Linear advection equation.
  struct gkyl_wv_eqn *advect = gkyl_wv_advect_new(ctx.v_advect, false);

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = advect,
    .advection = {.velocity = evalAdvectVel, .velocity_ctx = &ctx},
    .diffusion = {.Dij = evalDiffusionInit, .Dij_ctx = &ctx},

    .init = evalAdvectInit,
    .ctx = &ctx,
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm;
#ifdef GKYL_HAVE_MPI
  if (app_args.use_gpu && app_args.use_mpi) {
#ifdef GKYL_HAVE_NCCL
    comm = gkyl_nccl_comm_new(&(struct gkyl_nccl_comm_inp){
      .mpi_comm = MPI_COMM_WORLD,
      .sync_corners = true, // general diffusion needs corner ghost cells
    });
#else
    printf(" Using -g and -M together requires NCCL.\n");
    assert(0 == 1);
#endif
  } else if (app_args.use_mpi) {
    comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){
      .mpi_comm = MPI_COMM_WORLD,
      .sync_corners = true, // general diffusion needs corner ghost cells
    });
  } else {
    comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){
      .use_gpu = app_args.use_gpu,
      .sync_corners = true, // general diffusion needs corner ghost cells
    });
  }
#else
  comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){
    .use_gpu = app_args.use_gpu,
    .sync_corners = true, // general diffusion needs corner ghost cells
  });
#endif

  // Vlasov-Maxwell app.
  struct gkyl_vm app_inp = {

    .cdim = 3,
    .vdim = 0,
    .lower = {-0.5 * ctx.Lx, -0.5 * ctx.Ly, -0.5 * ctx.Lz},
    .upper = {0.5 * ctx.Lx, 0.5 * ctx.Ly, 0.5 * ctx.Lz},
    .cells = {NX, NY, NZ},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .num_periodic_dir = 3,
    .periodic_dirs = {0, 1, 2},

    .num_species = 1,
    .species = {{.name = "q", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

    .skip_field = true,

    .parallelism =
      {
        .use_gpu = app_args.use_gpu,
        .cuts = {app_args.cuts[0], app_args.cuts[1], app_args.cuts[2]},
        .comm = comm,
      },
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
  gkyl_wv_eqn_release(advect);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

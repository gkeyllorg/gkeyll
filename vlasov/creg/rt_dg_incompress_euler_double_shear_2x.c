// Double shear layer with the incompressible Euler equations (2x). Two tanh shear layers of width
// pi/15 at y = pi/2 and y = 3 pi/2 on a periodic 2 pi box (entry JE13 of A. Hakim's simulation
// journal, ammar-hakim.org/sj/je/je13) are seeded with a k = 1 vorticity perturbation of amplitude
// 1e-3 and roll up; the Rayleigh equation gives the k = 1 mode the growth rate 0.7006, and the
// energy int |grad phi|^2 is an exact invariant. Figures of merit (serendipity p2, 64 x 64 cells,
// 786 steps): the layers have rolled up by t = 12, where the x-dependent part of zeta (all k_x != 0
// Fourier modes) holds 0.739 of int zeta^2 against 2.5e-7 at t = 0; over the run the energy changes
// by -1.2e-7 and the enstrophy int zeta^2 by -1.6%.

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

struct double_shear_ctx {
  double pi; // Pi.
  double rho; // Shear layer width.
  double delta; // Amplitude of the k = 1 vorticity perturbation.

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

struct double_shear_ctx
create_ctx(void)
{
  double pi = M_PI; // Pi.
  double rho = M_PI / 15.0; // Shear layer width.
  double delta = 0.001; // Amplitude of the k = 1 vorticity perturbation.

  int Nx = 64; // Cell count (x-direction).
  int Ny = 64; // Cell count (y-direction).
  double Lx = 2.0 * M_PI; // Domain size (x-direction).
  double Ly = 2.0 * M_PI; // Domain size (y-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 12.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct double_shear_ctx ctx = {
    .pi = pi,
    .rho = rho,
    .delta = delta,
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
  struct double_shear_ctx *app = ctx;
  double x = xn[0], y = xn[1];
  double pi = app->pi;
  double rho = app->rho;

  // Vorticity of two tanh shear layers at y = pi/2 and y = 3 pi/2. Volatile intermediates keep the
  // compiler from fusing the products and sums under -ffast-math, so the C and Lua initial
  // conditions agree to the last bit.
  volatile double y_up = 1.5 * pi;
  volatile double y_lo = 0.5 * pi;
  double chi = 0.0;
  if (y > pi) {
    double arg = (y_up - y) / rho;
    chi = 1.0 / (rho * cosh(arg) * cosh(arg));
  } else {
    double arg = (y - y_lo) / rho;
    chi = -1.0 / (rho * cosh(arg) * cosh(arg));
  }

  // Add the k = 1 perturbation.
  volatile double pert = app->delta * cos(x);
  fout[0] = chi + pert;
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

  struct double_shear_ctx ctx = create_ctx(); // Context for initialization functions.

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

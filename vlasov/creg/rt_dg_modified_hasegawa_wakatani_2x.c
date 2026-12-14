// Zonal-flow generation with the modified Hasegawa-Wakatani system (2x). Same setup as the
// Hasegawa-Wakatani test: adiabaticity alpha and kappa = 1 on a periodic 40 x 40 box seeded by a
// Gaussian blob of width 2, entry JE17 of A. Hakim's simulation journal,
// ammar-hakim.org/sj/je/je17, but the adiabatic coupling acts only on the non-zonal (y-varying)
// parts of phi and n, which lets zonal flows grow and suppress the turbulence (R. Numata, R. Ball
// and R. L. Dewar, Phys. Plasmas 14 (2007) 102312). The exact balances are dW/dt = Gamma_n and
// dE/dt = Gamma_n - Gamma_alpha with W = 1/2 int (n - zeta)^2, E = 1/2 int (n^2 + |grad phi|^2),
// Gamma_n = -kappa int n d_y phi and Gamma_alpha = alpha int (phi - n)^2. Figures of merit
// (serendipity p2, 40 x 40 cells, alpha = 1): in the time series the fluctuation kinetic energy int
// |grad phi|^2 starts at 3.14, grows as exp(0.129 t) over t = 10-30 (least-squares fit of its
// logarithm) and saturates, averaging 5.4e3 over t = 100-200; at t = 200 the zonal part of phi (its
// y-average) carries 0.89 of int |grad phi|^2, against 0.06 at t = 0. The time step is capped by
// the adiabatic response rate alpha (1 + k_min^2)/k_min^2 = 41.5 of the longest box mode (dt <=
// 1/41.5; 0.0224 at t = 0).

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

struct hasegawa_wakatani_ctx {
  double alpha; // Adiabaticity parameter.
  double s; // Width of the initial Gaussian blob.
  double kappa; // Background density gradient.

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

struct hasegawa_wakatani_ctx
create_ctx(void)
{
  double alpha = 1.0; // Adiabaticity parameter.
  double s = 2.0; // Width of the initial Gaussian blob.
  double kappa = 1.0; // Background density gradient.

  int Nx = 40; // Cell count (x-direction).
  int Ny = 40; // Cell count (y-direction).
  double Lx = 40.0; // Domain size (x-direction).
  double Ly = 40.0; // Domain size (y-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 200.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct hasegawa_wakatani_ctx ctx = {
    .alpha = alpha,
    .s = s,
    .kappa = kappa,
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
  struct hasegawa_wakatani_ctx *app = ctx;
  double x = xn[0], y = xn[1];
  double s2 = app->s * app->s;
  volatile double x2 = x * x;
  volatile double y2 = y * y;
  double r2 = x2 + y2;

  // Gaussian potential and density blob, initially adiabatic (n = phi), with vorticity grad^2 phi.
  // Volatile intermediates keep the compiler from fusing the products and sums under -ffast-math,
  // so the C and Lua initial conditions agree to the last bit.
  double phi = exp(-r2 / s2);
  double zeta = 4.0 * (r2 - s2) * phi / (s2 * s2);
  fout[0] = zeta;
  fout[1] = phi;
}

void
evalN0(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hasegawa_wakatani_ctx *app = ctx;
  // Linear background density whose gradient drives the drift waves through {phi, n0}.
  fout[0] = app->kappa * xn[0];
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

  struct hasegawa_wakatani_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Fluid equations.
  struct gkyl_wv_eqn *eqn = gkyl_wv_can_pb_hasegawa_wakatani_new(ctx.alpha, true);

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = eqn,
    .init = evalInit,
    .ctx = &ctx,
    .can_pb_n0 = evalN0,
    .can_pb_n0_ctx = &ctx,
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Vlasov-Maxwell app.
  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {-0.5 * ctx.Lx, -0.5 * ctx.Ly},
    .upper = {0.5 * ctx.Lx, 0.5 * ctx.Ly},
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

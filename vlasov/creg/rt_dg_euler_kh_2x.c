// Kelvin-Helmholtz instability with the DG Euler solver (2x). A dense stream (density 2, velocity
// -0.5) between two lighter streams (density 1, velocity 0.5) at pressure 2.5 with gamma = 1.4,
// after Section 4 of M. Sementilli, R. Zangeneh and J. Chen, Fluids 9 (2024) 52, on a periodic unit
// box; a deterministic multi-mode velocity perturbation of amplitude 0.01 seeds the shear layers
// and the run follows the instability into its nonlinear roll-up. Figures of merit (serendipity p1,
// 64 x 64 cells): the y-directed kinetic energy density grows from 5.4e-4 to 0.095 at the end;
// kinetic energy 0.1886 -> 0.1673 is converted into internal energy 6.2500 -> 6.2713 while mass,
// x-momentum and total energy are conserved to round-off (below 2e-12).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct kh_ctx {
  double pi; // Pi.
  double gas_gamma; // Adiabatic index.
  double rho_in; // Inner fluid mass density.
  double u_in; // Inner fluid velocity (x-direction).
  double rho_out; // Outer fluid mass density.
  double u_out; // Outer fluid velocity (x-direction).
  double p0; // Pressure.
  double yloc; // Half width of the inner fluid (|y| < yloc).
  double alpha; // Velocity perturbation amplitude.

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

struct kh_ctx
create_ctx(void)
{
  double pi = M_PI; // Pi.
  double gas_gamma = 1.4; // Adiabatic index.
  double rho_in = 2.0; // Inner fluid mass density.
  double u_in = -0.5; // Inner fluid velocity (x-direction).
  double rho_out = 1.0; // Outer fluid mass density.
  double u_out = 0.5; // Outer fluid velocity (x-direction).
  double p0 = 2.5; // Pressure.
  double yloc = 0.25; // Half width of the inner fluid (|y| < yloc).
  double alpha = 0.01; // Velocity perturbation amplitude.

  int Nx = 64; // Cell count (x-direction).
  int Ny = 64; // Cell count (y-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double Ly = 1.0; // Domain size (y-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 10.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct kh_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .rho_in = rho_in,
    .u_in = u_in,
    .rho_out = rho_out,
    .u_out = u_out,
    .p0 = p0,
    .yloc = yloc,
    .alpha = alpha,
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
evalEulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct kh_ctx *app = ctx;
  double x = xn[0], y = xn[1];
  double pi = app->pi;
  double gas_gamma = app->gas_gamma;
  double alpha = app->alpha;

  // Shear layers at y = +/- yloc between a dense inner stream and a lighter outer stream.
  bool inner = fabs(y) < app->yloc;
  double rho = inner ? app->rho_in : app->rho_out;
  double vx = inner ? app->u_in : app->u_out;
  double vy = 0.0;
  double p = app->p0;

  // Deterministic multi-mode velocity perturbation (modes 1..4 in x and y, fixed phases).
  double k = 2.0 * pi;
  for (int i = 1; i <= 4; i++) {
    for (int j = 1; j <= 4; j++) {
      double phase = 2.0 * pi * (i * j % 7) / 7.0;
      vx += alpha * sin(i * k * x + j * k * y + phase);
      vy += alpha * sin(i * k * x + j * k * y - phase);
    }
  }

  // Set fluid mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * vx;
  fout[2] = rho * vy;
  fout[3] = 0.0;
  fout[4] = p / (gas_gamma - 1.0) + 0.5 * rho * (vx * vx + vy * vy);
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

  struct kh_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations. Created after the communicator: on GPUs under MPI the communicator
  // selects this rank's device, where the equation's device copy must live.
  struct gkyl_wv_eqn *euler = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {.equation = euler, .init = evalEulerInit, .ctx = &ctx};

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
    .species = {{.name = "euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

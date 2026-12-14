// Shock and entropy wave interaction with the DG Euler solver (1x), the HLLC flux and the
// characteristic slope limiter, the counterpart of moments/creg/rt_euler_shu_osher.c: Example 8 of
// C.-W. Shu and S. Osher (1989), "Efficient implementation of essentially non-oscillatory
// shock-capturing schemes, II", Journal of Computational Physics 83 (1): 32-78, with the wave
// amplitude, the interval and the end time of Section 3.1 of R. Liska and B. Wendroff (2003),
// "Comparison of several difference schemes on 1D and 2D test problems for the Euler equations",
// SIAM Journal on Scientific Computing 25: 995-1017. A Mach 3 shock at x = -4 with (rho, u,
// p) = (3.857143, 2.629369, 10.33333) behind it moves into a gas at rest with the density 1 + 0.2
// sin(5x) and the pressure 1, gamma = 1.4, on [-5, 5] with copy edges, to t = 1.8. There is no
// exact solution: the reference is the same input at 3200 cells (-x 3200), averaged over the cells
// of this grid; the run at 6400 cells differs from it by 0.04% of the mean density (L1 of the
// density cell averages).
//
// Figures of merit (serendipity p1, 400 cells, 1139 steps): the density cell averages differ from
// the reference by 1.06% of the mean density (L1); the largest density cell average is 4.450 at
// x = 1.8375 (reference 4.676 at x = 1.836) and the shock, where the density cell averages fall
// through 2.4, is at x = 2.3950 (reference 2.3963). On the same 400 cells, with one value per cell
// instead of two, the finite-volume counterpart (HLLC flux) differs from this reference by 1.01%,
// with a largest density of 4.438 at x = 1.8375 and the shock at x = 2.3918.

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

struct euler_shu_osher_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.

  double rhol; // Fluid mass density behind the shock.
  double ul; // Fluid velocity behind the shock.
  double pl; // Fluid pressure behind the shock.

  double rhor; // Mean fluid mass density ahead of the shock.
  double pr; // Fluid pressure ahead of the shock.
  double amp; // Amplitude of the density wave ahead of the shock.
  double k_wave; // Wavenumber of the density wave.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double x_min; // Lower domain boundary (x-direction).
  double Lx; // Domain size (x-direction).
  double x_loc; // Shock position.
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

struct euler_shu_osher_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.

  double rhol = 3.857143; // Fluid mass density behind the shock.
  double ul = 2.629369; // Fluid velocity behind the shock.
  double pl = 10.33333; // Fluid pressure behind the shock.

  double rhor = 1.0; // Mean fluid mass density ahead of the shock.
  double pr = 1.0; // Fluid pressure ahead of the shock.
  double amp = 0.2; // Amplitude of the density wave ahead of the shock.
  double k_wave = 5.0; // Wavenumber of the density wave.

  // Simulation parameters.
  int Nx = 400; // Cell count (x-direction).
  double x_min = -5.0; // Lower domain boundary (x-direction).
  double Lx = 10.0; // Domain size (x-direction).
  double x_loc = -4.0; // Shock position.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 1.8; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct euler_shu_osher_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rhol = rhol,
    .ul = ul,
    .pl = pl,
    .rhor = rhor,
    .pr = pr,
    .amp = amp,
    .k_wave = k_wave,
    .Nx = Nx,
    .x_min = x_min,
    .Lx = Lx,
    .x_loc = x_loc,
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
  struct euler_shu_osher_ctx *app = ctx;
  double x = xn[0];
  double gas_gamma = app->gas_gamma;

  // Gas at rest with a density wave ahead of the shock, uniform flow behind it.
  double rho = app->rhor * (1.0 + app->amp * sin(app->k_wave * x));
  double u = 0.0;
  double p = app->pr;
  if (x < app->x_loc) {
    rho = app->rhol;
    u = app->ul;
    p = app->pl;
  }

  // Set fluid mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * u;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p / (gas_gamma - 1.0) + 0.5 * rho * u * u;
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

  struct euler_shu_osher_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_eqn *euler = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = euler,
    .init = evalEulerInit,
    .ctx = &ctx,
    .limit_fluid = true,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {ctx.x_min},
    .upper = {ctx.x_min + ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .num_species = 1,
    .species = {{.name = "euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

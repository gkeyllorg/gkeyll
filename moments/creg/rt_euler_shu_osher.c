// Shock and entropy wave interaction for the Euler equations with the HLLC flux, the finite-volume
// counterpart of vlasov/creg/rt_dg_euler_shu_osher_1x.c: Example 8 of C.-W. Shu and S. Osher
// (1989), "Efficient implementation of essentially non-oscillatory shock-capturing schemes, II",
// Journal of Computational Physics 83 (1): 32-78, with the wave amplitude, the interval and the end
// time of Section 3.1 of R. Liska and B. Wendroff (2003), "Comparison of several difference schemes
// on 1D and 2D test problems for the Euler equations", SIAM Journal on Scientific Computing 25:
// 995-1017. A Mach 3 shock at x = -4 with (rho, u, p) = (3.857143, 2.629369, 10.33333) behind it
// moves into a gas at rest with the density 1 + 0.2 sin(5x) and the pressure 1, gamma = 1.4, on
// [-5, 5] with copy edges, to t = 1.8. There is no exact solution: the reference is the same input
// at 3200 cells (-x 3200), averaged over the cells of this grid; the run at 6400 cells differs from
// it by 0.03% of the mean density (L1 of the density cell averages).
//
// Figures of merit (400 cells, 366 steps): the density differs from the reference by 1.01% of the
// mean density (L1); the largest density is 4.438 at x = 1.8375 (reference 4.677 at x = 1.839) and
// the shock, where the density falls through 2.4, is at x = 2.3918 (reference 2.3959).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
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
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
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
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 1.8; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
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

  // Construct communicator for use in app (before any device object: on GPUs under MPI the
  // communicator selects this rank's device).
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  struct euler_shu_osher_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Fluid equations.
  struct gkyl_wv_eqn *euler = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_moment_species fluid = {
    .name = "euler",
    .equation = euler,

    .init = evalEulerInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {ctx.x_min},
    .upper = {ctx.x_min + ctx.Lx},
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
  gkyl_wv_eqn_release(euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// Shift pulse under the Gamma-driver for the first-order Bona-Masso vacuum Einstein equations with
// 1+log slicing and the integrated Gamma-driver (c = 0.375, the square of the ratio of the shift
// speed to the gauge speed, so mu = 0.75 alpha, and eta = 0), a pure-gauge problem with an exact
// solution: flat space in the coordinates of g_yy = g_zz = 2 and alpha = 0.3, uniform, so that mu =
// 0.225, with a shift beta^x = b0 + f along x only, b0 = 0.1601 and f(x) = eps exp(-4 (x - 1.5)^2)
// at t = 0, B_x^x = f' / 2. The metric, the lapse and the shift are advected along the shift by the
// waves of the Roe flux, limited one by one (monotonized centered); here g_xx = 9 and D_xxx = 0, so
// that the pulse splits into the two families of speeds -beta^x -+ sqrt(mu / g_xx). With s =
// sqrt(mu / 9), F the primitive of f, and y(x, t) the solution of y = x + b0 t + (F(y + s t) - F(y
// - s t)) / (2 s), the exact solution is beta^x = b0 + (f(u) + f(v)) / 2 and g_xx = 9 / j^2, with u
// = y + s t, v = y - s t and j = 1 - (f(u) - f(v)) / (2 s). eps = -0.02, 2200 cells on the periodic
// [0, 110], to t = 200. The state is [gamma_ij, alpha, K_ij, D_kij, A_k, V_i, beta^i, B_k^i].
// Figures of merit (2200 cells, 2789 steps) at t = 200, against the exact solution at the cell
// centres, over 0 < x < 8, which holds the pulse of the family of speed -beta^x + sqrt(mu / g_xx),
// nearly at rest: the RMS and the largest error of beta^x are 1.17e-5 and 6.68e-5 (|f| is at most
// 1e-2 there), the RMS error of g_xx is 1.55e-3, and the RMS of B_x^x - d_x beta^x / 2 and of D_xxx
// - d_x g_xx / 2, by centred differences of the cell averages, are 4.67e-5 and 6.40e-3; every other
// component stays uniform to round-off. Lua twin:
// luareg/rt_vacuum_einstein_gamma_driver_shift_pulse.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct einstein_shift_pulse_ctx {
  // Physical constants (using normalized code units).
  double lapse; // Lapse function.
  double metric_trans; // Metric components g_yy and g_zz.
  double shift_bg; // Uniform part of the shift.
  double eps; // Amplitude of the perturbation of the shift.
  double x_pert; // Centre of the perturbation.
  bool is_simple_wave; // Whether g_xx holds the data of a simple wave (else g_xx = 9).

  // Evolution parameters.
  double excision_threshold; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution; // Spacetime evolution system.
  enum gkyl_spacetime_shift_condition shift_condition; // Spacetime shift condition.
  double shift_driver_c; // Square of the ratio of the shift speed to the gauge speed.
  double shift_driver_eta; // Damping rate of the Gamma-driver.

  // Derived physical quantities (using normalized code units).
  double mu; // Coefficient mu = c f(alpha) alpha^2 of the Gamma-driver.
  double shift_speed; // Shift speed sqrt(mu / 9) at g_xx = 9.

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

struct einstein_shift_pulse_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double lapse = 0.3; // Lapse function.
  double metric_trans = 2.0; // Metric components g_yy and g_zz.
  double shift_bg = 0.1601; // Uniform part of the shift.
  double eps = -0.02; // Amplitude of the perturbation of the shift.
  double x_pert = 1.5; // Centre of the perturbation.
  bool is_simple_wave = false; // Whether g_xx holds the data of a simple wave (else g_xx = 9).

  // Evolution parameters.
  double excision_threshold = 0.0; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing =
    GKYL_1PLUSLOG_SLICING; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution =
    GKYL_EINSTEIN_EVOLUTION; // Spacetime evolution system.
  enum gkyl_spacetime_shift_condition shift_condition =
    GKYL_GAMMA_DRIVER_SHIFT; // Spacetime shift condition.
  double shift_driver_c = 0.375; // Square of the ratio of the shift speed to the gauge speed.
  double shift_driver_eta = 0.0; // Damping rate of the Gamma-driver.

  // Derived physical quantities (using normalized code units).
  double mu = shift_driver_c * 2.0 * lapse; // Coefficient mu = c f(alpha) alpha^2, f = 2 / alpha.
  double shift_speed = sqrt(mu / 9.0); // Shift speed sqrt(mu / 9) at g_xx = 9.

  // Simulation parameters.
  int Nx = 2200; // Cell count (x-direction).
  double Lx = 110.0; // Domain size (x-direction).
  double cfl_frac = 0.6; // CFL coefficient.

  double t_end = 200.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct einstein_shift_pulse_ctx ctx = {
    .lapse = lapse,
    .metric_trans = metric_trans,
    .shift_bg = shift_bg,
    .eps = eps,
    .x_pert = x_pert,
    .is_simple_wave = is_simple_wave,
    .excision_threshold = excision_threshold,
    .spacetime_slicing = spacetime_slicing,
    .spacetime_evolution = spacetime_evolution,
    .shift_condition = shift_condition,
    .shift_driver_c = shift_driver_c,
    .shift_driver_eta = shift_driver_eta,
    .mu = mu,
    .shift_speed = shift_speed,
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
evalVacuumEinsteinInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  double x = xn[0];
  struct einstein_shift_pulse_ctx *app = ctx;

  // Perturbation of the shift and its derivative, at the periodic distance from its centre.
  double dist = x - app->x_pert - app->Lx * floor((x - app->x_pert) / app->Lx + 0.5);
  double pert = app->eps * exp(-4.0 * dist * dist);
  double pert_der = -8.0 * dist * pert;

  for (int i = 0; i < 64; i++) {
    fout[i] = 0.0;
  }

  // Metric g_xx, g_yy, g_zz and lapse.
  double wave_speed = app->shift_speed + pert;
  fout[0] = app->is_simple_wave ? app->mu / (wave_speed * wave_speed) : 9.0;
  fout[4] = app->metric_trans;
  fout[8] = app->metric_trans;
  fout[9] = app->lapse;

  // D_xxx = d_x g_xx / 2.
  fout[19] = app->is_simple_wave ? -app->mu * pert_der / (wave_speed * wave_speed * wave_speed) :
                                   0.0;

  // Shift beta^x and B_x^x = d_x beta^x / 2.
  fout[52] = app->shift_bg + pert;
  fout[55] = 0.5 * pert_der;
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

  struct einstein_shift_pulse_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {
    .name = "vacuum_einstein_gamma_driver_shift_pulse",

    .ndim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .scheme_type = GKYL_MOMENT_WAVE_PROP,
    .mp_recon = app_args.mp_recon,

    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .spacetime =
      {
        .evolve = true,
        .excision_threshold = ctx.excision_threshold,
        .spacetime_slicing = ctx.spacetime_slicing,
        .spacetime_evolution = ctx.spacetime_evolution,
        .shift_condition = ctx.shift_condition,
        .shift_driver_c = ctx.shift_driver_c,
        .shift_driver_eta = ctx.shift_driver_eta,
        .rp_type = WV_VACUUM_EINSTEIN_RP_ROE,
        .init = evalVacuumEinsteinInit,
        .ctx = &ctx,
      },

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
  };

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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

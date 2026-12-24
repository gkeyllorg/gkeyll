// Gauge pulse in flat space for the first-order Bona-Masso vacuum Einstein equations with 1+log
// slicing, the integrated Gamma-driver (c = 0.375, the square of the ratio of the shift speed to
// the gauge speed, so mu = 0.75 alpha, and eta = 1) and radiative edges: alpha = 1 + A exp(-r^2 /
// w^2), A = 1e-3, w = 1, A_k = d_k ln(alpha), gamma_ij = delta_ij and the rest zero, on [-4, 4]^3.
// The radiative edges set the ghost state by characteristic field in the frame of each face
// (GKYL_SPECIES_RADIATIVE): the fields that leave the box extrapolate their departure from flat
// space with its fall-off in the distance r from the origin, the fields that enter take the
// fall-off of the boundary cell, and the fields of speed 0 keep the values of the boundary cell.
// HLL flux, 24 x 24 x 24 cells, to t = 10, by when the gauge waves (speed sqrt(2) in flat space)
// have left the box. The state is [gamma_ij, alpha, K_ij, D_kij, A_k, V_i, beta^i, B_k^i].
// Figures of merit (24 x 24 x 24 cells, 27 steps): the largest |alpha - 1|, 9.0e-4 at t = 0 and
// 9.8e-6 at t = 10, where alpha - 1 lies in [-9.8e-6, -3.8e-6] (mean -8.2e-6), and the largest
// departure of any other component from flat space at t = 10, 7.6e-6 (gamma_ij; K_ij 7.7e-7, beta^i
// 6.3e-7). Lua twin: luareg/rt_vacuum_einstein_gamma_driver_gauge_pulse_3x.lua.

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

struct einstein_gauge_pulse_ctx {
  // Physical constants (using normalized code units).
  double amp; // Amplitude of the departure of the lapse from 1.
  double width; // Width of the pulse.

  // Evolution parameters.
  double excision_threshold; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution; // Spacetime evolution system.
  enum gkyl_spacetime_shift_condition shift_condition; // Spacetime shift condition.
  double shift_driver_c; // Square of the ratio of the shift speed to the gauge speed.
  double shift_driver_eta; // Damping rate of the Gamma-driver.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  int Nz; // Cell count (z-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double Lz; // Domain size (z-direction).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct einstein_gauge_pulse_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double amp = 1.0e-3; // Amplitude of the departure of the lapse from 1.
  double width = 1.0; // Width of the pulse.

  // Evolution parameters.
  double excision_threshold = 0.0; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing =
    GKYL_1PLUSLOG_SLICING; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution =
    GKYL_EINSTEIN_EVOLUTION; // Spacetime evolution system.
  enum gkyl_spacetime_shift_condition shift_condition =
    GKYL_GAMMA_DRIVER_SHIFT; // Spacetime shift condition.
  double shift_driver_c = 0.375; // Square of the ratio of the shift speed to the gauge speed.
  double shift_driver_eta = 1.0; // Damping rate of the Gamma-driver.

  // Simulation parameters.
  int Nx = 24; // Cell count (x-direction).
  int Ny = 24; // Cell count (y-direction).
  int Nz = 24; // Cell count (z-direction).
  double Lx = 8.0; // Domain size (x-direction).
  double Ly = 8.0; // Domain size (y-direction).
  double Lz = 8.0; // Domain size (z-direction).
  double cfl_frac = 0.8; // CFL coefficient.

  double t_end = 10.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct einstein_gauge_pulse_ctx ctx = {
    .amp = amp,
    .width = width,
    .excision_threshold = excision_threshold,
    .spacetime_slicing = spacetime_slicing,
    .spacetime_evolution = spacetime_evolution,
    .shift_condition = shift_condition,
    .shift_driver_c = shift_driver_c,
    .shift_driver_eta = shift_driver_eta,
    .Nx = Nx,
    .Ny = Ny,
    .Nz = Nz,
    .Lx = Lx,
    .Ly = Ly,
    .Lz = Lz,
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
  double x = xn[0], y = xn[1], z = xn[2];
  struct einstein_gauge_pulse_ctx *app = ctx;

  double amp = app->amp;
  double width = app->width;

  double pulse = amp * exp(-((x * x) + (y * y) + (z * z)) / (width * width));
  double lapse = 1.0 + pulse;

  // Derivatives of the logarithm of the lapse.
  double lapse_der_coeff = -2.0 * pulse / (width * width * lapse);

  for (int i = 0; i < 64; i++) {
    fout[i] = 0.0;
  }

  // Set spatial metric tensor (flat).
  fout[0] = 1.0;
  fout[4] = 1.0;
  fout[8] = 1.0;

  // Set lapse gauge variable.
  fout[9] = lapse;

  // Set lapse function derivatives.
  fout[46] = lapse_der_coeff * x;
  fout[47] = lapse_der_coeff * y;
  fout[48] = lapse_der_coeff * z;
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

  struct einstein_gauge_pulse_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

  // Moment app.
  struct gkyl_moment app_inp = {
    .name = "vacuum_einstein_gamma_driver_gauge_pulse_3x",

    .ndim = 3,
    .lower = {-0.5 * ctx.Lx, -0.5 * ctx.Ly, -0.5 * ctx.Lz},
    .upper = {0.5 * ctx.Lx, 0.5 * ctx.Ly, 0.5 * ctx.Lz},
    .cells = {NX, NY, NZ},
    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .spacetime =
      {
        .evolve = true,
        .excision_threshold = ctx.excision_threshold,
        .spacetime_slicing = ctx.spacetime_slicing,
        .spacetime_evolution = ctx.spacetime_evolution,
        .shift_condition = ctx.shift_condition,
        .shift_driver_c = ctx.shift_driver_c,
        .shift_driver_eta = ctx.shift_driver_eta,
        .init = evalVacuumEinsteinInit,
        .ctx = &ctx,
        .bcx =
          {.lower = {.type = GKYL_SPECIES_RADIATIVE}, .upper = {.type = GKYL_SPECIES_RADIATIVE}},
        .bcy =
          {.lower = {.type = GKYL_SPECIES_RADIATIVE}, .upper = {.type = GKYL_SPECIES_RADIATIVE}},
        .bcz =
          {.lower = {.type = GKYL_SPECIES_RADIATIVE}, .upper = {.type = GKYL_SPECIES_RADIATIVE}},
      },

    .scheme_type = GKYL_MOMENT_WAVE_PROP,
    .mp_recon = app_args.mp_recon,

    .cfl_frac = ctx.cfl_frac,

    .parallelism =
      {
        .use_gpu = app_args.use_gpu,
        .cuts = {app_args.cuts[0], app_args.cuts[1], app_args.cuts[2]},
        .comm = comm,
      },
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

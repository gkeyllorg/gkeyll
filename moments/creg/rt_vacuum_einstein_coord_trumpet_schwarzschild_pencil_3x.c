// Schwarzschild black hole on a mapped grid for the first-order Bona-Masso vacuum Einstein
// equations: mass M = 1 from the data of the stationary 1+log slice in isotropic coordinates (the
// trumpet; extrinsic curvature in York's sign), with 1+log slicing and the shift held at its value
// on the slice, on which the data are stationary; Roe flux, each wave limited (monotonized
// centered). The grid is a pencil about the x axis: computational coordinates (s, u, v) with (x,
// y, z) = e^s (1, u, v) / sqrt(1 + u^2 + v^2), 128 cells in s from ln(0.25) to ln(200), so that
// the isotropic radius r = e^s runs from 0.25, inside the horizon (r = 0.83), to 200, and 3 cells
// in u and in v on [-1.5 ds, 1.5 ds], ds the cell size in s. The edges of u and v are planes
// through the origin, mirror edges of the topology with reflecting conditions (the mirror image of
// the state); the inner edge is an outflow edge (the characteristic fields that leave are
// extrapolated and none enters) and the outer edge is radiative. The tensors of the state are in
// the Cartesian basis of (x, y, z): [gamma_ij, alpha, K_ij, D_kij, A_k, V_i, beta^i, B_k^i]. To t
// = 20. Figures of merit (128 cells in s, 392 steps; 64 cells, 218 steps, and 256 cells, 748
// steps, in parentheses: -x, the cell size in u and v follows that in s): the data are stationary,
// so the change from the initial frame at t = 20 is the error. Over the cells with r < 0.6 the RMS
// change of the metric is 2.3e-2 of the RMS of the metric (1.1e-1, 5.4e-3) and that of K is 4.8e-2
// of the RMS of K (2.0e-1, 1.2e-2); over 0.6 <= r < 2.5 they are 2.2e-2 (1.1e-1, 5.3e-3) and
// 4.9e-2 (2.2e-1, 1.2e-2), and over 2.5 <= r < 20, 3.4e-3 (1.6e-2, 8.0e-4) and 1.9e-2 (9.5e-2,
// 4.3e-3). The lapse of the innermost cell on the axis goes from 0.1385 to 0.1469 (0.1420 to
// 0.1833, 0.1367 to 0.1387), and the shift does not change. Lua twin:
// luareg/rt_vacuum_einstein_coord_trumpet_schwarzschild_pencil_3x.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_gr_blackhole_trumpet.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct einstein_trumpet_ctx {
  // Spacetime parameters (using geometric units).
  double mass; // Mass of the black hole.
  double excision_radius; // Isotropic radius of the excision region of the initial data.

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime;

  // Evolution parameters.
  double excision_threshold; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution; // Spacetime evolution system.
  enum gkyl_spacetime_shift_condition shift_condition; // Spacetime shift condition.
  double shift_driver_c; // Square of the ratio of the shift speed to the gauge speed.
  double shift_driver_eta; // Damping rate of the Gamma-driver.

  // Simulation parameters.
  int Ns; // Cell count (radial direction).
  int Nu; // Cell count (first angular direction).
  int Nv; // Cell count (second angular direction).
  double rad_inner; // Isotropic radius of the inner edge.
  double rad_outer; // Isotropic radius of the outer edge.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct einstein_trumpet_ctx
create_ctx(void)
{
  // Spacetime parameters (using geometric units).
  double mass = 1.0; // Mass of the black hole.
  double excision_radius = 1.0e-3; // Isotropic radius of the excision region of the initial data.

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_trumpet_inew(
    &(struct gkyl_gr_blackhole_trumpet_inp){.mass = mass, .excision_radius = excision_radius}
  );

  // Evolution parameters.
  double excision_threshold = 0.0; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing =
    GKYL_1PLUSLOG_SLICING; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution =
    GKYL_EINSTEIN_EVOLUTION; // Spacetime evolution system.
  enum gkyl_spacetime_shift_condition shift_condition =
    GKYL_HELD_SHIFT; // Spacetime shift condition.
  double shift_driver_c = 0.375; // Square of the ratio of the shift speed to the gauge speed.
  double shift_driver_eta = 0.0; // Damping rate of the Gamma-driver.

  // Simulation parameters.
  int Ns = 128; // Cell count (radial direction).
  int Nu = 3; // Cell count (first angular direction).
  int Nv = 3; // Cell count (second angular direction).
  double rad_inner = 0.25; // Isotropic radius of the inner edge.
  double rad_outer = 200.0; // Isotropic radius of the outer edge.
  double cfl_frac = 0.4; // CFL coefficient.

  double t_end = 20.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct einstein_trumpet_ctx ctx = {
    .mass = mass,
    .excision_radius = excision_radius,
    .spacetime = spacetime,
    .excision_threshold = excision_threshold,
    .spacetime_slicing = spacetime_slicing,
    .spacetime_evolution = spacetime_evolution,
    .shift_condition = shift_condition,
    .shift_driver_c = shift_driver_c,
    .shift_driver_eta = shift_driver_eta,
    .Ns = Ns,
    .Nu = Nu,
    .Nv = Nv,
    .rad_inner = rad_inner,
    .rad_outer = rad_outer,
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

// Gnomonic map: physical coordinates (x, y, z) from computational coordinates (s, u, v).
static inline void
mapc2p(double t, const double *zc, double *xp, void *ctx)
{
  double s = zc[0], u = zc[1], v = zc[2];
  double rad_x = exp(s) / sqrt(1.0 + (u * u) + (v * v));

  xp[0] = rad_x;
  xp[1] = rad_x * u;
  xp[2] = rad_x * v;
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

  struct einstein_trumpet_ctx ctx = create_ctx(); // Context for initialization functions.

  int NS = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Ns);
  int NU = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Nu);
  int NV = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nv);

  // Cell size in s, the logarithm of the isotropic radius: the cells have the same size in u and v.
  double ds = log(ctx.rad_outer / ctx.rad_inner) / NS;

  // Moment app.
  struct gkyl_moment app_inp = {
    .name = "vacuum_einstein_coord_trumpet_schwarzschild_pencil_3x",

    .ndim = 3,
    .lower = {log(ctx.rad_inner), -0.5 * NU * ds, -0.5 * NV * ds},
    .upper = {log(ctx.rad_outer), 0.5 * NU * ds, 0.5 * NV * ds},
    .cells = {NS, NU, NV},
    .geometry =
      {
        .mapc2p = mapc2p,
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_MIRROR, .upper = GKYL_TOPOLOGY_MIRROR},
            {.lower = GKYL_TOPOLOGY_MIRROR, .upper = GKYL_TOPOLOGY_MIRROR},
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
        .rp_type = WV_VACUUM_EINSTEIN_RP_ROE,
        .proj_id = GKYL_PROJ_GR_SPACETIME,
        .metric = ctx.spacetime,
        .bcx = {.lower = {.type = GKYL_SPECIES_OUTFLOW}, .upper = {.type = GKYL_SPECIES_RADIATIVE}},
        .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
        .bcz = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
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
  gkyl_gr_spacetime_release(ctx.spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

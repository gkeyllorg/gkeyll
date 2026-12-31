// Schwarzschild black hole on a mapped grid for the Z4 form of the first-order vacuum Einstein
// equations, with its constraints damped: mass M = 1 from the data of the stationary 1+log slice in
// isotropic coordinates (the trumpet; extrinsic curvature in York's sign), with 1+log slicing and
// the integrated Gamma-driver (c = 0.375, the square of the ratio of the shift speed to the gauge
// speed, and eta = 0.25) from the shift of the slice; Roe flux, each wave limited (monotonized
// centered). Theta and Z_i are damped with kappa_1 / alpha in place of kappa_1 (kappa_1 = 0.5,
// kappa_2 = 0), and D_kij - d_k gamma_ij / 2 at the rate alpha (kappa_D = 1). The grid is a pencil
// about the x axis: computational coordinates (s, u, v) with (x, y, z) = e^s (1, u, v) / sqrt(1 +
// u^2 + v^2), 64 cells in s from ln(0.25) to ln(200), so that the isotropic radius r = e^s runs
// from 0.25, inside the horizon (r = 0.83), to 200, 12 cells in u and 8 in v, of the size ds of
// those in s, so that abs(u) < 0.63 and abs(v) < 0.42. The edges of u and v are planes through the
// origin, mirror edges of the topology with reflecting conditions (the mirror image of the state);
// the inner edge is an outflow edge (the characteristic fields that leave are extrapolated and none
// enters) and the outer edge is radiative. The tensors of the state are in the Cartesian basis of
// (x, y, z): [gamma_ij, alpha, K_ij, D_kij, A_k, V_i, beta^i, B_k^i, Theta]. To t = 40. Figures of
// merit at t = 40 for 0.25 <= r < 0.6, 0.6 <= r < 2.5 and 2.5 <= r < 20 (470 steps; 128 x 24 x 16
// cells, -x 128 -y 24 -z 16, 856 steps, in parentheses). With d_s = x^k d_k along a radial line of
// cells, by centred differences of the cell averages: the RMS of x^k D_kij - d_s gamma_ij / 2
// relative to the RMS of x^k D_kij is 1.8e-2, 9.3e-3 and 2.7e-3 (6.9e-3, 2.9e-3 and 7.6e-4), and
// that of x^k A_k - d_s ln(alpha) relative to the RMS of x^k A_k is 6.3e-2, 2.3e-2 and 1.1e-2
// (1.9e-2, 6.8e-3 and 3.7e-3). The largest abs(Theta) is 2.1e-2, 7.6e-3 and 1.7e-3 (2.0e-2, 2.5e-3
// and 4.7e-4). The mass (R / 2) (1 + (R K_t)^2 - (d_s R)^2 / (r^2 gamma_rr)), 1 for the exact
// solution, with gamma_rr the radial component of the metric, R = r sqrt(gamma_t), gamma_t and the
// numerator of K_t = K_tt / gamma_t the means of the two diagonal components normal to the radius,
// lies between 0.934 and 0.992, 0.955 and 0.979, and 0.893 and 0.951 (0.970 and 1.019, 0.986 and
// 0.996, and 0.972 and 0.987). The exact solution is spherical: the largest difference of the lapse
// over the cells of one s, relative to their mean, is 1.8e-2, 7.7e-3 and 4.2e-3 (1.1e-2, 3.0e-3 and
// 9.2e-4). Lua twin:
// luareg/rt_vacuum_einstein_z4_coord_trumpet_gamma_driver_schwarzschild_pencil_3x.lua.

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
  double z4_kappa1; // Damping rate of the Z4 fields.
  bool z4_kappa1_over_lapse; // Is z4_kappa1 divided by the lapse?
  double z4_kappa_d; // Damping rate of the constraint of the derivatives of the metric.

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
    GKYL_Z4_EVOLUTION; // Spacetime evolution system.
  enum gkyl_spacetime_shift_condition shift_condition =
    GKYL_GAMMA_DRIVER_SHIFT; // Spacetime shift condition.
  double shift_driver_c = 0.375; // Square of the ratio of the shift speed to the gauge speed.
  double shift_driver_eta = 0.25; // Damping rate of the Gamma-driver.
  double z4_kappa1 = 0.5; // Damping rate of the Z4 fields.
  bool z4_kappa1_over_lapse = true; // Is z4_kappa1 divided by the lapse?
  double z4_kappa_d = 1.0; // Damping rate of the constraint of the derivatives of the metric.

  // Simulation parameters.
  int Ns = 64; // Cell count (radial direction).
  int Nu = 12; // Cell count (first angular direction).
  int Nv = 8; // Cell count (second angular direction).
  double rad_inner = 0.25; // Isotropic radius of the inner edge.
  double rad_outer = 200.0; // Isotropic radius of the outer edge.
  double cfl_frac = 0.4; // CFL coefficient.

  double t_end = 40.0; // Final simulation time.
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
    .z4_kappa1 = z4_kappa1,
    .z4_kappa1_over_lapse = z4_kappa1_over_lapse,
    .z4_kappa_d = z4_kappa_d,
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
    .name = "vacuum_einstein_z4_coord_trumpet_gamma_driver_schwarzschild_pencil_3x",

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
        .z4_kappa1 = ctx.z4_kappa1,
        .z4_kappa1_over_lapse = ctx.z4_kappa1_over_lapse,
        .z4_kappa_d = ctx.z4_kappa_d,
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

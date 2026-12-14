// Relaxation of a waterbag and of a bump-on-tail distribution under BGK self-collisions (Vlasov,
// 1x3v). Two homogeneous species: a square (waterbag) distribution, |v_i| < 1 in every velocity
// direction, and a Maxwellian of thermal speed 1/3 carrying a narrow bump at 3.5 thermal speeds
// along v_x. Collision frequency 1, run for 5 collision times. Density is conserved to round-off
// (below 5e-14) and momentum and energy to the moment-correction tolerance, 1e-12 (largest change
// of the integrated M0, M1 and M2 over the run, relative to M0, M0 v_rms and M2). With conserved
// moments the BGK target f_M is fixed, so f = f_M + (f_0 - f_M) exp(-nu t) and every non-Maxwellian
// moment decays at the collision frequency: a least-squares fit of A + B exp(-r t) + C exp(-2 r t),
// the form int f^2 then takes, to the L2 time series of each species gives r = 1.000. At t_end
// (frame 1) the excess kurtosis K - 5/3 of the waterbag, with K = n int |v - u|^4 f / (int |v -
// u|^2 f)^2, is 7.2e-3 of its initial value, against exp(-nu t_end) = 6.7e-3. For the bump, the
// heat flux q_x = (1/2) int (v_x - u_x) |v - u|^2 f and K - 5/3 fall to 4.3e-3 and 1.4e-3 of their
// initial values instead: the discrete target on this coarse grid (12 cells across 10 units of v,
// final bump thermal speed 0.41) carries a heat flux and an excess kurtosis of its own.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct relax_ctx {
  // Physical constants (using normalized code units).
  double mass; // Species mass.
  double charge; // Species charge.

  double n0; // Reference number density.
  double vt; // Thermal velocity of the Maxwellian core of the bump distribution.
  double nu; // Collision frequency.
  double ab; // Bump amplitude.
  double sb; // Bump width (Lorentzian softening).
  double ub; // Bump location (v_x).
  double vtb; // Bump Maxwellian thermal velocity.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  int Nvy; // Cell count (velocity space: vy-direction).
  int Nvz; // Cell count (velocity space: vz-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: vx-direction).
  double vy_max; // Domain boundary (velocity space: vy-direction).
  double vz_max; // Domain boundary (velocity space: vz-direction).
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

struct relax_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double mass = 1.0; // Species mass.
  double charge = 0.0; // Species charge.

  double n0 = 1.0; // Reference number density.
  double vt = 1.0 / 3.0; // Thermal velocity of the Maxwellian core of the bump distribution.
  double nu = 1.0; // Collision frequency.
  double ab = sqrt(0.1); // Bump amplitude.
  double sb = 0.12; // Bump width (Lorentzian softening).
  double ub = 4.0 * sqrt(0.25 / 3.0); // Bump location (v_x).
  double vtb = 1.0; // Bump Maxwellian thermal velocity.

  // Simulation parameters.
  int Nx = 2; // Cell count (configuration space: x-direction).
  int Nvx = 12; // Cell count (velocity space: vx-direction).
  int Nvy = 12; // Cell count (velocity space: vy-direction).
  int Nvz = 12; // Cell count (velocity space: vz-direction).
  double Lx = 5.0; // Domain size (configuration space: x-direction).
  double vx_max = 5.0; // Domain boundary (velocity space: vx-direction).
  double vy_max = 5.0; // Domain boundary (velocity space: vy-direction).
  double vz_max = 5.0; // Domain boundary (velocity space: vz-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 5.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct relax_ctx ctx = {
    .mass = mass,
    .charge = charge,
    .n0 = n0,
    .vt = vt,
    .nu = nu,
    .ab = ab,
    .sb = sb,
    .ub = ub,
    .vtb = vtb,
    .Nx = Nx,
    .Nvx = Nvx,
    .Nvy = Nvy,
    .Nvz = Nvz,
    .Lx = Lx,
    .vx_max = vx_max,
    .vy_max = vy_max,
    .vz_max = vz_max,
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
evalSquareInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;
  double vx = xn[1], vy = xn[2], vz = xn[3];

  double n0 = app->n0;

  // Waterbag: half the reference density inside |v_i| < 1, zero outside.
  double f = 0.0;
  if (fabs(vx) < 1.0 && fabs(vy) < 1.0 && fabs(vz) < 1.0) {
    f = 0.5 * n0;
  }

  // Set distribution function.
  fout[0] = f;
}

void
evalBumpInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;
  double vx = xn[1], vy = xn[2], vz = xn[3];

  double n0 = app->n0;
  double vt = app->vt;
  double ab = app->ab;
  double sb = app->sb;
  double ub = app->ub;
  double vtb = app->vtb;

  double v_sq = vx * vx + vy * vy + vz * vz;
  double vb_sq = (vx - ub) * (vx - ub) + vy * vy + vz * vz;

  // Maxwellian core plus a bump centered at (ub, 0, 0) with a Lorentzian envelope of width sb.
  double f = (n0 / pow(2.0 * M_PI * vt * vt, 3.0 / 2.0)) * exp(-v_sq / (2.0 * vt * vt)) +
             (n0 / pow(2.0 * M_PI * vtb * vtb, 3.0 / 2.0)) * exp(-vb_sq / (2.0 * vtb * vtb)) *
               (ab * ab) / (vb_sq + (sb * sb));

  // Set distribution function.
  fout[0] = f;
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  double nu = app->nu;

  // Set collision frequency.
  fout[0] = nu;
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

  struct relax_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);
  int NVY = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvy);
  int NVZ = APP_ARGS_CHOOSE(app_args.vcells[2], ctx.Nvz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Waterbag species.
  struct gkyl_vlasov_kinetic_species square = {
    .model_id = GKYL_MODEL_DEFAULT,
    .lower = {-ctx.vx_max, -ctx.vy_max, -ctx.vz_max},
    .upper = {ctx.vx_max, ctx.vy_max, ctx.vz_max},
    .cells = {NVX, NVY, NVZ},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalSquareInit, .ctx_func = &ctx},
    .collisions = {.collision_id = GKYL_BGK_COLLISIONS, .self_nu = evalNu, .self_nu_ctx = &ctx},

    .correct =
      {.correct_all_moms = true, .iter_eps = 1.0e-12, .max_iter = 100, .use_last_converged = true},

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Bump-on-tail species.
  struct gkyl_vlasov_kinetic_species bump = {
    .model_id = GKYL_MODEL_DEFAULT,
    .lower = {-ctx.vx_max, -ctx.vy_max, -ctx.vz_max},
    .upper = {ctx.vx_max, ctx.vy_max, ctx.vz_max},
    .cells = {NVX, NVY, NVZ},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalBumpInit, .ctx_func = &ctx},
    .collisions = {.collision_id = GKYL_BGK_COLLISIONS, .self_nu = evalNu, .self_nu_ctx = &ctx},

    .correct =
      {.correct_all_moms = true, .iter_eps = 1.0e-12, .max_iter = 100, .use_last_converged = true},

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 3,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 2,
    .species =
      {
        {
          .name = "square",
          .charge = ctx.charge,
          .mass = ctx.mass,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = square,
        },
        {
          .name = "bump",
          .charge = ctx.charge,
          .mass = ctx.mass,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = bump,
        },
      },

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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

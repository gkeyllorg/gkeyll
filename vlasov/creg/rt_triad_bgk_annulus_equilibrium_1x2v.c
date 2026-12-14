// Rotating equilibrium of a neutral gas in an annulus (polar coordinates, orthonormal triad) with
// implicit BGK collisions through the triad Vlasov solver (1x2v). With uniform density, temperature
// T = r^(3/2) and azimuthal velocity V_theta = sqrt(3 r^(3/2) / 2), the centrifugal force balances
// the pressure gradient exactly, n V_theta^2 / r = d(nT)/dr, so the Euler state is stationary
// between reflecting walls at r = 0.5 and 1.5; the kinetic solution must keep the density,
// temperature and rotation profiles fixed over t = 0.5 (a sound crossing). Figures of merit
// (serendipity p2, 32 x 12 x 12 cells, 995 steps): over t = 0.5 the density changes by at most
// 5.0e-3 (relative), the temperature by 5.1e-3 and the rotation velocity by 8.0e-4; the projected
// profiles match T = r^(3/2) and V_theta = sqrt(3 r^(3/2) / 2) to 2e-7; mass and energy conserved
// to round-off (below 2e-13).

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

struct annulus_equilibrium_ctx {
  double mass; // Neutral mass.
  double charge; // Neutral charge.
  double n0; // Number density.
  double vt; // Thermal velocity.
  double nu; // Collision frequency.

  int Nr; // Cell count (configuration space: radial direction).
  int Nvr; // Cell count (velocity space: radial direction).
  int Nvtheta; // Cell count (velocity space: angular direction).
  double Lr; // Domain size (configuration space: radial direction).
  double vr_max; // Domain boundary (velocity space: radial direction).
  double vtheta_lo; // Lower boundary of the azimuthal velocity domain.
  double vtheta_hi; // Upper boundary of the azimuthal velocity domain.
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

struct annulus_equilibrium_ctx
create_ctx(void)
{
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.
  double n0 = 1.0; // Number density.
  double vt = 1.0; // Thermal velocity.
  double nu = 15000.0; // Collision frequency.

  int Nr = 32; // Cell count (configuration space: radial direction).
  int Nvr = 12; // Cell count (velocity space: radial direction).
  int Nvtheta = 12; // Cell count (velocity space: angular direction).
  double Lr = 1.0; // Domain size (configuration space: radial direction).
  double vr_max = 6.0 * vt; // Domain boundary (velocity space: radial direction).
  double vtheta_lo = -4.0 * vt; // Lower boundary of the azimuthal velocity domain.
  double vtheta_hi = 8.0 * vt; // Upper boundary of the azimuthal velocity domain.
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 0.5; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct annulus_equilibrium_ctx ctx = {
    .mass = mass,
    .charge = charge,
    .n0 = n0,
    .vt = vt,
    .nu = nu,
    .Nr = Nr,
    .Nvr = Nvr,
    .Nvtheta = Nvtheta,
    .Lr = Lr,
    .vr_max = vr_max,
    .vtheta_lo = vtheta_lo,
    .vtheta_hi = vtheta_hi,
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
evalDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct annulus_equilibrium_ctx *app = ctx;
  double r = xn[0];

  // Uniform density times the metric determinant.
  fout[0] = r * app->n0;
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct annulus_equilibrium_ctx *app = ctx;
  double r = xn[0];

  // Temperature profile T = r^(3/2).
  fout[0] = r * sqrt(r);
}

void
evalVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct annulus_equilibrium_ctx *app = ctx;
  double r = xn[0];

  // Azimuthal rotation balancing the pressure gradient: n V_theta^2 / r = d(n T)/dr.
  fout[0] = 0.0;
  fout[1] = sqrt(1.5 * r * sqrt(r) / app->n0);
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct annulus_equilibrium_ctx *app = ctx;
  // Set collision frequency.
  fout[0] = app->nu;
}

void
evalCovTangentBasis(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct annulus_equilibrium_ctx *app = ctx;
  double q_r = xn[0];
  double q_theta = 0.0;

  // Covariant tangent basis e_i . sigma_j of polar coordinates (row i, column j).
  fout[0] = cos(q_theta);
  fout[1] = sin(q_theta);
  fout[2] = -q_r * sin(q_theta);
  fout[3] = q_r * cos(q_theta);
}

void
evalTriadBasis(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct annulus_equilibrium_ctx *app = ctx;
  double q_r = xn[0];
  double q_theta = 0.0;

  // Orthonormal triad sigma_a . sigma_j (unit radial and azimuthal vectors).
  fout[0] = cos(q_theta);
  fout[1] = sin(q_theta);
  fout[2] = -sin(q_theta);
  fout[3] = cos(q_theta);
}

void
evalTriadBasisGradient(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct annulus_equilibrium_ctx *app = ctx;
  double q_r = xn[0];
  double q_theta = 0.0;

  // d(sigma_a . sigma_j)/dx^k for x^k = r, theta (four components each).
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = -sin(q_theta);
  fout[5] = cos(q_theta);
  fout[6] = -cos(q_theta);
  fout[7] = -sin(q_theta);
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

  struct annulus_equilibrium_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NVR = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvr);
  int NVTHETA = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvtheta);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Neutral species.
  struct gkyl_vlasov_kinetic_species neut = {
    .model_id = GKYL_MODEL_TRIAD,
    .lower = {-ctx.vr_max, ctx.vtheta_lo},
    .upper = {ctx.vr_max, ctx.vtheta_hi},
    .cells = {NVR, NVTHETA},

    // Geometry from the covariant tangent basis e_i and the orthonormal triad sigma_a.
    .cov_tangent_basis = evalCovTangentBasis,
    .cov_tangent_basis_ctx = &ctx,
    .triad_basis = evalTriadBasis,
    .triad_basis_ctx = &ctx,
    .triad_basis_gradient = evalTriadBasisGradient,
    .triad_basis_gradient_ctx = &ctx,

    .num_init = 1,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalDensityInit,
        .ctx_density = &ctx,
        .temp = evalTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalVDriftInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
        .iter_eps = 0.0,
        .max_iter = 0,
        .use_last_converged = false,
      },

    .collisions =
      {
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalNu,
        .self_nu_ctx = &ctx,
        .is_implicit = true,
      },

    .correct =
      {.correct_all_moms = true, .iter_eps = 1.0e-12, .max_iter = 100, .use_last_converged = false},

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},

    .num_diag_moments = 4,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_LTE, GKYL_F_MOMENT_ENERGY},
  };

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {
    .cdim = 1,
    .vdim = 2,
    .lower = {0.5},
    .upper = {0.5 + ctx.Lr},
    .cells = {NR},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .num_species = 1,
    .species =
      {
        {
          .name = "neut",
          .charge = ctx.charge,
          .mass = ctx.mass,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = neut,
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

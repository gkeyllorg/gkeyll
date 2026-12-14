// Geodesic motion of a phase-space blob on a bound orbit in the Schwarzschild equatorial plane
// through the general-relativistic canonical Poisson-bracket solver (2x2v, collisionless). The
// Hamiltonian is H = alpha sqrt(1 + g^ij p_i p_j) with the Schwarzschild lapse and spatial metric
// for M = 1; the blob is released at the apoapsis r = 15 of the strongly relativistic bound orbit
// with semi-latus rectum 7.5 and eccentricity 0.5 (angular momentum L = 3.64, periapsis 5), and its
// centroid must follow the geodesic integrated from the same Hamiltonian for t = 30. Over that time
// the geodesic only begins its infall, from (r, theta) = (15, pi) to (14.520, 2.694), while a
// Newtonian orbit with the same angular momentum would reach (14.768, 2.651). Figures of merit
// (serendipity p2, 8 x 12 x 10 x 10 cells, 198 steps): at t = 30 the centroid of the density (mean
// r and theta weighted by M0 dr dtheta, integrated exactly over the DG polynomials) is at (14.445,
// 2.677), i.e. 0.075 inside the geodesic in r and 0.016 rad ahead of it in theta (further along the
// orbit), against 0.32 in r for the Newtonian orbit; 2% of the mass is lost through the walls.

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

struct schwarzschild_ctx {
  double mass; // Neutral mass.
  double charge; // Neutral charge.
  double bh_mass; // Mass of the black hole (geometric units).
  double latus_rectum; // Semi-latus rectum of the orbit (bound orbits need p > 6 + 2e).
  double eccentricity; // Eccentricity of the orbit.

  int Nr; // Cell count (configuration space: radial direction).
  int Ntheta; // Cell count (configuration space: angular direction).
  int Nvr; // Cell count (velocity space: radial momentum).
  int Nvtheta; // Cell count (velocity space: angular momentum).
  double r_min; // Lower radius of the domain.
  double r_max; // Upper radius of the domain.
  double vr_max; // Domain boundary (velocity space: radial momentum).
  double ptheta_lo; // Lower boundary of the angular-momentum domain.
  double ptheta_hi; // Upper boundary of the angular-momentum domain (orbit: p_theta = -3.64).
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

struct schwarzschild_ctx
create_ctx(void)
{
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.
  double bh_mass = 1.0; // Mass of the black hole (geometric units).
  double latus_rectum = 7.5; // Semi-latus rectum of the orbit (bound orbits need p > 6 + 2e).
  double eccentricity = 0.5; // Eccentricity of the orbit.

  int Nr = 8; // Cell count (configuration space: radial direction).
  int Ntheta = 12; // Cell count (configuration space: angular direction).
  int Nvr = 10; // Cell count (velocity space: radial momentum).
  int Nvtheta = 10; // Cell count (velocity space: angular momentum).
  double r_min = 3.0; // Lower radius of the domain.
  double r_max = 20.0; // Upper radius of the domain.
  double vr_max = 0.5; // Domain boundary (velocity space: radial momentum).
  double ptheta_lo = -4.4; // Lower boundary of the angular-momentum domain.
  double ptheta_hi =
    -2.9; // Upper boundary of the angular-momentum domain (orbit: p_theta = -3.64).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 30.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct schwarzschild_ctx ctx = {
    .mass = mass,
    .charge = charge,
    .bh_mass = bh_mass,
    .latus_rectum = latus_rectum,
    .eccentricity = eccentricity,
    .Nr = Nr,
    .Ntheta = Ntheta,
    .Nvr = Nvr,
    .Nvtheta = Nvtheta,
    .r_min = r_min,
    .r_max = r_max,
    .vr_max = vr_max,
    .ptheta_lo = ptheta_lo,
    .ptheta_hi = ptheta_hi,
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
  struct schwarzschild_ctx *app = ctx;
  double q_r = xn[0], q_theta = xn[1];
  double p_r_dot = xn[2], p_theta_dot = xn[3];
  double M = app->bh_mass, lr = app->latus_rectum, e = app->eccentricity;
  double dr = (app->r_max - app->r_min) / app->Nr, dtheta = 2.0 * M_PI / app->Ntheta;
  double dpr = 2.0 * app->vr_max / app->Nvr,
         dptheta = (app->ptheta_hi - app->ptheta_lo) / app->Nvtheta;

  // Conserved angular momentum and energy of the bound orbit (p, e), released at apoapsis.
  double L = sqrt((M * lr * lr) / (lr - (M * (3.0 + (e * e)))));
  double E = sqrt(1.0 - ((L * L) / (lr * lr * lr)) * (lr - (4.0 * M)) * (1.0 - (e * e)));
  double r0 = lr / (1.0 - e), theta0 = M_PI, pr0 = 0.0, ptheta0 = -L;

  // Gaussian blob on the orbit: sigma of half a cell in position and one cell in momentum.
  double g = exp(-0.5 * (q_r - r0) * (q_r - r0) / (0.25 * dr * dr)) *
             exp(-0.5 * (q_theta - theta0) * (q_theta - theta0) / (0.25 * dtheta * dtheta)) *
             exp(-0.5 * (p_r_dot - pr0) * (p_r_dot - pr0) / (dpr * dpr)) *
             exp(-0.5 * (p_theta_dot - ptheta0) * (p_theta_dot - ptheta0) / (dptheta * dptheta));
  fout[0] = g;
}

void
evalHamiltonian(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct schwarzschild_ctx *app = ctx;
  double q_r = xn[0];
  double p_r_dot = xn[2], p_theta_dot = xn[3];
  double f = 1.0 - (2.0 * app->bh_mass / q_r);

  // Massive-particle Hamiltonian in the Schwarzschild equatorial plane, H = alpha gamma (no shift).
  double gamma = sqrt(1.0 + (f * p_r_dot * p_r_dot) + (p_theta_dot * p_theta_dot / (q_r * q_r)));
  fout[0] = sqrt(f) * gamma;
}

void
evalInvMetric(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct schwarzschild_ctx *app = ctx;
  double q_r = xn[0];
  double f = 1.0 - (2.0 * app->bh_mass / q_r);

  // Set inverse spatial metric (rr, rtheta, thetatheta components).
  fout[0] = f;
  fout[1] = 0.0;
  fout[2] = 1.0 / (q_r * q_r);
}

void
evalMetric(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct schwarzschild_ctx *app = ctx;
  double q_r = xn[0];
  double f = 1.0 - (2.0 * app->bh_mass / q_r);

  // Set spatial metric (rr, rtheta, thetatheta components).
  fout[0] = 1.0 / f;
  fout[1] = 0.0;
  fout[2] = q_r * q_r;
}

void
evalMetricDet(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct schwarzschild_ctx *app = ctx;
  double q_r = xn[0];
  double f = 1.0 - (2.0 * app->bh_mass / q_r);

  // Set metric determinant (square root of det g).
  fout[0] = q_r / sqrt(f);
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

  struct schwarzschild_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);
  int NVR = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvr);
  int NVTHETA = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvtheta);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Neutral species.
  struct gkyl_vlasov_kinetic_species neut = {
    .model_id = GKYL_MODEL_CANONICAL_PB,
    .lower = {-ctx.vr_max, ctx.ptheta_lo},
    .upper = {ctx.vr_max, ctx.ptheta_hi},
    .cells = {NVR, NVTHETA},

    .hamil = evalHamiltonian,
    .hamil_ctx = &ctx,
    .h_ij = evalMetric,
    .h_ij_ctx = &ctx,
    .h_ij_inv = evalInvMetric,
    .h_ij_inv_ctx = &ctx,
    .det_h = evalMetricDet,
    .det_h_ctx = &ctx,

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalInit, .ctx_func = &ctx},

    .bcx = {.lower = {.type = GKYL_SPECIES_ABSORB}, .upper = {.type = GKYL_SPECIES_ABSORB}},

    .num_diag_moments = 4,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_LTE, GKYL_F_MOMENT_ENERGY},
  };

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 2,
    .lower = {ctx.r_min, 0.0},
    .upper = {ctx.r_max, 2.0 * M_PI},
    .cells = {NR, NTHETA},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
          },
      },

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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

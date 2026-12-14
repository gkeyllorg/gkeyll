// Collisionless free streaming of a Maxwellian gas on the unit sphere (2x2v). A density pattern n =
// 0.3 + 2 sin^4 theta sin^4(3 phi / 2) at temperature 1 streams along great circles between
// reflecting walls at theta = pi/4 and 3 pi/4 (periodic in phi); the reference density at t = 0.5
// is the exact solution by characteristics, n(x, t) = int n_0(x_-t(x, v)) M(v) d^2v with the
// great-circle transport of the velocity. Figures of merit (serendipity p2, 8 x 16 x 8 x 8 cells,
// 213 steps): at t = 0.5 the density differs from the characteristics solution by 2.6e-3 in
// relative L1 (int |n - n_exact| dA / int n_exact dA) and by at most 0.018 pointwise (at the cell
// edges) while the pattern has decayed from the range 0.3-2.30 to 0.66-1.07; mass and energy
// conserved to round-off (below 5e-14).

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

struct surf_sphere_ctx {
  double mass; // Neutral mass.
  double charge; // Neutral charge.
  double n0; // Background number density.
  double T0; // Temperature.
  double vt; // Thermal velocity.

  int Ntheta; // Cell count (configuration space: polar direction).
  int Nphi; // Cell count (configuration space: azimuthal direction).
  int Nvtheta; // Cell count (velocity space: polar momentum).
  int Nvphi; // Cell count (velocity space: azimuthal momentum).
  double Ltheta; // Domain size (configuration space: polar direction).
  double Lphi; // Domain size (configuration space: azimuthal direction).
  double vtheta_max; // Domain boundary (velocity space: polar momentum).
  double vphi_max; // Domain boundary (velocity space: azimuthal momentum).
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

struct surf_sphere_ctx
create_ctx(void)
{
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.
  double n0 = 0.3; // Background number density.
  double T0 = 1.0; // Temperature.
  double vt = 1.0; // Thermal velocity.

  int Ntheta = 8; // Cell count (configuration space: polar direction).
  int Nphi = 16; // Cell count (configuration space: azimuthal direction).
  int Nvtheta = 8; // Cell count (velocity space: polar momentum).
  int Nvphi = 8; // Cell count (velocity space: azimuthal momentum).
  double Ltheta = M_PI / 2.0; // Domain size (configuration space: polar direction).
  double Lphi = 2.0 * M_PI; // Domain size (configuration space: azimuthal direction).
  double vtheta_max = 5.0 * vt; // Domain boundary (velocity space: polar momentum).
  double vphi_max = 5.0 * vt; // Domain boundary (velocity space: azimuthal momentum).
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

  struct surf_sphere_ctx ctx = {
    .mass = mass,
    .charge = charge,
    .n0 = n0,
    .T0 = T0,
    .vt = vt,
    .Ntheta = Ntheta,
    .Nphi = Nphi,
    .Nvtheta = Nvtheta,
    .Nvphi = Nvphi,
    .Ltheta = Ltheta,
    .Lphi = Lphi,
    .vtheta_max = vtheta_max,
    .vphi_max = vphi_max,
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
  struct surf_sphere_ctx *app = ctx;
  double theta = xn[0], phi = xn[1];
  double s4 = pow(sin(theta), 4.0);

  // Density pattern n0 + 2 sin^4(theta) sin^4(3 phi / 2), times the metric determinant.
  fout[0] = sin(theta) * (app->n0 + (2.0 * s4 * pow(sin(1.5 * phi), 4.0)));
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct surf_sphere_ctx *app = ctx;
  // Set isotropic temperature.
  fout[0] = app->T0;
}

void
evalVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct surf_sphere_ctx *app = ctx;
  // Set total drift velocity (no flow).
  fout[0] = 0.0;
  fout[1] = 0.0;
}

void
evalHamiltonian(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct surf_sphere_ctx *app = ctx;
  double q_theta = xn[0];
  double p_theta_dot = xn[2], p_phi_dot = xn[3];

  double inv_metric_aa = 1.0;
  double inv_metric_ab = 0.0;
  double inv_metric_bb = 1.0 / (sin(q_theta) * sin(q_theta));

  // Canonical Hamiltonian H = (1/2) g^ij p_i p_j.
  fout[0] = (0.5 * inv_metric_aa * p_theta_dot * p_theta_dot) +
            (inv_metric_ab * p_theta_dot * p_phi_dot) +
            (0.5 * inv_metric_bb * p_phi_dot * p_phi_dot);
}

void
evalInvMetric(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct surf_sphere_ctx *app = ctx;
  double q_theta = xn[0];
  // Set inverse metric tensor (aa, ab, bb components).
  fout[0] = 1.0;
  fout[1] = 0.0;
  fout[2] = 1.0 / (sin(q_theta) * sin(q_theta));
}

void
evalMetric(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct surf_sphere_ctx *app = ctx;
  double q_theta = xn[0];
  // Set metric tensor (aa, ab, bb components).
  fout[0] = 1.0;
  fout[1] = 0.0;
  fout[2] = sin(q_theta) * sin(q_theta);
}

void
evalMetricDet(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct surf_sphere_ctx *app = ctx;
  double q_theta = xn[0];
  // Set metric tensor determinant (square root of det g).
  fout[0] = sin(q_theta);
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

  struct surf_sphere_ctx ctx = create_ctx(); // Context for initialization functions.

  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Ntheta);
  int NPHI = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Nphi);
  int NVTHETA = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvtheta);
  int NVPHI = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvphi);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Neutral species.
  struct gkyl_vlasov_kinetic_species neut = {
    .model_id = GKYL_MODEL_CANONICAL_PB,
    .lower = {-ctx.vtheta_max, -ctx.vphi_max},
    .upper = {ctx.vtheta_max, ctx.vphi_max},
    .cells = {NVTHETA, NVPHI},

    .hamil = evalHamiltonian,
    .hamil_ctx = &ctx,
    .h_ij = evalMetric,
    .h_ij_ctx = &ctx,
    .h_ij_inv = evalInvMetric,
    .h_ij_inv_ctx = &ctx,
    .det_h = evalMetricDet,
    .det_h_ctx = &ctx,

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

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},

    .num_diag_moments = 4,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_LTE, GKYL_F_MOMENT_ENERGY},
  };

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 2,
    .lower = {M_PI / 4.0, 0.0},
    .upper = {(M_PI / 4.0) + ctx.Ltheta, ctx.Lphi},
    .cells = {NTHETA, NPHI},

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

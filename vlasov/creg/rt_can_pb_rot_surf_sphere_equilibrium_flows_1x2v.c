// Stationary Maxwell-Boltzmann equilibrium on a rotating unit sphere in the extended-Hamiltonian
// form with a background flow (0, omega sin^2 theta) and the centrifugal potential -omega^2 sin^2
// theta / 2, set up through the LTE projection and held by implicit BGK collisions (1x2v). The
// Hamiltonian is the full rotating-frame one of the companion test
// rt_can_pb_rot_surf_sphere_equilibrium_1x2v, H = p^2/2 - omega p_phi = (1/2) h^ij (p_i - A_i)(p_j
// - A_j) + Phi, which the LTE moments and projection require when a background flow and potential
// are declared, so the LTE projection with density n0 2 pi T sin(theta) exp(omega^2 sin^2 theta /
// 2T), zero drift relative to the flow and temperature T must reproduce the companion's f =
// exp(-H/T), the LTE moments must return that drift and temperature, and the BGK target must leave
// the state stationary between reflecting walls at theta = pi/4 and 5 pi/8 for t = 2 (nu t = 20).
// Figures of merit (serendipity p2, 32 x 12 x 12 cells, 2307 steps): the LTE projection reproduces
// the companion's directly projected f = exp(-H/T) to 1.0e-4 of its peak and its LTE moments return
// zero drift and T = 1 to round-off; under implicit BGK at nu = 10 the density, temperature and
// mean p_phi change by at most 2.2e-4, 1.9e-4 and 6.5e-5 over t = 2; mass conserved to round-off
// (below 5e-13) and energy to the moment-correction tolerance (1e-12).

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

struct sphere_rot_ctx {
  double mass; // Neutral mass.
  double charge; // Neutral charge.
  double n0; // Amplitude of the distribution function.
  double T0; // Temperature.
  double omega; // Rotation rate of the sphere.
  double vt; // Thermal velocity.
  double nu; // Collision frequency.

  int Ntheta; // Cell count (configuration space: polar direction).
  int Nvtheta; // Cell count (velocity space: polar momentum).
  int Nvphi; // Cell count (velocity space: azimuthal momentum).
  double Ltheta; // Domain size (configuration space: polar direction).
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

struct sphere_rot_ctx
create_ctx(void)
{
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.
  double n0 = 1.0; // Amplitude of the distribution function.
  double T0 = 1.0; // Temperature.
  double omega = 1.0; // Rotation rate of the sphere.
  double vt = 1.0; // Thermal velocity.
  double nu = 10.0; // Collision frequency.

  int Ntheta = 32; // Cell count (configuration space: polar direction).
  int Nvtheta = 12; // Cell count (velocity space: polar momentum).
  int Nvphi = 12; // Cell count (velocity space: azimuthal momentum).
  double Ltheta = (3.0 * M_PI) / 8.0; // Domain size (configuration space: polar direction).
  double vtheta_max = 6.0 * vt; // Domain boundary (velocity space: polar momentum).
  double vphi_max = 6.0 * vt; // Domain boundary (velocity space: azimuthal momentum).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 2.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sphere_rot_ctx ctx = {
    .mass = mass,
    .charge = charge,
    .n0 = n0,
    .T0 = T0,
    .omega = omega,
    .vt = vt,
    .nu = nu,
    .Ntheta = Ntheta,
    .Nvtheta = Nvtheta,
    .Nvphi = Nvphi,
    .Ltheta = Ltheta,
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
  struct sphere_rot_ctx *app = ctx;
  double theta = xn[0];
  double s2 = sin(theta) * sin(theta);

  // M0 of the equilibrium n0 exp(-H/T): the Boltzmann factor of the centrifugal potential
  // times the Maxwellian measure 2 pi T sin(theta).
  fout[0] =
    app->n0 * 2.0 * M_PI * app->T0 * sin(theta) * exp(0.5 * app->omega * app->omega * s2 / app->T0);
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sphere_rot_ctx *app = ctx;
  // Set isotropic temperature.
  fout[0] = app->T0;
}

void
evalVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sphere_rot_ctx *app = ctx;
  // Set drift velocity relative to the background flow (none).
  fout[0] = 0.0;
  fout[1] = 0.0;
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sphere_rot_ctx *app = ctx;
  // Set collision frequency.
  fout[0] = app->nu;
}

void
evalHamiltonian(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sphere_rot_ctx *app = ctx;
  double q_theta = xn[0];
  double p_theta_dot = xn[1], p_phi_dot = xn[2];
  double s2 = sin(q_theta) * sin(q_theta);

  // Rotating-frame Hamiltonian H = p_theta^2/2 + p_phi^2/(2 sin^2 theta) - omega p_phi.
  fout[0] = (0.5 * p_theta_dot * p_theta_dot) + (0.5 * p_phi_dot * p_phi_dot / s2) -
            (app->omega * p_phi_dot);
}

void
evalInvMetric(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sphere_rot_ctx *app = ctx;
  double q_theta = xn[0];
  // Set inverse metric tensor (aa, ab, bb components).
  fout[0] = 1.0;
  fout[1] = 0.0;
  fout[2] = 1.0 / (sin(q_theta) * sin(q_theta));
}

void
evalMetric(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sphere_rot_ctx *app = ctx;
  double q_theta = xn[0];
  // Set metric tensor (aa, ab, bb components).
  fout[0] = 1.0;
  fout[1] = 0.0;
  fout[2] = sin(q_theta) * sin(q_theta);
}

void
evalMetricDet(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sphere_rot_ctx *app = ctx;
  double q_theta = xn[0];
  // Set metric tensor determinant (square root of det g).
  fout[0] = sin(q_theta);
}

void
evalFlows(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sphere_rot_ctx *app = ctx;
  double q_theta = xn[0];

  // Background canonical flow of the rotating frame (theta and phi components).
  fout[0] = 0.0;
  fout[1] = app->omega * sin(q_theta) * sin(q_theta);
}

void
evalEffectivePot(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sphere_rot_ctx *app = ctx;
  double q_theta = xn[0];

  // Effective (centrifugal) potential of the rotating frame.
  fout[0] = -0.5 * app->omega * app->omega * sin(q_theta) * sin(q_theta);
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

  struct sphere_rot_ctx ctx = create_ctx(); // Context for initialization functions.

  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Ntheta);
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

    .use_extended_hamil_def = true,
    .background_flows = evalFlows,
    .background_flows_ctx = &ctx,
    .effective_potential = evalEffectivePot,
    .effective_potential_ctx = &ctx,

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
    .lower = {M_PI / 4.0},
    .upper = {(M_PI / 4.0) + ctx.Ltheta},
    .cells = {NTHETA},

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

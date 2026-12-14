// Ring of circular Kepler orbits in the Newtonian point-mass potential, H = p_r^2/2 +
// p_theta^2/(2 r^2) - 1/r, through the canonical Poisson-bracket solver (2x2v, collisionless). The
// ring f = exp(-(H - H_circ(L)) / T) exp(-(L - 1.05)^2 / 2 (0.04)^2) with T = 0.02
// (circular-orbit radius L^2 = 1.1, radial width 0.2) is a smooth function of the integrals of
// motion, hence an exact stationary state; its density profile must be unchanged after t = 2, a
// quarter of the orbital period 2 pi r^(3/2) at the ring centre, with absorbing walls at r = 0.5
// and 3 where the Boltzmann factor is below 2e-4. Figures of merit
// (serendipity p2, 20 x 2 x 10 x 8 cells, 705 steps): at t = 2 the azimuthally averaged density
// profile differs from its initial projection by 2.0e-3 in relative L1 (3.0e-3 at the peak) and
// stays azimuthally uniform to round-off (below 5e-14); mass and energy change by 8e-5 and 4e-5
// (absorption of the Boltzmann tail at the outer wall).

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

struct newtonian_orbits_ctx {
  double mass; // Neutral mass.
  double charge; // Neutral charge.
  double L_0; // Central angular momentum of the ring (circular-orbit radius L^2 = 1.1).
  double sigma_L; // Width of the Gaussian angular-momentum window.
  double T0; // Temperature of the Maxwell-Boltzmann factor around each circular orbit.

  int Nr; // Cell count (configuration space: radial direction).
  int Ntheta; // Cell count (configuration space: angular direction).
  int Nvr; // Cell count (velocity space: radial momentum).
  int Nvtheta; // Cell count (velocity space: angular momentum).
  double r_min; // Lower radius of the domain.
  double r_max; // Upper radius of the domain.
  double vr_max; // Domain boundary (velocity space: radial momentum).
  double ptheta_lo; // Lower boundary of the angular-momentum domain.
  double ptheta_hi; // Upper boundary of the angular-momentum domain.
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

struct newtonian_orbits_ctx
create_ctx(void)
{
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.
  double L_0 = 1.05; // Central angular momentum of the ring (circular-orbit radius L^2 = 1.1).
  double sigma_L = 0.04; // Width of the Gaussian angular-momentum window.
  double T0 = 0.02; // Temperature of the Maxwell-Boltzmann factor around each circular orbit.

  int Nr = 20; // Cell count (configuration space: radial direction).
  int Ntheta = 2; // Cell count (configuration space: angular direction).
  int Nvr = 10; // Cell count (velocity space: radial momentum).
  int Nvtheta = 8; // Cell count (velocity space: angular momentum).
  double r_min = 0.5; // Lower radius of the domain.
  double r_max = 3.0; // Upper radius of the domain.
  double vr_max = 0.6; // Domain boundary (velocity space: radial momentum).
  double ptheta_lo = 0.85; // Lower boundary of the angular-momentum domain.
  double ptheta_hi = 1.25; // Upper boundary of the angular-momentum domain.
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

  struct newtonian_orbits_ctx ctx = {
    .mass = mass,
    .charge = charge,
    .L_0 = L_0,
    .sigma_L = sigma_L,
    .T0 = T0,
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
  struct newtonian_orbits_ctx *app = ctx;
  double q_r = xn[0];
  double p_r_dot = xn[2], p_theta_dot = xn[3];
  double H =
    (0.5 * p_r_dot * p_r_dot) + (0.5 * p_theta_dot * p_theta_dot / (q_r * q_r)) - (1.0 / q_r);
  double H_circ = -0.5 / (p_theta_dot * p_theta_dot);

  // Stationary ring f = exp(-(H - H_circ(L)) / T) exp(-(L - L_0)^2 / 2 sigma_L^2): a smooth
  // function of the integrals H and L, peaked on the circular orbits r = L^2.
  // No metric factor: f is a phase-space density in the canonical coordinates (r, theta, p_r,
  // p_theta), so any function of H and L alone is an exact stationary state.
  double dL = p_theta_dot - app->L_0;
  fout[0] = exp(-(H - H_circ) / app->T0) * exp(-(dL * dL) / (2.0 * app->sigma_L * app->sigma_L));
}

void
evalHamiltonian(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct newtonian_orbits_ctx *app = ctx;
  double q_r = xn[0];
  double p_r_dot = xn[2], p_theta_dot = xn[3];

  // Newtonian point-mass Hamiltonian: H = p_r^2/2 + p_theta^2/(2 r^2) - 1/r.
  fout[0] =
    (0.5 * p_r_dot * p_r_dot) + (0.5 * p_theta_dot * p_theta_dot / (q_r * q_r)) - (1.0 / q_r);
}

void
evalInvMetric(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct newtonian_orbits_ctx *app = ctx;
  double q_r = xn[0];
  // Set inverse metric tensor (aa, ab, bb components).
  fout[0] = 1.0;
  fout[1] = 0.0;
  fout[2] = 1.0 / (q_r * q_r);
}

void
evalMetric(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct newtonian_orbits_ctx *app = ctx;
  double q_r = xn[0];
  // Set metric tensor (aa, ab, bb components).
  fout[0] = 1.0;
  fout[1] = 0.0;
  fout[2] = q_r * q_r;
}

void
evalMetricDet(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct newtonian_orbits_ctx *app = ctx;
  double q_r = xn[0];
  // Set metric tensor determinant (square root of det g).
  fout[0] = q_r;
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

  struct newtonian_orbits_ctx ctx = create_ctx(); // Context for initialization functions.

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

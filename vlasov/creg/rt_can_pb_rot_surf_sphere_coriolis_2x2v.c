// Coriolis deflection of a bump launched along a meridian on a rotating unit sphere, rotating-frame
// Hamiltonian form H = p^2/2 - omega p_phi (2x2v, collisionless). A Gaussian bump of temperature
// 0.01 just below the equator moves poleward with unit momentum while co-rotating with the sphere;
// in the inertial frame its mean momentum follows the great circle through (theta_0, phi_0) = (1.4,
// pi) with physical velocity (-1, omega sin theta_0), x(t) = x_0 cos(s t) + (v/s) sin(s t) with s =
// |v| = 1.404, and in the rotating frame phi_rot = phi_inertial - omega t, so the centroid must
// reach (theta, phi) = (1.113, 3.167) at t = 0.3 (thermal corrections are of order T t^2 = 1e-3);
// the drift in phi relative to the meridian is the Coriolis effect. Figures of merit (serendipity
// p2, 10 x 20 x 11 x 8 cells, 79 steps): at t = 0.3 the number-weighted centroid (int x M0 dtheta
// dphi / int M0 dtheta dphi) is at (theta, phi) = (1.1193, 3.1676) against the exact (1.1129,
// 3.1673), errors +0.006 and +0.0004 rad with cells of 0.118 and 0.314 rad; mass changes by
// -1.6e-2, through the boundaries in theta, which are open (absorbing): the grid of the polar
// momentum is not symmetric about zero, as a reflecting wall requires.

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

struct sphere_coriolis_ctx {
  double mass; // Neutral mass.
  double charge; // Neutral charge.
  double n0; // Peak number density of the bump.
  double T0; // Temperature of the bump.
  double vt; // Thermal velocity.
  double omega; // Rotation rate of the sphere.
  double theta_0; // Polar angle of the bump.
  double phi_0; // Azimuth of the bump.
  double L_bump; // Squared width of the bump.
  double V_theta_0; // Polar momentum of the bump (poleward).

  int Ntheta; // Cell count (configuration space: polar direction).
  int Nphi; // Cell count (configuration space: azimuthal direction).
  int Nvtheta; // Cell count (velocity space: polar momentum).
  int Nvphi; // Cell count (velocity space: azimuthal momentum).
  double Ltheta; // Domain size (configuration space: polar direction).
  double Lphi; // Domain size (configuration space: azimuthal direction).
  double ptheta_lo; // Lower boundary of the polar-momentum domain.
  double
    ptheta_hi; // Upper boundary of the polar-momentum domain (the Coriolis force raises p_theta).
  double pphi_lo; // Lower boundary of the azimuthal-momentum domain (around omega sin^2 theta_0).
  double pphi_hi; // Upper boundary of the azimuthal-momentum domain.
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

struct sphere_coriolis_ctx
create_ctx(void)
{
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.
  double n0 = 1.0; // Peak number density of the bump.
  double T0 = 0.01; // Temperature of the bump.
  double vt = sqrt(T0); // Thermal velocity.
  double omega = 1.0; // Rotation rate of the sphere.
  double theta_0 = 1.4; // Polar angle of the bump.
  double phi_0 = M_PI; // Azimuth of the bump.
  double L_bump = 0.1; // Squared width of the bump.
  double V_theta_0 = -1.0; // Polar momentum of the bump (poleward).

  int Ntheta = 10; // Cell count (configuration space: polar direction).
  int Nphi = 20; // Cell count (configuration space: azimuthal direction).
  int Nvtheta = 11; // Cell count (velocity space: polar momentum).
  int Nvphi = 8; // Cell count (velocity space: azimuthal momentum).
  double Ltheta = (3.0 * M_PI) / 8.0; // Domain size (configuration space: polar direction).
  double Lphi = 2.0 * M_PI; // Domain size (configuration space: azimuthal direction).
  double ptheta_lo = -1.5; // Lower boundary of the polar-momentum domain.
  double ptheta_hi =
    -0.4; // Upper boundary of the polar-momentum domain (the Coriolis force raises p_theta).
  double pphi_lo =
    0.55; // Lower boundary of the azimuthal-momentum domain (around omega sin^2 theta_0).
  double pphi_hi = 1.35; // Upper boundary of the azimuthal-momentum domain.
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 0.3; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sphere_coriolis_ctx ctx = {
    .mass = mass,
    .charge = charge,
    .n0 = n0,
    .T0 = T0,
    .vt = vt,
    .omega = omega,
    .theta_0 = theta_0,
    .phi_0 = phi_0,
    .L_bump = L_bump,
    .V_theta_0 = V_theta_0,
    .Ntheta = Ntheta,
    .Nphi = Nphi,
    .Nvtheta = Nvtheta,
    .Nvphi = Nvphi,
    .Ltheta = Ltheta,
    .Lphi = Lphi,
    .ptheta_lo = ptheta_lo,
    .ptheta_hi = ptheta_hi,
    .pphi_lo = pphi_lo,
    .pphi_hi = pphi_hi,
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
  struct sphere_coriolis_ctx *app = ctx;
  double theta = xn[0], phi = xn[1], p_theta_dot = xn[2], p_phi_dot = xn[3];
  double s2 = sin(theta) * sin(theta);
  double dth = theta - app->theta_0, dph = (phi - app->phi_0) * sin(theta);

  // Gaussian bump at (theta_0, phi_0) carrying a Maxwellian centred on the canonical momenta
  // (V_theta_0, omega sin^2 theta) of a parcel moving along the meridian and co-rotating.
  double n = app->n0 * exp(-((dth * dth) + (dph * dph)) / (0.5 * app->L_bump));
  double dpt = p_theta_dot - app->V_theta_0, dpp = p_phi_dot - (app->omega * s2);
  double efact = ((dpt * dpt) + (dpp * dpp / s2)) / (2.0 * app->T0);

  // Metric determinant times n times the normalized Maxwellian (its measure is 2 pi T sin theta).
  fout[0] = n * exp(-efact) / (2.0 * M_PI * app->T0);
}

void
evalHamiltonian(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sphere_coriolis_ctx *app = ctx;
  double q_theta = xn[0];
  double p_theta_dot = xn[2], p_phi_dot = xn[3];
  double s2 = sin(q_theta) * sin(q_theta);

  // Rotating-frame Hamiltonian H = p_theta^2/2 + p_phi^2/(2 sin^2 theta) - omega p_phi.
  fout[0] = (0.5 * p_theta_dot * p_theta_dot) + (0.5 * p_phi_dot * p_phi_dot / s2) -
            (app->omega * p_phi_dot);
}

void
evalInvMetric(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sphere_coriolis_ctx *app = ctx;
  double q_theta = xn[0];
  // Set inverse metric tensor (aa, ab, bb components).
  fout[0] = 1.0;
  fout[1] = 0.0;
  fout[2] = 1.0 / (sin(q_theta) * sin(q_theta));
}

void
evalMetric(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sphere_coriolis_ctx *app = ctx;
  double q_theta = xn[0];
  // Set metric tensor (aa, ab, bb components).
  fout[0] = 1.0;
  fout[1] = 0.0;
  fout[2] = sin(q_theta) * sin(q_theta);
}

void
evalMetricDet(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sphere_coriolis_ctx *app = ctx;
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

  struct sphere_coriolis_ctx ctx = create_ctx(); // Context for initialization functions.

  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Ntheta);
  int NPHI = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Nphi);
  int NVTHETA = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvtheta);
  int NVPHI = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvphi);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Neutral species.
  struct gkyl_vlasov_kinetic_species neut = {
    .model_id = GKYL_MODEL_CANONICAL_PB,
    .lower = {ctx.ptheta_lo, ctx.pphi_lo},
    .upper = {ctx.ptheta_hi, ctx.pphi_hi},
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
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalInit, .ctx_func = &ctx},

    // Open boundaries in the polar direction: the momentum grid is not symmetric about zero, which
    // a reflecting wall requires.
    .bcx = {.lower = {.type = GKYL_SPECIES_ABSORB}, .upper = {.type = GKYL_SPECIES_ABSORB}},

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

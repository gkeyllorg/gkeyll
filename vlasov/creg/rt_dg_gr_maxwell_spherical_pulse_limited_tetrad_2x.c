// Axisymmetric spherical pulses with the general-relativistic Maxwell solver (2x) and the slope
// limiter of the field, which limits in the orthonormal frame of the spatial metric at each cell
// center. In the flat spherical (r, theta) geometry between r = 2 and r = 5 and pi/4 < theta <
// 3 pi/4, two discontinuous shells of width 0.3 carry D^theta = A0 sin(theta) with B^phi = +A0
// (outgoing shell at r = 3) and -A0 (incoming shell at r = 4). The shells propagate at the speed
// of light through open (copy) boundaries. Upwind flux of the Riemann problem in the locally flat
// frame of each face; variant of rt_dg_gr_maxwell_spherical_pulse_limited_2x with the other Riemann
// solver. The radial characteristic amplitudes (r D^theta +- r sin(theta) B^phi)/2 of the outgoing
// (+) and the incoming (-) shell, over A0 r sin(theta), are 1 in their shells at t = 0. At t = 1.5
// the leading edges of the shells, where these amplitudes reach half their maxima, are at r = 4.66
// and r = 2.34 (moved by 1.5 to within a cell); the smallest values of the amplitudes at the nodes
// of a 4 x 4 Gauss-Legendre rule per cell are -0.031 (outgoing) and -0.061 (incoming), and the
// energy changes by -12.3%.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct sph_pulse_ctx {
  double pi; // Pi.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double A0; // Pulse amplitude.
  double r0; // Inner radius.
  double r1; // Outer radius.
  double theta0; // Lower polar angle.
  double theta1; // Upper polar angle.
  double pulse_halfwidth; // Half width of each shell.
  double r_pulse1; // Center of the outgoing shell.
  double r_pulse2; // Center of the incoming shell.

  int Nr; // Cell count (r-direction).
  int Ntheta; // Cell count (theta-direction).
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

struct sph_pulse_ctx
create_ctx(void)
{
  double pi = M_PI; // Pi.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double A0 = 1.0; // Pulse amplitude.
  double r0 = 2.0; // Inner radius.
  double r1 = 5.0; // Outer radius.
  double theta0 = pi / 4.0; // Lower polar angle.
  double theta1 = 3.0 * pi / 4.0; // Upper polar angle.
  double pulse_halfwidth = 0.15; // Half width of each shell.
  double r_pulse1 = r0 + (r1 - r0) / 3.0; // Center of the outgoing shell.
  double r_pulse2 = r0 + 2.0 * (r1 - r0) / 3.0; // Center of the incoming shell.

  int Nr = 96; // Cell count (r-direction).
  int Ntheta = 24; // Cell count (theta-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 1.5; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sph_pulse_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .A0 = A0,
    .r0 = r0,
    .r1 = r1,
    .theta0 = theta0,
    .theta1 = theta1,
    .pulse_halfwidth = pulse_halfwidth,
    .r_pulse1 = r_pulse1,
    .r_pulse2 = r_pulse2,
    .Nr = Nr,
    .Ntheta = Ntheta,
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
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sph_pulse_ctx *app = ctx;
  double r = xn[0], theta = xn[1];
  double A0 = app->A0;
  double hw = app->pulse_halfwidth;

  // Two discontinuous shells: S1 outgoing (D_theta and B_phi in phase), S2 incoming (opposite B_phi).
  double S1 = (r >= app->r_pulse1 - hw && r <= app->r_pulse1 + hw) ? 1.0 : 0.0;
  double S2 = (r >= app->r_pulse2 - hw && r <= app->r_pulse2 + hw) ? 1.0 : 0.0;
  double Dtheta = A0 * sin(theta) * (S1 + S2);
  double Bphi = A0 * (S1 - S2);

  // Set fields (D^i, B^i) and correction potentials.
  fout[0] = 0.0;
  fout[1] = Dtheta;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = Bphi;
  fout[6] = 0.0;
  fout[7] = 0.0;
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

  struct sph_pulse_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);

  // Geometry.
  struct gkyl_vlasov_geom geom = {
    .mass_bh = 0.0,
    .spin_bh = 0.0,
    .use_preset_geom = true,
    .triad_preset_geom_type = GKYL_TRIAD_SPHERICAL_RTHETA,
  };

  // Field (GR Maxwell, D and B).
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .field_id = GKYL_FIELD_GR_D_B,
    .rp_type = GKYL_MAXWELL_FRAME_RP_ROE,
    .upwind_tau = 1.0,

    .elcErrorSpeedFactor = 1.0, // chi = c*elcErrorSpeedFactor = 1.
    .mgnErrorSpeedFactor = 1.0, // gamma = c*mgnErrorSpeedFactor = 1.
    .K_phi = 1.0, // Damping constant (electric field).
    .K_psi = 1.0, // Damping constant (magnetic field).
    .use_geom_sources = true, // Geometric source terms of the curvilinear geometry.
    .limit_em = true, // Slope limiter of the field.

    .init = evalFieldInit,
    .ctx = &ctx,
    .bcx = {.lower = {.type = GKYL_FIELD_COPY}, .upper = {.type = GKYL_FIELD_COPY}},
    .bcy = {.lower = {.type = GKYL_FIELD_COPY}, .upper = {.type = GKYL_FIELD_COPY}},
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Vlasov-Maxwell app.
  // Vlasov app (field only).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {ctx.r0, ctx.theta0},
    .upper = {ctx.r1, ctx.theta1},
    .cells = {NR, NTHETA},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .num_species = 0,

    .geom = geom,
    .field = field,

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

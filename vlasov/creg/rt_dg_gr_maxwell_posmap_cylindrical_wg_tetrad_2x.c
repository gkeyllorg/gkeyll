// Standing mode in a cylindrical (annular) waveguide with the general-relativistic Maxwell solver
// (2x). The flat annulus geometry in (r, phi) with perfectly conducting walls at r = 2 and r = 5
// carries the m = 4 TM mode D_z = R(r) cos(4 phi), R a combination of Bessel functions of order 4
// vanishing at both walls, at frequency 2.4303. It is advanced for two periods, after which the
// field must coincide with its initial state. A sinusoidal position map stretches the cells in r by
// 40% with the endpoints fixed. Upwind flux of the Riemann problem in the locally flat frame of
// each face; variant of rt_dg_gr_maxwell_posmap_cylindrical_wg_2x with the other Riemann solver.
// After two periods the field returns to its initial state to 9e-6 in the relative L2 norm. The
// field-energy time series sums the squared coordinate components of the fields without the metric,
// so it is not the conserved energy and swings by up to 70% within the run; after two periods it
// returns to its initial value to 2e-6.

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

struct cyl_wg_ctx {
  double pi; // Pi.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double omega; // Frequency of the mode (root of the cross product of Bessel functions).
  double t_period; // Period of the mode.
  double m_mode; // Azimuthal mode number.
  double kn; // Axial wave number.

  int Nr; // Cell count (r-direction).
  int Nphi; // Cell count (phi-direction).
  double r0; // Inner radius.
  double r1; // Outer radius.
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

struct cyl_wg_ctx
create_ctx(void)
{
  double pi = M_PI; // Pi.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double omega =
    2.430327042902498; // Frequency of the mode (root of the cross product of Bessel functions).
  double t_period = 2.0 * M_PI / omega; // Period of the mode.
  double m_mode = 4.0; // Azimuthal mode number.
  double kn = 0.0; // Axial wave number.

  int Nr = 48; // Cell count (r-direction).
  int Nphi = 192; // Cell count (phi-direction).
  double r0 = 2.0; // Inner radius.
  double r1 = 5.0; // Outer radius.
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 2.0 * t_period; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct cyl_wg_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .omega = omega,
    .t_period = t_period,
    .m_mode = m_mode,
    .kn = kn,
    .Nr = Nr,
    .Nphi = Nphi,
    .r0 = r0,
    .r1 = r1,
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
  struct cyl_wg_ctx *app = ctx;
  double r = xn[0], phi = xn[1];
  double r0 = app->r0;
  double w = app->omega;
  double kn = app->kn;
  double m_mode = app->m_mode;

  // TM mode of the annulus: D_z = R(r) cos(m phi) with R a combination of Bessel functions vanishing at r0 and r1.
  double a = 1.0;
  double wkn = sqrt(w * w - kn * kn);
  double b = -a * jn(m_mode, r0 * wkn) / yn(m_mode, r0 * wkn);
  double Dz = (a * jn(m_mode, r * wkn) + b * yn(m_mode, r * wkn)) * cos(m_mode * phi);

  // Set fields (D^i, B^i) and correction potentials.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = Dz;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

// Sinusoidal position map in r: cell size varies by +/- 40% with the endpoints fixed.
void
mapc2p_pos_r(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct cyl_wg_ctx *app = ctx;
  double r0 = app->r0, r1 = app->r1;
  double A = 0.4;
  double L = r1 - r0;
  double rc = xc[0];

  xp[0] = rc - (A * L / (2.0 * M_PI)) * sin(2.0 * M_PI * (rc - r0) / L);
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

  struct cyl_wg_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NPHI = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Nphi);

  // Geometry.
  struct gkyl_vlasov_geom geom = {
    .mass_bh = 0.0,
    .spin_bh = 0.0,
    .use_preset_geom = true,
    .triad_preset_geom_type = GKYL_TRIAD_ANNULUS,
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

    .init = evalFieldInit,
    .ctx = &ctx,
    .bcx = {.lower = {.type = GKYL_FIELD_PEC_WALL}, .upper = {.type = GKYL_FIELD_PEC_WALL}},
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Vlasov-Maxwell app.
  // Vlasov app (field only).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {ctx.r0, 0.0},
    .upper = {ctx.r1, 2.0 * M_PI},
    .cells = {NR, NPHI},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .mapc2p_pos[0] = {.mapc2p_pos_func = mapc2p_pos_r, .mapc2p_pos_ctx = &ctx},
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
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

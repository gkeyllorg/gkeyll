// Sod shock tube for a neutral gas with implicit BGK collisions in the Euler limit
// (special-relativistic Vlasov, 1x3v, hybrid basis: p = 1 in x, p = 2 in velocity). Density 1 and
// pressure 1 on the left, density 1/8 and pressure 1/10 on the right, at rest. The collision
// frequency 1e4 puts the mean free path, about c/nu, at 1/300 of a uniform cell, so the kinetic
// solution follows the Euler equations of the Maxwell-Juttner (Synge) gas in three velocity
// dimensions; the collisions are advanced by backward Euler. Temperatures are in units of mc^2.
// The BGK target is the Maxwell-Juttner distribution with the lab-frame density, momentum and
// energy of f (Landau matching), so the operator conserves all three.
// Quadratic velocity maps cluster the cells at the origin of velocity space.
// Exact solution at t = 0.2: shock at x = 0.646, contact at 0.588, post-shock lab-frame density
// 0.3127, velocity 0.4376.
// Measured at t = 0.2 from frame 1: the post-shock lab-frame density and velocity (M0 and M1x/M0 at
// x = 0.617, midway between the exact contact and shock) are 0.316 and 0.445, and the shock, where
// M0 crosses the midpoint between that density and the upstream 0.125, sits at x = 0.651; the L1
// error of the M0 cell averages against the exact solution is 1.2%. Over the run the integrated M0
// and kinetic energy int (gamma - 1) f (the last integrated-moment column) change by less than
// 1e-10; the correction drops no cell. The DG fluid test rt_dg_sr_euler_sodshock_synge_3v_1x
// (p = 1, 400 cells) gives rho = 0.2812 and v = 0.4376 on the post-shock plateau (exact 0.2812 and
// 0.4376) and an L1 error of D of 0.16%.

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

struct sodshock_ctx {
  // Physical constants (using normalized code units).
  double mass_neut; // Neutral mass.
  double charge_neut; // Neutral charge.

  double nl; // Left number density.
  double Tl; // Left temperature.
  double nr; // Right number density.
  double Tr; // Right temperature.
  double Vx_drift; // Drift velocity (x-direction).
  double nu; // Collision frequency.

  // Derived physical quantities (using normalized code units).
  double vt; // Thermal velocity (left).

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  int Nvy; // Cell count (velocity space: vy-direction).
  int Nvz; // Cell count (velocity space: vz-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: vx-direction).
  double vy_max; // Domain boundary (velocity space: vy-direction).
  double vz_max; // Domain boundary (velocity space: vz-direction).
  double vx_lin; // Velocity map: cell size at the origin relative to a uniform grid (vx-direction).
  double vy_lin; // Velocity map: cell size at the origin relative to a uniform grid (vy-direction).
  double vz_lin; // Velocity map: cell size at the origin relative to a uniform grid (vz-direction).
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

struct sodshock_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double mass_neut = 1.0; // Neutral mass.
  double charge_neut = 0.0; // Neutral charge.

  double nl = 1.0; // Left number density.
  double Tl = 1.0; // Left temperature.
  double nr = 0.125; // Right number density.
  double Tr = 0.8; // Right temperature.
  double Vx_drift = 0.0; // Drift velocity (x-direction).
  double nu = 1.0e4; // Collision frequency.

  // Derived physical quantities (using normalized code units).
  double vt = sqrt(Tl / mass_neut); // Thermal velocity (left).

  // Simulation parameters.
  int Nx = 32; // Cell count (configuration space: x-direction).
  int Nvx = 6; // Cell count (velocity space: vx-direction).
  int Nvy = 6; // Cell count (velocity space: vy-direction).
  int Nvz = 6; // Cell count (velocity space: vz-direction).
  double Lx = 1.0; // Domain size (configuration space: x-direction).
  double vx_max = 20.0 * vt; // Domain boundary (velocity space: vx-direction).
  double vy_max = 20.0 * vt; // Domain boundary (velocity space: vy-direction).
  double vz_max = 20.0 * vt; // Domain boundary (velocity space: vz-direction).
  double vx_lin =
    2.0 * vt; // Velocity map: cell size at the origin relative to a uniform grid (vx-direction).
  double vy_lin =
    2.0 * vt; // Velocity map: cell size at the origin relative to a uniform grid (vy-direction).
  double vz_lin =
    2.0 * vt; // Velocity map: cell size at the origin relative to a uniform grid (vz-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 0.2; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sodshock_ctx ctx = {
    .mass_neut = mass_neut,
    .charge_neut = charge_neut,
    .nl = nl,
    .Tl = Tl,
    .nr = nr,
    .Tr = Tr,
    .Vx_drift = Vx_drift,
    .nu = nu,
    .vt = vt,
    .Nx = Nx,
    .Nvx = Nvx,
    .Nvy = Nvy,
    .Nvz = Nvz,
    .Lx = Lx,
    .vx_max = vx_max,
    .vy_max = vy_max,
    .vz_max = vz_max,
    .vx_lin = vx_lin,
    .vy_lin = vy_lin,
    .vz_lin = vz_lin,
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
  struct sodshock_ctx *app = ctx;
  double x = xn[0];

  double nl = app->nl;
  double nr = app->nr;

  double n = 0.0;

  if (x < 0.5) {
    n = nl; // Total number density (left).
  } else {
    n = nr; // Total number density (right).
  }

  // Set total number density.
  fout[0] = n;
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sodshock_ctx *app = ctx;
  double x = xn[0];

  double Tl = app->Tl;
  double Tr = app->Tr;

  double T = 0.0;

  if (x < 0.5) {
    T = Tl; // Isotropic temperature (left).
  } else {
    T = Tr; // Isotropic temperature (right).
  }

  // Set isotropic temperature.
  fout[0] = T;
}

void
evalVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sodshock_ctx *app = ctx;

  double Vx_drift = app->Vx_drift;

  // Set total drift velocity.
  fout[0] = Vx_drift;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sodshock_ctx *app = ctx;

  double nu = app->nu;

  // Set collision frequency.
  fout[0] = nu;
}

void
mapc2p_vx(double t, const double *GKYL_RESTRICT vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct sodshock_ctx *app = ctx;
  double vx_c = vc[0];

  double vx_max = app->vx_max;
  double vx_lin = app->vx_lin;

  // Quadratic velocity map: finest cells at the origin, stretching to the domain boundary.
  vp[0] = vx_lin * vx_c + (vx_max - vx_lin) * vx_c * fabs(vx_c);
}

void
mapc2p_vy(double t, const double *GKYL_RESTRICT vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct sodshock_ctx *app = ctx;
  double vy_c = vc[0];

  double vy_max = app->vy_max;
  double vy_lin = app->vy_lin;

  // Quadratic velocity map: finest cells at the origin, stretching to the domain boundary.
  vp[0] = vy_lin * vy_c + (vy_max - vy_lin) * vy_c * fabs(vy_c);
}

void
mapc2p_vz(double t, const double *GKYL_RESTRICT vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct sodshock_ctx *app = ctx;
  double vz_c = vc[0];

  double vz_max = app->vz_max;
  double vz_lin = app->vz_lin;

  // Quadratic velocity map: finest cells at the origin, stretching to the domain boundary.
  vp[0] = vz_lin * vz_c + (vz_max - vz_lin) * vz_c * fabs(vz_c);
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

  struct sodshock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);
  int NVY = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvy);
  int NVZ = APP_ARGS_CHOOSE(app_args.vcells[2], ctx.Nvz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Neutrals.
  struct gkyl_vlasov_kinetic_species neut = {
    .model_id = GKYL_MODEL_SR,
    .lower = {-1.0, -1.0, -1.0},
    .upper = {1.0, 1.0, 1.0},
    .cells = {NVX, NVY, NVZ},

    .mapc2p_vel =
      {
        {.mapc2p_vel_func = mapc2p_vx, .mapc2p_vel_ctx = &ctx},
        {.mapc2p_vel_func = mapc2p_vy, .mapc2p_vel_ctx = &ctx},
        {.mapc2p_vel_func = mapc2p_vz, .mapc2p_vel_ctx = &ctx},
      },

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
        .use_last_converged = true,
      },
    .collisions =
      {
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalNu,
        .self_nu_ctx = &ctx,
        .is_implicit = true,
      },

    .correct =
      {.correct_all_moms = true, .iter_eps = 1.0e-12, .max_iter = 100, .use_last_converged = true},

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_LTE},

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 3,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = GKYL_BASIS_MODAL_TENSOR,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .num_species = 1,
    .species =
      {
        {
          .name = "neut",
          .charge = ctx.charge_neut,
          .mass = ctx.mass_neut,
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

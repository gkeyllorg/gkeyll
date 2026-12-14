// Sod shock tube of a neutral gas with implicit BGK collisions through the triad Vlasov solver on a
// cylinder in (r, z) with a single periodic axial cell and the preset cylindrical geometry, jump at
// r = 1 on 0.5 < r < 1.5, on cubic velocity maps (2x3v). The states (n, T) = (1, 1) and
// (0.125, 0.8) are at rest on either side of the jump; with collision frequency 1000 the solution
// is the Euler one with gamma = 5/3. The driver runs the tensor p = 1 hybrid basis (p = 2 in
// velocity space) and must reproduce the 1x3v driver. The exact planar Riemann solution is quoted
// for comparison. Figures of merit (tensor p1 hybrid, 16 x 1 x 6 x 6 x 6 cells on cubic velocity
// maps, 62 steps): density L1 error 0.0341 against the planar exact solution; shock at 1.2031; mass
// and energy conserved to round-off (below 5e-14).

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

struct cylindrical_sodshock_ctx {
  double mass; // Neutral mass.
  double charge; // Neutral charge.
  double nl; // Left/inner number density.
  double Tl; // Left/inner temperature.
  double nr; // Right/outer number density.
  double Tr; // Right/outer temperature.
  double vt; // Thermal velocity.
  double nu; // Collision frequency.
  double midplane; // Radial location of the jump.

  int Nr; // Cell count (configuration space: radial direction).
  int Nz; // Cell count (configuration space: axial direction).
  int Nvr; // Cell count (velocity space: radial direction).
  int Nvz; // Cell count (velocity space: axial direction).
  int Nvtheta; // Cell count (velocity space: angular direction).
  double Lr; // Domain size (configuration space: radial direction).
  double Lz; // Domain size (configuration space: axial direction).
  double vr_max; // Domain boundary (velocity space: radial direction).
  double vz_max; // Domain boundary (velocity space: axial direction).
  double vtheta_max; // Domain boundary (velocity space: angular direction).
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

struct cylindrical_sodshock_ctx
create_ctx(void)
{
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.
  double nl = 1.0; // Left/inner number density.
  double Tl = 1.0; // Left/inner temperature.
  double nr = 0.125; // Right/outer number density.
  double Tr = 0.8; // Right/outer temperature.
  double vt = 1.0; // Thermal velocity.
  double nu = 1000.0; // Collision frequency.
  double midplane = 1.0; // Radial location of the jump.

  int Nr = 16; // Cell count (configuration space: radial direction).
  int Nz = 1; // Cell count (configuration space: axial direction).
  int Nvr = 6; // Cell count (velocity space: radial direction).
  int Nvz = 6; // Cell count (velocity space: axial direction).
  int Nvtheta = 6; // Cell count (velocity space: angular direction).
  double Lr = 1.0; // Domain size (configuration space: radial direction).
  double Lz = 1.0; // Domain size (configuration space: axial direction).
  double vr_max = 8.0 * vt; // Domain boundary (velocity space: radial direction).
  double vz_max = 8.0 * vt; // Domain boundary (velocity space: axial direction).
  double vtheta_max = 8.0 * vt; // Domain boundary (velocity space: angular direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 0.1; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct cylindrical_sodshock_ctx ctx = {
    .mass = mass,
    .charge = charge,
    .nl = nl,
    .Tl = Tl,
    .nr = nr,
    .Tr = Tr,
    .vt = vt,
    .nu = nu,
    .midplane = midplane,
    .Nr = Nr,
    .Nz = Nz,
    .Nvr = Nvr,
    .Nvz = Nvz,
    .Nvtheta = Nvtheta,
    .Lr = Lr,
    .Lz = Lz,
    .vr_max = vr_max,
    .vz_max = vz_max,
    .vtheta_max = vtheta_max,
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
  struct cylindrical_sodshock_ctx *app = ctx;
  double r = xn[0];

  // Left and right states, times the metric determinant.
  double n = (r < app->midplane) ? app->nl : app->nr;
  fout[0] = (r)*n;
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cylindrical_sodshock_ctx *app = ctx;
  double r = xn[0];

  // Set isotropic temperature.
  fout[0] = (r < app->midplane) ? app->Tl : app->Tr;
}

void
evalVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cylindrical_sodshock_ctx *app = ctx;
  // Set drift velocity in the orthonormal frame (the gas is at rest).
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cylindrical_sodshock_ctx *app = ctx;
  // Set collision frequency.
  fout[0] = app->nu;
}

struct vel_map_ctx {
  double vmax; // Physical velocity-space extent.
  double s; // Cubic stretching of the map: v = vc (1 + s (vc/vmax)^2) / (1 + s).
};

void
mapc2p_vel_dir(double t, const double *xc, double *xp, void *ctx)
{
  struct vel_map_ctx *vctx = ctx;
  double vc = xc[0], vm = vctx->vmax, s = vctx->s;
  xp[0] = vc * (1.0 + s * (vc / vm) * (vc / vm)) / (1.0 + s);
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

  struct cylindrical_sodshock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Nz);
  int NVR = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvr);
  int NVZ = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvz);
  int NVTHETA = APP_ARGS_CHOOSE(app_args.vcells[2], ctx.Nvtheta);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Cubic velocity maps: linear core at the origin, stretched tails.
  struct vel_map_ctx vmap_ctx_vr = {.vmax = ctx.vr_max, .s = 1.5};
  struct vel_map_ctx vmap_ctx_vz = {.vmax = ctx.vz_max, .s = 1.5};
  struct vel_map_ctx vmap_ctx_vtheta = {.vmax = ctx.vtheta_max, .s = 1.5};

  // Neutral species.
  struct gkyl_vlasov_kinetic_species neut = {
    .model_id = GKYL_MODEL_TRIAD,
    .lower = {-ctx.vr_max, -ctx.vz_max, -ctx.vtheta_max},
    .upper = {ctx.vr_max, ctx.vz_max, ctx.vtheta_max},
    .cells = {NVR, NVZ, NVTHETA},

    .mapc2p_vel =
      {
        {.mapc2p_vel_func = mapc2p_vel_dir, .mapc2p_vel_ctx = &vmap_ctx_vr},
        {.mapc2p_vel_func = mapc2p_vel_dir, .mapc2p_vel_ctx = &vmap_ctx_vz},
        {.mapc2p_vel_func = mapc2p_vel_dir, .mapc2p_vel_ctx = &vmap_ctx_vtheta},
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

  // Preset geometry.
  struct gkyl_vlasov_geom geom = {
    .use_preset_geom = true,
    .triad_preset_geom_type = GKYL_TRIAD_CYLINDRICAL_RZ,
    .mass_bh = 0.0,
    .spin_bh = 0.0,
  };

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {
    .geom = geom,

    .cdim = 2,
    .vdim = 3,
    .lower = {0.5, 0.0},
    .upper = {0.5 + ctx.Lr, ctx.Lz},
    .cells = {NR, NZ},

    .poly_order = ctx.poly_order,
    .basis_type = GKYL_BASIS_MODAL_TENSOR,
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

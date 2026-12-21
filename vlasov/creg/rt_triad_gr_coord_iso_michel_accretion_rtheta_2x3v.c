// Michel accretion of a Juttner gas onto a Schwarzschild black hole in isotropic coordinates (the
// areal radius is r = rho psi^2 with psi = 1 + M/(2 rho)) through the GR triad Vlasov solver with
// implicit BGK collisions (2x3v, the rho and theta directions of the spherical chart with a single
// reflecting theta cell about the equator, on cubic velocity maps). The exact transonic Michel
// solution with sonic radius 8 M (temperature 0.037 at r = 15 M rising to 0.088 at r = 4 M, radial
// four-velocity U^r -0.14 to -0.45; the observers of these coordinates are at rest and see the gas
// fall at the four-velocity -0.15 to -0.63, so the map of the radial momentum is centred on -0.4
// and reaches -2.4: the distribution of a gas that moves at this speed has a long tail along its
// motion, 1e-2 of its peak at a momentum of -1.9 and 6e-4 at -2.4 in the innermost cell) is the
// initial state (the Michel state of gkyl_gr_stationary, GKYL_GR_STATIONARY_MICHEL, projected as a
// local thermal equilibrium); both radial boundaries, at the areal radii r = 4 M and 15 M (rho =
// 2.914 M and 13.982 M), hold the Michel state: these coordinates end at the horizon, and outside
// of it collisions can scatter a particle back out, so an absorbing edge is not the flow into the
// hole. The driver runs the tensor p = 1 hybrid basis on a coarser grid and shorter run (t = 5 M)
// than the radial driver and must reproduce it at equal resolution. The accretion rate r^2 n U^r
// computed from the rest-frame LTE moments must equal the exact -16 M^2 at every radius, and the
// profile must stay stationary over the run. Twin of
// rt_triad_gr_coord_ks_michel_accretion_rtheta_2x3v (Kerr-Schild coordinates, through the horizon).
// Figures of merit (tensor p1 hybrid, 10 x 1 x 6 x 6 x 6 cells on cubic velocity maps, 34 steps):
// the accretion rate r^2 n U^r from the rest-frame LTE moments is -16.010 at t = 0 (exact -16,
// constant in r to 2.0e-3) and -16.08 at t = 5 M (constant to 1.1e-2); over the run the density,
// temperature and drift profiles change by at most 1.1e-2, 2.6e-2 and 7.4e-3 inside r = 12 M; the
// mass changes by 6.9e-4.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole_isotropic.h>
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

struct michel_ctx {
  double mass; // Neutral mass.
  double charge; // Neutral charge.
  double mass_bh; // Black hole mass M.
  double nu; // Collision frequency.
  double r_sonic; // Sonic radius.
  double n_sonic; // Rest-frame number density at the sonic radius.
  double vt; // Momentum scale (units of m c).

  int Nr; // Cell count (configuration space: radial direction).
  int Ntheta; // Cell count (configuration space: polar direction).
  int Nvr; // Cell count (velocity space: radial momentum).
  int Nvtheta; // Cell count (velocity space: polar momentum).
  int Nvphi; // Cell count (velocity space: azimuthal momentum).
  double dtheta; // Polar extent of the single cell about the equator.
  double r_min; // Inner radius (fixed to the Michel state).
  double r_max; // Outer radius (fixed to the Michel state).
  double vr_max; // Half-width of the radial momentum domain.
  double pr_mid; // Centre of the map of the radial momentum.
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

struct michel_ctx
create_ctx(void)
{
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.
  double mass_bh = 1.0; // Black hole mass M.
  double nu = 15000.0; // Collision frequency.
  double r_sonic = 8.0; // Sonic radius.
  double n_sonic = 1.0; // Rest-frame number density at the sonic radius.
  double vt = 1.0; // Momentum scale (units of m c).

  int Nr = 10; // Cell count (configuration space: radial direction).
  int Ntheta = 1; // Cell count (configuration space: polar direction).
  int Nvr = 6; // Cell count (velocity space: radial momentum).
  int Nvtheta = 6; // Cell count (velocity space: polar momentum).
  int Nvphi = 6; // Cell count (velocity space: azimuthal momentum).
  double dtheta = 0.1; // Polar extent of the single cell about the equator.
  double rad_min = 4.0; // Areal radius of the inner edge.
  double rad_max = 15.0; // Areal radius of the outer edge.
  // Edges: the isotropic radius of the areal radius r, (r - M + sqrt(r (r - 2 M))) / 2.
  double r_min = 0.5 * (rad_min - mass_bh + sqrt(rad_min * (rad_min - 2.0 * mass_bh))
                       ); // Inner radius (fixed to the Michel state).
  double r_max = 0.5 * (rad_max - mass_bh + sqrt(rad_max * (rad_max - 2.0 * mass_bh))
                       ); // Outer radius (fixed to the Michel state).
  double vr_max = 2.0 * vt; // Half-width of the radial momentum domain.
  double pr_mid = -0.4 * vt; // Centre of the map of the radial momentum.
  double vtheta_max = 1.5 * vt; // Domain boundary (velocity space: polar momentum).
  double vphi_max = 1.5 * vt; // Domain boundary (velocity space: azimuthal momentum).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 5.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct michel_ctx ctx = {
    .mass = mass,
    .charge = charge,
    .mass_bh = mass_bh,
    .nu = nu,
    .r_sonic = r_sonic,
    .n_sonic = n_sonic,
    .vt = vt,
    .Nr = Nr,
    .Ntheta = Ntheta,
    .Nvr = Nvr,
    .Nvtheta = Nvtheta,
    .Nvphi = Nvphi,
    .dtheta = dtheta,
    .r_min = r_min,
    .r_max = r_max,
    .vr_max = vr_max,
    .pr_mid = pr_mid,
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
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct michel_ctx *app = ctx;
  // Set collision frequency.
  fout[0] = app->nu;
}

struct vel_map_ctx {
  double vmax; // Physical velocity-space extent.
  double center; // Centre of the map.
  double s; // Cubic stretching of the map: v = center + vc (1 + s (vc/vmax)^2) / (1 + s).
};

void
mapc2p_vel_dir(double t, const double *xc, double *xp, void *ctx)
{
  struct vel_map_ctx *vctx = ctx;
  double vc = xc[0], vm = vctx->vmax, s = vctx->s;
  xp[0] = vctx->center + vc * (1.0 + s * (vc / vm) * (vc / vm)) / (1.0 + s);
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

  struct michel_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);
  int NVR = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvr);
  int NVTHETA = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvtheta);
  int NVPHI = APP_ARGS_CHOOSE(app_args.vcells[2], ctx.Nvphi);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Cubic velocity maps: linear core at the centre of the map, stretched tails.
  struct vel_map_ctx vmap_ctx_vr = {.vmax = ctx.vr_max, .center = ctx.pr_mid, .s = 1.5};
  struct vel_map_ctx vmap_ctx_vtheta = {.vmax = ctx.vtheta_max, .s = 1.5};
  struct vel_map_ctx vmap_ctx_vphi = {.vmax = ctx.vphi_max, .s = 1.5};

  // Neutral species.
  struct gkyl_vlasov_kinetic_species neut = {
    .model_id = GKYL_MODEL_TRIAD_GR,
    .lower = {-ctx.vr_max, -ctx.vtheta_max, -ctx.vphi_max},
    .upper = {ctx.vr_max, ctx.vtheta_max, ctx.vphi_max},
    .cells = {NVR, NVTHETA, NVPHI},

    .mapc2p_vel =
      {
        {.mapc2p_vel_func = mapc2p_vel_dir, .mapc2p_vel_ctx = &vmap_ctx_vr},
        {.mapc2p_vel_func = mapc2p_vel_dir, .mapc2p_vel_ctx = &vmap_ctx_vtheta},
        {.mapc2p_vel_func = mapc2p_vel_dir, .mapc2p_vel_ctx = &vmap_ctx_vphi},
      },

    .num_init = 1,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_GR_STATIONARY,
        .stationary =
          {.id = GKYL_GR_STATIONARY_MICHEL, .ref_dens = ctx.n_sonic, .sonic_radius = ctx.r_sonic},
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

    .bcx = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},

    .num_diag_moments = 4,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_LTE, GKYL_F_MOMENT_ENERGY},
  };

  // Spacetime: a black hole in isotropic coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_isotropic_new(false, ctx.mass_bh, 0.0, 0.0, 0.0, 0.0);

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {
    .cdim = 2,
    .vdim = 3,
    .lower = {ctx.r_min, (M_PI / 2.0) - (ctx.dtheta / 2.0)},
    .upper = {ctx.r_max, (M_PI / 2.0) + (ctx.dtheta / 2.0)},
    .cells = {NR, NTHETA},

    .poly_order = ctx.poly_order,
    .basis_type = GKYL_BASIS_MODAL_TENSOR,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .chart = GKYL_CHART_SPH,
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .spacetime = {.metric = spacetime},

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
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

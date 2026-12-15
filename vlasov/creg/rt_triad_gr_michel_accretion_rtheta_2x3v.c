// Michel accretion of a Juttner gas onto a Schwarzschild black hole in ingoing Kerr-Schild
// coordinates through the GR triad Vlasov solver with implicit BGK collisions (2x3v, the r and
// theta directions of the spheroidal chart with a single reflecting theta cell about the equator,
// on cubic velocity maps). The exact transonic Michel solution with sonic radius 8 M (temperature
// 0.037 at r = 15 M rising to 0.15 inside the horizon, radial four-velocity U^r -0.14 to -0.80) is
// tabulated and projected as the initial state; the outer boundary holds the Michel state and the
// inner boundary at r = 1.8 M, inside the horizon, absorbs the inflow. The driver runs the tensor p
// = 1 hybrid basis on a coarser grid and shorter run (t = 5 M) than the radial driver and must
// reproduce it at equal resolution. The accretion rate r^2 n U^r computed from the rest-frame LTE
// moments must equal the exact -16 M^2 at every radius, and the profile must stay stationary over
// the run. Figures of merit (tensor p1 hybrid, 10 x 1 x 6 x 6 x 6 cells on cubic velocity maps, 96
// steps): the accretion rate r^2 n U^r from the rest-frame LTE moments is -16.006 at t = 0
// (exact -16, constant in r to 3.0e-3) and -15.95 at t = 5 M (constant to 2.9e-2); over the run the
// density, temperature and drift profiles change by at most 4.7e-2, 4.0e-2 and 1.5e-2 inside r = 12
// M; the mass changes by -2.3e-3.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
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
  double vt; // Momentum scale (units of m c).

  int Nr; // Cell count (configuration space: radial direction).
  int Ntheta; // Cell count (configuration space: polar direction).
  int Nvr; // Cell count (velocity space: radial momentum).
  int Nvtheta; // Cell count (velocity space: polar momentum).
  int Nvphi; // Cell count (velocity space: azimuthal momentum).
  double dtheta; // Polar extent of the single cell about the equator.
  double r_min; // Inner radius (inside the horizon; absorbing).
  double r_max; // Outer radius (fixed to the Michel state).
  double vr_max; // Domain boundary (velocity space: radial momentum).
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
  double vt = 1.0; // Momentum scale (units of m c).

  int Nr = 10; // Cell count (configuration space: radial direction).
  int Ntheta = 1; // Cell count (configuration space: polar direction).
  int Nvr = 6; // Cell count (velocity space: radial momentum).
  int Nvtheta = 6; // Cell count (velocity space: polar momentum).
  int Nvphi = 6; // Cell count (velocity space: azimuthal momentum).
  double dtheta = 0.1; // Polar extent of the single cell about the equator.
  double r_min = 1.8; // Inner radius (inside the horizon; absorbing).
  double r_max = 15.0; // Outer radius (fixed to the Michel state).
  double vr_max = 1.5 * vt; // Domain boundary (velocity space: radial momentum).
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

// Michel accretion profile for a Juttner gas onto a Schwarzschild black hole (M = 1), sonic radius
// 8 M: rest-frame density, temperature and the radial spatial four-velocity relative to the
// Kerr-Schild normal observer, tabulated on 67 radii in [1.8, 15] (see the header).
#define MICHEL_NPTS 67
static const double michel_r[MICHEL_NPTS] = {
  1.800000,  2.000000,  2.200000,  2.400000,  2.600000,  2.800000,  3.000000,  3.200000,  3.400000,
  3.600000,  3.800000,  4.000000,  4.200000,  4.400000,  4.600000,  4.800000,  5.000000,  5.200000,
  5.400000,  5.600000,  5.800000,  6.000000,  6.200000,  6.400000,  6.600000,  6.800000,  7.000000,
  7.200000,  7.400000,  7.600000,  7.800000,  8.000000,  8.200000,  8.400000,  8.600000,  8.800000,
  9.000000,  9.200000,  9.400000,  9.600000,  9.800000,  10.000000, 10.200000, 10.400000, 10.600000,
  10.800000, 11.000000, 11.200000, 11.400000, 11.600000, 11.800000, 12.000000, 12.200000, 12.400000,
  12.600000, 12.800000, 13.000000, 13.200000, 13.400000, 13.600000, 13.800000, 14.000000, 14.200000,
  14.400000, 14.600000, 14.800000, 15.000000
};
static const double michel_n[MICHEL_NPTS] = {
  6.164246e+00, 5.373017e+00, 4.749860e+00, 4.247912e+00, 3.835976e+00, 3.492549e+00, 3.202359e+00,
  2.954288e+00, 2.740060e+00, 2.553398e+00, 2.389463e+00, 2.244466e+00, 2.115403e+00, 1.999860e+00,
  1.895884e+00, 1.801870e+00, 1.716494e+00, 1.638653e+00, 1.567421e+00, 1.502014e+00, 1.441767e+00,
  1.386110e+00, 1.334552e+00, 1.286670e+00, 1.242095e+00, 1.200505e+00, 1.161620e+00, 1.125190e+00,
  1.090997e+00, 1.058846e+00, 1.028565e+00, 1.000000e+00, 9.730129e-01, 9.474801e-01, 9.232903e-01,
  9.003430e-01, 8.785475e-01, 8.578215e-01, 8.380903e-01, 8.192859e-01, 8.013460e-01, 7.842141e-01,
  7.678381e-01, 7.521704e-01, 7.371672e-01, 7.227883e-01, 7.089963e-01, 6.957572e-01, 6.830390e-01,
  6.708124e-01, 6.590503e-01, 6.477272e-01, 6.368197e-01, 6.263058e-01, 6.161653e-01, 6.063789e-01,
  5.969291e-01, 5.877990e-01, 5.789732e-01, 5.704371e-01, 5.621770e-01, 5.541801e-01, 5.464342e-01,
  5.389280e-01, 5.316509e-01, 5.245928e-01, 5.177441e-01
};
static const double michel_T[MICHEL_NPTS] = {
  1.512292e-01, 1.409009e-01, 1.321331e-01, 1.245834e-01, 1.180048e-01, 1.122143e-01, 1.070730e-01,
  1.024735e-01, 9.833132e-02, 9.457910e-02, 9.116228e-02, 8.803625e-02, 8.516412e-02, 8.251511e-02,
  8.006333e-02, 7.778680e-02, 7.566677e-02, 7.368711e-02, 7.183388e-02, 7.009497e-02, 6.845977e-02,
  6.691900e-02, 6.546444e-02, 6.408886e-02, 6.278578e-02, 6.154947e-02, 6.037475e-02, 5.925702e-02,
  5.819210e-02, 5.717623e-02, 5.620601e-02, 5.527834e-02, 5.439041e-02, 5.353964e-02, 5.272370e-02,
  5.194042e-02, 5.118784e-02, 5.046414e-02, 4.976765e-02, 4.909682e-02, 4.845022e-02, 4.782653e-02,
  4.722454e-02, 4.664308e-02, 4.608112e-02, 4.553766e-02, 4.501179e-02, 4.450264e-02, 4.400940e-02,
  4.353134e-02, 4.306774e-02, 4.261795e-02, 4.218134e-02, 4.175733e-02, 4.134537e-02, 4.094494e-02,
  4.055556e-02, 4.017677e-02, 3.980813e-02, 3.944923e-02, 3.909968e-02, 3.875912e-02, 3.842720e-02,
  3.810358e-02, 3.778796e-02, 3.748003e-02, 3.717951e-02
};
static const double michel_u[MICHEL_NPTS] = {
  -5.141481e-02, -5.150117e-02, -5.133975e-02, -5.099059e-02, -5.049884e-02, -4.989886e-02,
  -4.921711e-02, -4.847410e-02, -4.768588e-02, -4.686505e-02, -4.602158e-02, -4.516340e-02,
  -4.429679e-02, -4.342677e-02, -4.255735e-02, -4.169170e-02, -4.083238e-02, -3.998138e-02,
  -3.914028e-02, -3.831033e-02, -3.749247e-02, -3.668743e-02, -3.589573e-02, -3.511776e-02,
  -3.435376e-02, -3.360388e-02, -3.286819e-02, -3.214667e-02, -3.143927e-02, -3.074587e-02,
  -3.006633e-02, -2.940047e-02, -2.874810e-02, -2.810899e-02, -2.748291e-02, -2.686962e-02,
  -2.626888e-02, -2.568042e-02, -2.510399e-02, -2.453932e-02, -2.398616e-02, -2.344425e-02,
  -2.291333e-02, -2.239314e-02, -2.188344e-02, -2.138398e-02, -2.089451e-02, -2.041480e-02,
  -1.994460e-02, -1.948371e-02, -1.903188e-02, -1.858890e-02, -1.815457e-02, -1.772866e-02,
  -1.731098e-02, -1.690134e-02, -1.649953e-02, -1.610537e-02, -1.571868e-02, -1.533928e-02,
  -1.496700e-02, -1.460167e-02, -1.424313e-02, -1.389122e-02, -1.354578e-02, -1.320666e-02,
  -1.287373e-02
};

// Linear interpolation of a tabulated profile in r.
static double
michel_interp(const double *tab, double r)
{
  if (r <= michel_r[0]) {
    return tab[0];
  }
  if (r >= michel_r[MICHEL_NPTS - 1]) {
    return tab[MICHEL_NPTS - 1];
  }
  int i = 0;
  while (michel_r[i + 1] < r) {
    i = i + 1;
  }
  double w = (r - michel_r[i]) / (michel_r[i + 1] - michel_r[i]);
  return tab[i] * (1.0 - w) + tab[i + 1] * w;
}

void
evalDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct michel_ctx *app = ctx;
  double r = xn[0];
  double theta = xn[1];

  // Rest-frame density of the Michel profile times the metric determinant sqrt(h).
  fout[0] =
    (r * sqrt((2.0 * app->mass_bh * r) + (r * r)) * sin(theta)) * michel_interp(michel_n, r);
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct michel_ctx *app = ctx;
  double r = xn[0];

  // Rest-frame temperature of the Michel profile.
  fout[0] = michel_interp(michel_T, r);
}

void
evalVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct michel_ctx *app = ctx;
  double r = xn[0];

  // Radial spatial four-velocity relative to the Kerr-Schild normal observer; no angular flow.
  fout[0] = michel_interp(michel_u, r);
  fout[1] = 0.0;
  fout[2] = 0.0;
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

  struct michel_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);
  int NVR = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvr);
  int NVTHETA = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvtheta);
  int NVPHI = APP_ARGS_CHOOSE(app_args.vcells[2], ctx.Nvphi);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Cubic velocity maps: linear core at the origin, stretched tails.
  struct vel_map_ctx vmap_ctx_vr = {.vmax = ctx.vr_max, .s = 1.5};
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

    .bcx = {.lower = {.type = GKYL_SPECIES_ABSORB}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},

    .num_diag_moments = 4,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_LTE, GKYL_F_MOMENT_ENERGY},
  };

  // Spacetime: a black hole in Kerr-Schild coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, ctx.mass_bh, 0.0, 0.0, 0.0, 0.0);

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
        .chart = GKYL_CHART_SPHEROIDAL,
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

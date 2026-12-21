// 2D Bondi-Hoyle-Lyttleton accretion problem onto a static (Schwarzschild) black hole in Cartesian
// Kerr-Schild coordinates, for general relativistic ideal MHD: the wind of
// rt_gr_coord_ks_bhl_static_tetrad with a field along it, sqrt(gamma) B^x = B0 = 0.2 (without
// divergence; plasma beta 2.5 in the wind). Based on the analytical solution for stiff relativistic
// fluids of L. I. Petrich, S. L. Shapiro and S. A. Teukolsky (1988), "Accretion onto a moving black
// hole: An exact solution", Physical Review Letters, Volume 60 (18): 1781-1784. The wind fills the
// domain at the start. Uses HLLD in the locally flat frame of each face with GLM cleaning (c_h set
// each step, no damping); cells in the excision region (inside the horizon) are masked. Variant of
// rt_gr_mhd_coord_ks_bhl_static with the other Riemann solver; GR MHD twin of
// rt_gr_coord_ks_bhl_static_tetrad. Figures of merit (256 x 256 cells, 940 steps, t = 15): the
// densitized rest mass sqrt(gamma) D peaks at 29.0 at the outflow edge x = 4.99, on the flanks of
// the wake (y = 2.00, 3.00); at x = 4.5 the flanks have 23.3 (y = 1.98 and 3.02) around 13.2 on the
// axis: the field along the wind splits the shock cone of rt_gr_coord_ks_bhl_static_tetrad, which
// peaks on the axis. The smallest sqrt(gamma) D outside the horizon is 2.15, max
// |sqrt(gamma) psi| = 0.38 and max |sqrt(gamma) B| = 2.37; the median of |div(sqrt(gamma) B)|
// dx/|sqrt(gamma) B| (central differences) is 3.1e-3 (95th percentile 1.1e-2), and the total rest
// mass grows from 87.8 to 118.8. The wake is unstable to antisymmetric (flip-flop) modes, which
// grow from round-off (at t = 15 the state differs from its mirror image in y by 2% of the peak
// density; the Lax flux of rt_gr_mhd_coord_ks_bhl_static damps them): the details of the final
// state depend on round-off.
// Lua twin: luareg/rt_gr_mhd_coord_ks_bhl_static_tetrad.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_mhd.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_blackhole.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct bhl_static_mhd_ctx {
  struct gkyl_wv_eqn *equation; // Equation object (builds the initial state).
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.

  double rho_wind; // Fluid mass density of the wind.
  double u_wind; // Fluid velocity of the wind.
  double p_wind; // Fluid pressure of the wind.
  double mag0; // Densitized field of the wind, sqrt(gamma) B^x.

  // Spacetime parameters (using geometric units).
  double mass; // Mass of the black hole.
  double spin; // Spin of the black hole.

  double pos_x; // Position of the black hole (x-direction).
  double pos_y; // Position of the black hole (y-direction).
  double pos_z; // Position of the black hole (z-direction).

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime;

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct bhl_static_mhd_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.

  double rho_wind = 3.0; // Fluid mass density of the wind.
  double u_wind = 0.3; // Fluid velocity of the wind.
  double p_wind = 0.05; // Fluid pressure of the wind.
  double mag0 = 0.2; // Densitized field of the wind, sqrt(gamma) B^x.

  // Spacetime parameters (using geometric units).
  double mass = 0.3; // Mass of the black hole.
  double spin = 0.0; // Spin of the black hole.

  double pos_x = 2.5; // Position of the black hole (x-direction).
  double pos_y = 2.5; // Position of the black hole (y-direction).
  double pos_z = 0.0; // Position of the black hole (z-direction).

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, mass, spin, pos_x, pos_y, pos_z);

  // Simulation parameters.
  int Nx = 256; // Cell count (x-direction).
  int Ny = 256; // Cell count (y-direction).
  double Lx = 5.0; // Domain size (x-direction).
  double Ly = 5.0; // Domain size (y-direction).
  double cfl_frac = 0.7; // CFL coefficient (at most 0.7 with GLM in 2D, see gkyl_wv_mhd.h).

  double t_end = 15.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct bhl_static_mhd_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rho_wind = rho_wind,
    .u_wind = u_wind,
    .p_wind = p_wind,
    .mag0 = mag0,
    .mass = mass,
    .spin = spin,
    .pos_x = pos_x,
    .pos_y = pos_y,
    .pos_z = pos_z,
    .spacetime = spacetime,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
    .cfl_frac = cfl_frac,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
  };

  return ctx;
}

// sqrt(gamma) of the metric at a point.
static double
gr_sqrt_det(const struct gkyl_gr_metric_point *mp)
{
  const double(*g)[3] = mp->metric;
  return sqrt(
    g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1]) -
    g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0]) +
    g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0])
  );
}

void
evalGRMHDInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct bhl_static_mhd_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;

  double rho_wind = app->rho_wind;
  double u_wind = app->u_wind;
  double p_wind = app->p_wind;

  double Lx = app->Lx;
  double Ly = app->Ly;

  double rho = 0.0;
  double u = 0.0;
  double p = 0.0;

  rho = rho_wind; // Fluid mass density.
  u = u_wind; // Fluid velocity.
  p = p_wind; // Fluid pressure.

  struct gkyl_gr_spacetime *spacetime = app->spacetime;

  // The state is sqrt(gamma) [D, S_i, tau, B^i, psi]; cells in the excision region start empty.
  for (int i = 0; i < 9; i++) {
    fout[i] = 0.0;
  }
  bool in_excision_region;
  spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);
  if (!in_excision_region) {
    struct gkyl_gr_metric_point mp;
    spacetime->metric_point_func(spacetime, 0.0, x, y, 0.0, &mp);
    double vel[3] = {u, 0.0, 0.0};
    double mag[3] = {app->mag0 / gr_sqrt_det(&mp), 0.0, 0.0};
    gkyl_wv_gr_mhd_cons_vars(app->equation, &mp, rho, p, vel, mag, 0.0, fout);
  }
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

  // Construct communicator for use in app (before any device object: on GPUs under MPI the
  // communicator selects this rank's device).
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  struct bhl_static_mhd_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Fluid equations.
  struct gkyl_wv_eqn *gr_mhd = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_MHD_RP_HLLD,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_alpha = 0.0,
    .use_gpu = app_args.use_gpu,
  });
  ctx.equation = gr_mhd;

  struct gkyl_moment_species fluid = {
    .name = "gr_mhd",
    .equation = gr_mhd,

    .init = evalGRMHDInit,
    .ctx = &ctx,

    // The wind is held at the lower edge.
    .bcx = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 2,
    .lower = {0.0, 0.0},
    .upper = {ctx.Lx, ctx.Ly},
    .cells = {NX, NY},
    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .scheme_type = GKYL_MOMENT_WAVE_PROP,
    .mp_recon = app_args.mp_recon,

    .cfl_frac = ctx.cfl_frac,
    .spacetime = {.metric = ctx.spacetime, .use_excision = true},

    .num_species = 1,
    .species = {fluid},

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
  };

  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);
  struct gkyl_moment_run_inp run_inp = {
    .app_inp = app_inp,
    .time_stepping =
      {
        .t_end = ctx.t_end,
        .num_frames = ctx.num_frames,
        .field_energy_calcs = ctx.field_energy_calcs,
        .integrated_mom_calcs = ctx.integrated_mom_calcs,
        .dt_failure_tol = ctx.dt_failure_tol,
        .num_failures_max = ctx.num_failures_max,
        .is_restart = app_args.is_restart,
        .restart_frame = app_args.restart_frame,
        .num_steps = app_args.num_steps,
      },
  };
  int status = gkyl_moment_run_simulation(&run_inp);

  gkyl_moment_comms_release(comm);
  gkyl_wv_eqn_release(gr_mhd);
  gkyl_gr_spacetime_release(ctx.spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

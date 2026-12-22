// Michel's transonic accretion onto a Schwarzschild black hole of mass M = 1 for general
// relativistic ideal MHD of an ideal gas, gas_gamma = 5/3, with a monopole field along the flow,
// with the DG solver (2x, polynomial order 1, positivity limiter, geometric source inside each
// stage), HLL in the locally flat frame of each face and GLM cleaning
// (c_h set each step, no damping), in the spherical chart (r, theta) of Kerr-Schild coordinates
// (alpha = (1 + 2M/r)^(-1/2), beta^r = 2M/(r + 2M), gamma_rr = 1 + 2M/r, sqrt(gamma) = r^2
// sin(theta) sqrt(gamma_rr)). Stationary spherical flow conserves r^2 rho u^r = -Mdot and
// h u_t = -B, with u_t^2 = 1 - 2M/r + (u^r)^2 and p = K rho^gas_gamma; the sonic point is at r = 20
// with rest-mass density 1. It is the Michel state of gkyl_gr_stationary
// (GKYL_GR_STATIONARY_MICHEL) with the field along the flow of flow_field k = -0.5: sqrt(gamma)
// B^r = k sqrt(-g) rho u^r = k (-Mdot) sin(theta), a monopole without current that exerts no force,
// so that the state is an exact stationary solution of GR MHD with psi = 0 (plasma beta 1.4 at
// r = 10, 0.08 at the horizon). The grid is logarithmic in r on [1, 10] and, in theta on [0, pi],
// finer at the equator than at the poles, theta = pi (xi + sin(2 pi xi)/(4 pi)); the edges
// theta = 0 and pi are the axis; the inner edge is inside the horizon (r = 2), where every
// characteristic leaves (copy), and the outer edge holds the exact state (fixed function); to
// t = 20. The state is sqrt(gamma) [D, S_r, S_theta, S_phi, tau, B^r, B^theta, B^phi, psi],
// momentum index down and field index up in the basis of the chart. Variant of
// rt_dg_gr_mhd_coord_ks_sph_michel_2x with the other Riemann solver; GR MHD twin of
// rt_dg_gr_euler_coord_ks_sph_michel_tetrad_2x. Figures of merit (32 x 16 cells, 1253 steps, to
// t = 20): the L1 difference between the cell averages and those of the initial (exact) state, over
// the L1 norm of the latter (weights dr dtheta), is 9.9e-4 (sqrt(gamma) D), 5.7e-3 (sqrt(gamma)
// S_r), 1.0e-3 (sqrt(gamma) tau) and 3.9e-4 (sqrt(gamma) B^r), the same to two digits over the
// cells next to the axis alone; the error of S_r sits at the horizon, where the field dominates.
// They fall by 4.0 and 4.3 (D) and by 5.3 and 5.0 (S_r) from 16 x 8 to 64 x 32 cells
// (rt_dg_gr_euler_coord_ks_sph_michel_tetrad_2x: 5.8e-4, 9.1e-4 and 4.4e-4 for D, S_r and tau).
// |sqrt(gamma) psi| stays below 2.5e-3 of sqrt(gamma) B^r; S_theta and B^theta stay below 5e-8 and
// 2e-9 of S_r and B^r, and S_phi and B^phi stay 0.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_gr_mhd.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct test_ctx {
  // Physical constants (using normalized code units, c = 1).
  double pi; // Pi.
  double gas_gamma; // Adiabatic index.
  double mass_bh; // Black-hole mass.
  double r_lo; // Lower edge (inside the horizon).
  double r_up; // Upper edge (inflow).
  double r_sonic; // Sonic radius.
  double rho_sonic; // Rest-mass density at the sonic radius.
  double flow_field; // Field along the flow: sqrt(gamma) B^i = k sqrt(-g) rho u^i.

  // Simulation parameters.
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

// Radius of the computational coordinate xi in [0, 1]: r = r_lo (r_up/r_lo)^xi.
void
mapc2p_pos_r(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  const struct test_ctx *app = ctx;
  xp[0] = app->r_lo * pow(app->r_up / app->r_lo, xc[0]);
}

// Polar angle of the computational coordinate xi in [0, 1], finer at the equator than at the
// poles: theta = pi (xi + sin(2 pi xi)/(4 pi)).
void
mapc2p_pos_theta(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  const struct test_ctx *app = ctx;
  xp[0] = app->pi * (xc[0] + 0.5 * sin(2.0 * app->pi * xc[0]) / (2.0 * app->pi));
}

struct test_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double pi = M_PI; // Pi.
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double mass_bh = 1.0; // Black-hole mass.
  double r_lo = 1.0; // Lower edge (inside the horizon).
  double r_up = 10.0; // Upper edge (inflow).
  double r_sonic = 20.0; // Sonic radius.
  double rho_sonic = 1.0; // Rest-mass density at the sonic radius.
  double flow_field = -0.5; // Field along the flow: sqrt(gamma) B^i = k sqrt(-g) rho u^i.

  // Simulation parameters.
  int Nr = 32; // Cell count (r-direction).
  int Ntheta = 16; // Cell count (theta-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 20.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct test_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .mass_bh = mass_bh,
    .r_lo = r_lo,
    .r_up = r_up,
    .r_sonic = r_sonic,
    .rho_sonic = rho_sonic,
    .flow_field = flow_field,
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

  struct test_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Spacetime: a black hole in Kerr-Schild coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, ctx.mass_bh, 0.0, 0.0, 0.0, 0.0);

  // Fluid equations: GLM cleaning (c_h set each step, no damping).
  struct gkyl_wv_eqn *gr_mhd = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_MHD_RP_HLL,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_no_damping = true,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = gr_mhd,
    .proj_id = GKYL_PROJ_GR_STATIONARY,
    .stationary =
      {
        .id = GKYL_GR_STATIONARY_MICHEL,
        .ref_dens = ctx.rho_sonic,
        .sonic_radius = ctx.r_sonic,
        .flow_field = ctx.flow_field,
      },
    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
  };

  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {0.0, 0.0},
    .upper = {1.0, 1.0},
    .cells = {NR, NTHETA},

    // Geometry: the chart, the mapping of the grid and the kind of its edges.
    .geometry =
      {
        .chart = GKYL_CHART_SPH,
        // Computational coordinates (xi, eta) in [0, 1]^2 to the coordinates of the chart.
        .mapc2p_pos[0] = {.mapc2p_pos_func = mapc2p_pos_r, .mapc2p_pos_ctx = &ctx},
        .mapc2p_pos[1] = {.mapc2p_pos_func = mapc2p_pos_theta, .mapc2p_pos_ctx = &ctx},
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_AXIS, .upper = GKYL_TOPOLOGY_AXIS},
          },
      },

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .spacetime = {.metric = spacetime},

    .num_species = 1,
    .species = {{.name = "gr_mhd", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(gr_mhd);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

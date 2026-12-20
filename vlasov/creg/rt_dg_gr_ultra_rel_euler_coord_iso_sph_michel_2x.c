// Transonic spherical accretion onto a Schwarzschild black hole of mass M = 1 for the general
// relativistic Euler equations of an ultra-relativistic gas, p = (gas_gamma - 1) e, gas_gamma =
// 4/3, with the DG solver (2x, polynomial order 1, positivity limiter, geometric source inside each
// stage) and the Lax flux with the largest speed in the curved coordinates, in the spherical chart
// (rho, theta) of isotropic coordinates (the areal radius is r = rho psi^2 with psi = 1 + M/(2
// rho): alpha = (1 - M/(2 rho))/psi, no shift, gamma_ij = psi^4 times the flat metric, sqrt(gamma)
// = psi^6 rho^2 sin(theta)). With n = e^(1/gas_gamma), stationary spherical flow conserves r^2 n
// u^r = -Ndot and n^(gas_gamma - 1) u_t = -B, with u_t^2 = 1 - 2M/r + (u^r)^2 (the flow of F. C.
// Michel (1972), "Accretion of matter by condensed objects", Astrophysics and Space Science 15 (1):
// 153-160, for this gas). The sound speed is sqrt(gas_gamma - 1), so the sonic point, where (u^r)^2
// = M/(2r) = (gas_gamma - 1)/(3 gas_gamma - 2), is at r = 3M for every accretion rate; e = 1 there,
// and the flow is subsonic outside it and supersonic inside: the state at r is the root n of
// (B/n^(gas_gamma - 1))^2 - Ndot^2/(n^2 r^4) - (1 - 2M/r) above the sonic value of that radius for
// r > 3M and below it for r < 3M (bisection). It is the Michel state of gkyl_gr_stationary
// (GKYL_GR_STATIONARY_MICHEL). The grid is logarithmic in rho from r = 2.5 to r = 10 (rho from
// 1.309 to 8.972) and, in theta on [0, pi], finer at the equator than at the poles, theta = pi (xi
// + sin(2 pi xi)/(4 pi)); the edges theta = 0 and pi are the axis; the flow is supersonic at the
// inner edge, outside of the horizon (r = 2) where these coordinates end, and every characteristic
// leaves there (copy), and the outer edge holds the exact state (fixed function); to t = 60. The
// state is sqrt(gamma) [E, S_rho, S_theta, S_phi], momentum index down in the basis of the chart.
// Variant of rt_dg_gr_ultra_rel_euler_coord_iso_sph_michel_tetrad_2x with the other Riemann solver.
// Twin of rt_dg_gr_ultra_rel_euler_coord_ks_sph_michel_2x (Kerr-Schild coordinates, through the
// horizon). At t = 60 the L1 difference between the cell averages and those of the initial
// projection of the exact state, over the L1 norm of the latter (sums over the cells), is 1.9e-4
// (sqrt(gamma) E) and 5.3e-5 (sqrt(gamma) S_rho). The largest cell average of sqrt(gamma) S_theta /
// rho is below 2e-15 of the largest of sqrt(gamma) S_rho.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole_isotropic.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>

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
  double r_lo; // Lower edge.
  double r_up; // Upper edge (inflow).
  double e_sonic; // Rest-frame energy density at the sonic radius.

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

// Isotropic radius of the computational coordinate xi in [0, 1]: rho = r_lo (r_up/r_lo)^xi.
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
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.
  double mass_bh = 1.0; // Black-hole mass.
  double rad_lo = 2.5; // Areal radius of the lower edge.
  double rad_up = 10.0; // Areal radius of the upper edge.
  // Edges: the isotropic radius of the areal radius r, (r - M + sqrt(r (r - 2 M))) / 2.
  double r_lo = 0.5 * (rad_lo - mass_bh + sqrt(rad_lo * (rad_lo - 2.0 * mass_bh))); // Lower edge.
  double r_up =
    0.5 * (rad_up - mass_bh + sqrt(rad_up * (rad_up - 2.0 * mass_bh))); // Upper edge (inflow).
  double e_sonic = 1.0; // Rest-frame energy density at the sonic radius.

  // Simulation parameters.
  int Nr = 32; // Cell count (r-direction).
  int Ntheta = 16; // Cell count (theta-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 60.0; // Final simulation time.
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
    .e_sonic = e_sonic,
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

  // Spacetime: a black hole in isotropic coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_isotropic_new(false, ctx.mass_bh, 0.0, 0.0, 0.0, 0.0);

  // Fluid equations.
  struct gkyl_wv_eqn *gr_ultra_rel_euler =
    gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){
      .gas_gamma = ctx.gas_gamma,
      .rp_type = WV_GR_ULTRA_REL_EULER_RP_LAX,
      .use_gpu = app_args.use_gpu,
    });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = gr_ultra_rel_euler,
    .proj_id = GKYL_PROJ_GR_STATIONARY,
    .stationary = {.id = GKYL_GR_STATIONARY_MICHEL, .ref_dens = ctx.e_sonic},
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
    .species = {{.name = "gr_ultra_rel_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(gr_ultra_rel_euler);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

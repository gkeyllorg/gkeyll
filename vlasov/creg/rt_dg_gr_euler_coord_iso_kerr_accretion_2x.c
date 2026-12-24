// Accretion onto a Kerr black hole of mass M = 1 and spin a = 0.9 for the general relativistic
// Euler equations of a Synge gas with three velocity dimensions, with the DG solver (2x, polynomial
// order 1, positivity limiter, geometric source inside each stage) and the Lax flux with the
// largest speed in the curved coordinates, in the spherical chart (rho, theta): quasi-isotropic
// coordinates, in which the Boyer-Lindquist radius is r = rho (1 + (M + a)/(2 rho))
// (1 + (M - a)/(2 rho)) and which end at the horizon r = r+ = M + sqrt(M^2 - a^2) = 1.4359
// (rho = sqrt(M^2 - a^2)/2), with phi the coordinate of the symmetry. The grid is logarithmic in
// rho from r = 2 to r = 10 (rho from 0.950 to 8.995), outside of the horizon (the flow is
// supersonic at the inner edge, where every characteristic leaves: copy) and, in theta on [0, pi],
// finer at the equator than at the poles, theta = pi (xi + sin(2 pi xi)/(4 pi)); the edges
// theta = 0 and pi are the axis. The initial state, held at the outer edge (fixed function), is the
// Michel state of gkyl_gr_stationary with michel_relax_spin (GKYL_GR_STATIONARY_MICHEL): the gas of
// Michel's transonic accretion flow onto the hole without spin of the same mass (sonic radius 20,
// rest-mass density 1 there), with its density, pressure and energy h u_t = -B at the
// Boyer-Lindquist radius r, falling in with u_phi = u_theta = 0. It is not a solution of the Kerr
// spacetime, and the flow relaxes to a steady one by t = 100. The inflow is supersonic at the outer
// edge, so the steady rest-mass flux is that of the held state through that edge: the rest-mass
// density times int sqrt(R) sin(theta) dtheta, 126.55 per unit phi at r = 10, with
// R = (r^2 + a^2)^2 E^2 - Delta (Sigma + a^2 sin^2(theta) E^2) and E = B/h. The state is
// sqrt(gamma) [D, S_rho, S_theta, S_phi, tau], momentum index down in the basis of the chart.
// Variant of rt_dg_gr_euler_coord_iso_kerr_accretion_tetrad_2x with the other Riemann solver. Twin
// of rt_dg_gr_euler_coord_ks_kerr_accretion_2x (Kerr-Schild coordinates, through the horizon),
// which starts from the same gas and must reach the same flux. At t = 100 the rest-mass flux
// through the cells of each radius, the sum over theta of alpha v^rho sqrt(gamma) D dtheta of the
// cell averages (these coordinates have no radial shift), is -126.56 on average, with
// (max - min)/|mean| over the radii 5.0e-4; sqrt(gamma) S_phi, zero to round-off at t = 0
// (below 2e-12) and conserved, is below 5e-14 at t = 100.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole_isotropic.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_gr_euler.h>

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
  int vdim; // Velocity dimensions of the gas (Synge equation of state).
  double mass_bh; // Black-hole mass.
  double spin_bh; // Black-hole spin parameter a = J / M.
  double r_lo; // Lower edge.
  double r_up; // Upper edge (inflow).
  double r_sonic; // Sonic radius.
  double rho_sonic; // Rest-mass density at the sonic radius.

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

// Quasi-isotropic radius of the computational coordinate xi in [0, 1]: rho = r_lo (r_up/r_lo)^xi.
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
  int vdim = 3; // Velocity dimensions of the gas (Synge equation of state).
  double mass_bh = 1.0; // Black-hole mass.
  double spin_bh = 0.9; // Black-hole spin parameter a = J / M.
  double rad_lo = 2.0; // Boyer-Lindquist radius of the lower edge.
  double rad_up = 10.0; // Boyer-Lindquist radius of the upper edge.
  // Edges: the quasi-isotropic radius of the Boyer-Lindquist radius r,
  // (r - M + sqrt(r^2 - 2 M r + a^2)) / 2 with a = M spin.
  double mspin_bh = mass_bh * spin_bh;
  double r_lo =
    0.5 * (rad_lo - mass_bh + sqrt(rad_lo * (rad_lo - 2.0 * mass_bh) + mspin_bh * mspin_bh)
          ); // Lower edge.
  double r_up =
    0.5 * (rad_up - mass_bh + sqrt(rad_up * (rad_up - 2.0 * mass_bh) + mspin_bh * mspin_bh)
          ); // Upper edge (inflow).
  double r_sonic = 20.0; // Sonic radius.
  double rho_sonic = 1.0; // Rest-mass density at the sonic radius.

  // Simulation parameters.
  int Nr = 32; // Cell count (r-direction).
  int Ntheta = 16; // Cell count (theta-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 100.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct test_ctx ctx = {
    .pi = pi,
    .vdim = vdim,
    .mass_bh = mass_bh,
    .spin_bh = spin_bh,
    .r_lo = r_lo,
    .r_up = r_up,
    .r_sonic = r_sonic,
    .rho_sonic = rho_sonic,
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

  // Spacetime: a black hole in quasi-isotropic coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_isotropic_new(false, ctx.mass_bh, ctx.spin_bh, 0.0, 0.0, 0.0);

  // Fluid equations.
  struct gkyl_wv_eqn *gr_euler = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
    .eos = WV_SR_EULER_EOS_SYNGE,
    .vdim = ctx.vdim,
    .rp_type = WV_GR_EULER_RP_LAX,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = gr_euler,
    .proj_id = GKYL_PROJ_GR_STATIONARY,
    .stationary =
      {
        .id = GKYL_GR_STATIONARY_MICHEL,
        .ref_dens = ctx.rho_sonic,
        .sonic_radius = ctx.r_sonic,
        .michel_relax_spin = true,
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
    .species = {{.name = "gr_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(gr_euler);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

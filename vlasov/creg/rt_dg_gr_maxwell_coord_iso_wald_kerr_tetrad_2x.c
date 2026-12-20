// Wald's stationary magnetosphere of a Kerr black hole with the general-relativistic Maxwell solver
// (2x). Quasi-isotropic (rho, theta) geometry with M = 1 and a = 0.95, in which the Boyer-Lindquist
// radius is r = rho (1 + (M + a)/(2 rho)) (1 + (M - a)/(2 rho)), on rho from r = 2 to r = 5 (rho
// from 0.975 to 3.994), outside of the horizon (r = r+ = M + sqrt(M^2 - a^2) = 1.3122) where these
// coordinates end; the uniform-at-infinity magnetic field B_0 = 1 threading the hole is an exact
// stationary vacuum solution, the Wald state of gkyl_gr_stationary (GKYL_GR_STATIONARY_WALD; Wald
// 1974, B_0 along +z; Komissarov 2004 [MNRAS 350, 427], Eqs. 101-102, gives B_0 along -z), held at
// the radial boundaries by fixed-function conditions with pole conditions at theta = 0 and pi.
// Advanced for five time units, the field must remain stationary. Upwind flux of the Riemann
// problem in the locally flat frame of each face (the Lax flux through the faces on the theta
// poles); variant of rt_dg_gr_maxwell_coord_iso_wald_kerr_2x with the other Riemann solver. Twin of
// rt_dg_gr_maxwell_coord_ks_wald_kerr_tetrad_2x (Kerr-Schild coordinates, through the horizon).
// Over five time units the field changes by 2.4e-4 in the relative L2 norm, and the field-energy
// time series stays constant to within 3e-8 (in these curvilinear coordinates it is not the
// conserved energy, but the field is stationary).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole_isotropic.h>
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

struct wald_ctx {
  double pi; // Pi.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_bh; // Black-hole mass.
  double spin_bh; // Black-hole spin parameter a = J / M.
  double B_0; // Asymptotic magnetic field strength.

  int Nr; // Cell count (rho-direction).
  int Ntheta; // Cell count (theta-direction).
  double r_lo; // Inner radius.
  double r_up; // Outer radius.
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

struct wald_ctx
create_ctx(void)
{
  double pi = M_PI; // Pi.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_bh = 1.0; // Black-hole mass.
  double spin_bh = 0.95; // Black-hole spin parameter a = J / M.
  double B_0 = 1.0; // Asymptotic magnetic field strength.

  int Nr = 48; // Cell count (rho-direction).
  int Ntheta = 192; // Cell count (theta-direction).
  double rad_lo = 2.0; // Boyer-Lindquist radius of the inner edge.
  double rad_up = 5.0; // Boyer-Lindquist radius of the outer edge.
  // Edges: the quasi-isotropic radius of the Boyer-Lindquist radius r,
  // (r - M + sqrt(r^2 - 2 M r + a^2)) / 2 with a = M spin.
  double mspin_bh = mass_bh * spin_bh;
  double r_lo =
    0.5 * (rad_lo - mass_bh + sqrt(rad_lo * (rad_lo - 2.0 * mass_bh) + mspin_bh * mspin_bh)
          ); // Inner radius.
  double r_up =
    0.5 * (rad_up - mass_bh + sqrt(rad_up * (rad_up - 2.0 * mass_bh) + mspin_bh * mspin_bh)
          ); // Outer radius.
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 5.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct wald_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_bh = mass_bh,
    .spin_bh = spin_bh,
    .B_0 = B_0,
    .Nr = Nr,
    .Ntheta = Ntheta,
    .r_lo = r_lo,
    .r_up = r_up,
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

  struct wald_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);

  // Spacetime: a black hole in quasi-isotropic coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_isotropic_new(false, ctx.mass_bh, ctx.spin_bh, 0.0, 0.0, 0.0);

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

    .proj_id = GKYL_PROJ_GR_STATIONARY,
    .stationary = {.id = GKYL_GR_STATIONARY_WALD, .field_inf = ctx.B_0},
    .bcx = {.lower = {.type = GKYL_FIELD_FIXED_FUNC}, .upper = {.type = GKYL_FIELD_FIXED_FUNC}},
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Vlasov-Maxwell app.
  // Vlasov app (field only).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {ctx.r_lo, 0.0},
    .upper = {ctx.r_up, M_PI},
    .cells = {NR, NTHETA},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .chart = GKYL_CHART_SPH,
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_AXIS, .upper = GKYL_TOPOLOGY_AXIS},
          },
      },

    .num_species = 0,

    .spacetime = {.metric = spacetime},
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
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

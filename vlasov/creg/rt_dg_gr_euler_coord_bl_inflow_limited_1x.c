// Stationary supersonic inflow outside the horizon for the general relativistic Euler equations of
// an ideal gas, p = K rho^gas_gamma along the flow, gas_gamma = 5/3, with the DG solver (1x,
// polynomial order 1, characteristic slope limiter (limit_fluid) and positivity limiter, geometric
// source inside each stage) and the Lax flux with the largest speed in the curved coordinates, on
// the slab through the x axis of a Schwarzschild hole of mass M = 1 in the Cartesian-like form of
// Boyer-Lindquist coordinates with a = 0 (Schwarzschild coordinates; the metric of the axis,
// independent of y and z: alpha = sqrt(1 - 2M/x), no shift, gamma_xx = 1/(1 - 2M/x), sqrt(-g) = 1).
// Stationary flow conserves rho u^x = -Mdot and h u_t = -B, with u_t^2 = 1 - 2M/x + (u^x)^2; the
// state at x is the root rho in (0, rho_s) of (B/h)^2 - Mdot^2/rho^2 - (1 - 2M/x), increasing below
// the sonic density rho_s (found by bisection). Upstream state at x = 10: rho = 1, p = 0.05, u^x =
// -0.4. It is the slab inflow state of gkyl_gr_stationary (GKYL_GR_STATIONARY_SLAB_INFLOW). The
// flow is supersonic everywhere; domain [3, 10], outside of the horizon x = 2 where these
// coordinates end, 64 cells, held at the inflow edge (fixed function), copy at x = 3 (every
// characteristic leaves there), to t = 20. The state is sqrt(gamma) [D, S_x, S_y, S_z, tau],
// momentum index down; the slope limiter limits it divided by sqrt(gamma) at the nodes, with the
// momentum in the orthonormal frames of the nodes. Variant of
// rt_dg_gr_euler_boyer_lindquist_inflow_1x with the slope limiter; variant of
// rt_dg_gr_euler_boyer_lindquist_inflow_limited_tetrad_1x with the other Riemann solver. Twin of
// rt_dg_gr_euler_kerr_schild_inflow_limited_1x (Kerr-Schild coordinates, through the horizon).
// Figures of merit (64 cells, polynomial order 1, to t = 20): the L1 differences of the cell
// averages from the exact ones, over the L1 norm of the exact D, are 1.34e-3 for D, 3.38e-3 for S_x
// and 1.06e-3 for tau. They differ from those of rt_dg_gr_euler_boyer_lindquist_inflow_1x by
// 1.32e-3 in L1, relative to the L1 norm of D there.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_boyer_lindquist.h>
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
  double gas_gamma; // Adiabatic index.
  double mass_bh; // Black-hole mass.
  double x_lo; // Lower edge.
  double x_up; // Upper edge (inflow).
  double rho_up; // Rest-mass density at the upper edge.
  double p_up; // Pressure at the upper edge.
  double ux_up; // Four-velocity u^x at the upper edge.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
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

struct test_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double mass_bh = 1.0; // Black-hole mass.
  double x_lo = 3.0; // Lower edge.
  double x_up = 10.0; // Upper edge (inflow).
  double rho_up = 1.0; // Rest-mass density at the upper edge.
  double p_up = 0.05; // Pressure at the upper edge.
  double ux_up = -0.4; // Four-velocity u^x at the upper edge.

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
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
    .gas_gamma = gas_gamma,
    .mass_bh = mass_bh,
    .x_lo = x_lo,
    .x_up = x_up,
    .rho_up = rho_up,
    .p_up = p_up,
    .ux_up = ux_up,
    .Nx = Nx,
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

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Geometry: Schwarzschild in Boyer-Lindquist coordinates with a = 0.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_boyer_lindquist_new(false, ctx.mass_bh, 0.0, 0.0, 0.0, 0.0);

  // Fluid equations.
  struct gkyl_wv_eqn *gr_euler = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_EULER_RP_LAX,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = gr_euler,
    .proj_id = GKYL_PROJ_GR_STATIONARY,
    .stationary =
      {
        .id = GKYL_GR_STATIONARY_SLAB_INFLOW,
        .ref_point = {ctx.x_up},
        .ref_dens = ctx.rho_up,
        .ref_pres = ctx.p_up,
        .ref_vel = ctx.ux_up,
      },
    .limit_fluid = true,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
  };

  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {ctx.x_lo},
    .upper = {ctx.x_up},
    .cells = {NX},
    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .spacetime = {.metric = spacetime},

    .num_species = 1,
    .species = {{.name = "gr_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(gr_euler);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

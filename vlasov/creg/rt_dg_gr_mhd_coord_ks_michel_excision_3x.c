// Michel's transonic accretion onto a Schwarzschild black hole of mass M = 1, in three dimensions,
// for general relativistic ideal MHD of an ideal gas, gas_gamma = 5/3, with a monopole field along
// the flow, with the DG solver (3x, serendipity p1, 32^3 cells, positivity limiter, geometric
// source inside each stage), the Lax flux with the largest speed in the curved coordinates and GLM
// cleaning (c_h set each step, no damping). The gas is that of
// rt_dg_gr_euler_coord_ks_michel_excision_3x: the sonic point is at r = 20 with rest-mass density
// 1, outside of the box. The field is that of flow_field k = -0.5, sqrt(gamma) B^i = k sqrt(-g) rho
// u^i, a monopole that exerts no force, so that the state is an exact stationary solution with psi
// = 0: the Michel state of gkyl_gr_stationary (GKYL_GR_STATIONARY_MICHEL). The hole is at the
// centre of the box [-5, 5]^3 in Cartesian Kerr-Schild coordinates, and the edges of the box hold
// the exact state (fixed function); to t = 10. The cells whose centre lies inside of r = 1.2
// (excision_radius), well inside of the horizon r = 2, are excised (spacetime.use_excision): they
// stay empty, and their surface is a copy boundary (bc_excision). The surface is a staircase, and
// through a face a wave at the speed of light (the GLM potential, the fast waves) can come back
// from the copy unless 2 M n_r^2 > r, n_r the cosine between the normal of the face and the radius,
// which no face at the horizon satisfies. The gas alone, supersonic, leaves there. The copy
// boundary of MHD therefore belongs inside of the horizon, where its error stays: with the surface
// at the horizon the differences below are 2.9e-3, 3.0e-2, 1.6e-3 and 2.9e-3 (HLLD flux). The state
// is sqrt(gamma) [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi], momentum index down and field index
// up. Variant of rt_dg_gr_mhd_coord_ks_michel_excision_tetrad_3x with the other Riemann solver.
// Figures of merit (310 steps): the 208 excised cells are zero at the end; at t = 10 the L1
// difference between the cell averages and those of the start, the exact state, over the L1 norm of
// the latter, is 1.1e-3 (sqrt(gamma) D), 7.5e-3 (the three components of sqrt(gamma) S), 1.2e-3
// (sqrt(gamma) tau) and 6.3e-4 (the three components of sqrt(gamma) B) over the cells with r > 2.5,
// and 4.9e-3, 1.2e-1, 2.3e-2 and 4.3e-3 over all of the live cells, those inside of the horizon
// included.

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
  double gas_gamma; // Adiabatic index.
  double mass_bh; // Black-hole mass.
  double spin_bh; // Black-hole spin parameter a = J / M.
  double r_excision; // Kerr-Schild radius of the excision region (inside the horizon).
  double r_sonic; // Sonic radius.
  double rho_sonic; // Rest-mass density at the sonic radius.
  double flow_field; // Field along the flow: sqrt(gamma) B^i = k sqrt(-g) rho u^i.
  double x_up; // Half width of the box.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  int Nz; // Cell count (z-direction).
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
  double spin_bh = 0.0; // Black-hole spin parameter a = J / M.
  double r_excision = 1.2; // Kerr-Schild radius of the excision region (inside the horizon).
  double r_sonic = 20.0; // Sonic radius.
  double rho_sonic = 1.0; // Rest-mass density at the sonic radius.
  double flow_field = -0.5; // Field along the flow: sqrt(gamma) B^i = k sqrt(-g) rho u^i.
  double x_up = 5.0; // Half width of the box.

  // Simulation parameters.
  int Nx = 32; // Cell count (x-direction).
  int Ny = 32; // Cell count (y-direction).
  int Nz = 32; // Cell count (z-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.
  double t_end = 10.0; // Final simulation time.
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
    .spin_bh = spin_bh,
    .r_excision = r_excision,
    .r_sonic = r_sonic,
    .rho_sonic = rho_sonic,
    .flow_field = flow_field,
    .x_up = x_up,
    .Nx = Nx,
    .Ny = Ny,
    .Nz = Nz,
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
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Spacetime: a black hole in Cartesian Kerr-Schild coordinates, excised inside its horizon.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_inew(&(struct gkyl_gr_blackhole_inp){
    .mass = ctx.mass_bh,
    .spin = ctx.spin_bh,
    .excision_radius = ctx.r_excision,
    .use_gpu = false,
  });

  // Fluid equations: GLM cleaning (c_h set each step, no damping).
  struct gkyl_wv_eqn *eqn = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_MHD_RP_LAX,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_alpha = 0.0,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = eqn,
    .proj_id = GKYL_PROJ_GR_STATIONARY,
    .stationary =
      {
        .id = GKYL_GR_STATIONARY_MICHEL,
        .sonic_radius = ctx.r_sonic,
        .ref_dens = ctx.rho_sonic,
        .flow_field = ctx.flow_field,
      },
    .bcx = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
    .bcy = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
    .bcz = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
    .bc_excision = GKYL_SPECIES_COPY,
  };

  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {
    .cdim = 3,
    .vdim = 0,
    .lower = {-ctx.x_up, -ctx.x_up, -ctx.x_up},
    .upper = {ctx.x_up, ctx.x_up, ctx.x_up},
    .cells = {NX, NY, NZ},
    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },
    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    // The cells in the excision region of the spacetime are excised.
    .spacetime = {.metric = spacetime, .use_excision = true},

    .num_species = 1,
    .species = {{.name = "gr_mhd", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

    .skip_field = true,

    .parallelism =
      {
        .use_gpu = app_args.use_gpu,
        .cuts = {app_args.cuts[0], app_args.cuts[1], app_args.cuts[2]},
        .comm = comm,
      },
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
  gkyl_wv_eqn_release(eqn);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

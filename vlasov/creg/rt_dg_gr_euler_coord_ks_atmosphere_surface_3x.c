// Static atmosphere held up by a reflecting surface around a Schwarzschild black hole of mass M =
// 1, in three dimensions, for the general relativistic Euler equations of an ideal gas, gas_gamma =
// 5/3, with the DG solver (3x, serendipity p1, 32^3 cells, positivity limiter, geometric source
// inside each stage) and the Lax flux with the largest speed in the curved coordinates. The gas is
// at rest with respect to the static observers with uniform specific entropy: h sqrt(-g_tt) is
// uniform, h the specific enthalpy, with rho = 1 and p = 0.1 at r = 6 on the x axis, the
// hydrostatic state of gkyl_gr_stationary (GKYL_GR_STATIONARY_HYDROSTATIC). The faces of the
// surface move at up to 2 M / r = 0.67 of the speed of light with respect to the Eulerian observers
// (the shift), and the gas at rest with the surface moves with them. The hole is at the centre of
// the box [-6, 6]^3 in Cartesian Kerr-Schild coordinates; the cells whose centre lies within the
// Kerr-Schild radius r = 3, the surface, are excised (spacetime.use_excision): they stay empty, and
// their surface, the faces between a live cell and an excised one, is a reflecting wall at rest in
// the coordinates (bc_excision). The edges of the box hold the exact state (fixed function); to t =
// 10. The state is sqrt(gamma) [D, S_x, S_y, S_z, tau], momentum index down. Variant of
// rt_dg_gr_euler_coord_ks_atmosphere_surface_tetrad_3x with the other Riemann solver; DG twin of
// moments/creg/rt_gr_euler_coord_ks_atmosphere_surface_3x.c. Figures of merit (93 steps): the 2176
// excised cells are zero at the end; at t = 10 the L1 difference between the cell averages and
// those of the start, the exact state, over the L1 norm of the latter, is 2.8e-3, 4.9e-3, 3.0e-3
// (sqrt(gamma) D, the three components of sqrt(gamma) S over the norm of sqrt(gamma) D, and
// sqrt(gamma) tau).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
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
  double spin_bh; // Black-hole spin parameter a = J / M.
  double r_surf; // Kerr-Schild radius of the reflecting surface.
  double x_up; // Half width of the box.
  double rho_up; // Rest-mass density at (x_up, 0, 0).
  double p_up; // Pressure at (x_up, 0, 0).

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
  double r_surf = 3.0; // Kerr-Schild radius of the reflecting surface.
  double x_up = 6.0; // Half width of the box.
  double rho_up = 1.0; // Rest-mass density at (x_up, 0, 0).
  double p_up = 0.1; // Pressure at (x_up, 0, 0).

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
    .r_surf = r_surf,
    .x_up = x_up,
    .rho_up = rho_up,
    .p_up = p_up,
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

  // Spacetime: a black hole in Cartesian Kerr-Schild coordinates, excised within the surface.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_inew(&(struct gkyl_gr_blackhole_inp){
    .mass = ctx.mass_bh,
    .spin = ctx.spin_bh,
    .excision_radius = ctx.r_surf,
  });

  // Fluid equations.
  struct gkyl_wv_eqn *eqn = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_EULER_RP_LAX,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = eqn,
    .proj_id = GKYL_PROJ_GR_STATIONARY,
    .stationary =
      {
        .id = GKYL_GR_STATIONARY_HYDROSTATIC,
        .ref_point = {ctx.x_up, 0.0, 0.0},
        .ref_dens = ctx.rho_up,
        .ref_pres = ctx.p_up,
      },
    .bcx = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
    .bcy = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
    .bcz = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
    .bc_excision = GKYL_SPECIES_REFLECT,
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
    .species = {{.name = "gr_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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

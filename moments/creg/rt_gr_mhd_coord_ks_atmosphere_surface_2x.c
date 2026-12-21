// Static atmosphere held up by a perfectly conducting reflecting surface around a Schwarzschild
// black hole of mass M = 1, for general relativistic ideal MHD of an ideal gas, gas_gamma = 5/3,
// with the finite-volume solver (2x, the plane z = 0, geometric source in two half steps around the
// hyperbolic update), HLLD in the locally flat frame of each face and GLM cleaning (c_h set each
// step, no damping) (cfl_frac 0.7, see gkyl_wv_mhd.h), in Cartesian Kerr-Schild coordinates. The
// cells whose centre lies within the areal radius r = 3 are excised, and the faces between an
// excised and a live cell are walls at rest in the coordinates (reflecting excision: the excised
// side is the image of the live side in the wall): the faces of the surface move at up to 2 M / r =
// 0.67 of the speed of light with respect to the Eulerian observers (the shift), and the gas at
// rest with the surface moves with them. The gas is at rest with respect to the static observers
// with uniform specific entropy, without field, the hydrostatic state of gkyl_gr_stationary
// (GKYL_GR_STATIONARY_HYDROSTATIC), rho = 1 and p = 0.1 at r = 10 on the x axis; the outer edges
// hold it (fixed function), to t = 20. The state is sqrt(gamma) [D, S_x, S_y, S_z, tau, B^x, B^y,
// B^z, psi], momentum index down, field index up. GR MHD twin of
// rt_gr_euler_coord_ks_atmosphere_surface_2x. Figures of merit (64 x 64 cells, 44 steps, over the
// live cells): at t = 20 the L1 differences of the cell averages from those of the initial state,
// over the L1 norm of the initial D, are 2.89e-2 for D, 8.76e-2 for S_x and S_y together and
// 3.46e-2 for tau; the sum of the cell averages of D changes by -1.1e-3 of itself, and the field
// and psi stay 0 (rt_gr_euler_coord_ks_atmosphere_surface_2x: 3.39e-2, 1.25e-1, 4.63e-2 and -4.9e-3
// in 31 steps; the change of the mass at the walls grows with the number of steps, as in the 1D
// wall tests). Lua twin: luareg/rt_gr_mhd_coord_ks_atmosphere_surface_2x.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_mhd.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct test_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.
  double mass_bh; // Black-hole mass.
  double x_surf; // Coordinate radius of the reflecting surface.
  double x_up; // Half width of the domain.
  double rho_up; // Rest-mass density at (x_up, 0).
  double p_up; // Pressure at (x_up, 0).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct test_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double mass_bh = 1.0; // Black-hole mass.
  double x_surf = 3.0; // Coordinate radius of the reflecting surface.
  double x_up = 10.0; // Half width of the domain.
  double rho_up = 1.0; // Rest-mass density at (x_up, 0).
  double p_up = 0.1; // Pressure at (x_up, 0).

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
  int Ny = 64; // Cell count (y-direction).
  double cfl_frac = 0.7; // CFL coefficient (at most 0.7 with GLM in 2D, see gkyl_wv_mhd.h).

  double t_end = 20.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct test_ctx ctx = {
    .gas_gamma = gas_gamma,
    .mass_bh = mass_bh,
    .x_surf = x_surf,
    .x_up = x_up,
    .rho_up = rho_up,
    .p_up = p_up,
    .Nx = Nx,
    .Ny = Ny,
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

  // Construct communicator for use in app (before any device object: on GPUs under MPI the
  // communicator selects this rank's device).
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Geometry: Schwarzschild in Cartesian Kerr-Schild coordinates, excised within the surface.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_inew(&(struct gkyl_gr_blackhole_inp){
    .mass = ctx.mass_bh,
    .excision_radius = ctx.x_surf,
  });

  // Fluid equations: GLM cleaning (c_h set each step, no damping); the excision surface is a
  // perfectly conducting reflecting wall.
  struct gkyl_wv_eqn *gr_mhd = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_MHD_RP_HLLD,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_alpha = 0.0,
    .excision_bc = GKYL_WV_EXCISION_REFLECT,
  });

  struct gkyl_moment_species fluid = {
    .name = "gr_mhd",
    .equation = gr_mhd,

    .proj_id = GKYL_PROJ_GR_STATIONARY,
    .stationary =
      {
        .id = GKYL_GR_STATIONARY_HYDROSTATIC,
        .ref_point = {ctx.x_up, 0.0},
        .ref_dens = ctx.rho_up,
        .ref_pres = ctx.p_up,
      },

    .bcx = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
    .bcy = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 2,
    .lower = {-ctx.x_up, -ctx.x_up},
    .upper = {ctx.x_up, ctx.x_up},
    .cells = {NX, NY},
    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .cfl_frac = ctx.cfl_frac,
    .spacetime = {.metric = spacetime, .use_excision = true},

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
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

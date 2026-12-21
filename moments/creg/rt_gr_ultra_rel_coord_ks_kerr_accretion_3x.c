// Stationary accretion of a stiff gas, p = e (gas_gamma = 2, sound speed 1), onto a Kerr black hole
// of mass M = 1 and spin a = 0.9 at rest in the gas, in three dimensions, for the general
// relativistic Euler equations of an ultra-relativistic gas, p = (gas_gamma - 1) e, with the
// finite-volume solver (3x, 64^3 cells) and the Lax flux with the largest speed in the curved
// coordinates. Irrotational flow of this gas has a velocity potential that obeys the wave equation,
// and the stationary solution regular at the horizon is exact (C. Petrich, S. Shapiro and S.
// Teukolsky (1988), "Accretion onto a moving black hole: an exact solution", Physical Review
// Letters 60 (18): 1781-1784, for a hole at rest), with energy density e_inf = 1 far from the hole:
// the state of gkyl_gr_stationary for this flow (GKYL_GR_STATIONARY_PETRICH_SHAPIRO_TEUKOLSKY). The
// hole is at the centre of the box [-5, 5]^3 in Cartesian Kerr-Schild coordinates; the cells whose
// centre lies inside of its outer horizon are excised (spacetime.use_excision): they stay empty,
// and their surface, the faces between a live cell and an excised one, is a copy boundary
// (excision_bc of the equation object), so that the gas leaves through it. The edges of the box
// hold the exact state (fixed function); to t = 10. The state is sqrt(gamma) [E, S_x, S_y, S_z],
// momentum index down. Variant of rt_gr_ultra_rel_coord_ks_kerr_accretion_tetrad_3x with the other
// Riemann solver; finite-volume twin of
// vlasov/creg/rt_dg_gr_ultra_rel_euler_coord_ks_kerr_accretion_excision_3x.c. Figures of merit (71
// steps): the 4520 excised cells are zero at the end; at t = 10 the L1 difference between the cell
// averages and those of the start, the exact state, over the L1 norm of the latter, is 7.5e-2,
// 1.4e-1 (sqrt(gamma) E and the three components of sqrt(gamma) S).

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
  double gas_gamma; // Adiabatic index (stiff gas, p = e).
  double mass_bh; // Black-hole mass.
  double spin_bh; // Black-hole spin parameter a = J / M.
  double e_inf; // Rest-frame energy density far from the hole.
  double x_up; // Half width of the box.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  int Nz; // Cell count (z-direction).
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
  double gas_gamma = 2.0; // Adiabatic index (stiff gas, p = e).
  double mass_bh = 1.0; // Black-hole mass.
  double spin_bh = 0.9; // Black-hole spin parameter a = J / M.
  double e_inf = 1.0; // Rest-frame energy density far from the hole.
  double x_up = 5.0; // Half width of the box.

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
  int Ny = 64; // Cell count (y-direction).
  int Nz = 64; // Cell count (z-direction).
  double cfl_frac = 0.9; // CFL coefficient.
  double t_end = 10.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct test_ctx ctx = {
    .gas_gamma = gas_gamma,
    .mass_bh = mass_bh,
    .spin_bh = spin_bh,
    .e_inf = e_inf,
    .x_up = x_up,
    .Nx = Nx,
    .Ny = Ny,
    .Nz = Nz,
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
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Spacetime: a black hole in Cartesian Kerr-Schild coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, ctx.mass_bh, ctx.spin_bh, 0.0, 0.0, 0.0);

  // Fluid equations.
  struct gkyl_wv_eqn *eqn =
    gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){
      .gas_gamma = ctx.gas_gamma,
      .rp_type = WV_GR_ULTRA_REL_EULER_RP_LAX,
      .excision_bc = GKYL_WV_EXCISION_COPY,
      .use_gpu = app_args.use_gpu,
    });

  struct gkyl_moment_species fluid = {
    .name = "gr_ultra_rel_euler",
    .equation = eqn,
    .proj_id = GKYL_PROJ_GR_STATIONARY,
    .stationary = {.id = GKYL_GR_STATIONARY_PETRICH_SHAPIRO_TEUKOLSKY, .energy_inf = ctx.e_inf},
    .bcx = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
    .bcy = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
    .bcz = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {
    .ndim = 3,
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
    .cfl_frac = ctx.cfl_frac,

    // The cells in the excision region of the spacetime are masked.
    .spacetime = {.metric = spacetime, .use_excision = true},

    .num_species = 1,
    .species = {fluid},

    .parallelism =
      {
        .use_gpu = app_args.use_gpu,
        .cuts = {app_args.cuts[0], app_args.cuts[1], app_args.cuts[2]},
        .comm = comm,
      },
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
  gkyl_wv_eqn_release(eqn);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

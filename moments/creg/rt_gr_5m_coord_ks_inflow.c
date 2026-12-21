// Stationary supersonic inflow of a charged electron-positron plasma through the horizon, with
// two general relativistic Euler fluids coupled to the general relativistic Maxwell equations
// (1x, c = 1), on the slab through the x axis of a Schwarzschild hole of mass M = 1 in Cartesian
// Kerr-Schild coordinates: the flow of rt_gr_euler_coord_ks_inflow.c (gkyl_gr_stationary,
// GKYL_GR_STATIONARY_SLAB_INFLOW) for each species, with the field sqrt(gamma) B^x = 1 along it.
// The species fall together, so there is neither charge nor current, and the solution stays that
// of a neutral fluid whatever the charge: here +/- 100 per unit mass, a plasma frequency far
// beyond the time step (omega_p dt above 10). The forces and the currents are taken in the
// orthonormal frame of the Eulerian observer (gkyl_gr_fluid_em_source); with the current of the
// charge density that moves with the flow in that solve, round-off of the electric field would
// grow by many orders on the way in, so that part is taken as the convection of the field
// (gkyl_bulk_convect_field). The step is the symmetric sequence of the finite-volume solver with
// one implicit fluid-Maxwell source step in the middle of the transport (source_split =
// GKYL_MOMENT_SOURCE_MIDDLE).
//
// Figures of merit (64 cells, 80 steps, to t = 20): |sqrt(gamma) D^i| stays below 3e-16, the
// change of B^x below 5e-16, and the difference of the species below 7e-16. The cell averages of
// D, S_x and tau of each species differ from the initial, exact ones by 2.7e-3, 2.7e-3 and 2.0e-3
// in L1, relative to the L1 norm of the exact ones.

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
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_gr_maxwell.h>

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
  double x_lo; // Lower edge (inside the horizon).
  double x_up; // Upper edge (inflow).
  double rho_up; // Rest-mass density at the upper edge.
  double p_up; // Pressure at the upper edge.
  double ux_up; // Four-velocity u^x at the upper edge.
  double charge; // Charge of the positrons (of unit mass).
  double B0; // Field sqrt(gamma) B^x.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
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
  double x_lo = 1.0; // Lower edge (inside the horizon).
  double x_up = 10.0; // Upper edge (inflow).
  double rho_up = 1.0; // Rest-mass density at the upper edge.
  double p_up = 0.05; // Pressure at the upper edge.
  double ux_up = -0.4; // Four-velocity u^x at the upper edge.
  double charge = 100.0; // Charge of the positrons (of unit mass).
  double B0 = 1.0; // Field sqrt(gamma) B^x.

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 20.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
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
    .charge = charge,
    .B0 = B0,
    .Nx = Nx,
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

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  const struct test_ctx *app = ctx;
  // sqrt(gamma) [D^i, B^i, phi, psi]
  for (int i = 0; i < 8; ++i) {
    fout[i] = i == 3 ? app->B0 : 0.0;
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

  struct test_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app (before any device object: on GPUs under MPI the
  // communicator selects this rank's device).
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Geometry: Schwarzschild in Cartesian Kerr-Schild coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, ctx.mass_bh, 0.0, 0.0, 0.0, 0.0);

  // Fluid equations (one object for both species).
  struct gkyl_wv_eqn *gr_euler = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_EULER_RP_LAX,
  });

  struct gkyl_moment_species elc = {
    .name = "elc",
    .charge = -ctx.charge,
    .mass = 1.0,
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

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
  };

  struct gkyl_moment_species pos = elc;
  snprintf(pos.name, sizeof(pos.name), "pos");
  pos.charge = ctx.charge;

  // Field.
  struct gkyl_wv_eqn *gr_maxwell = gkyl_wv_gr_maxwell_inew(&(struct gkyl_wv_gr_maxwell_inp){
    .b_fact = 1.0,
    .rp_type = GKYL_MAXWELL_FRAME_RP_ROE,
  });

  struct gkyl_moment_species field = {
    .name = "field",
    .equation = gr_maxwell,

    .init = evalFieldInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {ctx.x_lo},
    .upper = {ctx.x_up},
    .cells = {NX},
    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .cfl_frac = ctx.cfl_frac,
    .spacetime = {.metric = spacetime},

    .num_species = 3,
    .species = {elc, pos, field},
    .source_split = GKYL_MOMENT_SOURCE_MIDDLE,

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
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
  gkyl_wv_eqn_release(gr_euler);
  gkyl_wv_eqn_release(gr_maxwell);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

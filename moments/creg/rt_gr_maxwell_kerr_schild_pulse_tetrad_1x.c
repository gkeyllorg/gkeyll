// Ingoing electromagnetic pulse on the x axis of a Schwarzschild black hole in Cartesian
// Kerr-Schild coordinates, with the finite-volume general-relativistic Maxwell equations solved
// in the frame of each face (1x). On the axis gamma_xx = 1 + 2 M/x, beta^x = 2 M/(x + 2 M) and
// alpha = (1 + 2 M/x)^(-1/2), so the ingoing characteristic sqrt(gamma) (D^y - B^z) moves at
// exactly -1: a pulse with sqrt(gamma) D^y = -sqrt(gamma) B^z = F(x)/2 is F(x + t)/2 at time t.
// The pulse starts at x = 7 M and is centred on the horizon x = 2 M at the end. The state is
// sqrt(gamma) (D, B, phi, psi). Upwind flux of the Riemann problem in the frame of each face.
// Finite-volume twin of rt_dg_gr_maxwell_kerr_schild_pulse_tetrad_1x. At t = 5 the relative L2 error of the
// cell averages of sqrt(gamma) D^y (and of sqrt(gamma) B^z) against those of F(x + t)/2 is 1.4e-4,
// and the outgoing characteristic sqrt(gamma) (D^y + B^z) stays zero.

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
#include <gkyl_wv_gr_maxwell.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct pulse_ctx {
  double mass_bh; // Black-hole mass.
  double x_pulse; // Initial centre of the pulse.
  double width; // Width of the pulse.
  double e_fact; // Speed of the electric correction potential.
  double b_fact; // Speed of the magnetic correction potential.

  int Nx; // Cell count.
  double x_lo; // Lower edge (inside the horizon).
  double x_up; // Upper edge.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct pulse_ctx
create_ctx(void)
{
  double mass_bh = 1.0; // Black-hole mass.

  struct pulse_ctx ctx = {
    .mass_bh = mass_bh,
    .x_pulse = 7.0 * mass_bh,
    .width = 0.4 * mass_bh,
    .e_fact = 1.0,
    .b_fact = 1.0,
    .Nx = 1024,
    .x_lo = 0.25 * mass_bh,
    .x_up = 10.0 * mass_bh,
    .cfl_frac = 0.95,
    .t_end = 5.0,
    .num_frames = 1,
    .field_energy_calcs = INT_MAX,
    .integrated_mom_calcs = INT_MAX,
    .dt_failure_tol = 1.0e-4,
    .num_failures_max = 20,
  };
  return ctx;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct pulse_ctx *app = ctx;
  double x = xn[0];

  // sqrt(gamma) D^y = -sqrt(gamma) B^z = F/2.
  double arg = (x - app->x_pulse) / app->width;
  double pulse = exp(-0.5 * arg * arg);

  fout[0] = 0.0;
  fout[1] = 0.5 * pulse;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = -0.5 * pulse;
  fout[6] = 0.0;
  fout[7] = 0.0;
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

  // Construct communicator for use in app (before any device object: on GPUs under MPI the
  // communicator selects this rank's device).
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  struct pulse_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Geometry: Schwarzschild in Cartesian Kerr-Schild coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, ctx.mass_bh, 0.0, 0.0, 0.0, 0.0);

  // Field.
  struct gkyl_wv_eqn *gr_maxwell = gkyl_wv_gr_maxwell_inew(&(struct gkyl_wv_gr_maxwell_inp){
    .e_fact = ctx.e_fact,
    .b_fact = ctx.b_fact,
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

    .num_species = 1,
    .species = {field},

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
  gkyl_wv_eqn_release(gr_maxwell);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

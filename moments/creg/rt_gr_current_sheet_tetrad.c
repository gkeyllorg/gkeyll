// 1D current sheet Riemann problem for the general relativistic Maxwell equations in the tetrad basis.
// Input parameters taken from the initial conditions in Section C3.2 (current sheet), from the article:
// S. S. Komissarov (2004), "Electrodynamics of black hole magnetospheres",
// Monthly Notices of the Royal Astronomical Society, Volume 350 (2): 427-448.
// https://arxiv.org/abs/astro-ph/0402403

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_maxwell_tetrad.h>
#include <gkyl_gr_minkowski.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct current_sheet_ctx {
  // Physical constants (using normalized code units).
  double light_speed; // Speed of light.
  double e_fact; // Factor of speed of light for electric field correction.
  double b_fact; // Factor of speed of light for magnetic field correction.

  double Bx; // Total magnetic field (x-direction).
  double Bz; // Total magnetic field (z-direction).
  double Dx; // Total electric field (x-direction).
  double Dy; // Total electric field (y-direction).
  double Dz; // Total electric field (z-direction).

  double B0; // Reference magnetic field strength.

  // Derived physical quantities (using normalized code units).
  double By_l; // Left magnetic field strength (y-direction).
  double By_r; // Right magnetic field strength (z-direction).

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime;

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  double cfl_frac; // CFL coefficient.

  enum gkyl_spacetime_gauge spacetime_gauge; // Spacetime gauge choice.
  int reinit_freq; // Spacetime reinitialization frequency.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct current_sheet_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double light_speed = 1.0; // Speed of light.
  double e_fact = 1.0; // Factor of speed of light for electric field correction.
  double b_fact = 1.0; // Factor of speed of light for magnetic field correction.

  double Bx = 1.0; // Total magnetic field (x-direction).
  double Bz = 0.0; // Total magnetic field (z-direction).
  double Dx = 0.0; // Total electric field (x-direction).
  double Dy = 0.0; // Total electric field (y-direction).
  double Dz = 0.0; // Total electric field (z-direction).

  double B0 = 0.5; // Reference magnetic field strength.

  // Derived physical quantities (using normalized code units).
  double By_l = B0; // Left magnetic field strength (y-direction).
  double By_r = -B0; // Right magnetic field strength (z-direction).

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);

  // Simulation parameters.
  int Nx = 100; // Cell count (x-direction).
  double Lx = 3.0; // Domain size (x-direction).
  double cfl_frac = 1.0; // CFL coefficient.

  enum gkyl_spacetime_gauge spacetime_gauge = GKYL_STATIC_GAUGE; // Spacetime gauge choice.
  int reinit_freq = 10; // Spacetime reinitialization frequency.

  double t_end = 1.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct current_sheet_ctx ctx = {
    .light_speed = light_speed,
    .e_fact = e_fact,
    .b_fact = b_fact,
    .Bx = Bx,
    .Bz = Bz,
    .Dx = Dx,
    .Dy = Dy,
    .Dz = Dz,
    .B0 = B0,
    .By_l = By_l,
    .By_r = By_r,
    .spacetime = spacetime,
    .Nx = Nx,
    .Lx = Lx,
    .cfl_frac = cfl_frac,
    .spacetime_gauge = spacetime_gauge,
    .reinit_freq = reinit_freq,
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
evalGRMaxwellInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct current_sheet_ctx *app = ctx;

  double Bx = app->Bx;
  double Bz = app->Bz;
  double Dx = app->Dx;
  double Dy = app->Dy;
  double Dz = app->Dz;

  double By_l = app->By_l;
  double By_r = app->By_r;

  double By = 0.0;

  struct gkyl_gr_spacetime *spacetime = app->spacetime;

  if (x < 0.0) {
    By = By_l; // Left total magnetic field (y-direction).
  } else {
    By = By_r; // Right total magnetic field (y-direction).
  }

  double lapse;
  double *shift = gkyl_malloc(sizeof(double[3]));
  bool in_excision_region;

  double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; i++) {
    spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
  }

  spacetime->lapse_function_func(spacetime, 0.0, x, 0.0, 0.0, &lapse);
  spacetime->shift_vector_func(spacetime, 0.0, x, 0.0, 0.0, &shift);
  spacetime->excision_region_func(spacetime, 0.0, x, 0.0, 0.0, &in_excision_region);

  spacetime->spatial_metric_tensor_func(spacetime, 0.0, x, 0.0, 0.0, &spatial_metric);

  // Set electric field.
  fout[0] = Dx;
  fout[1] = Dy;
  fout[2] = Dz;
  // Set magnetic field.
  fout[3] = Bx;
  fout[4] = By;
  fout[5] = Bz;
  // Set correction potentials.
  fout[6] = 0.0;
  fout[7] = 0.0;

  // Set lapse gauge variable.
  fout[8] = lapse;
  // Set shift gauge variables.
  fout[9] = shift[0];
  fout[10] = shift[1];
  fout[11] = shift[2];

  // Set spatial metric tensor.
  fout[12] = spatial_metric[0][0];
  fout[13] = spatial_metric[0][1];
  fout[14] = spatial_metric[0][2];
  fout[15] = spatial_metric[1][0];
  fout[16] = spatial_metric[1][1];
  fout[17] = spatial_metric[1][2];
  fout[18] = spatial_metric[2][0];
  fout[19] = spatial_metric[2][1];
  fout[20] = spatial_metric[2][2];

  // Set excision boundary conditions.
  if (in_excision_region) {
    fout[21] = -1.0;
  } else {
    fout[21] = 1.0;
  }

  // Set evolution parameter.
  fout[22] = 0.0;

  // Set spatial coordinates.
  fout[23] = x;
  fout[24] = 0.0;
  fout[25] = 0.0;

  if (in_excision_region) {
    for (int i = 0; i < 22; i++) {
      fout[i] = 0.0;
    }
    fout[21] = -1.0;
  }

  // Free all tensorial quantities.
  for (int i = 0; i < 3; i++) {
    gkyl_free(spatial_metric[i]);
  }
  gkyl_free(spatial_metric);
  gkyl_free(shift);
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

  struct current_sheet_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Field.
  struct gkyl_wv_eqn *gr_maxwell_tetrad = gkyl_wv_gr_maxwell_tetrad_new(
    ctx.light_speed, ctx.e_fact, ctx.b_fact, ctx.spacetime_gauge, ctx.reinit_freq, ctx.spacetime,
    app_args.use_gpu
  );

  struct gkyl_moment_species field = {
    .name = "field",
    .equation = gr_maxwell_tetrad,

    .init = evalGRMaxwellInit,
    .force_low_order_flux = false, // Use Roe fluxes.
    .ctx = &ctx,

    .bcx = {GKYL_SPECIES_COPY, GKYL_SPECIES_COPY},
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {-0.5 * ctx.Lx},
    .upper = {0.5 * ctx.Lx},
    .cells = {NX},

    .cfl_frac = ctx.cfl_frac,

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
  gkyl_wv_eqn_release(gr_maxwell_tetrad);
  gkyl_gr_spacetime_release(ctx.spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

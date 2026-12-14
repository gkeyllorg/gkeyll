// 2D Blandford-Znajek magnetosphere problem for a rapidly-rotating (Kerr) black hole, for the general relativistic Maxwell equations.
// Input parameters describe an in-plane monopole magnetic field surrounding a rapidly-rotating black hole.
// Based on the perturbative analytical solution for force-free electrodynamics presented in the article:
// R. D. Blandford and R. L. Znajek (1977), "Electromagnetic extraction of energy from Kerr black holes",
// Monthly Notices of the Royal Astronomical Society, Volume 179 (3): 433-456.
// https://academic.oup.com/mnras/article/179/3/433/962905
// The state is sqrt(gamma) (D, B, phi, psi). Upwind flux of the Riemann problem in the frame of
// each face.
// Initial data: the in-plane monopole sqrt(gamma) (B^x, B^y) = B0 (x, y)/(x^2 + y^2) (the field of
// a line source, divergence free in the plane) and D = 0.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_maxwell.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_blackhole.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct bz_monopole_fast_ctx {
  // Mathematical constants (dimensionless).

  // Physical constants (using normalized code units).
  double e_fact; // Factor of speed of light for electric field correction.
  double b_fact; // Factor of speed of light for magnetic field correction.

  double B0; // Reference magnetic field strength.

  // Spacetime parameters (using geometric units).
  double mass; // Mass of the black hole.
  double spin; // Spin of the black hole.

  double pos_x; // Position of the black hole (x-direction).
  double pos_y; // Position of the black hole (y-direction).
  double pos_z; // Position of the black hole (z-direction).

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime;

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct bz_monopole_fast_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).

  // Physical constants (using normalized code units).
  double e_fact = 1.0; // Factor of speed of light for electric field correction.
  double b_fact = 1.0; // Factor of speed of light for magnetic field correction.

  double B0 = 1.0; // Reference magnetic field strength.

  // Spacetime parameters (using geometric units).
  double mass = 1.0; // Mass of the black hole.
  double spin = -0.999; // Spin of the black hole.

  double pos_x = 0.0; // Position of the black hole (x-direction).
  double pos_y = 0.0; // Position of the black hole (y-direction).
  double pos_z = 0.0; // Position of the black hole (z-direction).

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, mass, spin, pos_x, pos_y, pos_z);

  // Simulation parameters.
  int Nx = 256; // Cell count (x-direction).
  int Ny = 256; // Cell count (y-direction).
  double Lx = 10.0; // Domain size (x-direction).
  double Ly = 10.0; // Domain size (y-direction).
  double cfl_frac = 0.8; // CFL coefficient.

  double t_end = 50.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct bz_monopole_fast_ctx ctx = {
    .e_fact = e_fact,
    .b_fact = b_fact,
    .B0 = B0,
    .mass = mass,
    .spin = spin,
    .pos_x = pos_x,
    .pos_y = pos_y,
    .pos_z = pos_z,
    .spacetime = spacetime,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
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
evalGRMaxwellInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct bz_monopole_fast_ctx *app = ctx;

  struct gkyl_gr_spacetime *spacetime = app->spacetime;

  double B0 = app->B0;

  double spatial_det;
  bool in_excision_region;
  spacetime->spatial_metric_det_func(spacetime, 0.0, x, y, 0.0, &spatial_det);
  spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

  double Dx = 0.0; // Total electric field (x-direction).
  double Dy = 0.0; // Total electric field (y-direction).
  double Dz = 0.0; // Total electric field (z-direction).

  // The state is sqrt(gamma) (D, B, phi, psi).
  double sqrt_det = sqrt(spatial_det);

  // In-plane monopole: sqrt(gamma) (B^x, B^y) = B0 (x, y) / (x^2 + y^2).
  double rho_sq = (x * x) + (y * y);
  double Bx = B0 * x / (rho_sq * sqrt_det); // Total magnetic field (x-direction).
  double By = B0 * y / (rho_sq * sqrt_det); // Total magnetic field (y-direction).
  double Bz = 0.0; // Total magnetic field (z-direction).

  // Set electric field.
  fout[0] = sqrt_det * Dx;
  fout[1] = sqrt_det * Dy;
  fout[2] = sqrt_det * Dz;
  // Set magnetic field.
  fout[3] = sqrt_det * Bx;
  fout[4] = sqrt_det * By;
  fout[5] = sqrt_det * Bz;
  // Set correction potentials.
  fout[6] = 0.0;
  fout[7] = 0.0;

  // Cells in the excision region start empty.
  if (in_excision_region) {
    for (int i = 0; i < 8; i++) {
      fout[i] = 0.0;
    }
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

  // Construct communicator for use in app (before any device object: on GPUs under MPI the
  // communicator selects this rank's device).
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  struct bz_monopole_fast_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Field.
  struct gkyl_wv_eqn *gr_maxwell_tetrad = gkyl_wv_gr_maxwell_inew(&(struct gkyl_wv_gr_maxwell_inp){
    .e_fact = ctx.e_fact,
    .b_fact = ctx.b_fact,
    .rp_type = GKYL_MAXWELL_FRAME_RP_ROE,
  });

  struct gkyl_moment_species field = {
    .name = "field",
    .equation = gr_maxwell_tetrad,

    .init = evalGRMaxwellInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 2,
    .lower = {-0.5 * ctx.Lx, -0.5 * ctx.Ly},
    .upper = {0.5 * ctx.Lx, 0.5 * ctx.Ly},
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
    .spacetime = {.metric = ctx.spacetime, .use_excision = true},

    .num_species = 1,
    .species = {field},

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
  gkyl_wv_eqn_release(gr_maxwell_tetrad);
  gkyl_gr_spacetime_release(ctx.spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// 2D Wald-type magnetosphere problem for a spinning neutron star, for the general relativistic Maxwell equations.
// Input parameters describe a uniform magnetic field surrounding a rotating neutron star.
// Based on the analytical solution for force-free electrodynamics presented in the article:
// R. M. Wald (1974), "Black hole in a uniform magnetic field",
// Physical Review D, Volume 10 (6): 1680.
// https://journals.aps.org/prd/abstract/10.1103/PhysRevD.10.1680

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
#include <gkyl_gr_neutronstar.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct wald_magnetosphere_spinning_ctx {
  // Physical constants (using normalized code units).
  double light_speed; // Speed of light.
  double e_fact; // Factor of speed of light for electric field correction.
  double b_fact; // Factor of speed of light for magnetic field correction.

  double B0; // Reference magnetic field strength.

  // Spacetime parameters (using geometric units).
  double mass; // Mass of the neutron star.
  double spin; // Spin of the neutron star.

  double pos_x; // Position of the neutron star (x-direction).
  double pos_y; // Position of the neutron star (y-direction).
  double pos_z; // Position of the neutron star (z-direction).

  // Derived spacetime parameters (using geometric units).
  double ang_mom; // Angular momentum of the neutron star
  double spin_dimensionless; // Dimensionless spin of the neutron star.

  double alpha; // Neutron star alpha parameter (mass quadrupole moment coefficient).
  double beta; // Neutron star beta parameter (spin octupole moment coefficient).
  double gamma; // Neutron star gamma parameter (mass hexadecapole moment coefficient).

  double mass_quadrupole; // Neutron star mass quadrupole.
  double spin_octupole; // Neutron star spin octupole.
  double mass_hexadecapole; // Neutron star mass hexadecapole;

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime;

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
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

struct wald_magnetosphere_spinning_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double light_speed = 1.0; // Speed of light.
  double e_fact = 0.0; // Factor of speed of light for electric field correction.
  double b_fact = 0.0; // Factor of speed of light for magnetic field correction.

  double B0 = 1.0; // Reference magnetic field strength.

  // Spacetime parameters (using geometric units).
  double mass = 0.5; // Mass of the neutron star.
  double spin = -0.2; // Spin of the neutron star.

  double pos_x = 0.0; // Position of the neutron star (x-direction).
  double pos_y = 0.0; // Position of the neutron star (y-direction).
  double pos_z = 0.0; // Position of the neutron star (z-direction).

  // Derived spacetime parameters.
  double ang_mom = spin * mass; // Angular momentum of the neutron star.
  double spin_dimensionless = ang_mom / (mass * mass); // Dimensionless spin of the neutron star.

  double alpha = 5.0; // Neutron star alpha parameter (mass quadrupole moment coefficient).
  double beta = pow(
    -0.36 + (1.48 * pow(sqrt(alpha), 0.65)),
    3.0
  ); // Neutron star beta parameter (spin octupole moment coefficient).
  double gamma = pow(
    -4.749 + (0.27613 * pow(sqrt(alpha), 1.5146)) + (5.5168 * pow(sqrt(alpha), 0.22229)),
    4.0
  ); // Neutron star gamma parameter (mass hexadecapole moment coefficient).

  double mass_quadrupole = -alpha * (spin_dimensionless * spin_dimensionless) *
                           (mass * mass * mass); // Neutron star mass quadrupole.
  double spin_octupole = -beta * (spin_dimensionless * spin_dimensionless * spin_dimensionless) *
                         (mass * mass * mass * mass); // Neutron star spin octupole.
  double mass_hexadecapole =
    gamma * (spin_dimensionless * spin_dimensionless * spin_dimensionless * spin_dimensionless) *
    (mass * mass * mass * mass * mass); // Neutron star mass hexadecapole.

  // Pointer to spacetime metric.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_neutronstar_new(
    false, mass, spin, mass_quadrupole, spin_octupole, mass_hexadecapole, pos_x, pos_y, pos_z
  );

  // Simulation parameters.
  int Nx = 16; // Cell count (x-direction).
  int Ny = 16; // Cell count (y-direction).
  double Lx = 10.0; // Domain size (x-direction).
  double Ly = 10.0; // Domain size (y-direction).
  double cfl_frac = 0.95; // CFL coefficient.

  enum gkyl_spacetime_gauge spacetime_gauge = GKYL_STATIC_GAUGE; // Spacetime gauge choice.
  int reinit_freq = 10; // Spacetime reinitialization frequency.

  double t_end = 50.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct wald_magnetosphere_spinning_ctx ctx = {
    .light_speed = light_speed,
    .e_fact = e_fact,
    .b_fact = b_fact,
    .B0 = B0,
    .mass = mass,
    .spin = spin,
    .pos_x = pos_x,
    .pos_y = pos_y,
    .pos_z = pos_z,
    .ang_mom = ang_mom,
    .spin_dimensionless = spin_dimensionless,
    .alpha = alpha,
    .beta = beta,
    .gamma = gamma,
    .mass_quadrupole = mass_quadrupole,
    .spin_octupole = spin_octupole,
    .mass_hexadecapole = mass_hexadecapole,
    .spacetime = spacetime,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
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
  double x = xn[0], y = xn[1];
  struct wald_magnetosphere_spinning_ctx *app = ctx;

  struct gkyl_gr_spacetime *spacetime = app->spacetime;

  double B0 = app->B0;

  double lapse;
  double *shift = gkyl_malloc(sizeof(double[3]));
  bool in_excision_region;

  double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; i++) {
    spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
  }

  spacetime->lapse_function_func(spacetime, 0.0, x, y, 0.0, &lapse);
  spacetime->shift_vector_func(spacetime, 0.0, x, y, 0.0, &shift);
  spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

  spacetime->spatial_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spatial_metric);

  double Dx = 0.0; // Total electric field (x-direction).
  double Dy = 0.0; // Total electric field (y-direction).
  double Dz = 0.0; // Total electric field (z-direction).

  double Bx = 0.125 * x * B0; // Total magnetic field (x-direction).
  double By = 0.0; // Total magnetic field (y-direction).
  double Bz = 0.0; // Total magnetic field (z-direction).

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
  fout[24] = y;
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

  struct wald_magnetosphere_spinning_ctx ctx =
    create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Field.
  struct gkyl_wv_eqn *gr_maxwell = gkyl_wv_gr_maxwell_new(
    ctx.light_speed, ctx.e_fact, ctx.b_fact, ctx.spacetime_gauge, ctx.reinit_freq, ctx.spacetime,
    app_args.use_gpu
  );

  struct gkyl_moment_species field = {
    .name = "field",
    .equation = gr_maxwell,

    .init = evalGRMaxwellInit,
    .force_low_order_flux = true, // Use Lax fluxes.
    .ctx = &ctx,

    .bcx = {GKYL_SPECIES_COPY, GKYL_SPECIES_COPY},
    .bcy = {GKYL_SPECIES_COPY, GKYL_SPECIES_COPY},
  };

  // Create global range.
  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 2,
    .lower = {-0.5 * ctx.Lx, -0.5 * ctx.Ly},
    .upper = {0.5 * ctx.Lx, 0.5 * ctx.Ly},
    .cells = {NX, NY},

    .cfl_frac = ctx.cfl_frac,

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
  gkyl_wv_eqn_release(gr_maxwell);
  gkyl_gr_spacetime_release(ctx.spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

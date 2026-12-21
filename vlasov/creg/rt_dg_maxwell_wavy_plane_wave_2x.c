// Traveling electromagnetic plane wave with the Maxwell solver on a mapped grid (2x). The unit box
// is mapped onto itself by the non-orthogonal sinusoidal map x = u + a sin(2 pi u) sin(2 pi v), y =
// v - a sin(2 pi u) sin(4 pi v), a = 0.05, periodic in both directions. The plane wave of
// rt_dg_maxwell_plane_wave_2x (two wavelengths per box length along the diagonal, in the Cartesian
// components) is advanced for five periods, after which it must coincide with its initial state.
// After five periods the field returns to its initial state to 1.6e-5 in the relative L2 norm (each
// cell weighted by the Jacobian of the map at its center), with the energy conserved to 7.0e-6. On
// the same cells, with one value per cell instead of eight, the finite-volume counterpart returns
// to its initial state to 2.4e-1.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct plane_wave_ctx {
  double pi; // Pi.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double E0; // Electric field amplitude (|E| = 1).

  double k_wave_x; // Wave number (x-direction, wavelengths per box length).
  double k_wave_y; // Wave number (y-direction, wavelengths per box length).
  double omega; // Wave frequency (c = 1).
  double t_period; // Wave period.

  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double map_amp; // Amplitude of the sinusoidal map.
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

struct plane_wave_ctx
create_ctx(void)
{
  double pi = M_PI; // Pi.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double E0 = 1.0 / sqrt(3.0); // Electric field amplitude (|E| = 1).

  double k_wave_x = 2.0; // Wave number (x-direction, wavelengths per box length).
  double k_wave_y = 2.0; // Wave number (y-direction, wavelengths per box length).
  double omega =
    2.0 * M_PI * sqrt(k_wave_x * k_wave_x + k_wave_y * k_wave_y); // Wave frequency (c = 1).
  double t_period = 2.0 * M_PI / omega; // Wave period.

  int Nx = 64; // Cell count (x-direction).
  int Ny = 64; // Cell count (y-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double Ly = 1.0; // Domain size (y-direction).
  double map_amp = 0.05; // Amplitude of the sinusoidal map.
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 5.0 * t_period; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct plane_wave_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .E0 = E0,
    .k_wave_x = k_wave_x,
    .k_wave_y = k_wave_y,
    .omega = omega,
    .t_period = t_period,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
    .map_amp = map_amp,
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

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct plane_wave_ctx *app = ctx;
  double x = xn[0];
  double y = xn[1];

  double phase = (2.0 * app->pi / app->Lx) * (app->k_wave_x * x) +
                 (2.0 * app->pi / app->Ly) * (app->k_wave_y * y);
  double amp = app->E0 * cos(phase); // Traveling plane wave, k along (1, 1, 0).

  double Ex = -1.0 * amp; // Electric field (x-direction).
  double Ey = 1.0 * amp; // Electric field (y-direction).
  double Ez = 1.0 * amp; // Electric field (z-direction).
  double Bx = 1.0 / sqrt(2.0) * amp; // Magnetic field (x-direction).
  double By = -1.0 / sqrt(2.0) * amp; // Magnetic field (y-direction).
  double Bz = 2.0 / sqrt(2.0) * amp; // Magnetic field (z-direction).

  // Set fields and correction potentials.
  fout[0] = Ex;
  fout[1] = Ey;
  fout[2] = Ez;
  fout[3] = Bx;
  fout[4] = By;
  fout[5] = Bz;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

// Non-orthogonal sinusoidal map of the box onto itself, periodic up to a translation over the
// box length in each direction.
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct plane_wave_ctx *app = ctx;
  double u = zc[0], v = zc[1], a = app->map_amp;
  double su = sin(2.0 * app->pi * u / app->Lx);
  xp[0] = u + a * su * sin(2.0 * app->pi * v / app->Ly);
  xp[1] = v - a * su * sin(4.0 * app->pi * v / app->Ly);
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

  struct plane_wave_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Field (Maxwell).
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Vlasov-Maxwell app.
  // Vlasov app (field only).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {0.0, 0.0},
    .upper = {ctx.Lx, ctx.Ly},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .mapc2p = mapc2p,
        .c2p_ctx = &ctx,
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
          },
      },

    .num_species = 0,

    .field = field,

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

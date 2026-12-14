// Traveling electromagnetic plane wave with the general-relativistic Maxwell solver in flat space
// (3x). A unit-amplitude plane wave with two wavelengths per box length along the diagonal is
// advanced for five periods on a periodic domain, after which it must coincide with its initial
// state. Flat-space Kerr-Schild geometry with M = 0 and a = 0, so D = E and the solution is that of
// the Maxwell solver; the GR solver carries hyperbolic divergence cleaning. Upwind flux of the
// Riemann problem in the locally flat frame of each face; variant of rt_dg_gr_maxwell_plane_wave_3x
// with the other Riemann solver. After five periods on the coarse 16-cube grid the field returns to
// its initial state to 4e-3 in the relative L2 norm, with the energy conserved to 6.5e-3.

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
  double k_wave_z; // Wave number (z-direction, wavelengths per box length).
  double omega; // Wave frequency (c = 1).
  double t_period; // Wave period.

  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  int Nz; // Cell count (z-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double Lz; // Domain size (z-direction).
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
  double k_wave_z = 2.0; // Wave number (z-direction, wavelengths per box length).
  double omega = 2.0 * M_PI *
                 sqrt(
                   k_wave_x * k_wave_x + k_wave_y * k_wave_y + k_wave_z * k_wave_z
                 ); // Wave frequency (c = 1).
  double t_period = 2.0 * M_PI / omega; // Wave period.

  int Nx = 16; // Cell count (x-direction).
  int Ny = 16; // Cell count (y-direction).
  int Nz = 16; // Cell count (z-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double Ly = 1.0; // Domain size (y-direction).
  double Lz = 1.0; // Domain size (z-direction).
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
    .k_wave_z = k_wave_z,
    .omega = omega,
    .t_period = t_period,
    .Nx = Nx,
    .Ny = Ny,
    .Nz = Nz,
    .Lx = Lx,
    .Ly = Ly,
    .Lz = Lz,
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
  double z = xn[2];

  double phase = (2.0 * app->pi / app->Lx) * (app->k_wave_x * x) +
                 (2.0 * app->pi / app->Ly) * (app->k_wave_y * y) +
                 (2.0 * app->pi / app->Lz) * (app->k_wave_z * z);
  double amp = 1.0 * cos(phase); // Traveling plane wave, k along (1, 1, 1).

  double Dx = -1.0 / sqrt(2.0) * amp; // Electric displacement (x-direction).
  double Dy = 1.0 / sqrt(2.0) * amp; // Electric displacement (y-direction).
  double Dz = 0.0 * amp; // Electric displacement (z-direction).
  double Bx = -1.0 / sqrt(6.0) * amp; // Magnetic field (x-direction).
  double By = -1.0 / sqrt(6.0) * amp; // Magnetic field (y-direction).
  double Bz = 2.0 / sqrt(6.0) * amp; // Magnetic field (z-direction).

  // Set fields and correction potentials.
  fout[0] = Dx;
  fout[1] = Dy;
  fout[2] = Dz;
  fout[3] = Bx;
  fout[4] = By;
  fout[5] = Bz;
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

  struct plane_wave_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

  // Geometry.
  struct gkyl_vlasov_geom geom = {
    .mass_bh = 0.0,
    .spin_bh = 0.0,
    .use_preset_geom = true,
    .triad_preset_geom_type = GKYL_TRIAD_FLAT,
  };

  // Field (GR Maxwell, D and B).
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .field_id = GKYL_FIELD_GR_D_B,
    .rp_type = GKYL_MAXWELL_FRAME_RP_ROE,
    .upwind_tau = 1.0,

    .elcErrorSpeedFactor = 1.0, // chi = c*elcErrorSpeedFactor = 1.
    .mgnErrorSpeedFactor = 1.0, // gamma = c*mgnErrorSpeedFactor = 1.
    .K_phi = 1.0, // Damping constant (electric field).
    .K_psi = 1.0, // Damping constant (magnetic field).
    .use_geom_sources = true, // Geometric source terms of the curvilinear geometry.

    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Vlasov-Maxwell app.
  // Vlasov app (field only).
  struct gkyl_vm app_inp = {

    .cdim = 3,
    .vdim = 0,
    .lower = {0.0, 0.0, 0.0},
    .upper = {ctx.Lx, ctx.Ly, ctx.Lz},
    .cells = {NX, NY, NZ},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
          },
      },

    .num_species = 0,

    .geom = geom,
    .field = field,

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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

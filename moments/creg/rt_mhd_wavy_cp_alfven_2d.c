// Circularly polarized Alfven wave of ideal MHD on a non-orthogonal mapped mesh, with the
// finite-volume solver: the wave of moments/creg/rt_mhd_cp_alfven_2d.c (wave vector at
// atan(2) from x, guide field 0.05, wave field 0.1 of it, wavelength 1; an exact nonlinear
// solution with uniform density and pressure) on the periodic box sqrt(5) x sqrt(5)/2 mapped
// onto itself by x = u + a L_x sin(2 pi u/L_x) sin(2 pi v/L_y), y = v - a L_y sin(2 pi u/L_x)
// sin(4 pi v/L_y) with a = 0.03 (the map of rt_euler_wavy_vortex, scaled to the box): 128 x 64
// cells, one period, Roe fluxes, GLM cleaning (c_h set each step, no damping), cfl_frac 0.7.
// The faces of the mesh are not aligned with the coordinates, so that every Riemann problem is
// solved in a rotated frame and the wave speeds are scaled by the face areas.
//
// Figures of merit (145 steps): after one period the exact solution is the initial condition.
// The L2 difference of the field of the cell averages from the initial one is 1.1e-02 of the norm
// of its wave part (the field less its mean over the cells), and the density stays uniform to
// 4.9e-03. On the Cartesian mesh (rt_mhd_cp_alfven_2d) the same two figures are 8.0e-03 and
// 1.0e-03. Lua twin: moments/luareg/rt_mhd_wavy_cp_alfven_2d.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_mhd.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct alfven_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double mu0; // Permeability of free space.

  double rho0; // Mass density.
  double p0; // Pressure.
  double B0; // Guide magnetic field (along the wave vector).
  double pert; // Amplitude of the wave field over the guide field.
  double wavelength; // Wavelength.
  double cos_alpha; // Cosine of the angle of the wave vector from the x-direction.
  double sin_alpha; // Sine of the angle of the wave vector from the x-direction.

  // Derived physical quantities (using normalized code units).
  double k; // Wave number.
  double omega; // Frequency.
  double u0; // Amplitude of the velocity.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double map_amp; // Amplitude of the sinusoidal map over the domain size.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct alfven_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double mu0 = 1.0; // Permeability of free space.

  double rho0 =
    1.0 + 1.0 / 1836.2; // Mass density (ions and electrons of the 5-moment counterpart).
  double p0 = 2.0 * 2.5e-5; // Pressure (ions and electrons of the 5-moment counterpart).
  double B0 = 0.05; // Guide magnetic field (along the wave vector).
  double pert = 0.1; // Amplitude of the wave field over the guide field.
  double wavelength = 1.0; // Wavelength.
  double cos_alpha =
    1.0 / sqrt(5.0); // Cosine of the angle of the wave vector from the x-direction.
  double sin_alpha = 2.0 / sqrt(5.0); // Sine of the angle of the wave vector from the x-direction.

  // Derived physical quantities (using normalized code units).
  double k = 2.0 * pi / wavelength; // Wave number.
  double omega = k * B0 / sqrt(mu0 * rho0); // Frequency (k times the Alfven speed).
  double u0 = -(omega / k) * pert; // Amplitude of the velocity.

  // Simulation parameters.
  int Nx = 128; // Cell count (x-direction).
  int Ny = 64; // Cell count (y-direction).
  double Lx = wavelength / cos_alpha; // Domain size (x-direction).
  double Ly = wavelength / sin_alpha; // Domain size (y-direction).
  double map_amp = 0.03; // Amplitude of the sinusoidal map over the domain size.
  double cfl_frac = 0.7; // CFL coefficient.

  double t_end = 1.0 * 2.0 * pi / omega; // Final simulation time (one period).
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct alfven_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .mu0 = mu0,
    .rho0 = rho0,
    .p0 = p0,
    .B0 = B0,
    .pert = pert,
    .wavelength = wavelength,
    .cos_alpha = cos_alpha,
    .sin_alpha = sin_alpha,
    .k = k,
    .omega = omega,
    .u0 = u0,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
    .map_amp = map_amp,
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

// Non-orthogonal sinusoidal map of the box onto itself.
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct alfven_ctx *app = ctx;
  double u = zc[0], v = zc[1], a = app->map_amp, pi = app->pi, Lx = app->Lx, Ly = app->Ly;
  double su = sin(2.0 * pi * u / Lx);
  xp[0] = u + a * Lx * su * sin(2.0 * pi * v / Ly);
  xp[1] = v - a * Ly * su * sin(4.0 * pi * v / Ly);
}

void
evalMHDInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct alfven_ctx *app = ctx;
  double cos_alpha = app->cos_alpha, sin_alpha = app->sin_alpha;

  // Phase of the wave; the wave field rotates in the plane of z and of the direction
  // (-sin(alpha), cos(alpha), 0) across the wave vector.
  double phase = app->k * (x * cos_alpha + y * sin_alpha);
  double cos_ph = cos(phase), sin_ph = sin(phase);

  // The velocity is along the wave field.
  double rho = app->rho0; // Fluid mass density.
  double ux = -app->u0 * cos_ph * sin_alpha; // Fluid velocity (x-direction).
  double uy = app->u0 * cos_ph * cos_alpha; // Fluid velocity (y-direction).
  double uz = app->u0 * sin_ph; // Fluid velocity (z-direction).
  double Bx =
    app->B0 * cos_alpha - app->pert * app->B0 * cos_ph * sin_alpha; // Magnetic field (x-direction).
  double By =
    app->B0 * sin_alpha + app->pert * app->B0 * cos_ph * cos_alpha; // Magnetic field (y-direction).
  double Bz = app->pert * app->B0 * sin_ph; // Magnetic field (z-direction).

  // Set fluid mass density.
  fout[0] = rho;
  // Set fluid momentum density.
  fout[1] = rho * ux;
  fout[2] = rho * uy;
  fout[3] = rho * uz;
  // Set fluid total energy density.
  fout[4] = app->p0 / (app->gas_gamma - 1.0) + 0.5 * rho * (ux * ux + uy * uy + uz * uz) +
            0.5 * (Bx * Bx + By * By + Bz * Bz) / app->mu0;
  // Set magnetic field.
  fout[5] = Bx;
  fout[6] = By;
  fout[7] = Bz;
  // Set correction potential.
  fout[8] = 0.0;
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

  struct alfven_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Fluid equations: Roe fluxes, GLM cleaning (c_h set each step, no damping).
  struct gkyl_wv_eqn *mhd = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
    .gas_gamma = ctx.gas_gamma,
    .mu0 = ctx.mu0,
    .rp_type = WV_MHD_RP_ROE,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_no_damping = true,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_moment_species fluid = {
    .name = "mhd",
    .equation = mhd,

    .init = evalMHDInit,
    .ctx = &ctx,
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 2,
    .lower = {0.0, 0.0},
    .upper = {ctx.Lx, ctx.Ly},
    .cells = {NX, NY},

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
    .cfl_frac = ctx.cfl_frac,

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
  gkyl_wv_eqn_release(mhd);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

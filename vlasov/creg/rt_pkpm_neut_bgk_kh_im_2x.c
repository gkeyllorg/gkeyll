// Kelvin-Helmholtz instability of a neutral gas with BGK collisions with the PKPM system of
// equations (2x, normalized parallel velocity w = v_par/xi). In a doubly periodic unit square a
// slab of density 2 moving at -0.5 along x (1/4 < y < 3/4) lies between streams of density 1
// moving at +0.5, at uniform pressure 1; the two shear layers have the smooth profile of McNally,
// Lyra & Passy (2012) with width 0.05, and a velocity 0.01 sin(2 pi x) along y seeds one
// wavelength. A static uniform magnetic field along x, the direction of the shear flow, sets the
// field direction b; the charge is zero, so the field only names the direction of the kinetic
// velocity, and the shear across b is carried by the first harmonic.
// The collision frequency puts the mean free path at 1/300 of a cell, the Euler limit of a gas with
// adiabatic index 5/3 with a small viscosity p/nu. The BGK relaxation takes one backward-Euler step
// in each SSP-RK3 stage (nu dt = 8).
// Figures of merit (16 x 16 x 8 cells):
// - The integral of rho u_y^2 grows at the rate 1.20 between t = 1 and 2 (half the logarithmic
//   slope); it is 1.3e-4, 1.6e-3 and 1.2e-2 at t = 1, 2 and 3.
// - Mass and energy are conserved to round-off (below 5e-13), the momentum along y stays zero to
//   round-off, and the density stays between 1.00 and 2.07.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct kh_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass; // Neutral mass.
  double charge; // Neutral charge.

  double rho_in; // Inner mass density (1/4 < y < 3/4).
  double u_in; // Inner x-velocity.
  double rho_out; // Outer mass density.
  double u_out; // Outer x-velocity.
  double p0; // Pressure.
  double width; // Width of the shear layers.
  double alpha; // Amplitude of the y-velocity perturbation.
  double nu; // Collision frequency.
  double B0; // Magnetic field along x (sets the field direction b, along the shear flow).

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Ny; // Cell count (configuration space: y-direction).
  int Nvx; // Cell count (velocity space: normalized parallel velocity w).
  double Lx; // Domain size (configuration space: x-direction).
  double Ly; // Domain size (configuration space: y-direction).
  double vx_max; // Domain boundary (velocity space: w = v_par/xi).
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

struct kh_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.

  double rho_in = 2.0; // Inner mass density (1/4 < y < 3/4).
  double u_in = -0.5; // Inner x-velocity.
  double rho_out = 1.0; // Outer mass density.
  double u_out = 0.5; // Outer x-velocity.
  double p0 = 1.0; // Pressure.
  double width = 0.05; // Width of the shear layers.
  double alpha = 0.01; // Amplitude of the y-velocity perturbation.
  double nu = 5.0e3; // Collision frequency.
  double B0 = 1.0; // Magnetic field along x (sets the field direction b, along the shear flow).

  // Simulation parameters.
  int Nx = 16; // Cell count (configuration space: x-direction).
  int Ny = 16; // Cell count (configuration space: y-direction).
  int Nvx = 8; // Cell count (velocity space: normalized parallel velocity w).
  double Lx = 1.0; // Domain size (configuration space: x-direction).
  double Ly = 1.0; // Domain size (configuration space: y-direction).
  double vx_max = 6.0; // Domain boundary (velocity space: w = v_par/xi).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 3.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct kh_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass = mass,
    .charge = charge,
    .rho_in = rho_in,
    .u_in = u_in,
    .rho_out = rho_out,
    .u_out = u_out,
    .p0 = p0,
    .width = width,
    .alpha = alpha,
    .nu = nu,
    .B0 = B0,
    .Nx = Nx,
    .Ny = Ny,
    .Nvx = Nvx,
    .Lx = Lx,
    .Ly = Ly,
    .vx_max = vx_max,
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
evalNeutDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct kh_ctx *app = ctx;
  double w = xn[2];

  double pi = app->pi;

  double F = exp(-0.5 * w * w) / sqrt(2.0 * pi); // Normalized Maxwellian in w = v_par/xi.

  // Set normalized neutral distribution functions [F, G] (G = (T_perp/T) F = F).
  fout[0] = F;
  fout[1] = F;

  // No first harmonic: the blocks [M0_perp (x, y, z), N_perp (x, y, z)] vanish.
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
evalNeutFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct kh_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double pi = app->pi;
  double rho_in = app->rho_in;
  double u_in = app->u_in;
  double rho_out = app->rho_out;
  double u_out = app->u_out;
  double p0 = app->p0;
  double width = app->width;
  double alpha = app->alpha;

  // Smooth shear layers at y = 1/4 and 3/4 (McNally, Lyra & Passy 2012).
  double rho_m = 0.5 * (rho_out - rho_in);
  double u_m = 0.5 * (u_out - u_in);
  double rho = 0.0;
  double vx = 0.0;
  if (y < 0.25) {
    rho = rho_out - rho_m * exp((y - 0.25) / width);
    vx = u_out - u_m * exp((y - 0.25) / width);
  } else if (y < 0.5) {
    rho = rho_in + rho_m * exp((0.25 - y) / width);
    vx = u_in + u_m * exp((0.25 - y) / width);
  } else if (y < 0.75) {
    rho = rho_in + rho_m * exp((y - 0.75) / width);
    vx = u_in + u_m * exp((y - 0.75) / width);
  } else {
    rho = rho_out - rho_m * exp((0.75 - y) / width);
    vx = u_out - u_m * exp((0.75 - y) / width);
  }
  double vy = alpha * sin(2.0 * pi * x); // Perturbation of the y-velocity (one wavelength in x).
  double E = 0.5 * rho * (vx * vx + vy * vy) + 1.5 * p0; // Total energy density.

  // Set neutral fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = rho * vx;
  fout[2] = rho * vy;
  fout[3] = 0.0;
  fout[4] = E;
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct kh_ctx *app = ctx;

  double nu = app->nu;

  // Set collision frequency.
  fout[0] = nu;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct kh_ctx *app = ctx;

  double B0 = app->B0;

  // Set electric field, magnetic field and correction potentials.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = B0;
  fout[4] = 0.0;
  fout[5] = 0.0;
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

  struct kh_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Neutrals.
  struct gkyl_vlasov_kinetic_species neut_kinetic = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalNeutDistInit, .ctx_func = &ctx},

    .collisions =
      {
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalNu,
        .self_nu_ctx = &ctx,
        .is_implicit = true,
      },
  };

  struct gkyl_vlasov_fluid_species neut_fluid = {.init = evalNeutFluidInit, .ctx = &ctx};

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .is_static = true,
  };

  // PKPM app.
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 1,
    .lower = {0.0, 0.0},
    .upper = {ctx.Lx, ctx.Ly},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
          },
      },

    .num_species = 1,
    .species = {{
      .name = "neut",
      .charge = ctx.charge,
      .mass = ctx.mass,
      .type = GKYL_SPECIES_PKPM,
      .kinetic = neut_kinetic,
      .fluid = neut_fluid,
    }},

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

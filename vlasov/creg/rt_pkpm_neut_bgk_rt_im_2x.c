// Rayleigh-Taylor instability of a neutral gas with BGK collisions with the PKPM system of
// equations (2x, normalized parallel velocity w = v_par/xi): a gas of density 2 above one of
// density 1 in a gravitational acceleration 0.1 along -y, in the box [0, 1/4] x [0, 1/2] with
// reflecting walls at the bottom and the top and periodic in x (the states and the gravity of
// moments/creg/rt_euler_rt.c). The interface is flat, on the cell faces at y = 1/4; the pressure
// is hydrostatic with 0.01 at the top wall; the perturbation is the velocity of the incompressible
// interface mode with one wavelength, u_y = 0.01 cos(k x) exp(-k |y - 1/4|), k = 8 pi. A static
// uniform magnetic field along y, the direction of gravity, sets the field direction b; the
// charge is zero, so the field only names the direction of the kinetic velocity. Gravity is an
// applied acceleration, which acts in the stages of the transport step of the staggered operator
// split, with the pressure gradient it balances (the implicit source step takes no body force).
// The collision frequency puts the mean free path at 1/140 of a cell at the bottom wall. The
// BGK relaxation takes one backward-Euler step in each SSP-RK3 stage (nu dt = 2 to 4).
// Linear theory for a sharp interface in an incompressible fluid: growth rate sqrt(A g k) = 0.915
// with the Atwood number A = 1/3.
// Figures of merit (12 x 24 x 8 cells): the integral of rho u_y^2 grows at the rate 0.78 between
// t = 1.5 and 2.3 (half the logarithmic slope), below the rate of the linear theory. At t = 3.5 the
// spike of heavy gas has fallen to y = 0.18 and the bubble risen to 0.31; the density stays between
// 0.86 and 2.22, and the solution is symmetric about the middle of the box in x to round-off (below
// 1e-13).
// Mass is conserved to round-off (below 5e-13).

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

struct rt_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass; // Neutral mass.
  double charge; // Neutral charge.

  double grav; // Gravitational acceleration (along -y).
  double rho_top; // Top mass density.
  double rho_bot; // Bottom mass density.
  double p_ref; // Pressure at the top wall.
  double pert_max; // Amplitude of the velocity perturbation.
  double nu; // Collision frequency.
  double B0; // Magnetic field along y (sets the field direction b, along gravity).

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

struct rt_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.

  double grav = 0.1; // Gravitational acceleration (along -y).
  double rho_top = 2.0; // Top mass density.
  double rho_bot = 1.0; // Bottom mass density.
  double p_ref = 0.01; // Pressure at the top wall.
  double pert_max = 0.01; // Amplitude of the velocity perturbation.
  double nu = 2.0e3; // Collision frequency.
  double B0 = 1.0; // Magnetic field along y (sets the field direction b, along gravity).

  // Simulation parameters.
  int Nx = 12; // Cell count (configuration space: x-direction).
  int Ny = 24; // Cell count (configuration space: y-direction).
  int Nvx = 8; // Cell count (velocity space: normalized parallel velocity w).
  double Lx = 0.25; // Domain size (configuration space: x-direction).
  double Ly = 0.5; // Domain size (configuration space: y-direction).
  double vx_max = 6.0; // Domain boundary (velocity space: w = v_par/xi).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 3.5; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct rt_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass = mass,
    .charge = charge,
    .grav = grav,
    .rho_top = rho_top,
    .rho_bot = rho_bot,
    .p_ref = p_ref,
    .pert_max = pert_max,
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
  struct rt_ctx *app = ctx;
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
  struct rt_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double pi = app->pi;
  double grav = app->grav;
  double rho_top = app->rho_top;
  double rho_bot = app->rho_bot;
  double p_ref = app->p_ref;
  double pert_max = app->pert_max;
  double Lx = app->Lx;
  double Ly = app->Ly;

  double kx = 2.0 * pi / Lx; // Wavenumber of the perturbation.
  double yloc = 0.5 * Ly; // Interface.

  double rho = 0.0;
  double pres = 0.0;
  if (y > yloc) {
    rho = rho_top; // Mass density (top).
    pres = p_ref + rho_top * grav * (Ly - y); // Hydrostatic pressure (top).
  } else {
    rho = rho_bot; // Mass density (bottom).
    pres = p_ref + rho_top * grav * (Ly - yloc) +
           rho_bot * grav * (yloc - y); // Hydrostatic pressure (bottom).
  }
  // Velocity of the incompressible interface mode.
  double decay = exp(-kx * fabs(y - yloc));
  double vx = (y > yloc ? 1.0 : -1.0) * pert_max * sin(kx * x) * decay;
  double vy = pert_max * cos(kx * x) * decay;
  double E = 0.5 * rho * (vx * vx + vy * vy) + 1.5 * pres; // Total energy density.

  // Set neutral fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = rho * vx;
  fout[2] = rho * vy;
  fout[3] = 0.0;
  fout[4] = E;
}

void
evalAppAccel(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct rt_ctx *app = ctx;

  double grav = app->grav;

  // Set applied acceleration.
  fout[0] = 0.0;
  fout[1] = -grav;
  fout[2] = 0.0;
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct rt_ctx *app = ctx;

  double nu = app->nu;

  // Set collision frequency.
  fout[0] = nu;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct rt_ctx *app = ctx;

  double B0 = app->B0;

  // Set electric field, magnetic field and correction potentials.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = B0;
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

  struct rt_ctx ctx = create_ctx(); // Context for initialization functions.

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

    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  struct gkyl_vlasov_fluid_species neut_fluid = {
    .init = evalNeutFluidInit,
    .ctx = &ctx,

    .app_accel = evalAppAccel,
    .app_accel_ctx = &ctx,

    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .is_static = true,

    .bcy = {.lower = {.type = GKYL_FIELD_COPY}, .upper = {.type = GKYL_FIELD_COPY}},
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
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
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

// Sod shock tube for a neutral gas with LBO collisions with the PKPM system of equations (1x,
// normalized parallel velocity w = v_par/xi) on a nonuniform velocity grid:
// rt_pkpm_neut_lbo_sodshock_1x with the velocity map of
// vlasov/creg/rt_vlasov_nonuniformv_neut_bgk_sodshock_1x1v.c.
// Density 1 and pressure 1 on the left, density 1/8 and pressure 1/10 on the right, at rest. The
// collision frequency puts the mean free path at about one cell, so the solution follows the Euler
// Sod solution of a gas with three degrees of freedom (PKPM carries the perpendicular temperature),
// adiabatic index 5/3, with the discontinuities smoothed over a few mean free paths. A static
// magnetic field along x sets the field direction.
// The quadratic velocity map w = vx_lin z + (vx_max - vx_lin) z |z| of the computational grid z in
// [-1, 1] clusters the cells at w = 0: the 16 cells are 0.34 wide at the origin and 1.66 wide at
// |w| = 8 (1 on the uniform grid). The map is continuous and linear in each cell, and the
// distributions are stored with its Jacobian. The LBO recovers across two cells of unequal width on
// the physical cells, and its diffusion rate, 9 nu vtsq (2/dw)^2 with the width dw of the narrowest
// cells, sets the time step here.
// Exact solution at t = 0.1: shock at x = 0.684, contact at 0.584, post-shock density 0.230,
// velocity 0.841.
// Figures of merit (128 x 16 cells), from the cell averages of frame 1: the shock and the contact,
// located where the density n crosses the midpoint of its exact jump, sit at 0.684 and 0.576; the
// mean over the cells in the middle half of the post-shock plateau (the plateau lies between the
// exact contact and shock) is 0.234 in density and 0.847 in velocity; the density L1 error (the
// mean over the cells of |n - n_exact|) is 0.014. rt_pkpm_neut_lbo_sodshock_1x, on the uniform grid
// with the same cell counts, gives the same figures by the same measures.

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

struct sodshock_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_neut; // Neutral mass.
  double charge_neut; // Neutral charge.

  double nl; // Left number density.
  double Tl; // Left temperature.
  double nr; // Right number density.
  double Tr; // Right temperature.
  double nu; // Collision frequency.
  double vt; // Thermal velocity (left).
  double B0; // Magnetic field along x (sets the field direction b).

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: normalized parallel velocity w).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: w = v_par/xi).
  double vx_lin; // Velocity map: slope at the origin.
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

struct sodshock_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_neut = 1.0; // Neutral mass.
  double charge_neut = 0.0; // Neutral charge.

  double nl = 1.0; // Left number density.
  double Tl = 1.0; // Left temperature.
  double nr = 0.125; // Right number density.
  double Tr = 0.8; // Right temperature.
  double nu = 100.0; // Collision frequency.
  double vt = sqrt(Tl / mass_neut); // Thermal velocity (left).
  double B0 = 1.0; // Magnetic field along x (sets the field direction b).

  // Simulation parameters.
  int Nx = 128; // Cell count (configuration space: x-direction).
  int Nvx = 16; // Cell count (velocity space: normalized parallel velocity w).
  double Lx = 1.0; // Domain size (configuration space: x-direction).
  double vx_max = 8.0; // Domain boundary (velocity space: w = v_par/xi).
  double vx_lin = 2.0; // Velocity map: slope at the origin.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 0.1; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sodshock_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_neut = mass_neut,
    .charge_neut = charge_neut,
    .nl = nl,
    .Tl = Tl,
    .nr = nr,
    .Tr = Tr,
    .nu = nu,
    .vt = vt,
    .B0 = B0,
    .Nx = Nx,
    .Nvx = Nvx,
    .Lx = Lx,
    .vx_max = vx_max,
    .vx_lin = vx_lin,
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
  struct sodshock_ctx *app = ctx;
  double w = xn[1];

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
  struct sodshock_ctx *app = ctx;
  double x = xn[0];

  double Lx = app->Lx;
  double nl = app->nl;
  double Tl = app->Tl;
  double nr = app->nr;
  double Tr = app->Tr;
  double mass_neut = app->mass_neut;

  double n = 0.0;
  double T = 0.0;
  if (x < 0.5 * Lx) {
    n = nl; // Left number density.
    T = Tl; // Left temperature.
  } else {
    n = nr; // Right number density.
    T = Tr; // Right temperature.
  }
  double rho = mass_neut * n; // Mass density.
  double E = 1.5 * n * T; // Total energy density (at rest).

  // Set neutral fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E;
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sodshock_ctx *app = ctx;

  double nu = app->nu;

  // Set collision frequency.
  fout[0] = nu;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sodshock_ctx *app = ctx;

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

void
mapc2p_vx(double t, const double *GKYL_RESTRICT wc, double *GKYL_RESTRICT wp, void *ctx)
{
  struct sodshock_ctx *app = ctx;
  double w_c = wc[0];

  double vx_max = app->vx_max;
  double vx_lin = app->vx_lin;

  // Quadratic velocity map: finest cells at the origin, stretching to the domain boundary.
  wp[0] = vx_lin * w_c + (vx_max - vx_lin) * w_c * fabs(w_c);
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

  struct sodshock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Neutrals.
  struct gkyl_vlasov_kinetic_species neut_kinetic = {
    .lower = {-1.0},
    .upper = {1.0},
    .cells = {NVX},
    .mapc2p_vel = {{.mapc2p_vel_func = mapc2p_vx, .mapc2p_vel_ctx = &ctx}},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalNeutDistInit, .ctx_func = &ctx},

    .collisions = {.collision_id = GKYL_LBO_COLLISIONS, .self_nu = evalNu, .self_nu_ctx = &ctx},

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  struct gkyl_vlasov_fluid_species neut_fluid = {
    .init = evalNeutFluidInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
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

    .bcx = {.lower = {.type = GKYL_FIELD_COPY}, .upper = {.type = GKYL_FIELD_COPY}},
  };

  // PKPM app.
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .num_species = 1,
    .species =
      {
        {
          .name = "neut",
          .charge = ctx.charge_neut,
          .mass = ctx.mass_neut,
          .type = GKYL_SPECIES_PKPM,
          .kinetic = neut_kinetic,
          .fluid = neut_fluid,
        },
      },

    .field = field,

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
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

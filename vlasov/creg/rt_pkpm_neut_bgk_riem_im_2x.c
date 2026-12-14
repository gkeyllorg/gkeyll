// Two-dimensional Riemann problem for a neutral gas with BGK collisions with the PKPM system of
// equations (2x, normalized parallel velocity w = v_par/xi): four constant states meeting at
// (0.5, 0.5) in the unit square (configuration 3 of Lax & Liu, as in
// moments/creg/rt_euler_riem_2d_hllc.c), with (density, x-velocity, y-velocity, pressure) =
// (1.5, 0, 0, 1.5) upper right, (0.5323, 1.206, 0, 0.3) upper left, (0.138, 1.206, 1.206, 0.029)
// lower left and (0.5323, 0, 1.206, 0.3) lower right. Four shocks meet and reflect into the lower
// left state. The states are symmetric about the diagonal x = y, and a static uniform magnetic
// field along that diagonal sets the field direction b, at 45 degrees to the grid; the charge is
// zero, so the field only names the direction of the kinetic velocity.
// The collision frequency puts the mean free path below 1/400 of a cell, the Euler limit of a gas
// with adiabatic index 5/3. The BGK relaxation takes one backward-Euler step in each SSP-RK3 stage
// (nu dt = 1.6).
// Figures of merit (24 x 24 x 8 cells) at t = 0.3: the largest cell average of the density is
// 1.578; the smallest cell averages of the density and the pressure are 0.1379 and 0.02897 (initial
// 0.138 and 0.029). The solution is symmetric about the diagonal to round-off (density below 2e-14,
// momentum below 5e-14), the momentum along z stays zero, and the first-harmonic blocks, driven by
// the flow gradients across b, reach 5e-3 of F.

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

struct riem_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass; // Neutral mass.
  double charge; // Neutral charge.

  double rho_ul; // Upper left mass density.
  double u_ul; // Upper left x-velocity.
  double v_ul; // Upper left y-velocity.
  double p_ul; // Upper left pressure.

  double rho_ur; // Upper right mass density.
  double u_ur; // Upper right x-velocity.
  double v_ur; // Upper right y-velocity.
  double p_ur; // Upper right pressure.

  double rho_ll; // Lower left mass density.
  double u_ll; // Lower left x-velocity.
  double v_ll; // Lower left y-velocity.
  double p_ll; // Lower left pressure.

  double rho_lr; // Lower right mass density.
  double u_lr; // Lower right x-velocity.
  double v_lr; // Lower right y-velocity.
  double p_lr; // Lower right pressure.

  double loc; // Corner of the four states (both x and y coordinates).
  double nu; // Collision frequency.
  double B0; // Magnetic field along each of x and y (sets the field direction b).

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

struct riem_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.

  double rho_ul = 0.5323; // Upper left mass density.
  double u_ul = 1.206; // Upper left x-velocity.
  double v_ul = 0.0; // Upper left y-velocity.
  double p_ul = 0.3; // Upper left pressure.

  double rho_ur = 1.5; // Upper right mass density.
  double u_ur = 0.0; // Upper right x-velocity.
  double v_ur = 0.0; // Upper right y-velocity.
  double p_ur = 1.5; // Upper right pressure.

  double rho_ll = 0.138; // Lower left mass density.
  double u_ll = 1.206; // Lower left x-velocity.
  double v_ll = 1.206; // Lower left y-velocity.
  double p_ll = 0.029; // Lower left pressure.

  double rho_lr = 0.5323; // Lower right mass density.
  double u_lr = 0.0; // Lower right x-velocity.
  double v_lr = 1.206; // Lower right y-velocity.
  double p_lr = 0.3; // Lower right pressure.

  double loc = 0.5; // Corner of the four states (both x and y coordinates).
  double nu = 1.0e4; // Collision frequency.
  double B0 = 1.0 / sqrt(2.0); // Magnetic field along each of x and y (sets the field direction b).

  // Simulation parameters.
  int Nx = 24; // Cell count (configuration space: x-direction).
  int Ny = 24; // Cell count (configuration space: y-direction).
  int Nvx = 8; // Cell count (velocity space: normalized parallel velocity w).
  double Lx = 1.0; // Domain size (configuration space: x-direction).
  double Ly = 1.0; // Domain size (configuration space: y-direction).
  double vx_max = 6.0; // Domain boundary (velocity space: w = v_par/xi).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 0.3; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct riem_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass = mass,
    .charge = charge,
    .rho_ul = rho_ul,
    .u_ul = u_ul,
    .v_ul = v_ul,
    .p_ul = p_ul,
    .rho_ur = rho_ur,
    .u_ur = u_ur,
    .v_ur = v_ur,
    .p_ur = p_ur,
    .rho_ll = rho_ll,
    .u_ll = u_ll,
    .v_ll = v_ll,
    .p_ll = p_ll,
    .rho_lr = rho_lr,
    .u_lr = u_lr,
    .v_lr = v_lr,
    .p_lr = p_lr,
    .loc = loc,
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
  struct riem_ctx *app = ctx;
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
  struct riem_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double loc = app->loc;

  double rho = 0.0;
  double vx = 0.0;
  double vy = 0.0;
  double pres = 0.0;

  if (y > loc) {
    if (x < loc) {
      rho = app->rho_ul; // Mass density (upper left).
      vx = app->u_ul; // x-velocity (upper left).
      vy = app->v_ul; // y-velocity (upper left).
      pres = app->p_ul; // Pressure (upper left).
    } else {
      rho = app->rho_ur; // Mass density (upper right).
      vx = app->u_ur; // x-velocity (upper right).
      vy = app->v_ur; // y-velocity (upper right).
      pres = app->p_ur; // Pressure (upper right).
    }
  } else {
    if (x < loc) {
      rho = app->rho_ll; // Mass density (lower left).
      vx = app->u_ll; // x-velocity (lower left).
      vy = app->v_ll; // y-velocity (lower left).
      pres = app->p_ll; // Pressure (lower left).
    } else {
      rho = app->rho_lr; // Mass density (lower right).
      vx = app->u_lr; // x-velocity (lower right).
      vy = app->v_lr; // y-velocity (lower right).
      pres = app->p_lr; // Pressure (lower right).
    }
  }
  double E = 0.5 * rho * (vx * vx + vy * vy) + 1.5 * pres; // Total energy density.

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
  struct riem_ctx *app = ctx;

  double nu = app->nu;

  // Set collision frequency.
  fout[0] = nu;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct riem_ctx *app = ctx;

  double B0 = app->B0;

  // Set electric field, magnetic field and correction potentials.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = B0;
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

  struct riem_ctx ctx = create_ctx(); // Context for initialization functions.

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

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  struct gkyl_vlasov_fluid_species neut_fluid = {
    .init = evalNeutFluidInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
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
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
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

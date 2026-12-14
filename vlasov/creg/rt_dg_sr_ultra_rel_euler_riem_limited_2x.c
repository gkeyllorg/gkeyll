// Two-dimensional Riemann problem for the special relativistic Euler equations of an
// ultra-relativistic gas, p = (gas_gamma - 1) e with gas_gamma = 4/3, with the DG solver (2x,
// polynomial order 1, characteristic slope limiter (limit_fluid) and vertex positivity limiter) and
// the HLLC flux, on [-1, 1]^2 with 128 x 128 cells to t = 0.8: rt_dg_sr_ultra_rel_euler_riem_2x
// with the slope limiter. The pressures and velocities are those of the problem of Del Zanna &
// Bucciantini (2002) (rt_dg_sr_euler_riem_2x) with e = 3 p. Quadrants (e, v_x, v_y): (8.288961e-3,
// 0, 0) for x, y > 0; (3, 0.99, 0) for x < 0 < y; (3, 0, 0) for x, y < 0; (3, 0, 0.99) for y < 0 <
// x. e is the rest-frame energy density.
// In the final frame (cell averages) e ranges from 8.29e-3, the smallest initial value, to 575
// (8.24e-3 to 549 without the limiter) and the largest Lorentz factor is 7.71 (8.16 without); on
// the diagonal at x = y = -0.2 the Lorentz factor is 3.61 (e = 1.31), against 6.33 without the
// limiter and 4.36 with the Lax flux (rt_dg_sr_ultra_rel_euler_riem_lax_2x). The mean difference of
// the cell averages of E from the unlimited run is 0.58% of the mean E, and from the Lax run 1.18%.
// The initial condition is symmetric about the diagonal; the cell averages of the final frame
// depart from that symmetry by 8.0e-6 in L1 of E, relative to the L1 norm of E (below 5e-11 without
// the limiter); the departure grows from round-off, and all of it lies in x, y > 0, 70% within 0.1
// of the diagonal.
// Reference: L. Del Zanna & N. Bucciantini (2002), Astron. Astrophys. 390, 1177.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct ultra_rel_riem_2d_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.

  double e_ul; // Rest-frame energy density (upper-left).
  double vx_ul; // Velocity (x-direction, upper-left).
  double vy_ul; // Velocity (y-direction, upper-left).

  double e_ur; // Rest-frame energy density (upper-right).
  double vx_ur; // Velocity (x-direction, upper-right).
  double vy_ur; // Velocity (y-direction, upper-right).

  double e_ll; // Rest-frame energy density (lower-left).
  double vx_ll; // Velocity (x-direction, lower-left).
  double vy_ll; // Velocity (y-direction, lower-left).

  double e_lr; // Rest-frame energy density (lower-right).
  double vx_lr; // Velocity (x-direction, lower-right).
  double vy_lr; // Velocity (y-direction, lower-right).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double x_lower; // Lower boundary (x-direction).
  double y_lower; // Lower boundary (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  int poly_order; // Polynomial order.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  struct gkyl_wv_eqn *equation; // Equation object (for the conserved state of the primitives).
};

struct ultra_rel_riem_2d_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.

  double e_ul = 3.0; // Rest-frame energy density (upper-left).
  double vx_ul = 0.99; // Velocity (x-direction, upper-left).
  double vy_ul = 0.0; // Velocity (y-direction, upper-left).

  double e_ur = 8.288961e-3; // Rest-frame energy density (upper-right).
  double vx_ur = 0.0; // Velocity (x-direction, upper-right).
  double vy_ur = 0.0; // Velocity (y-direction, upper-right).

  double e_ll = 3.0; // Rest-frame energy density (lower-left).
  double vx_ll = 0.0; // Velocity (x-direction, lower-left).
  double vy_ll = 0.0; // Velocity (y-direction, lower-left).

  double e_lr = 3.0; // Rest-frame energy density (lower-right).
  double vx_lr = 0.0; // Velocity (x-direction, lower-right).
  double vy_lr = 0.99; // Velocity (y-direction, lower-right).

  // Simulation parameters.
  int Nx = 128; // Cell count (x-direction).
  int Ny = 128; // Cell count (y-direction).
  double x_lower = -1.0; // Lower boundary (x-direction).
  double y_lower = -1.0; // Lower boundary (y-direction).
  double Lx = 2.0; // Domain size (x-direction).
  double Ly = 2.0; // Domain size (y-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.8; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct ultra_rel_riem_2d_ctx ctx = {
    .gas_gamma = gas_gamma,
    .e_ul = e_ul,
    .vx_ul = vx_ul,
    .vy_ul = vy_ul,
    .e_ur = e_ur,
    .vx_ur = vx_ur,
    .vy_ur = vy_ur,
    .e_ll = e_ll,
    .vx_ll = vx_ll,
    .vy_ll = vy_ll,
    .e_lr = e_lr,
    .vx_lr = vx_lr,
    .vy_lr = vy_lr,
    .Nx = Nx,
    .Ny = Ny,
    .x_lower = x_lower,
    .y_lower = y_lower,
    .Lx = Lx,
    .Ly = Ly,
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
evalSRUltraRelEulerInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  double x = xn[0], y = xn[1];
  struct ultra_rel_riem_2d_ctx *app = ctx;

  double e, vx, vy;
  if (y > 0.0) {
    if (x < 0.0) {
      e = app->e_ul;
      vx = app->vx_ul;
      vy = app->vy_ul;
    } else {
      e = app->e_ur;
      vx = app->vx_ur;
      vy = app->vy_ur;
    }
  } else {
    if (x < 0.0) {
      e = app->e_ll;
      vx = app->vx_ll;
      vy = app->vy_ll;
    } else {
      e = app->e_lr;
      vx = app->vx_lr;
      vy = app->vy_lr;
    }
  }

  // Set the conserved state [E, S_x, S_y, S_z] with the adiabatic index of the object.
  double vel[3] = {vx, vy, 0.0};
  gkyl_wv_sr_ultra_rel_euler_cons_vars(app->equation, e, vel, fout);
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

  struct ultra_rel_riem_2d_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  struct gkyl_wv_eqn *sr_ultra_rel_euler =
    gkyl_wv_sr_ultra_rel_euler_inew(&(struct gkyl_wv_sr_ultra_rel_euler_inp){
      .gas_gamma = ctx.gas_gamma,
      .rp_type = WV_SR_ULTRA_REL_EULER_RP_HLLC,
      .use_gpu = app_args.use_gpu,
    });
  ctx.equation = sr_ultra_rel_euler;

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = sr_ultra_rel_euler,
    .init = evalSRUltraRelEulerInit,
    .ctx = &ctx,
    .limit_fluid = true,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {ctx.x_lower, ctx.y_lower},
    .upper = {ctx.x_lower + ctx.Lx, ctx.y_lower + ctx.Ly},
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
    .species = {{.name = "sr_ultra_rel_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

    .skip_field = true,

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
  gkyl_wv_eqn_release(sr_ultra_rel_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

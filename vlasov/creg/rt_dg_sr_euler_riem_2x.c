// Two-dimensional relativistic Riemann problem (Del Zanna & Bucciantini 2002; section 4.7 of
// Mignone & Bodo 2005) with the DG SR Euler solver (2x, polynomial order 1, vertex positivity
// limiter only), an ideal gas, gas_gamma = 5/3, and the HLLC flux, on [-1, 1]^2 with 128 x 128
// cells to t = 0.8. Quadrants (rho, v_x, v_y, p): (5.477875e-3, 0, 0, 2.762987e-3) for x, y > 0;
// (0.1, 0.99, 0, 1) for x < 0 < y; (0.5, 0, 0, 1) for x, y < 0; (0.1, 0, 0.99, 1) for y < 0 < x.
// Rho is the rest-frame density. The lower-left quadrant is bounded by two tangential
// discontinuities and a jet emerges along the main diagonal. The DG twin of
// moments/creg/rt_sr_euler_riem_2d.c.
// In the final frame the Lorentz factor on the diagonal at x = y = -0.2 is 12.9 (rho = 0.0287, from
// the primitive-variable expansions), against 12.3 with rt_dg_sr_euler_riem_hll_2x and 12.3 with
// rt_dg_sr_euler_riem_lax_2x. The three fluxes give Lorentz factors there within 5% of each other,
// where the finite-volume twins (256 x 256 cells) give 14.9 (HLLC), 3.51 (HLL) and 2.99 (Lax). The
// largest Lorentz factor of the cell averages is 24.6; rho ranges from 5.43e-3 to 1.399. The
// solution is symmetric about the diagonal; the cell averages of the final frame depart from that
// by less than 5e-9 in L1 of rho.
// References: L. Del Zanna & N. Bucciantini (2002), Astron. Astrophys. 390, 1177; A. Mignone & G.
// Bodo (2005), Mon. Not. R. Astron. Soc. 364, 126.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct sr_riem_2d_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.

  double rho_ul; // Rest-frame mass density (upper-left).
  double p_ul; // Pressure (upper-left).
  double vx_ul; // Velocity (x-direction, upper-left).
  double vy_ul; // Velocity (y-direction, upper-left).

  double rho_ur; // Rest-frame mass density (upper-right).
  double p_ur; // Pressure (upper-right).
  double vx_ur; // Velocity (x-direction, upper-right).
  double vy_ur; // Velocity (y-direction, upper-right).

  double rho_ll; // Rest-frame mass density (lower-left).
  double p_ll; // Pressure (lower-left).
  double vx_ll; // Velocity (x-direction, lower-left).
  double vy_ll; // Velocity (y-direction, lower-left).

  double rho_lr; // Rest-frame mass density (lower-right).
  double p_lr; // Pressure (lower-right).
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

  struct gkyl_wv_eqn *sr_euler; // Equation object (for the conserved state of the primitives).
};

struct sr_riem_2d_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.

  double rho_ul = 0.1; // Rest-frame mass density (upper-left).
  double p_ul = 1.0; // Pressure (upper-left).
  double vx_ul = 0.99; // Velocity (x-direction, upper-left).
  double vy_ul = 0.0; // Velocity (y-direction, upper-left).

  double rho_ur = 5.477875e-3; // Rest-frame mass density (upper-right).
  double p_ur = 2.762987e-3; // Pressure (upper-right).
  double vx_ur = 0.0; // Velocity (x-direction, upper-right).
  double vy_ur = 0.0; // Velocity (y-direction, upper-right).

  double rho_ll = 0.5; // Rest-frame mass density (lower-left).
  double p_ll = 1.0; // Pressure (lower-left).
  double vx_ll = 0.0; // Velocity (x-direction, lower-left).
  double vy_ll = 0.0; // Velocity (y-direction, lower-left).

  double rho_lr = 0.1; // Rest-frame mass density (lower-right).
  double p_lr = 1.0; // Pressure (lower-right).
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

  struct sr_riem_2d_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rho_ul = rho_ul,
    .p_ul = p_ul,
    .vx_ul = vx_ul,
    .vy_ul = vy_ul,
    .rho_ur = rho_ur,
    .p_ur = p_ur,
    .vx_ur = vx_ur,
    .vy_ur = vy_ur,
    .rho_ll = rho_ll,
    .p_ll = p_ll,
    .vx_ll = vx_ll,
    .vy_ll = vy_ll,
    .rho_lr = rho_lr,
    .p_lr = p_lr,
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
evalSREulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct sr_riem_2d_ctx *app = ctx;

  double rho, p, vx, vy;
  if (y > 0.0) {
    if (x < 0.0) {
      rho = app->rho_ul;
      p = app->p_ul;
      vx = app->vx_ul;
      vy = app->vy_ul;
    } else {
      rho = app->rho_ur;
      p = app->p_ur;
      vx = app->vx_ur;
      vy = app->vy_ur;
    }
  } else {
    if (x < 0.0) {
      rho = app->rho_ll;
      p = app->p_ll;
      vx = app->vx_ll;
      vy = app->vy_ll;
    } else {
      rho = app->rho_lr;
      p = app->p_lr;
      vx = app->vx_lr;
      vy = app->vy_lr;
    }
  }

  double W = 1.0 / sqrt(1.0 - vx * vx - vy * vy); // Lorentz factor.
  double u[3] = {W * vx, W * vy, 0.0}; // Spatial four-velocity.

  // Set the conserved state [D, S_x, S_y, S_z, tau] with the equation of state of the object.
  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, p / rho, u, fout);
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

  struct sr_riem_2d_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  struct gkyl_wv_eqn *sr_euler = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });
  ctx.sr_euler = sr_euler;

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = sr_euler,
    .init = evalSREulerInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluids and field).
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
    .species = {{.name = "sr_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(sr_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// Shock heating (Wu & Tang 2015) for the special relativistic Euler equations with the
// finite-volume solver, an ideal gas, gas_gamma = 4/3, and the HLLC flux: a cold gas (rho = 1, p =
// 10^-4/3) moving at v_x = 1 - 10^-10 (W = 7.071 x 10^4) onto a reflecting wall at x = 1, t = 2.
// Exact: the reflected shock moves at -0.33333 and leaves the gas at rest with D = 2.828457 x 10^5.
// The finite-volume twin of vlasov/creg/rt_dg_sr_euler_shock_heating_1x.c. K. Wu & H. Tang (2015),
// "High-order accurate physical-constraints-preserving finite difference WENO schemes for special
// relativistic hydrodynamics", J. Comput. Phys. 298, 539.
//
// Figures of merit (200 cells, 445 steps): L1 differences of D, S_x and tau, over their mean
// magnitudes, against this test at 16 times the cells, averaged to the 100 cells of the DG twin:
// 1.3e-2, 1.4e-2 and 2.7e-3 (2.1e-3, 1.7e-2 and 1.5e-3 there); the largest D is 3.0 x 10^5. The
// inflow is admissible by a relative margin of 2 x 10^-14 only, and 1135 cells take the low-order
// flux over the run. Lua twin: moments/luareg/rt_sr_euler_shock_heating.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct sr_riem_ctx {
  // Physical constants (using normalized code units, c = 1).
  enum gkyl_wv_sr_euler_eos eos; // Equation of state.
  double gas_gamma; // Adiabatic index (ideal equation of state).
  int vdim; // Velocity dimensions of the gas (Synge equation of state).

  double rhol; // Left rest-frame mass density.
  double pl; // Left pressure.
  double vxl; // Left velocity (x-direction).
  double vyl; // Left velocity (y-direction).

  double rhor; // Right rest-frame mass density.
  double pr; // Right pressure.
  double vxr; // Right velocity (x-direction).
  double vyr; // Right velocity (y-direction).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  double x0; // Initial position of the discontinuity.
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

struct sr_riem_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  enum gkyl_wv_sr_euler_eos eos = WV_SR_EULER_EOS_IDEAL; // Equation of state.
  double gas_gamma = 4.0 / 3.0; // Adiabatic index (ideal equation of state).
  int vdim = 3; // Velocity dimensions of the gas (Synge equation of state).

  double rhol = 1.0; // Left rest-frame mass density.
  double pl = 1.0e-4 / 3.0; // Left pressure.
  double vxl = 1.0 - 1.0e-10; // Left velocity (x-direction).
  double vyl = 0.0; // Left velocity (y-direction).

  double rhor = 1.0; // Right rest-frame mass density.
  double pr = 1.0e-4 / 3.0; // Right pressure.
  double vxr = 1.0 - 1.0e-10; // Right velocity (x-direction).
  double vyr = 0.0; // Right velocity (y-direction).

  // Simulation parameters.
  int Nx = 200; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double x0 = 1.0; // Initial position of the discontinuity.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 2.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_riem_ctx ctx = {
    .eos = eos,
    .gas_gamma = gas_gamma,
    .vdim = vdim,
    .rhol = rhol,
    .pl = pl,
    .vxl = vxl,
    .vyl = vyl,
    .rhor = rhor,
    .pr = pr,
    .vxr = vxr,
    .vyr = vyr,
    .Nx = Nx,
    .Lx = Lx,
    .x0 = x0,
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

void
evalSREulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct sr_riem_ctx *app = ctx;

  double rho = app->rhor, p = app->pr, vx = app->vxr, vy = app->vyr;
  if (x < app->x0) {
    rho = app->rhol;
    p = app->pl;
    vx = app->vxl;
    vy = app->vyl;
  }

  double W = 1.0 / sqrt((1.0 - vx) * (1.0 + vx) - vy * vy); // Lorentz factor.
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

  struct sr_riem_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  struct gkyl_wv_eqn *sr_euler = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
    .eos = ctx.eos,
    .gas_gamma = ctx.gas_gamma,
    .vdim = ctx.vdim,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });
  ctx.sr_euler = sr_euler;

  struct gkyl_moment_species fluid = {
    .name = "sr_euler",
    .equation = sr_euler,
    .init = evalSREulerInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .num_species = 1,
    .species = {fluid},

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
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
  gkyl_wv_eqn_release(sr_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

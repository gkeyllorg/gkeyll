// Relativistic blast wave (problem 1 of Marti & Muller 1996, problem 3 of Mignone & Bodo 2005) with
// the DG special relativistic Euler solver on a mapped grid (1x), an ideal gas, the HLLC flux and
// the characteristic slope limiter: rt_dg_sr_euler_c2p_sodshock_1x.c with limit_fluid. The
// computational interval [-1, 1] is mapped onto [0, 1] by the affine map x = 0.5 xi + 0.5 (the
// Jacobian of the map is 0.5); gas_gamma = 5/3, rho = 10, p = 40/3 (left) and rho = 1,
// p = 2/3 x 10^-6 (right), at rest, with rho the rest-frame mass density, discontinuity at x = 0.5,
// copy boundaries, t = 0.4; the reference is the exact solution. The limiter acts on the state
// without the Jacobian and keeps the cell averages of the evolved state. Exact: a rarefaction, the
// contact at v* = 0.7140 and a shock at the speed 0.8284 (at x = 0.8314), with p* = 1.448 and rho =
// 2.639 (left of the contact) and 5.071 (right). Figures of merit (serendipity p1, 400 cells, 494
// steps): the cell averages of the primitive variables differ from the exact cell averages by
// 2.2e-2 (density), 2.6e-3 (velocity) and 1.3e-2 (pressure) on average (1.9e-2, 1.9e-3 and 1.1e-2
// without the limiter), and the L1 error of D is 0.49% (0.42%); the density cell averages stay
// within the initial range [1, 10] to round-off (below 1e-12), where without the limiter the
// largest is 10.05; the medians of the cell averages between the contact and the shock are rho =
// 5.063, p = 1.448 and v = 0.7140, and between the tail of the rarefaction and the contact rho =
// 2.638; the shock (rho = 3.035, the mean of the two sides) is at x = 0.8329; D and tau change by
// less than 3e-14 of their initial values. The exact solution is that of the SR Riemann problem for
// a general equation of state (J. A. Pons, J. M. Marti & E. Muller (2000), J. Fluid Mech. 422,
// 125).
//
// J. M. Marti & E. Muller (1996), "Extension of the piecewise parabolic method to one-dimensional
// relativistic hydrodynamics", J. Comput. Phys. 123, 1.
//
// A. Mignone & G. Bodo (2005), "An HLLC Riemann solver for relativistic flows - I. Hydrodynamics",
// Mon. Not. R. Astron. Soc. 364, 126.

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

struct sr_euler_c2p_sodshock_ctx {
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
  double Lx; // Domain size (x-direction, computational).
  double x0; // Initial position of the discontinuity (physical coordinate).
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

struct sr_euler_c2p_sodshock_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  enum gkyl_wv_sr_euler_eos eos = WV_SR_EULER_EOS_IDEAL; // Equation of state.
  double gas_gamma = 5.0 / 3.0; // Adiabatic index (ideal equation of state).
  int vdim = 3; // Velocity dimensions of the gas (Synge equation of state).

  double rhol = 10.0; // Left rest-frame mass density.
  double pl = 40.0 / 3.0; // Left pressure.
  double vxl = 0.0; // Left velocity (x-direction).
  double vyl = 0.0; // Left velocity (y-direction).

  double rhor = 1.0; // Right rest-frame mass density.
  double pr = 2.0e-6 / 3.0; // Right pressure.
  double vxr = 0.0; // Right velocity (x-direction).
  double vyr = 0.0; // Right velocity (y-direction).

  // Simulation parameters.
  int Nx = 400; // Cell count (x-direction).
  double Lx = 2.0; // Domain size (x-direction, computational).
  double x0 = 0.5; // Initial position of the discontinuity (physical coordinate).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.4; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_euler_c2p_sodshock_ctx ctx = {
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
  double x = xn[0];
  struct sr_euler_c2p_sodshock_ctx *app = ctx;

  double rho = app->rhor, p = app->pr, vx = app->vxr, vy = app->vyr;
  if (x < app->x0) {
    rho = app->rhol;
    p = app->pl;
    vx = app->vxl;
    vy = app->vyl;
  }

  double W = 1.0 / sqrt(1.0 - vx * vx - vy * vy); // Lorentz factor.
  double u[3] = {W * vx, W * vy, 0.0}; // Spatial four-velocity.

  // Set the conserved state [D, S_x, S_y, S_z, tau] with the equation of state of the object.
  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, p / rho, u, fout);
}

// Affine map of the computational interval [-1, 1] onto the physical interval [0, 1].
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  double x = zc[0];

  xp[0] = (0.5 * x) + 0.5;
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

  struct sr_euler_c2p_sodshock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  struct gkyl_wv_eqn *sr_euler = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
    .eos = ctx.eos,
    .gas_gamma = ctx.gas_gamma,
    .vdim = ctx.vdim,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });
  ctx.sr_euler = sr_euler;

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = sr_euler,
    .init = evalSREulerInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .limit_fluid = true,
  };

  // Vlasov app (fluid, no field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {-0.5 * ctx.Lx},
    .upper = {0.5 * ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .mapc2p = mapc2p,
        .c2p_ctx = &ctx,
        .topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}},
      },

    .num_species = 1,
    .species = {{.name = "sr_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

    .skip_field = true,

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
  gkyl_wv_eqn_release(sr_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

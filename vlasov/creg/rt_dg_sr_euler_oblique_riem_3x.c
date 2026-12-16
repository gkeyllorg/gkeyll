// Relativistic blast waves in layers oblique to the grid with the DG SR Euler solver (3x), an ideal
// gas with gas_gamma = 5/3, the HLLC flux and the characteristic slope limiter. The unit cube is
// periodic; with s = x + y + z, the gas at rest has rho = 10 and p = 40/3 where the fractional part
// of s is below 1/2, and rho = 1 and p = 2/3 x 10^-6 elsewhere, the states of
// rt_dg_sr_euler_sodshock_1x (problem 1 of J. M. Marti & E. Muller (1996), "Extension of the
// piecewise parabolic method to one-dimensional relativistic hydrodynamics", J. Comput. Phys. 123,
// 1). Rho is the rest-frame density. Every interface is that Riemann problem along (1, 1, 1): a
// rarefaction (-0.716 to 0.167), the contact at v* = 0.7140 and a shock at 0.8284, with p* = 1.448.
// The shocks from the two sides of a thin layer meet after the time 0.174 (derived: the width 1 /
// (2 sqrt(3)) over twice the shock speed); t_end = 0.1.
//
// Figures of merit (serendipity p1, 48 x 48 x 48 cells, 38 steps): the cell averages differ from
// the averages of the exact solution over the cells by 6.3% (D), 9.1% (momentum along (1, 1, 1))
// and 3.8% (tau), L1, relative to the L1 norm of each; those of the cells with the same i + j + k,
// which the exact solution makes equal, agree to round-off (below 1e-12 of the largest), and D and
// tau are conserved to round-off (below 1e-13 of their initial values). The exact solution is that
// of the SR Riemann problem for a general equation of state (J. A. Pons, J. M. Marti & E. Muller
// (2000), J. Fluid Mech. 422, 125).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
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

struct sr_euler_oblique_riem_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.

  double rhol; // Left rest-frame mass density.
  double pl; // Left pressure.

  double rhor; // Right rest-frame mass density.
  double pr; // Right pressure.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  int Nz; // Cell count (z-direction).
  double L; // Domain size (every direction).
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

struct sr_euler_oblique_riem_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.

  double rhol = 10.0; // Left rest-frame mass density.
  double pl = 40.0 / 3.0; // Left pressure.

  double rhor = 1.0; // Right rest-frame mass density.
  double pr = 2.0 / 3.0 * 1.0e-6; // Right pressure.

  // Simulation parameters.
  int Nx = 48; // Cell count (x-direction).
  int Ny = 48; // Cell count (y-direction).
  int Nz = 48; // Cell count (z-direction).
  double L = 1.0; // Domain size (every direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.1; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_euler_oblique_riem_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rhol = rhol,
    .pl = pl,
    .rhor = rhor,
    .pr = pr,
    .Nx = Nx,
    .Ny = Ny,
    .Nz = Nz,
    .L = L,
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
evalInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sr_euler_oblique_riem_ctx *app = ctx;
  double s = (xn[0] + xn[1] + xn[2]) / app->L;

  // Two states at rest in alternating layers normal to (1, 1, 1).
  bool is_left = s - floor(s) < 0.5;
  double rho = is_left ? app->rhol : app->rhor;
  double p = is_left ? app->pl : app->pr;

  // Set the conserved state [D, S_x, S_y, S_z, tau] with the equation of state of the object.
  double u[3] = {0.0, 0.0, 0.0};
  gkyl_wv_sr_euler_cons_vars(app->equation, rho, p / rho, u, fout);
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

  struct sr_euler_oblique_riem_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_eqn *sr_euler = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });
  ctx.equation = sr_euler;

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = sr_euler,
    .init = evalInit,
    .ctx = &ctx,
    .limit_fluid = true,
  };

  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 3,
    .vdim = 0,
    .lower = {0.0, 0.0, 0.0},
    .upper = {ctx.L, ctx.L, ctx.L},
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

    .num_species = 1,
    .species = {{.name = "sr_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

    .skip_field = true,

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
  gkyl_wv_eqn_release(sr_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

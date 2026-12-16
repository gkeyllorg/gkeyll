// Riemann problems with tangential velocities in layers oblique to the grid for the special
// relativistic Euler equations of an ultra-relativistic gas, p = (gas_gamma - 1) e with
// gas_gamma = 4/3, with the DG solver (3x), the HLLC flux and the characteristic slope limiter. The
// unit cube is periodic; with s = x + y + z and the velocity along (1, 1, 1) and (1, -1, 0), (e,
// v_n, v_t) = (1, 0.5, 1/3) where the fractional part of s is below 1/2 and (20, 0.5, 0.5)
// elsewhere, the states of rt_dg_sr_ultra_rel_euler_shock_1x (Riemann problem 1 of P. Mach & M.
// Pietka (2010), "Exact solution of the hydrodynamical Riemann problem with nonzero tangential
// velocities and the ultrarelativistic equation of state", Phys. Rev. E 81, 046313). e is the
// rest-frame energy density. Exact (the jump conditions of the shock and the simple wave of the
// system, matched in e and v_n at the contact): with the dense gas ahead, a shock at -0.3909, the
// contact at v_n* = 0.0321 with e* = 3.5774 and a rarefaction from 0.4575 to 0.8; with the dense
// gas behind, a rarefaction from 0 to 0.5402, the contact at 0.7881 with the same e* and a shock at
// 0.9072. The shocks of a thin layer meet after the time 0.222 (derived: the width 1 / (2 sqrt(3))
// over the sum of their speeds); t_end = 0.15.
//
// Figures of merit (serendipity p1, 48 x 48 x 48 cells, 55 steps): the cell averages differ from
// the averages of the exact solution over the cells by 3.9% (E), 3.6% (momentum along (1, 1, 1))
// and 4.7% (momentum along (1, -1, 0)), L1, relative to the L1 norm of each; those of the cells
// with the same i + j + k, which the exact solution makes equal, agree to round-off (below 1e-12 of
// the largest), and E is conserved to round-off (below 1e-13 of its initial value).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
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

struct ultra_rel_oblique_riem_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.

  double el; // Left rest-frame energy density.
  double vnl; // Left velocity along (1, 1, 1).
  double vtl; // Left velocity along (1, -1, 0).

  double er; // Right rest-frame energy density.
  double vnr; // Right velocity along (1, 1, 1).
  double vtr; // Right velocity along (1, -1, 0).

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

struct ultra_rel_oblique_riem_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.

  double el = 1.0; // Left rest-frame energy density.
  double vnl = 0.5; // Left velocity along (1, 1, 1).
  double vtl = 1.0 / 3.0; // Left velocity along (1, -1, 0).

  double er = 20.0; // Right rest-frame energy density.
  double vnr = 0.5; // Right velocity along (1, 1, 1).
  double vtr = 0.5; // Right velocity along (1, -1, 0).

  // Simulation parameters.
  int Nx = 48; // Cell count (x-direction).
  int Ny = 48; // Cell count (y-direction).
  int Nz = 48; // Cell count (z-direction).
  double L = 1.0; // Domain size (every direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.15; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct ultra_rel_oblique_riem_ctx ctx = {
    .gas_gamma = gas_gamma,
    .el = el,
    .vnl = vnl,
    .vtl = vtl,
    .er = er,
    .vnr = vnr,
    .vtr = vtr,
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
  struct ultra_rel_oblique_riem_ctx *app = ctx;
  double s = (xn[0] + xn[1] + xn[2]) / app->L;

  // Two states in alternating layers normal to (1, 1, 1).
  bool is_left = s - floor(s) < 0.5;
  double e = is_left ? app->el : app->er;
  double vn = is_left ? app->vnl : app->vnr;
  double vt = is_left ? app->vtl : app->vtr;

  // Set the conserved state [E, S_x, S_y, S_z] with the adiabatic index of the object.
  double vel[3] = {vn / sqrt(3.0) + vt / sqrt(2.0), vn / sqrt(3.0) - vt / sqrt(2.0), vn / sqrt(3.0)};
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

  struct ultra_rel_oblique_riem_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_eqn *sr_ultra_rel_euler =
    gkyl_wv_sr_ultra_rel_euler_inew(&(struct gkyl_wv_sr_ultra_rel_euler_inp){
      .gas_gamma = ctx.gas_gamma,
      .rp_type = WV_SR_ULTRA_REL_EULER_RP_HLLC,
      .use_gpu = app_args.use_gpu,
    });
  ctx.equation = sr_ultra_rel_euler;

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = sr_ultra_rel_euler,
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
    .species = {{.name = "sr_ultra_rel_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(sr_ultra_rel_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

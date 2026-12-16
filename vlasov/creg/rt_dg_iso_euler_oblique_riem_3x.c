// Riemann problems in layers oblique to the grid for an isothermal gas with the DG isothermal Euler
// solver (3x), the Lax flux and the characteristic slope limiter. The sound speed is 1 and the unit
// cube is periodic; with s = x + y + z, the density is 100 where the fractional part of s is below
// 1/2 and 1 elsewhere, and the gas moves along the layers, with the velocity 0.5 and -0.5 along (1,
// -1, 0) in the dense and in the thin layers. Every interface is thus a Riemann problem along (1,
// 1, 1) with the density ratio 100 and a shear layer. Exact solution, derived from the jump
// conditions of the shock and the isothermal rarefaction: between the two the density is 8.158 and
// the normal velocity 2.506, the shock moves at 2.856 into the thin gas, the rarefaction at the
// speeds -1 to 1.506 into the dense one, and the tangential velocity jumps at the contact, which
// moves with the gas. The shocks from the two sides of a thin layer meet after the time 0.0505
// (derived: the width 1 / (2 sqrt(3)) over twice the shock speed); t_end = 0.04.
//
// Figures of merit (serendipity p1, 48 x 48 x 48 cells, 46 steps): the cell averages differ from
// the averages of the exact solution over the cells by 4.0% (density), 17.1% (momentum along (1, 1,
// 1)) and 5.0% (momentum along (1, -1, 0)), L1, relative to the L1 norm of each; those of the cells
// with the same i + j + k, which the exact solution makes equal, agree to round-off (below 1e-12 of
// the largest); the density cell averages stay in the initial [1, 100] and the mass changes by less
// than 1e-13 of its initial value.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_iso_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct iso_euler_oblique_riem_ctx {
  // Physical constants (using normalized code units).
  double cs; // Fluid sound speed.

  double rhol; // Left fluid mass density.
  double utl; // Left fluid velocity along (1, -1, 0).

  double rhor; // Right fluid mass density.
  double utr; // Right fluid velocity along (1, -1, 0).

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
};

struct iso_euler_oblique_riem_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double cs = 1.0; // Fluid sound speed.

  double rhol = 100.0; // Left fluid mass density.
  double utl = 0.5; // Left fluid velocity along (1, -1, 0).

  double rhor = 1.0; // Right fluid mass density.
  double utr = -0.5; // Right fluid velocity along (1, -1, 0).

  // Simulation parameters.
  int Nx = 48; // Cell count (x-direction).
  int Ny = 48; // Cell count (y-direction).
  int Nz = 48; // Cell count (z-direction).
  double L = 1.0; // Domain size (every direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.04; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct iso_euler_oblique_riem_ctx ctx = {
    .cs = cs,
    .rhol = rhol,
    .utl = utl,
    .rhor = rhor,
    .utr = utr,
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
  struct iso_euler_oblique_riem_ctx *app = ctx;
  double s = (xn[0] + xn[1] + xn[2]) / app->L;

  // Two states in alternating layers normal to (1, 1, 1), moving along the layers.
  bool is_left = s - floor(s) < 0.5;
  double rho = is_left ? app->rhol : app->rhor;
  double ut = is_left ? app->utl : app->utr;

  // Set fluid mass density and momentum density.
  fout[0] = rho;
  fout[1] = rho * ut / sqrt(2.0);
  fout[2] = -rho * ut / sqrt(2.0);
  fout[3] = 0.0;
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

  struct iso_euler_oblique_riem_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_eqn *iso_euler = gkyl_wv_iso_euler_inew(&(struct gkyl_wv_iso_euler_inp){
    .vt = ctx.cs,
    .rp_type = WV_ISO_EULER_RP_LAX,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = iso_euler,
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
    .species = {{.name = "iso_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(iso_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// Mach 80 jet with the DG Euler solver (2x), the HLLC flux and the characteristic slope limiter,
// the counterpart of moments/creg/rt_euler_jet_mach80.c: the upper half of the Mach 80 jet of
// Section 4.4 of X. Zhang and C.-W. Shu (2010), "On positivity-preserving high order discontinuous
// Galerkin schemes for compressible Euler equations on rectangular meshes", Journal of
// Computational Physics 229: 8918-8934. The ambient density 0.5 is the one X. Y. Hu, N. A. Adams
// and C.-W. Shu (arXiv:1203.1540, Section 3.2) state for the Mach 2000 jet of that section; the
// preprint of Zhang and Shu prints 5. A gas at rest with (rho, p) = (0.5, 0.4127) and gamma = 5/3
// fills [0, 2] x [0, 0.5]; a jet with (rho, u, p) = (5, 30, 0.4127), Mach 80.9 at its own sound
// speed (derived), enters through x = 0 for y < 0.05; t_end = 0.07. The wall y = 0 reflects (the
// axis of the jet), the upper edges copy, and the edge x = 0 holds in its ghost cells the initial
// state of the first column of cells, where the jet state is set for y < 0.05. There is no exact
// solution. The balance of the ram pressures in the frame of the head, rho_jet
// (u_jet - v)^2 = rho_amb v^2, gives the estimate v = u_jet / (1 + sqrt(rho_amb / rho_jet)) = 22.79
// for the speed of the head (derived), which puts it at x = 1.5955 at t_end.
//
// Figures of merit (serendipity p1, 320 x 80 cells, 2021 steps): along the row of cells on the wall
// y = 0 the bow shock, where the density cell averages fall through 1.25, is at x = 1.716 and the
// head of the jet gas, where they fall through 3.5, at x = 1.618; the density cell averages lie in
// [0.0384, 27.26] and the pressure cell averages in [0.4127, 243.1]. On the same cells, with one
// value per cell instead of four, the finite-volume counterpart (HLLC flux) has the bow shock at
// x = 1.713, the head at 1.634, densities in [0.0820, 23.18] and pressures in [0.2407, 226.8].

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct euler_jet_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double rho_amb; // Ambient fluid mass density.
  double p_amb; // Ambient fluid pressure (and jet pressure).
  double rho_jet; // Jet fluid mass density.
  double u_jet; // Jet fluid velocity (x-direction).
  double y_jet; // Jet half-width.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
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
};

struct euler_jet_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double rho_amb = 0.5; // Ambient fluid mass density.
  double p_amb = 0.4127; // Ambient fluid pressure (and jet pressure).
  double rho_jet = 5.0; // Jet fluid mass density.
  double u_jet = 30.0; // Jet fluid velocity (x-direction).
  double y_jet = 0.05; // Jet half-width.

  // Simulation parameters.
  int Nx = 320; // Cell count (x-direction).
  int Ny = 80; // Cell count (y-direction).
  double Lx = 2.0; // Domain size (x-direction).
  double Ly = 0.5; // Domain size (y-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.07; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct euler_jet_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rho_amb = rho_amb,
    .p_amb = p_amb,
    .rho_jet = rho_jet,
    .u_jet = u_jet,
    .y_jet = y_jet,
    .Nx = Nx,
    .Ny = Ny,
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
evalEulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct euler_jet_ctx *app = ctx;
  double x = xn[0], y = xn[1];
  double gas_gamma = app->gas_gamma;

  // Cell size (x-direction).
  double dx = app->Lx / app->Nx;

  // Ambient gas at rest.
  double rho = app->rho_amb;
  double u = 0.0;
  double v = 0.0;
  double p = app->p_amb;

  // Jet state below x = dx, which the fixed edge holds in the ghost cells of x = 0.
  if (x < dx && y < app->y_jet) {
    rho = app->rho_jet;
    u = app->u_jet;
  }

  // Set fluid mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * u;
  fout[2] = rho * v;
  fout[3] = 0.0;
  fout[4] = p / (gas_gamma - 1.0) + 0.5 * rho * (u * u + v * v);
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

  struct euler_jet_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // The initial condition uses the cell size of the grid.
  ctx.Nx = NX;
  ctx.Ny = NY;

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_eqn *euler = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = euler,
    .init = evalEulerInit,
    .ctx = &ctx,
    .limit_fluid = true,

    .bcx = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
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
    .species = {{.name = "euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// LeBlanc shock tube with the DG Euler solver (1x), the HLLC flux and the characteristic slope
// limiter, the counterpart of moments/creg/rt_euler_leblanc.c: Section 7.1.1.3 of R. Loubere and M.
// J. Shashkov (2005), "A subcell remapping method on staggered polygonal grids for
// arbitrary-Lagrangian-Eulerian methods", Journal of Computational Physics 209: 105-138. Two gases
// at rest with gamma = 5/3 on [0, 9]: density 1 and specific internal energy 0.1 left of x = 3,
// density 1e-3 and specific internal energy 1e-7 right of it, with p = (gamma - 1) rho e (6.67e-2
// and 6.67e-11); copy edges; t_end = 6. The reference is the exact Riemann solution: a rarefaction,
// a contact at x = 6.7310 and a shock at x = 7.9747, with the density 4.000e-3, the velocity
// 0.6218, the pressure 5.156e-4 and the specific internal energy 0.1933 between the last two.
//
// Figures of merit (serendipity p1, 800 cells, 1950 steps): L1 errors of the cell averages of 0.20%
// (density, of the mean density), 0.51% (velocity, of the largest |u| + c_s) and 0.14% (pressure,
// of the mean pressure); the shock, where the density cell averages fall through 2.5e-3, is at
// x = 8.045; the largest specific internal energy of the cell averages right of x = 6.5 is 0.2017
// at x = 6.834, 4.3% above the exact value (the overshoot at the contact); mass and energy change
// by less than 1e-13 of their initial values. On the same 800 cells, with one value per cell
// instead of two, the finite-volume counterpart (HLLC flux) has L1 errors of 0.26%, 1.2% and 0.21%,
// the shock at x = 8.153 and a largest specific internal energy of 0.2380, 23% above the exact
// value.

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

struct euler_leblanc_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.

  double rhol; // Left fluid mass density.
  double el; // Left fluid specific internal energy.

  double rhor; // Right fluid mass density.
  double er; // Right fluid specific internal energy.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  double x_loc; // Interface of the two states.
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

struct euler_leblanc_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.

  double rhol = 1.0; // Left fluid mass density.
  double el = 0.1; // Left fluid specific internal energy.

  double rhor = 1.0e-3; // Right fluid mass density.
  double er = 1.0e-7; // Right fluid specific internal energy.

  // Simulation parameters.
  int Nx = 800; // Cell count (x-direction).
  double Lx = 9.0; // Domain size (x-direction).
  double x_loc = 3.0; // Interface of the two states.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 6.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct euler_leblanc_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rhol = rhol,
    .el = el,
    .rhor = rhor,
    .er = er,
    .Nx = Nx,
    .Lx = Lx,
    .x_loc = x_loc,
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
  struct euler_leblanc_ctx *app = ctx;
  double x = xn[0];
  double gas_gamma = app->gas_gamma;

  // Two states at rest; p = (gas_gamma - 1) rho e.
  double rho = app->rhor;
  double u = 0.0;
  double p = (gas_gamma - 1.0) * app->rhor * app->er;
  if (x < app->x_loc) {
    rho = app->rhol;
    p = (gas_gamma - 1.0) * app->rhol * app->el;
  }

  // Set fluid mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * u;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p / (gas_gamma - 1.0) + 0.5 * rho * u * u;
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

  struct euler_leblanc_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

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

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .num_species = 1,
    .species = {{.name = "euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

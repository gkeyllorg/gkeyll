// Quadrant Riemann problem with the DG Euler solver (2x) and the HLLC flux, the counterpart of
// moments/creg/rt_euler_riem_2d_hllc.c: Section 4.3, case 3 of R. Liska and B. Wendroff (2003),
// "Comparison of Several Difference Schemes on 1D and 2D Test Problems for the Euler Equations",
// SIAM J. Sci. Comput. 25 (3): 995-1017, with gamma = 1.4, the four states meeting at (0.8, 0.8) on
// the unit square, copy boundaries and t_end = 0.8 (the paper runs to 0.3). Figures of merit
// (serendipity p1, 100 x 100 cells, 1241 steps): the largest density is 1.761. The density cell
// averages keep the mirror symmetry of the problem about the diagonal x = y to round-off (below
// 5e-13). The mass in the box grows from 0.3187 to 0.8946 through the copy boundaries. On 200 x 200
// cells, one value per cell and as many values as here, the finite-volume counterpart (HLLC flux)
// reaches the largest density 1.764 and departs from the diagonal symmetry by up to 0.18 in its
// density cell averages.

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

struct euler_riem_2x_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.

  double rho_ul; // Upper-left fluid mass density.
  double u_ul; // Upper-left fluid x-velocity.
  double v_ul; // Upper-left fluid y-velocity.
  double p_ul; // Upper-left fluid pressure.

  double rho_ur; // Upper-right fluid mass density.
  double u_ur; // Upper-right fluid x-velocity.
  double v_ur; // Upper-right fluid y-velocity.
  double p_ur; // Upper-right fluid pressure.

  double rho_ll; // Lower-left fluid mass density.
  double u_ll; // Lower-left fluid x-velocity.
  double v_ll; // Lower-left fluid y-velocity.
  double p_ll; // Lower-left fluid pressure.

  double rho_lr; // Lower-right fluid mass density.
  double u_lr; // Lower-right fluid x-velocity.
  double v_lr; // Lower-right fluid y-velocity.
  double p_lr; // Lower-right fluid pressure.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double loc; // Fluid boundaries (both x and y coordinates).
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

struct euler_riem_2x_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.

  double rho_ul = 0.5323; // Upper-left fluid mass density.
  double u_ul = 1.206; // Upper-left fluid x-velocity.
  double v_ul = 0.0; // Upper-left fluid y-velocity.
  double p_ul = 0.3; // Upper-left fluid pressure.

  double rho_ur = 1.5; // Upper-right fluid mass density.
  double u_ur = 0.0; // Upper-right fluid x-velocity.
  double v_ur = 0.0; // Upper-right fluid y-velocity.
  double p_ur = 1.5; // Upper-right fluid pressure.

  double rho_ll = 0.138; // Lower-left fluid mass density.
  double u_ll = 1.206; // Lower-left fluid x-velocity.
  double v_ll = 1.206; // Lower-left fluid y-velocity.
  double p_ll = 0.029; // Lower-left fluid pressure.

  double rho_lr = 0.5323; // Lower-right fluid mass density.
  double u_lr = 0.0; // Lower-right fluid x-velocity.
  double v_lr = 1.206; // Lower-right fluid y-velocity.
  double p_lr = 0.3; // Lower-right fluid pressure.

  // Simulation parameters.
  int Nx = 100; // Cell count (x-direction).
  int Ny = 100; // Cell count (y-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double Ly = 1.0; // Domain size (y-direction).
  double loc = 0.8; // Fluid boundaries (both x and y coordinates).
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

  struct euler_riem_2x_ctx ctx = {
    .gas_gamma = gas_gamma,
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
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
    .loc = loc,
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
  struct euler_riem_2x_ctx *app = ctx;
  double x = xn[0], y = xn[1];
  double gas_gamma = app->gas_gamma;
  double loc = app->loc;

  double rho = 0.0;
  double u = 0.0;
  double v = 0.0;
  double p = 0.0;

  if (y > loc) {
    if (x < loc) {
      rho = app->rho_ul; // Fluid mass density (upper-left).
      u = app->u_ul; // Fluid x-velocity (upper-left).
      v = app->v_ul; // Fluid y-velocity (upper-left).
      p = app->p_ul; // Fluid pressure (upper-left).
    } else {
      rho = app->rho_ur; // Fluid mass density (upper-right).
      u = app->u_ur; // Fluid x-velocity (upper-right).
      v = app->v_ur; // Fluid y-velocity (upper-right).
      p = app->p_ur; // Fluid pressure (upper-right).
    }
  } else {
    if (x < loc) {
      rho = app->rho_ll; // Fluid mass density (lower-left).
      u = app->u_ll; // Fluid x-velocity (lower-left).
      v = app->v_ll; // Fluid y-velocity (lower-left).
      p = app->p_ll; // Fluid pressure (lower-left).
    } else {
      rho = app->rho_lr; // Fluid mass density (lower-right).
      u = app->u_lr; // Fluid x-velocity (lower-right).
      v = app->v_lr; // Fluid y-velocity (lower-right).
      p = app->p_lr; // Fluid pressure (lower-right).
    }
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

  struct euler_riem_2x_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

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

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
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

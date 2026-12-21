// Brio & Wu (1988) shock tube with the DG MHD solver (1x, polynomial order 1, characteristic slope
// limiter and positivity limiter), gas_gamma = 2, B_x = 0.75, the HLLD flux (Miyoshi & Kusano 2005)
// and the GLM correction with c_h set each step: rho = 1, p = 1, B_y = 1 (left) and rho = 0.125,
// p = 0.1, B_y = -1 (right), at rest, discontinuity at x = 0.5, t = 0.1. The DG twin of
// moments/creg/rt_mhd_brio_wu.c.
//
// Figures of merit (serendipity p1, 400 cells, 603 steps): L1 errors of the cell averages, over the
// mean magnitude, against rt_mhd_brio_wu.c at 10000 cells averaged to 400: rho 4.0e-3, u_x 1.9e-2,
// u_y 1.5e-2, p 3.6e-3, B_y 3.1e-3 (rt_mhd_brio_wu.c at 400 cells: 4.7e-3, 2.1e-2, 1.9e-2, 4.4e-3,
// 3.7e-3). The density peak of the compound wave is 0.787 at x = 0.471 and the largest u_x 0.638.
// The mass and the energy change by less than 3e-14 of their initial values, B_x stays 0.75 and
// psi 0, and the momenta change by the boundary fluxes, (0.9, -1.5) times t.
// M. Brio & C. C. Wu (1988), "An upwind differencing scheme for the equations of ideal
// magnetohydrodynamics", J. Comput. Phys. 75, 400.
// T. Miyoshi & K. Kusano (2005), "A multi-state HLL approximate Riemann solver for ideal
// magnetohydrodynamics", J. Comput. Phys. 208, 315.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_mhd.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct brio_wu_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double mu0; // Permeability of free space.

  double rhol; // Left fluid mass density.
  double pl; // Left fluid pressure.
  double Byl; // Left magnetic field (y-direction).

  double rhor; // Right fluid mass density.
  double pr; // Right fluid pressure.
  double Byr; // Right magnetic field (y-direction).

  double Bx; // Magnetic field (x-direction).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  double x0; // Initial position of the discontinuity.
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

struct brio_wu_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 2.0; // Adiabatic index.
  double mu0 = 1.0; // Permeability of free space.

  double rhol = 1.0; // Left fluid mass density.
  double pl = 1.0; // Left fluid pressure.
  double Byl = 1.0; // Left magnetic field (y-direction).

  double rhor = 0.125; // Right fluid mass density.
  double pr = 0.1; // Right fluid pressure.
  double Byr = -1.0; // Right magnetic field (y-direction).

  double Bx = 0.75; // Magnetic field (x-direction).

  // Simulation parameters.
  int Nx = 400; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double x0 = 0.5; // Initial position of the discontinuity.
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

  struct brio_wu_ctx ctx = {
    .gas_gamma = gas_gamma,
    .mu0 = mu0,
    .rhol = rhol,
    .pl = pl,
    .Byl = Byl,
    .rhor = rhor,
    .pr = pr,
    .Byr = Byr,
    .Bx = Bx,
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
evalMHDInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct brio_wu_ctx *app = ctx;

  double rho = app->rhor, p = app->pr, By = app->Byr;
  if (x < app->x0) {
    rho = app->rhol;
    p = app->pl;
    By = app->Byl;
  }

  // [rho, rho u, E, B, psi] at rest, with psi = 0.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p / (app->gas_gamma - 1.0) + 0.5 * (app->Bx * app->Bx + By * By) / app->mu0;
  fout[5] = app->Bx;
  fout[6] = By;
  fout[7] = 0.0;
  fout[8] = 0.0;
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

  struct brio_wu_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations: GLM with c_h set each step (glm_ch = 0).
  struct gkyl_wv_eqn *mhd = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
    .gas_gamma = ctx.gas_gamma,
    .mu0 = ctx.mu0,
    .rp_type = WV_MHD_RP_HLLD,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = mhd,
    .limit_fluid = true,
    .init = evalMHDInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluid only).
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
    .species = {{.name = "mhd", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(mhd);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

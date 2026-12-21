// Ideal-MHD limit of the generalized Brio-Wu Riemann problem of the 5-moment equations
// (vlasov/creg/rt_dg_5m_riem_mhd_limit_1x.c, q_i / m_i -> infinity): the states of M. Brio and C.
// C. Wu (1988), J. Comput. Phys. 75, 400, with gas_gamma = 5/3 in the units of the 5-moment problem
// and the total mass density and pressure of its two species, rho = 1 + m_e / m_i, p = 1e-4, B =
// (0.75, 0, 1) 1e-2 (left) and rho = 0.125 (1 + m_e / m_i), p = 1e-5, B = (0.75, 0, -1) 1e-2
// (right), at rest, the jump at x = 0.5 (mu_0 = 1, m_i / m_e = 1836.2). DG MHD solver of the Vlasov
// app (1x, serendipity p1, characteristic slope limiter and positivity limiter), HLLD fluxes, GLM
// correction with c_h set each step, [0, 1] with 1000 cells and copy edges, to t = 10 (0.1 in the
// units of Brio and Wu), cfl_frac 0.9.
//
// Figures of merit (1410 steps), from the cell averages: the density lies between 0.1159 and
// 1.0005, u_x between -0.00274 and 0.00685, the smallest u_z is -0.01610 and the smallest pressure
// 8.804e-06. L1 differences from the finite-volume counterpart moments/creg/rt_mhd_riem.c (4000
// cells, averaged onto these cells), over its L1 norms: density 1.5e-3, pressure 1.3e-3, B_z
// 1.2e-3, u_x 6.8e-3 and u_z 5.9e-3. Lua twin: vlasov/luareg/rt_dg_mhd_riem_1x_ser_p1.lua.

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

struct riem_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double mu0; // Permeability of free space.

  double rhol; // Left fluid mass density.
  double pl; // Left fluid pressure.
  double Bzl; // Left magnetic field (z-direction).

  double rhor; // Right fluid mass density.
  double pr; // Right fluid pressure.
  double Bzr; // Right magnetic field (z-direction).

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

struct riem_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double mu0 = 1.0; // Permeability of free space.

  double rhol = 1.0 * (1.0 + 1.0 / 1836.2); // Left fluid mass density (ions and electrons).
  double pl = 1.0e-4; // Left fluid pressure (ions and electrons).
  double Bzl = 1.0e-2; // Left magnetic field (z-direction).

  double rhor = 0.125 * (1.0 + 1.0 / 1836.2); // Right fluid mass density (ions and electrons).
  double pr = 1.0e-5; // Right fluid pressure (ions and electrons).
  double Bzr = -1.0e-2; // Right magnetic field (z-direction).

  double Bx = 0.75e-2; // Magnetic field (x-direction).

  // Simulation parameters.
  int Nx = 1000; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double x0 = 0.5; // Initial position of the discontinuity.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 10.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct riem_ctx ctx = {
    .gas_gamma = gas_gamma,
    .mu0 = mu0,
    .rhol = rhol,
    .pl = pl,
    .Bzl = Bzl,
    .rhor = rhor,
    .pr = pr,
    .Bzr = Bzr,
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
  struct riem_ctx *app = ctx;

  double rho = app->rhor, p = app->pr, Bz = app->Bzr;
  if (x < app->x0) {
    rho = app->rhol;
    p = app->pl;
    Bz = app->Bzl;
  }

  // [rho, rho u, E, B, psi] at rest, with psi = 0.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p / (app->gas_gamma - 1.0) + 0.5 * (app->Bx * app->Bx + Bz * Bz) / app->mu0;
  fout[5] = app->Bx;
  fout[6] = 0.0;
  fout[7] = Bz;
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

  struct riem_ctx ctx = create_ctx(); // Context for initialization functions.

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

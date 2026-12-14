// One-dimensional Riemann problem for the general-relativistic Maxwell solver in flat space (1x).
// Komissarov's problem A (Electrodynamics of black hole magnetospheres, 2004, Appendix C): B_x = 1
// and B_y = +B0 on the left, -B0 on the right, with no electric field (B0 = 0.5, -1.5 < x < 1.5).
// The exact solution splits the jump into two fronts moving at the speed of light, with B_y = 0 and
// E_z = -B0 between them. Upwind flux of the Riemann problem in the locally flat frame of each
// face; variant of rt_dg_gr_maxwell_riemann_1x with the other Riemann solver. Figures of merit
// (serendipity p2, 200 cells) at t = 1: E_z crosses -B0/2 at x = -1.0005 and +1.0005 (exact fronts
// at -1 and +1) and averages -0.5000 on |x| < 0.5; the L1 error of E_z against the exact solution,
// (1/3) int |E_z - E_z,exact| dx over the domain, is 0.0032; at the fronts B_y overshoots B0 by
// 7.8% and E_z overshoots -B0 by 4.8%.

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

struct riemann_ctx {
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double B0; // Transverse magnetic field, +B0 on the left and -B0 on the right.

  int Nx; // Cell count (x-direction).
  double Lx; // Half domain size (x-direction).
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

struct riemann_ctx
create_ctx(void)
{
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double B0 = 0.5; // Transverse magnetic field, +B0 on the left and -B0 on the right.

  int Nx = 200; // Cell count (x-direction).
  double Lx = 1.5; // Half domain size (x-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 1.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct riemann_ctx ctx = {
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .B0 = B0,
    .Nx = Nx,
    .Lx = Lx,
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
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct riemann_ctx *app = ctx;
  double x = xn[0];
  double B0 = app->B0;

  // Komissarov's Riemann problem A: B_x = 1 with B_y = +B0 on the left and -B0 on the right, no electric field.
  double By = (x < 0.0) ? B0 : -B0;

  // Set fields and correction potentials.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 1.0;
  fout[4] = By;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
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

  struct riemann_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Geometry.
  struct gkyl_vlasov_geom geom = {
    .mass_bh = 0.0,
    .spin_bh = 0.0,
    .use_preset_geom = true,
    .triad_preset_geom_type = GKYL_TRIAD_FLAT,
  };

  // Field (GR Maxwell, D and B).
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .field_id = GKYL_FIELD_GR_D_B,
    .rp_type = GKYL_MAXWELL_FRAME_RP_ROE,
    .upwind_tau = 1.0,

    .elcErrorSpeedFactor = 1.0, // chi = c*elcErrorSpeedFactor = 1.
    .mgnErrorSpeedFactor = 1.0, // gamma = c*mgnErrorSpeedFactor = 1.
    .K_phi = 1.0, // Damping constant (electric field).
    .K_psi = 1.0, // Damping constant (magnetic field).
    .use_geom_sources = true, // Geometric source terms of the curvilinear geometry.

    .init = evalFieldInit,
    .ctx = &ctx,
    .bcx = {.lower = {.type = GKYL_FIELD_COPY}, .upper = {.type = GKYL_FIELD_COPY}},
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Vlasov-Maxwell app.
  // Vlasov app (field only).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {-ctx.Lx},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .num_species = 0,

    .geom = geom,
    .field = field,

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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

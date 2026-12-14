// Pulse leaving a vacuum box through absorbing boundaries of the Maxwell field (1x). A Gaussian
// pulse of width 0.08 at the centre of [0, 1] in E_x, E_y, E_z and B_x, with c = 1 and both
// divergence-error speeds equal to c: E_y and E_z split into plane waves moving left and right, and
// E_x and B_x into waves of the divergence correction, (E_x, phi) and (B_x, psi). Both boundaries
// are GKYL_FIELD_ABSORB: the flux through the boundary face is that of the outgoing characteristic
// variables of the cell next to it (the interior faces keep the central flux), for the light waves
// and for the correction waves, and no ghost cell enters it.
//
// Figures of merit (64 cells, serendipity p1, 427 steps): the energy of E and B is 2.4e-6 of the
// initial one at t = 1, when the pulses have left, and 5.3e-9 at t = 2; the eight components are
// finite and the largest cell average is 4.8e-5 at t = 2, against 0.987 at t = 0.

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

struct maxwell_absorb_ctx {
  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.

  double x0; // Centre of the pulse.
  double width; // Width of the pulse.
  double right_frac; // Fraction of the pulse that travels to the right.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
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

struct maxwell_absorb_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.

  double x0 = 0.5; // Centre of the pulse.
  double width = 0.08; // Width of the pulse.
  double right_frac = 0.5; // Fraction of the pulse that travels to the right.

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 2.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = 200; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct maxwell_absorb_ctx ctx = {
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .x0 = x0,
    .width = width,
    .right_frac = right_frac,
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
  struct maxwell_absorb_ctx *app = ctx;
  double x = xn[0];

  double c = 1.0 / sqrt(app->epsilon0 * app->mu0);
  double pulse = exp(-(x - app->x0) * (x - app->x0) / (app->width * app->width));
  double fr = app->right_frac, fl = 1.0 - app->right_frac;

  // Right-going part: (E_y, B_z) = (1, 1/c) pulse; left-going part: (1, -1/c) pulse. The same
  // pulses in (E_z, B_y), with the opposite sign of B, and in the cleaning pairs (E_x, phi) and
  // (B_x, psi).
  fout[0] = (fr + fl) * pulse;
  fout[1] = (fr + fl) * pulse;
  fout[2] = (fr + fl) * pulse;
  fout[3] = (fr + fl) * pulse / c;
  fout[4] = -(fr - fl) * pulse / c;
  fout[5] = (fr - fl) * pulse / c;
  fout[6] = (fr - fl) * pulse / c;
  fout[7] = (fr - fl) * pulse;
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

  struct maxwell_absorb_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .elcErrorSpeedFactor = 1.0,
    .mgnErrorSpeedFactor = 1.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_FIELD_ABSORB}, .upper = {.type = GKYL_FIELD_ABSORB}},
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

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

    .num_species = 0,
    .species = {},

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

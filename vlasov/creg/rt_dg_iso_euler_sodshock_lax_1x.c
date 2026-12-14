// Sod-type shock tube with the DG isothermal Euler solver (1x), the counterpart of
// moments/creg/rt_iso_euler_sodshock_lax.c. The states (rho, u) = (3, 0.5) and (1, 0) with the
// sound speed 1 meet at x = 0.75 (Section 2.6.2 of A. Hakim's 2006 thesis, High Resolution Wave
// Propagation Schemes for Two-Fluid Plasma Simulations, with a left velocity of 0.5), producing a
// left rarefaction and a right shock; the reference is the exact Riemann solution of the isothermal
// Euler equations (star density 2.2012 and velocity 0.8096, shock speed 1.4836). The numerical flux
// is the Lax solver of the isothermal wave equation object (rp_type).
//
// Figures of merit at t = 0.1 (serendipity p1, 512 cells, 332 steps): L1 errors of the cell
// averages of 0.0010 in density and 0.00086 in momentum; shock at x = 0.8983 (exact 0.8984); star-
// state density 2.2012 and velocity 0.8096, both exact to four digits; the cell averages of the
// density stay within [0.985, 3.007]. With the Roe flux (rt_dg_iso_euler_sodshock_1x) the errors
// are 0.00079 and 0.00078. On the same 512 cells, with one value per cell instead of two, the
// finite-volume counterpart, which uses Lax fluxes only (force_low_order_flux), has 0.0097 and
// 0.0051.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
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

struct iso_sodshock_ctx {
  double cs; // Fluid sound speed.
  double rhol; // Left fluid mass density.
  double ul; // Left fluid velocity.
  double rhor; // Right fluid mass density.
  double ur; // Right fluid velocity.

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

struct iso_sodshock_ctx
create_ctx(void)
{
  double cs = 1.0; // Fluid sound speed.
  double rhol = 3.0; // Left fluid mass density.
  double ul = 0.5; // Left fluid velocity.
  double rhor = 1.0; // Right fluid mass density.
  double ur = 0.0; // Right fluid velocity.

  int Nx = 512; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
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

  struct iso_sodshock_ctx ctx = {
    .cs = cs,
    .rhol = rhol,
    .ul = ul,
    .rhor = rhor,
    .ur = ur,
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
evalIsoEulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct iso_sodshock_ctx *app = ctx;
  double x = xn[0];
  // Left and right states separated at x = 0.75.
  double rho = (x < 0.75) ? app->rhol : app->rhor;
  double u = (x < 0.75) ? app->ul : app->ur;

  // Set fluid mass density and momentum density.
  fout[0] = rho;
  fout[1] = rho * u;
  fout[2] = 0.0;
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

  struct iso_sodshock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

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
    .init = evalIsoEulerInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov-Maxwell app.
  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {0.25},
    .upper = {0.25 + ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .num_species = 1,
    .species = {{.name = "iso_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(iso_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

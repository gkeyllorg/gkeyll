// Sod-type shock tube with the DG ten-moment solver (1x), the counterpart of
// moments/creg/rt_10m_sodshock.c. The states (rho, u, p) = (3, 0, 3) and (1, 0, 1), with an
// isotropic pressure tensor, meet at x = 0.75 (Section 2.6.2 of A. Hakim's 2006 thesis, High
// Resolution Wave Propagation Schemes for Two-Fluid Plasma Simulations). Without relaxation (k0 =
// 0) the pressure along x evolves as that of a gas with gamma = 3, and the transverse components
// are advected and compressed with the flow (P_yy / rho, P_zz / rho constant along paths): a left
// rarefaction, a contact and a right shock.
//
// The fluid uses the Roe flux of the Riemann solver (rp_type) with the vertex positivity limiter
// (no slope limiter).
//
// Figures of merit at t = 0.1 (256 cells, serendipity p1, 212 steps): against the exact solution
// (that of gamma = 3 for (rho, u, p_xx), p* = 1.6493, u* = 0.3132, shock speed 2.0733), L1 errors
// of 4.2e-3 in density, 1.0e-3 in velocity and 3.1e-3 in p_xx; P_yy = P_zz = rho to round-off
// (4e-15). The finite-volume counterpart (as many values, 512 cells) has 3.2e-3, 4.7e-4 and
// 1.6e-3, and 3.2e-4, 2.3e-5 and 8.4e-5 at 8192 cells; the Lax flux (rp_type) gives 5.3e-3,
// 1.0e-3 and 3.2e-3 here.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_ten_moment.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct sodshock_ctx {
  double rhol; // Left fluid mass density.
  double ul; // Left fluid velocity.
  double pl; // Left fluid pressure.
  double rhor; // Right fluid mass density.
  double ur; // Right fluid velocity.
  double pr; // Right fluid pressure.
  double k0; // Closure parameter (relaxation to isotropy at the rate k0 sqrt(p / rho)).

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

struct sodshock_ctx
create_ctx(void)
{
  double rhol = 3.0; // Left fluid mass density.
  double ul = 0.0; // Left fluid velocity.
  double pl = 3.0; // Left fluid pressure.
  double rhor = 1.0; // Right fluid mass density.
  double ur = 0.0; // Right fluid velocity.
  double pr = 1.0; // Right fluid pressure.
  double k0 = 0.0; // Closure parameter.

  int Nx = 256; // Cell count (x-direction).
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

  struct sodshock_ctx ctx = {
    .rhol = rhol,
    .ul = ul,
    .pl = pl,
    .rhor = rhor,
    .ur = ur,
    .pr = pr,
    .k0 = k0,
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
evalTenMomentInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sodshock_ctx *app = ctx;
  double x = xn[0];

  // Left and right states separated at x = 0.75.
  double rho = (x < 0.75) ? app->rhol : app->rhor;
  double u = (x < 0.75) ? app->ul : app->ur;
  double p = (x < 0.75) ? app->pl : app->pr;

  // Set fluid mass density, momentum density and second moment P = p I + rho u u.
  fout[0] = rho;
  fout[1] = rho * u;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p + rho * u * u;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = p;
  fout[8] = 0.0;
  fout[9] = p;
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

  struct sodshock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations. Created after the communicator: on GPUs under MPI the communicator
  // selects this rank's device, where the equation's device copy must live.
  struct gkyl_wv_eqn *ten_moment = gkyl_wv_ten_moment_inew(&(struct gkyl_wv_ten_moment_inp){
    .k0 = ctx.k0,
    .rp_type = WV_TEN_MOMENT_RP_ROE,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = ten_moment,
    .init = evalTenMomentInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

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
    .species = {{.name = "neut", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(ten_moment);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

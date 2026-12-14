// Noh's spherical implosion in the spherical chart of flat space with the DG Euler solver (1x), the
// HLLC flux and the characteristic slope limiter: W. F. Noh (1987), "Errors for calculations of
// strong shocks using an artificial viscosity and an artificial heat flux", Journal of
// Computational Physics 72 (1): 78-120, set up as rt_dg_euler_cyl_noh_1x. The chart (geometry) has
// the coordinates (r, theta, phi), here at theta = pi/2; the state is [rho, S_r, S_theta, S_phi, E]
// with the momentum covariant, evolved with the volume element r^2; the initial condition and the
// output hold the state times r^2 (the primitive variables are written without it). A gas of
// density 1 with gamma = 5/3 and the pressure 1e-6 of rt_dg_euler_noh_2x moves toward the origin at
// unit speed on r < 1; the edge r = 0 is the origin (an axis edge) and the outer edge copies; t_end
// = 0.6. Exact solution: a shock at r = (gamma - 1) t / 2 = 0.2, the gas at rest with density
// ((gamma + 1) / (gamma - 1))^3 = 64 and pressure 64/3 behind it and density (1 + t/r)^2 ahead of
// it. The copy edge is not the exact inflow: what it changes moves inward at unit speed and stays
// in r > 0.4 (derived: 1 - t_end), so the figures are taken in r < 0.35.
//
// Figures of merit (serendipity p1, 128 cells, 300 steps), a cell average of the state being the
// integral of the written expansion over the cell, over the volume of the cell, and one of a
// primitive variable the same with the volume element r^2: over the cells with centres in r < 0.15
// the density cell averages have the mean 61.58 and lie in [57.38, 64.84], except in the two cells
// next to the origin, which have 166.5 and 97.33 at the pressures 20.75 and 20.76; the shock, where
// they fall through 40, is at r = 0.2028; over r < 0.35 they differ from the exact cell averages by
// 3.7% of their mean (L1, weighted with the cell volumes), and between r = 0.25 and 0.35 by up to
// 6.9e-4.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_chart.h>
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

struct euler_sph_noh_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double rho0; // Fluid mass density.
  double u0; // Inward radial fluid speed.
  double p0; // Fluid pressure.

  // Simulation parameters.
  int Nr; // Cell count (radial direction).
  double Lr; // Domain size (radial direction).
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

struct euler_sph_noh_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double rho0 = 1.0; // Fluid mass density.
  double u0 = 1.0; // Inward radial fluid speed.
  double p0 = 1.0e-6; // Fluid pressure.

  // Simulation parameters.
  int Nr = 128; // Cell count (radial direction).
  double Lr = 1.0; // Domain size (radial direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.6; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct euler_sph_noh_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rho0 = rho0,
    .u0 = u0,
    .p0 = p0,
    .Nr = Nr,
    .Lr = Lr,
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
  struct euler_sph_noh_ctx *app = ctx;
  double gas_gamma = app->gas_gamma;

  double r = xn[0];

  // Uniform gas moving toward the origin at the speed u0.
  double rho = app->rho0;
  double ur = -app->u0;
  double p = app->p0;

  double vol = r * r; // Volume element of the chart.

  // Set the state times the volume element of the chart: fluid mass density, covariant momentum
  // density and total energy density.
  fout[0] = vol * rho;
  fout[1] = vol * rho * ur;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = vol * (p / (gas_gamma - 1.0) + 0.5 * rho * ur * ur);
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

  struct euler_sph_noh_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);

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

    .bcx = {.upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {0.0},
    .upper = {ctx.Lr},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        // Chart of flat space: spherical, with the grid in r.
        .chart = GKYL_CHART_SPH,
        .topology = {{.lower = GKYL_TOPOLOGY_ORIGIN, .upper = GKYL_TOPOLOGY_PHYSICAL}},
      },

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

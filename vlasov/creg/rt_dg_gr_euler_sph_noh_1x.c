// Relativistic Noh implosion in the spherical chart of Minkowski space with the DG general
// relativistic Euler solver (1x), an ideal gas, the HLLC flux and the characteristic slope limiter:
// rt_dg_euler_sph_noh_1x for the general relativistic Euler equations, set up as
// rt_dg_gr_euler_cyl_noh_1x. The chart (geometry) has the coordinates (r, theta, phi), here at
// theta = pi/2; the state is sqrt(gamma) [D, S_r, S_theta, S_phi, tau], sqrt(gamma) = r^2, with the
// momentum index down in the basis of the chart; the initial condition and the output hold that
// state (the primitive variables are written without sqrt(gamma)). A gas with rho = 1, p = 1e-6,
// rho the rest-frame mass density, and gas_gamma = 5/3 moves toward the origin at the speed v = 0.9
// (W = 2.294) on r < 1; the edge r = 0 is the origin (an axis edge) and the outer edge copies;
// t_end = 0.5. Exact solution for p = 0 (the reflection of a cold flow from a wall, J. M. Marti &
// E. Muller (2003), "Numerical hydrodynamics in special relativity", Living Rev. Relativ. 6, 7,
// with the density of the converging flow): ahead of the shock the rest-frame density is
// rho_0 (1 + v t / r)^2; the shock moves at V_s = (gas_gamma - 1) W v / (W + 1) = 0.4179, to
// r = 0.2089, and meets the density rho_1 = rho_0 (1 + v / V_s)^2 = 9.947; behind it the gas is at
// rest with the density rho_2 = rho_1 (gas_gamma W + 1) / (gas_gamma - 1) = 71.97 and the pressure
// (gas_gamma - 1) rho_2 (W - 1) = 62.09. The copy edge is not the exact inflow: what it changes
// moves inward at the speed v and stays in r > 0.55 (derived: 1 - v t_end), so the figures are
// taken in r < 0.35.
//
// Figures of merit (serendipity p1, 128 cells, 203 steps), a cell average of a primitive variable
// being its integral over the cell with the volume element r^2, over that of r^2: over the cells
// with centres in r < 0.15 the density cell averages have the mean 68.58 and lie in [67.66, 70.54],
// except in the four cells next to the origin, which have 206.4, 141.1, 102.0 and 76.83 at
// pressures from 60.19 to 60.26, and the pressure has the mean 60.29; the shock, where the density
// falls through 40.96, the mean of the two sides, is at r = 0.2130; over r < 0.35 the density
// differs from the exact cell averages by 6.3% of their mean (L1, weighted with the cell volumes),
// and between r = 0.25 and 0.35 by up to 3.0e-4.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_chart.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct gr_euler_sph_noh_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double rho0; // Rest-frame mass density.
  double v0; // Inward radial speed.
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

struct gr_euler_sph_noh_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double rho0 = 1.0; // Rest-frame mass density.
  double v0 = 0.9; // Inward radial speed.
  double p0 = 1.0e-6; // Fluid pressure.

  // Simulation parameters.
  int Nr = 128; // Cell count (radial direction).
  double Lr = 1.0; // Domain size (radial direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.5; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct gr_euler_sph_noh_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rho0 = rho0,
    .v0 = v0,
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
evalGREulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gr_euler_sph_noh_ctx *app = ctx;
  double gas_gamma = app->gas_gamma;

  double r = xn[0];

  // Uniform gas moving toward the origin at the speed v0.
  double rho = app->rho0;
  double vr = -app->v0;
  double p = app->p0;
  double w = 1.0 / sqrt(1.0 - vr * vr); // Lorentz factor.
  double h = 1.0 + gas_gamma / (gas_gamma - 1.0) * p / rho; // Specific enthalpy.

  double sqrt_det = r * r; // Square root of the determinant of the spatial metric.

  // Set the conserved state sqrt(gamma) [D, S_r, S_theta, S_phi, tau], momentum index down.
  fout[0] = sqrt_det * rho * w;
  fout[1] = sqrt_det * rho * h * w * w * vr;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = sqrt_det * (rho * h * w * w - p - rho * w);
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

  struct gr_euler_sph_noh_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_eqn *gr_euler = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });

  // Spacetime: Minkowski.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = gr_euler,
    .init = evalGREulerInit,
    .ctx = &ctx,
    .limit_fluid = true,

    .bcx = {.upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluid only).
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

    .spacetime = {.metric = spacetime},

    .num_species = 1,
    .species = {{.name = "gr_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(gr_euler);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

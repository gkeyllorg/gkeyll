// Point blast at the origin of the spherical chart of Minkowski space with the DG general
// relativistic Euler solver (1x), an ideal gas, the HLLC flux and the characteristic slope limiter:
// rt_dg_euler_sph_sedov_1x for the general relativistic Euler equations, with a hundredth of its
// energy and ten times its duration, set up as rt_dg_gr_euler_cyl_sedov_1x. The chart (geometry)
// has the coordinates (r, theta, phi), here at theta = pi/2; the state is
// sqrt(gamma) [D, S_r, S_theta, S_phi, tau], sqrt(gamma) = r^2, with the momentum index down in the
// basis of the chart; the initial condition and the output hold that state (the primitive variables
// are written without sqrt(gamma)). A gas at rest with rho = 1, rho the rest-frame mass density,
// and gas_gamma = 1.4 fills r < 1.1; the first cell, the ball r < dr, holds the blast energy
// E = 8.51072e-3 as internal energy (tau), so its pressure is (gas_gamma - 1) E / (4 pi dr^3 / 3) =
// 610.6 (Theta = p / rho = 610.6); the edge r = 0 is the origin (an axis edge) and the outer edge
// copies; t_end = 10. The ambient pressure is 1e-12. The blast starts relativistic and slows into
// the Newtonian regime, where the spherical similarity solution applies (J. R. Kamm and F. X.
// Timmes (2007), "On efficient generation of numerically robust Sedov solutions", Los Alamos report
// LA-UR-07-2849): a shock with the density jump (gamma + 1) / (gamma - 1) = 6 at
// R = (E t^2 / (alpha rho0))^(1/5) = 1.0000 at t = 10, with alpha = 0.8511, moving at
// 2 R / (5 t) = 0.0400. The relativistic start makes it approximate.
//
// Figures of merit (serendipity p1, 100 cells, 2333 steps), a cell average of a primitive variable
// being its integral over the cell with the volume element r^2, over that of r^2: the shock, where
// the density cell averages fall through 3.5, is at r = 1.0011; the largest density cell average is
// 4.377 and the smallest 9.72e-6, in the third cell from the origin; the density cell averages
// differ from those of the similarity solution by 8.1% of the mean density (L1, weighted with the
// cell volumes); the largest speed is 0.0322; 4 pi times the integrated tau at t = 0 is 8.51072e-3,
// the deposit; D and tau change by less than 2e-13 of their initial values.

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

struct gr_euler_sph_sedov_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double rho0; // Ambient rest-frame mass density.
  double p0; // Ambient fluid pressure.
  double E_blast; // Blast energy.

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

struct gr_euler_sph_sedov_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.
  double rho0 = 1.0; // Ambient rest-frame mass density.
  double p0 = 1.0e-12; // Ambient fluid pressure.
  double E_blast = 0.00851072; // Blast energy.

  // Simulation parameters.
  int Nr = 100; // Cell count (radial direction).
  double Lr = 1.1; // Domain size (radial direction).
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

  struct gr_euler_sph_sedov_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .rho0 = rho0,
    .p0 = p0,
    .E_blast = E_blast,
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
  struct gr_euler_sph_sedov_ctx *app = ctx;
  double gas_gamma = app->gas_gamma;

  double r = xn[0];

  // Cell size (radial direction).
  double dr = app->Lr / app->Nr;

  // Ambient gas at rest; the ball r < dr holds the blast energy as uniform internal energy.
  double rho = app->rho0;
  double p = app->p0;
  if (r < dr) {
    p = (gas_gamma - 1.0) * app->E_blast / (4.0 / 3.0 * app->pi * dr * dr * dr);
  }

  double sqrt_det = r * r; // Square root of the determinant of the spatial metric.

  // Set the conserved state sqrt(gamma) [D, S_r, S_theta, S_phi, tau] of the gas at rest, momentum index
  // down: D = rho and tau = p / (gas_gamma - 1).
  fout[0] = sqrt_det * rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = sqrt_det * p / (gas_gamma - 1.0);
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

  struct gr_euler_sph_sedov_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);

  // The initial condition uses the cell size of the grid.
  ctx.Nr = NX;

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

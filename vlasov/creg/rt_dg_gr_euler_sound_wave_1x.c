// Simple sound wave of finite amplitude for the general relativistic Euler equations of an ideal
// gas, p = K rho^gas_gamma along the flow, gas_gamma = 5/3, with the DG solver (1x, polynomial
// order 1, positivity limiter, geometric source inside each stage) and the Lax flux with the
// largest speed in the curved coordinates, on the Minkowski spacetime: rho = rho0 (1 + 0.1 sin(2 pi
// x)), p = K rho^gas_gamma, with atanh(v_x) - (2/sqrt(gas_gamma - 1)) atanh(c_s/sqrt(gas_gamma -
// 1)), the Riemann invariant of the left-going characteristics, uniform, so the wave moves to the
// right only; rho0 = p0 = 1, one wavelength in a periodic domain of 64 cells, to t = 1/c_s0, one
// sound-crossing time of the gas at rest (c_s0 = 0.690). Exact: rho and v_x are constant along x =
// x0 + lambda_+(x0) t, lambda_+ = (v_x + c_s)/(1 + v_x c_s), until the wave breaks at t = 3.65. The
// state is sqrt(gamma) [D, S_x, S_y, S_z, tau], momentum index down. Variant of
// rt_dg_gr_euler_sound_wave_tetrad_1x with the other Riemann solver; DG twin of
// moments/creg/rt_gr_euler_sound_wave.c. Figures of merit (64 cells, polynomial order 1, to t =
// 1/c_s0): the cell averages of D differ from the exact ones by 1.95e-4 in L1, relative to the L1
// norm of the wave (D minus its mean); by the same measure S_x 4.65e-4 and tau 4.82e-4. The
// finite-volume twin on the same 64 cells gives 3.01e-2 for D.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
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

struct test_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.
  double rho0; // Rest-mass density of the gas at rest.
  double p0; // Pressure of the gas at rest.
  double amp; // Relative amplitude of the rest-mass density.
  double kappa; // Entropy constant K, p = K rho^gas_gamma.
  double cs0; // Sound speed of the gas at rest.
  double Lx; // Domain size (x-direction).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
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

// Conserved state sqrt(gamma) [D, S_x, S_y, S_z, tau] of rho, p and v^x with gamma_xx = gxx.
static void
cons_state(double gas_gamma, double gxx, double rho, double p, double vx, double *q)
{
  double lorentz = 1.0 / sqrt(1.0 - gxx * vx * vx);
  double rhw2 = (rho + gas_gamma / (gas_gamma - 1.0) * p) * lorentz * lorentz;
  double sqrt_det = sqrt(gxx);
  q[0] = sqrt_det * rho * lorentz;
  q[1] = sqrt_det * rhw2 * gxx * vx;
  q[2] = 0.0;
  q[3] = 0.0;
  q[4] = sqrt_det * (rhw2 - p - rho * lorentz);
}

// Riemann invariant term (2/sqrt(gas_gamma - 1)) atanh(c_s/sqrt(gas_gamma - 1)) of rho.
static double
riemann_phi(const struct test_ctx *app, double rho)
{
  double p = app->kappa * pow(rho, app->gas_gamma);
  double cs = sqrt(app->gas_gamma * p / (rho + app->gas_gamma / (app->gas_gamma - 1.0) * p));
  double a = sqrt(app->gas_gamma - 1.0);
  return 1.0 / a * log((a + cs) / (a - cs));
}

void
evalInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  const struct test_ctx *app = ctx;
  double x = xn[0];

  // Right-going simple wave: atanh(v_x) - riemann_phi(rho) is uniform.
  double rho = app->rho0 * (1.0 + app->amp * sin(2.0 * M_PI * x / app->Lx));
  double p = app->kappa * pow(rho, app->gas_gamma);
  double vx = tanh(riemann_phi(app, rho) - riemann_phi(app, app->rho0));
  cons_state(app->gas_gamma, 1.0, rho, p, vx, fout);
}

struct test_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double rho0 = 1.0; // Rest-mass density of the gas at rest.
  double p0 = 1.0; // Pressure of the gas at rest.
  double amp = 0.1; // Relative amplitude of the rest-mass density.
  double kappa = p0 / pow(rho0, gas_gamma); // Entropy constant K, p = K rho^gas_gamma.
  double cs0 = sqrt(
    gas_gamma * p0 / (rho0 + gas_gamma / (gas_gamma - 1.0) * p0)
  ); // Sound speed of the gas at rest.
  double Lx = 1.0; // Domain size (x-direction).

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = Lx / cs0; // Final simulation time (one sound-crossing time of the gas at rest).
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct test_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rho0 = rho0,
    .p0 = p0,
    .amp = amp,
    .kappa = kappa,
    .cs0 = cs0,
    .Lx = Lx,
    .Nx = Nx,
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

  struct test_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Geometry: Minkowski.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);

  // Fluid equations.
  struct gkyl_wv_eqn *gr_euler = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_EULER_RP_LAX,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {.equation = gr_euler, .init = evalInit, .ctx = &ctx};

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

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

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

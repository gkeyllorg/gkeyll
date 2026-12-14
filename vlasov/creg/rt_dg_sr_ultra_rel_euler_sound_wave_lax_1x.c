// Simple sound wave of finite amplitude for the special relativistic Euler equations of an
// ultra-relativistic gas, p = (gas_gamma - 1) e with gas_gamma = 4/3, with the DG solver (1x,
// polynomial order 1, vertex positivity limiter only) and the Lax flux: e = e0 (1 + 0.1 sin(2 pi
// x)) with v_x = tanh((c_s/gas_gamma) ln(e/e0)), for which atanh(v_x) - (c_s/gas_gamma) ln(e), the
// Riemann invariant of the left-going characteristics, is uniform, so the wave moves to the right
// only; one wavelength in a periodic domain of 64 cells, to t = 1/c_s, one sound-crossing time of
// the domain (c_s = sqrt(gas_gamma - 1) = 0.57735). e is the rest-frame energy density. The problem
// of rt_dg_sr_ultra_rel_euler_sound_wave_1x, which uses the HLLC flux.
// Exact: e and v_x are constant along x = x0 + lambda_+(x0) t with lambda_+ = (v_x + c_s)/(1 + v_x
// c_s), until the wave breaks at t = -1/min(d lambda_+/d x0) = 5.45. The cell averages of E of the
// final frame differ from the exact ones by 1.36e-4 in L1, relative to the L1 norm of the wave (E
// minus its mean), and the expansions of E by 5.70e-4 (1.37e-4 and 5.84e-4 with the HLLC flux); the
// mean difference of the cell averages of E from the run with the HLLC flux is 5.6e-7 of the mean
// E. The totals of E and S_x are kept to round-off (below 5e-14).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct ultra_rel_sound_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.

  double e0; // Rest-frame energy density of the gas at rest.
  double amp; // Relative amplitude of the rest-frame energy density.
  double cs; // Sound speed.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  int poly_order; // Polynomial order.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time (one sound-crossing time).
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  struct gkyl_wv_eqn *equation; // Equation object (for the conserved state of the primitives).
};

struct ultra_rel_sound_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.

  double e0 = 1.0; // Rest-frame energy density of the gas at rest.
  double amp = 0.1; // Relative amplitude of the rest-frame energy density.
  double cs = sqrt(gas_gamma - 1.0); // Sound speed.

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = Lx / cs; // Final simulation time (one sound-crossing time).
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct ultra_rel_sound_ctx ctx = {
    .gas_gamma = gas_gamma,
    .e0 = e0,
    .amp = amp,
    .cs = cs,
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
evalSRUltraRelEulerInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  double x = xn[0];
  struct ultra_rel_sound_ctx *app = ctx;

  // Right-going simple wave: atanh(v_x) - (c_s / gas_gamma) ln(e) is uniform.
  double e = app->e0 * (1.0 + app->amp * sin(2.0 * M_PI * x / app->Lx));
  double vx = tanh(app->cs / app->gas_gamma * log(e / app->e0));

  // Set the conserved state [E, S_x, S_y, S_z] with the adiabatic index of the object.
  double vel[3] = {vx, 0.0, 0.0};
  gkyl_wv_sr_ultra_rel_euler_cons_vars(app->equation, e, vel, fout);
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

  struct ultra_rel_sound_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  struct gkyl_wv_eqn *sr_ultra_rel_euler =
    gkyl_wv_sr_ultra_rel_euler_inew(&(struct gkyl_wv_sr_ultra_rel_euler_inp){
      .gas_gamma = ctx.gas_gamma,
      .rp_type = WV_SR_ULTRA_REL_EULER_RP_LAX,
      .use_gpu = app_args.use_gpu,
    });
  ctx.equation = sr_ultra_rel_euler;

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = sr_ultra_rel_euler,
    .init = evalSRUltraRelEulerInit,
    .ctx = &ctx,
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

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 1,
    .species = {{.name = "sr_ultra_rel_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(sr_ultra_rel_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

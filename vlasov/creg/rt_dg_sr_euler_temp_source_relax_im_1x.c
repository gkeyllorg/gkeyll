// Relaxation of the temperature of an SR Euler fluid under the temperature source, the moments of
// the BGK-form source nu_Q (f_J(n, u, T_Q) - f), with the DG SR Euler solver (1x), implicit update:
// the backward-Euler twin of rt_dg_sr_euler_temp_source_relax_1x.c at 100 times its source rate;
// the special relativistic counterpart of rt_dg_euler_temp_source_relax_im_1x. Two homogeneous
// gases (ideal gas, gas_gamma = 1.4) drifting at v = (0.5, 0.3, 0) start with rest-frame density 1
// at Theta = T/m = 1 on a periodic domain. The source of the first has T_Q = 10 (heating) and that
// of the second T_Q = 0.1 (cooling). Source rate 100. The source takes one backward-Euler step in
// each SSP-RK3 stage, over the time weight of the stage, with a = nu_Q dt for that weight: D is
// kept, the four-velocity is S/(D H) with the inertia H = (1 + a) h(Theta') - a h(Theta_Q), and
// Theta' is the root of the recovery with that inertia. Exact solution (derived): the ideal gas
// keeps its rest-frame density and four-velocity, with Theta' = (Theta + a Theta_Q)/(1 + a), so
// with z = nu_Q dt a step multiplies Theta - Theta_Q by
// R(z) = [1/3 + (2/3) (3/4 + (1/4)/(1 + z))/(1 + z/4)]/(1 + 2 z/3), as in the Newtonian test.
//
// Figures of merit (serendipity p1, 2 cells, 6 steps, to t = 0.5): D does not change and the
// rest-frame density and the four-velocity are kept to round-off (below 5e-15). Each step
// multiplies Theta - Theta_Q by R(z) to below 1e-15 of Theta_0 - Theta_Q (z between 5.3 and 9.9;
// the explicit update needs z below 1), and Theta stays between Theta_0 and Theta_Q: 9.4269 and
// 0.15731 after the first step.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct sr_euler_relax_ctx {
  double pi; // Pi.
  double gas_gamma; // Adiabatic index.
  double mass; // Species mass.
  double n0; // Number density.
  double T0; // Initial temperature.
  double vx0; // Flow velocity (x-direction).
  double vy0; // Flow velocity (y-direction).
  double nu_Q; // Rate of the temperature source.
  double T_heat; // Temperature of the source of the heated species.
  double T_cool; // Temperature of the source of the cooled species.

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

  struct gkyl_wv_eqn *sr_euler; // Equation object (for the conserved state of the primitives).
};

struct sr_euler_relax_ctx
create_ctx(void)
{
  double pi = M_PI; // Pi.
  double gas_gamma = 1.4; // Adiabatic index.
  double mass = 1.0; // Species mass.
  double n0 = 1.0; // Number density.
  double T0 = 1.0; // Initial temperature.
  double vx0 = 0.5; // Flow velocity (x-direction).
  double vy0 = 0.3; // Flow velocity (y-direction).
  double nu_Q = 100.0; // Rate of the temperature source.
  double T_heat = 10.0; // Temperature of the source of the heated species.
  double T_cool = 0.1; // Temperature of the source of the cooled species.

  int Nx = 2; // Cell count (x-direction).
  double Lx = 0.5; // Domain size (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 0.5; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_euler_relax_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .mass = mass,
    .n0 = n0,
    .T0 = T0,
    .vx0 = vx0,
    .vy0 = vy0,
    .nu_Q = nu_Q,
    .T_heat = T_heat,
    .T_cool = T_cool,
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
evalSREulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sr_euler_relax_ctx *app = ctx;
  double mass = app->mass;
  double n0 = app->n0;
  double T0 = app->T0;
  double vx = app->vx0, vy = app->vy0, vz = 0.0;

  double rho = mass * n0; // Rest-frame mass density.
  double p = n0 * T0; // Pressure.

  // Conserved state [D, S_x, S_y, S_z, tau].
  double W = 1.0 / sqrt(1.0 - (vx * vx + vy * vy + vz * vz)); // Lorentz factor.
  double u[3] = {W * vx, W * vy, W * vz}; // Spatial four-velocity.
  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, p / rho, u, fout);
}

void
evalSourceRate(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sr_euler_relax_ctx *app = ctx;

  double nu_Q = app->nu_Q;

  // Set rate of the temperature source.
  fout[0] = nu_Q;
}

void
evalHeatSourceTemp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sr_euler_relax_ctx *app = ctx;

  double T_heat = app->T_heat;

  // Set temperature of the source of the heated species.
  fout[0] = T_heat;
}

void
evalCoolSourceTemp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sr_euler_relax_ctx *app = ctx;

  double T_cool = app->T_cool;

  // Set temperature of the source of the cooled species.
  fout[0] = T_cool;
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

  struct sr_euler_relax_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_eqn *sr_euler = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });
  ctx.sr_euler = sr_euler;

  // Heated species.
  struct gkyl_vlasov_fluid_species heat = {
    .equation = sr_euler,
    .init = evalSREulerInit,
    .ctx = &ctx,

    .source_bgk =
      {
        .source_bgk_id = GKYL_SOURCE_BGK_HEATING,
        .rate_profile = evalSourceRate,
        .rate_profile_ctx = &ctx,
        .temp_shape = evalHeatSourceTemp,
        .temp_shape_ctx = &ctx,
        .is_implicit = true,
      },
  };

  // Cooled species.
  struct gkyl_vlasov_fluid_species cool = {
    .equation = sr_euler,
    .init = evalSREulerInit,
    .ctx = &ctx,

    .source_bgk =
      {
        .source_bgk_id = GKYL_SOURCE_BGK_HEATING,
        .rate_profile = evalSourceRate,
        .rate_profile_ctx = &ctx,
        .temp_shape = evalCoolSourceTemp,
        .temp_shape_ctx = &ctx,
        .is_implicit = true,
      },
  };

  // Vlasov-Maxwell app.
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

    .num_species = 2,
    .species =
      {
        {.name = "heat", .mass = ctx.mass, .type = GKYL_SPECIES_FLUID, .fluid = heat},
        {.name = "cool", .mass = ctx.mass, .type = GKYL_SPECIES_FLUID, .fluid = cool},
      },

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
  gkyl_wv_eqn_release(sr_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

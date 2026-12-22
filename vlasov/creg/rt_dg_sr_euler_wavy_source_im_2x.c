// Uniform drifting gas heated by an LTE source and relaxed by the implicit temperature source with
// the DG SR Euler solver on a mapped grid (2x), on the non-orthogonal map of
// rt_dg_euler_wavy_free_stream_2x, x = u + a sin(2 pi u) sin(2 pi v),
// y = v - a sin(2 pi u) sin(4 pi v), a = 0.05, periodic in both directions; the special
// relativistic counterpart of rt_dg_euler_wavy_source_im_2x, with the gas and the source drifting
// at the spatial four-velocity u = (0.8, 0.6, 0) (W = sqrt(2)). A gas with rest-frame density 1 and
// pressure 1 (ideal gas, gas_gamma = 1.4, mass 1) takes the fluid image of an LTE source of density
// rate S = 0.5 and temperature T_s = 2 at the same four-velocity, the conserved state of the
// rest-frame density S at Theta = T_s with that four-velocity, sampled at the nodes of the
// geometry, and a temperature source of rate nu_Q = 10 and temperature T_Q = 0.5 (one
// backward-Euler step in each SSP-RK3 stage); the evolved state is J [D, S_x, S_y, S_z, tau]. Exact
// solution (derived): the conserved states of the ideal gas at one four-velocity are linear in the
// rest-frame density and the pressure, so the gas keeps u, and its rest-frame density and pressure
// follow those of the Newtonian test, rho = 1 + S t and p = A + S T_Q t + (1 - A) exp(-nu_Q t),
// A = T_Q + S (T_s - T_Q)/nu_Q = 0.575, which are 1.5 and 0.8250193 at t = 1.
//
// Figures of merit (serendipity p1, 16 x 16 cells, 176 steps): the cell averages of the rest-frame
// density differ from the exact one by less than 3e-14 and the pressure from the exact one by
// 6.0e-6 (relative); the velocity differs from u/W by less than 5e-15 and the coefficients of the
// slopes of the primitive variables stay below 4e-14; the rates of the source file are those of the
// image, (S W, S h W u_x, S h W u_y, 0, S h W^2 - S T_s - S W) =
// (0.70711, 4.5255, 3.3941, 0, 6.2929) with h = 1 + gas_gamma / (gas_gamma - 1) T_s, to round-off.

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

struct sr_euler_wavy_source_ctx {
  double pi; // Pi.
  double gas_gamma; // Adiabatic index.
  double mass; // Species mass.
  double n0; // Initial number density.
  double p0; // Initial pressure.
  double ux0; // Spatial four-velocity of the gas and of the LTE source (x-component).
  double uy0; // Spatial four-velocity of the gas and of the LTE source (y-component).
  double n_src; // Number density rate of the LTE source.
  double T_src; // Temperature of the LTE source.
  double nu_Q; // Rate of the temperature source.
  double T_Q; // Temperature of the temperature source.

  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double L; // Domain size (every direction).
  double map_amp; // Amplitude of the sinusoidal map.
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

struct sr_euler_wavy_source_ctx
create_ctx(void)
{
  double pi = M_PI; // Pi.
  double gas_gamma = 1.4; // Adiabatic index.
  double mass = 1.0; // Species mass.
  double n0 = 1.0; // Initial number density.
  double p0 = 1.0; // Initial pressure.
  double ux0 = 0.8; // Spatial four-velocity of the gas and of the LTE source (x-component).
  double uy0 = 0.6; // Spatial four-velocity of the gas and of the LTE source (y-component).
  double n_src = 0.5; // Number density rate of the LTE source.
  double T_src = 2.0; // Temperature of the LTE source.
  double nu_Q = 10.0; // Rate of the temperature source.
  double T_Q = 0.5; // Temperature of the temperature source.

  int Nx = 16; // Cell count (x-direction).
  int Ny = 16; // Cell count (y-direction).
  double L = 1.0; // Domain size (every direction).
  double map_amp = 0.05; // Amplitude of the sinusoidal map.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 1.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_euler_wavy_source_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .mass = mass,
    .n0 = n0,
    .p0 = p0,
    .ux0 = ux0,
    .uy0 = uy0,
    .n_src = n_src,
    .T_src = T_src,
    .nu_Q = nu_Q,
    .T_Q = T_Q,
    .Nx = Nx,
    .Ny = Ny,
    .L = L,
    .map_amp = map_amp,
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
  struct sr_euler_wavy_source_ctx *app = ctx;
  double p0 = app->p0;

  // Uniform drifting gas.
  double rho = app->mass * app->n0;
  double p = p0;

  // Conserved state [D, S_x, S_y, S_z, tau].
  double u[3] = {app->ux0, app->uy0, 0.0}; // Spatial four-velocity.
  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, p / rho, u, fout);
}

void
evalSourceDensity(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sr_euler_wavy_source_ctx *app = ctx;

  // Set number density rate of the LTE source.
  fout[0] = app->n_src;
}

void
evalSourceDrift(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sr_euler_wavy_source_ctx *app = ctx;

  // Set drift of the LTE source (spatial four-velocity).
  fout[0] = app->ux0;
  fout[1] = app->uy0;
  fout[2] = 0.0;
}

void
evalSourceTemp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sr_euler_wavy_source_ctx *app = ctx;

  // Set temperature of the LTE source.
  fout[0] = app->T_src;
}

void
evalTempSourceRate(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sr_euler_wavy_source_ctx *app = ctx;

  // Set rate of the temperature source.
  fout[0] = app->nu_Q;
}

void
evalTempSourceTemp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sr_euler_wavy_source_ctx *app = ctx;

  // Set temperature of the temperature source.
  fout[0] = app->T_Q;
}

// Non-orthogonal sinusoidal map of the box onto itself, periodic up to a translation over the
// domain size in each direction.
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct sr_euler_wavy_source_ctx *app = ctx;
  double u = zc[0], v = zc[1], a = app->map_amp, k = 2.0 * app->pi / app->L;
  double su = sin(k * u);
  xp[0] = u + a * su * sin(k * v);
  xp[1] = v - a * su * sin(2.0 * k * v);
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

  struct sr_euler_wavy_source_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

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

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = sr_euler,
    .init = evalSREulerInit,
    .ctx = &ctx,

    .source =
      {
        .source_id = GKYL_PROJ_SOURCE,
        .write_source = true,

        .num_sources = 1,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_VLASOV_LTE,
            .density = evalSourceDensity,
            .ctx_density = &ctx,
            .V_drift = evalSourceDrift,
            .ctx_V_drift = &ctx,
            .temp = evalSourceTemp,
            .ctx_temp = &ctx,
          },
      },

    .source_bgk =
      {
        .source_bgk_id = GKYL_SOURCE_BGK_HEATING,
        .rate_profile = evalTempSourceRate,
        .rate_profile_ctx = &ctx,
        .temp_shape = evalTempSourceTemp,
        .temp_shape_ctx = &ctx,
        .is_implicit = true,
      },
  };

  // Vlasov-Maxwell app.
  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {0.0, 0.0},
    .upper = {ctx.L, ctx.L},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .mapc2p = mapc2p,
        .c2p_ctx = &ctx,
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
          },
      },

    .num_species = 1,
    .species = {{.name = "sr_euler", .mass = ctx.mass, .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

    .skip_field = true,

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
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

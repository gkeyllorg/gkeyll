// Uniform gas heated by an LTE source and relaxed by the implicit temperature source with the DG
// Euler solver on a mapped grid (2x), on the non-orthogonal map of rt_dg_euler_wavy_free_stream_2x,
// x = u + a sin(2 pi u) sin(2 pi v), y = v - a sin(2 pi u) sin(4 pi v), a = 0.05, periodic in both
// directions. A gas at rest with density 1 and pressure 1 (gamma = 1.4, mass 1) takes the fluid
// image of an LTE source of density rate S = 0.5 and temperature T_s = 2 at rest, sampled at the
// nodes of the geometry, and a temperature source of rate nu_Q = 10 and temperature T_Q = 0.5 (one
// backward-Euler step in each SSP-RK3 stage); the evolved state is J [rho, rho u, E]. The state
// must stay uniform and at rest, with rho = 1 + S t and p = A + S T_Q t + (1 - A) exp(-nu_Q t), A =
// T_Q + S (T_s - T_Q)/nu_Q = 0.575, which are 1.5 and 0.8250193 at t = 1. Figures of merit
// (serendipity p1, 16 x 16 cells, 207 steps): the cell averages of the density differ from the
// exact one by less than 2e-14 and the pressure from the exact one by 5.1e-6 (relative); the
// momentum and the coefficients of the slopes stay below 4e-13; the rates of the source file are
// 0.5 and 2.5 (S T_s/(gamma - 1)).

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

struct euler_wavy_source_ctx {
  double pi; // Pi.
  double gas_gamma; // Adiabatic index.
  double mass; // Species mass.
  double n0; // Initial number density.
  double p0; // Initial pressure.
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
};

struct euler_wavy_source_ctx
create_ctx(void)
{
  double pi = M_PI; // Pi.
  double gas_gamma = 1.4; // Adiabatic index.
  double mass = 1.0; // Species mass.
  double n0 = 1.0; // Initial number density.
  double p0 = 1.0; // Initial pressure.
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

  struct euler_wavy_source_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .mass = mass,
    .n0 = n0,
    .p0 = p0,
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
evalEulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct euler_wavy_source_ctx *app = ctx;
  double gas_gamma = app->gas_gamma;
  double p0 = app->p0;

  // Uniform gas at rest.
  double rho = app->mass * app->n0;
  double p = p0;

  // Set fluid mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p / (gas_gamma - 1.0);
}

void
evalSourceDensity(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct euler_wavy_source_ctx *app = ctx;

  // Set number density rate of the LTE source.
  fout[0] = app->n_src;
}

void
evalSourceTemp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct euler_wavy_source_ctx *app = ctx;

  // Set temperature of the LTE source.
  fout[0] = app->T_src;
}

void
evalTempSourceRate(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct euler_wavy_source_ctx *app = ctx;

  // Set rate of the temperature source.
  fout[0] = app->nu_Q;
}

void
evalTempSourceTemp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct euler_wavy_source_ctx *app = ctx;

  // Set temperature of the temperature source.
  fout[0] = app->T_Q;
}

// Non-orthogonal sinusoidal map of the box onto itself, periodic up to a translation over the
// domain size in each direction.
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct euler_wavy_source_ctx *app = ctx;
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

  struct euler_wavy_source_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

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
    .species = {{.name = "euler", .mass = ctx.mass, .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

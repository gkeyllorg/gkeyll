// Uniform gas under a time-dependent applied acceleration with the DG SR Euler solver on a mapped
// grid (2x): rt_dg_sr_euler_app_accel_1x on the non-orthogonal map of
// rt_dg_euler_wavy_free_stream_2x, x = u + a sin(2 pi u) sin(2 pi v),
// y = v - a sin(2 pi u) sin(4 pi v), a = 0.05, periodic in both directions; the special
// relativistic counterpart of rt_dg_euler_wavy_app_accel_2x. A gas at rest with rest-frame density
// 1 and pressure 1 (ideal gas, gas_gamma = 1.4) is accelerated by a = a0 cos(omega t) (0.8, 0.6, 0)
// with a0 = 16 and omega = 2, a force per unit rest mass sampled at the nodes of the geometry in
// Cartesian components; the evolved state is J [D, S_x, S_y, S_z, tau]. The exact state is that of
// rt_dg_sr_euler_app_accel_1x along (0.8, 0.6, 0): at t = 3 pi/4, S = (-6.4, -4.8, 0), tau =
// 7.425537 and the speed 0.920093.
//
// Figures of merit (serendipity p1, 16 x 16 cells, 410 steps): at t = 3 pi/4 the cell averages of
// the momentum differ from the exact one by 4.6e-11 and those of tau by 4.1e-7; over the integrated
// moments of every step tau differs from the exact one by at most 1.8e-6; the coefficients of the
// slopes stay below 3e-13 (uniform state) and D stays 1 to round-off.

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

struct sr_euler_wavy_app_accel_ctx {
  double pi; // Pi.
  double gas_gamma; // Adiabatic index.
  double rho0; // Background mass density.
  double p0; // Background pressure.
  double a0; // Amplitude of the applied acceleration.
  double omega; // Frequency of the applied acceleration.
  double ex; // Direction of the applied acceleration (x-component).
  double ey; // Direction of the applied acceleration (y-component).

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

struct sr_euler_wavy_app_accel_ctx
create_ctx(void)
{
  double pi = M_PI; // Pi.
  double gas_gamma = 1.4; // Adiabatic index.
  double rho0 = 1.0; // Background mass density.
  double p0 = 1.0; // Background pressure.
  double a0 = 16.0; // Amplitude of the applied acceleration.
  double omega = 2.0; // Frequency of the applied acceleration.
  double ex = 0.8; // Direction of the applied acceleration (x-component).
  double ey = 0.6; // Direction of the applied acceleration (y-component).

  int Nx = 16; // Cell count (x-direction).
  int Ny = 16; // Cell count (y-direction).
  double L = 1.0; // Domain size (every direction).
  double map_amp = 0.05; // Amplitude of the sinusoidal map.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.75 * M_PI; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_euler_wavy_app_accel_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .rho0 = rho0,
    .p0 = p0,
    .a0 = a0,
    .omega = omega,
    .ex = ex,
    .ey = ey,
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
  struct sr_euler_wavy_app_accel_ctx *app = ctx;
  double rho0 = app->rho0;
  double p0 = app->p0;

  // Uniform gas at rest.
  double rho = rho0;
  double p = p0;

  // Conserved state [D, S_x, S_y, S_z, tau] of the fluid at rest.
  double u[3] = {0.0, 0.0, 0.0}; // Spatial four-velocity.
  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, p / rho, u, fout);
}

void
evalAppAccel(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sr_euler_wavy_app_accel_ctx *app = ctx;
  double a0 = app->a0;
  double omega = app->omega;

  // Set applied acceleration (force per unit rest mass, Cartesian components).
  fout[0] = a0 * cos(omega * t) * app->ex;
  fout[1] = a0 * cos(omega * t) * app->ey;
  fout[2] = 0.0;
}

// Non-orthogonal sinusoidal map of the box onto itself, periodic up to a translation over the
// domain size in each direction.
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct sr_euler_wavy_app_accel_ctx *app = ctx;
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

  struct sr_euler_wavy_app_accel_ctx ctx = create_ctx(); // Context for initialization functions.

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

    .app_accel = evalAppAccel,
    .app_accel_ctx = &ctx,
    .app_accel_evolve = true,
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
    .species = {{.name = "sr_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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

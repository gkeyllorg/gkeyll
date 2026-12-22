// Free stream of a uniform flow with the DG special relativistic Euler solver on a mapped grid
// (3x), an ideal gas and the HLLC flux: rt_dg_euler_wavy_free_stream_3x.c for the special
// relativistic Euler equations. The unit cube is mapped onto itself by the non-orthogonal
// sinusoidal map x = u + a sin(2 pi u) sin(2 pi v) sin(2 pi w),
// y = v + a sin(2 pi u) sin(4 pi v) sin(2 pi w), z = w + a sin(2 pi u) sin(2 pi v) sin(4 pi w),
// a = 0.03, periodic in every direction; the evolved state is J [D, S_x, S_y, S_z, tau], with J the
// Jacobian of the map and the momentum in the Cartesian components, and the metric terms are the
// invariant curl form of the cubic expansion of the map. A uniform state,
// (rho, v, p) = (1, (0.6, -0.4, 0.3), 1) with rho the rest-frame mass density (the Lorentz factor
// 1.601) and gas_gamma = 1.4, is a steady state that the discrete metric identities of the map keep
// to round-off; it is advanced to t = 1. Figures of merit (serendipity p1, 6 x 6 x 6 cells, 61
// steps): the coefficients of the state differ from their initial values by less than 2e-14 of the
// largest one, and D and tau by less than 7e-15 of their initial values.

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

struct sr_euler_wavy_free_stream_ctx {
  // Physical constants (using normalized code units).
  double pi; // Pi.
  double gas_gamma; // Adiabatic index.
  double rho0; // Rest-frame mass density.
  double vx0; // Fluid velocity (x-direction).
  double vy0; // Fluid velocity (y-direction).
  double vz0; // Fluid velocity (z-direction).
  double p0; // Fluid pressure.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  int Nz; // Cell count (z-direction).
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

struct sr_euler_wavy_free_stream_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double pi = M_PI; // Pi.
  double gas_gamma = 1.4; // Adiabatic index.
  double rho0 = 1.0; // Rest-frame mass density.
  double vx0 = 0.6; // Fluid velocity (x-direction).
  double vy0 = -0.4; // Fluid velocity (y-direction).
  double vz0 = 0.3; // Fluid velocity (z-direction).
  double p0 = 1.0; // Fluid pressure.

  // Simulation parameters.
  int Nx = 6; // Cell count (x-direction).
  int Ny = 6; // Cell count (y-direction).
  int Nz = 6; // Cell count (z-direction).
  double L = 1.0; // Domain size (every direction).
  double map_amp = 0.03; // Amplitude of the sinusoidal map.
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

  struct sr_euler_wavy_free_stream_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .rho0 = rho0,
    .vx0 = vx0,
    .vy0 = vy0,
    .vz0 = vz0,
    .p0 = p0,
    .Nx = Nx,
    .Ny = Ny,
    .Nz = Nz,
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
  struct sr_euler_wavy_free_stream_ctx *app = ctx;
  double rho = app->rho0, p = app->p0, vx = app->vx0, vy = app->vy0, vz = app->vz0;

  // Conserved state [D, S_x, S_y, S_z, tau].
  double W = 1.0 / sqrt(1.0 - (vx * vx + vy * vy + vz * vz)); // Lorentz factor.
  double u[3] = {W * vx, W * vy, W * vz}; // Spatial four-velocity.
  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, p / rho, u, fout);
}

// Non-orthogonal sinusoidal map of the cube onto itself, periodic up to a translation over the
// domain size in each direction.
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct sr_euler_wavy_free_stream_ctx *app = ctx;
  double u = zc[0], v = zc[1], w = zc[2], a = app->map_amp, k = 2.0 * app->pi / app->L;
  double su = sin(k * u), sv = sin(k * v), sw = sin(k * w);
  xp[0] = u + a * su * sv * sw;
  xp[1] = v + a * su * sin(2.0 * k * v) * sw;
  xp[2] = w + a * su * sv * sin(2.0 * k * w);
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

  struct sr_euler_wavy_free_stream_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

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
  };

  // Vlasov app (fluid, no field).
  struct gkyl_vm app_inp = {

    .cdim = 3,
    .vdim = 0,
    .lower = {0.0, 0.0, 0.0},
    .upper = {ctx.L, ctx.L, ctx.L},
    .cells = {NX, NY, NZ},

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
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
          },
      },

    .num_species = 1,
    .species = {{.name = "sr_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

    .skip_field = true,

    .parallelism =
      {
        .use_gpu = app_args.use_gpu,
        .cuts = {app_args.cuts[0], app_args.cuts[1], app_args.cuts[2]},
        .comm = comm,
      },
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

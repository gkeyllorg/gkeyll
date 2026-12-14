// Isentropic vortex with the DG Euler solver on a mapped grid (2x) and the HLLC flux, the
// counterpart of moments/creg/rt_euler_wavy_vortex.c. The vortex (S. Shu, "Essentially
// non-oscillatory and weighted essentially non-oscillatory schemes for hyperbolic conservation
// laws", ICASE Report 97-65, Section 5.1: strength beta = 5, p = rho^gamma, gamma = 1.4) moves
// with the mean flow (1, 1) across the periodic box [0, 10]^2, which the non-orthogonal
// sinusoidal map x = u + a sin(k u) sin(k v), y = v - a sin(k u) sin(2 k v), a = 0.5,
// k = 2 pi / 10, takes onto itself; after one period, t = 10, the exact solution is the initial
// condition. Figures of merit (serendipity p1, 64 x 64 cells, 1948 steps): the cell values of
// the density (the leading coefficient) differ from their initial values by 2.9e-4 on average
// and by at most 4.0e-3; mass and energy change by less than 1e-12 of their initial values. At
// 128 x 128 cells (-x 128 -y 128) the average difference is 3.8e-5, an order of 2.9. On the same
// cells, with one value per cell instead of four, the finite-volume counterpart (HLLC flux)
// differs from its initial values by 3.3e-3 on average.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_iso_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct euler_wavy_vortex_ctx {
  // Physical constants (using normalized code units).
  double pi; // Pi.
  double gas_gamma; // Adiabatic index.
  double beta; // Vortex strength.
  double ux0; // Mean fluid velocity (x-direction).
  double uy0; // Mean fluid velocity (y-direction).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double L; // Domain size (every direction).
  double map_amp; // Amplitude of the sinusoidal map.
  int poly_order; // Polynomial order.
  double cfl_frac; // CFL coefficient.
  double t_end; // Final simulation time (one period of the mean flow).
  int num_frames; // Number of output frames.

  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct euler_wavy_vortex_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double pi = M_PI; // Pi.
  double gas_gamma = 1.4; // Adiabatic index.
  double beta = 5.0; // Vortex strength.
  double ux0 = 1.0; // Mean fluid velocity (x-direction).
  double uy0 = 1.0; // Mean fluid velocity (y-direction).

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
  int Ny = 64; // Cell count (y-direction).
  double L = 10.0; // Domain size (every direction).
  double map_amp = 0.5; // Amplitude of the sinusoidal map.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.
  double t_end = L / ux0; // Final simulation time (one period of the mean flow).
  int num_frames = 1; // Number of output frames.

  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct euler_wavy_vortex_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .beta = beta,
    .ux0 = ux0,
    .uy0 = uy0,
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
  struct euler_wavy_vortex_ctx *app = ctx;
  double x = xn[0], y = xn[1];
  double gas_gamma = app->gas_gamma, beta = app->beta, pi = app->pi, L = app->L;

  // Distance to the nearest image of the vortex center (the middle of the box).
  double dx = x - 0.5 * L - L * floor(x / L);
  double dy = y - 0.5 * L - L * floor(y / L);
  double rsq = dx * dx + dy * dy;

  // Isentropic vortex: p = rho^gas_gamma, with the temperature and the velocity of the vortex.
  double temp =
    1.0 - (gas_gamma - 1.0) * beta * beta * exp(1.0 - rsq) / (8.0 * gas_gamma * pi * pi);
  double rho = pow(temp, 1.0 / (gas_gamma - 1.0));
  double p = rho * temp;
  double swirl = beta * exp(0.5 * (1.0 - rsq)) / (2.0 * pi);
  double ux = app->ux0 - swirl * dy;
  double uy = app->uy0 + swirl * dx;

  // Set fluid mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * ux;
  fout[2] = rho * uy;
  fout[3] = 0.0;
  fout[4] = p / (gas_gamma - 1.0) + 0.5 * rho * (ux * ux + uy * uy);
}

// Non-orthogonal sinusoidal map of the box onto itself, periodic up to a translation over the
// domain size in each direction.
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct euler_wavy_vortex_ctx *app = ctx;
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

  struct euler_wavy_vortex_ctx ctx = create_ctx(); // Context for initialization functions.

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

  struct gkyl_vlasov_fluid_species fluid = {.equation = euler, .init = evalEulerInit, .ctx = &ctx};

  // Vlasov app (fluids and field).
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
    .species = {{.name = "euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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

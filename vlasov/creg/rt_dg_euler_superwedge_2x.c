// Mach 8 flow over a 15 degree ramp with the DG Euler solver on a mapped grid (2x), the HLLC flux
// and the characteristic slope limiter, the counterpart of moments/creg/rt_euler_superwedge.c,
// whose map, states and boundaries it takes. The channel [-0.1, 1] x [0, 0.55] has a ramp of angle
// theta = 15 degrees on its lower wall from x = 0, and the map y = eta + (1 - eta / 0.55) x
// tan(theta) for x > 0 keeps the lines of constant x straight; the evolved state is J [rho, rho u,
// E], with J the Jacobian of the map and the momentum in the Cartesian components. A Mach 8 flow,
// (rho, u, p) = (1, 8 sqrt(gamma), 1) with gamma = 1.4, fills x < -0.05 and enters a gas at rest
// with rho = p = 1e-5; both walls reflect and the edges in x copy. The limiter acts on the state
// without the Jacobian and keeps the cell averages of the evolved state. An oblique shock attaches
// to the foot of the ramp with a uniform state behind it. Exact values, derived from the
// oblique-shock relations tan(theta) = 2 cot(beta) (Mn^2 - 1) / (M^2 (gamma + cos(2 beta)) + 2), p2
// / p1 = 1 + 2 gamma (Mn^2 - 1) / (gamma + 1) and rho2 / rho1 = (gamma + 1) Mn^2 / ((gamma - 1)
// Mn^2 + 2) with Mn = M sin(beta) and M = 8: the shock angle beta = 20.860 degrees, p2 = 9.3013 and
// rho2 = 3.7126. The geometry of the DG solver is a C^1 cubic of the map, which rounds the foot of
// the ramp over the neighbouring cells, so the figures are read in 0.3 < x < 0.9. Figures of merit
// (serendipity p1, 100 x 50 cells, about 5450 steps): the line through the heights at which the
// pressure of the cells of a column crosses (1 + p2) / 2 has the angle 20.830 degrees; between the
// ramp and the shock, leaving out the three cells next to each, the pressure of the cells averages
// 9.3081 and lies in [9.3015, 9.3133], and the density averages 3.7147 and lies in [3.6749,
// 3.7228]; the density of the cells on the ramp averages 3.648. With twice the cells per direction
// and one value per cell instead of four, the finite-volume counterpart (HLLC flux) has the angle
// 20.834 degrees, the averages 9.3073 and 3.7180, and 3.575 on the ramp.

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

struct euler_superwedge_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double rhol; // Left fluid mass density.
  double ul; // Left fluid velocity.
  double pl; // Left fluid pressure.
  double rhor; // Right fluid mass density.
  double pr; // Right fluid pressure.
  double theta; // Wedge angle.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double xlower; // Lower edge of the domain (x-direction).
  double xloc; // Fluid boundary (x-direction).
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

struct euler_superwedge_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.
  double rhol = 1.0; // Left fluid mass density.
  double ul = 8.0 * sqrt(1.4); // Left fluid velocity.
  double pl = 1.0; // Left fluid pressure.
  double rhor = 1.0e-5; // Right fluid mass density.
  double pr = 1.0e-5; // Right fluid pressure.
  double theta = 15.0 * pi / 180.0; // Wedge angle.

  // Simulation parameters.
  int Nx = 100; // Cell count (x-direction).
  int Ny = 50; // Cell count (y-direction).
  double Lx = 1.1; // Domain size (x-direction).
  double Ly = 0.55; // Domain size (y-direction).
  double xlower = -0.1; // Lower edge of the domain (x-direction).
  double xloc = -0.05; // Fluid boundary (x-direction).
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

  struct euler_superwedge_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .rhol = rhol,
    .ul = ul,
    .pl = pl,
    .rhor = rhor,
    .pr = pr,
    .theta = theta,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
    .xlower = xlower,
    .xloc = xloc,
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
  struct euler_superwedge_ctx *app = ctx;
  double x = xn[0];
  double gas_gamma = app->gas_gamma;

  double rho = 0.0;
  double u = 0.0;
  double p = 0.0;

  if (x < app->xloc) {
    rho = app->rhol; // Fluid mass density (left).
    u = app->ul; // Fluid velocity (left).
    p = app->pl; // Fluid pressure (left).
  } else {
    rho = app->rhor; // Fluid mass density (right).
    p = app->pr; // Fluid pressure (right).
  }

  // Set fluid mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * u;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p / (gas_gamma - 1.0) + 0.5 * rho * u * u;
}

// Channel with a ramp on its lower wall from x = 0: physical coordinates (x, y) from
// computational coordinates (x, y), with the lines of constant x straight.
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct euler_superwedge_ctx *app = ctx;
  double x = zc[0], y = zc[1];

  double theta = app->theta;
  double Ly = app->Ly;

  xp[0] = x;
  xp[1] = y;

  if (x > 0.0) {
    double yb = tan(theta) * x;
    double a = (Ly - yb) / Ly;

    xp[1] = a * y + yb;
  }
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

  struct euler_superwedge_ctx ctx = create_ctx(); // Context for initialization functions.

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
    .limit_fluid = true,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {ctx.xlower, 0.0},
    .upper = {ctx.xlower + ctx.Lx, ctx.Ly},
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
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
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

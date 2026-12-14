// Double Mach reflection of a Mach 10 shock from a 30 degree ramp with the DG Euler solver on a
// mapped grid (2x), the HLLC flux and the characteristic slope limiter, the counterpart of
// moments/creg/rt_euler_ramp_dmr.c: the physical problem behind the test of P. Woodward and P.
// Colella (1984), "The numerical simulation of two-dimensional fluid flow with strong shocks",
// Journal of Computational Physics 54 (1): 115-173, who compute it in the frame of the ramp. The
// channel [-0.3, 1.3] x [0, 1.5] has a ramp of angle theta = 30 degrees on its lower wall from x =
// 0, and the map y = eta + (1 - eta / 1.5) x tan(theta) for x > 0 keeps the lines of constant x
// straight; the evolved state is J [rho, rho u, E], with J the Jacobian of the map and the momentum
// in the Cartesian components. A gas at rest with (rho, p) = (1.4, 1) and gamma = 1.4, of sound
// speed c1 = 1, lies ahead of a planar shock of Mach number M = 10 at x = -0.1. The state behind
// the shock, derived from the Rankine-Hugoniot relations rho2 / rho1 = (gamma + 1) M^2 / ((gamma -
// 1) M^2 + 2), p2 / p1 = 1 + 2 gamma (M^2 - 1) / (gamma + 1) and u2 = M c1 (1 - rho1 / rho2), is
// (rho, u, p) = (8, 8.25, 116.5). The floor, the ramp and the upper wall reflect, the inflow edge
// holds the state behind the shock (a fixed-function edge) and the outflow edge copies. The limiter
// acts on the state without the Jacobian and keeps the cell averages of the evolved state. The
// shock reaches the foot of the ramp at t = 0.01 and is at x = -0.1 + 10 t = 1 at t_end = 0.11
// (exact). The reflection has no exact solution: a reflected shock from the foot of the ramp with a
// second triple point on it, and a Mach stem on the ramp ahead of the incident shock. The geometry
// of the DG solver is a C^1 cubic of the map, which rounds the foot of the ramp over the
// neighbouring cells, so the figures are read away from it. Figures of merit (serendipity p1, 192 x
// 180 cells, 1145 steps): the density of the top row of cells falls through 4.7, the mean of the
// two sides of the shock, at x = 1.0029; that of the row of cells on the ramp at x = 1.1322, the
// foot of the Mach stem; the largest density of the cells with x > 0.5 is 16.65, at (0.888, 0.526),
// near the ramp; the cells of the inflow column keep the state behind the shock to round-off. With
// twice the cells per direction and one value per cell instead of four, the finite-volume
// counterpart (HLLC flux) has the shock at x = 1.0013, the Mach stem at x = 1.1333 and the largest
// density 18.25 at (0.910, 0.527); its density, averaged over the cells of this grid, differs by
// 0.60% of the mean density on average.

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

struct euler_ramp_dmr_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double rhor; // Fluid mass density ahead of the shock.
  double pr; // Fluid pressure ahead of the shock.
  double mach; // Mach number of the shock.
  double theta; // Ramp angle.

  // Derived physical quantities (using normalized code units).
  double cs; // Sound speed ahead of the shock.
  double us; // Speed of the shock.
  double rhol; // Fluid mass density behind the shock.
  double pl; // Fluid pressure behind the shock.
  double ul; // Fluid velocity behind the shock.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double xlower; // Lower edge of the domain (x-direction).
  double xloc; // Initial position of the shock (x-direction).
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

struct euler_ramp_dmr_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.
  double rhor = 1.4; // Fluid mass density ahead of the shock.
  double pr = 1.0; // Fluid pressure ahead of the shock.
  double mach = 10.0; // Mach number of the shock.
  double theta = 30.0 * pi / 180.0; // Ramp angle.

  // Derived physical quantities (using normalized code units).
  double cs = sqrt(gas_gamma * pr / rhor); // Sound speed ahead of the shock.
  double us = mach * cs; // Speed of the shock.
  double rhol = rhor * (gas_gamma + 1.0) * mach * mach /
                ((gas_gamma - 1.0) * mach * mach + 2.0); // Fluid mass density behind the shock.
  double pl = pr * (1.0 + 2.0 * gas_gamma * (mach * mach - 1.0) / (gas_gamma + 1.0)
                   ); // Fluid pressure behind the shock.
  double ul = us * (1.0 - rhor / rhol); // Fluid velocity behind the shock.

  // Simulation parameters.
  int Nx = 192; // Cell count (x-direction).
  int Ny = 180; // Cell count (y-direction).
  double Lx = 1.6; // Domain size (x-direction).
  double Ly = 1.5; // Domain size (y-direction).
  double xlower = -0.3; // Lower edge of the domain (x-direction).
  double xloc = -0.1; // Initial position of the shock (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.
  double t_end = 0.11; // Final simulation time.
  int num_frames = 1; // Number of output frames.

  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct euler_ramp_dmr_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .rhor = rhor,
    .pr = pr,
    .mach = mach,
    .theta = theta,
    .cs = cs,
    .us = us,
    .rhol = rhol,
    .pl = pl,
    .ul = ul,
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
  struct euler_ramp_dmr_ctx *app = ctx;
  double x = xn[0];
  double gas_gamma = app->gas_gamma;

  double rho = 0.0;
  double u = 0.0;
  double p = 0.0;

  if (x < app->xloc) {
    rho = app->rhol; // Fluid mass density (behind the shock).
    u = app->ul; // Fluid velocity (behind the shock).
    p = app->pl; // Fluid pressure (behind the shock).
  } else {
    rho = app->rhor; // Fluid mass density (ahead of the shock).
    p = app->pr; // Fluid pressure (ahead of the shock).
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
  struct euler_ramp_dmr_ctx *app = ctx;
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

  struct euler_ramp_dmr_ctx ctx = create_ctx(); // Context for initialization functions.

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

    .bcx = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_COPY}},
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

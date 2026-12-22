// Double Mach reflection of a relativistic Mach 10 shock from a 30 degree ramp with the DG special
// relativistic Euler solver on a mapped grid (2x), an ideal gas, the HLLC flux and the
// characteristic slope limiter: rt_dg_euler_ramp_dmr_2x.c for the special relativistic Euler
// equations, with the states of the relativistic double Mach reflection of W. Zhang and A. I.
// MacFadyen (2006), "RAM: A relativistic adaptive mesh refinement hydrodynamics code", Astrophys.
// J. Suppl. Ser. 164, 255. The channel [-0.3, 1.3] x [0, 1.5] has a ramp of angle
// theta = 30 degrees on its lower wall from x = 0, and the map
// y = eta + (1 - eta / 1.5) x tan(theta) for x > 0 keeps the lines of constant x straight; the
// evolved state is J [D, S_x, S_y, S_z, tau], with J the Jacobian of the map and the momentum in
// the Cartesian components. A gas at rest with (rho, p) = (1.4, 0.0025), rho the rest-frame mass
// density, and gas_gamma = 1.4, of sound speed c1 = 0.04984 (c_s^2 = gas_gamma p / (rho h),
// h = 1 + gas_gamma / (gas_gamma - 1) p / rho), lies ahead of a planar shock of speed
// V_s = 10 c1 = 0.49844 at x = -0.1. The state behind the shock, derived from the relativistic
// Rankine-Hugoniot conditions of the moving shock, is (rho, v, p) = (8.5635, 0.4247, 0.3808). The
// floor, the ramp and the upper wall reflect, the inflow edge holds the state behind the shock (a
// fixed-function edge) and the outflow edge copies. The limiter acts on the state without the
// Jacobian and keeps the cell averages of the evolved state. The shock reaches the foot of the ramp
// at t = 0.2006 and is at x = -0.1 + V_s t = 1 at t_end = 1.1 / V_s = 2.2069 (exact). The
// reflection has no exact solution: a reflected shock from the foot of the ramp with a second
// triple point on it, and a Mach stem on the ramp ahead of the incident shock. The geometry of the
// DG solver is a C^1 cubic of the map, which rounds the foot of the ramp over the neighbouring
// cells, so the figures are read away from it. Figures of merit (serendipity p1, 160 x 150 cells,
// 849 steps), from the cell averages of the primitive variables: the density of the top row of
// cells falls through 4.982, the mean of the two sides of the shock, at x = 1.0044; that of the row
// of cells on the ramp at x = 1.0856, the foot of the Mach stem; the largest density of the cells
// with x > 0.5 is 19.73, at (0.905, 0.539), near the ramp; the cells of the inflow column keep the
// state behind the shock to round-off (below 2e-14).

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

struct sr_euler_ramp_dmr_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double rhor; // Rest-frame mass density ahead of the shock.
  double pr; // Fluid pressure ahead of the shock.
  double mach; // Mach number of the shock.
  double theta; // Ramp angle.

  // Derived physical quantities (using normalized code units).
  double cs; // Sound speed ahead of the shock.
  double vs; // Speed of the shock.
  double rhol; // Rest-frame mass density behind the shock.
  double pl; // Fluid pressure behind the shock.
  double vl; // Fluid velocity behind the shock.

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

  struct gkyl_wv_eqn *sr_euler; // Equation object (for the conserved state of the primitives).
};

struct sr_euler_ramp_dmr_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.
  double rhor = 1.4; // Rest-frame mass density ahead of the shock.
  double pr = 0.0025; // Fluid pressure ahead of the shock.
  double mach = 10.0; // Mach number of the shock.
  double theta = 30.0 * pi / 180.0; // Ramp angle.

  // Derived physical quantities (using normalized code units).
  double hr = 1.0 + gas_gamma * pr / ((gas_gamma - 1.0) * rhor); // Specific enthalpy (ahead).
  double cs = sqrt(gas_gamma * pr / (rhor * hr)); // Sound speed ahead of the shock.
  double vs = mach * cs; // Speed of the shock.
  // The state behind the shock, from the relativistic Rankine-Hugoniot conditions of a shock of
  // speed vs = 10 cs into the gas ahead of it.
  double rhol = 8.5635459181381783; // Rest-frame mass density behind the shock.
  double pl = 0.38076591923751602; // Fluid pressure behind the shock.
  double vl = 0.4246701497151828; // Fluid velocity behind the shock.

  // Simulation parameters.
  int Nx = 160; // Cell count (x-direction).
  int Ny = 150; // Cell count (y-direction).
  double Lx = 1.6; // Domain size (x-direction).
  double Ly = 1.5; // Domain size (y-direction).
  double xlower = -0.3; // Lower edge of the domain (x-direction).
  double xloc = -0.1; // Initial position of the shock (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.
  double t_end = (1.0 - xloc) / vs; // Final simulation time (the shock at x = 1).
  int num_frames = 1; // Number of output frames.

  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_euler_ramp_dmr_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .rhor = rhor,
    .pr = pr,
    .mach = mach,
    .theta = theta,
    .cs = cs,
    .vs = vs,
    .rhol = rhol,
    .pl = pl,
    .vl = vl,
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
evalSREulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sr_euler_ramp_dmr_ctx *app = ctx;
  double x = xn[0];

  double rho = 0.0;
  double v = 0.0;
  double p = 0.0;

  if (x < app->xloc) {
    rho = app->rhol; // Rest-frame mass density (behind the shock).
    v = app->vl; // Fluid velocity (behind the shock).
    p = app->pl; // Fluid pressure (behind the shock).
  } else {
    rho = app->rhor; // Rest-frame mass density (ahead of the shock).
    p = app->pr; // Fluid pressure (ahead of the shock).
  }

  // Conserved state [D, S_x, S_y, S_z, tau].
  double W = 1.0 / sqrt(1.0 - v * v); // Lorentz factor.
  double u[3] = {W * v, 0.0, 0.0}; // Spatial four-velocity.
  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, p / rho, u, fout);
}

// Channel with a ramp on its lower wall from x = 0: physical coordinates (x, y) from
// computational coordinates (x, y), with the lines of constant x straight.
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct sr_euler_ramp_dmr_ctx *app = ctx;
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

  struct sr_euler_ramp_dmr_ctx ctx = create_ctx(); // Context for initialization functions.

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
    .limit_fluid = true,

    .bcx = {.lower = {.type = GKYL_SPECIES_FIXED_FUNC}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  // Vlasov app (fluid, no field).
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

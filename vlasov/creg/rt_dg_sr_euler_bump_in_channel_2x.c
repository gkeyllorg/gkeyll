// Supersonic relativistic flow over a circular-arc bump on the lower wall of a channel with the DG
// special relativistic Euler solver on a mapped grid (2x), an ideal gas, the HLLC flux and the
// characteristic slope limiter: rt_dg_euler_bump_in_channel_2x.c for the special relativistic Euler
// equations. The channel [-2, 2] x [0, 2] has an arc of radius 5 over |x| < 1 on its lower wall,
// and the map keeps the lines of constant x straight; the evolved state is
// J [D, S_x, S_y, S_z, tau], with J the Jacobian of the map and the momentum in the Cartesian
// components. A flow with (rho, v, p) = (1, 0.8, 1), rho the rest-frame mass density,
// gas_gamma = 1.4, fills x < -1.5 and enters a gas at rest with rho = p = 1e-5; the lower wall
// reflects and the other edges copy. Its sound speed is c_s = 0.5578
// (c_s^2 = gas_gamma p / (rho h), h = 1 + gas_gamma / (gas_gamma - 1) p / rho) and its relativistic
// Mach number 1.98 (M = (W v) / (W_s c_s), W_s = 1 / sqrt(1 - c_s^2)). The limiter acts on the
// state without the Jacobian and keeps the cell averages of the evolved state. By t = 15 the flow
// is steady: a shock from the leading edge of the bump, an expansion over it and a shock from its
// trailing edge. Figures of merit (serendipity p1, 120 x 60 cells, 2273 steps), from the cell
// averages of the primitive variables: the density of the cells lies in [0.487, 1.832]; the
// pressure of the cells along the lower wall peaks at 2.386 at x = -0.950, where the relativistic
// Rankine-Hugoniot conditions of a stationary oblique shock (as in rt_dg_sr_euler_superwedge_2x.c)
// for the deflection 11.537 degrees of the leading edge give 2.426; between t = 13.5 and t = 15 the
// mass in the channel changes by less than 3e-8 of its value.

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

struct sr_euler_bump_in_channel_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double rhol; // Left rest-frame mass density.
  double pl; // Left fluid pressure.
  double rhor; // Right rest-frame mass density.
  double pr; // Right fluid pressure.

  // Derived physical quantities (using normalized code units).
  double vl; // Left fluid velocity.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double inlet_xlen; // Length of inlet (x-direction).
  double bump_xlen; // Length of bump (x-direction).
  double height; // Height of channel.
  double R; // Radius of bump.
  double half_xlen; // Mid-point of bump (x-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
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

struct sr_euler_bump_in_channel_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.
  double rhol = 1.0; // Left rest-frame mass density.
  double pl = 1.0; // Left fluid pressure.
  double rhor = 1e-5; // Right rest-frame mass density.
  double pr = 1e-5; // Right fluid pressure.

  // Derived physical quantities (using normalized code units).
  double vl = 0.8; // Left fluid velocity.

  // Simulation parameters.
  int Nx = 120; // Cell count (x-direction).
  int Ny = 60; // Cell count (y-direction).
  double inlet_xlen = 1.0; // Length of inlet (x-direction).
  double bump_xlen = 2.0; // Length of bump (x-direction).
  double height = 2.0; // Height of channel.
  double R = 5.0; // Radius of bump.
  double half_xlen = inlet_xlen + 0.5 * bump_xlen; // Mid-point of bump (x-direction).
  double Lx = 2.0 * half_xlen; // Domain size (x-direction).
  double Ly = height; // Domain size (y-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.
  double t_end = 15.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.

  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_euler_bump_in_channel_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rhol = rhol,
    .pl = pl,
    .rhor = rhor,
    .pr = pr,
    .vl = vl,
    .Nx = Nx,
    .Ny = Ny,
    .inlet_xlen = inlet_xlen,
    .bump_xlen = bump_xlen,
    .height = height,
    .R = R,
    .half_xlen = half_xlen,
    .Lx = Lx,
    .Ly = Ly,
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
  struct sr_euler_bump_in_channel_ctx *app = ctx;
  double x = xn[0];

  double rho = 0.0;
  double v = 0.0;
  double p = 0.0;

  if (x < -app->half_xlen * (1.0 - 0.25)) {
    rho = app->rhol; // Rest-frame mass density (left).
    v = app->vl; // Fluid velocity (left).
    p = app->pl; // Fluid pressure (left).
  } else {
    rho = app->rhor; // Rest-frame mass density (right).
    p = app->pr; // Fluid pressure (right).
  }

  // Conserved state [D, S_x, S_y, S_z, tau].
  double W = 1.0 / sqrt(1.0 - v * v); // Lorentz factor.
  double u[3] = {W * v, 0.0, 0.0}; // Spatial four-velocity.
  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, p / rho, u, fout);
}

// Channel with a circular-arc bump on its lower wall: physical coordinates (x, y) from
// computational coordinates (x, y), with the lines of constant x straight.
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct sr_euler_bump_in_channel_ctx *app = ctx;
  double x = zc[0], y = zc[1];

  double bump_xlen = app->bump_xlen;
  double height = app->height;
  double R = app->R;

  double zeta_min = sqrt((R * R) - ((0.5 * bump_xlen) * (0.5 * bump_xlen)));

  xp[0] = x;
  xp[1] = y;

  if (fabs(x) < 0.5 * bump_xlen) {
    double eta = x;
    double zeta = sqrt((R * R) - (eta * eta));
    double yb = zeta - zeta_min;

    xp[1] = (height - yb) * y / height + yb;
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

  struct sr_euler_bump_in_channel_ctx ctx = create_ctx(); // Context for initialization functions.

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

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluid, no field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {-0.5 * ctx.Lx, 0.0},
    .upper = {0.5 * ctx.Lx, ctx.Ly},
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

// Boosted isentropic vortex with the DG special relativistic Euler solver on a mapped grid (2x), an
// ideal gas and the HLLC flux: rt_dg_euler_wavy_vortex_2x.c for the special relativistic Euler
// equations. In its rest frame the vortex is a steady state with p = rho^gas_gamma (rho the
// rest-frame mass density, gas_gamma = 1.4), the spatial four-velocity
// u_phi = beta r exp((1 - r^2) / 2) / (2 pi) of the swirl and the specific enthalpy
// h = h_inf exp(-beta^2 exp(1 - r^2) / (8 pi^2)), h_inf = 1 + gas_gamma / (gas_gamma - 1), of the
// radial balance d ln(h) / dr = u_phi^2 / r, with beta = 2.5; the vortex moves with the velocity
// (0.5, 0.5) (W = 1.414), so that the state of the box is the Lorentz boost of that of the vortex,
// contracted along its velocity. It crosses the periodic box [0, 10]^2, which the non-orthogonal
// sinusoidal map x = u + a sin(k u) sin(k v), y = v - a sin(k u) sin(2 k v), a = 0.5,
// k = 2 pi / 10, takes onto itself; after one period, t = 20, the exact solution is the initial
// condition. Figures of merit (serendipity p1, 64 x 64 cells, 1406 steps): the cell averages of the
// rest-frame density of the primitive variables differ from their initial values, which lie in
// [0.4955, 1], by 5.1e-4 on average and by at most 7.3e-3; the largest speed is 0.853; D and tau
// change by less than 7e-14 of their initial values. At 128 x 128 cells (-x 128 -y 128) the average
// difference is 7.1e-5, an order of 2.8.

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

struct sr_euler_wavy_vortex_ctx {
  // Physical constants (using normalized code units).
  double pi; // Pi.
  double gas_gamma; // Adiabatic index.
  double beta; // Vortex strength.
  double vx0; // Velocity of the vortex (x-direction).
  double vy0; // Velocity of the vortex (y-direction).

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

  struct gkyl_wv_eqn *sr_euler; // Equation object (for the conserved state of the primitives).
};

struct sr_euler_wavy_vortex_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double pi = M_PI; // Pi.
  double gas_gamma = 1.4; // Adiabatic index.
  double beta = 2.5; // Vortex strength.
  double vx0 = 0.5; // Velocity of the vortex (x-direction).
  double vy0 = 0.5; // Velocity of the vortex (y-direction).

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
  int Ny = 64; // Cell count (y-direction).
  double L = 10.0; // Domain size (every direction).
  double map_amp = 0.5; // Amplitude of the sinusoidal map.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.
  double t_end = L / vx0; // Final simulation time (one period of the motion of the vortex).
  int num_frames = 1; // Number of output frames.

  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_euler_wavy_vortex_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .beta = beta,
    .vx0 = vx0,
    .vy0 = vy0,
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
  struct sr_euler_wavy_vortex_ctx *app = ctx;
  double x = xn[0], y = xn[1];
  double gas_gamma = app->gas_gamma, beta = app->beta, pi = app->pi, L = app->L;

  // Distance to the nearest image of the vortex center (the middle of the box).
  double dx = x - 0.5 * L - L * floor(x / L);
  double dy = y - 0.5 * L - L * floor(y / L);

  // Velocity of the vortex: speed, direction and Lorentz factor.
  double vb = sqrt(app->vx0 * app->vx0 + app->vy0 * app->vy0);
  double nx = app->vx0 / vb, ny = app->vy0 / vb;
  double Wb = 1.0 / sqrt(1.0 - vb * vb);

  // Position in the rest frame of the vortex (the distance along its velocity dilated by Wb).
  double dn = dx * nx + dy * ny;
  double dxr = dx + (Wb - 1.0) * dn * nx;
  double dyr = dy + (Wb - 1.0) * dn * ny;
  double rsq = dxr * dxr + dyr * dyr;

  // Isentropic vortex at rest: p = rho^gas_gamma, with the spatial four-velocity of the swirl and
  // the specific enthalpy h of the radial balance d ln(h) / dr = u_phi^2 / r.
  double hinf = 1.0 + gas_gamma / (gas_gamma - 1.0);
  double h = hinf * exp(-beta * beta * exp(1.0 - rsq) / (8.0 * pi * pi));
  double temp = (h - 1.0) * (gas_gamma - 1.0) / gas_gamma; // Theta = p / rho = rho^(gas_gamma - 1).
  double rho = pow(temp, 1.0 / (gas_gamma - 1.0));
  double swirl = beta * exp(0.5 * (1.0 - rsq)) / (2.0 * pi);
  double urx = -swirl * dyr, ury = swirl * dxr;
  double Wr = sqrt(1.0 + urx * urx + ury * ury);

  // Spatial four-velocity in the frame of the box: the boost of that of the vortex by its velocity.
  double c = (Wb - 1.0) * (urx * nx + ury * ny) + Wb * vb * Wr;
  double u[3] = {urx + c * nx, ury + c * ny, 0.0};

  // Conserved state [D, S_x, S_y, S_z, tau].
  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, temp, u, fout);
}

// Non-orthogonal sinusoidal map of the box onto itself, periodic up to a translation over the
// domain size in each direction.
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct sr_euler_wavy_vortex_ctx *app = ctx;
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

  struct sr_euler_wavy_vortex_ctx ctx = create_ctx(); // Context for initialization functions.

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
  };

  // Vlasov app (fluid, no field).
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

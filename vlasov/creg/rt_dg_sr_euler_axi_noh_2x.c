// Relativistic Noh implosion on a thin polar wedge with the DG special relativistic Euler solver
// (2x), an ideal gas, the HLLC flux and the characteristic slope limiter: rt_dg_euler_axi_noh_2x.c
// for the special relativistic Euler equations. The computational coordinates (r, theta) on
// [0.01, 1.01] x [-0.05, 0.05] are mapped to x = r cos(theta), y = r sin(theta); the inner edge
// reflects, the outer edge copies and the edges in theta are wedge boundaries, whose ghost cells
// take the state of the opposite edge with the momentum rotated by 0.1. The evolved state is
// J [D, S_x, S_y, S_z, tau], with J the Jacobian of the map and the momentum in the Cartesian
// components. A gas with rho = 1, p = 1e-6, rho the rest-frame mass density, and gas_gamma = 5/3
// moves toward the axis at the speed v = 0.9 (W = 2.294), to t_end = 0.5. The limiter acts on the
// state without the Jacobian, in the frames of the centers of the cells. Exact solution without the
// inner wall, for p = 0 (the reflection of a cold flow from a wall, J. M. Marti & E. Muller (2003),
// "Numerical hydrodynamics in special relativity", Living Rev. Relativ. 6, 7, with the density of
// the converging flow): ahead of the shock the rest-frame density is rho_0 (1 + v t / r); the shock
// moves at V_s = (gas_gamma - 1) W v / (W + 1) = 0.4179, to r = 0.2089, and meets the density
// rho_1 = rho_0 (1 + v / V_s) = 3.154; behind it the gas is at rest with the density
// rho_2 = rho_1 (gas_gamma W + 1) / (gas_gamma - 1) = 22.82 and the pressure
// (gas_gamma - 1) rho_2 (W - 1) = 19.69. The wall at r = 0.01 makes it approximate behind the
// shock; ahead of the shock rho_0 (1 + v t / r) stays exact in r < 0.55, which the copy edge has
// not reached. The projection of the momentum of the radial inflow on the cells, which span 0.05 in
// angle, lowers its kinetic energy in favor of its internal energy: the initial cell averages have
// p = 2.97e-4 and v = 0.89986. Figures of merit (serendipity p1, 128 x 2 cells, 2154 steps), with
// ring values the area-weighted means of the cell averages of the primitive variables over the
// cells of a radius: the ring density rises through 12.99, the mean of the two sides of the shock,
// at r = 0.2139; in 0.05 < r < 0.15 the ring densities average 22.14 and lie in [21.83, 22.28], and
// the pressure averages 19.30; the ring at the wall has the density 17.07; the L1 error of the ring
// densities in r < 0.35 against the exact solution is 6.2%, and in 0.25 < r < 0.35 they differ from
// rho_0 (1 + v t / r) by at most 0.0136; the expansions of D and tau of the two cells at one radius
// differ by less than 2e-8 of their largest value.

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

struct sr_euler_axi_noh_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double rho0; // Rest-frame mass density.
  double v0; // Inward radial fluid speed.
  double p0; // Fluid pressure.
  double theta; // Wedge angle.

  // Simulation parameters.
  int Nr; // Cell count (radial direction).
  int Ntheta; // Cell count (angular direction).
  double rmin; // Inner radius of the domain.
  double Lr; // Domain size (radial direction).
  double Ltheta; // Domain size (angular direction).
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

struct sr_euler_axi_noh_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double rho0 = 1.0; // Rest-frame mass density.
  double v0 = 0.9; // Inward radial fluid speed.
  double p0 = 1.0e-6; // Fluid pressure.
  double theta = 0.1; // Wedge angle.

  // Simulation parameters.
  int Nr = 128; // Cell count (radial direction).
  int Ntheta = 2; // Cell count (angular direction).
  double rmin = 0.01; // Inner radius of the domain.
  double Lr = 1.0; // Domain size (radial direction).
  double Ltheta = theta; // Domain size (angular direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.
  double t_end = 0.5; // Final simulation time.
  int num_frames = 1; // Number of output frames.

  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_euler_axi_noh_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rho0 = rho0,
    .v0 = v0,
    .p0 = p0,
    .theta = theta,
    .Nr = Nr,
    .Ntheta = Ntheta,
    .rmin = rmin,
    .Lr = Lr,
    .Ltheta = Ltheta,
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
  struct sr_euler_axi_noh_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double r = sqrt(x * x + y * y);

  // Uniform gas moving toward the axis.
  double rho = app->rho0;
  double p = app->p0;
  double W = 1.0 / sqrt(1.0 - app->v0 * app->v0); // Lorentz factor.

  // Conserved state [D, S_x, S_y, S_z, tau].
  double u[3] = {-W * app->v0 * x / r, -W * app->v0 * y / r, 0.0}; // Spatial four-velocity.
  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, p / rho, u, fout);
}

// Polar map: physical coordinates (x, y) from computational coordinates (r, theta).
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  double r = zc[0], theta = zc[1];

  xp[0] = r * cos(theta);
  xp[1] = r * sin(theta);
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

  struct sr_euler_axi_noh_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);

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

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluid, no field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {ctx.rmin, -0.5 * ctx.Ltheta},
    .upper = {ctx.rmin + ctx.Lr, 0.5 * ctx.Ltheta},
    .cells = {NR, NTHETA},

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
            {.lower = GKYL_TOPOLOGY_WEDGE, .upper = GKYL_TOPOLOGY_WEDGE},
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

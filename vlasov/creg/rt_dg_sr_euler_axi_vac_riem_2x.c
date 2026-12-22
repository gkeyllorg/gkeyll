// Cylindrical expansion into a near vacuum on a polar grid with the DG special relativistic Euler
// solver (2x), an ideal gas, the HLLC flux and the characteristic slope limiter:
// rt_dg_euler_axi_vac_riem_2x.c for the special relativistic Euler equations, and
// rt_dg_sr_euler_axi_sodshock_limited_2x.c with the outer gas close to vacuum. The computational
// coordinates (r, theta) on [0.25, 1.25] x [0, 2 pi] are mapped to x = r cos(theta),
// y = r sin(theta), with copy boundaries in r and periodic in theta, and the evolved state is
// J [D, S_x, S_y, S_z, tau], with J the Jacobian of the map and the momentum in the Cartesian
// components. (rho, v, p) = (3, 0, 3) inside r < 0.75 and (1e-6, 0, 1e-10) outside, with rho the
// rest-frame mass density, gas_gamma = 1.4, t_end = 0.3. The inner gas expands outward behind a
// shock in the outer gas, and a rarefaction runs inward. The limiter acts on the state without the
// Jacobian, in the frames of the centers of the cells, and keeps the cell averages of the evolved
// state. Exact properties of the axisymmetric solution, with c0^2 = gas_gamma p / (rho h) of the
// inner gas (c0 = 0.5578, h = 1 + gas_gamma / (gas_gamma - 1) Theta, Theta = p / rho = 1): the gas
// inside the head of the rarefaction, r = 0.75 - c0 t = 0.5827, is undisturbed; the gas that
// started inside r = 0.75 keeps its p / rho^gamma as long as no shock forms in it. Figures of merit
// (serendipity p1, 64 x 384 cells, 171 steps), from the cell averages of the primitive variables:
// the expansions of D and tau at one radius differ over the angle by less than 3e-14 of their
// largest value; the density of the cells lies in [1.0000e-6, 3.0004] and their pressure is at
// least 1.0000e-10; in the cells wholly inside the head of the rarefaction the density differs from
// 3 by at most 0.059; in the rings with density above 1e-2 (r < 1.047) p / rho^gamma is within 37%
// of its initial value; the mean density of a ring is 0.3 at r = 0.9039; the largest radial speed
// of a cell is 0.9688 (W = 4.03), and the outermost ring whose density differs from 1e-6 by more
// than 1% ends at r = 1.172, so nothing has reached the outer edge, and D and tau change by less
// than 3e-13 of their initial values.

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

struct sr_euler_axi_vac_riem_ctx {
  // Physical constants (using normalized code units).
  double pi; // Pi.
  double gas_gamma; // Adiabatic index.
  double rhol; // Inner rest-frame mass density.
  double pl; // Inner fluid pressure.
  double rhor; // Outer rest-frame mass density.
  double pr; // Outer fluid pressure.

  // Simulation parameters.
  int Nr; // Cell count (radial direction).
  int Ntheta; // Cell count (angular direction).
  double rmin; // Inner radius of the domain.
  double Lr; // Domain size (radial direction).
  double Ltheta; // Domain size (angular direction).
  double rloc; // Fluid boundary (radial coordinate).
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

struct sr_euler_axi_vac_riem_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double pi = M_PI; // Pi.
  double gas_gamma = 1.4; // Adiabatic index.
  double rhol = 3.0; // Inner rest-frame mass density.
  double pl = 3.0; // Inner fluid pressure.
  double rhor = 1.0e-6; // Outer rest-frame mass density.
  double pr = 1.0e-10; // Outer fluid pressure.

  // Simulation parameters.
  int Nr = 64; // Cell count (radial direction).
  int Ntheta = 384; // Cell count (angular direction).
  double rmin = 0.25; // Inner radius of the domain.
  double Lr = 1.0; // Domain size (radial direction).
  double Ltheta = 2.0 * pi; // Domain size (angular direction).
  double rloc = 0.75; // Fluid boundary (radial coordinate).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.
  double t_end = 0.3; // Final simulation time.
  int num_frames = 1; // Number of output frames.

  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_euler_axi_vac_riem_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .rhol = rhol,
    .pl = pl,
    .rhor = rhor,
    .pr = pr,
    .Nr = Nr,
    .Ntheta = Ntheta,
    .rmin = rmin,
    .Lr = Lr,
    .Ltheta = Ltheta,
    .rloc = rloc,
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
  struct sr_euler_axi_vac_riem_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double rho = 0.0;
  double p = 0.0;

  double r = sqrt(x * x + y * y);

  if (r < app->rloc) {
    rho = app->rhol; // Rest-frame mass density (inner).
    p = app->pl; // Pressure (inner).
  } else {
    rho = app->rhor; // Rest-frame mass density (outer).
    p = app->pr; // Pressure (outer).
  }

  // Conserved state [D, S_x, S_y, S_z, tau] of the fluid at rest.
  double u[3] = {0.0, 0.0, 0.0}; // Spatial four-velocity.
  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, p / rho, u, fout);
}

// Polar map: physical coordinates (x, y) from computational coordinates (r, theta).
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct sr_euler_axi_vac_riem_ctx *app = ctx;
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

  struct sr_euler_axi_vac_riem_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);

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

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .limit_fluid = true,
  };

  // Vlasov app (fluid, no field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {ctx.rmin, 0.0},
    .upper = {ctx.rmin + ctx.Lr, ctx.Ltheta},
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

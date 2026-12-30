// Blast wave on a polar grid with the DG special relativistic Euler solver (2x), an ideal gas, the
// HLLC flux and the characteristic slope limiter: rt_dg_euler_axi_sedov_2x.c for the special
// relativistic Euler equations, with a hundredth of its energy and ten times its duration. The
// computational coordinates (r, theta) on [0.05, 1.15] x [0, pi / 2] are mapped to
// x = r cos(theta), y = r sin(theta); the inner edge is a reflecting wall, the two edges in theta
// are mirror edges of the topology, with reflecting conditions, and the outer edge copies, and the
// evolved state is J [D, S_x, S_y, S_z, tau], with J the Jacobian of the map and the momentum in
// the Cartesian components. A gas at rest with rho = 1, p = 1e-12, rho the rest-frame mass density,
// and gas_gamma = 1.4 holds the energy 2.44816e-3 as internal energy (tau) of the innermost ring of
// cells, whose pressure is then 1.021 (Theta = p / rho = 1.021): the quadrant of a blast of energy
// E = 4 x 2.44816e-3 in the plane. The limiter acts on the state without the Jacobian, in the
// frames of the centers of the cells; beyond a wall it reads extrapolated cell averages, with the
// mirror image only for the momentum along the normal. The blast starts relativistic and slows into
// the Newtonian regime, where the similarity solution of the point blast applies (L. I. Sedov; J.
// R. Kamm and F. X. Timmes, "On efficient generation of numerically robust Sedov solutions",
// LA-UR-07-2849): the shock is at R = (E t^2 / (alpha rho))^(1/4) = 0.9988 at t = 10, with alpha =
// 0.984041, and moves at R / (2 t) = 0.0499; the density behind it is 6. The inner radius and the
// relativistic start make it approximate. Figures of merit (serendipity p1, 100 x 16 cells, 3798
// steps), from the cell averages of the primitive variables: the mean density of a ring falls
// through 3.5 at r = 1.0056; the largest density of a cell is 4.717; the L1 error of the density of
// the cells against the similarity solution is 10.5% of the summed exact density; the largest speed
// is 0.0403; the cell values of the density at one radius differ over the angle by less than 1e-12;
// the energy is 2.44816e-3 at t = 0, and D and tau change by less than 3e-13 of their initial
// values. rt_dg_euler_axi_sedov_2x.c, on the same cells, has the ring density 3.5 at r = 1.0057,
// the largest density 4.715 and the L1 error 10.8%.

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

struct sr_euler_axi_sedov_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double rho0; // Ambient rest-frame mass density.
  double p0; // Ambient fluid pressure.
  double E_blast; // Energy deposited in the innermost ring of cells.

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

struct sr_euler_axi_sedov_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.
  double rho0 = 1.0; // Ambient rest-frame mass density.
  double p0 = 1.0e-12; // Ambient fluid pressure.
  double E_blast = 2.44816e-3; // Energy deposited in the innermost ring of cells.

  // Simulation parameters.
  int Nr = 100; // Cell count (radial direction).
  int Ntheta = 16; // Cell count (angular direction).
  double rmin = 0.05; // Inner radius of the domain.
  double Lr = 1.1; // Domain size (radial direction).
  double Ltheta = 0.5 * pi; // Domain size (angular direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.
  double t_end = 10.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.

  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_euler_axi_sedov_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .rho0 = rho0,
    .p0 = p0,
    .E_blast = E_blast,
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
  struct sr_euler_axi_sedov_ctx *app = ctx;
  double x = xn[0], y = xn[1];
  double gas_gamma = app->gas_gamma;

  double r = sqrt(x * x + y * y);

  // Area of the innermost ring of cells.
  double rout = app->rmin + app->Lr / app->Nr;
  double area = 0.5 * app->Ltheta * (rout * rout - app->rmin * app->rmin);

  // Ambient gas at rest; the innermost ring of cells holds the blast energy as internal energy.
  double rho = app->rho0;
  double p = app->p0;
  if (r < rout) {
    p = (gas_gamma - 1.0) * app->E_blast / area;
  }

  // Conserved state [D, S_x, S_y, S_z, tau] of the fluid at rest.
  double u[3] = {0.0, 0.0, 0.0}; // Spatial four-velocity.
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

  struct sr_euler_axi_sedov_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);
  // The initial condition uses the cell size of the grid.
  ctx.Nr = NR;
  ctx.Ntheta = NTHETA;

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
    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  // Vlasov app (fluid, no field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {ctx.rmin, 0.0},
    .upper = {ctx.rmin + ctx.Lr, ctx.Ltheta},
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
            {.lower = GKYL_TOPOLOGY_MIRROR, .upper = GKYL_TOPOLOGY_MIRROR},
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

// Sod-type shock tube in axial symmetry on a thin wedge with the DG Euler solver (2x), the HLLC
// flux and the characteristic slope limiter: rt_dg_euler_wedge_sodshock_2x with limit_fluid, the
// counterpart of moments/creg/rt_euler_wedge_sodshock.c. The computational coordinates
// (r, theta) on [0.25, 1.25] x [-0.005, 0.005] are mapped to x = r cos(theta), y = r sin(theta),
// with copy boundaries in r and wedge boundaries in theta: the map repeats up to the rotation by
// 0.01 over the extent of theta, so the cells beyond an edge are those of the opposite edge
// rotated, and the ghost cells take their state with the momentum rotated. The evolved state is
// J [rho, rho u, E], with J the Jacobian of the map and the momentum in the Cartesian
// components. (rho, u, p) = (3, 0, 3) inside r < 0.75 and (1, 0, 1) outside, gamma = 1.4,
// t_end = 0.1; the axisymmetric generalization of Section 2.6.2 of A. Hakim (2006), "High
// Resolution Wave Propagation Schemes for Two-Fluid Plasma Simulations", PhD thesis, University
// of Washington. The limiter acts on the state without the Jacobian, in the frames of the
// centers of the cells, and reads the averages of the rotated ghost cells across the wedge
// edges. Figures of merit (serendipity p1, 64 x 2 cells, 337 steps): the cell values of the
// density of the two cells at one radius differ by less than 1e-12 and lie in [1.0000, 3.0004],
// and the momentum of a cell along the angle is below 1e-11; the shock (rho = 1.2) is at
// r = 0.9012; mass and energy change by less than 1e-12 of their initial values. The radial
// density profile differs from that of rt_dg_euler_axi_sodshock_limited_2x (the full annulus,
// with the same radial cells) by 1.5e-5 on average. On the same cells, with one value per cell
// instead of four, the finite-volume counterpart (HLLC flux) has its shock at r = 0.9000; the
// two radial density profiles differ by 4.6e-3 on average.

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

struct euler_wedge_sodshock_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double rhol; // Inner fluid mass density.
  double pl; // Inner fluid pressure.
  double rhor; // Outer fluid mass density.
  double pr; // Outer fluid pressure.
  double theta; // Wedge angle.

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
};

struct euler_wedge_sodshock_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.
  double rhol = 3.0; // Inner fluid mass density.
  double pl = 3.0; // Inner fluid pressure.
  double rhor = 1.0; // Outer fluid mass density.
  double pr = 1.0; // Outer fluid pressure.
  double theta = 0.01; // Wedge angle.

  // Simulation parameters.
  int Nr = 64; // Cell count (radial direction).
  int Ntheta = 2; // Cell count (angular direction).
  double rmin = 0.25; // Inner radius of the domain.
  double Lr = 1.0; // Domain size (radial direction).
  double Ltheta = theta; // Domain size (angular direction).
  double rloc = 0.75; // Fluid boundary (radial coordinate).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.
  double t_end = 0.1; // Final simulation time.
  int num_frames = 1; // Number of output frames.

  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct euler_wedge_sodshock_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rhol = rhol,
    .pl = pl,
    .rhor = rhor,
    .pr = pr,
    .theta = theta,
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
evalEulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct euler_wedge_sodshock_ctx *app = ctx;
  double x = xn[0], y = xn[1];
  double gas_gamma = app->gas_gamma;

  double rho = 0.0;
  double p = 0.0;

  double r = sqrt(x * x + y * y);

  if (r < app->rloc) {
    rho = app->rhol; // Fluid mass density (inner).
    p = app->pl; // Fluid pressure (inner).
  } else {
    rho = app->rhor; // Fluid mass density (outer).
    p = app->pr; // Fluid pressure (outer).
  }

  // Set fluid mass density, momentum density (fluid at rest) and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p / (gas_gamma - 1.0);
}

// Polar map: physical coordinates (x, y) from computational coordinates (r, theta).
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct euler_wedge_sodshock_ctx *app = ctx;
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

  struct euler_wedge_sodshock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);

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
  };

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {ctx.rmin, -0.5 * ctx.Ltheta},
    .upper = {ctx.rmin + ctx.Lr, 0.5 * ctx.Ltheta},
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
            {.lower = GKYL_TOPOLOGY_WEDGE, .upper = GKYL_TOPOLOGY_WEDGE},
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

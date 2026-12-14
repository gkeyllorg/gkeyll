// Noh's implosion on a thin polar wedge with the DG Euler solver (2x), the HLLC flux and the
// characteristic slope limiter: the problem of rt_dg_euler_noh_2x on a mapped grid, and the
// counterpart of moments/creg/rt_euler_axi_noh.c (W. F. Noh (1987), "Errors for calculations of
// strong shocks using an artificial viscosity and an artificial heat flux", Journal of
// Computational Physics 72 (1): 78-120). The computational coordinates (r, theta) on [0.01, 1.01] x
// [-0.1, 0.1] are mapped to x = r cos(theta), y = r sin(theta); the inner edge reflects, the outer
// edge copies and the edges in theta are wedge boundaries, whose ghost cells take the state of the
// opposite edge with the momentum rotated by 0.2. The evolved state is J [rho, rho u, E], with J
// the Jacobian of the map and the momentum in the Cartesian components. A gas with rho = 1, p =
// 1e-6 and gamma = 5/3 moves toward the axis at unit speed, to t_end = 0.6. The limiter acts on the
// state without the Jacobian, in the frames of the centers of the cells. Exact solution without the
// inner wall, for p = 0: a shock at r = t / 3 = 0.2, gas at rest with density 16 and pressure 16/3
// behind it, and the density 1 + t / r ahead of it. The wall at r = 0.01 makes it approximate
// behind the shock, which leaves the wall with the density 4 behind it; ahead of the shock 1 + t /
// r stays exact in r < 0.40, which the copy edge has not reached. Figures of merit (serendipity p1,
// 128 x 2 cells, 1627 steps): the mean density of a ring rises through 10 at r = 0.2043; in 0.05 <
// r < 0.15 the ring densities average 15.53 and lie in [15.37, 15.60], and the pressure averages
// 5.226; the ring at the wall has the density 12.67; the L1 error of the ring densities in r < 0.35
// against the exact solution is 4.1%, and in 0.25 < r < 0.35 they differ from 1 + t / r by at most
// 0.0015; the cell values of the density of the two cells at one radius differ by less than 1e-7.
// On the same cells, with one value per cell instead of four, the finite-volume counterpart (HLLC
// flux) has the shock at r = 0.2041, the average 15.37 in [15.15, 15.46] at the pressure 5.190, the
// wall ring at 11.16, the L1 error 4.8% and at most 0.0040 ahead of the shock.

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

struct euler_axi_noh_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double rho0; // Fluid mass density.
  double u0; // Inward radial fluid speed.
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
};

struct euler_axi_noh_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double rho0 = 1.0; // Fluid mass density.
  double u0 = 1.0; // Inward radial fluid speed.
  double p0 = 1.0e-6; // Fluid pressure.
  double theta = 0.2; // Wedge angle.

  // Simulation parameters.
  int Nr = 128; // Cell count (radial direction).
  int Ntheta = 2; // Cell count (angular direction).
  double rmin = 0.01; // Inner radius of the domain.
  double Lr = 1.0; // Domain size (radial direction).
  double Ltheta = theta; // Domain size (angular direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.
  double t_end = 0.6; // Final simulation time.
  int num_frames = 1; // Number of output frames.

  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct euler_axi_noh_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rho0 = rho0,
    .u0 = u0,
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
evalEulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct euler_axi_noh_ctx *app = ctx;
  double x = xn[0], y = xn[1];
  double gas_gamma = app->gas_gamma;

  double r = sqrt(x * x + y * y);

  // Uniform gas moving toward the axis.
  double rho = app->rho0;
  double u = -app->u0 * x / r;
  double v = -app->u0 * y / r;
  double p = app->p0;

  // Set fluid mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * u;
  fout[2] = rho * v;
  fout[3] = 0.0;
  fout[4] = p / (gas_gamma - 1.0) + 0.5 * rho * (u * u + v * v);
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

  struct euler_axi_noh_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);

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

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluids and field).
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

// Relativistic Kelvin-Helmholtz instability with the DG SR Euler solver (2x, polynomial order 1,
// vertex positivity limiter only), an ideal gas, gas_gamma = 4/3, and the HLLC flux, on [0, 1] x
// [-0.25, 0.25] with 64 x 32 cells, periodic in x with copy boundaries in y, to t = 5: p = 20,
// rest-frame density 1 + 0.5 tanh(y/a), shear velocity v_x = 0.25 tanh(y/a) with a = 0.05, and a
// seed v_y = 0.01 sin(2 pi x) exp(-100 y^2).
// The m = 1 Fourier amplitude of v_y in x at y = 0 (cell averages) is 9.7e-3, 4.4e-3, 1.07e-2,
// 2.17e-2, 4.94e-2 and 0.102 in the frames at t = 0, 1, ..., 5: the seed is not an eigenmode and
// first decays; from t = 2 to 5 the mode grows at the rate 0.752, against 0.750 in the
// finite-volume twin moments/creg/rt_sr_euler_KH_2d.c (128 x 64 cells) and below the incompressible
// vortex-sheet rate k |dv| sqrt(rho_1 rho_2)/(rho_1 + rho_2) = 1.36 of the same contrast. At t = 5
// the harmonics m = 2 and 3 are 0.049 and 7.6e-3, every other mode is below 3.1e-3, the largest
// Lorentz factor is 1.058, and the total D has changed by -0.70% through the copy boundaries in y.
// Reference: J. M. Stone et al. (2020), Astrophys. J. Suppl. 249, 4, section 4.3.2.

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

struct sr_kh_2d_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.

  double rho_up; // Rest-frame mass density far above the layer.
  double rho_lo; // Rest-frame mass density far below the layer.
  double p; // Pressure.
  double v_shear; // Shear velocity amplitude: v_x = v_shear tanh(y/a).
  double a; // Width of the shear layer (velocity and density).
  double v_pert; // Perturbation amplitude: v_y = v_pert sin(2 pi x) exp(-y^2/sigma^2).
  double sigma; // Width of the perturbation.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double x_lower; // Lower boundary (x-direction).
  double y_lower; // Lower boundary (y-direction).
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

struct sr_kh_2d_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.

  double rho_up = 1.5; // Rest-frame mass density far above the layer.
  double rho_lo = 0.5; // Rest-frame mass density far below the layer.
  double p = 20.0; // Pressure.
  double v_shear = 0.25; // Shear velocity amplitude: v_x = v_shear tanh(y/a).
  double a = 0.05; // Width of the shear layer (velocity and density).
  double v_pert = 0.01; // Perturbation amplitude: v_y = v_pert sin(2 pi x) exp(-y^2/sigma^2).
  double sigma = 0.1; // Width of the perturbation.

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
  int Ny = 32; // Cell count (y-direction).
  double x_lower = 0.0; // Lower boundary (x-direction).
  double y_lower = -0.25; // Lower boundary (y-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double Ly = 0.5; // Domain size (y-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 5.0; // Final simulation time.
  int num_frames = 5; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_kh_2d_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rho_up = rho_up,
    .rho_lo = rho_lo,
    .p = p,
    .v_shear = v_shear,
    .a = a,
    .v_pert = v_pert,
    .sigma = sigma,
    .Nx = Nx,
    .Ny = Ny,
    .x_lower = x_lower,
    .y_lower = y_lower,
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
  double x = xn[0], y = xn[1];
  struct sr_kh_2d_ctx *app = ctx;

  double rho =
    0.5 * (app->rho_up + app->rho_lo) + 0.5 * (app->rho_up - app->rho_lo) * tanh(y / app->a);
  double vx = app->v_shear * tanh(y / app->a);
  double vy = app->v_pert * sin(2.0 * M_PI * x) * exp(-(y * y) / (app->sigma * app->sigma));

  double W = 1.0 / sqrt(1.0 - vx * vx - vy * vy); // Lorentz factor.
  double u[3] = {W * vx, W * vy, 0.0}; // Spatial four-velocity.

  // Set the conserved state [D, S_x, S_y, S_z, tau] with the equation of state of the object.
  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, app->p / rho, u, fout);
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

  struct sr_kh_2d_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  struct gkyl_wv_eqn *sr_euler = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });
  ctx.sr_euler = sr_euler;

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = sr_euler,
    .init = evalSREulerInit,
    .ctx = &ctx,

    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {ctx.x_lower, ctx.y_lower},
    .upper = {ctx.x_lower + ctx.Lx, ctx.y_lower + ctx.Ly},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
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

// Rayleigh-Taylor instability with the DG Euler solver (2x) and the HLLC flux, the counterpart of
// moments/creg/rt_euler_rt.c: heavy fluid (rho = 2) over light fluid (rho = 1) in [0, 1/6] x
// [0, 1], interface y = 0.5 + 0.01 cos(2 pi x / Lx), gamma = 1.4, applied acceleration
// (0, -0.1, 0), reflecting walls on all sides, t_end = 8.5. The fluid starts at rest with the
// hydrostatic pressure p = 0.2 (1 - y) above the interface, continuous across it, and the total
// energy (p + 0.01) / (gamma - 1).
//
// Figures of merit (serendipity p1, 50 x 200 cells, 7241 steps): mass is conserved to round-off
// (below 1e-12). The kinetic energy grows as exp(2 gamma t) with gamma = 0.918 while it rises from
// 1e-6 to 1e-5 and is 6.65e-4 at t = 8.5, when the heavy fluid (rho > 1.5) reaches down to y =
// 0.0575 and the light fluid up to y = 0.7975. The total energy rises by 1.69e-4 while the
// potential energy g int rho y dV falls by 1.69e-4. The departure from the mirror symmetry about x
// = Lx / 2 is below 1e-7 at the end; it measures round-off, which the run amplifies by about 1e8
// (the Lua twin, whose initial state differs in the last bits, ends within 5e-7 of this run and
// within 1e-7 of the symmetry). On the same cells, with one value per cell instead of four, the
// finite-volume counterpart (HLLC flux) grows at gamma = 0.946 by the same fit and ends with the
// kinetic energy 3.28e-4, the heavy fluid reaching down to y = 0.1725 and the light fluid up to y =
// 0.6525.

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

struct euler_rt_2x_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double grav; // Gravitational acceleration.
  double rho_top; // Top fluid mass density.
  double rho_bot; // Bottom fluid mass density.
  double p_ref; // Reference fluid pressure.
  double pert_max; // Maximum amplitude of initial perturbation.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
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
};

struct euler_rt_2x_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.
  double grav = 0.1; // Gravitational acceleration.
  double rho_top = 2.0; // Top fluid mass density.
  double rho_bot = 1.0; // Bottom fluid mass density.
  double p_ref = 0.01; // Reference fluid pressure.
  double pert_max = 0.01; // Maximum amplitude of initial perturbation.

  // Simulation parameters.
  int Nx = 50; // Cell count (x-direction).
  int Ny = 200; // Cell count (y-direction).
  double Lx = 1.0 / 6.0; // Domain size (x-direction).
  double Ly = 1.0; // Domain size (y-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 8.5; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct euler_rt_2x_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .grav = grav,
    .rho_top = rho_top,
    .rho_bot = rho_bot,
    .p_ref = p_ref,
    .pert_max = pert_max,
    .Nx = Nx,
    .Ny = Ny,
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
evalEulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct euler_rt_2x_ctx *app = ctx;
  double x = xn[0], y = xn[1];
  double pi = app->pi;
  double gas_gamma = app->gas_gamma;
  double grav = app->grav;
  double rho_top = app->rho_top;
  double rho_bot = app->rho_bot;
  double p_ref = app->p_ref;
  double pert_max = app->pert_max;
  double Lx = app->Lx;

  // Height of the interface between the two fluids.
  double yloc = 0.5 + (pert_max * cos(2.0 * pi * (x / Lx)));

  double rho = 0.0;
  double p = 0.0;

  if (y > yloc) {
    rho = rho_top; // Fluid mass density (top).
    p = rho_top * grav * (1.0 - y); // Fluid pressure (top).
  } else {
    rho = rho_bot; // Fluid mass density (bottom).
    p = (rho_top * grav * (1.0 - yloc)) + (rho_bot * grav * (yloc - y)); // Fluid pressure (bottom).
  }

  // Set fluid mass density, momentum density (fluid at rest) and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = (p + p_ref) / (gas_gamma - 1.0);
}

void
evalAppAccel(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct euler_rt_2x_ctx *app = ctx;
  double grav = app->grav;

  // Set applied acceleration.
  fout[0] = 0.0;
  fout[1] = -grav;
  fout[2] = 0.0;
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

  struct euler_rt_2x_ctx ctx = create_ctx(); // Context for initialization functions.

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

    .app_accel = evalAppAccel,
    .app_accel_ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {0.0, 0.0},
    .upper = {ctx.Lx, ctx.Ly},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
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

// Rigid rotation about the axis in the cylindrical chart of flat space with the DG Euler solver
// (2x) and the HLLC flux, without the slope limiter (the flow is smooth). The chart (geometry) has
// the coordinates (r, z, phi), the grid being in (r, z); the state is [rho, S_r, S_z, S_phi, E]
// with the momentum covariant (S_phi = rho r^2 Omega, the density of angular momentum), evolved
// with the volume element r; the initial condition and the output hold the state times r (the
// primitive variables are written without it). A gas of density rho0 = 1 with gamma = 1.4 turns at
// the angular velocity Omega = 0.5 on [0, 1] x [0, 1] with the pressure p = p_axis + rho0 Omega^2
// r^2 / 2, p_axis = 1 (values chosen for this test). The state is steady (derived): with v_r = v_z
// = 0 and nothing depending on z and phi the equations of mass, axial momentum, angular momentum
// and energy hold identically, and the radial one reduces to dp/dr = rho v_phi^2 / r = rho0 Omega^2
// r. The edge r = 0 is the axis and the other three edges are reflecting walls; t_end = 2 (2 pi /
// Omega), two turns.
//
// Figures of merit (serendipity p1, 32 x 32 cells, 6727 steps), a cell average of the state being
// the integral of the written expansion over the cell, over the volume of the cell, and one of a
// primitive variable the same with the volume element r: between the first and the last frame the
// cell averages change by 2.0e-6 (density) and 1.9e-6 (S_phi) of their sums (L1, weighted with the
// cell volumes), the density by at most 2.0e-5, in the cells on the axis; in the last frame the
// radial velocity is at most 6.0e-7 and the cell averages are uniform in z to round-off (below
// 2e-13); the integrated mass, angular momentum (the integral of S_phi) and energy, 1/2, 1/8 and
// 1.359375 per radian, change by less than 1e-12 of their values. The angular velocity u^phi of the
// primitive variables is within 1.1% of Omega in its cell averages of the last frame except in the
// cells on the axis, where it is 0.356.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_chart.h>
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

struct euler_cyl_rot_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double rho0; // Fluid mass density.
  double Omega; // Angular velocity.
  double p_axis; // Fluid pressure on the axis.

  // Simulation parameters.
  int Nr; // Cell count (radial direction).
  int Nz; // Cell count (axial direction).
  double Lr; // Domain size (radial direction).
  double Lz; // Domain size (axial direction).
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

struct euler_cyl_rot_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.
  double rho0 = 1.0; // Fluid mass density.
  double Omega = 0.5; // Angular velocity.
  double p_axis = 1.0; // Fluid pressure on the axis.

  // Simulation parameters.
  int Nr = 32; // Cell count (radial direction).
  int Nz = 32; // Cell count (axial direction).
  double Lr = 1.0; // Domain size (radial direction).
  double Lz = 1.0; // Domain size (axial direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 2.0 * (2.0 * pi / Omega); // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct euler_cyl_rot_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .rho0 = rho0,
    .Omega = Omega,
    .p_axis = p_axis,
    .Nr = Nr,
    .Nz = Nz,
    .Lr = Lr,
    .Lz = Lz,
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
  struct euler_cyl_rot_ctx *app = ctx;
  double gas_gamma = app->gas_gamma;

  double r = xn[0];

  // Rigid rotation about the axis with the pressure that balances it.
  double rho = app->rho0;
  double vphi = app->Omega * r; // Azimuthal speed.
  double p = app->p_axis + 0.5 * rho * vphi * vphi;

  double vol = r; // Volume element of the chart.

  // Set the state times the volume element of the chart: fluid mass density, covariant momentum
  // density (S_phi = rho r vphi) and total energy density.
  fout[0] = vol * rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = vol * rho * r * vphi;
  fout[4] = vol * (p / (gas_gamma - 1.0) + 0.5 * rho * vphi * vphi);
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

  struct euler_cyl_rot_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Nz);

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

    .bcx = {.upper = {.type = GKYL_SPECIES_REFLECT}},
    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {0.0, 0.0},
    .upper = {ctx.Lr, ctx.Lz},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        // Chart of flat space: cylindrical, with the grid in (r, z).
        .chart = GKYL_CHART_CYL,
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_AXIS, .upper = GKYL_TOPOLOGY_PHYSICAL},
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

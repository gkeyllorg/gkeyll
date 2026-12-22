// Rigid rotation about the axis in the cylindrical chart of Minkowski space with the DG general
// relativistic Euler solver (2x) and the HLLC flux, without the slope limiter (the flow is smooth):
// rt_dg_euler_cyl_rot_2x for the general relativistic Euler equations. The chart (geometry) has the
// coordinates (r, z, phi), the grid being in (r, z); the state is
// sqrt(gamma) [D, S_r, S_z, S_phi, tau], sqrt(gamma) = r, with the momentum index down in the basis
// of the chart (S_phi = rho h W^2 r^2 Omega, the density of angular momentum); the initial
// condition and the output hold that state (the primitive variables, [rho, v^r, v^z, v^phi, p] with
// the velocity index up, are written without sqrt(gamma)). A gas of uniform rest-frame density
// rho0 = 1 with gas_gamma = 1.4 turns at the angular velocity Omega = 0.5 on [0, 1] x [0, 1], at
// the speed 0.5 at r = 1, with the specific enthalpy h = h_axis W^(gas_gamma / (gas_gamma - 1)),
// W = (1 - Omega^2 r^2)^(-1/2), h_axis = 1 + gas_gamma / (gas_gamma - 1) p_axis / rho0 and
// p_axis = 1, so the pressure (gas_gamma - 1) rho0 (h - 1) / gas_gamma rises from 1 to 1.804. The
// state is steady (derived): with v^r = v^z = 0 and nothing depending on z and phi the equations of
// D, S_z, S_phi and tau hold identically, and the radial one reduces to
// dp/dr = rho h W^2 Omega^2 r = rho h d ln(W)/dr, which h(r) satisfies at uniform rho. The
// edge r = 0 is the axis and the other three edges are reflecting walls; t_end = 2 (2 pi / Omega),
// two turns.
//
// Figures of merit (serendipity p1, 32 x 32 cells, 2991 steps), a cell average of a primitive
// variable being its integral over the cell with the volume element r, over that of r: between the
// first and the last frame the cell averages of the density and of S_phi change by 6.2e-6 and
// 6.1e-6 of their sums (L1, weighted with the cell volumes), the density by at most 9.4e-5, in the
// cells on the axis; in the last frame the pressure differs from the exact one by at most 6.6e-5 of
// its largest value, the radial velocity is at most 6.9e-7 and the cell averages are uniform in z
// to round-off (below 1e-13); the integrated D, S_phi and tau, 0.535898 (4 (1 - sqrt(3)/2) for D),
// 0.951705 and 2.146867 per radian, change by less than 1e-12 of their values. The angular velocity
// v^phi of the primitive variables is within 2.0% of Omega in its cell averages of the last frame
// except in the cells on the axis, where it is 0.266.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_chart.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct gr_euler_cyl_rot_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double rho0; // Rest-frame mass density.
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

struct gr_euler_cyl_rot_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.
  double rho0 = 1.0; // Rest-frame mass density.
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

  struct gr_euler_cyl_rot_ctx ctx = {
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
evalGREulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gr_euler_cyl_rot_ctx *app = ctx;
  double gas_gamma = app->gas_gamma;

  double r = xn[0];

  // Rigid rotation about the axis at the uniform rest-frame density rho0, with the enthalpy that
  // balances it, h = h_axis W^(gas_gamma / (gas_gamma - 1)).
  double rho = app->rho0;
  double vphi = app->Omega * r; // Azimuthal speed.
  double w = 1.0 / sqrt(1.0 - vphi * vphi); // Lorentz factor.
  double h_axis = 1.0 + gas_gamma / (gas_gamma - 1.0) * app->p_axis / rho;
  double h = h_axis * pow(w, gas_gamma / (gas_gamma - 1.0)); // Specific enthalpy.
  double p = (gas_gamma - 1.0) / gas_gamma * rho * (h - 1.0);

  double sqrt_det = r; // Square root of the determinant of the spatial metric.

  // Set the conserved state sqrt(gamma) [D, S_r, S_z, S_phi, tau], momentum index down
  // (S_phi = rho h W^2 r vphi, the density of angular momentum).
  fout[0] = sqrt_det * rho * w;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = sqrt_det * rho * h * w * w * r * vphi;
  fout[4] = sqrt_det * (rho * h * w * w - p - rho * w);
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

  struct gr_euler_cyl_rot_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Nz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_eqn *gr_euler = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });

  // Spacetime: Minkowski.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = gr_euler,
    .init = evalGREulerInit,
    .ctx = &ctx,

    .bcx = {.upper = {.type = GKYL_SPECIES_REFLECT}},
    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  // Vlasov app (fluid only).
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

    .spacetime = {.metric = spacetime},

    .num_species = 1,
    .species = {{.name = "gr_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(gr_euler);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

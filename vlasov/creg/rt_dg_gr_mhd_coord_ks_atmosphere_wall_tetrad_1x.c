// Static atmosphere between two walls outside the horizon for general relativistic ideal MHD of an
// ideal gas, p = K rho^gas_gamma along the flow, gas_gamma = 5/3, with the DG solver (1x,
// polynomial order 1, positivity limiter, geometric source inside each stage), HLL in the locally
// flat frame of each face and GLM cleaning (c_h set each step, no damping), on the slab through the
// x axis of a Schwarzschild hole of mass M = 1 in Cartesian Kerr-Schild coordinates (the metric of
// the axis, independent of y and z: with H = M/x, alpha = (1 + 2H)^(-1/2), beta^x = 2H/(1 + 2H),
// gamma_xx = 1 + 2H, sqrt(-g) = 1). The gas is at rest with respect to the static observers
// (u^i = 0, v^x = beta^x/alpha) with h sqrt(1 - 2M/x) uniform and p = K rho^gas_gamma; rho = 1,
// p = 0.1 at x = 10, without field: the hydrodynamic limit of GR MHD. It is the hydrostatic state
// of gkyl_gr_stationary (GKYL_GR_STATIONARY_HYDROSTATIC). Domain [3, 10], 64 cells, both edges
// reflecting: perfectly conducting walls at rest in the coordinates, which the Eulerian observers
// see moving at v^x = beta^x/alpha, to t = 20. The state is sqrt(gamma)
// [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi], momentum index down, field index up. Variant of
// rt_dg_gr_mhd_coord_ks_atmosphere_tetrad_1x with walls in place of the held edges; DG twin of
// moments/creg/rt_gr_mhd_coord_ks_atmosphere_wall_tetrad.c. Figures of merit
// (64 cells, 571 steps, to t = 20): the cell averages of D differ from those of the initial (exact)
// state by 5.13e-4 in L1, relative to the L1 norm of the exact D; by the same measure S_x 5.34e-4
// and tau 1.73e-4; the field and psi stay 0, and the integral of D changes by less than 1e-13 of
// its initial value. The finite-volume twin on the same 64 cells gives 8.47e-3 for D and a change
// of less than 1e-14 of the integral.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_gr_mhd.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct test_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.
  double mass_bh; // Black-hole mass.
  double x_lo; // Lower edge.
  double x_up; // Upper edge.
  double rho_up; // Rest-mass density at the upper edge.
  double p_up; // Pressure at the upper edge.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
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

struct test_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double mass_bh = 1.0; // Black-hole mass.
  double x_lo = 3.0; // Lower edge.
  double x_up = 10.0; // Upper edge.
  double rho_up = 1.0; // Rest-mass density at the upper edge.
  double p_up = 0.1; // Pressure at the upper edge.

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 20.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct test_ctx ctx = {
    .gas_gamma = gas_gamma,
    .mass_bh = mass_bh,
    .x_lo = x_lo,
    .x_up = x_up,
    .rho_up = rho_up,
    .p_up = p_up,
    .Nx = Nx,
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

  struct test_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Geometry: Schwarzschild in Cartesian Kerr-Schild coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, ctx.mass_bh, 0.0, 0.0, 0.0, 0.0);

  // Fluid equations: GLM cleaning (c_h set each step, no damping).
  struct gkyl_wv_eqn *gr_mhd = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_MHD_RP_HLL,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_no_damping = true,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = gr_mhd,
    .proj_id = GKYL_PROJ_GR_STATIONARY,
    .stationary =
      {
        .id = GKYL_GR_STATIONARY_HYDROSTATIC,
        .ref_point = {ctx.x_up},
        .ref_dens = ctx.rho_up,
        .ref_pres = ctx.p_up,
      },
    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {ctx.x_lo},
    .upper = {ctx.x_up},
    .cells = {NX},
    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .spacetime = {.metric = spacetime},

    .num_species = 1,
    .species = {{.name = "gr_mhd", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

    .skip_field = true,

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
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
  gkyl_wv_eqn_release(gr_mhd);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

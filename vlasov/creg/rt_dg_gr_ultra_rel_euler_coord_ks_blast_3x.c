// Blast next to a black hole for the general relativistic Euler equations of an ultra-relativistic
// gas, p = (gas_gamma - 1) e with gas_gamma = 4/3, with the DG solver (3x), the HLLC flux, the
// characteristic slope limiter and the geometric source inside each stage: the problem of
// rt_dg_gr_euler_kerr_schild_blast_3x for this gas. The hole has the mass M = 1 and no spin, in Cartesian
// Kerr-Schild coordinates with the hole at the origin; the box [1.2, 5.2] x [-2, 2] x [-2, 2] cuts
// into the horizon, the sphere of radius 2, and every edge copies. The gas at rest for the Eulerian
// observers has the pressure 1000 in a sphere (of the coordinates) of radius 0.5 around (4, 0, 0)
// and 0.01 around it; t_end = 2, when the blast has crossed the horizon. The state is sqrt(gamma)
// [E, S_x, S_y, S_z], momentum index down; the slope limiter limits it divided by sqrt(gamma) at
// the nodes, with the momentum in the orthonormal frames of the nodes. The problem has no closed
// solution.
//
// Figures of merit (serendipity p1, 32 x 32 x 32 cells, 129 steps): the cell averages of E, the
// written one over sqrt(gamma) at the centre of the cell, lie in [0.0346, 131], and E reaches 43.7
// in the cells inside the horizon, where it was 0.03 at t = 0; the cell averages of the state are
// symmetric under the reflections of y and of z to round-off (below 1e-10 of the largest), and
// those of E change by 2.0% of their mean (L1) under the exchange of y and z; they differ from
// those of a run with 64 x 64 x 64 cells, averaged over its groups of eight cells, by 11.4% (E),
// L1, relative to the L1 norm.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct gr_ultra_rel_euler_ks_blast_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.
  double mass_bh; // Black-hole mass.
  double spin_bh; // Black-hole spin.
  double p_in; // Pressure inside the sphere.
  double p_out; // Pressure outside the sphere.
  double x_blast; // Centre of the sphere on the x axis.
  double r_blast; // Radius of the sphere.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  int Nz; // Cell count (z-direction).
  double x_lo; // Lower edge (x-direction, inside the horizon).
  double x_up; // Upper edge (x-direction).
  double Ly; // Domain size (y-direction).
  double Lz; // Domain size (z-direction).
  int poly_order; // Polynomial order.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  struct gkyl_wv_eqn *equation; // Equation object (for the conserved state of the primitives).
  struct gkyl_gr_spacetime *spacetime; // Metric of the black hole.
};

struct gr_ultra_rel_euler_ks_blast_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.
  double mass_bh = 1.0; // Black-hole mass.
  double spin_bh = 0.0; // Black-hole spin.
  double p_in = 1000.0; // Pressure inside the sphere.
  double p_out = 0.01; // Pressure outside the sphere.
  double x_blast = 4.0; // Centre of the sphere on the x axis.
  double r_blast = 0.5; // Radius of the sphere.

  // Simulation parameters.
  int Nx = 32; // Cell count (x-direction).
  int Ny = 32; // Cell count (y-direction).
  int Nz = 32; // Cell count (z-direction).
  double x_lo = 1.2; // Lower edge (x-direction, inside the horizon).
  double x_up = 5.2; // Upper edge (x-direction).
  double Ly = 4.0; // Domain size (y-direction).
  double Lz = 4.0; // Domain size (z-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 2.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct gr_ultra_rel_euler_ks_blast_ctx ctx = {
    .gas_gamma = gas_gamma,
    .mass_bh = mass_bh,
    .spin_bh = spin_bh,
    .p_in = p_in,
    .p_out = p_out,
    .x_blast = x_blast,
    .r_blast = r_blast,
    .Nx = Nx,
    .Ny = Ny,
    .Nz = Nz,
    .x_lo = x_lo,
    .x_up = x_up,
    .Ly = Ly,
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
evalInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gr_ultra_rel_euler_ks_blast_ctx *app = ctx;
  double x = xn[0], y = xn[1], z = xn[2];

  // Square root of the determinant of the spatial metric.
  double r = sqrt(x * x + y * y + z * z);
  double sqrt_det = sqrt(1.0 + 2.0 * app->mass_bh / r);

  // Gas at rest for the Eulerian observers with a sphere of high pressure on the x axis.
  double dist = sqrt((x - app->x_blast) * (x - app->x_blast) + y * y + z * z);
  double p = dist < app->r_blast ? app->p_in : app->p_out;

  // Set the conserved state sqrt(gamma) [E, S_x, S_y, S_z], momentum index down.
  fout[0] = sqrt_det * p / (app->gas_gamma - 1.0);
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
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

  struct gr_ultra_rel_euler_ks_blast_ctx ctx =
    create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Black hole in Cartesian Kerr-Schild coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, ctx.mass_bh, ctx.spin_bh, 0.0, 0.0, 0.0);
  ctx.spacetime = spacetime;

  // Fluid equations.
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_eqn *gr_ultra_rel_euler =
    gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){
      .gas_gamma = ctx.gas_gamma,
      .rp_type = WV_GR_ULTRA_REL_EULER_RP_HLLC,
      .use_gpu = app_args.use_gpu,
    });
  ctx.equation = gr_ultra_rel_euler;

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = gr_ultra_rel_euler,
    .init = evalInit,
    .ctx = &ctx,
    .limit_fluid = true,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcz = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 3,
    .vdim = 0,
    .lower = {ctx.x_lo, -0.5 * ctx.Ly, -0.5 * ctx.Lz},
    .upper = {ctx.x_up, 0.5 * ctx.Ly, 0.5 * ctx.Lz},
    .cells = {NX, NY, NZ},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .spacetime = {.metric = spacetime},

    .num_species = 1,
    .species = {{.name = "gr_ultra_rel_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

    .skip_field = true,

    .parallelism =
      {
        .use_gpu = app_args.use_gpu,
        .cuts = {app_args.cuts[0], app_args.cuts[1], app_args.cuts[2]},
        .comm = comm,
      },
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
  gkyl_wv_eqn_release(gr_ultra_rel_euler);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

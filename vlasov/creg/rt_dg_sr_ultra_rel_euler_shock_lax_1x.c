// Riemann problem with tangential velocities for the special relativistic Euler equations of an
// ultra-relativistic gas, p = (gas_gamma - 1) e with gas_gamma = 4/3, with the DG solver (1x,
// polynomial order 1, vertex positivity limiter only) and the Lax flux: (e, v_x, v_y) = (1, 0.5,
// 1/3) for x < 0 and (20, 0.5, 0.5) for x > 0 on [-1, 1] with 400 cells, t = 1 (Riemann problem 1
// of Mach & Pietka 2010, the parameters of moments/creg/rt_gr_ultra_rel_shock.c). e is the
// rest-frame energy density. The problem of rt_dg_sr_ultra_rel_euler_shock_1x, which uses the HLLC
// flux.
// Exact (the jump conditions of the shock and the simple wave of the system, matched in e and v_x
// at the contact): a shock at -0.3909, the contact at v_x* = 0.03213 with e* = 3.5774 and v_y =
// 0.2823 (left of it) and 0.7357 (right), and a rarefaction from 0.4575 to 0.8. The cell averages
// of the final frame differ from the exact ones by 2.22% (E), 2.18% (S_x) and 2.52% (S_y) in L1,
// relative to the L1 norm of each, against 1.99%, 1.94% and 2.44% with the HLLC flux. The plateaus
// on the two sides of the contact are not flat: the cell averages of E scatter about the exact ones
// by 20% rms of the exact E on -0.33 < x < -0.05 and by 4.4% on 0.10 < x < 0.40 (5.6% and 3.3% with
// the HLLC flux). The mean difference of the cell averages of E from the run with the HLLC flux is
// 2.05% of the mean E.
// Reference: P. Mach & M. Pietka (2010), "Exact solution of the hydrodynamical Riemann problem with
// nonzero tangential velocities and the ultrarelativistic equation of state", Phys. Rev. E 81,
// 046313.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct ultra_rel_shock_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.

  double el; // Left rest-frame energy density.
  double ul; // Left normal velocity.
  double vl; // Left tangential velocity.

  double er; // Right rest-frame energy density.
  double ur; // Right normal velocity.
  double vr; // Right tangential velocity.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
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
};

struct ultra_rel_shock_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.

  double el = 1.0; // Left rest-frame energy density.
  double ul = 0.5; // Left normal velocity.
  double vl = 1.0 / 3.0; // Left tangential velocity.

  double er = 20.0; // Right rest-frame energy density.
  double ur = 0.5; // Right normal velocity.
  double vr = 0.5; // Right tangential velocity.

  // Simulation parameters.
  int Nx = 400; // Cell count (x-direction).
  double Lx = 2.0; // Domain size (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 1.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct ultra_rel_shock_ctx ctx = {
    .gas_gamma = gas_gamma,
    .el = el,
    .ul = ul,
    .vl = vl,
    .er = er,
    .ur = ur,
    .vr = vr,
    .Nx = Nx,
    .Lx = Lx,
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
evalSRUltraRelEulerInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  double x = xn[0];
  struct ultra_rel_shock_ctx *app = ctx;

  double e = app->er, u = app->ur, v = app->vr;
  if (x < 0.0) {
    e = app->el;
    u = app->ul;
    v = app->vl;
  }

  // Set the conserved state [E, S_x, S_y, S_z] with the adiabatic index of the object.
  double vel[3] = {u, v, 0.0};
  gkyl_wv_sr_ultra_rel_euler_cons_vars(app->equation, e, vel, fout);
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

  struct ultra_rel_shock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations.
  struct gkyl_wv_eqn *sr_ultra_rel_euler =
    gkyl_wv_sr_ultra_rel_euler_inew(&(struct gkyl_wv_sr_ultra_rel_euler_inp){
      .gas_gamma = ctx.gas_gamma,
      .rp_type = WV_SR_ULTRA_REL_EULER_RP_LAX,
      .use_gpu = app_args.use_gpu,
    });
  ctx.equation = sr_ultra_rel_euler;

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = sr_ultra_rel_euler,
    .init = evalSRUltraRelEulerInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {-0.5 * ctx.Lx},
    .upper = {0.5 * ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .num_species = 1,
    .species = {{.name = "sr_ultra_rel_euler", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(sr_ultra_rel_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

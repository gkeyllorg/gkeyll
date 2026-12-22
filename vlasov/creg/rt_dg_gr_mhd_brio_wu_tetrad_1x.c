// Relativistic Brio-Wu shock tube with the DG GR MHD solver on the Minkowski spacetime (1x,
// polynomial order 1, characteristic slope limiter and positivity limiter): test 1 of Balsara
// (2001), an ideal gas of gas_gamma = 2 with B_x = 0.5, rho = 1, p = 1, B_y = 1 (left) and
// rho = 0.125, p = 0.1, B_y = -1 (right), at rest, discontinuity at x = 0.5, t = 0.4. HLL in the
// locally flat frame of each face and GLM cleaning with c_h set each step (damping alpha = 0.4).
// The state is sqrt(gamma) [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi]. GR twin of
// rt_dg_sr_mhd_brio_wu_1x (HLLD there) and DG twin of moments/creg/rt_gr_mhd_brio_wu_tetrad.c.
// Variant of rt_dg_gr_mhd_brio_wu_1x with the other Riemann solver.
// D. Balsara (2001), "Total variation diminishing scheme for relativistic magnetohydrodynamics",
// Astrophys. J. Suppl. 132, 83.
//
// Figures of merit (serendipity p1, 512 cells, 670 steps): L1 errors of rho, p, v_x and B^y
// (rest-frame density and pressure, velocity and field, of the cell averages), over their mean
// magnitudes, against moments/creg/rt_sr_mhd_brio_wu (HLLD) at 8192 cells, its conserved cell
// averages averaged to 512 cells: 5.2e-3, 7.2e-3, 1.5e-2, 3.3e-3 (rt_dg_gr_mhd_brio_wu_1x with the
// Lax flux: the same to two digits). The finite-volume twin on 1024 cells gives 2.9e-2, 3.7e-2,
// 7.8e-2 and 2.9e-2. B_x stays 0.5 and psi 0 to round-off. Lua twin:
// vlasov/luareg/rt_dg_gr_mhd_brio_wu_tetrad_1x_ser_p1.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_gr_minkowski.h>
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

struct brio_wu_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.

  double rhol; // Left fluid mass density.
  double pl; // Left fluid pressure.
  double Byl; // Left magnetic field (y-direction).

  double rhor; // Right fluid mass density.
  double pr; // Right fluid pressure.
  double Byr; // Right magnetic field (y-direction).

  double Bx; // Magnetic field (x-direction).
  double glm_alpha; // Damping of the GLM correction potential.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  double x0; // Initial position of the discontinuity.
  int poly_order; // Polynomial order.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  struct gkyl_wv_eqn *eqn; // Equation object (for the initial state).
  struct gkyl_gr_spacetime *spacetime; // Spacetime (for the initial state).
};

struct brio_wu_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 2.0; // Adiabatic index.

  double rhol = 1.0; // Left fluid mass density.
  double pl = 1.0; // Left fluid pressure.
  double Byl = 1.0; // Left magnetic field (y-direction).

  double rhor = 0.125; // Right fluid mass density.
  double pr = 0.1; // Right fluid pressure.
  double Byr = -1.0; // Right magnetic field (y-direction).

  double Bx = 0.5; // Magnetic field (x-direction).
  double glm_alpha = 0.4; // Damping of the GLM correction potential.

  // Simulation parameters.
  int Nx = 512; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double x0 = 0.5; // Initial position of the discontinuity.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.4; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct brio_wu_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rhol = rhol,
    .pl = pl,
    .Byl = Byl,
    .rhor = rhor,
    .pr = pr,
    .Byr = Byr,
    .Bx = Bx,
    .glm_alpha = glm_alpha,
    .Nx = Nx,
    .Lx = Lx,
    .x0 = x0,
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
evalMHDInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct brio_wu_ctx *app = ctx;

  double rho = app->rhor, p = app->pr, By = app->Byr;
  if (x < app->x0) {
    rho = app->rhol;
    p = app->pl;
    By = app->Byl;
  }

  // sqrt(gamma) [D, S_i, tau, B^i, psi] at rest, with psi = 0.
  struct gkyl_gr_metric_point mp;
  gkyl_gr_spacetime_metric_point(app->spacetime, t, x, 0.0, 0.0, &mp);
  double vel[3] = {0.0, 0.0, 0.0}, B[3] = {app->Bx, By, 0.0};
  gkyl_wv_gr_mhd_cons_vars(app->eqn, &mp, rho, p, vel, B, 0.0, fout);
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

  struct brio_wu_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Fluid equations: ideal gas, GLM with c_h set each step (glm_ch = 0).
  struct gkyl_wv_eqn *mhd = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_MHD_RP_HLL,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_alpha = ctx.glm_alpha,
    .use_gpu = app_args.use_gpu,
  });
  ctx.eqn = mhd;

  // Geometry: Minkowski spacetime.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);
  ctx.spacetime = spacetime;

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = mhd,
    .limit_fluid = true,
    .init = evalMHDInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluid only).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .spacetime = {.metric = spacetime},

    .num_species = 1,
    .species = {{.name = "mhd", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(mhd);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

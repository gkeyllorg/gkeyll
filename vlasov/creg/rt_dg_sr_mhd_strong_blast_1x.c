// Strong relativistic blast wave with the DG SR MHD solver (1x, polynomial order 1, characteristic
// slope limiter and positivity limiter): test 3 of Balsara (2001): a thin dense shell (rest-frame
// density up to 18) between a fast rarefaction and a fast shock, the gas moving at up to W = 2.1;
// the HLLD flux and the GLM correction. The DG twin of moments/creg/rt_sr_mhd_strong_blast_1d.c. D.
// Balsara (2001), "Total variation diminishing scheme for relativistic magnetohydrodynamics",
// Astrophys. J. Suppl. 132, 83.
//
// Figures of merit (serendipity p1, 512 cells, 680 steps): L1 errors of D, S_x, S_y, tau and B_y,
// over their mean magnitudes, relative to a finite-volume run of the twin with 4096 cells averaged
// to the cells here: 1.9e-1 (the shell), 3.9e-3, 1.6e-2, 2.1e-3 and 8.5e-3 (the twin: 1.9e-1,
// 5.8e-3, 1.8e-2, 3.4e-3 and 9.9e-3 with 512 cells, 1.0e-1, 3.7e-3, 1.1e-2, 2.1e-3 and 6.1e-3 with
// 1024). D and tau change by less than 2e-13 of their initial values, B_x stays uniform and psi 0.
// Lua twin: vlasov/luareg/rt_dg_sr_mhd_strong_blast_1x_ser_p1.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_sr_mhd.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct sr_mhd_riemann_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.

  double rhol; // Left fluid mass density (rest frame).
  double pl; // Left fluid pressure.
  double vxl; // Left fluid velocity (x-direction).
  double vyl; // Left fluid velocity (y-direction).
  double vzl; // Left fluid velocity (z-direction).
  double Bxl; // Left magnetic field (x-direction).
  double Byl; // Left magnetic field (y-direction).
  double Bzl; // Left magnetic field (z-direction).

  double rhor; // Right fluid mass density (rest frame).
  double pr; // Right fluid pressure.
  double vxr; // Right fluid velocity (x-direction).
  double vyr; // Right fluid velocity (y-direction).
  double vzr; // Right fluid velocity (z-direction).
  double Bxr; // Right magnetic field (x-direction).
  double Byr; // Right magnetic field (y-direction).
  double Bzr; // Right magnetic field (z-direction).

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

  const struct gkyl_wv_eqn *eqn; // Equation object (for the conserved variables).
};

struct sr_mhd_riemann_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.

  double rhol = 1.0; // Left fluid mass density (rest frame).
  double pl = 1000.0; // Left fluid pressure.
  double vxl = 0.0; // Left fluid velocity (x-direction).
  double vyl = 0.0; // Left fluid velocity (y-direction).
  double vzl = 0.0; // Left fluid velocity (z-direction).
  double Bxl = 10.0; // Left magnetic field (x-direction).
  double Byl = 7.0; // Left magnetic field (y-direction).
  double Bzl = 7.0; // Left magnetic field (z-direction).

  double rhor = 1.0; // Right fluid mass density (rest frame).
  double pr = 0.1; // Right fluid pressure.
  double vxr = 0.0; // Right fluid velocity (x-direction).
  double vyr = 0.0; // Right fluid velocity (y-direction).
  double vzr = 0.0; // Right fluid velocity (z-direction).
  double Bxr = 10.0; // Right magnetic field (x-direction).
  double Byr = 0.7; // Right magnetic field (y-direction).
  double Bzr = 0.7; // Right magnetic field (z-direction).

  // Simulation parameters.
  int Nx = 512; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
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

  struct sr_mhd_riemann_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rhol = rhol,
    .pl = pl,
    .vxl = vxl,
    .vyl = vyl,
    .vzl = vzl,
    .Bxl = Bxl,
    .Byl = Byl,
    .Bzl = Bzl,
    .rhor = rhor,
    .pr = pr,
    .vxr = vxr,
    .vyr = vyr,
    .vzr = vzr,
    .Bxr = Bxr,
    .Byr = Byr,
    .Bzr = Bzr,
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
evalSrMHDInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct sr_mhd_riemann_ctx *app = ctx;

  bool left = x < 0.5 * app->Lx;
  double rho = left ? app->rhol : app->rhor; // Fluid mass density (rest frame).
  double p = left ? app->pl : app->pr; // Fluid pressure.
  double v[3] = {
    left ? app->vxl : app->vxr, left ? app->vyl : app->vyr, left ? app->vzl : app->vzr
  }; // Fluid velocity.
  double B[3] = {
    left ? app->Bxl : app->Bxr, left ? app->Byl : app->Byr, left ? app->Bzl : app->Bzr
  }; // Magnetic field (lab frame).

  double W = 1.0 / sqrt(1.0 - (v[0] * v[0] + v[1] * v[1] + v[2] * v[2])); // Lorentz factor.
  double u[3] = {W * v[0], W * v[1], W * v[2]}; // Four-velocity (spatial part).

  // Set D, S, tau, B and the correction potential.
  gkyl_wv_sr_mhd_cons_vars(app->eqn, rho, p / rho, u, B, 0.0, fout);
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

  // Construct communicator for use in app (before any device object: on GPUs under MPI the
  // communicator selects this rank's device).
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  struct sr_mhd_riemann_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Fluid equations: HLLD fluxes with GLM divergence cleaning (the defaults).
  struct gkyl_wv_eqn *sr_mhd = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_SR_MHD_RP_HLLD,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_alpha = 0.4,
    .use_gpu = app_args.use_gpu,
  });
  ctx.eqn = sr_mhd;

  struct gkyl_vlasov_fluid_species fluid = {
    .equation = sr_mhd,
    .init = evalSrMHDInit,
    .ctx = &ctx,
    .limit_fluid = true,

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

    .num_species = 1,
    .species = {{.name = "sr_mhd", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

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
  gkyl_wv_eqn_release(sr_mhd);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

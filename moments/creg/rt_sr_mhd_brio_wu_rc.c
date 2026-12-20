// Special relativistic MHD: relativistic Brio-Wu shock tube (Balsara 2001, test 1): a fast
// rarefaction, a slow compound wave, a contact, a slow shock and a fast rarefaction, with the Ryu,
// Chattopadhyay & Choi (2006) equation of state, a fit to the Maxwell-Juttner gas in three velocity
// dimensions, HLLD and GLM cleaning. The states (rho = 1, p = 1 | rho = 0.125, p = 0.1, B_x = 0.5,
// B_y = 1 | -1, at rest) are those of the Sod tube of rt_sr_euler_sodshock_synge_1v (Theta = 1 |
// 0.8) with a field. Variant of rt_sr_mhd_brio_wu (ideal gas, gas_gamma = 2), as
// rt_sr_euler_sodshock_rc; compare rt_sr_mhd_brio_wu_synge_3v. Figures of merit (1024 cells, 408
// steps, t = 0.4): L1 errors of the cell averages of D, S_x, S_y, tau and B_y, over their mean
// magnitudes, against this test at 8192 cells averaged to 1024: 2.0e-3, 3.4e-3, 6.8e-3, 1.3e-3,
// 1.6e-3; the largest D is 1.000 and the smallest S_y -2.775 (-2.771 with the Synge gas in three
// velocity dimensions, rt_sr_mhd_brio_wu_synge_3v, which the RC equation of state approximates);
// B_x stays 0.5 and psi 0. Lua twin: luareg/rt_sr_mhd_brio_wu_rc.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_mhd.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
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
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  const struct gkyl_wv_eqn *eqn; // Equation object (for the conserved variables).
};

struct sr_mhd_riemann_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 2.0; // Adiabatic index.

  double rhol = 1.0; // Left fluid mass density (rest frame).
  double pl = 1.0; // Left fluid pressure.
  double vxl = 0.0; // Left fluid velocity (x-direction).
  double vyl = 0.0; // Left fluid velocity (y-direction).
  double vzl = 0.0; // Left fluid velocity (z-direction).
  double Bxl = 0.5; // Left magnetic field (x-direction).
  double Byl = 1.0; // Left magnetic field (y-direction).
  double Bzl = 0.0; // Left magnetic field (z-direction).

  double rhor = 0.125; // Right fluid mass density (rest frame).
  double pr = 0.1; // Right fluid pressure.
  double vxr = 0.0; // Right fluid velocity (x-direction).
  double vyr = 0.0; // Right fluid velocity (y-direction).
  double vzr = 0.0; // Right fluid velocity (z-direction).
  double Bxr = 0.5; // Right magnetic field (x-direction).
  double Byr = -1.0; // Right magnetic field (y-direction).
  double Bzr = 0.0; // Right magnetic field (z-direction).

  // Simulation parameters.
  int Nx = 1024; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 0.4; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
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
    .cfl_frac = cfl_frac,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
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
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  struct sr_mhd_riemann_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Fluid equations: HLLD fluxes with GLM divergence cleaning (the defaults); gas_gamma is not read.
  struct gkyl_wv_eqn *sr_mhd = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){
    .eos = WV_SR_EULER_EOS_RC,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_SR_MHD_RP_HLLD,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_alpha = 0.4,
    .use_gpu = app_args.use_gpu,
  });
  ctx.eqn = sr_mhd;

  struct gkyl_moment_species fluid = {
    .name = "sr_mhd",
    .equation = sr_mhd,

    .init = evalSrMHDInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},
    .cfl_frac = ctx.cfl_frac,

    .num_species = 1,
    .species = {fluid},

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
  };

  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);
  struct gkyl_moment_run_inp run_inp = {
    .app_inp = app_inp,
    .time_stepping =
      {
        .t_end = ctx.t_end,
        .num_frames = ctx.num_frames,
        .field_energy_calcs = ctx.field_energy_calcs,
        .integrated_mom_calcs = ctx.integrated_mom_calcs,
        .dt_failure_tol = ctx.dt_failure_tol,
        .num_failures_max = ctx.num_failures_max,
        .is_restart = app_args.is_restart,
        .restart_frame = app_args.restart_frame,
        .num_steps = app_args.num_steps,
      },
  };
  int status = gkyl_moment_run_simulation(&run_inp);

  gkyl_moment_comms_release(comm);
  gkyl_wv_eqn_release(sr_mhd);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// Relativistic Brio-Wu shock tube (D. S. Balsara (2001), Astrophys. J. Suppl. Ser. 132, 83, test 1)
// for general relativistic ideal MHD on Minkowski spacetime, gas_gamma = 2: a fast rarefaction, a
// slow compound wave, a contact, a slow shock and a fast rarefaction. HLL in the locally flat frame
// of each face, with GLM cleaning (c_h set each step, damping 0.4; B_x is uniform in 1D); 1024
// cells, copy boundaries, to t = 0.4. The state is sqrt(gamma)
// [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi]. Variant of rt_gr_mhd_brio_wu with the other Riemann
// solver. Twin of rt_sr_mhd_brio_wu_hll: on the flat spacetime the GR solver takes the steps of the
// SR one, but for the speed of the GLM correction of the first step (the speed of light here, the
// largest speed of the initial state there). Figures of merit (1024 cells, 435 steps): L1 errors of
// rho, p, v_x and B^y (rest-frame density and pressure, velocity and field, of the cell averages),
// over their mean magnitudes, against rt_sr_mhd_brio_wu (HLLD) at 8192 cells, its conserved cell
// averages averaged to 1024 cells: 2.9e-2, 3.7e-2, 7.8e-2, 2.9e-2 (rt_gr_mhd_brio_wu with the Lax
// flux: 3.4e-2, 4.5e-2, 9.2e-2, 3.5e-2). The largest W is 1.461; B^x stays 0.5 and psi below 1e-15.
// The cell averages of D, S_x, S_y, tau and B^y differ from those of rt_sr_mhd_brio_wu_hll by 1e-5
// to 4e-5 in L1, over their mean magnitudes. Lua twin: luareg/rt_gr_mhd_brio_wu_tetrad.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_wv_gr_mhd.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct gr_mhd_riemann_ctx {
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
  const struct gkyl_gr_spacetime *spacetime; // Spacetime (for the conserved variables).
};

struct gr_mhd_riemann_ctx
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

  struct gr_mhd_riemann_ctx ctx = {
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
evalGrMHDInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0];
  struct gr_mhd_riemann_ctx *app = ctx;

  bool left = x < 0.5 * app->Lx;
  double rho = left ? app->rhol : app->rhor; // Fluid mass density (rest frame).
  double p = left ? app->pl : app->pr; // Fluid pressure.
  double v[3] = {
    left ? app->vxl : app->vxr, left ? app->vyl : app->vyr, left ? app->vzl : app->vzr
  }; // Fluid velocity.
  double B[3] = {
    left ? app->Bxl : app->Bxr, left ? app->Byl : app->Byr, left ? app->Bzl : app->Bzr
  }; // Magnetic field (lab frame).

  // Set sqrt(gamma) [D, S_i, tau, B^i, psi] with the metric of the spacetime at the point.
  struct gkyl_gr_metric_point mp;
  app->spacetime->metric_point_func(app->spacetime, 0.0, x, 0.0, 0.0, &mp);
  gkyl_wv_gr_mhd_cons_vars(app->eqn, &mp, rho, p, v, B, 0.0, fout);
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

  struct gr_mhd_riemann_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Fluid equations: GLM divergence cleaning.
  struct gkyl_wv_eqn *gr_mhd = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_GR_MHD_RP_HLL,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_alpha = 0.4,
    .use_gpu = app_args.use_gpu,
  });
  ctx.eqn = gr_mhd;

  // Geometry: Minkowski spacetime.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);
  ctx.spacetime = spacetime;

  struct gkyl_moment_species fluid = {
    .name = "gr_mhd",
    .equation = gr_mhd,

    .init = evalGrMHDInit,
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
    .spacetime = {.metric = spacetime},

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
  gkyl_wv_eqn_release(gr_mhd);
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

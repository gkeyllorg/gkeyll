// Special relativistic MHD rotor (after Del Zanna, Bucciantini & Londrillo, A&A 400, 397
// (2003)): a dense disk spins at a rim speed of 0.995 (W ~ 10) in a uniform field and launches
// torsional Alfven waves. A linear taper over r0 < r < r1 smooths the edge of the disk, as in the
// Newtonian rotor of Toth (2000).
//
// The HLLD solution of this test amplifies round-off: its initial states and those of its Lua twin,
// which differ by 8e-15, end up to 4.5% apart in D in a cell (6e-5 in L1), where with HLL
// a perturbation of 1e-14 grows to 1e-8 at most. HLLD switches between wave structures (its
// degenerate rotational waves, and HLL where its solution is rejected), and with them the waves
// that the limiter of each family compares.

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

struct sr_rotor_ctx {
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.

  double rho_in; // Fluid mass density (disk, rest frame).
  double rho_out; // Fluid mass density (ambient, rest frame).
  double p; // Fluid pressure.
  double omega; // Angular velocity of the disk.
  double r0; // Radius of the disk.
  double r1; // Outer radius of the taper.
  double B0; // Magnetic field strength (x-direction).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double cfl_frac; // CFL coefficient.
  double glm_alpha; // Damping of the GLM correction potential.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  const struct gkyl_wv_eqn *eqn; // Equation object (for the conserved variables).
};

struct sr_rotor_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.

  double rho_in = 10.0; // Fluid mass density (disk, rest frame).
  double rho_out = 1.0; // Fluid mass density (ambient, rest frame).
  double p = 1.0; // Fluid pressure.
  double omega = 9.95; // Angular velocity of the disk.
  double r0 = 0.1; // Radius of the disk.
  double r1 = 0.115; // Outer radius of the taper.
  double B0 = 1.0; // Magnetic field strength (x-direction).

  // Simulation parameters.
  int Nx = 200; // Cell count (x-direction).
  int Ny = 200; // Cell count (y-direction).
  double Lx = 1.0; // Domain size (x-direction).
  double Ly = 1.0; // Domain size (y-direction).
  double cfl_frac = 0.7; // CFL coefficient (GLM with dimensional splitting: stable for <= 0.7).
  double glm_alpha = 0.4; // Damping of the GLM correction potential.

  double t_end = 0.4; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sr_rotor_ctx ctx = {
    .gas_gamma = gas_gamma,
    .rho_in = rho_in,
    .rho_out = rho_out,
    .p = p,
    .omega = omega,
    .r0 = r0,
    .r1 = r1,
    .B0 = B0,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
    .cfl_frac = cfl_frac,
    .glm_alpha = glm_alpha,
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
  double x = xn[0], y = xn[1];
  struct sr_rotor_ctx *app = ctx;

  double omega = app->omega, r0 = app->r0, r1 = app->r1;
  double r = sqrt(x * x + y * y);

  double rho = app->rho_out; // Fluid mass density (rest frame).
  double v[3] = {0.0, 0.0, 0.0}; // Fluid velocity.
  if (r < r0) {
    rho = app->rho_in;
    v[0] = -omega * y;
    v[1] = omega * x;
  } else if (r < r1) {
    double f = (r1 - r) / (r1 - r0); // Linear taper between the disk and the ambient fluid.
    rho = app->rho_out + (app->rho_in - app->rho_out) * f;
    v[0] = -f * omega * r0 * y / r;
    v[1] = f * omega * r0 * x / r;
  }
  double p = app->p; // Fluid pressure.
  double B[3] = {app->B0, 0.0, 0.0}; // Magnetic field (lab frame).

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

  struct sr_rotor_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Fluid equations: HLLD fluxes with GLM divergence cleaning (the defaults).
  struct gkyl_wv_eqn *sr_mhd = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_SR_MHD_RP_HLLD,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_alpha = ctx.glm_alpha,
    .use_gpu = app_args.use_gpu,
  });
  ctx.eqn = sr_mhd;

  struct gkyl_moment_species fluid = {
    .name = "sr_mhd",
    .equation = sr_mhd,

    .init = evalSrMHDInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 2,
    .lower = {-0.5 * ctx.Lx, -0.5 * ctx.Ly},
    .upper = {0.5 * ctx.Lx, 0.5 * ctx.Ly},
    .cells = {NX, NY},

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },
    .cfl_frac = ctx.cfl_frac,

    .num_species = 1,
    .species = {fluid},

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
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

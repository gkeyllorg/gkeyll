// Sedov blast wave on a polar grid for the Euler equations, with the HLLC flux: the finite-volume
// counterpart of vlasov/creg/rt_dg_euler_axi_sedov_2x.c, and the problem of rt_euler_sedov_2d on a
// mapped grid. The computational coordinates (r, theta) on [0.05, 1.15] x [0, pi / 2] are mapped to
// x = r cos(theta), y = r sin(theta); the inner edge and the two edges in theta reflect and the
// outer edge copies. A gas at rest with rho = 1, p = 1e-12 and gamma = 1.4 holds the energy
// 0.244816 as internal energy of the innermost ring of cells, whose area is that of the
// straight-sided cells: the quadrant of a blast of energy E = 4 x 0.244816 in the plane, as in
// rt_euler_sedov_2d. Exact solution of the point blast (the similarity solution of L. I. Sedov; J.
// R. Kamm and F. X. Timmes, "On efficient generation of numerically robust Sedov solutions",
// LA-UR-07-2849): the shock is at R = (E t^2 / (alpha rho))^(1/4) = 0.9988 at t = 1, with alpha =
// 0.984041, and the density behind it is 6. The inner radius makes it approximate: the energy
// starts in the ring 0.05 < r < 0.061 instead of a point, and the gas of r < 0.05, 0.25% of the gas
// inside R, is absent. Figures of merit (100 x 16 cells, 544 steps): the mean density of a ring
// falls through 3.5 at r = 1.0021; the largest density of a cell is 4.668; the L1 error of the
// density of the cells against the similarity solution is 7.4% of the summed exact density; the
// density of the cells at one radius differs over the angle by less than 5e-13; mass and energy
// fall by 4.7e-4 and 2.5% of their initial values, in proportion to the time step (0.5% of the
// energy at a quarter of it): the sweeps along r and theta take the metric terms of the cell in
// turn, which cancel only when both start from the same state.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#endif

#include <rt_arg_parse.h>

struct axi_sedov_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double rho0; // Ambient fluid mass density.
  double p0; // Ambient fluid pressure.
  double E_blast; // Energy deposited in the innermost ring of cells.

  // Simulation parameters.
  int Nr; // Cell count (radial direction).
  int Ntheta; // Cell count (angular direction).
  double rmin; // Inner radius of the domain.
  double Lr; // Domain size (radial direction).
  double Ltheta; // Domain size (angular direction).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct axi_sedov_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma = 1.4; // Adiabatic index.
  double rho0 = 1.0; // Ambient fluid mass density.
  double p0 = 1.0e-12; // Ambient fluid pressure.
  double E_blast = 0.244816; // Energy deposited in the innermost ring of cells.

  // Simulation parameters.
  int Nr = 100; // Cell count (radial direction).
  int Ntheta = 16; // Cell count (angular direction).
  double rmin = 0.05; // Inner radius of the domain.
  double Lr = 1.1; // Domain size (radial direction).
  double Ltheta = 0.5 * pi; // Domain size (angular direction).
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 1.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct axi_sedov_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .rho0 = rho0,
    .p0 = p0,
    .E_blast = E_blast,
    .Nr = Nr,
    .Ntheta = Ntheta,
    .rmin = rmin,
    .Lr = Lr,
    .Ltheta = Ltheta,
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
evalEulerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct axi_sedov_ctx *app = ctx;
  double x = xn[0], y = xn[1];
  double r = sqrt(x * x + y * y);
  double gas_gamma = app->gas_gamma;

  // Area of the innermost ring of cells (straight-sided cells).
  double rout = app->rmin + app->Lr / app->Nr;
  double dtheta = app->Ltheta / app->Ntheta;
  double area = 0.5 * app->Ntheta * sin(dtheta) * (rout * rout - app->rmin * app->rmin);

  // Ambient gas at rest; the innermost ring of cells holds the blast energy as internal energy.
  double rho = app->rho0;
  double p = app->p0;
  if (r < rout) {
    p = (gas_gamma - 1.0) * app->E_blast / area;
  }

  // Set fluid mass density, momentum density (fluid at rest) and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p / (gas_gamma - 1.0);
}

// Polar map: physical coordinates (x, y) from computational coordinates (r, theta).
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  double r = zc[0], theta = zc[1];

  xp[0] = r * cos(theta);
  xp[1] = r * sin(theta);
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

  struct axi_sedov_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);
  // The initial condition uses the cell size of the grid.
  ctx.Nr = NR;
  ctx.Ntheta = NTHETA;

  // Fluid equations.
  struct gkyl_wv_eqn *euler = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_moment_species fluid = {
    .name = "euler",
    .equation = euler,

    .init = evalEulerInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 2,
    .lower = {ctx.rmin, 0.0},
    .upper = {ctx.rmin + ctx.Lr, ctx.Ltheta},
    .cells = {NR, NTHETA},

    .geometry =
      {
        .mapc2p = mapc2p,
        .c2p_ctx = &ctx,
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
  gkyl_wv_eqn_release(euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

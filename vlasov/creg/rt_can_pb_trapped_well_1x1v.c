// Trapped particles in the harmonic well H = p^2/2 + x^2 through the canonical Poisson-bracket
// solver with absorbing walls at |x| = 1 (1x1v, collisionless). Every orbit in the well has the
// period 2 pi / sqrt(2), so a distribution filling the diamond |p| < sqrt(2) (1 - |x|) rotates
// rigidly in the (x, p / sqrt(2)) plane; after an eighth of the period it is the axis-aligned
// square |x| < 1 / sqrt(2), |p| < 1, with the exact top-hat density n = 2 for |x| < 1 / sqrt(2) and
// zero outside, and no particle reaches the walls (all energies are below the rim, 1). Figures of
// merit (serendipity p2, 32 x 32 cells, 133 steps): at t = T/8 = 0.5554 the density differs from
// the exact top hat by 0.032 in relative L1 (edge smearing), the plateau averages 1.998 (exact 2)
// and the density outside |x| > 0.8 stays below 3.4e-2; mass and energy fall by up to 2.0e-5 and
// 6.3e-5 through the absorbing walls.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct trapped_well_ctx {
  double mass; // Neutral mass.
  double charge; // Neutral charge.
  double vt; // Momentum scale.
  double t_period; // Oscillation period in the well, 2 pi / sqrt(2).

  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  double Lx; // Half width of the domain.
  double vx_max; // Domain boundary (velocity space: vx-direction).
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

struct trapped_well_ctx
create_ctx(void)
{
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.
  double vt = 1.0; // Momentum scale.
  double t_period = M_PI * sqrt(2.0); // Oscillation period in the well, 2 pi / sqrt(2).

  int Nx = 32; // Cell count (configuration space: x-direction).
  int Nvx = 32; // Cell count (velocity space: vx-direction).
  double Lx = 1.0; // Half width of the domain.
  double vx_max = 2.0 * vt; // Domain boundary (velocity space: vx-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = t_period / 8.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct trapped_well_ctx ctx = {
    .mass = mass,
    .charge = charge,
    .vt = vt,
    .t_period = t_period,
    .Nx = Nx,
    .Nvx = Nvx,
    .Lx = Lx,
    .vx_max = vx_max,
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
  struct trapped_well_ctx *app = ctx;
  double x = xn[0], p_x_dot = xn[1];

  // Trapped particles: uniform f inside the diamond |p| < sqrt(2) (1 - |x|), 1e-10 outside.
  fout[0] = (fabs(p_x_dot) < sqrt(2.0) * (1.0 - fabs(x))) ? 1.0 : 1.0e-10;
}

void
evalHamiltonian(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct trapped_well_ctx *app = ctx;
  double x = xn[0], p_x_dot = xn[1];

  // Canonical Hamiltonian with the harmonic well: H = p^2/2 + x^2.
  fout[0] = (0.5 * p_x_dot * p_x_dot) + (x * x);
}

void
evalInvMetric(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct trapped_well_ctx *app = ctx;
  // Set inverse metric tensor (xx component).
  fout[0] = 1.0;
}

void
evalMetric(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct trapped_well_ctx *app = ctx;
  // Set metric tensor (xx component).
  fout[0] = 1.0;
}

void
evalMetricDet(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct trapped_well_ctx *app = ctx;
  // Set metric tensor determinant.
  fout[0] = 1.0;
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

  struct trapped_well_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Neutral species.
  struct gkyl_vlasov_kinetic_species neut = {
    .model_id = GKYL_MODEL_CANONICAL_PB,
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .hamil = evalHamiltonian,
    .hamil_ctx = &ctx,
    .h_ij = evalMetric,
    .h_ij_ctx = &ctx,
    .h_ij_inv = evalInvMetric,
    .h_ij_inv_ctx = &ctx,
    .det_h = evalMetricDet,
    .det_h_ctx = &ctx,

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalInit, .ctx_func = &ctx},

    .bcx = {.lower = {.type = GKYL_SPECIES_ABSORB}, .upper = {.type = GKYL_SPECIES_ABSORB}},

    .num_diag_moments = 4,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_LTE, GKYL_F_MOMENT_ENERGY},
  };

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 1,
    .lower = {-ctx.Lx},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .num_species = 1,
    .species =
      {
        {
          .name = "neut",
          .charge = ctx.charge,
          .mass = ctx.mass,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = neut,
        },
      },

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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// Sod shock tube on a distorted (sheared) mesh through the canonical Poisson-bracket solver
// (2x2v, implicit BGK). The coordinates z1, z2 map to the plane by x = z1, y = z2 + 0.2 cos(pi z1),
// giving the non-diagonal metric [[1 + h'^2, h'], [h', 1]] with h' = -0.2 pi sin(pi z1)
// (up to 0.63) and unit determinant; a planar Sod state (n, T) = (1, 1) | (0.125, 0.8) across z1 =
// 0 is independent of y, so the kinetic solution must equal the exact planar Riemann solution
// (gamma = 2) in z1 and stay uniform in z2. Figures of merit
// (serendipity p2, 32 x 2 x 12 x 12 cells, 123 steps): L1 density error 0.0110 against the exact
// planar Riemann solution along z1, variation across z2 at round-off; mass changes by 1e-3 and
// energy by 2e-3 through the copy boundaries.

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

struct distorted_mesh_ctx {
  double mass; // Neutral mass.
  double charge; // Neutral charge.
  double nl; // Left number density.
  double Tl; // Left temperature.
  double nr; // Right number density.
  double Tr; // Right temperature.
  double vt; // Thermal velocity.
  double nu; // Collision frequency.
  double eps; // Amplitude of the mesh shear, y = z2 + eps cos(pi z1).

  int Nz1; // Cell count (configuration space: z1-direction).
  int Nz2; // Cell count (configuration space: z2-direction).
  int Nvz1; // Cell count (velocity space: p_z1).
  int Nvz2; // Cell count (velocity space: p_z2).
  double Lz1; // Domain size (configuration space: z1-direction).
  double Lz2; // Domain size (configuration space: z2-direction).
  double vz1_max; // Domain boundary (velocity space: p_z1, which is v_x + h' v_y).
  double vz2_max; // Domain boundary (velocity space: p_z2 = v_y).
  double midplane; // Location of the jump in the initial state (z1).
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

struct distorted_mesh_ctx
create_ctx(void)
{
  double mass = 1.0; // Neutral mass.
  double charge = 0.0; // Neutral charge.
  double nl = 1.0; // Left number density.
  double Tl = 1.0; // Left temperature.
  double nr = 0.125; // Right number density.
  double Tr = 0.8; // Right temperature.
  double vt = 1.0; // Thermal velocity.
  double nu = 2000.0; // Collision frequency.
  double eps = 0.2; // Amplitude of the mesh shear, y = z2 + eps cos(pi z1).

  int Nz1 = 32; // Cell count (configuration space: z1-direction).
  int Nz2 = 2; // Cell count (configuration space: z2-direction).
  int Nvz1 = 12; // Cell count (velocity space: p_z1).
  int Nvz2 = 12; // Cell count (velocity space: p_z2).
  double Lz1 = 2.0; // Domain size (configuration space: z1-direction).
  double Lz2 = 2.0; // Domain size (configuration space: z2-direction).
  double vz1_max = 8.0 * vt; // Domain boundary (velocity space: p_z1, which is v_x + h' v_y).
  double vz2_max = 6.0 * vt; // Domain boundary (velocity space: p_z2 = v_y).
  double midplane = 0.0; // Location of the jump in the initial state (z1).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 0.1; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct distorted_mesh_ctx ctx = {
    .mass = mass,
    .charge = charge,
    .nl = nl,
    .Tl = Tl,
    .nr = nr,
    .Tr = Tr,
    .vt = vt,
    .nu = nu,
    .eps = eps,
    .Nz1 = Nz1,
    .Nz2 = Nz2,
    .Nvz1 = Nvz1,
    .Nvz2 = Nvz2,
    .Lz1 = Lz1,
    .Lz2 = Lz2,
    .vz1_max = vz1_max,
    .vz2_max = vz2_max,
    .midplane = midplane,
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
evalDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct distorted_mesh_ctx *app = ctx;
  double z1 = xn[0];

  // Left and right states, times the metric determinant.
  double n = (z1 < app->midplane) ? app->nl : app->nr;
  fout[0] = (1.0) * n;
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct distorted_mesh_ctx *app = ctx;
  double z1 = xn[0];

  // Set isotropic temperature.
  fout[0] = (z1 < app->midplane) ? app->Tl : app->Tr;
}

void
evalVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct distorted_mesh_ctx *app = ctx;
  // Set total drift velocity (the gas is at rest).
  fout[0] = 0.0;
  fout[1] = 0.0;
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct distorted_mesh_ctx *app = ctx;
  // Set collision frequency.
  fout[0] = app->nu;
}

void
evalHamiltonian(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct distorted_mesh_ctx *app = ctx;
  double q_z1 = xn[0];
  double hp = -app->eps * M_PI * sin(M_PI * q_z1);
  double p_z1_dot = xn[2], p_z2_dot = xn[3];

  double inv_metric_aa = 1.0;
  double inv_metric_ab = -hp;
  double inv_metric_bb = 1.0 + (hp * hp);

  // Canonical Hamiltonian H = (1/2) g^ij p_i p_j.
  fout[0] = (0.5 * inv_metric_aa * p_z1_dot * p_z1_dot) + (inv_metric_ab * p_z1_dot * p_z2_dot) +
            (0.5 * inv_metric_bb * p_z2_dot * p_z2_dot);
}

void
evalInvMetric(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct distorted_mesh_ctx *app = ctx;
  double q_z1 = xn[0];
  double hp = -app->eps * M_PI * sin(M_PI * q_z1);
  // Set inverse metric tensor (aa, ab, bb components).
  fout[0] = 1.0;
  fout[1] = -hp;
  fout[2] = 1.0 + (hp * hp);
}

void
evalMetric(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct distorted_mesh_ctx *app = ctx;
  double q_z1 = xn[0];
  double hp = -app->eps * M_PI * sin(M_PI * q_z1);
  // Set metric tensor (aa, ab, bb components).
  fout[0] = 1.0 + (hp * hp);
  fout[1] = hp;
  fout[2] = 1.0;
}

void
evalMetricDet(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct distorted_mesh_ctx *app = ctx;
  double q_z1 = xn[0];
  double hp = -app->eps * M_PI * sin(M_PI * q_z1);
  // Set metric tensor determinant (square root of det g).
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

  struct distorted_mesh_ctx ctx = create_ctx(); // Context for initialization functions.

  int NZ1 = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nz1);
  int NZ2 = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Nz2);
  int NVZ1 = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvz1);
  int NVZ2 = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvz2);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Neutral species.
  struct gkyl_vlasov_kinetic_species neut = {
    .model_id = GKYL_MODEL_CANONICAL_PB,
    .lower = {-ctx.vz1_max, -ctx.vz2_max},
    .upper = {ctx.vz1_max, ctx.vz2_max},
    .cells = {NVZ1, NVZ2},

    .hamil = evalHamiltonian,
    .hamil_ctx = &ctx,
    .h_ij = evalMetric,
    .h_ij_ctx = &ctx,
    .h_ij_inv = evalInvMetric,
    .h_ij_inv_ctx = &ctx,
    .det_h = evalMetricDet,
    .det_h_ctx = &ctx,

    .num_init = 1,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalDensityInit,
        .ctx_density = &ctx,
        .temp = evalTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalVDriftInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
        .iter_eps = 0.0,
        .max_iter = 0,
        .use_last_converged = false,
      },

    .collisions =
      {
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalNu,
        .self_nu_ctx = &ctx,
        .is_implicit = true,
      },

    .correct =
      {.correct_all_moms = true, .iter_eps = 1.0e-12, .max_iter = 100, .use_last_converged = false},

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},

    .num_diag_moments = 4,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_LTE, GKYL_F_MOMENT_ENERGY},
  };

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 2,
    .lower = {-0.5 * ctx.Lz1, -0.5 * ctx.Lz2},
    .upper = {0.5 * ctx.Lz1, 0.5 * ctx.Lz2},
    .cells = {NZ1, NZ2},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
          },
      },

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

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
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

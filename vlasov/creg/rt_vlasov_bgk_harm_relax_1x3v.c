// Relaxation of first-harmonic perturbations under BGK self-collisions (Vlasov, 1x3v), the
// reference for rt_pkpm_bgk_harm_relax_1x.c.
// Two homogeneous species start from a unit-temperature Maxwellian with a small first gyroangle
// harmonic about the x direction: f = f_M (1 + a v_x v_y), an off-diagonal pressure, and
// f = f_M (1 + a v_y (v_perp^2/2 - 2)), a perpendicular heat flux with no perpendicular drift.
// Collision frequency 1, run for 5 collision times.
// Particle number is conserved to round-off (below 5e-14) and energy to the moment-correction
// tolerance (1e-12). The off-diagonal pressure decays at rate 1.00003 and the perpendicular heat
// flux at 1.00003 (BGK relaxes both at the collision frequency).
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

struct relax_ctx {
  // Physical constants (using normalized code units).
  double mass; // Species mass.
  double charge; // Species charge.

  double n0; // Reference number density.
  double nu; // Collision frequency.
  double a_drift; // Amplitude of the drift-like first harmonic.
  double a_heat; // Amplitude of the heat-flux-like first harmonic.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  int Nvy; // Cell count (velocity space: vy-direction).
  int Nvz; // Cell count (velocity space: vz-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: vx-direction).
  double vy_max; // Domain boundary (velocity space: vy-direction).
  double vz_max; // Domain boundary (velocity space: vz-direction).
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

struct relax_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double mass = 1.0; // Species mass.
  double charge = 0.0; // Species charge.

  double n0 = 1.0; // Reference number density.
  double nu = 1.0; // Collision frequency.
  double a_drift = 0.1; // Amplitude of the drift-like first harmonic.
  double a_heat = 0.05; // Amplitude of the heat-flux-like first harmonic.

  // Simulation parameters.
  int Nx = 2; // Cell count (configuration space: x-direction).
  int Nvx = 12; // Cell count (velocity space: vx-direction).
  int Nvy = 12; // Cell count (velocity space: vy-direction).
  int Nvz = 12; // Cell count (velocity space: vz-direction).
  double Lx = 5.0; // Domain size (configuration space: x-direction).
  double vx_max = 6.0; // Domain boundary (velocity space: vx-direction).
  double vy_max = 6.0; // Domain boundary (velocity space: vy-direction).
  double vz_max = 6.0; // Domain boundary (velocity space: vz-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 5.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct relax_ctx ctx = {
    .mass = mass,
    .charge = charge,
    .n0 = n0,
    .nu = nu,
    .a_drift = a_drift,
    .a_heat = a_heat,
    .Nx = Nx,
    .Nvx = Nvx,
    .Nvy = Nvy,
    .Nvz = Nvz,
    .Lx = Lx,
    .vx_max = vx_max,
    .vy_max = vy_max,
    .vz_max = vz_max,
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
evalDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;
  double vx = xn[1], vy = xn[2], vz = xn[3];

  double v2 = vx * vx + vy * vy + vz * vz; // Velocity magnitude squared.
  double fM = app->n0 * pow(2.0 * M_PI, -1.5) * exp(-0.5 * v2); // Unit-temperature Maxwellian.

  // Set distribution function: b is along x, so this is a first gyroangle harmonic about x.
  fout[0] = fM * (1.0 + app->a_drift * vx * vy);
}

void
evalHeatInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;
  double vx = xn[1], vy = xn[2], vz = xn[3];

  double v2 = vx * vx + vy * vy + vz * vz; // Velocity magnitude squared.
  double fM = app->n0 * pow(2.0 * M_PI, -1.5) * exp(-0.5 * v2); // Unit-temperature Maxwellian.
  double vperp2 = vy * vy + vz * vz; // Perpendicular speed squared.

  // Set distribution function: a perpendicular heat flux with no perpendicular drift.
  fout[0] = fM * (1.0 + app->a_heat * vy * (0.5 * vperp2 - 2.0));
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  double nu = app->nu;

  // Set collision frequency.
  fout[0] = nu;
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

  struct relax_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);
  int NVY = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvy);
  int NVZ = APP_ARGS_CHOOSE(app_args.vcells[2], ctx.Nvz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Species seeded with the drift-like first harmonic.
  struct gkyl_vlasov_kinetic_species drift = {
    .model_id = GKYL_MODEL_DEFAULT,
    .lower = {-ctx.vx_max, -ctx.vy_max, -ctx.vz_max},
    .upper = {ctx.vx_max, ctx.vy_max, ctx.vz_max},
    .cells = {NVX, NVY, NVZ},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalDriftInit, .ctx_func = &ctx},
    .collisions = {.collision_id = GKYL_BGK_COLLISIONS, .self_nu = evalNu, .self_nu_ctx = &ctx},

    .correct =
      {.correct_all_moms = true, .iter_eps = 1.0e-12, .max_iter = 100, .use_last_converged = true},

    .num_diag_moments = 4,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2IJ, GKYL_F_MOMENT_M3IJK},
  };

  // Species seeded with the heat-flux-like first harmonic.
  struct gkyl_vlasov_kinetic_species heat = {
    .model_id = GKYL_MODEL_DEFAULT,
    .lower = {-ctx.vx_max, -ctx.vy_max, -ctx.vz_max},
    .upper = {ctx.vx_max, ctx.vy_max, ctx.vz_max},
    .cells = {NVX, NVY, NVZ},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalHeatInit, .ctx_func = &ctx},
    .collisions = {.collision_id = GKYL_BGK_COLLISIONS, .self_nu = evalNu, .self_nu_ctx = &ctx},

    .correct =
      {.correct_all_moms = true, .iter_eps = 1.0e-12, .max_iter = 100, .use_last_converged = true},

    .num_diag_moments = 4,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2IJ, GKYL_F_MOMENT_M3IJK},
  };

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 3,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 2,
    .species =
      {{
         .name = "drift",
         .charge = ctx.charge,
         .mass = ctx.mass,
         .type = GKYL_SPECIES_VLASOV,
         .kinetic = drift,
       },
       {
         .name = "heat",
         .charge = ctx.charge,
         .mass = ctx.mass,
         .type = GKYL_SPECIES_VLASOV,
         .kinetic = heat,
       }},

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

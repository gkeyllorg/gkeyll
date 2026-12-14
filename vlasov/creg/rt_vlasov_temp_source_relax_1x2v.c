// Relaxation of the temperature and of the pressure anisotropy under the BGK-form temperature
// source nu_Q (f_M(n, u, T_Q) - f) and BGK self-collisions with the Vlasov solver (1x2v), explicit
// update. rt_pkpm_temp_source_relax_1x.c is the same case with the PKPM system, which has three
// velocity degrees of freedom (T = (T_par + 2 T_perp)/3) where this test has two (T = (T_xx +
// T_yy)/2, the collisions exchange energy between T_xx and T_yy): the two check the same rates on
// different systems.
// Two homogeneous neutral species start as bi-Maxwellians drifting along x with T_xx = 1.4 and T_yy
// = 0.6 (T = 1). The source of the first has T_Q = 10 (heating) and that of the second T_Q = 0.1
// (cooling). Source rate 1 and collision frequency nu_c = 1 for both species, run for 5 relaxation
// times of the source. The collisions are self-collisions only: the two species are independent
// cases sharing a run, and the kinetic implicit BGK of rt_vlasov_temp_source_relax_im_1x2v.c takes
// no cross collisions.
// Figures of merit (serendipity p2, 2 x 48 x 48 cells, 206 steps): density is conserved to
// round-off (below 5e-14) and momentum to the moment-correction tolerance (1e-12). The collisions
// leave the temperature to the source: it follows T_Q + (T_0 - T_Q) exp(-nu_Q t) to 2.0e-6 (heated)
// and 2.0e-7 (cooled), 9.9394 and 0.10606 at t = 5, with T - T_Q decaying at rate 1.000001. The
// pressure anisotropy P_xx - P_yy decays at the summed rate nu_Q + nu_c: 2.0003 (heated) and
// 2.00003 (cooled) between t = 0 and t = 5, where it is within 5e-8 of 0.8 exp(-10) = 3.632e-5.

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
  double T0; // Initial temperature.
  double Txx; // Initial temperature along x.
  double Tyy; // Initial temperature along y.
  double ux0; // Initial drift velocity (x-direction).
  double nu_Q; // Rate of the temperature source.
  double T_Q_heat; // Source temperature of the heated species.
  double T_Q_cool; // Source temperature of the cooled species.
  double nu_c; // Collision frequency.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  int Nvy; // Cell count (velocity space: vy-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double v_max_heat; // Domain boundary of the heated species (velocity space, both directions).
  double v_max_cool; // Domain boundary of the cooled species (velocity space, both directions).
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
  double Txx = 1.4; // Initial temperature along x.
  double Tyy = 0.6; // Initial temperature along y.
  double T0 = 0.5 * (Txx + Tyy); // Initial temperature.
  double ux0 = 0.5; // Initial drift velocity (x-direction).
  double nu_Q = 1.0; // Rate of the temperature source.
  double T_Q_heat = 10.0; // Source temperature of the heated species.
  double T_Q_cool = 0.1; // Source temperature of the cooled species.
  double nu_c = 1.0; // Collision frequency.

  // Simulation parameters.
  int Nx = 2; // Cell count (configuration space: x-direction).
  int Nvx = 48; // Cell count (velocity space: vx-direction).
  int Nvy = 48; // Cell count (velocity space: vy-direction).
  double Lx = 5.0; // Domain size (configuration space: x-direction).
  double v_max_heat = 20.0; // Domain boundary of the heated species (velocity space).
  double v_max_cool = 8.0; // Domain boundary of the cooled species (velocity space).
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
    .T0 = T0,
    .Txx = Txx,
    .Tyy = Tyy,
    .ux0 = ux0,
    .nu_Q = nu_Q,
    .T_Q_heat = T_Q_heat,
    .T_Q_cool = T_Q_cool,
    .nu_c = nu_c,
    .Nx = Nx,
    .Nvx = Nvx,
    .Nvy = Nvy,
    .Lx = Lx,
    .v_max_heat = v_max_heat,
    .v_max_cool = v_max_cool,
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
evalDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;
  double vx = xn[1], vy = xn[2];

  double n0 = app->n0;
  double Txx = app->Txx;
  double Tyy = app->Tyy;
  double ux0 = app->ux0;
  double mass = app->mass;

  // Drifting bi-Maxwellian.
  double f = n0 * mass / (2.0 * M_PI * sqrt(Txx * Tyy)) *
             exp(-mass * (vx - ux0) * (vx - ux0) / (2.0 * Txx) - mass * vy * vy / (2.0 * Tyy));

  // Set distribution function.
  fout[0] = f;
}

void
evalSourceRate(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  // Set rate of the temperature source.
  fout[0] = app->nu_Q;
}

void
evalHeatSourceTemp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  // Set source temperature of the heated species.
  fout[0] = app->T_Q_heat;
}

void
evalCoolSourceTemp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  // Set source temperature of the cooled species.
  fout[0] = app->T_Q_cool;
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  // Set collision frequency.
  fout[0] = app->nu_c;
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

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Heated species.
  struct gkyl_vlasov_kinetic_species heat = {
    .model_id = GKYL_MODEL_DEFAULT,
    .lower = {-ctx.v_max_heat, -ctx.v_max_heat},
    .upper = {ctx.v_max_heat, ctx.v_max_heat},
    .cells = {NVX, NVY},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalDistInit, .ctx_func = &ctx},

    .collisions = {.collision_id = GKYL_BGK_COLLISIONS, .self_nu = evalNu, .self_nu_ctx = &ctx},

    .source_bgk =
      {
        .source_bgk_id = GKYL_SOURCE_BGK_HEATING,
        .rate_profile = evalSourceRate,
        .rate_profile_ctx = &ctx,
        .temp_shape = evalHeatSourceTemp,
        .temp_shape_ctx = &ctx,
      },

    .correct =
      {.correct_all_moms = true, .iter_eps = 1.0e-12, .max_iter = 100, .use_last_converged = true},

    .num_diag_moments = 4,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2, GKYL_F_MOMENT_M2IJ},
  };

  // Cooled species.
  struct gkyl_vlasov_kinetic_species cool = {
    .model_id = GKYL_MODEL_DEFAULT,
    .lower = {-ctx.v_max_cool, -ctx.v_max_cool},
    .upper = {ctx.v_max_cool, ctx.v_max_cool},
    .cells = {NVX, NVY},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalDistInit, .ctx_func = &ctx},

    .collisions = {.collision_id = GKYL_BGK_COLLISIONS, .self_nu = evalNu, .self_nu_ctx = &ctx},

    .source_bgk =
      {
        .source_bgk_id = GKYL_SOURCE_BGK_HEATING,
        .rate_profile = evalSourceRate,
        .rate_profile_ctx = &ctx,
        .temp_shape = evalCoolSourceTemp,
        .temp_shape_ctx = &ctx,
      },

    .correct =
      {.correct_all_moms = true, .iter_eps = 1.0e-12, .max_iter = 100, .use_last_converged = true},

    .num_diag_moments = 4,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2, GKYL_F_MOMENT_M2IJ},
  };

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 2,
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
         .name = "heat",
         .charge = ctx.charge,
         .mass = ctx.mass,
         .type = GKYL_SPECIES_VLASOV,
         .kinetic = heat,
       },
       {
         .name = "cool",
         .charge = ctx.charge,
         .mass = ctx.mass,
         .type = GKYL_SPECIES_VLASOV,
         .kinetic = cool,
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

// Relaxation of first-harmonic perturbations under BGK self-collisions with the PKPM system of
// equations (1x, normalized parallel velocity w = v_par/xi), implicit update: the backward-Euler
// twin of rt_pkpm_bgk_harm_relax_1x.c at 50 times its collision frequency.
// Two homogeneous neutral species start from a unit Maxwellian, F = G = M(w), with a small first
// gyroangle harmonic about a static magnetic field along x. Species drift carries M0_y = a w M and
// N_y = 2 M0_y, the reduced moments of f = f_M (1 + a v_par v_y). Species heat carries only N_y = 2
// a M, the reduced moments of f = f_M (1 + a v_y (v_perp^2/2 - 2)), a perpendicular heat flux with
// no perpendicular drift. Collision frequency 50, run for 25 collision times in 10 steps, with nu
// dt = 2.62 (2.01 in the last two).
// Figures of merit (2 x 32 cells, to t = 0.5): the harmonic moments are w integrals of the M0_perp
// and N_perp blocks of the distribution frames (no moment output carries them); the 10 frames
// sample the decay at their step times. The relaxation takes one backward-Euler step in each
// SSP-RK3 stage, over the time weight of the stage, so with z = nu dt a step multiplies each
// harmonic moment by R(z) = [1/3 + (2/3) (3/4 + (1/4)/(1 + z))/(1 + z/4)]/(1 + 2 z/3). int w M0_y
// dw, int w N_y dw and int N_y dw follow the product of R(nu dt) over the steps to round-off (below
// 2e-14, relative) at every frame, down to 1.0367e-6 of their initial values (the exact exponential
// would give 1.4e-11). int M0_perp dw = 0 holds to round-off.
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
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass; // Species mass.
  double charge; // Species charge.

  double n0; // Reference number density.
  double nu; // Collision frequency.
  double a_drift; // Amplitude of the drift-like first harmonic.
  double a_heat; // Amplitude of the heat-flux-like first harmonic.
  double B0; // Magnetic field along x (sets the field direction b).

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: normalized parallel velocity w).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: w = v_par/xi).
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
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass = 1.0; // Species mass.
  double charge = 0.0; // Species charge.

  double n0 = 1.0; // Reference number density.
  double nu = 50.0; // Collision frequency.
  double a_drift = 0.1; // Amplitude of the drift-like first harmonic.
  double a_heat = 0.05; // Amplitude of the heat-flux-like first harmonic.
  double B0 = 1.0; // Magnetic field along x (sets the field direction b).

  // Simulation parameters.
  int Nx = 2; // Cell count (configuration space: x-direction).
  int Nvx = 32; // Cell count (velocity space: normalized parallel velocity w).
  double Lx = 2.5; // Domain size (configuration space: x-direction).
  double vx_max = 8.0; // Domain boundary (velocity space: w = v_par/xi).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 0.5; // Final simulation time.
  int num_frames = 10; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct relax_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass = mass,
    .charge = charge,
    .n0 = n0,
    .nu = nu,
    .a_drift = a_drift,
    .a_heat = a_heat,
    .B0 = B0,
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
evalDriftDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;
  double w = xn[1];

  double F = exp(-0.5 * w * w) / sqrt(2.0 * app->pi); // Unit Maxwellian in w.
  double M0_y = app->a_drift * w * F; // Reduced moment of f = f_M (1 + a w z_y).

  // Set normalized distribution functions [F, G].
  fout[0] = F;
  fout[1] = F;

  // Set first-harmonic blocks [M0_perp (x, y, z), N_perp (x, y, z)].
  fout[2] = 0.0;
  fout[3] = M0_y;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 2.0 * M0_y;
  fout[7] = 0.0;
}

void
evalHeatDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;
  double w = xn[1];

  double F = exp(-0.5 * w * w) / sqrt(2.0 * app->pi); // Unit Maxwellian in w.

  // Set normalized distribution functions [F, G].
  fout[0] = F;
  fout[1] = F;

  // Set first-harmonic blocks [M0_perp (x, y, z), N_perp (x, y, z)]: the reduced moments of
  // f = f_M (1 + a z_y (z^2/2 - 2)), which has no M0_perp.
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 2.0 * app->a_heat * F;
  fout[7] = 0.0;
}

void
evalFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  double rho = app->mass * app->n0; // Mass density.

  // Set fluid state [rho, rho ux, rho uy, rho uz, E] at rest, with T/m = 1.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 1.5 * rho;
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  double nu = app->nu;

  // Set collision frequency.
  fout[0] = nu;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  double B0 = app->B0;

  // Set electric field, magnetic field and correction potentials.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = B0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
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

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Species seeded with the drift-like first harmonic.
  struct gkyl_vlasov_kinetic_species drift_kinetic = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalDriftDistInit, .ctx_func = &ctx},

    .collisions =
      {
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalNu,
        .self_nu_ctx = &ctx,
        .is_implicit = true,
      },
  };

  struct gkyl_vlasov_fluid_species drift_fluid = {.init = evalFluidInit, .ctx = &ctx};

  // Species seeded with the heat-flux-like first harmonic.
  struct gkyl_vlasov_kinetic_species heat_kinetic = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalHeatDistInit, .ctx_func = &ctx},

    .collisions =
      {
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalNu,
        .self_nu_ctx = &ctx,
        .is_implicit = true,
      },
  };

  struct gkyl_vlasov_fluid_species heat_fluid = {.init = evalFluidInit, .ctx = &ctx};

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .is_static = true,
  };

  // PKPM app.
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 1,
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
         .type = GKYL_SPECIES_PKPM,
         .kinetic = drift_kinetic,
         .fluid = drift_fluid,
       },
       {
         .name = "heat",
         .charge = ctx.charge,
         .mass = ctx.mass,
         .type = GKYL_SPECIES_PKPM,
         .kinetic = heat_kinetic,
         .fluid = heat_fluid,
       }},

    .field = field,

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

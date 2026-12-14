// Relaxation of a waterbag and of a bump-on-tail distribution under LBO self-collisions with the
// PKPM system of equations (1x, normalized parallel velocity w = v_par/xi), the counterpart of
// vlasov/creg/rt_vlasov_lbo_relax_1x1v.c.
// Two homogeneous neutral species carry the parallel distributions of that test: a waterbag,
// |v_par| < 1, and a Maxwellian of thermal speed 1/3 carrying a narrow bump at 3.5 thermal speeds.
// Both are Maxwellian in the perpendicular directions with T_perp = T_par, so the collisions keep
// the temperature isotropic and the parallel distribution relaxes as under the one-dimensional
// operator. A static magnetic field along x sets the field direction. Collision frequency 1, run
// for 5 collision times.
// Figures of merit (2 x 72 cells, to t = 5): density, momentum and energy are conserved to
// round-off (below 2e-12). The LBO relaxes the Hermite modes of the parallel distribution at k nu.
// The discontinuous waterbag projects with p_par 1.6% below p_perp; the collisions remove that
// anisotropy.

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
  double vt; // Thermal velocity of the Maxwellian core of the bump distribution.
  double nu; // Collision frequency.
  double ab; // Bump amplitude.
  double sb; // Bump width (Lorentzian softening).
  double ub; // Bump location (v_par).
  double vtb; // Bump Maxwellian thermal velocity.
  double B0; // Magnetic field along x (sets the field direction b).

  double n_sq; // Waterbag number density.
  double T_sq; // Waterbag temperature (T/m, isotropic).
  double n_b; // Bump distribution number density (quadrature).
  double u_b; // Bump distribution mean velocity (quadrature).
  double T_b; // Bump distribution temperature T/m (quadrature, isotropic).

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
  double vt = 1.0 / 3.0; // Thermal velocity of the Maxwellian core of the bump distribution.
  double nu = 1.0; // Collision frequency.
  double ab = sqrt(0.1); // Bump amplitude.
  double sb = 0.12; // Bump width (Lorentzian softening).
  double ub = 4.0 * sqrt(0.25 / 3.0); // Bump location (v_par).
  double vtb = 1.0; // Bump Maxwellian thermal velocity.
  double B0 = 1.0; // Magnetic field along x (sets the field direction b).

  double n_sq = n0; // Waterbag number density.
  double T_sq = 1.0 / 3.0; // Waterbag temperature (T/m, isotropic).
  double n_b = 1.951494084012749 * n0; // Bump distribution number density (quadrature).
  double u_b = 0.5629997754412951; // Bump distribution mean velocity (quadrature).
  double T_b = 0.4342855799839833; // Bump distribution temperature T/m (quadrature, isotropic).

  // Simulation parameters.
  int Nx = 2; // Cell count (configuration space: x-direction).
  int Nvx = 72; // Cell count (velocity space: normalized parallel velocity w).
  double Lx = 5.0; // Domain size (configuration space: x-direction).
  double vx_max = 5.0 * sqrt(3.0); // Domain boundary (velocity space: w = v_par/xi).
  int poly_order = 1; // Polynomial order.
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
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass = mass,
    .charge = charge,
    .n0 = n0,
    .vt = vt,
    .nu = nu,
    .ab = ab,
    .sb = sb,
    .ub = ub,
    .vtb = vtb,
    .B0 = B0,
    .n_sq = n_sq,
    .T_sq = T_sq,
    .n_b = n_b,
    .u_b = u_b,
    .T_b = T_b,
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
evalSquareDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;
  double w = xn[1];

  double T_sq = app->T_sq;
  double n0 = app->n0;
  double n_sq = app->n_sq;

  // Waterbag of half the reference density on |v_par| < 1, in w = v_par/xi with xi = sqrt(T_sq):
  // F = xi f/n on |w| < 1/xi, and G = (T_perp/T) F = F.
  double xi = sqrt(T_sq); // Normalizing thermal velocity.
  double F = 0.0;
  if (fabs(w) < 1.0 / xi) {
    F = 0.5 * n0 * xi / n_sq;
  }

  // Set normalized waterbag distribution functions [F, G].
  fout[0] = F;
  fout[1] = F;

  // No first harmonic: the blocks [M0_perp (x, y, z), N_perp (x, y, z)] vanish.
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
evalBumpDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;
  double w = xn[1];

  double T_b = app->T_b;
  double u_b = app->u_b;
  double ub = app->ub;
  double n0 = app->n0;
  double pi = app->pi;
  double vt = app->vt;
  double vtb = app->vtb;
  double ab = app->ab;
  double sb = app->sb;
  double n_b = app->n_b;

  // Maxwellian core plus a bump with a Lorentzian envelope, at v_par = u_b + xi w, xi = sqrt(T_b):
  // F = xi f/n and G = (T_perp/T) F = F.
  double xi = sqrt(T_b); // Normalizing thermal velocity.
  double v = u_b + xi * w; // Parallel velocity.
  double vb_sq = (v - ub) * (v - ub); // Squared distance to the bump.
  double f = (n0 / sqrt(2.0 * pi * vt * vt)) * exp(-v * v / (2.0 * vt * vt)) +
             (n0 / sqrt(2.0 * pi * vtb * vtb)) * exp(-vb_sq / (2.0 * vtb * vtb)) * (ab * ab) /
               (vb_sq + (sb * sb)); // Parallel distribution.
  double F = xi * f / n_b; // Normalized parallel distribution.

  // Set normalized bump distribution functions [F, G].
  fout[0] = F;
  fout[1] = F;

  // No first harmonic: the blocks [M0_perp (x, y, z), N_perp (x, y, z)] vanish.
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
evalSquareFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  double mass = app->mass;
  double n_sq = app->n_sq;
  double T_sq = app->T_sq;

  double rho = mass * n_sq; // Mass density.
  double E = 1.5 * rho * T_sq; // Total energy density (at rest).

  // Set waterbag fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E;
}

void
evalBumpFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct relax_ctx *app = ctx;

  double mass = app->mass;
  double n_b = app->n_b;
  double u_b = app->u_b;
  double T_b = app->T_b;

  double rho = mass * n_b; // Mass density.
  double mom_x = rho * u_b; // Momentum density (x-direction).
  double E = 0.5 * rho * u_b * u_b + 1.5 * rho * T_b; // Total energy density.

  // Set bump fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = mom_x;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E;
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

  // Waterbag species.
  struct gkyl_vlasov_kinetic_species square_kinetic = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalSquareDistInit, .ctx_func = &ctx},

    .collisions = {.collision_id = GKYL_LBO_COLLISIONS, .self_nu = evalNu, .self_nu_ctx = &ctx},
  };

  struct gkyl_vlasov_fluid_species square_fluid = {.init = evalSquareFluidInit, .ctx = &ctx};

  // Bump-on-tail species.
  struct gkyl_vlasov_kinetic_species bump_kinetic = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalBumpDistInit, .ctx_func = &ctx},

    .collisions = {.collision_id = GKYL_LBO_COLLISIONS, .self_nu = evalNu, .self_nu_ctx = &ctx},
  };

  struct gkyl_vlasov_fluid_species bump_fluid = {.init = evalBumpFluidInit, .ctx = &ctx};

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
         .name = "square",
         .charge = ctx.charge,
         .mass = ctx.mass,
         .type = GKYL_SPECIES_PKPM,
         .kinetic = square_kinetic,
         .fluid = square_fluid,
       },
       {
         .name = "bump",
         .charge = ctx.charge,
         .mass = ctx.mass,
         .type = GKYL_SPECIES_PKPM,
         .kinetic = bump_kinetic,
         .fluid = bump_fluid,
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

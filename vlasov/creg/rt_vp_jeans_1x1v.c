// Jeans instability of a self-gravitating collisionless medium with the Vlasov-Poisson system
// (1x1v). A Maxwellian of neutral dark matter (vt = 1, m = 1, n0 = 1) with gravitational coupling
// alpha_g = 4 pi G = 1, so that omega_J = sqrt(alpha_g m n0) = 1 and the Jeans wave number is k_J =
// omega_J/vt = 1, is perturbed in density at k/k_J = 0.5 with amplitude 1e-4. The species is
// neutral, so only the self-gravity Poisson equation nabla^2 phi_g = alpha_g m n is solved (the
// periodic solve removes the mean density, i.e. the Jeans swindle).
// Kinetic linear theory at k/k_J = 0.5 (Landau's dispersion relation with omega_pe^2 ->
// -omega_J^2): a purely growing mode with gamma = 0.6872 omega_J, so the field energy grows at 2
// gamma = 1.374 omega_J.
// Figures of merit (serendipity p2, 32 x 32 cells): the gravitational field energy, -int |grad
// phi_g|^2 / (2 alpha_g), grows in magnitude at 1.3754 (fit of ln |E| over t = 2-8) from -1.26e-07
// at t = 0 to -0.0532 at t = 10; mass conserved to round-off (below 1e-13) and total energy (the
// kinetic energy plus the gravitational field energy) to 8e-10.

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

struct jeans_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double alpha_g; // Gravitational coupling 4 pi G.
  double mass_dm; // Dark matter mass.
  double charge_dm; // Dark matter charge (neutral).

  double n0; // Reference number density.
  double vt; // Thermal velocity.

  double alpha; // Applied perturbation amplitude.
  double k0; // Perturbed wave number.

  // Derived physical quantities (using normalized code units).
  double omega_J; // Jeans frequency.
  double k_J; // Jeans wave number.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  double Lx; // Domain size (configuration space: x-direction).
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

struct jeans_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double alpha_g = 1.0; // Gravitational coupling 4 pi G.
  double mass_dm = 1.0; // Dark matter mass.
  double charge_dm = 0.0; // Dark matter charge (neutral).

  double n0 = 1.0; // Reference number density.
  double vt = 1.0; // Thermal velocity.

  double alpha = 1.0e-4; // Applied perturbation amplitude.

  // Derived physical quantities (using normalized code units).
  double omega_J = sqrt(alpha_g * mass_dm * n0); // Jeans frequency.
  double k_J = omega_J / vt; // Jeans wave number.

  double k0 = 0.5 * k_J; // Perturbed wave number.

  // Simulation parameters.
  int Nx = 32; // Cell count (configuration space: x-direction).
  int Nvx = 32; // Cell count (velocity space: vx-direction).
  double Lx = 2.0 * pi / k0; // Domain size (configuration space: x-direction).
  double vx_max = 6.0 * vt; // Domain boundary (velocity space: vx-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 10.0 / omega_J; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct jeans_ctx ctx = {
    .pi = pi,
    .alpha_g = alpha_g,
    .mass_dm = mass_dm,
    .charge_dm = charge_dm,
    .n0 = n0,
    .vt = vt,
    .alpha = alpha,
    .k0 = k0,
    .omega_J = omega_J,
    .k_J = k_J,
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
evalDmInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct jeans_ctx *app = ctx;
  double x = xn[0], vx = xn[1];

  double pi = app->pi;
  double n0 = app->n0;
  double vt = app->vt;

  double alpha = app->alpha;
  double k0 = app->k0;

  double n = n0 * (1.0 + alpha * cos(k0 * x)) * (1.0 / sqrt(2.0 * pi * vt * vt)) *
             (exp(-(vx * vx) / (2.0 * vt * vt))); // Distribution function.

  // Set distribution function.
  fout[0] = n;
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

  struct jeans_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Dark matter.
  struct gkyl_vlasov_kinetic_species dm = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalDmInit, .ctx_func = &ctx},

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Field: self-gravity only (the species is neutral, so no electrostatic solve).
  struct gkyl_vlasov_field field = {
    .field_id = GKYL_FIELD_PHI,
    .alpha_g = ctx.alpha_g,

    .poisson_bcs = {.lo_type = {GKYL_POISSON_PERIODIC}, .up_type = {GKYL_POISSON_PERIODIC}},
  };

  // Vlasov-Poisson app.
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 1,
    .lower = {-0.5 * ctx.Lx},
    .upper = {0.5 * ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 1,
    .species =
      {
        {
          .name = "dm",
          .charge = ctx.charge_dm,
          .mass = ctx.mass_dm,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = dm,
        },
      },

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

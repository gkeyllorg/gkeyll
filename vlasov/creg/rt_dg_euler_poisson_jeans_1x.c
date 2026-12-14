// Jeans instability of a self-gravitating fluid with the DG Euler equations and the Poisson field
// of the Vlasov app (1x), the fluid counterpart of rt_vp_jeans_1x1v. A neutral adiabatic gas
// (gamma = 3, cs = 1, n0 = 1, m = 1) with gravitational coupling alpha_g = 4 pi G = 1, so that
// omega_J = 1 and k_J = omega_J/cs = 1, starts in the growing mode at k/k_J = 0.5 with density
// amplitude 1e-4:
// adiabatic pressure and the flow that continuity gives the mode. Only nabla^2 phi_g = alpha_g m n
// is solved (the periodic solve removes the mean density, the Jeans swindle). Linear theory:
// omega^2 = cs^2 k^2 - omega_J^2, a growth rate gamma = 0.8660 omega_J, so the gravitational field
// energy grows at 2 gamma = 1.7321 omega_J. The fluid takes -grad(phi_g) in the kicks of the
// kick-drift-kick split between the SSP-RK3 transport steps.
//
// Figures of merit (32 cells, serendipity p1, t = 10, 87 steps): a fit of ln int |grad phi_g|^2
// over t = 1-8 gives 2 gamma = 1.7268 (-0.30%). The total energy (the fluid kinetic and internal
// energy plus the field-grav-energy file, -int |grad phi_g|^2 / (2 alpha_g)) changes by 8.2e-4 of
// the final gravitational energy; mass is conserved to round-off.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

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
  double pi; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double alpha_g; // Gravitational coupling 4 pi G.
  double mass; // Particle mass.
  double charge; // Particle charge (neutral).

  double n0; // Reference number density.
  double T0; // Temperature.
  double alpha; // Applied perturbation amplitude.
  double k; // Perturbed wave number.

  // Derived physical quantities (using normalized code units).
  double omega_J; // Jeans frequency.
  double cs; // Sound speed.
  double k_J; // Jeans wave number.
  double gamma_J; // Growth rate of the fluid Jeans instability.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  double Lx; // Domain size (configuration space: x-direction).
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
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma = 3.0; // Adiabatic index.
  double alpha_g = 1.0; // Gravitational coupling 4 pi G.
  double mass = 1.0; // Particle mass.
  double charge = 0.0; // Particle charge (neutral).

  double n0 = 1.0; // Reference number density.
  double T0 = 1.0 / 3.0; // Temperature.
  double alpha = 1.0e-4; // Applied perturbation amplitude.

  // Derived physical quantities (using normalized code units).
  double omega_J = sqrt(alpha_g * mass * n0); // Jeans frequency.
  double cs = sqrt(gas_gamma * T0 / mass); // Sound speed.
  double k_J = omega_J / cs; // Jeans wave number.
  double k = 0.5 * k_J; // Perturbed wave number.
  double gamma_J = sqrt(omega_J * omega_J - cs * cs * k * k); // Growth rate.

  // Simulation parameters.
  int Nx = 32; // Cell count (configuration space: x-direction).
  double Lx = 2.0 * pi / k; // Domain size (configuration space: x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 10.0; // Final simulation time.
  int num_frames = 10; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct jeans_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .alpha_g = alpha_g,
    .mass = mass,
    .charge = charge,
    .n0 = n0,
    .T0 = T0,
    .alpha = alpha,
    .k = k,
    .omega_J = omega_J,
    .cs = cs,
    .k_J = k_J,
    .gamma_J = gamma_J,
    .Nx = Nx,
    .Lx = Lx,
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
evalNeutInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct jeans_ctx *app = ctx;
  double x = xn[0];

  double gas_gamma = app->gas_gamma;
  double mass = app->mass;
  double n0 = app->n0;
  double T0 = app->T0;
  double alpha = app->alpha;
  double k = app->k;
  double gamma_J = app->gamma_J;

  // The growing mode of linear theory: density and adiabatic pressure perturbations with the flow
  // that continuity gives them.
  double n = n0 * (1.0 + alpha * cos(k * x));
  double p = n0 * T0 * (1.0 + gas_gamma * alpha * cos(k * x));
  double ux = -(gamma_J * alpha / k) * sin(k * x);

  // Set mass density, momentum density and total energy density.
  fout[0] = n * mass;
  fout[1] = n * mass * ux;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p / (gas_gamma - 1.0) + 0.5 * n * mass * ux * ux;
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

  // Field: self-gravity only (the species is neutral, so no electrostatic solve; the periodic
  // solve removes the mean density, the Jeans swindle).
  struct gkyl_vlasov_field field = {
    .field_id = GKYL_FIELD_PHI,
    .alpha_g = ctx.alpha_g,

    .poisson_bcs = {.lo_type = {GKYL_POISSON_PERIODIC}, .up_type = {GKYL_POISSON_PERIODIC}},
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Euler equations (HLLC fluxes).
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_euler_inp euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *neut_euler = gkyl_wv_euler_inew(&euler_inp);

  struct gkyl_vlasov_fluid_species neut = {
    .equation = neut_euler,
    .init = evalNeutInit,
    .ctx = &ctx,
  };

  // Vlasov app (fluid and Poisson field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 1,
    .species =
      {
        {
          .name = "neut",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge,
          .mass = ctx.mass,
          .fluid = neut,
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
  gkyl_wv_eqn_release(neut_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// Two-stream instability with weak LBO self-collisions with the PKPM system of equations (1x,
// normalized parallel velocity w = v_par/xi).
// Two counter-streaming Maxwellian electron beams (drift +-4 vt,
// n0/2 each, lambda_D = 1) on a neutralizing ion background are perturbed in density at k lambda_D
// = 0.1 with amplitude 1e-5; the electric field follows from Gauss's law. In the PKPM variables the
// beams are one normalized distribution F(w) with two humps at w = +-4 vt/xi, xi^2 = (T_par + 2
// T_perp)/(3 m) = 19/3, and G = (T_perp/(m xi^2)) F. A uniform magnetic field along x sets the
// field direction. LBO self-collisions at nu = 1e-4 omega_pe act on the electrons: the operator
// relaxes the two-hump F towards the isotropic Maxwellian at the total temperature, so it also
// exchanges parallel and perpendicular energy, as in Vlasov with three velocity dimensions
// (vlasov/creg/rt_vlasov_twostream_lbo_1x1v.c has one and relaxes to a different temperature).
// The fluid-field coupling is advanced explicitly within the SSP-RK3 step.
// Kinetic linear theory without collisions: a purely growing mode with gamma = 0.2770 omega_pe
// (cold-beam limit 0.308).
// Figures of merit (64 x 32 cells): the field energy grows at gamma = 0.2760 over t = 20-40 and
// saturates at t = 45.4 with peak energy 49.9. It is 34.0 at t = 48 and 26.2 at t = 50. Electron
// number is conserved to round-off (below 5e-13).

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

struct twostream_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double n0; // Reference number density.
  double vt; // Thermal velocity of each beam.
  double Vx_drift; // Drift velocity of each beam (x-direction).
  double lambda_D; // Electron Debye length.
  double alpha; // Applied perturbation amplitude.
  double nu; // Collision frequency (units of the plasma frequency).
  double B0; // Magnetic field along x (sets the field direction b).

  double T_par; // Parallel temperature of the two-beam state.
  double T_perp; // Perpendicular temperature.
  double xi; // Thermal speed of the two-beam state.
  double kx; // Perturbed wave number (x-direction).
  double omega_pe; // Electron plasma frequency.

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

struct twostream_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.

  double n0 = 1.0; // Reference number density.
  double vt = 1.0; // Thermal velocity of each beam.
  double Vx_drift = 4.0; // Drift velocity of each beam (x-direction).
  double lambda_D = 1.0; // Electron Debye length.
  double alpha = 1.0e-5; // Applied perturbation amplitude.
  double nu = 1.0e-4; // Collision frequency (units of the plasma frequency).
  double B0 = 1.0; // Magnetic field along x (sets the field direction b).

  double T_par =
    mass_elc * (vt * vt + Vx_drift * Vx_drift); // Parallel temperature of the two-beam state.
  double T_perp = mass_elc * vt * vt; // Perpendicular temperature.
  double xi =
    sqrt((T_par + 2.0 * T_perp) / (3.0 * mass_elc)); // Thermal speed of the two-beam state.
  double kx = 0.1 / lambda_D; // Perturbed wave number (x-direction).
  double omega_pe = vt / lambda_D; // Electron plasma frequency.

  // Simulation parameters.
  int Nx = 64; // Cell count (configuration space: x-direction).
  int Nvx = 32; // Cell count (velocity space: normalized parallel velocity w).
  double Lx = 2.0 * pi / kx; // Domain size (configuration space: x-direction).
  double vx_max = 16.0 * vt / xi; // Domain boundary (velocity space: w = v_par/xi).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 50.0 / omega_pe; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct twostream_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .n0 = n0,
    .vt = vt,
    .Vx_drift = Vx_drift,
    .lambda_D = lambda_D,
    .alpha = alpha,
    .nu = nu,
    .B0 = B0,
    .T_par = T_par,
    .T_perp = T_perp,
    .xi = xi,
    .kx = kx,
    .omega_pe = omega_pe,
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
evalElcDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct twostream_ctx *app = ctx;
  double w = xn[1];

  double Vx_drift = app->Vx_drift;
  double xi = app->xi;
  double vt = app->vt;
  double pi = app->pi;
  double T_perp = app->T_perp;
  double mass_elc = app->mass_elc;

  double wd = Vx_drift / xi; // Beam drift in w.
  double s2 = (vt * vt) / (xi * xi); // Variance of each beam in w.
  double F = 0.5 * (exp(-0.5 * (w - wd) * (w - wd) / s2) + exp(-0.5 * (w + wd) * (w + wd) / s2)) /
             sqrt(2.0 * pi * s2); // Two-hump normalized parallel distribution.
  double G =
    (T_perp / (mass_elc * xi * xi)) * F; // Perpendicular-temperature weighted distribution.

  // Set normalized electron distribution functions [F, G].
  fout[0] = F;
  fout[1] = G;

  // No first harmonic: the blocks [M0_perp (x, y, z), N_perp (x, y, z)] vanish.
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
evalElcFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct twostream_ctx *app = ctx;
  double x = xn[0];

  double mass_elc = app->mass_elc;
  double n0 = app->n0;
  double alpha = app->alpha;
  double kx = app->kx;
  double xi = app->xi;

  double rho = mass_elc * n0 * (1.0 + alpha * cos(kx * x)); // Electron mass density.
  double E = 1.5 * rho * xi * xi; // Electron total energy density (zero net flow).

  // Set electron fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E;
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct twostream_ctx *app = ctx;

  double nu = app->nu;

  // Set collision frequency.
  fout[0] = nu;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct twostream_ctx *app = ctx;
  double x = xn[0];

  double alpha = app->alpha;
  double kx = app->kx;

  double Ex = -alpha * sin(kx * x) / kx; // Electric field from Gauss's law.

  // Set electric field, magnetic field and correction potentials.
  fout[0] = Ex;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
evalExternalFieldInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct twostream_ctx *app = ctx;

  double B0 = app->B0;

  // Set external electric and magnetic fields.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = B0;
  fout[4] = 0.0;
  fout[5] = 0.0;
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

  struct twostream_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons.
  struct gkyl_vlasov_kinetic_species elc_kinetic = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalElcDistInit, .ctx_func = &ctx},

    .collisions = {.collision_id = GKYL_LBO_COLLISIONS, .self_nu = evalNu, .self_nu_ctx = &ctx},
  };

  struct gkyl_vlasov_fluid_species elc_fluid = {.init = evalElcFluidInit, .ctx = &ctx};

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .ext_em = evalExternalFieldInit,
    .ext_em_ctx = &ctx,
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

    .use_explicit_sources = true,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 1,
    .species = {{
      .name = "elc",
      .charge = ctx.charge_elc,
      .mass = ctx.mass_elc,
      .type = GKYL_SPECIES_PKPM,
      .kinetic = elc_kinetic,
      .fluid = elc_fluid,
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

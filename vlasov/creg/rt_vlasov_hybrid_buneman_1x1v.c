// Buneman instability with kinetic electrons and a DG Euler fluid for the ions (1x1v), the hybrid
// twin of vlasov/creg/rt_vlasov_buneman_1x1v.c. Parameters follow entry JE33 of Ammar's Simulation
// Journal (https://ammar-hakim.org/sj/je/je33/je33-buneman.html): m_i/m_e = 25, electron drift
// 0.159 so that k v_d = omega_pe for the box mode k = 2 pi, vte = 0.02, density perturbation 1e-5
// of the electrons with the electric field from Gauss's law. The ions are a fluid (gamma = 5/3,
// HLLC flux) with the temperature of the kinetic test (vti = 0.001), coupled to the field by the
// implicit source step of the staggered operator split; the electrons deposit their current in that
// step as a known current. The ghost current cancels the net current of the electrons and of the
// ion fluid, so that Ampere's law reduces to the periodic Poisson problem (see JE33). LBO
// self-collisions act on the electrons at the frequency the app computes from the local moments
// (Spitzer: nu_ee = nu_frac alpha_E n_e / (2 vtsq_e)^(3/2)), with nu_frac = 1.8046e-8 as in the
// PKPM tests of this problem (vlasov/creg/rt_pkpm_nonuniformv_hybrid_buneman_1x.c and
// rt_pkpm_nonuniformv_hybrid_buneman_explicit_1x.c): the formula gives nu_ee = 5.93e-5 omega_pe at
// t = 0. Collisions between a kinetic species and a fluid species are not supported, so there is no
// electron-ion friction here, while the PKPM electrons also exchange momentum and energy with the
// ion fluid (by the formula nu_ei = 1.006e-4 omega_pe at t = 0), which heats them by 14.6% up to t
// = 40. In one velocity dimension the self-collisions conserve the drift and the temperature of the
// electrons: the figures below are not the values the PKPM tests should reproduce.
//
// Collisionless linear theory: 1 + chi_e + chi_i = 0 with chi_e = (1 + zeta Z(zeta)) / (k vte /
// omega_pe)^2, zeta = (omega - k v_d) / (sqrt(2) k vte), of the drifting Maxwellian and chi_i =
// -omega_pi^2 / (omega^2 - gamma k^2 vti^2) of the adiabatic fluid gives the growth rate 0.19764
// omega_pe and omega_r = 0.14251 omega_pe at k = 2 pi (0.19758 and 0.14254 with kinetic ions).
//
// Figures of merit (tensor p1, hybrid basis of the electrons, 16 x 64 cells, 4113 steps, omega_pe
// dt = 0.021, the CFL limit of the light wave): the field energy epsilon_0 / 2 int E^2 dx grows at
// 0.1975 omega_pe over t = 20-50 (-0.1%; 0.1972 over t = 25-55), and at 0.1946 over t = 20-65, the
// window of the kinetic test (0.1913 in vlasov/luareg/rt_vlasov_buneman_1x1v_tensor_p1.lua, the
// tensor p1 twin of that test on the same grid, which has the electron-ion friction). It peaks at
// 3.1e-3 at t = 72.2 and is 6.8e-4 at t = 80 (that twin: 3.1e-3 at t = 72.8 and 4.9e-4). The total
// energy (field and electrons from the histories, ion fluid from the frames) changes by 3e-10 up to
// t = 40 and by 4.9e-6 up to t = 80, the electron number by less than 1e-12, and the mean of E_x
// stays below 5e-13 of its maximum. The total momentum changes by 7e-5 up to t = 60 and by +14.3%
// through saturation (+0.6% in the kinetic twin).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_euler.h>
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

struct hybrid_buneman_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double mass_ion; // Ion mass.
  double charge_elc; // Electron charge.
  double charge_ion; // Ion charge.

  double n0; // Reference number density.
  double Vx_drift_elc; // Electron drift velocity.
  double vte; // Electron thermal velocity.
  double vti; // Ion thermal velocity.
  double gas_gamma; // Adiabatic index of the ion fluid.

  double alpha; // Applied perturbation amplitude.
  double nu_frac; // Scaling of the computed (Spitzer) collision frequencies.

  // Derived physical quantities (using normalized code units).
  double Te; // Electron temperature.
  double Ti; // Ion temperature.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double kx; // Perturbed wave number (x-direction).
  double vx_max_elc; // Domain boundary (electron velocity space: vx-direction).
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

struct hybrid_buneman_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double mass_ion = 25.0; // Ion mass.
  double charge_elc = -1.0; // Electron charge.
  double charge_ion = 1.0; // Ion charge.

  double n0 = 1.0; // Reference number density.
  double Vx_drift_elc = 0.159; // Electron drift velocity.
  double vte = 0.02; // Electron thermal velocity.
  double vti = 0.001; // Ion thermal velocity.
  double gas_gamma = 5.0 / 3.0; // Adiabatic index of the ion fluid.

  double alpha = 1.0e-5; // Applied perturbation amplitude.
  double nu_frac = 1.8046e-8; // Scaling of the computed (Spitzer) collision frequencies.

  // Derived physical quantities (using normalized code units).
  double Te = (vte * vte) * mass_elc; // Electron temperature.
  double Ti = (vti * vti) * mass_ion; // Ion temperature.

  // Simulation parameters.
  int Nx = 16; // Cell count (configuration space: x-direction).
  int Nvx = 64; // Cell count (velocity space: vx-direction).
  double Lx = 1.0; // Domain size (configuration space: x-direction).
  // Perturbed wave number (x-direction); kx * Vx_drift_elc is close to the electron plasma frequency.
  double kx = 2.0 * pi / Lx;
  double vx_max_elc =
    6.0 * Vx_drift_elc; // Domain boundary (electron velocity space: vx-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 80.0; // Final simulation time.
  int num_frames = 2; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct hybrid_buneman_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .mass_ion = mass_ion,
    .charge_elc = charge_elc,
    .charge_ion = charge_ion,
    .n0 = n0,
    .Vx_drift_elc = Vx_drift_elc,
    .vte = vte,
    .vti = vti,
    .gas_gamma = gas_gamma,
    .alpha = alpha,
    .nu_frac = nu_frac,
    .Te = Te,
    .Ti = Ti,
    .Nx = Nx,
    .Nvx = Nvx,
    .Lx = Lx,
    .kx = kx,
    .vx_max_elc = vx_max_elc,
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
evalElcDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_buneman_ctx *app = ctx;
  double x = xn[0];

  double n0 = app->n0;
  double alpha = app->alpha;
  double kx = app->kx;

  // Set electron total number density.
  fout[0] = n0 * (1.0 + alpha * cos(kx * x));
}

void
evalElcTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_buneman_ctx *app = ctx;

  // Set electron isotropic temperature.
  fout[0] = app->Te;
}

void
evalElcVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_buneman_ctx *app = ctx;

  // Set electron drift velocity.
  fout[0] = app->Vx_drift_elc;
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_buneman_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;

  // Uniform ions at rest. Set mass density, momentum density and total energy density.
  fout[0] = app->mass_ion * app->n0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = app->n0 * app->Ti / (gas_gamma - 1.0);
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_buneman_ctx *app = ctx;
  double x = xn[0];

  double alpha = app->alpha;
  double kx = app->kx;

  double Ex = -alpha * sin(kx * x) / kx; // Total electric field (x-direction).
  double Ey = 0.0; // Total electric field (y-direction).
  double Ez = 0.0; // Total electric field (z-direction).

  double Bx = 0.0; // Total magnetic field (x-direction).
  double By = 0.0; // Total magnetic field (y-direction).
  double Bz = 0.0; // Total magnetic field (z-direction).

  // Set electric field.
  fout[0] = Ex;
  fout[1] = Ey, fout[2] = Ez;
  // Set magnetic field.
  fout[3] = Bx;
  fout[4] = By;
  fout[5] = Bz;
  // Set correction potentials.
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

  struct hybrid_buneman_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons (kinetic).
  struct gkyl_vlasov_kinetic_species elc = {
    .lower = {-ctx.vx_max_elc},
    .upper = {ctx.vx_max_elc},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalElcDensityInit,
        .ctx_density = &ctx,
        .temp = evalElcTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalElcVDriftInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
      },

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .nu_frac = ctx.nu_frac,
      },

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Ions (adiabatic fluid, HLLC fluxes).
  struct gkyl_wv_euler_inp euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_euler_inew(&euler_inp);
  struct gkyl_vlasov_fluid_species ion = {.equation = ion_euler, .init = evalIonInit, .ctx = &ctx};

  // Field. The "ghost" current cancels the net current of the electrons and the ion fluid, so
  // that Ampere's law dE/dt = -J/epsilon0 is equivalent to a Poisson solve with periodic boundary
  // conditions.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .use_ghost_current = true,

    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Vlasov-Maxwell app. The tensor basis at polynomial order 1 gives the kinetic species the
  // hybrid phase-space basis (order 1 in x, order 2 in v).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = GKYL_BASIS_MODAL_TENSOR,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 2,
    .species =
      {{
         .name = "elc",
         .charge = ctx.charge_elc,
         .mass = ctx.mass_elc,
         .type = GKYL_SPECIES_VLASOV,
         .kinetic = elc,
       },
       {
         .name = "ion",
         .charge = ctx.charge_ion,
         .mass = ctx.mass_ion,
         .type = GKYL_SPECIES_FLUID,
         .fluid = ion,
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
  gkyl_wv_eqn_release(ion_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

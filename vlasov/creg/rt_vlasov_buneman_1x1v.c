// Buneman instability with the Vlasov-Maxwell system (1x1v).
// Parameters follow entry JE33 of Ammar's Simulation Journal
// (https://ammar-hakim.org/sj/je/je33/je33-buneman.html): m_i/m_e = 25, electron drift 0.159 so
// that k v_d = omega_pe for the box mode k = 2 pi, vte = 0.02, vti = 0.001, density perturbation
// 1e-5 with the electric field from Gauss's law. The ghost current cancels the net current so that
// Ampere's law reduces to the periodic Poisson problem (see JE33).
// LBO collisions act on both species, self- and cross-collisions, at the frequencies the app
// computes from the local moments (Spitzer: nu_sr = nu_frac alpha_E (m_s + m_r) / (2 m_s) n_r /
// (vtsq_s + vtsq_r)^(3/2), so that m_e n_e nu_ei = m_i n_i nu_ie at every point), with nu_frac =
// 1.8046e-8 as in the PKPM tests of this problem (vlasov/creg/rt_pkpm_nonuniformv_buneman_1x.c and
// rt_pkpm_nonuniformv_buneman_explicit_1x.c). At t = 0 the formula gives nu_ei = 1.000e-4 omega_pe,
// nu_ie = (m_e/m_i) nu_ei, nu_ee = 5.93e-5 and nu_ii = 3.33e-4; the kinetic operator floors vtsq at
// dv^2/6 of the velocity grid when it forms the frequencies, and the ion cells are 4 vti wide
// (without the floor, as in the PKPM tests, the formula gives nu_ei = 1.006e-4 and nu_ii =
// 1.45e-3). The friction slows the drift by 0.32% up to t = 40 (it decays at 8.93e-5 over t <= 20;
// by the formula nu_ei + nu_ie falls from 1.040e-4 as the electrons heat, to nu_ei = 6.22e-5 with
// the temperatures of the run at t = 40) and raises the electron temperature by 37.4%, as the
// formulas d(u_e - u_i)/dt = -(nu_ei + nu_ie) (u_e - u_i) and dT_e/dt = 2 (m_i/(m_e + m_i)) nu_ei
// m_e (u_e - u_i)^2 integrated with these rates give (0.32%, 8.93e-5 and 37.4%): with one velocity
// dimension the frictional heat goes into one degree of freedom. A PKPM species has three (2/3 in
// place of 2: 14.6% in those tests), so the figures of this test are not the values the PKPM tests
// should reproduce.
// Collisionless kinetic linear theory at k = 2 pi: gamma = 0.1976 omega_pe, omega_r = 0.1425
// omega_pe (cold-beam maximum 0.235).
// Figures of merit (serendipity p2, 16 x 64 cells): W_E = (epsilon_0/2) int E_x^2 dx (the
// field-energy diagnostic) grows as exp(2 gamma t) with gamma = 0.1916 (least-squares fit of ln W_E
// over t = 20-65) and saturates at t = 72.9 (maximum of W_E, 3.51e-03); electron number conserved
// to round-off (below 1e-12). Most of the difference from the linear theory is the heating of the
// electrons: over t = 20-50 the run grows at 0.1946, and the collisionless theory with the drift
// and the temperatures of the run gives 0.1951. The total energy (field and both species, from the
// histories) has changed by less than 5e-11 of itself at t = 60 and by +1.4e-4 at t = 80, after the
// saturation.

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

struct buneman_ctx {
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
  double Vx_drift_ion; // Ion drift velocity.
  double vte; // Electron thermal velocity.
  double vti; // Ion thermal velocity.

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
  double vx_max_ion; // Domain boundary (ion velocity space: vx-direction).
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

struct buneman_ctx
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
  double Vx_drift_ion = 0.0; // Ion drift velocity.
  double vte = 0.02; // Electron thermal velocity.
  double vti = 0.001; // Ion thermal velocity.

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
  double vx_max_ion = 128.0 * vti; // Domain boundary (ion velocity space: vx-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 80.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct buneman_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .mass_ion = mass_ion,
    .charge_elc = charge_elc,
    .charge_ion = charge_ion,
    .n0 = n0,
    .Vx_drift_elc = Vx_drift_elc,
    .Vx_drift_ion = Vx_drift_ion,
    .vte = vte,
    .vti = vti,
    .alpha = alpha,
    .nu_frac = nu_frac,
    .Te = Te,
    .Ti = Ti,
    .Nx = Nx,
    .Nvx = Nvx,
    .Lx = Lx,
    .kx = kx,
    .vx_max_elc = vx_max_elc,
    .vx_max_ion = vx_max_ion,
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
  struct buneman_ctx *app = ctx;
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
  struct buneman_ctx *app = ctx;

  // Set electron isotropic temperature.
  fout[0] = app->Te;
}

void
evalElcVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct buneman_ctx *app = ctx;

  // Set electron drift velocity.
  fout[0] = app->Vx_drift_elc;
}

void
evalIonDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct buneman_ctx *app = ctx;

  // Set ion total number density.
  fout[0] = app->n0;
}

void
evalIonTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct buneman_ctx *app = ctx;

  // Set ion isotropic temperature.
  fout[0] = app->Ti;
}

void
evalIonVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct buneman_ctx *app = ctx;

  // Set ion drift velocity.
  fout[0] = app->Vx_drift_ion;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct buneman_ctx *app = ctx;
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

  struct buneman_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons.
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
        .num_cross_collisions = 1,
        .collide_with = {"ion"},
      },

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Ions.
  struct gkyl_vlasov_kinetic_species ion = {
    .lower = {-ctx.vx_max_ion},
    .upper = {ctx.vx_max_ion},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalIonDensityInit,
        .ctx_density = &ctx,
        .temp = evalIonTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalIonVDriftInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
      },

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .nu_frac = ctx.nu_frac,
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
      },

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Field. The "ghost" current cancels the net current, so that Ampere's law
  // dE/dt = -J/epsilon0 is equivalent to a Poisson solve with periodic boundary conditions.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .use_ghost_current = true,

    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Vlasov-Maxwell app.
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
      {
        {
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
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = ion,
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

// Sheath formation at an electron-emitting wall with the Vlasov-Maxwell system of equations, run
// to a steady state. The setup of the sheath test (symmetry boundary at x = 0, conducting wall
// at x = Lx, a boundary-flux source replacing the particles lost to the wall, BGK collisions
// holding the pre-sheath at its source temperature, the position map clustering the cells at
// the wall) with the real ion mass and secondary electron emission from the wall: the energy-
// dependent emission model of Bradshaw and Srinivasan (2024, PSST 33, 035008) with the copper
// fits of Furman and Pivi (true secondaries with a Gaussian spectrum, elastic backscattering)
// scaled to Te = 10 eV.
// Figures of merit at steady state, from frame 1 and the yield diagnostic (serendipity p2, 16 x 24
// cells, t = 4000/omega_pe; Te0 = 1 is the source temperature, c_s = sqrt(Te0/mi), n_mid the ion
// density at x = 0, wall values at x = Lx): the flux-weighted true-secondary yield is 0.188 and the
// total yield, 1 - Gamma_e/Gamma_in with Gamma_e the net electron wall flux (M1) and Gamma_in the
// incoming electron flux of the yield diagnostic, is 0.62, below the Hobbs-Wesson critical yield
// 1 - 8.3 sqrt(me/mi) = 0.81, so the sheath stays monotonic (E_x > 0 everywhere); the
// midplane-to-wall potential drop int E_x dx gives e*dphi/Te0 = 2.27, and the Hobbs-Wesson
// floating-potential shift -ln(1 - delta) for this total yield is 0.96, so the drop without
// emission would be about 3.23 (an estimate from this run, not a separate run); the ion wall flux /
// (n_mid c_s) = 0.71 and the ion speed at the wall M1/M0 = 2.48 c_s; the net electron and ion wall
// fluxes balance to 1e-4. The emitted distribution and the yield diagnostic
// (<species>_bc_up_yield.gkyl: yield and incoming flux) are written at every frame.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_bc_emission.h>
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

struct sheath_ctx {
  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.

  double n0; // Reference number density.
  double Vx_drift_elc; // Electron drift velocity (x-direction).
  double Vx_drift_ion; // Ion drift velocity (x-direction).

  // Derived physical quantities (using normalized code units).
  double Te; // Electron temperature.
  double Ti; // Ion temperature.

  double vte; // Electron thermal velocity.
  double vti; // Ion thermal velocity.

  double lambda_D; // Electron Debye length.
  double omega_pe; // Electron plasma frequency.

  double nu_ee; // Electron-electron collision frequency (upstream).
  double nu_ii; // Ion-ion collision frequency (upstream).

  // Secondary electron emission from the wall: the copper fits of Furman and Pivi (2002) with
  // every energy expressed in units of the electron temperature (the fits are in eV; here
  // Te = 10 eV). The emitted spectrum is the Gaussian in log-energy, the true-secondary yield
  // is the Furman-Pivi fit and the elastic backscattering is the Furman-Pivi low-energy fit.
  double Te_eV; // Electron temperature the emission fits are scaled with (eV).
  double E_0; // Spectrum: peak energy (units of Te).
  double tau; // Spectrum: width in log-energy.
  double deltahat_ts; // Yield: peak true-secondary yield.
  double Ehat_ts; // Yield: energy of the peak yield (units of Te).
  double t1, t2, t3, t4; // Yield: angular-dependence parameters (unused in 1V).
  double s; // Yield: shape parameter.
  double P1_inf; // Elastic: backscattering probability at high energy.
  double P1_hat; // Elastic: backscattering probability at zero energy.
  double E_hat; // Elastic: energy of the peak backscattering (units of Te).
  double W; // Elastic: decay energy of the backscattering (units of Te).
  double p; // Elastic: shape parameter.
  double t_bound; // Time over which the emission is ramped up from zero.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double Ls; // Domain size (source).
  double L_nu; // Extent of the collisional (fixed-temperature) region.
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

struct sheath_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 =
    1.0 /
    25.0; // Permeability of free space (speed of light = 5 vte, the electron velocity-grid edge).
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_ion = 1836.153; // Ion mass.
  double charge_ion = 1.0; // Ion charge.

  double n0 = 1.0; // Reference number density.
  double Vx_drift_elc = 0.0; // Electron drift velocity (x-direction).
  double Vx_drift_ion = 0.0; // Ion drift velocity (x-direction).

  // Derived physical quantities (using normalized code units).
  double Te = 1.0 * charge_ion; // Electron temperature.
  double Ti = 1.0 * charge_ion; // Ion temperature.

  double vte = sqrt(Te / mass_elc); // Electron thermal velocity.
  double vti = sqrt(Ti / mass_ion); // Ion thermal velocity.

  double lambda_D = sqrt(epsilon0 * Te / (n0 * charge_ion * charge_ion)); // Electron Debye length.
  double omega_pe =
    sqrt(n0 * charge_ion * charge_ion / (epsilon0 * mass_elc)); // Electron plasma frequency.

  double nu_ee = vte / (5.0 * lambda_D); // Electron-electron collision frequency (upstream).
  double nu_ii = vti / (5.0 * lambda_D); // Ion-ion collision frequency (upstream).

  // Secondary electron emission (copper, Furman and Pivi 2002), energies in units of Te.
  double Te_eV = 10.0; // Electron temperature the emission fits are scaled with (eV).
  double E_0 = 1.97 / Te_eV; // Spectrum: peak energy (units of Te).
  double tau = 0.88; // Spectrum: width in log-energy.
  double deltahat_ts = 1.885; // Yield: peak true-secondary yield.
  double Ehat_ts = 276.8 / Te_eV; // Yield: energy of the peak yield (units of Te).
  double t1 = 0.66, t2 = 0.8, t3 = 0.7, t4 = 1.0; // Yield: angular-dependence parameters.
  double s = 1.54; // Yield: shape parameter.
  double P1_inf = 0.02; // Elastic: backscattering probability at high energy.
  double P1_hat = 0.496; // Elastic: backscattering probability at zero energy.
  double E_hat = 1.0e-6 / Te_eV; // Elastic: energy of the peak backscattering (units of Te).
  double W = 60.86 / Te_eV; // Elastic: decay energy of the backscattering (units of Te).
  double p = 1.0; // Elastic: shape parameter.

  // Simulation parameters.
  int Nx = 16; // Cell count (configuration space: x-direction).
  int Nvx = 24; // Cell count (velocity space: vx-direction).
  double Lx = 64.0 * lambda_D; // Domain size (configuration space: x-direction).
  double Ls = 40.0 * lambda_D; // Domain size (source).
  double L_nu = 32.0 * lambda_D; // Extent of the collisional (fixed-temperature) region.
  double vx_max_elc = 5.0 * vte; // Domain boundary (electron velocity space: vx-direction).
  double vx_max_ion = 8.0 * vti; // Domain boundary (ion velocity space: vx-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 4000.0 / omega_pe; // Final simulation time.
  double t_bound = 500.0 / omega_pe; // Time over which the emission is ramped up from zero.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sheath_ctx ctx = {
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .n0 = n0,
    .Vx_drift_elc = Vx_drift_elc,
    .Vx_drift_ion = Vx_drift_ion,
    .Te = Te,
    .Ti = Ti,
    .vte = vte,
    .vti = vti,
    .lambda_D = lambda_D,
    .omega_pe = omega_pe,
    .nu_ee = nu_ee,
    .nu_ii = nu_ii,
    .Te_eV = Te_eV,
    .E_0 = E_0,
    .tau = tau,
    .deltahat_ts = deltahat_ts,
    .Ehat_ts = Ehat_ts,
    .t1 = t1,
    .t2 = t2,
    .t3 = t3,
    .t4 = t4,
    .s = s,
    .P1_inf = P1_inf,
    .P1_hat = P1_hat,
    .E_hat = E_hat,
    .W = W,
    .p = p,
    .t_bound = t_bound,
    .Nx = Nx,
    .Nvx = Nvx,
    .Lx = Lx,
    .Ls = Ls,
    .L_nu = L_nu,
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
  struct sheath_ctx *app = ctx;

  double n0 = app->n0;

  // Set electron total number density.
  fout[0] = n0;
}

void
evalElcTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double Te = app->Te;

  // Set electron isotropic temperature..
  fout[0] = Te;
}

void
evalElcVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double Vx_drift_elc = app->Vx_drift_elc;

  // Set electron drift velocity.
  fout[0] = Vx_drift_elc;
}

void
evalElcSourceDensityInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct sheath_ctx *app = ctx;
  double x = xn[0];

  double Ls = app->Ls;

  double n = 0.0;

  if (x < Ls) {
    n = 2.0 * (Ls - x) / Ls; // Electron source total number density (inside the source region).
  } else {
    n = 0.0; // Electron source total number density (outside the source region).
  }

  // Set electron source total number density.
  fout[0] = n;
}

void
evalElcSourceTempInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct sheath_ctx *app = ctx;

  double Te = app->Te;

  // Set electron source isotropic temperature.
  fout[0] = Te;
}

void
evalElcSourceVDriftInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct sheath_ctx *app = ctx;

  double Vx_drift_elc = app->Vx_drift_elc;

  // Set electron source drift velocity.
  fout[0] = Vx_drift_elc;
}

void
evalIonDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double n0 = app->n0;

  // Set ion total number density.
  fout[0] = n0;
}

void
evalIonTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double Ti = app->Ti;

  // Set ion isotropic temperature..
  fout[0] = Ti;
}

void
evalIonVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double Vx_drift_ion = app->Vx_drift_ion;

  // Set ion drift velocity.
  fout[0] = Vx_drift_ion;
}

void
evalIonSourceDensityInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct sheath_ctx *app = ctx;
  double x = xn[0];

  double Ls = app->Ls;

  double n = 0.0;

  if (x < Ls) {
    n = 2.0 * (Ls - x) / Ls; // Ion source total number density (inside the source region).
  } else {
    n = 0.0; // Ion source total number density (outside the source region).
  }

  // Set ion source total number density.
  fout[0] = n;
}

void
evalIonSourceTempInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct sheath_ctx *app = ctx;

  double Ti = app->Ti;

  // Set ion source isotropic temperature..
  fout[0] = Ti;
}

void
evalIonSourceVDriftInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct sheath_ctx *app = ctx;

  double Vx_drift_ion = app->Vx_drift_ion;

  // Set ion source drift velocity.
  fout[0] = Vx_drift_ion;
}

// Position map clustering the cells at the wall (x = Lx): the cell size goes from
// (1 + A) * Lx / Nx at the symmetry boundary to (1 - A) * Lx / Nx at the wall.
void
mapc2p_pos(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct sheath_ctx *app = ctx;
  double x_c = xc[0];

  double Lx = app->Lx;
  double A = 0.8;

  xp[0] = (1.0 + A) * x_c - A * (x_c * x_c) / Lx;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double Ex = 0.0; // Total electric field (x-direction).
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

void
evalElcNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double x = xn[0];

  double nu_ee = app->nu_ee;
  double lambda_D = app->lambda_D;
  double L_nu = app->L_nu;

  double nu = nu_ee / (1.0 + exp((x - L_nu) / (6.0 * lambda_D))); // Electron collision frequency.

  // Set electron collision frequency.
  fout[0] = nu;
}

void
evalIonNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double x = xn[0];

  double nu_ii = app->nu_ii;
  double lambda_D = app->lambda_D;
  double L_nu = app->L_nu;

  double nu = nu_ii / (1.0 + exp((x - L_nu) / (6.0 * lambda_D))); // Ion collision frequency.

  // Set ion collision frequency.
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

  struct sheath_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Secondary electron emission at the wall, driven by the electrons hitting it. The models
  // take the unit charge that converts m v^2 / 2 to the energy unit of the fits; with the fits
  // scaled to Te and Te = 1 in code units, that charge is 1.
  char impact_species[1][128] = {"elc"};
  struct gkyl_emission_spectrum_model *spectrum_model[1] = {
    gkyl_emission_spectrum_gaussian_new(1.0, ctx.E_0, ctx.tau, app_args.use_gpu)
  };
  struct gkyl_emission_yield_model *yield_model[1] = {gkyl_emission_yield_furman_pivi_new(
    1.0, ctx.deltahat_ts, ctx.Ehat_ts, ctx.t1, ctx.t2, ctx.t3, ctx.t4, ctx.s, app_args.use_gpu
  )};
  struct gkyl_emission_elastic_model *elastic_model = gkyl_emission_elastic_furman_pivi_new(
    1.0, ctx.P1_inf, ctx.P1_hat, ctx.E_hat, ctx.W, ctx.p, app_args.use_gpu
  );
  struct gkyl_bc_emission_ctx *emission = gkyl_bc_emission_new(
    1, ctx.t_bound, true, spectrum_model, yield_model, elastic_model, impact_species
  );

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
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalElcNu,
        .self_nu_ctx = &ctx,
        .fixed_temp_relax = true,
      },

    .source =
      {
        .source_id = GKYL_BFLUX_SOURCE,
        .source_length = ctx.Ls,
        .source_species = "ion",

        .num_sources = 1,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_VLASOV_LTE,
            .density = evalElcSourceDensityInit,
            .ctx_density = &ctx,
            .temp = evalElcSourceTempInit,
            .ctx_temp = &ctx,
            .V_drift = evalElcSourceVDriftInit,
            .ctx_V_drift = &ctx,
          },
      },

    .bcx =
      {
        .lower = {.type = GKYL_SPECIES_REFLECT},
        .upper = {.type = GKYL_SPECIES_EMISSION, .aux_ctx = emission},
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
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalIonNu,
        .self_nu_ctx = &ctx,
        .fixed_temp_relax = true,
      },

    .source =
      {
        .source_id = GKYL_BFLUX_SOURCE,
        .source_length = ctx.Ls,
        .source_species = "ion",

        .num_sources = 1,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_VLASOV_LTE,
            .density = evalIonSourceDensityInit,
            .ctx_density = &ctx,
            .temp = evalIonSourceTempInit,
            .ctx_temp = &ctx,
            .V_drift = evalIonSourceVDriftInit,
            .ctx_V_drift = &ctx,
          },
      },

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_ABSORB}},

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_FIELD_SYM_WALL}, .upper = {.type = GKYL_FIELD_PEC_WALL}},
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

    .geometry =
      {
        .mapc2p_pos[0] = {.mapc2p_pos_func = mapc2p_pos, .mapc2p_pos_ctx = &ctx},
        .topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}},
      },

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
  gkyl_bc_emission_release(emission);
  gkyl_emission_spectrum_model_release(spectrum_model[0]);
  gkyl_emission_yield_model_release(yield_model[0]);
  gkyl_emission_elastic_model_release(elastic_model);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_const.h>
#include <gkyl_gyrokinetic.h>
#include <gkyl_gyrokinetic_run.h>
#include <gkyl_util.h>

#include <rt_arg_parse.h>

struct sheath_ctx {
  int cdim, vdim; // Dimensionality.

  // Physical constants (using non-normalized physical units).
  double epsilon0; // Permittivity of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Proton mass.
  double charge_ion; // Proton charge.

  double Te; // Electron temperature.
  double Ti; // Ion temperature.
  double n0; // Reference number density (1 / m^3).
  double nD0;
  double TD0;

  double B_axis; // Magnetic field axis (simple toroidal coordinates).
  double R0; // Major radius (simple toroidal coordinates).
  double a0; // Minor axis (simple toroidal coordinates).

  double nu_frac; // Collision frequency fraction.

  double k_perp_rho_s; // Product of perpendicular wavenumber and ion-sound gyroradius.

  // Derived physical quantities (using non-normalized physical units).
  double R; // Radial coordinate (simple toroidal coordinates).
  double B0; // Reference magnetic field strength (Tesla).

  double log_lambda_elc; // Electron Coulomb logarithm.
  double log_lambda_ion; // Ion Coulomb logarithm.
  double nu_elc; // Electron collision frequency.
  double nu_ion; // Ion collision frequency.
  double nu_elc_ion; // Electron-ion collision frequency.
  double nu_ion_elc; // Ion-electron collision frequency.

  double c_s; // Sound speed.
  double vte; // Electron thermal velocity.
  double vti; // Ion thermal velocity.
  double vtD0; // D0 thermal velocity.
  double omega_ci; // Ion cyclotron frequency.
  double rho_s; // Ion-sound gyroradius.

  double k_perp; // Perpendicular wavenumber (for Poisson solver).

  double n_src; // Source number density.
  double T_src; // Source temperature.

  double c_s_src; // Source sound speed.
  double n_peak; // Peak number density.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Ny; // Cell count (configuration space: y-direction).
  int Nz; // Cell count (configuration space: z-direction).
  int Nvpar; // Cell count (velocity space: parallel velocity direction).
  int Nmu; // Cell count (velocity space: magnetic moment direction).
  int cells[GKYL_MAX_DIM]; // Number of cells in all directions.
  double Lx; // Domain size (configuration space: x-direction).
  double Ly; // Domain size (configuration space: y-direction).
  double Lz; // Domain size (configuration space: z-direction).
  double vpar_max_elc; // Domain boundary (electron velocity space: parallel velocity direction).
  double mu_max_elc; // Domain boundary (electron velocity space: magnetic moment direction).
  double vpar_max_ion; // Domain boundary (ion velocity space: parallel velocity direction).
  double mu_max_ion; // Domain boundary (ion velocity space: magnetic moment direction).
  double vpar_max_D0; // Domain boundary (D0 velocity space).

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  double
    write_phase_freq; // Frequency of writing phase-space diagnostics (as a fraction of num_frames).
  int int_diag_calc_num; // Number of integrated diagnostics computations (=INT_MAX for every step).
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

struct sheath_ctx
create_ctx(void)
{
  int cdim = 3, vdim = 2; // Dimensionality.

  // Physical constants (using non-normalized physical units).
  double epsilon0 = GKYL_EPSILON0; // Permittivity of free space.
  double mass_elc = GKYL_ELECTRON_MASS; // Electron mass.
  double charge_elc = -GKYL_ELEMENTARY_CHARGE; // Electron charge.
  double mass_ion = 2.014 * GKYL_PROTON_MASS; // Proton mass.
  double charge_ion = GKYL_ELEMENTARY_CHARGE; // Proton charge.

  double Te = 40.0 * GKYL_ELEMENTARY_CHARGE; // Electron temperature.
  double Ti = 40.0 * GKYL_ELEMENTARY_CHARGE; // Ion temperature.
  double n0 = 1.0e17; //  Reference number density (1 / m^3).

  double TD0 = 10.0 * GKYL_ELEMENTARY_CHARGE;
  double nD0 = 1.0 * n0;

  double B_axis = 0.5; // Magnetic field axis (simple toroidal coordinates).
  double R0 = 0.85; // Major radius (simple toroidal coordinates).
  double a0 = 0.15; // Minor axis (simple toroidal coordinates).

  double nu_frac = 0.1; // Collision frequency fraction.

  double k_perp_rho_s = 0.3; // Product of perpendicular wavenumber and ion-sound gyroradius.

  // Derived physical quantities (using non-normalized physical units).
  double R = R0 + a0; // Radial coordinate (simple toroidal coordinates).
  double B0 = B_axis * (R0 / R); // Reference magnetic field strength (Tesla).

  // Coulomb logarithms.
  double log_lambda_elc = 6.6 - 0.5 * log(n0 / 1.0e20) + 1.5 * log(Te / charge_ion);
  double log_lambda_ion = 6.6 - 0.5 * log(n0 / 1.0e20) + 1.5 * log(Ti / charge_ion);

  // Collision frequencies.
  double nu_elc = nu_frac * log_lambda_elc * pow(charge_ion, 4) * n0 /
                  (6.0 * sqrt(2.0) * pow(M_PI, 3.0 / 2.0) * pow(epsilon0, 2) * sqrt(mass_elc) *
                   pow(Te, 3.0 / 2.0));
  double nu_ion =
    nu_frac * log_lambda_ion * pow(charge_ion, 4) * n0 /
    (12.0 * pow(M_PI, 3.0 / 2.0) * pow(epsilon0, 2) * sqrt(mass_ion) * pow(Ti, 3.0 / 2.0));
  double nu_elc_ion = nu_elc * sqrt(2.0);
  double nu_ion_elc = nu_elc_ion * (mass_elc / mass_ion);

  double c_s = sqrt(Te / mass_ion); // Sound speed.
  double vte = sqrt(Te / mass_elc); // Electron thermal velocity.
  double vti = sqrt(Ti / mass_ion); // Ion thermal velocity.
  double omega_ci = fabs(charge_ion * B0 / mass_ion); // Ion cyclotron frequency.
  double rho_s = c_s / omega_ci; // Ion-sound gyroradius.

  double vtD0 = sqrt(TD0 / mass_ion);

  double k_perp = k_perp_rho_s / rho_s; // Perpendicular wavenumber (for Poisson solver).

  double n_src = 2.870523e21; // Source number density.
  double T_src = 2.0 * Te; // Source temperature.

  double c_s_src = sqrt((5.0 / 3.0) * T_src / mass_ion); // Source sound speed.
  double n_peak = 4.0 * sqrt(5.0) / 3.0 / c_s_src * 0.5 * n_src; // Peak number density.

  // Simulation parameters.
  int Nx = 4; // Cell count (configuration space: x-direction).
  int Ny = 1; // Cell count (configuration space: y-direction).
  int Nz = 4; // Cell count (configuration space: z-direction).
  int Nvpar = 8; // Cell count (velocity space: parallel velocity direction).
  int Nmu = 8; // Cell count (velocity space: magnetic moment direction).
  double Lx = 1.0;
  double Ly = 1.0;
  double Lz = 4.0; // Domain size (configuration space: z-direction).
  double vpar_max_elc =
    4.0 * vte; // Domain boundary (electron velocity space: parallel velocity direction).
  double mu_max_elc =
    (3.0 / 2.0) * 0.5 * mass_elc * pow(4.0 * vte, 2) /
    (2.0 * B0); // Domain boundary (electron velocity space: magnetic moment direction).
  double vpar_max_ion =
    4.0 * vti; // Domain boundary (ion velocity space: parallel velocity direction).
  double mu_max_ion =
    (3.0 / 2.0) * 0.5 * mass_ion * pow(4.0 * vti, 2) /
    (2.0 * B0); // Domain boundary (ion velocity space: magnetic moment direction).
  double vpar_max_D0 = 8.0 * vtD0;

  double t_end = 6.0e-8; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  double write_phase_freq =
    0.2; // Frequency of writing phase-space diagnostics (as a fraction of num_frames).
  int int_diag_calc_num = num_frames * 100;
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sheath_ctx ctx = {
    .cdim = cdim,
    .vdim = vdim,
    .epsilon0 = epsilon0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .Te = Te,
    .Ti = Ti,
    .TD0 = TD0,
    .n0 = n0,
    .nD0 = nD0,
    .B_axis = B_axis,
    .R0 = R0,
    .a0 = a0,
    .nu_frac = nu_frac,
    .k_perp_rho_s = k_perp_rho_s,
    .R = R,
    .B0 = B0,
    .log_lambda_elc = log_lambda_elc,
    .log_lambda_ion = log_lambda_ion,
    .nu_elc = nu_elc,
    .nu_ion = nu_ion,
    .nu_elc_ion = nu_elc_ion,
    .nu_ion_elc = nu_ion_elc,
    .c_s = c_s,
    .vte = vte,
    .vti = vti,
    .vtD0 = vtD0,
    .omega_ci = omega_ci,
    .rho_s = rho_s,
    .k_perp = k_perp,
    .n_src = n_src,
    .T_src = T_src,
    .c_s_src = c_s_src,
    .n_peak = n_peak,
    .Nx = Nx,
    .Ny = Ny,
    .Nz = Nz,
    .Nvpar = Nvpar,
    .Nmu = Nmu,
    .cells = {Nx, Ny, Nz, Nvpar, Nmu},
    .Lx = Lx,
    .Ly = Ly,
    .Lz = Lz,
    .vpar_max_elc = vpar_max_elc,
    .mu_max_elc = mu_max_elc,
    .vpar_max_ion = vpar_max_ion,
    .mu_max_ion = mu_max_ion,
    .vpar_max_D0 = vpar_max_D0,
    .t_end = t_end,
    .num_frames = num_frames,
    .write_phase_freq = write_phase_freq,
    .int_diag_calc_num = int_diag_calc_num,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
  };

  return ctx;
}

void
evalSourceDensityInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct sheath_ctx *app = ctx;
  double n_src = app->n_src;
  fout[0] = n_src;
}

void
evalSourceUparInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // Set source parallel velocity.
  fout[0] = 0.0;
}

void
evalSourceTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double T_src = app->T_src;

  // Set source temperature.
  fout[0] = T_src;
}

void
evalDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;
  double n_peak = app->n_peak;
  fout[0] = n_peak;
}

void
evalDensityInitD0(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;
  double z = xn[0];

  double n0 = app->nD0;
  fout[0] = n0;
}

void
evalUparInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // Set parallel velocity.
  fout[0] = 0.0;
}

void
evalTempElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double Te = app->Te;

  // Set electron temperature.
  fout[0] = Te;
}

void
eval_udrift(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalTempIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double Ti = app->Ti;

  // Set ion temperature.
  fout[0] = Ti;
}

void
evalTempD0Init(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double TD0 = app->TD0;

  // Set electron temperature.
  fout[0] = TD0;
}

void
evalNuElc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double nu_elc = app->nu_elc;

  // Set electron collision frequency.
  fout[0] = nu_elc;
}

void
evalNuIon(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double nu_ion = app->nu_ion;

  // Set ion collision frequency.
  fout[0] = nu_ion;
}

void
evalNuElcIon(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double nu_elc_ion = app->nu_elc_ion;

  // Set electron-ion collision frequency.
  fout[0] = nu_elc_ion;
}

void
evalNuIonElc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double nu_ion_elc = app->nu_ion_elc;

  // Set ion-electron collision frequency.
  fout[0] = nu_ion_elc;
}

static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  // Set physical coordinates (X, Y, Z) from computational coordinates (x, y, z).
  xp[0] = zc[0];
  xp[1] = zc[1];
  xp[2] = zc[2];
}

void
bfield_func(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double B0 = app->B0;

  // zc are computational coords.
  // Set Cartesian components of magnetic field.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = B0;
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

  struct sheath_ctx ctx = create_ctx(); // Context for init functions.

  int cells_x[ctx.cdim], cells_v[ctx.vdim];
  for (int d = 0; d < ctx.cdim; d++) {
    cells_x[d] = APP_ARGS_CHOOSE(app_args.xcells[d], ctx.cells[d]);
  }
  for (int d = 0; d < ctx.vdim; d++) {
    cells_v[d] = APP_ARGS_CHOOSE(app_args.vcells[d], ctx.cells[ctx.cdim + d]);
  }

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(app_args.use_mpi, app_args.use_gpu, stderr);

  // Electron species.
  struct gkyl_gyrokinetic_species elc = {
    .name = "elc",
    .charge = ctx.charge_elc,
    .mass = ctx.mass_elc,
    .vdim = ctx.vdim,
    .lower = {-ctx.vpar_max_elc, 0.0},
    .upper = {ctx.vpar_max_elc, ctx.mu_max_elc},
    .cells = {cells_v[0], cells_v[1]},
    .polarization_density = ctx.n0,

    .projection =
      {
        .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
        .density = evalDensityInit,
        .ctx_density = &ctx,
        .upar = evalUparInit,
        .ctx_upar = &ctx,
        .temp = evalTempElcInit,
        .ctx_temp = &ctx,
      },

    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .self_nu = evalNuElc,
        .self_nu_ctx = &ctx,
        .num_cross_collisions = 1,
        .collide_with = {"ion"},
        .cross_nu = {evalNuElcIon},
        .cross_nu_ctx = &ctx,
        .den_ref = ctx.n0,
        .temp_ref = ctx.Te,
      },

    .source =
      {
        .source_id = GKYL_PROJ_SOURCE,
        .num_sources = 0,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
            .density = evalSourceDensityInit,
            .ctx_density = &ctx,
            .upar = evalSourceUparInit,
            .ctx_upar = &ctx,
            .temp = evalSourceTempInit,
            .ctx_temp = &ctx,
          },
        .diagnostics =
          {
            .num_integrated_diag_moments = 1,
            .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
          },
      },

    .react_neut =
      {
        .num_react = 2,
        .react_type =
          {
            {
              .react_id = GKYL_REACT_IZ,
              .type_self = GKYL_SELF_ELC,
              .ion_id = GKYL_ION_H,
              .elc_nm = "elc",
              .ion_nm = "ion", // ion is always the higher charge state
              .donor_nm = "D0", // interacts with elc to give up charge
              .charge_state = 0, // corresponds to lower charge state (donor)
              .ion_mass = ctx.mass_ion,
              .elc_mass = ctx.mass_elc,
            },
            {
              .react_id = GKYL_REACT_RECOMB,
              .type_self = GKYL_SELF_ELC,
              .ion_id = GKYL_ION_H,
              .elc_nm = "elc",
              .ion_nm = "ion",
              .recvr_nm = "D0",
              .charge_state = 0,
              .ion_mass = ctx.mass_ion,
              .elc_mass = ctx.mass_elc,
            },
          },
      },

    .num_diag_moments = 7,
    .diag_moments =
      {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2, GKYL_F_MOMENT_M2PAR,
       GKYL_F_MOMENT_M2PERP, GKYL_F_MOMENT_M3PAR, GKYL_F_MOMENT_M3PERP},

    .num_integrated_diag_moments = 2,
    .integrated_diag_moments = {GKYL_F_MOMENT_M0M1M2PARM2PERP, GKYL_F_MOMENT_HAMILTONIAN},

    .boundary_flux_diagnostics =
      {
        .num_diag_moments = 1,
        .diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
        .num_integrated_diag_moments = 1,
        .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
      },

    .time_rate_diagnostics = true,
    .num_balance_diags = 2,
    .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY},
  };

  // Ion species.
  struct gkyl_gyrokinetic_species ion = {
    .name = "ion",
    .charge = ctx.charge_ion,
    .mass = ctx.mass_ion,
    .vdim = ctx.vdim,
    .lower = {-ctx.vpar_max_ion, 0.0},
    .upper = {ctx.vpar_max_ion, ctx.mu_max_ion},
    .cells = {cells_v[0], cells_v[1]},
    .polarization_density = ctx.n0,

    .projection =
      {
        .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
        .density = evalDensityInit,
        .ctx_density = &ctx,
        .upar = evalUparInit,
        .ctx_upar = &ctx,
        .temp = evalTempIonInit,
        .ctx_temp = &ctx,
      },

    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .self_nu = evalNuIon,
        .self_nu_ctx = &ctx,
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
        .cross_nu = {evalNuIonElc},
        .cross_nu_ctx = &ctx,
        .den_ref = ctx.n0,
        .temp_ref = ctx.Ti,
      },

    .source =
      {
        .source_id = GKYL_PROJ_SOURCE,
        .num_sources = 0,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
            .density = evalSourceDensityInit,
            .ctx_density = &ctx,
            .upar = evalSourceUparInit,
            .ctx_upar = &ctx,
            .temp = evalSourceTempInit,
            .ctx_temp = &ctx,
          },
        .diagnostics =
          {
            .num_integrated_diag_moments = 1,
            .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
          },
      },

    .react_neut =
      {
        .num_react = 3,
        .react_type =
          {
            {
              .react_id = GKYL_REACT_CX,
              .type_self = GKYL_SELF_ION,
              .ion_id = GKYL_ION_D,
              .elc_nm = "elc",
              .ion_nm = "ion",
              .partner_nm = "D0",
              .ion_mass = ctx.mass_ion,
              .partner_mass = ctx.mass_ion,
            },
            {
              .react_id = GKYL_REACT_IZ,
              .type_self = GKYL_SELF_ION,
              .ion_id = GKYL_ION_H,
              .elc_nm = "elc",
              .ion_nm = "ion", // ion is always the higher charge state
              .donor_nm = "D0", // interacts with elc to give up charge
              .charge_state = 0, // corresponds to lower charge state (donor)
              .ion_mass = ctx.mass_ion,
              .elc_mass = ctx.mass_elc,
            },
            {
              .react_id = GKYL_REACT_RECOMB,
              .type_self = GKYL_SELF_ION,
              .ion_id = GKYL_ION_H,
              .elc_nm = "elc",
              .ion_nm = "ion",
              .recvr_nm = "D0",
              .charge_state = 0,
              .ion_mass = ctx.mass_ion,
              .elc_mass = ctx.mass_elc,
            },
          },
      },

    .num_diag_moments = 7,
    .diag_moments =
      {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2, GKYL_F_MOMENT_M2PAR,
       GKYL_F_MOMENT_M2PERP, GKYL_F_MOMENT_M3PAR, GKYL_F_MOMENT_M3PERP},

    .num_integrated_diag_moments = 2,
    .integrated_diag_moments = {GKYL_F_MOMENT_M0M1M2PARM2PERP, GKYL_F_MOMENT_HAMILTONIAN},

    .boundary_flux_diagnostics =
      {
        .num_diag_moments = 1,
        .diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
        .num_integrated_diag_moments = 1,
        .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
      },

    .time_rate_diagnostics = true,
    .num_balance_diags = 2,
    .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY},
  };

  // Neutral Deuterium.
  struct gkyl_gyrokinetic_neut_species D0 = {
    .name = "D0",
    .mass = ctx.mass_ion,
    .vdim = ctx.vdim + 1,
    .lower = {-ctx.vpar_max_D0, -ctx.vpar_max_D0, -ctx.vpar_max_D0},
    .upper = {ctx.vpar_max_D0, ctx.vpar_max_D0, ctx.vpar_max_D0},
    .cells = {cells_v[0], cells_v[0], cells_v[0]},
    .is_static = false,

    .projection =
      {
        .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
        .ctx_density = &ctx,
        .density = evalDensityInitD0,
        .ctx_upar = &ctx,
        .udrift = eval_udrift,
        .ctx_temp = &ctx,
        .temp = evalTempD0Init,
      },

    .collisionless = {.type = GKYL_GK_COLLISIONLESS_NEUTRAL},

    .react_neut =
      {
        .num_react = 3,
        .react_type =
          {
            {
              .react_id = GKYL_REACT_CX,
              .type_self = GKYL_SELF_PARTNER,
              .ion_id = GKYL_ION_D,
              .elc_nm = "elc",
              .ion_nm = "ion",
              .partner_nm = "D0",
              .ion_mass = ctx.mass_ion,
              .partner_mass = ctx.mass_ion,
            },
            {
              .react_id = GKYL_REACT_IZ,
              .type_self = GKYL_SELF_DONOR,
              .ion_id = GKYL_ION_H,
              .elc_nm = "elc",
              .ion_nm = "ion", // ion is always the higher charge state
              .donor_nm = "D0", // interacts with elc to give up charge
              .charge_state = 0, // corresponds to lower charge state (donor)
              .ion_mass = ctx.mass_ion,
              .elc_mass = ctx.mass_elc,
            },
            {
              .react_id = GKYL_REACT_RECOMB,
              .type_self = GKYL_SELF_RECVR,
              .ion_id = GKYL_ION_H,
              .elc_nm = "elc",
              .ion_nm = "ion",
              .recvr_nm = "D0",
              .charge_state = 0,
              .ion_mass = ctx.mass_ion,
              .elc_mass = ctx.mass_elc,
            },
          },
      },

    .num_diag_moments = 3,
    .diag_moments =
      {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2
      }, //, GKYL_F_MOMENT_M2PAR, GKYL_F_MOMENT_M2PERP },

    .boundary_flux_diagnostics =
      {.num_integrated_diag_moments = 1, .integrated_diag_moments = {GKYL_F_MOMENT_M0M1M2}},

    .time_rate_diagnostics = true,
    .num_balance_diags = 2,
    .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY},
  };

  // Field.
  struct gkyl_gyrokinetic_field field = {
    .poisson_bcs =
      {
        {.dir = 0, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_FIELD_DIRICHLET, .value = {0.0}},
        {.dir = 0, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_FIELD_DIRICHLET, .value = {0.0}},
        {.dir = 1, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_FIELD_PERIODIC},
        {.dir = 1, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_FIELD_PERIODIC},
      },
    .time_rate_diagnostics = true,
  };

  // GK app.
  struct gkyl_gk app_inp = {

    .cdim = ctx.cdim,
    .lower = {-0.5 * ctx.Lx, -0.5 * ctx.Ly, -0.5 * ctx.Lz},
    .upper = {0.5 * ctx.Lx, 0.5 * ctx.Ly, 0.5 * ctx.Lz},
    .cells = {cells_x[0], cells_x[1], cells_x[2]},
    .poly_order = 1,
    .basis_type = app_args.basis_type,

    .geometry =
      {
        .geometry_id = GKYL_GEOMETRY_MAPC2P,
        .mapc2p = mapc2p,
        .c2p_ctx = &ctx,
        .bfield_func = bfield_func,
        .bfield_ctx = &ctx,
      },

    .num_periodic_dir = 3,
    .periodic_dirs = {0, 1, 2},

    .diagnostics =
      {.num_balance_diags = 2, .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY}},

    .num_species = 2,
    .species = {elc, ion},
    .field = field,

    .num_neut_species = 1,
    .neut_species = {D0},

    .parallelism =
      {
        .use_gpu = app_args.use_gpu,
        .cuts = {app_args.cuts[0], app_args.cuts[1], app_args.cuts[2]},
        .comm = comm,
      },
  };

  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);
  struct gkyl_gyrokinetic_run_inp run_inp = {
    .app_inp = app_inp,
    .time_stepping =
      {
        .t_end = ctx.t_end,
        .num_frames = ctx.num_frames,
        .write_phase_freq = ctx.write_phase_freq,
        .int_diag_calc_num = ctx.int_diag_calc_num,
        .dt_failure_tol = ctx.dt_failure_tol,
        .num_failures_max = ctx.num_failures_max,
        .is_restart = app_args.is_restart,
        .restart_frame = app_args.restart_frame,
        .num_steps = app_args.num_steps,
      },
    .print_verbosity = {.enabled = true},
  };

  gkyl_gyrokinetic_run_simulation(&run_inp);

  gkyl_gyrokinetic_comms_release(comm);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return 0;
}

// Sheath formation with the Vlasov-Maxwell system of equations, LBO collisions and the BGK-form
// temperature source nu_Q (f_M(n, u, T_Q) - f), run to t = 1000/omega_pe: the sources and
// collisions of rt_pkpm_sheath_1x.c in one velocity dimension.
// Half domain: symmetry boundary at x = 0, absorbing conducting wall at x = Lx. A boundary-flux
// source replaces the particles lost to the wall, and the temperature source at the source
// temperature acts upstream (x < L_nu) to hold the pre-sheath plasma at that temperature. LBO
// self-collisions act upstream as well (nu_ee = 0.2 omega_pe, nu_ii = 0.02 omega_pe for x < L_nu)
// and electron-ion collisions use Spitzer frequencies computed from the local moments (nu_ei =
// 0.043 omega_pe at the reference density and the source temperatures). The position map clusters
// the cells at the wall. The temperature source is the operator of the BGK collisions relaxing to a
// fixed temperature of rt_vlasov_sheath_1x1v.c, which takes the temperature from the initial
// condition.
// Figures of merit at t = 1000 (serendipity p2): midplane-to-wall potential drop e*dphi/Te = 1.785,
// ion wall flux / (n_mid c_s) = 0.507, ion speed at the wall / c_s = 1.585, with c_s =
// sqrt((Te + Ti)/mi). At x = 0 the electron temperature is 0.966 and the ion temperature 0.783 of
// the source temperature. Without the LBO and the electron-ion collisions, rt_vlasov_sheath_1x1v.c
// gives 1.925, 0.509, 1.629 and the temperatures 0.960 and 0.781.
// The collisions of this test act in one velocity dimension and cannot exchange parallel and
// perpendicular energy; rt_pkpm_sheath_1x.c has three velocity degrees of freedom and gives 1.935,
// 0.508, 1.679 and the temperatures 0.988 and 0.918.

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
  double nu_Q_elc; // Rate of the electron temperature source (upstream).
  double nu_Q_ion; // Rate of the ion temperature source (upstream).

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double Ls; // Domain size (source).
  double L_nu; // Extent of the collisional and temperature-source region.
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
  double mass_ion = 100.0; // Ion mass.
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
  double nu_Q_elc = vte / (5.0 * lambda_D); // Rate of the electron temperature source (upstream).
  double nu_Q_ion = vti / (5.0 * lambda_D); // Rate of the ion temperature source (upstream).

  // Simulation parameters.
  int Nx = 16; // Cell count (configuration space: x-direction).
  int Nvx = 24; // Cell count (velocity space: vx-direction).
  double Lx = 64.0 * lambda_D; // Domain size (configuration space: x-direction).
  double Ls = 40.0 * lambda_D; // Domain size (source).
  double L_nu = 32.0 * lambda_D; // Extent of the collisional and temperature-source region.
  double vx_max_elc = 5.0 * vte; // Domain boundary (electron velocity space: vx-direction).
  double vx_max_ion = 8.0 * vti; // Domain boundary (ion velocity space: vx-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 1000.0 / omega_pe; // Final simulation time.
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
    .nu_Q_elc = nu_Q_elc,
    .nu_Q_ion = nu_Q_ion,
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

void
evalElcSourceRate(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double x = xn[0];

  double nu_Q_elc = app->nu_Q_elc;
  double lambda_D = app->lambda_D;
  double L_nu = app->L_nu;

  double nu =
    nu_Q_elc / (1.0 + exp((x - L_nu) / (6.0 * lambda_D))); // Electron temperature-source rate.

  // Set electron temperature-source rate.
  fout[0] = nu;
}

void
evalElcSourceTemp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  // Set electron source temperature.
  fout[0] = app->Te;
}

void
evalIonSourceRate(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double x = xn[0];

  double nu_Q_ion = app->nu_Q_ion;
  double lambda_D = app->lambda_D;
  double L_nu = app->L_nu;

  double nu = nu_Q_ion / (1.0 + exp((x - L_nu) / (6.0 * lambda_D))); // Ion temperature-source rate.

  // Set ion temperature-source rate.
  fout[0] = nu;
}

void
evalIonSourceTemp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  // Set ion source temperature.
  fout[0] = app->Ti;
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
        .self_nu = evalElcNu,
        .self_nu_ctx = &ctx,
        .num_cross_collisions = 1,
        .collide_with = {"ion"},
      },

    .source_bgk =
      {
        .source_bgk_id = GKYL_SOURCE_BGK_HEATING,
        .rate_profile = evalElcSourceRate,
        .rate_profile_ctx = &ctx,
        .temp_shape = evalElcSourceTemp,
        .temp_shape_ctx = &ctx,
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

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_ABSORB}},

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
        .self_nu = evalIonNu,
        .self_nu_ctx = &ctx,
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
      },

    .source_bgk =
      {
        .source_bgk_id = GKYL_SOURCE_BGK_HEATING,
        .rate_profile = evalIonSourceRate,
        .rate_profile_ctx = &ctx,
        .temp_shape = evalIonSourceTemp,
        .temp_shape_ctx = &ctx,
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
         .type = GKYL_SPECIES_VLASOV,
         .kinetic = ion,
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

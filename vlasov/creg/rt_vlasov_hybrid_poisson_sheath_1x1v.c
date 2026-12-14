// Sheath formation with kinetic ions and an Euler (5-moment, gas_gamma = 5/3) electron fluid
// (hybrid Vlasov-Poisson, 1x1v), the hybrid counterpart of rt_vp_sheath_1x1v.c and
// rt_dg_5m_poisson_sheath_1x.c.
// Half domain: symmetry plane at x = 0 (reflecting ions and electrons, zero normal field), absorbing
// grounded wall at x = Lx (phi = 0). The absorbing wall of the electron fluid is a boundary flux:
// that of the electrons of the Maxwellian of the wall cell that move toward the wall (none come
// back). A boundary-flux source of each species replaces the ions lost to the wall, and the
// BGK-form temperature source of the ions and its moments for the electrons (the fluid temperature
// source) at the source temperature act upstream (x < L_nu) to hold the pre-sheath plasma at that
// temperature. LBO self-collisions of the ions act upstream as well (nu_ii = 0.02 omega_pe for
// x < L_nu); a kinetic species cannot collide with a fluid species, so the ions and the electron
// fluid exchange no momentum or energy. The position map clusters the cells at the wall. The
// electrons take the forces of the potential in the kicks of the staggered split, the ions in every
// stage.
// Run to t = 1000/omega_pe.
// Figures of merit at t = 1000 (16 x 24 cells, tensor p1 with the hybrid phase basis):
// midplane-to-wall potential drop e*dphi/Te = 2.140, ion wall flux / (n_mid c_s) = 0.491, ion speed
// at the wall / c_s = 1.723, with c_s = sqrt((Te + Ti)/mi) (rt_vp_sheath_1x1v.c, with kinetic
// electrons and without the LBO: 1.925, 0.509, 1.629). The ion temperature at x = 0 is 0.771 Ti0
// (rt_vp_sheath_1x1v.c: 0.781).
// rt_pkpm_hybrid_poisson_sheath_1x.c has PKPM ions, with three velocity degrees of freedom, the
// same self-collisions and the exchange of momentum and energy with the electron fluid; it gives
// 2.098, 0.500, 1.757 and 0.918 Ti0.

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

struct sheath_ctx {
  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.

  double n0; // Reference number density.
  double gas_gamma; // Adiabatic index of the electron fluid.
  double Vx_drift_ion; // Ion drift velocity (x-direction).

  // Derived physical quantities (using normalized code units).
  double Te; // Electron temperature.
  double Ti; // Ion temperature.

  double vte; // Electron thermal velocity.
  double vti; // Ion thermal velocity.

  double lambda_D; // Electron Debye length.
  double omega_pe; // Electron plasma frequency.

  double nu_ii; // Ion-ion collision frequency (upstream).
  double nu_Q_elc; // Rate of the electron temperature source (upstream).
  double nu_Q_ion; // Rate of the ion temperature source (upstream).

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double Ls; // Domain size (source).
  double L_nu; // Extent of the collisional and temperature-source region.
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
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_ion = 100.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.

  double n0 = 1.0; // Reference number density.
  double gas_gamma = 5.0 / 3.0; // Adiabatic index of the electron fluid.
  double Vx_drift_ion = 0.0; // Ion drift velocity (x-direction).

  // Derived physical quantities (using normalized code units).
  double Te = 1.0 * charge_ion; // Electron temperature.
  double Ti = 1.0 * charge_ion; // Ion temperature.

  double vte = sqrt(Te / mass_elc); // Electron thermal velocity.
  double vti = sqrt(Ti / mass_ion); // Ion thermal velocity.

  double lambda_D = sqrt(epsilon0 * Te / (n0 * charge_ion * charge_ion)); // Electron Debye length.
  double omega_pe =
    sqrt(n0 * charge_ion * charge_ion / (epsilon0 * mass_elc)); // Electron plasma frequency.

  double nu_ii = vti / (5.0 * lambda_D); // Ion-ion collision frequency (upstream).
  double nu_Q_elc = vte / (5.0 * lambda_D); // Rate of the electron temperature source (upstream).
  double nu_Q_ion = vti / (5.0 * lambda_D); // Rate of the ion temperature source (upstream).

  // Simulation parameters.
  int Nx = 16; // Cell count (configuration space: x-direction).
  int Nvx = 24; // Cell count (velocity space: vx-direction).
  double Lx = 64.0 * lambda_D; // Domain size (configuration space: x-direction).
  double Ls = 40.0 * lambda_D; // Domain size (source).
  double L_nu = 32.0 * lambda_D; // Extent of the collisional and temperature-source region.
  double vx_max_ion = 8.0 * vti; // Domain boundary (ion velocity space: vx-direction).
  int poly_order = 1; // Polynomial order.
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
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .n0 = n0,
    .gas_gamma = gas_gamma,
    .Vx_drift_ion = Vx_drift_ion,
    .Te = Te,
    .Ti = Ti,
    .vte = vte,
    .vti = vti,
    .lambda_D = lambda_D,
    .omega_pe = omega_pe,
    .nu_ii = nu_ii,
    .nu_Q_elc = nu_Q_elc,
    .nu_Q_ion = nu_Q_ion,
    .Nx = Nx,
    .Nvx = Nvx,
    .Lx = Lx,
    .Ls = Ls,
    .L_nu = L_nu,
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
evalElcFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double rho = app->mass_elc * app->n0; // Electron mass density.
  double E = app->n0 * app->Te / (app->gas_gamma - 1.0); // Electron total energy density (no flow).

  // Set electron fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E;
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

  // Electrons: an Euler fluid with the HLLC flux.
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });
  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_euler,
    .init = evalElcFluidInit,
    .ctx = &ctx,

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
          },
      },

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_ABSORB}},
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
    .collisions = {.collision_id = GKYL_LBO_COLLISIONS, .self_nu = evalIonNu, .self_nu_ctx = &ctx},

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

  // Field: the electrostatic potential, symmetric at x = 0 and grounded at the wall.
  struct gkyl_vlasov_field field = {
    .field_id = GKYL_FIELD_PHI,
    .epsilon0 = ctx.epsilon0,

    .poisson_bcs =
      {
        .lo_type = {GKYL_POISSON_NEUMANN},
        .up_type = {GKYL_POISSON_DIRICHLET},

        .lo_value = {0.0},
        .up_value = {0.0},
      },
  };

  // Hybrid Vlasov-Maxwell app.
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = GKYL_BASIS_MODAL_TENSOR,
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
          .name = "ion",
          .charge = ctx.charge_ion,
          .mass = ctx.mass_ion,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = ion,
        },
        {
          .name = "elc",
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .type = GKYL_SPECIES_FLUID,
          .fluid = elc,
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
  gkyl_wv_eqn_release(elc_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

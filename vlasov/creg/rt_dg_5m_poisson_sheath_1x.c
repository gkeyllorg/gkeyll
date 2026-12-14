// Sheath formation with two DG Euler (5-moment, gas_gamma = 5/3) fluids, electrons and ions, and
// the Poisson field: the fluid counterpart of rt_vp_sheath_1x1v.c.
// Half domain: symmetry plane at x = 0 (reflecting fluids, zero normal field), absorbing grounded
// wall at x = Lx (phi = 0). The absorbing wall of a fluid is a boundary flux: that of the particles
// of the Maxwellian of the wall cell that move toward the wall (none come back). A boundary-flux
// source replaces the particles lost to the wall, and a temperature source (the moments of the
// BGK-form source of the kinetic tests) at the source temperature acts upstream (x < L_nu) to hold
// the pre-sheath plasma at that temperature. The position map clusters the cells at the wall.
// Run to t = 1000/omega_pe.
// Figures of merit at t = 1000 (16 cells): midplane-to-wall potential drop e*dphi/Te = 2.129, ion
// wall flux / (n_mid c_s) = 0.493, ion speed at the wall / c_s = 1.749, with
// c_s = sqrt((Te + Ti)/mi) (rt_vp_sheath_1x1v.c: 1.925, 0.509, 1.629). The total charge N_i - N_e
// rises to 1.14 at t = 5.9 and ends at 0.553; at t = 1000 the electron and ion wall fluxes differ
// by 0.2%.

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
  double Te_over_Ti; // Electron temperature / ion temperature.
  double gas_gamma; // Adiabatic index of the fluids.

  // Derived physical quantities (using normalized code units).
  double vte; // Electron thermal velocity.
  double vti; // Ion thermal velocity.
  double lambda_D; // Electron Debye length.
  double omega_pe; // Electron plasma frequency.
  double nu_Q_elc; // Rate of the electron temperature source (upstream).
  double nu_Q_ion; // Rate of the ion temperature source (upstream).

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double Ls; // Extent of the source region.
  double L_nu; // Extent of the temperature-source region.
  double map_A; // Amplitude of the position map clustering the cells at the wall.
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
  double Te_over_Ti = 1.0; // Electron temperature / ion temperature.
  double gas_gamma = 5.0 / 3.0; // Adiabatic index of the fluids.

  // Derived physical quantities (using normalized code units).
  double vte = 1.0; // Electron thermal velocity.
  double vti = vte / sqrt(Te_over_Ti * mass_ion); // Ion thermal velocity.

  double lambda_D = sqrt(
    epsilon0 * vte * vte * mass_elc / (n0 * charge_ion * charge_ion)
  ); // Electron Debye length.
  double omega_pe =
    sqrt(n0 * charge_ion * charge_ion / (epsilon0 * mass_elc)); // Electron plasma frequency.
  double nu_Q_elc = vte / (5.0 * lambda_D); // Rate of the electron temperature source (upstream).
  double nu_Q_ion = vti / (5.0 * lambda_D); // Rate of the ion temperature source (upstream).

  // Simulation parameters.
  int Nx = 16; // Cell count (configuration space: x-direction).
  double Lx = 64.0 * lambda_D; // Domain size (configuration space: x-direction).
  double Ls = 40.0 * lambda_D; // Extent of the source region.
  double L_nu = 32.0 * lambda_D; // Extent of the temperature-source region.
  double map_A = 0.8; // Amplitude of the position map clustering the cells at the wall.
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
    .Te_over_Ti = Te_over_Ti,
    .gas_gamma = gas_gamma,
    .vte = vte,
    .vti = vti,
    .lambda_D = lambda_D,
    .omega_pe = omega_pe,
    .nu_Q_elc = nu_Q_elc,
    .nu_Q_ion = nu_Q_ion,
    .Nx = Nx,
    .Lx = Lx,
    .Ls = Ls,
    .L_nu = L_nu,
    .map_A = map_A,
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
  double E =
    rho * app->vte * app->vte / (app->gas_gamma - 1.0); // Electron total energy density (no flow).

  // Set electron fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E;
}

void
evalIonFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  double rho = app->mass_ion * app->n0; // Ion mass density.
  double E =
    rho * app->vti * app->vti / (app->gas_gamma - 1.0); // Ion total energy density (no flow).

  // Set ion fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E;
}

// Rates of the temperature source: nu_Q_elc and nu_Q_ion upstream (x < L_nu), vanishing over
// 6 lambda_D towards the collisionless region next to the wall.
void
evalElcSourceRate(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;
  double x = xn[0];

  // Set electron temperature-source rate.
  fout[0] = app->nu_Q_elc / (1.0 + exp((x - app->L_nu) / (6.0 * app->lambda_D)));
}

void
evalIonSourceRate(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;
  double x = xn[0];

  // Set ion temperature-source rate.
  fout[0] = app->nu_Q_ion / (1.0 + exp((x - app->L_nu) / (6.0 * app->lambda_D)));
}

// Source profile: a density 2 (Ls - x)/Ls inside the source region (it integrates to Ls,
// so the boundary-flux source replaces the wall losses exactly), at the plasma
// temperature and without drift. The temperature source relaxes to the same temperature.
void
evalSourceDensity(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;
  double x = xn[0], Ls = app->Ls;

  // Set source number density.
  fout[0] = x < Ls ? 2.0 * (Ls - x) / Ls : 0.0;
}

void
evalElcSourceTemp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  // Set electron source temperature.
  fout[0] = app->mass_elc * app->vte * app->vte;
}

void
evalIonSourceTemp(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sheath_ctx *app = ctx;

  // Set ion source temperature.
  fout[0] = app->mass_ion * app->vti * app->vti;
}

void
evalSourceVDrift(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // Set source drift velocity.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
}

// Position map clustering the cells at the wall (x = Lx): the cell size goes from
// (1 + A) Lx/Nx at the symmetry boundary to (1 - A) Lx/Nx at the wall.
void
mapc2p_pos_x(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct sheath_ctx *app = ctx;
  double Lx = app->Lx, A = app->map_A;
  double x_c = xc[0];

  xp[0] = (1.0 + A) * x_c - A * (x_c * x_c) / Lx;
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

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons and ions: Euler fluids with the HLLC flux.
  struct gkyl_wv_eqn *euler = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species elc = {
    .equation = euler,
    .init = evalElcFluidInit,
    .ctx = &ctx,

    .source =
      {
        .source_id = GKYL_BFLUX_SOURCE,
        .source_length = ctx.Ls,
        .source_species = "ion",
        .write_source = true,

        .num_sources = 1,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_VLASOV_LTE,
            .density = evalSourceDensity,
            .ctx_density = &ctx,
            .temp = evalElcSourceTemp,
            .ctx_temp = &ctx,
            .V_drift = evalSourceVDrift,
            .ctx_V_drift = &ctx,
          },
      },

    .source_bgk =
      {
        .source_bgk_id = GKYL_SOURCE_BGK_HEATING,
        .rate_profile = evalElcSourceRate,
        .rate_profile_ctx = &ctx,
        .temp_shape = evalElcSourceTemp,
        .temp_shape_ctx = &ctx,
      },

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_ABSORB}},
  };

  struct gkyl_vlasov_fluid_species ion = {
    .equation = euler,
    .init = evalIonFluidInit,
    .ctx = &ctx,

    .source =
      {
        .source_id = GKYL_BFLUX_SOURCE,
        .source_length = ctx.Ls,
        .source_species = "ion",
        .write_source = true,

        .num_sources = 1,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_VLASOV_LTE,
            .density = evalSourceDensity,
            .ctx_density = &ctx,
            .temp = evalIonSourceTemp,
            .ctx_temp = &ctx,
            .V_drift = evalSourceVDrift,
            .ctx_V_drift = &ctx,
          },
      },

    .source_bgk =
      {
        .source_bgk_id = GKYL_SOURCE_BGK_HEATING,
        .rate_profile = evalIonSourceRate,
        .rate_profile_ctx = &ctx,
        .temp_shape = evalIonSourceTemp,
        .temp_shape_ctx = &ctx,
      },

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_ABSORB}},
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

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .mapc2p_pos[0] = {.mapc2p_pos_func = mapc2p_pos_x, .mapc2p_pos_ctx = &ctx},
        .topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}},
      },

    .num_species = 2,
    .species =
      {
        {
          .name = "elc",
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .type = GKYL_SPECIES_FLUID,
          .fluid = elc,
        },
        {
          .name = "ion",
          .charge = ctx.charge_ion,
          .mass = ctx.mass_ion,
          .type = GKYL_SPECIES_FLUID,
          .fluid = ion,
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
  gkyl_wv_eqn_release(euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

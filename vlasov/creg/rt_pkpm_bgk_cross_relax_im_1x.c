// Cross-species relaxation of an electron-ion plasma under BGK collisions with the PKPM system of
// equations (1x, normalized parallel velocity w = v_par/xi), implicit update: the twin of
// rt_pkpm_bgk_cross_relax_1x.c at 50 times its collision frequencies.
// Homogeneous neutral electrons (T = 1, drifting along the magnetic field at half the ion thermal
// speed) and ions (mass 100, T = 0.5, at rest) with constant collision frequencies
// nu_ee = nu_ei = 50, nu_ii = 5 and nu_ie = (m_e / m_i) nu_ei. Both species start with
// T_perp / T_par = 1.3. Run for 50 electron collision times in 18 steps, with (nu_ee + nu_ei) dt
// between 5.2 and 5.8.
// The exchange of the pair is in the source step of the staggered operator split (the field of the
// run is static). Each relative motion takes its flows at u^n + theta (u^{n+1} - u^n) with theta =
// max(1/2, 1 - 1/(2 z)), z = nu dt over the source step: a source step multiplies a relaxing
// difference by F(z) = (1 - (1 - theta) z)/(1 + theta z), 1/(1 + 2 z) for z >= 1, so that it never
// changes sign. The source step spans (dt_old + dt)/2, from the middle of the step before to the
// middle of the next, and the frames hold the mean of the states before and after a source step
// over dt: a step multiplies a written difference by F(z_c) (1 + F(z))/(1 + F(z_old)), with z_c =
// nu (dt_old + dt)/2 (the first, from z_old = 0, by F(z)). The source step changes the temperatures
// at fixed normalized distributions, and the relaxation of the distributions takes one
// backward-Euler step in each SSP-RK3 stage, over the time weight of the stage, at a rate that
// includes the heating of the exchange, nu_ss + nu_sr [1 + 2 f_s (vtsq_sr - vtsq_s)/vtsq_s] (f_s =
// 1 here): with z = nu dt a step multiplies the pressure anisotropy relative to the pressure by
// R(z) = [1/3 + (2/3) (3/4 + (1/4)/(1 + z))/(1 + z/4)]/(1 + 2 z/3).
// Figures of merit (2 x 48 cells, to t = 1): particle number is conserved exactly and the total
// momentum to round-off (below 5e-15). The energy of the staggered state
// (<app>-op_split_energy.gkyl) is conserved to round-off (3e-15); the written total energy differs
// from it by the energy of the offsets the books record (3.0e-6). The constraints hold to the
// correction tolerance of the BGK target (below 1e-14). Each step multiplies the drift difference
// by the factor of the step with z = (nu_ei + nu_ie) dt to the round-off of that difference, and
// the temperature difference by that with z = 2 (nu_ei m_e + nu_ie m_i) / (m_e + m_i) dt to 8e-4 in
// the first step (the frictional heating) and to round-off once the drift has relaxed. The
// pressure anisotropy relative to the pressure follows R at the rate with the heating of the
// written state to 2e-4 (electrons) and 3e-3 (ions); without the heating term it is 5e-3 and 4e-2
// off. The temperatures end at 0.78473 (electrons) and 0.71569 (ions).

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

struct cross_relax_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double mass_ion; // Ion mass.
  double charge; // Species charge (neutral: no coupling to the field).

  double n0; // Reference number density.
  double Te; // Electron temperature.
  double Ti; // Ion temperature.
  double alpha; // Ratio of perpendicular to parallel temperatures.
  double nu_ee; // Electron-electron collision frequency.
  double nu_ei; // Electron-ion collision frequency.
  double nu_ii; // Ion-ion collision frequency.
  double nu_ie; // Ion-electron collision frequency.
  double B0; // Magnetic field along x (sets the field direction b).

  // Derived physical quantities (using normalized code units).
  double Tpar_over_T; // Parallel temperature / temperature.
  double Tperp_over_T; // Perpendicular temperature / temperature.
  double vti; // Ion thermal velocity.
  double ue; // Electron drift velocity.
  double ui; // Ion drift velocity.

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

struct cross_relax_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double mass_ion = 100.0; // Ion mass.
  double charge = 0.0; // Species charge (neutral: no coupling to the field).

  double n0 = 1.0; // Reference number density.
  double Te = 1.0; // Electron temperature.
  double Ti = 0.5; // Ion temperature.
  double alpha = 1.3; // Ratio of perpendicular to parallel temperatures.
  double nu_ee = 50.0; // Electron-electron collision frequency.
  double nu_ei = 50.0; // Electron-ion collision frequency.
  double nu_ii = 5.0; // Ion-ion collision frequency.
  double nu_ie = (mass_elc / mass_ion) * nu_ei; // Ion-electron collision frequency.
  double B0 = 1.0; // Magnetic field along x (sets the field direction b).

  // Derived physical quantities (using normalized code units).
  double Tpar_over_T = 3.0 / (1.0 + 2.0 * alpha); // Parallel temperature / temperature.
  double Tperp_over_T = alpha * Tpar_over_T; // Perpendicular temperature / temperature.
  double vti = sqrt(Ti / mass_ion); // Ion thermal velocity.
  double ue = 0.5 * vti; // Electron drift velocity.
  double ui = 0.0; // Ion drift velocity.

  // Simulation parameters.
  int Nx = 2; // Cell count (configuration space: x-direction).
  int Nvx = 48; // Cell count (velocity space: normalized parallel velocity w).
  double Lx = 2.5; // Domain size (configuration space: x-direction).
  double vx_max = 8.0; // Domain boundary (velocity space: w = v_par/xi).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 1.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct cross_relax_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .mass_ion = mass_ion,
    .charge = charge,
    .n0 = n0,
    .Te = Te,
    .Ti = Ti,
    .alpha = alpha,
    .nu_ee = nu_ee,
    .nu_ei = nu_ei,
    .nu_ii = nu_ii,
    .nu_ie = nu_ie,
    .B0 = B0,
    .Tpar_over_T = Tpar_over_T,
    .Tperp_over_T = Tperp_over_T,
    .vti = vti,
    .ue = ue,
    .ui = ui,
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
evalDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;
  double w = xn[1];

  double pi = app->pi;
  double Tpar_over_T = app->Tpar_over_T;
  double Tperp_over_T = app->Tperp_over_T;

  // Bi-Maxwellian in w = v_par/xi: F has variance T_par/T and G = (T_perp/T) F.
  double F = exp(-w * w / (2.0 * Tpar_over_T)) / sqrt(2.0 * pi * Tpar_over_T);

  // Set normalized distribution functions [F, G].
  fout[0] = F;
  fout[1] = Tperp_over_T * F;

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
  struct cross_relax_ctx *app = ctx;

  double mass_elc = app->mass_elc;
  double n0 = app->n0;
  double Te = app->Te;
  double ue = app->ue;

  double rho = mass_elc * n0; // Electron mass density.
  double E = 0.5 * rho * ue * ue + 1.5 * n0 * Te; // Electron total energy density.

  // Set electron fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = rho * ue;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E;
}

void
evalIonFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double mass_ion = app->mass_ion;
  double n0 = app->n0;
  double Ti = app->Ti;
  double ui = app->ui;

  double rho = mass_ion * n0; // Ion mass density.
  double E = 0.5 * rho * ui * ui + 1.5 * n0 * Ti; // Ion total energy density.

  // Set ion fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = rho * ui;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E;
}

void
evalNuEE(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  // Set electron-electron collision frequency.
  fout[0] = app->nu_ee;
}

void
evalNuEI(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  // Set electron-ion collision frequency.
  fout[0] = app->nu_ei;
}

void
evalNuII(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  // Set ion-ion collision frequency.
  fout[0] = app->nu_ii;
}

void
evalNuIE(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  // Set ion-electron collision frequency.
  fout[0] = app->nu_ie;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double B0 = app->B0;

  // Set electric field, magnetic field and correction potentials.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = B0;
  fout[4] = 0.0;
  fout[5] = 0.0;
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

  struct cross_relax_ctx ctx = create_ctx(); // Context for initialization functions.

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
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalDistInit, .ctx_func = &ctx},

    .collisions =
      {
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalNuEE,
        .self_nu_ctx = &ctx,
        .num_cross_collisions = 1,
        .collide_with = {"ion"},
        .cross_nu = {evalNuEI},
        .cross_nu_ctx = {&ctx},
        .is_implicit = true,
      },
  };

  struct gkyl_vlasov_fluid_species elc_fluid = {.init = evalElcFluidInit, .ctx = &ctx};

  // Ions.
  struct gkyl_vlasov_kinetic_species ion_kinetic = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalDistInit, .ctx_func = &ctx},

    .collisions =
      {
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalNuII,
        .self_nu_ctx = &ctx,
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
        .cross_nu = {evalNuIE},
        .cross_nu_ctx = {&ctx},
        .is_implicit = true,
      },
  };

  struct gkyl_vlasov_fluid_species ion_fluid = {.init = evalIonFluidInit, .ctx = &ctx};

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .is_static = true,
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

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 2,
    .species =
      {{
         .name = "elc",
         .charge = ctx.charge,
         .mass = ctx.mass_elc,
         .type = GKYL_SPECIES_PKPM,
         .kinetic = elc_kinetic,
         .fluid = elc_fluid,
       },
       {
         .name = "ion",
         .charge = ctx.charge,
         .mass = ctx.mass_ion,
         .type = GKYL_SPECIES_PKPM,
         .kinetic = ion_kinetic,
         .fluid = ion_fluid,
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

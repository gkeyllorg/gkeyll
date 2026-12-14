// Electrostatic shock problem with kinetic ions and a DG Euler fluid for the electrons (1x1v), the
// hybrid twin of vlasov/creg/rt_vlasov_es_shock_1x1v.c. Half domain: a plasma flowing toward a
// reflecting wall at x = 0 (Mach 2 relative to c_s = sqrt(Te / m_i), Te / Ti = 4, m_i / m_e = 100)
// piles up against its own reflection; the inflow boundary at x = Lx holds the upstream state
// fixed. The electrons are a fluid (gamma = 5/3, HLLC flux, vertex positivity limiter) coupled to
// the field by the implicit source step of the staggered operator split, in which the ions deposit
// their current as a known current.
//
// The electron fluid is adiabatic, and the result is not the shock of the kinetic test. Figures of
// merit at t = 600 / omega_pe (tensor p1, hybrid basis of the ions, 192 x 32 cells, 9000 steps),
// with those of the kinetic test measured the same way in parentheses. The front (where the ion
// density crosses the mean of its values 4 to 16 lambda_D behind and ahead of it) is at x = 25.2
// lambda_D and moves at 0.43 c_s between t = 300 and t = 600 (66.7 lambda_D, a mean speed x / t =
// 1.11 c_s). The ion density is 2.62 n0 behind and 1.77 n0 ahead of it (2.20, 1.27). The potential
// jump across it is e dphi / Te = 1.09 (3.20), which is 5/2 of the jump of the electron temperature
// (1.90 Te behind, 1.46 Te ahead), the momentum balance of a massless adiabatic fluid; p / n^(5/3)
// of the electrons stays within 0.3% of its inflow value. Ions moving away from the wall ahead of
// the front: 0.67 n0 at 2.15 c_s (0.24 n0 at 3.46 c_s).
//
// The step is omega_pe dt = 0.067, the CFL limit of the light wave of the field (c = 5 vte;
// omega_pi dt = 0.011 at the largest density).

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

struct hybrid_es_shock_ctx {
  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.

  double n0; // Reference number density.
  double Te_over_Ti; // Electron temperature / ion temperature.
  double mach_num; // Mach number of the inflow (relative to the ion sound speed).
  double gas_gamma; // Adiabatic index of the electron fluid.

  // Derived physical quantities (using normalized code units).
  double Te; // Electron temperature.
  double Ti; // Ion temperature.

  double vte; // Electron thermal velocity.
  double vti; // Ion thermal velocity.
  double cs; // Ion sound speed.
  double Vx_drift; // Drift velocity of the inflow (x-direction).

  double lambda_D; // Electron Debye length.
  double omega_pe; // Electron plasma frequency.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx_ion; // Cell count (ion velocity space: vx-direction).
  double Lx; // Domain size (configuration space: x-direction).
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

struct hybrid_es_shock_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0 / 25.0; // Permeability of free space (speed of light = 5 vte).
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_ion = 100.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.

  double n0 = 1.0; // Reference number density.
  double Te_over_Ti = 4.0; // Electron temperature / ion temperature.
  double mach_num = 2.0; // Mach number of the inflow (relative to the ion sound speed).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index of the electron fluid.

  // Derived physical quantities (using normalized code units).
  double Te = 1.0 * charge_ion; // Electron temperature.
  double Ti = Te / Te_over_Ti; // Ion temperature.

  double vte = sqrt(Te / mass_elc); // Electron thermal velocity.
  double vti = sqrt(Ti / mass_ion); // Ion thermal velocity.
  double cs = sqrt(Te / mass_ion); // Ion sound speed.
  double Vx_drift = -mach_num * cs; // Drift velocity of the inflow (x-direction).

  double lambda_D = sqrt(epsilon0 * Te / (n0 * charge_ion * charge_ion)); // Electron Debye length.
  double omega_pe =
    sqrt(n0 * charge_ion * charge_ion / (epsilon0 * mass_elc)); // Electron plasma frequency.

  // Simulation parameters.
  int Nx = 192; // Cell count (configuration space: x-direction).
  int Nvx_ion = 32; // Cell count (ion velocity space: vx-direction).
  double Lx = 192.0 * lambda_D; // Domain size (configuration space: x-direction).
  double vx_max_ion = 6.0 * cs; // Domain boundary (ion velocity space: vx-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 600.0 / omega_pe; // Final simulation time.
  int num_frames = 2; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct hybrid_es_shock_ctx ctx = {
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .n0 = n0,
    .Te_over_Ti = Te_over_Ti,
    .mach_num = mach_num,
    .gas_gamma = gas_gamma,
    .Te = Te,
    .Ti = Ti,
    .vte = vte,
    .vti = vti,
    .cs = cs,
    .Vx_drift = Vx_drift,
    .lambda_D = lambda_D,
    .omega_pe = omega_pe,
    .Nx = Nx,
    .Nvx_ion = Nvx_ion,
    .Lx = Lx,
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
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_es_shock_ctx *app = ctx;

  double rho = app->mass_elc * app->n0; // Electron mass density.
  double ux = app->Vx_drift; // Electron velocity (x-direction).
  double p = app->n0 * app->Te; // Electron pressure.

  // Set mass density and momentum density.
  fout[0] = rho;
  fout[1] = rho * ux;
  fout[2] = 0.0;
  fout[3] = 0.0;
  // Set total energy density (adiabatic closure).
  fout[4] = p / (app->gas_gamma - 1.0) + 0.5 * rho * ux * ux;
}

void
evalIonDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_es_shock_ctx *app = ctx;

  double n0 = app->n0;

  // Set ion total number density.
  fout[0] = n0;
}

void
evalIonTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_es_shock_ctx *app = ctx;

  double Ti = app->Ti;

  // Set ion isotropic temperature.
  fout[0] = Ti;
}

void
evalIonVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_es_shock_ctx *app = ctx;

  double Vx_drift = app->Vx_drift;

  // Set ion drift velocity.
  fout[0] = Vx_drift;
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

  struct hybrid_es_shock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX_ION = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx_ion);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons (fluid): the closure is the equation object (adiabatic Euler, HLLC fluxes) and the
  // energy of the initial condition. The vertex positivity limiter of the Euler fluid is on by
  // default.
  struct gkyl_wv_euler_inp euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_eqn = gkyl_wv_euler_inew(&euler_inp);
  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_eqn,
    .init = evalElcInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
  };

  // Ions (kinetic).
  struct gkyl_vlasov_kinetic_species ion = {
    .lower = {-ctx.vx_max_ion},
    .upper = {ctx.vx_max_ion},
    .cells = {NVX_ION},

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

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},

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

    .bcx = {.lower = {.type = GKYL_FIELD_SYM_WALL}, .upper = {.type = GKYL_FIELD_COPY}},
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

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

    .num_species = 2,
    .species =
      {{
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
  gkyl_wv_eqn_release(elc_eqn);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

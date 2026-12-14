// Electromagnetic wave in a two-fluid plasma with DG 5-moment (Euler) fluids and the Maxwell field
// of the Vlasov app (1x). The transverse wave E_y = E_0 cos(k x - omega t), B_z = (k / omega) E_y,
// with the quiver velocities u_y = -(q / m) (E_0 / omega) sin(k x - omega t) of the electrons and
// the ions, is an exact solution of the linearized equations with omega^2 = omega_p^2 + c^2 k^2 and
// omega_p^2 the sum of n q^2 / (epsilon_0 m) over the species (the pressure does not enter). With
// m_i / m_e = 25, n = 1, k = 1 and c = 1, omega = 1.428286; E_0 = 1e-3 (the nonlinear terms are of
// relative order E_0^2). The fluid-field coupling is explicit (use_explicit_sources): the Lorentz
// force is in the fluid RHS and the fluid currents on the RHS of Ampere's law in every SSP-RK3
// stage.
//
// Figures of merit at t = 20, 4.5 wave periods (32 cells, serendipity p1, 306 steps, omega dt =
// 0.093): the fitted amplitude of E_y is E_0 (1 - 1.3e-3) and its phase error 1.1e-2 rad. The
// relative L2 errors are 2.9e-2 (E_y), 2.9e-2 (B_z) and 3.1e-2 (electron u_y). The total energy
// (field plus fluids, from the frames) changes by -1.9e-3 of the initial field energy (1.5e-6 in
// the implicit variant, rt_dg_5m_em_wave_1x).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct em_wave_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.

  double n0; // Number density.
  double T0; // Temperature of both species.
  double E0; // Amplitude of the electric field of the wave.
  double k; // Wavenumber.

  // Derived physical quantities (using normalized code units).
  double omega_p_sq; // Plasma frequency squared (both species).
  double omega; // Wave frequency.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  double Lx; // Domain size (configuration space: x-direction).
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

struct em_wave_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_ion = 25.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.

  double n0 = 1.0; // Number density.
  double T0 = 0.01; // Temperature of both species.
  double E0 = 1.0e-3; // Amplitude of the electric field of the wave.
  double k = 1.0; // Wavenumber.

  // Derived physical quantities (using normalized code units).
  double omega_p_sq = n0 *
                      (charge_elc * charge_elc / mass_elc + charge_ion * charge_ion / mass_ion) /
                      epsilon0; // Plasma frequency squared (both species).
  double omega = sqrt(omega_p_sq + k * k / (epsilon0 * mu0)); // Wave frequency.

  // Simulation parameters.
  int Nx = 32; // Cell count (configuration space: x-direction).
  double Lx = 2.0 * pi / k; // Domain size (configuration space: x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 20.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = 100; // Number of times to calculate field energy.
  int integrated_mom_calcs = 100; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct em_wave_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .n0 = n0,
    .T0 = T0,
    .E0 = E0,
    .k = k,
    .omega_p_sq = omega_p_sq,
    .omega = omega,
    .Nx = Nx,
    .Lx = Lx,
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
  struct em_wave_ctx *app = ctx;
  double x = xn[0];

  double gas_gamma = app->gas_gamma;
  double mass = app->mass_elc;
  double charge = app->charge_elc;
  double n0 = app->n0;
  double T0 = app->T0;
  double E0 = app->E0;
  double k = app->k;
  double omega = app->omega;

  // Quiver velocity of the species in the wave E_y = E0 cos(k x - omega t).
  double rho = n0 * mass;
  double uy = -(charge / mass) * (E0 / omega) * sin(k * x);

  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = rho * uy;
  fout[3] = 0.0;
  fout[4] = n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * uy * uy;
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct em_wave_ctx *app = ctx;
  double x = xn[0];

  double gas_gamma = app->gas_gamma;
  double mass = app->mass_ion;
  double charge = app->charge_ion;
  double n0 = app->n0;
  double T0 = app->T0;
  double E0 = app->E0;
  double k = app->k;
  double omega = app->omega;

  // Quiver velocity of the species in the wave E_y = E0 cos(k x - omega t).
  double rho = n0 * mass;
  double uy = -(charge / mass) * (E0 / omega) * sin(k * x);

  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = rho * uy;
  fout[3] = 0.0;
  fout[4] = n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * uy * uy;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct em_wave_ctx *app = ctx;
  double x = xn[0];

  double E0 = app->E0;
  double k = app->k;
  double omega = app->omega;

  // Set electric field.
  fout[0] = 0.0;
  fout[1] = E0 * cos(k * x);
  fout[2] = 0.0;
  // Set magnetic field.
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = (k / omega) * E0 * cos(k * x);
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

  struct em_wave_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electron/ion equations (HLLC fluxes).
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_euler_inp euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_inew(&euler_inp);
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_euler_inew(&euler_inp);

  struct gkyl_vlasov_fluid_species elc = {.equation = elc_euler, .init = evalElcInit, .ctx = &ctx};

  struct gkyl_vlasov_fluid_species ion = {.equation = ion_euler, .init = evalIonInit, .ctx = &ctx};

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

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 2,
    .species =
      {{
         .name = "elc",
         .type = GKYL_SPECIES_FLUID,
         .charge = ctx.charge_elc,
         .mass = ctx.mass_elc,
         .fluid = elc,
       },
       {
         .name = "ion",
         .type = GKYL_SPECIES_FLUID,
         .charge = ctx.charge_ion,
         .mass = ctx.mass_ion,
         .fluid = ion,
       }},

    .field = field,

    .use_explicit_sources = true,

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
  gkyl_wv_eqn_release(ion_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// Electromagnetic wave in a relativistically hot electron-positron plasma with two DG special
// relativistic Euler fluids and the Maxwell field of the Vlasov app (1x; c = 1), the counterpart of
// rt_dg_5m_em_wave_1x.c. The transverse wave E_y = E_0 cos(k x - omega t), B_z = (k / omega) E_y,
// with the quiver velocities v_y = -(q / (m h)) (E_0 / omega) sin(k x - omega t) of the species, is
// an exact solution of the linearized equations with omega^2 = 2 omega_p^2 / h + c^2 k^2:
// omega_p^2 = n q^2 / (epsilon_0 m) = 1 of one species and the specific enthalpy
// h = K_3(1)/K_2(1) = 4.3704 of the gas (Synge gas with three velocity dimensions, Theta = 1) in
// the inertia; the pressure does not enter. With k = 1, omega = 1.207319 (a cold plasma has 1.732);
// E_0 = 1e-3. The fluid-field coupling is the staggered operator split with the implicit
// fluid-Maxwell source step.
//
// Figures of merit at t = 20, 3.84 wave periods (32 cells, serendipity p1, 306 steps): the
// projection of E_y on cos(k x) and sin(k x) has the amplitude E_0 (1 - 8.2e-4) and the phase error
// 1.4e-2 rad. The relative L2 errors are 2.6e-2 (E_y), 3.2e-2 (B_z) and 1.8e-2 (electron S_y / (D
// h)). The total energy of the written state (field plus the fluid energies tau) changes by at most
// 5.9e-4 of the initial field energy: the written state, the mean of the states before and after
// the source step of the output, leaves out the energy of the oscillation between them
// (x-op_split_energy.gkyl, column 1: at most 1.3e-3 of the initial field energy, of the order of
// (omega dt/2)^2 of the energy of the wave).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_math.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler.h>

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

  // Physical constants (using normalized code units, c = 1).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass; // Mass of the electrons and of the positrons.
  double charge_elc; // Electron charge.
  double charge_pos; // Positron charge.
  double n0; // Rest-frame number density of each species.
  double T0; // Temperature (units of the rest-mass energy).
  double E0; // Amplitude of the electric field of the wave.
  double k; // Wavenumber.

  // Derived physical quantities (using normalized code units, c = 1).
  double h_enth; // Specific enthalpy (Synge gas).
  double omega; // Wave frequency.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  int poly_order; // Polynomial order.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  // Equation objects (for the conserved state of the primitives).
  struct gkyl_wv_eqn *elc_euler;
  struct gkyl_wv_eqn *pos_euler;
};

struct em_wave_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units, c = 1).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass = 1.0; // Mass of the electrons and of the positrons.
  double charge_elc = -1.0; // Electron charge.
  double charge_pos = 1.0; // Positron charge.
  double n0 = 1.0; // Rest-frame number density of each species.
  double T0 = 1.0; // Temperature (units of the rest-mass energy).
  double E0 = 1.0e-3; // Amplitude of the electric field of the wave.
  double k = 1.0; // Wavenumber.

  // Derived physical quantities (using normalized code units, c = 1).
  double h_enth =
    gkyl_math_bessel_k_scaled(3.0, mass / T0) /
    gkyl_math_bessel_k_scaled(2.0, mass / T0); // Specific enthalpy K_3(m/T0)/K_2(m/T0) (Synge gas).
  double omega = sqrt(
    2.0 * n0 * charge_elc * charge_elc / (epsilon0 * mass * h_enth) + k * k / (epsilon0 * mu0)
  ); // Wave frequency.

  // Simulation parameters.
  int Nx = 32; // Cell count (x-direction).
  double Lx = 2.0 * pi / k; // Domain size (x-direction).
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
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass = mass,
    .charge_elc = charge_elc,
    .charge_pos = charge_pos,
    .n0 = n0,
    .T0 = T0,
    .E0 = E0,
    .k = k,
    .h_enth = h_enth,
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

  double mass = app->mass;
  double charge_elc = app->charge_elc;
  double n0 = app->n0;
  double T0 = app->T0;
  double E0 = app->E0;
  double k = app->k;
  double h_enth = app->h_enth;
  double omega = app->omega;

  // Quiver velocity of the species in the wave E_y = E0 cos(k x - omega t).
  double vy = -(charge_elc / (mass * h_enth)) * (E0 / omega) * sin(k * x);
  double W = 1.0 / sqrt(1.0 - vy * vy); // Lorentz factor.
  double u[3] = {0.0, W * vy, 0.0}; // Spatial four-velocity.

  gkyl_wv_sr_euler_cons_vars(app->elc_euler, n0 * mass, T0 / mass, u, fout);
}

void
evalPosInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct em_wave_ctx *app = ctx;
  double x = xn[0];

  double mass = app->mass;
  double charge_pos = app->charge_pos;
  double n0 = app->n0;
  double T0 = app->T0;
  double E0 = app->E0;
  double k = app->k;
  double h_enth = app->h_enth;
  double omega = app->omega;

  // Quiver velocity of the species in the wave E_y = E0 cos(k x - omega t).
  double vy = -(charge_pos / (mass * h_enth)) * (E0 / omega) * sin(k * x);
  double W = 1.0 / sqrt(1.0 - vy * vy); // Lorentz factor.
  double u[3] = {0.0, W * vy, 0.0}; // Spatial four-velocity.

  gkyl_wv_sr_euler_cons_vars(app->pos_euler, n0 * mass, T0 / mass, u, fout);
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct em_wave_ctx *app = ctx;
  double x = xn[0];

  double E0 = app->E0;
  double k = app->k;
  double omega = app->omega;

  // Set electric field, magnetic field and correction potentials.
  fout[0] = 0.0;
  fout[1] = E0 * cos(k * x);
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = (k / omega) * E0 * cos(k * x);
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

  // Electrons (Synge gas, HLLC fluxes).
  struct gkyl_wv_sr_euler_inp elc_euler_inp = {
    .eos = WV_SR_EULER_EOS_SYNGE,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_sr_euler_inew(&elc_euler_inp);
  ctx.elc_euler = elc_euler;
  struct gkyl_vlasov_fluid_species elc = {.equation = elc_euler, .init = evalElcInit, .ctx = &ctx};

  // Positrons (Synge gas, HLLC fluxes).
  struct gkyl_wv_sr_euler_inp pos_euler_inp = {
    .eos = WV_SR_EULER_EOS_SYNGE,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *pos_euler = gkyl_wv_sr_euler_inew(&pos_euler_inp);
  ctx.pos_euler = pos_euler;
  struct gkyl_vlasov_fluid_species pos = {.equation = pos_euler, .init = evalPosInit, .ctx = &ctx};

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
      {
        {
          .name = "elc",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_elc,
          .mass = ctx.mass,
          .fluid = elc,
        },
        {
          .name = "pos",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_pos,
          .mass = ctx.mass,
          .fluid = pos,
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
  gkyl_wv_eqn_release(pos_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

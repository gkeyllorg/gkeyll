// Electromagnetic wave in a relativistically hot electron-positron plasma with two special
// relativistic Euler fluids and Maxwell's equations, the finite-volume counterpart of
// vlasov/creg/rt_dg_sr_5m_em_wave_1x.c (c = 1). The transverse wave E_y = E_0 cos(k x - omega t),
// B_z = (k / omega) E_y, with the quiver velocities v_y = -(q / (m h)) (E_0 / omega) sin(k x -
// omega t) of the species, is an exact solution of the linearized equations with omega^2 = 2
// omega_p^2 / h + k^2: omega_p = 1 for one species, and the specific enthalpy h = 4.4 of the gas
// (RC equation of state, Theta = 1) in the inertia. With k = 1, omega = 1.206045 (a cold plasma
// has 1.732); E_0 = 1e-3. The step is the symmetric sequence of the finite-volume solver, half of
// the implicit fluid-Maxwell source step on either side of the transport.
//
// Figures of merit at t = 20, 3.84 wave periods (32 cells, 102 steps): the projection of E_y on
// cos(k x) and sin(k x) has the amplitude E_0 (1 - 1.6e-3) and the phase error 1.5e-2 rad. The
// relative L2 errors are 1.5e-2 (E_y) and 1.6e-2 (B_z).
// Lua twin: moments/luareg/rt_sr_5m_em_wave.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_moment.h>
#include <gkyl_moment_comms.h>
#include <gkyl_moment_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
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
  double h_enth; // Specific enthalpy (RC equation of state, T0 in units of the rest-mass energy).
  double omega; // Wave frequency.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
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
    1.0 + T0 * (12.0 * T0 + 5.0) /
            (3.0 * T0 + 2.0
            ); // Specific enthalpy (RC equation of state, T0 in units of the rest-mass energy).
  double omega = sqrt(
    2.0 * n0 * charge_elc * charge_elc / (epsilon0 * mass * h_enth) + k * k / (epsilon0 * mu0)
  ); // Wave frequency.

  // Simulation parameters.
  int Nx = 32; // Cell count (x-direction).
  double Lx = 2.0 * pi / k; // Domain size (x-direction).
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 20.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = 100; // Number of times to calculate field energy.
  int integrated_mom_calcs = 100; // Number of times to calculate integrated moments.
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
    .cfl_frac = cfl_frac,
    .t_end = t_end,
    .num_frames = num_frames,
    .field_energy_calcs = field_energy_calcs,
    .integrated_mom_calcs = integrated_mom_calcs,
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
  struct gkyl_moment_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_moment_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons (RC equation of state, HLLC fluxes).
  struct gkyl_wv_sr_euler_inp elc_euler_inp = {
    .eos = WV_SR_EULER_EOS_RC,
    .gas_gamma = 5.0 / 3.0,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_sr_euler_inew(&elc_euler_inp);
  ctx.elc_euler = elc_euler;
  struct gkyl_moment_species elc = {
    .name = "elc",
    .charge = ctx.charge_elc,
    .mass = ctx.mass,
    .equation = elc_euler,
    .init = evalElcInit,
    .ctx = &ctx,
  };

  // Positrons (RC equation of state, HLLC fluxes).
  struct gkyl_wv_sr_euler_inp pos_euler_inp = {
    .eos = WV_SR_EULER_EOS_RC,
    .gas_gamma = 5.0 / 3.0,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *pos_euler = gkyl_wv_sr_euler_inew(&pos_euler_inp);
  ctx.pos_euler = pos_euler;
  struct gkyl_moment_species pos = {
    .name = "pos",
    .charge = ctx.charge_pos,
    .mass = ctx.mass,
    .equation = pos_euler,
    .init = evalPosInit,
    .ctx = &ctx,
  };

  // Moment app.
  struct gkyl_moment app_inp = {

    .ndim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 2,
    .species = {elc, pos},

    .field = field,

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0]}, .comm = comm},
  };

  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);
  struct gkyl_moment_run_inp run_inp = {
    .app_inp = app_inp,
    .time_stepping =
      {
        .t_end = ctx.t_end,
        .num_frames = ctx.num_frames,
        .field_energy_calcs = ctx.field_energy_calcs,
        .integrated_mom_calcs = ctx.integrated_mom_calcs,
        .dt_failure_tol = ctx.dt_failure_tol,
        .num_failures_max = ctx.num_failures_max,
        .is_restart = app_args.is_restart,
        .restart_frame = app_args.restart_frame,
        .num_steps = app_args.num_steps,
      },
  };
  int status = gkyl_moment_run_simulation(&run_inp);

  gkyl_moment_comms_release(comm);
  gkyl_wv_eqn_release(elc_euler);
  gkyl_wv_eqn_release(pos_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

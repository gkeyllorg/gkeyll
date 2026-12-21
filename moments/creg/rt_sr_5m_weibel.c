// Filamentation (Weibel) instability of cold relativistic electron beams with special
// relativistic Euler fluids and Maxwell's equations, the finite-volume counterpart of
// vlasov/creg/rt_dg_sr_5m_weibel_1x.c (c = 1). Two electron beams (RC equation of state, Theta =
// 1e-4) of velocities +/- 0.9 along z (Lorentz factor W = 2.294), each with half of the density
// n0 = 1 in the laboratory frame. The ions are a neutralizing background that does not move and
// is not a species of the run: the solver takes its charge from div(E) of the initial condition.
// The transverse mode (E_z, B_y) with the wave vector k along x, across the beams, obeys omega^4
// - omega^2 (k^2 + omega_p^2 / W^3) - omega_p^2 k^2 v^2 / W = 0 with omega_p = 1, and grows at
// the rate 0.51230 for k = 1. The field B_y = 1e-6 cos(k x) seeds it. The step is the symmetric
// sequence of the finite-volume solver, half of the implicit fluid-Maxwell source step on either
// side of the transport.
//
// Figures of merit (32 cells, to t = 25, 128 steps): the amplitude of B_y grows at the rate
// 0.51162, half of the slope of the logarithm of the B_y field energy over 15 <= t <= 25. The sum
// of the field energy and of the fluid energies tau changes by 8.3e-8 of its value.
// Lua twin: moments/luareg/rt_sr_5m_weibel.lua.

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

struct weibel_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using normalized code units, c = 1).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double
    n0; // Density of the neutralizing background; each beam has half of it in the laboratory frame.
  double T0; // Temperature (units of the electron rest-mass energy).
  double v_beam; // Beam velocity (units of c).
  double B_seed; // Amplitude of the magnetic field that seeds the instability.
  double k; // Wavenumber.

  // Derived physical quantities (using normalized code units, c = 1).
  double W_beam; // Lorentz factor of the beams.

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
  struct gkyl_wv_eqn *elc_u_euler;
  struct gkyl_wv_eqn *elc_d_euler;
};

struct weibel_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units, c = 1).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double n0 =
    1.0; // Density of the neutralizing background; each beam has half of it in the laboratory frame.
  double T0 = 1.0e-4; // Temperature (units of the electron rest-mass energy).
  double v_beam = 0.9; // Beam velocity (units of c).
  double B_seed = 1.0e-6; // Amplitude of the magnetic field that seeds the instability.
  double k = 1.0; // Wavenumber.

  // Derived physical quantities (using normalized code units, c = 1).
  double W_beam = 1.0 / sqrt(1.0 - v_beam * v_beam); // Lorentz factor of the beams.

  // Simulation parameters.
  int Nx = 32; // Cell count (x-direction).
  double Lx = 2.0 * pi / k; // Domain size (x-direction).
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 25.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = 500; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct weibel_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .n0 = n0,
    .T0 = T0,
    .v_beam = v_beam,
    .B_seed = B_seed,
    .k = k,
    .W_beam = W_beam,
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
evalElcUInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct weibel_ctx *app = ctx;

  double mass_elc = app->mass_elc;
  double n0 = app->n0;
  double T0 = app->T0;
  double v_beam = app->v_beam;
  double W_beam = app->W_beam;

  double u[3] = {0.0, 0.0, W_beam * v_beam}; // Spatial four-velocity.

  gkyl_wv_sr_euler_cons_vars(app->elc_u_euler, 0.5 * n0 * mass_elc / W_beam, T0 / mass_elc, u, fout);
}

void
evalElcDInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct weibel_ctx *app = ctx;

  double mass_elc = app->mass_elc;
  double n0 = app->n0;
  double T0 = app->T0;
  double v_beam = app->v_beam;
  double W_beam = app->W_beam;

  double u[3] = {0.0, 0.0, -W_beam * v_beam}; // Spatial four-velocity.

  gkyl_wv_sr_euler_cons_vars(app->elc_d_euler, 0.5 * n0 * mass_elc / W_beam, T0 / mass_elc, u, fout);
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct weibel_ctx *app = ctx;
  double x = xn[0];

  double B_seed = app->B_seed;
  double k = app->k;

  // Set electric field, magnetic field and correction potentials.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = B_seed * cos(k * x);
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

  struct weibel_ctx ctx = create_ctx(); // Context for initialization functions.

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

  // Electron beam along +z (RC equation of state, HLLC fluxes).
  struct gkyl_wv_sr_euler_inp elc_u_euler_inp = {
    .eos = WV_SR_EULER_EOS_RC,
    .gas_gamma = 5.0 / 3.0,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_u_euler = gkyl_wv_sr_euler_inew(&elc_u_euler_inp);
  ctx.elc_u_euler = elc_u_euler;
  struct gkyl_moment_species elc_u = {
    .name = "elc_u",
    .charge = ctx.charge_elc,
    .mass = ctx.mass_elc,
    .equation = elc_u_euler,
    .init = evalElcUInit,
    .ctx = &ctx,
  };

  // Electron beam along -z (RC equation of state, HLLC fluxes).
  struct gkyl_wv_sr_euler_inp elc_d_euler_inp = {
    .eos = WV_SR_EULER_EOS_RC,
    .gas_gamma = 5.0 / 3.0,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_d_euler = gkyl_wv_sr_euler_inew(&elc_d_euler_inp);
  ctx.elc_d_euler = elc_d_euler;
  struct gkyl_moment_species elc_d = {
    .name = "elc_d",
    .charge = ctx.charge_elc,
    .mass = ctx.mass_elc,
    .equation = elc_d_euler,
    .init = evalElcDInit,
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
    .species = {elc_u, elc_d},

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
  gkyl_wv_eqn_release(elc_u_euler);
  gkyl_wv_eqn_release(elc_d_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

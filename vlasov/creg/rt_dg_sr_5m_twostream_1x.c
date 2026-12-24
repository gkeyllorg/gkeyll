// Two-stream instability of cold relativistic electron beams with DG special relativistic Euler
// fluids and the Maxwell field of the Vlasov app (1x; c = 1). Two electron beams (RC equation of
// state, Theta = 1e-4) of velocities +/- 0.9 c along x (Lorentz factor W = 2.294), each with half
// of the density n0 = 1 in the laboratory frame. The ions are a neutralizing background that does
// not move: they are not a species of the run, as in rt_vlasov_sr_twostream_1x1v, and the Maxwell
// field advances E from the current of the beams. The electrostatic modes of cold beams obey 1 =
// omega_b^2 [1 / (omega - k v)^2 + 1 / (omega + k v)^2], with omega_b^2 = n0 q^2 / (2 epsilon_0 m
// W^3) the plasma frequency of a beam with its longitudinal mass W^3 m: they grow for k v < sqrt(2)
// omega_b, fastest at k v = (sqrt(3) / 2) omega_b, the mode of the domain, at the rate omega_b / 2
// = 0.10175. The velocities of both beams are perturbed by 1e-6 c cos(k x), and there is no field
// at t = 0. The fluid-field coupling is the staggered operator split with the implicit
// fluid-Maxwell source step.
//
// Figures of merit (64 cells, to t = 90, 539 steps): the amplitude of E_x grows at the rate
// 0.10167, half of the slope of the logarithm of the E_x field energy (epsilon_0 / 2) int E_x^2 dx
// over 60 <= t <= 90, where that energy rises from 6.4e-7 to 2.7e-4 (the energy tau of the beams is
// 41.5). The energy of the staggered state, the field energy and the fluid energies tau
// (x-op_split_energy.gkyl, column 0), less the work of the kicks (column 3: 1.3e-13 of the total
// over the steps of one length, and 1.1e-9 at the shortened last step), changes by less than 2e-13
// of its value (round-off); the written field and fluid energies, those of the time-centred state,
// are lower by the oscillation energy of column 1, at most 4.0e-9 of the total. The totals of D
// change by less than 1e-13.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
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

struct twostream_ctx {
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
  double eps_amp; // Amplitude of the velocity perturbation (units of c).

  // Derived physical quantities (using normalized code units, c = 1).
  double W_beam; // Lorentz factor of the beams.
  double omega_b; // Plasma frequency of a beam with its longitudinal mass.
  double k; // Wavenumber of the fastest-growing mode.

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
  struct gkyl_wv_eqn *elc_r_euler;
  struct gkyl_wv_eqn *elc_l_euler;
};

struct twostream_ctx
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
  double eps_amp = 1.0e-6; // Amplitude of the velocity perturbation (units of c).

  // Derived physical quantities (using normalized code units, c = 1).
  double W_beam = 1.0 / sqrt(1.0 - v_beam * v_beam); // Lorentz factor of the beams.
  double omega_b = sqrt(
    0.5 * n0 * charge_elc * charge_elc / (epsilon0 * mass_elc * W_beam * W_beam * W_beam)
  ); // Plasma frequency of a beam with its longitudinal mass.
  double k = 0.5 * sqrt(3.0) * omega_b / v_beam; // Wavenumber of the fastest-growing mode.

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
  double Lx = 2.0 * pi / k; // Domain size (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 90.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = 900; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct twostream_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .n0 = n0,
    .T0 = T0,
    .v_beam = v_beam,
    .eps_amp = eps_amp,
    .W_beam = W_beam,
    .omega_b = omega_b,
    .k = k,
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
evalElcRInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct twostream_ctx *app = ctx;
  double x = xn[0];

  double mass_elc = app->mass_elc;
  double n0 = app->n0;
  double T0 = app->T0;
  double v_beam = app->v_beam;
  double eps_amp = app->eps_amp;
  double k = app->k;

  // Beam velocity with the perturbation that seeds the instability.
  double vx = v_beam + eps_amp * cos(k * x);
  double W = 1.0 / sqrt(1.0 - vx * vx); // Lorentz factor.
  // Uniform laboratory-frame density n0 / 2.
  double u[3] = {W * vx, 0.0, 0.0}; // Spatial four-velocity.

  gkyl_wv_sr_euler_cons_vars(app->elc_r_euler, 0.5 * n0 * mass_elc / W, T0 / mass_elc, u, fout);
}

void
evalElcLInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct twostream_ctx *app = ctx;
  double x = xn[0];

  double mass_elc = app->mass_elc;
  double n0 = app->n0;
  double T0 = app->T0;
  double v_beam = app->v_beam;
  double eps_amp = app->eps_amp;
  double k = app->k;

  // Beam velocity with the perturbation that seeds the instability.
  double vx = -v_beam + eps_amp * cos(k * x);
  double W = 1.0 / sqrt(1.0 - vx * vx); // Lorentz factor.
  // Uniform laboratory-frame density n0 / 2.
  double u[3] = {W * vx, 0.0, 0.0}; // Spatial four-velocity.

  gkyl_wv_sr_euler_cons_vars(app->elc_l_euler, 0.5 * n0 * mass_elc / W, T0 / mass_elc, u, fout);
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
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

  struct twostream_ctx ctx = create_ctx(); // Context for initialization functions.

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

  // Electron beam along +x (RC equation of state, HLLC fluxes).
  struct gkyl_wv_sr_euler_inp elc_r_euler_inp = {
    .eos = WV_SR_EULER_EOS_RC,
    .gas_gamma = 5.0 / 3.0,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_r_euler = gkyl_wv_sr_euler_inew(&elc_r_euler_inp);
  ctx.elc_r_euler = elc_r_euler;
  struct gkyl_vlasov_fluid_species elc_r = {
    .equation = elc_r_euler,
    .init = evalElcRInit,
    .ctx = &ctx,
  };

  // Electron beam along -x (RC equation of state, HLLC fluxes).
  struct gkyl_wv_sr_euler_inp elc_l_euler_inp = {
    .eos = WV_SR_EULER_EOS_RC,
    .gas_gamma = 5.0 / 3.0,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_l_euler = gkyl_wv_sr_euler_inew(&elc_l_euler_inp);
  ctx.elc_l_euler = elc_l_euler;
  struct gkyl_vlasov_fluid_species elc_l = {
    .equation = elc_l_euler,
    .init = evalElcLInit,
    .ctx = &ctx,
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

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 2,
    .species =
      {
        {
          .name = "elc_r",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .fluid = elc_r,
        },
        {
          .name = "elc_l",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .fluid = elc_l,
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
  gkyl_wv_eqn_release(elc_r_euler);
  gkyl_wv_eqn_release(elc_l_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

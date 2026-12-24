// E x B drift of two DG special relativistic Euler fluids in external fields at time steps much
// longer than the cyclotron period (1x, uniform; c = 1). The fields are external and static: B =
// 800 along z and E = 400 along y, so that the drift velocity is v_E = E / B = 0.5 along x.
// Electrons and positrons are a Synge gas with three velocity dimensions, rest-frame density 1 and
// temperature Theta = 1 (units of the rest-mass energy, specific enthalpy h = 4.3704); the
// electrons start at the drift (Lorentz factor W = 1.155) and the positrons at rest. The
// fluid-field coupling is the implicit source step of the staggered operator split, a time-centred
// node solve.
//
// Figures of merit (2 cells, to t = 20, 54 steps): the electrons stay at the drift at Omega_c dt /
// (h W) = 56 to 64, S and tau changing by less than 2e-14 of their values. The positrons gyrate
// about the drift and keep tau - v_E S_x, which the force q (E + v x B) does not change, to
// round-off in the staggered state (the restart frames). A written frame and the integrated moments
// hold the mean of the states before and after the source step of the output, about half a gyration
// apart at these steps: the written positrons sit inside the gyration (S_x between 5.17 and 5.59
// and tau between 6.19 and 6.42 after the first step, where the staggered states reach 0 to 10.8
// and 4.7 to 10.1), with the kinetic energy of the oscillation between the two states left out of
// tau, so that the written tau - v_E S_x is 3.60 to 3.62 against 4.74 at t = 0. D does not change
// (below 5e-16).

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

struct exb_drift_ctx {
  // Physical constants (using normalized code units, c = 1).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass; // Mass of the electrons and of the positrons.
  double charge_elc; // Electron charge.
  double charge_pos; // Positron charge.
  double n0; // Rest-frame number density of each species.
  double T0; // Temperature (units of the rest-mass energy).
  double B0; // Magnetic field (along z).
  double v_drift; // E x B drift velocity (along x, units of c).

  // Derived physical quantities (using normalized code units, c = 1).
  double E_perp; // Electric field (along y).
  double W_drift; // Lorentz factor of the drift.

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

struct exb_drift_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass = 1.0; // Mass of the electrons and of the positrons.
  double charge_elc = -1.0; // Electron charge.
  double charge_pos = 1.0; // Positron charge.
  double n0 = 1.0; // Rest-frame number density of each species.
  double T0 = 1.0; // Temperature (units of the rest-mass energy).
  double B0 = 800.0; // Magnetic field (along z).
  double v_drift = 0.5; // E x B drift velocity (along x, units of c).

  // Derived physical quantities (using normalized code units, c = 1).
  double E_perp = v_drift * B0; // Electric field (along y).
  double W_drift = 1.0 / sqrt(1.0 - v_drift * v_drift); // Lorentz factor of the drift.

  // Simulation parameters.
  int Nx = 2; // Cell count (x-direction).
  double Lx = 2.0; // Domain size (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 20.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct exb_drift_ctx ctx = {
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass = mass,
    .charge_elc = charge_elc,
    .charge_pos = charge_pos,
    .n0 = n0,
    .T0 = T0,
    .B0 = B0,
    .v_drift = v_drift,
    .E_perp = E_perp,
    .W_drift = W_drift,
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
  struct exb_drift_ctx *app = ctx;

  double mass = app->mass;
  double n0 = app->n0;
  double T0 = app->T0;
  double v_drift = app->v_drift;
  double W_drift = app->W_drift;

  double u[3] = {W_drift * v_drift, 0.0, 0.0}; // Spatial four-velocity.

  gkyl_wv_sr_euler_cons_vars(app->elc_euler, n0 * mass, T0 / mass, u, fout);
}

void
evalPosInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct exb_drift_ctx *app = ctx;

  double mass = app->mass;
  double n0 = app->n0;
  double T0 = app->T0;

  double u[3] = {0.0, 0.0, 0.0}; // Spatial four-velocity.

  gkyl_wv_sr_euler_cons_vars(app->pos_euler, n0 * mass, T0 / mass, u, fout);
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

void
evalExternalFieldInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct exb_drift_ctx *app = ctx;

  double B0 = app->B0;
  double E_perp = app->E_perp;

  // Set external electric field and magnetic field.
  fout[0] = 0.0;
  fout[1] = E_perp;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = B0;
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

  struct exb_drift_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .is_static = true,

    .init = evalFieldInit,
    .ctx = &ctx,

    .ext_em = evalExternalFieldInit,
    .ext_em_ctx = &ctx,
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons (Synge gas, HLLC fluxes), at the E x B drift.
  struct gkyl_wv_sr_euler_inp elc_euler_inp = {
    .eos = WV_SR_EULER_EOS_SYNGE,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_sr_euler_inew(&elc_euler_inp);
  ctx.elc_euler = elc_euler;
  struct gkyl_vlasov_fluid_species elc = {.equation = elc_euler, .init = evalElcInit, .ctx = &ctx};

  // Positrons (Synge gas, HLLC fluxes), at rest.
  struct gkyl_wv_sr_euler_inp pos_euler_inp = {
    .eos = WV_SR_EULER_EOS_SYNGE,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *pos_euler = gkyl_wv_sr_euler_inew(&pos_euler_inp);
  ctx.pos_euler = pos_euler;
  struct gkyl_vlasov_fluid_species pos = {.equation = pos_euler, .init = evalPosInit, .ctx = &ctx};

  // Vlasov app (fluids in an external field).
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

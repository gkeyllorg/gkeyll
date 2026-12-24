// Collisional plasma oscillation of a relativistically hot electron-positron plasma with two DG
// special relativistic Euler fluids and the Maxwell field of the Vlasov app on a mapped grid (2x):
// rt_dg_sr_5m_plasma_osc_cross_1x.c on the non-orthogonal map of
// rt_dg_5m_wavy_plasma_osc_cross_2x.c, x = u + a sin(k u) sin(k v), y = v - a sin(k u) sin(2 k v),
// k = 2 pi / L, a = 0.05 L, L = 2.5, periodic in both directions. Both species are a Synge gas with
// three velocity dimensions, rest-frame density 1 and temperature Theta = 1 (units of the rest-mass
// energy), and the uniform velocities -/+ 10^-4 c along x; there is no field at t = 0. The Coulomb
// collisions, which the source step takes with the field (fluid_em_coupling_sr_coll_node_solve),
// damp the oscillation of E_x: its energy decays at nu = 0.05755 with the frequency omega_d =
// 0.67586 (rt_dg_sr_5m_plasma_osc_cross_1x.c). The fluids evolve J [D, S_x, S_y, S_z, tau] and the
// field J [E, B], each with the projection of the Jacobian J of the map by its own quadrature (p +
// 1 and p + 2 Gauss-Legendre nodes per direction). The implicit fluid-Maxwell source step divides
// each state by its Jacobian at the nodes and multiplies it back, so a uniform physical state stays
// the uniform state of both solvers.
//
// Figures of merit at t = 50 (serendipity p1, 4 x 4 cells, 1102 steps, nu dt = 0.0026): the maxima
// of the E_x field energy decay at the rate 0.0575327 with the frequency 0.675811 from the times of
// the maxima, against 0.0575319 and 0.675811 of the time-centred step (the trapezoidal rule on the
// damped oscillation, rt_dg_sr_5m_plasma_osc_cross_1x.c; use_explicit_sources,
// rt_dg_sr_5m_wavy_plasma_osc_cross_explicit_2x.c, gives the rate 0.0574831 of the stage steps of
// the collisions, nu (1 - 5 nu dt/12) = 0.0574829). The energy of the staggered state, the field
// energy and the fluid energies tau (x-op_split_energy.gkyl, column 0) less the change at the step
// changes (column 3), changes by less than 1e-14 of its value (round-off); the written field and
// fluid energies, those of the time-centred state, are lower by the oscillation energy of column 1,
// at most 2.2e-12 of the total (the largest field energy is 2.4e-7). The densities change by less
// than 1e-14. The state stays uniform: the field energies of E_y and B_z stay below 5e-30, and at t
// = 50 the cell averages of the densities differ by less than 4e-14 of their values.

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

struct osc_ctx {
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
  double eps_amp; // Amplitude of the velocity perturbation (units of c).
  double nu_frac; // Factor of the collision rates.

  // Simulation parameters.
  double map_amp; // Amplitude of the sinusoidal map.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double L; // Domain size (every direction).
  int poly_order; // Polynomial order.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  struct gkyl_wv_eqn *sr_euler; // Equation object (for the conserved state of the primitives).
};

struct osc_ctx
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
  double eps_amp = 1.0e-4; // Amplitude of the velocity perturbation (units of c).
  double nu_frac = 2.0; // Factor of the collision rates.

  // Simulation parameters.
  int Nx = 4; // Cell count (x-direction).
  int Ny = 4; // Cell count (y-direction).
  double L = 2.5; // Domain size (every direction).
  double map_amp = 0.05 * L; // Amplitude of the sinusoidal map.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 50.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct osc_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass = mass,
    .charge_elc = charge_elc,
    .charge_pos = charge_pos,
    .n0 = n0,
    .T0 = T0,
    .eps_amp = eps_amp,
    .nu_frac = nu_frac,
    .map_amp = map_amp,
    .Nx = Nx,
    .Ny = Ny,
    .L = L,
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

// Conserved state [D, S_x, S_y, S_z, tau] of a species: uniform rest-frame density and temperature,
// and the uniform velocity sign eps_amp c along x.
static void
species_init(const struct osc_ctx *app, double sign, const double *xn, double *fout)
{
  double vx = sign * app->eps_amp;
  double W = 1.0 / sqrt(1.0 - vx * vx); // Lorentz factor.
  double u[3] = {W * vx, 0.0, 0.0}; // Spatial four-velocity.

  gkyl_wv_sr_euler_cons_vars(app->sr_euler, app->n0 * app->mass, app->T0 / app->mass, u, fout);
}

void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct osc_ctx *app = ctx;
  species_init(app, -1.0, xn, fout);
}

void
evalPosInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct osc_ctx *app = ctx;
  species_init(app, 1.0, xn, fout);
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // Set electric field, magnetic field and correction potentials.
  for (int i = 0; i < 8; ++i) {
    fout[i] = 0.0;
  }
}

// Non-orthogonal sinusoidal map of the box onto itself, periodic up to a translation over the
// domain size in each direction.
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct osc_ctx *app = ctx;
  double u = zc[0], v = zc[1], a = app->map_amp, k = 2.0 * app->pi / app->L;
  double su = sin(k * u);
  xp[0] = u + a * su * sin(k * v);
  xp[1] = v - a * su * sin(2.0 * k * v);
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

  struct osc_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electron/positron equations (Synge gas, HLLC fluxes).
  struct gkyl_wv_sr_euler_inp sr_euler_inp = {
    .eos = WV_SR_EULER_EOS_SYNGE,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_sr_euler_inew(&sr_euler_inp);
  struct gkyl_wv_eqn *pos_euler = gkyl_wv_sr_euler_inew(&sr_euler_inp);
  ctx.sr_euler = elc_euler;

  // The species collide with each other (Coulomb collisions).
  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_euler,
    .init = evalElcInit,
    .ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 1,
        .collide_with = {"pos"},
        .nu_frac = ctx.nu_frac,
        .den_ref = ctx.n0,
        .temp_ref = ctx.T0,
        .hbar = 1.0,
        .eps0 = ctx.epsilon0,
      },
  };

  struct gkyl_vlasov_fluid_species pos = {
    .equation = pos_euler,
    .init = evalPosInit,
    .ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
        .nu_frac = ctx.nu_frac,
        .den_ref = ctx.n0,
        .temp_ref = ctx.T0,
        .hbar = 1.0,
        .eps0 = ctx.epsilon0,
      },
  };

  // Vlasov app (fluids and field on the map).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {0.0, 0.0},
    .upper = {ctx.L, ctx.L},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .mapc2p = mapc2p,
        .c2p_ctx = &ctx,
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
          },
      },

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

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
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

// Relaxation of three DG special relativistic Euler fluids to a common flow and temperature on a
// mapped grid (2x, no field): rt_dg_sr_euler_cross_relax_three_1x.c on the non-orthogonal map of
// rt_dg_euler_wavy_cross_relax_three_2x.c, x = u + a sin(2 pi u) sin(2 pi v),
// y = v - a sin(2 pi u) sin(4 pi v), a = 0.05, periodic in both directions. Homogeneous electrons
// (Synge gas with three velocity dimensions, T = 1 in units of the electron rest-mass energy,
// four-velocity 1 c along x), positrons (RC equation of state, T = 0.3, four-velocity -0.5 c) and
// ions (mass 4, RC equation of state, T = 0.05, at rest), each with rest-frame density 1, collide
// with each other: every species exchanges four-momentum with the other two as the Beliaev-Budker
// (relativistic Landau) collision operator does between drifting Maxwell-Juttner distributions
// (gkyl_fluid_coll_cross, one node solve for all pairs in one backward-Euler step in each SSP-RK3
// stage), with the collision rates scaled by nu_frac = 100. The evolved states are
// J [D, S_x, S_y, S_z, tau] with J the Jacobian of the map, which differs from node to node; the
// exchange reads the physical state at the nodes.
//
// Figures of merit (serendipity p1, 8 x 8 cells, to t = 20, 1345 steps): the densities change by
// less than 4e-14, and the total momentum and the total energy by less than 5e-14 of their values
// (round-off). In every cell the species end at T = 0.829492 and the four-velocity 0.323100 c of
// rt_dg_sr_euler_cross_relax_three_1x.c, the common temperature and flow that have the momentum sum
// and the energy sum of the initial state, to below 2e-13, and the state stays uniform: the cell
// averages agree to 3e-13 and the slope coefficients stay below 7e-14 of the cell averages. The
// distance of the momentum of each species from its final value falls by a factor e at
// t = 0.15 to 0.31 and by 1e6 at t = 2.9 to 3.2.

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

struct cross_relax_ctx {
  // Physical constants (using normalized code units, c = 1).
  double epsilon0; // Permittivity of free space (in the Coulomb logarithm).
  double mass_elc; // Mass of the electrons and of the positrons.
  double charge_elc; // Electron charge.
  double charge_pos; // Positron charge.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.
  double n0; // Rest-frame number density of each species.
  double T_elc; // Electron temperature (units of the electron rest-mass energy).
  double T_pos; // Positron temperature.
  double T_ion; // Ion temperature.
  double u_elc; // Electron four-velocity along x (units of c).
  double u_pos; // Positron four-velocity along x.
  double nu_frac; // Factor of the collision rates.
  double T_ref; // Reference temperature of the Coulomb logarithm.

  // Simulation parameters.
  double pi; // Pi.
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

  // Equation objects (for the conserved state of the primitives).
  struct gkyl_wv_eqn *elc_euler;
  struct gkyl_wv_eqn *pos_euler;
  struct gkyl_wv_eqn *ion_euler;
};

struct cross_relax_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units, c = 1).
  double epsilon0 = 1.0; // Permittivity of free space (in the Coulomb logarithm).
  double mass_elc = 1.0; // Mass of the electrons and of the positrons.
  double charge_elc = -1.0; // Electron charge.
  double charge_pos = 1.0; // Positron charge.
  double mass_ion = 4.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.
  double n0 = 1.0; // Rest-frame number density of each species.
  double T_elc = 1.0; // Electron temperature (units of the electron rest-mass energy).
  double T_pos = 0.3; // Positron temperature.
  double T_ion = 0.05; // Ion temperature.
  double u_elc = 1.0; // Electron four-velocity along x (units of c).
  double u_pos = -0.5; // Positron four-velocity along x.
  double nu_frac = 100.0; // Factor of the collision rates.
  double T_ref = 1.0; // Reference temperature of the Coulomb logarithm.

  // Simulation parameters.
  double pi = M_PI; // Pi.
  double map_amp = 0.05; // Amplitude of the sinusoidal map.
  int Nx = 8; // Cell count (x-direction).
  int Ny = 8; // Cell count (y-direction).
  double L = 1.0; // Domain size (every direction).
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

  struct cross_relax_ctx ctx = {
    .epsilon0 = epsilon0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .charge_pos = charge_pos,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .n0 = n0,
    .T_elc = T_elc,
    .T_pos = T_pos,
    .T_ion = T_ion,
    .u_elc = u_elc,
    .u_pos = u_pos,
    .nu_frac = nu_frac,
    .T_ref = T_ref,
    .pi = pi,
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

void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double mass_elc = app->mass_elc;
  double n0 = app->n0;
  double T_elc = app->T_elc;
  double u_elc = app->u_elc;

  double u[3] = {u_elc, 0.0, 0.0}; // Spatial four-velocity.

  gkyl_wv_sr_euler_cons_vars(app->elc_euler, n0 * mass_elc, T_elc / mass_elc, u, fout);
}

void
evalPosInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double mass_elc = app->mass_elc;
  double n0 = app->n0;
  double T_pos = app->T_pos;
  double u_pos = app->u_pos;

  double u[3] = {u_pos, 0.0, 0.0}; // Spatial four-velocity.

  gkyl_wv_sr_euler_cons_vars(app->pos_euler, n0 * mass_elc, T_pos / mass_elc, u, fout);
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double mass_ion = app->mass_ion;
  double n0 = app->n0;
  double T_ion = app->T_ion;

  double u[3] = {0.0, 0.0, 0.0}; // Spatial four-velocity.

  gkyl_wv_sr_euler_cons_vars(app->ion_euler, n0 * mass_ion, T_ion / mass_ion, u, fout);
}

// Non-orthogonal sinusoidal map of the box onto itself, periodic up to a translation over the
// domain size in each direction.
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct cross_relax_ctx *app = ctx;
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

  struct cross_relax_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons (Synge gas with three velocity dimensions, HLLC fluxes): every species collides with
  // the other two.
  struct gkyl_wv_sr_euler_inp elc_euler_inp = {
    .eos = WV_SR_EULER_EOS_SYNGE,
    .gas_gamma = 5.0 / 3.0,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_sr_euler_inew(&elc_euler_inp);
  ctx.elc_euler = elc_euler;
  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_euler,
    .init = evalElcInit,
    .ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 2,
        .collide_with = {"pos", "ion"},
        .nu_frac = ctx.nu_frac,
        .den_ref = ctx.n0,
        .temp_ref = ctx.T_ref,
        .hbar = 1.0,
        .eps0 = ctx.epsilon0,
      },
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
  struct gkyl_vlasov_fluid_species pos = {
    .equation = pos_euler,
    .init = evalPosInit,
    .ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 2,
        .collide_with = {"elc", "ion"},
        .nu_frac = ctx.nu_frac,
        .den_ref = ctx.n0,
        .temp_ref = ctx.T_ref,
        .hbar = 1.0,
        .eps0 = ctx.epsilon0,
      },
  };

  // Ions (RC equation of state, HLLC fluxes), at rest.
  struct gkyl_wv_sr_euler_inp ion_euler_inp = {
    .eos = WV_SR_EULER_EOS_RC,
    .gas_gamma = 5.0 / 3.0,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_sr_euler_inew(&ion_euler_inp);
  ctx.ion_euler = ion_euler;
  struct gkyl_vlasov_fluid_species ion = {
    .equation = ion_euler,
    .init = evalIonInit,
    .ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 2,
        .collide_with = {"elc", "pos"},
        .nu_frac = ctx.nu_frac,
        .den_ref = ctx.n0,
        .temp_ref = ctx.T_ref,
        .hbar = 1.0,
        .eps0 = ctx.epsilon0,
      },
  };

  // Vlasov app (fluids on the map, no field).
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

    .num_species = 3,
    .species =
      {
        {
          .name = "elc",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .fluid = elc,
        },
        {
          .name = "pos",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_pos,
          .mass = ctx.mass_elc,
          .fluid = pos,
        },
        {
          .name = "ion",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_ion,
          .mass = ctx.mass_ion,
          .fluid = ion,
        },
      },

    .skip_field = true,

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
  gkyl_wv_eqn_release(ion_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

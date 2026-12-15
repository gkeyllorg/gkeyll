// Relaxation of three DG Euler fluids to a common flow and temperature on a mapped grid (2x, no
// field): rt_dg_euler_cross_relax_three_1x on the non-orthogonal map of
// rt_dg_euler_wavy_free_stream_2x, x = u + a sin(2 pi u) sin(2 pi v), y = v - a sin(2 pi u) sin(4 pi
// v), a = 0.05, periodic in both directions. Homogeneous electrons (mass 1, charge -1, T = 1,
// velocity 0.3 along x), ions (mass 4, charge 1, T = 0.5, at rest) and heavy ions (mass 16, charge
// 2, T = 0.2, velocity -0.1), each with density 1 and adiabatic index 5/3, collide with the
// Spitzer frequencies (nu_frac = 10, Coulomb logarithms at the reference density 1 and temperature
// 1). The evolved states are J [rho, rho u, E] with J the Jacobian of the map, which differs from
// node to node; the exchange reads the physical state at the nodes, and the Spitzer frequency is
// proportional to the density of the partner.
//
// Figures of merit (serendipity p1, 8 x 8 cells, to t = 20, 2351 steps): the flow and the
// temperature of every species at every step agree with a replay of the exchange of a uniform state
// to below 2e-15 and 3e-14 (relative); the replay takes the step sizes of the run, the stage
// combinations of SSP-RK3 and one backward-Euler Greene step per stage over dt, dt/4 and 2 dt/3
// with the Spitzer frequencies of the stage state. The masses change by less than 4e-15, the total
// momentum by less than 8e-14 of the sum of |rho u| and the total energy by less than 2e-13 of its
// value. The species end at the common flow u = -0.061905 (to below 1e-14) and temperature T =
// 0.585503 (to 4.2e-10) of rt_dg_euler_cross_relax_three_1x, and the state stays uniform: the slope
// coefficients stay below 5e-13 and the cell averages agree to 6e-13.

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

struct cross_relax_ctx {
  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double epsilon0; // Permittivity of free space (in the Coulomb logarithm).
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.
  double mass_imp; // Mass of the heavy ions.
  double charge_imp; // Charge of the heavy ions.
  double n0; // Number density of each species.
  double T_elc; // Electron temperature.
  double T_ion; // Ion temperature.
  double T_imp; // Temperature of the heavy ions.
  double u_elc; // Electron velocity.
  double u_imp; // Velocity of the heavy ions.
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
};

struct cross_relax_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double epsilon0 = 1.0; // Permittivity of free space (in the Coulomb logarithm).
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_ion = 4.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.
  double mass_imp = 16.0; // Mass of the heavy ions.
  double charge_imp = 2.0; // Charge of the heavy ions.
  double n0 = 1.0; // Number density of each species.
  double T_elc = 1.0; // Electron temperature.
  double T_ion = 0.5; // Ion temperature.
  double T_imp = 0.2; // Temperature of the heavy ions.
  double u_elc = 0.3; // Electron velocity.
  double u_imp = -0.1; // Velocity of the heavy ions.
  double nu_frac = 10.0; // Factor of the collision rates.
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
    .gas_gamma = gas_gamma,
    .epsilon0 = epsilon0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_imp = mass_imp,
    .charge_imp = charge_imp,
    .n0 = n0,
    .T_elc = T_elc,
    .T_ion = T_ion,
    .T_imp = T_imp,
    .u_elc = u_elc,
    .u_imp = u_imp,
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

  double gas_gamma = app->gas_gamma;
  double mass_elc = app->mass_elc;
  double n0 = app->n0;
  double T_elc = app->T_elc;
  double u_elc = app->u_elc;

  double rho = n0 * mass_elc; // Mass density.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * u_elc;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n0 * T_elc / (gas_gamma - 1.0) + 0.5 * rho * u_elc * u_elc;
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mass_ion = app->mass_ion;
  double n0 = app->n0;
  double T_ion = app->T_ion;

  double rho = n0 * mass_ion; // Mass density.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n0 * T_ion / (gas_gamma - 1.0);
}

void
evalImpInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mass_imp = app->mass_imp;
  double n0 = app->n0;
  double T_imp = app->T_imp;
  double u_imp = app->u_imp;

  double rho = n0 * mass_imp; // Mass density.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * u_imp;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n0 * T_imp / (gas_gamma - 1.0) + 0.5 * rho * u_imp * u_imp;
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

  // Electrons (HLLC fluxes): every species collides with the other two (Spitzer frequencies).
  struct gkyl_wv_euler_inp elc_euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_inew(&elc_euler_inp);
  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_euler,
    .init = evalElcInit,
    .ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 2,
        .collide_with = {"ion", "imp"},
        .nu_frac = ctx.nu_frac,
        .den_ref = ctx.n0,
        .temp_ref = ctx.T_ref,
        .hbar = 1.0,
        .eps0 = ctx.epsilon0,
      },
  };

  // Ions (HLLC fluxes), at rest.
  struct gkyl_wv_euler_inp ion_euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_euler_inew(&ion_euler_inp);
  struct gkyl_vlasov_fluid_species ion = {
    .equation = ion_euler,
    .init = evalIonInit,
    .ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 2,
        .collide_with = {"elc", "imp"},
        .nu_frac = ctx.nu_frac,
        .den_ref = ctx.n0,
        .temp_ref = ctx.T_ref,
        .hbar = 1.0,
        .eps0 = ctx.epsilon0,
      },
  };

  // Heavy ions (HLLC fluxes).
  struct gkyl_wv_euler_inp imp_euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *imp_euler = gkyl_wv_euler_inew(&imp_euler_inp);
  struct gkyl_vlasov_fluid_species imp = {
    .equation = imp_euler,
    .init = evalImpInit,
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
          .name = "ion",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_ion,
          .mass = ctx.mass_ion,
          .fluid = ion,
        },
        {
          .name = "imp",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_imp,
          .mass = ctx.mass_imp,
          .fluid = imp,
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
  gkyl_wv_eqn_release(ion_euler);
  gkyl_wv_eqn_release(imp_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

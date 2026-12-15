// Collisional plasma oscillation of an electron-ion plasma with two DG 5-moment (Euler) fluids and
// the Maxwell field of the Vlasov app on a mapped grid (2x), with explicit sources: the fluids, the
// map and the collisions of rt_dg_5m_wavy_plasma_osc_cross_2x.c, x = u + a sin(k u) sin(k v),
// y = v - a sin(k u) sin(2 k v), k = 2 pi / L, a = 0.05 L, L = 1.8, periodic in both directions.
// The fluid-field coupling is explicit (use_explicit_sources): the Lorentz force of the fluids
// takes the physical field of the fluxes of the Maxwell solve, and the field takes the physical
// currents of the fluids (the quotient of their states by their Jacobian at the nodes) weighted by
// the projection of the Jacobian of the map by its own quadrature, so a uniform physical state
// stays the uniform state of both solvers. The collisions are one backward-Euler friction step
// after each SSP-RK3 stage, over dt, dt / 4 and 2 dt / 3 (see rt_dg_5m_wavy_plasma_osc_cross_2x.c
// for the implicit source step).
//
// Figures of merit at t = 50 (serendipity p1, 4 x 4 cells, 1531 steps): the maxima of the E_x field
// energy decay at the rate 0.0877074 with the frequency 1.018252, against 0.0877074 and 1.018251
// from the eigenvalues of the step of the uniform state (SSP-RK3 of E_x, u_e and u_i with the
// friction steps at the Spitzer frequency of the initial temperature). The sum of the field energy
// and of the fluid energies decreases by 3.1e-13 (3.2e-12 of its value), and a replay of the
// uniform state that carries the fluid energies gives -3.00e-13: the difference, below 2e-14, is
// round-off (the largest field energy is 1.5e-8). The densities change by less than 2e-15. The
// state stays uniform: the field energies of E_y and B_z stay below 5e-31, and at t = 50 the cell
// averages of the densities differ by less than 2e-14 of their values.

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

struct plasma_osc_ctx {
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
  double eps_amp; // Electron velocity.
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

struct plasma_osc_ctx
create_ctx(void)
{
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
  double eps_amp = 1.0e-4; // Electron velocity.
  double nu_frac = 0.002; // Factor of the collision rates.
  double T_ref = 1.0; // Reference temperature of the Coulomb logarithm.

  // Simulation parameters.
  double pi = M_PI; // Pi.
  int Nx = 4; // Cell count (x-direction).
  int Ny = 4; // Cell count (y-direction).
  double L = 1.8; // Domain size (every direction).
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

  struct plasma_osc_ctx ctx = {
    .gas_gamma = gas_gamma,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .n0 = n0,
    .T0 = T0,
    .eps_amp = eps_amp,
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
  struct plasma_osc_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mass_elc = app->mass_elc;
  double n0 = app->n0;
  double T0 = app->T0;
  double eps_amp = app->eps_amp;

  double rho = n0 * mass_elc; // Mass density.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * eps_amp;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * eps_amp * eps_amp;
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct plasma_osc_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double mass_elc = app->mass_elc;
  double mass_ion = app->mass_ion;
  double n0 = app->n0;
  double T0 = app->T0;
  double eps_amp = app->eps_amp;

  double rho = n0 * mass_ion; // Mass density.
  double ux = -(mass_elc / mass_ion) * eps_amp; // Velocity.
  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = rho * ux;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = n0 * T0 / (gas_gamma - 1.0) + 0.5 * rho * ux * ux;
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

// Non-orthogonal sinusoidal map of the box onto itself, periodic up to a translation over the
// domain size in each direction.
static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct plasma_osc_ctx *app = ctx;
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

  struct plasma_osc_ctx ctx = create_ctx(); // Context for initialization functions.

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

  // Electrons (HLLC fluxes): they collide with the ions (Spitzer frequencies).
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
        .num_cross_collisions = 1,
        .collide_with = {"ion"},
        .nu_frac = ctx.nu_frac,
        .den_ref = ctx.n0,
        .temp_ref = ctx.T_ref,
        .hbar = 1.0,
        .eps0 = ctx.epsilon0,
      },
  };

  // Ions (HLLC fluxes), with the opposite momentum.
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
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
        .nu_frac = ctx.nu_frac,
        .den_ref = ctx.n0,
        .temp_ref = ctx.T_ref,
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
      },

    .field = field,
    .use_explicit_sources = true,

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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

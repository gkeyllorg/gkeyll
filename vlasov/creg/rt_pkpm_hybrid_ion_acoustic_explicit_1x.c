// Ion acoustic wave with PKPM ions and fluid electrons (1x), the counterpart of
// vlasov/creg/rt_vlasov_hybrid_ion_acoustic_explicit_1x1v.c (kinetic ions in one velocity dimension
// with the same electron fluid and the same ion self-collisions; collisions between a kinetic and a
// fluid species are not supported, so that test has no ion-electron exchange). Maxwellian ions
// (mi/me = 100, Te/Ti = 2) and an adiabatic electron fluid (gamma = 5/3, HLLC flux) carry a
// travelling wave at k lambda_De = 0.05, started from the linear densities and velocities of the
// wave with an ion density amplitude of 1e-4. The ions are a PKPM species: the density and the
// velocity of the wave are in their fluid state and F is a Maxwellian in w = v_par/xi, which is not
// the kinetic eigenfunction: the rest of the perturbation phase-mixes during the first period, so
// the figures of merit are taken after it. A uniform magnetic field along x sets the field
// direction; along it the ions are kinetic, so the collisionless linear theory is that of the
// kinetic test. The ions have LBO collisions with constant frequencies: nu_ii = 2e-4 omega_pi among
// themselves and nu_ie = (me/mi) nu_ei with the electron fluid, nu_ei = 2e-3 omega_pi. The pair
// exchanges momentum and energy through the fluid states, which relaxes Te - Ti by 1.6% during the
// run (Te/Ti = 1.98 at the end).
// The fluid-field coupling is advanced explicitly within the SSP-RK3 step (use_explicit_sources):
// the Lorentz force is in the right-hand side of both species and their currents are on the Ampere
// right-hand side of every stage, with the step resolving the electron plasma and cyclotron
// frequencies; rt_pkpm_hybrid_ion_acoustic_1x.c is the same problem with the staggered operator
// split.
// Collisionless linear theory at Te/Ti = 2, 1 + chi_i + chi_e = 0 with chi_i = (1 + zeta Z(zeta)) /
// (k lambda_Di)^2, zeta = omega / (sqrt(2) k v_ti), and chi_e = -omega_pe^2 / (omega^2 - gamma k^2
// Te / me): omega = 0.09470 omega_pi, damping rate 0.01333 omega_pi.
// Figures of merit (32 cells, 48 in w, 3992 steps, omega_pe dt = 0.50: the explicit step resolves
// omega_pe + |Omega_ce| of the electron fluid, and the field that sets the direction has |Omega_ce|
// = omega_pe, so the step is half that of the kinetic test): between t = 1 and 3 wave periods the
// ion density wave decays at 0.01329 omega_pi (-0.3%) with omega = 0.09453 omega_pi (-0.2%). The
// kinetic test, with its one velocity dimension, gives 0.01311 and 0.09461, so its figures are not
// the values to reproduce here. The total energy changes by less than 2e-12 of itself (5e-4 of
// twice the initial kinetic energy of the ion flow).

#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_euler.h>
#include <gkyl_util.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct ion_acoustic_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.

  double n0; // Reference number density.
  double Te; // Electron temperature.
  double Ti; // Ion temperature.
  double gas_gamma; // Adiabatic index of the electron fluid.
  double vti; // Ion thermal velocity.
  double B0; // Magnetic field along x (sets the field direction b).
  double nu_ii; // Ion-ion collision frequency.
  double nu_ei; // Electron-ion collision frequency.
  double nu_ie; // Ion-electron collision frequency.

  double alpha; // Amplitude of the ion density of the wave, relative to n0.
  double k0; // Wave number.
  double omega_r; // Real frequency of the wave (linear theory).
  double omega_i; // Growth rate of the wave (linear theory; negative: damped).
  double E0; // Amplitude of the electric field of the wave.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (ion velocity space: normalized parallel velocity w).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (ion velocity space: w = v_par/xi).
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

// Density of the electron fluid in the wave per unit electric field: with all perturbations
// proportional to exp(i (k x - omega t)), continuity and the momentum equation of an adiabatic
// fluid give n_e = -i q_e n0 k E / (gamma Te k^2 - m_e omega^2).
static double complex
elc_density_response(const struct ion_acoustic_ctx *app)
{
  double complex omega = app->omega_r + I * app->omega_i;
  double k0 = app->k0;
  return -I * app->charge_elc * app->n0 * k0 /
         (app->gas_gamma * app->Te * k0 * k0 - app->mass_elc * omega * omega);
}

struct ion_acoustic_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_ion = 100.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.

  double n0 = 1.0; // Reference number density.
  double Te = 1.0; // Electron temperature.
  double Ti = 0.5; // Ion temperature.
  double gas_gamma = 5.0 / 3.0; // Adiabatic index of the electron fluid.
  double vti = sqrt(Ti / mass_ion); // Ion thermal velocity.
  double B0 = 1.0; // Magnetic field along x (sets the field direction b).
  double omega_pi =
    sqrt(n0 * charge_ion * charge_ion / (epsilon0 * mass_ion)); // Ion plasma frequency.
  double nu_ii = 2.0e-4 * omega_pi; // Ion-ion collision frequency.
  double nu_ei = 2.0e-3 * omega_pi; // Electron-ion collision frequency.
  double nu_ie = (mass_elc / mass_ion) * nu_ei; // Ion-electron collision frequency.

  double alpha = 1.0e-4; // Amplitude of the ion density of the wave, relative to n0.
  double k0 = 0.05; // Wave number (k lambda_De = 0.05).
  // Root of the dispersion relation of kinetic ions and adiabatic fluid electrons (see the
  // header), in units of the electron plasma frequency.
  double omega_r = 0.009469560873; // Real frequency of the wave.
  double omega_i = -0.001332945847; // Growth rate of the wave.

  // Simulation parameters.
  int Nx = 32; // Cell count (configuration space: x-direction).
  int Nvx = 48; // Cell count (ion velocity space: normalized parallel velocity w).
  double Lx = 2.0 * pi / k0; // Domain size (configuration space: x-direction).
  double vx_max = 6.0; // Domain boundary (ion velocity space: w = v_par/xi).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 3.0 * (2.0 * pi / omega_r); // Final simulation time (three wave periods).
  int num_frames = 3; // Number of output frames (one per wave period).
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct ion_acoustic_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .n0 = n0,
    .Te = Te,
    .Ti = Ti,
    .gas_gamma = gas_gamma,
    .vti = vti,
    .B0 = B0,
    .nu_ii = nu_ii,
    .nu_ei = nu_ei,
    .nu_ie = nu_ie,
    .alpha = alpha,
    .k0 = k0,
    .omega_r = omega_r,
    .omega_i = omega_i,
    .Nx = Nx,
    .Nvx = Nvx,
    .Lx = Lx,
    .vx_max = vx_max,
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

  // Field amplitude of the requested ion density amplitude: Gauss's law of the wave is
  // i k eps0 E = q_i n_i + q_e n_e.
  double complex ion_response =
    (I * k0 * epsilon0 - charge_elc * elc_density_response(&ctx)) / charge_ion;
  ctx.E0 = alpha * n0 / cabs(ion_response);

  return ctx;
}

void
evalIonDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ion_acoustic_ctx *app = ctx;
  double w = xn[1];

  double pi = app->pi;

  double F = exp(-0.5 * w * w) / sqrt(2.0 * pi); // Normalized Maxwellian in w = v_par/xi.

  // Set normalized ion distribution functions [F, G] (G = (T_perp/T) F = F).
  fout[0] = F;
  fout[1] = F;

  // No first harmonic: the blocks [M0_perp (x, y, z), N_perp (x, y, z)] vanish.
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
evalIonFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ion_acoustic_ctx *app = ctx;
  double x = xn[0];

  double vti = app->vti;
  double n0 = app->n0;
  double k0 = app->k0;

  // Density of the wave from Gauss's law, i k eps0 E = q_i n_i + q_e n_e, and the velocity that
  // moves it at the phase speed (continuity: u = omega_r n / (k n0)). The ions start as a
  // Maxwellian with these moments, which is not the kinetic eigenfunction of the damped wave: the
  // rest of the perturbation phase-mixes during the first period.
  double complex phase = cexp(I * k0 * x);
  double complex n1 = (I * k0 * app->epsilon0 - app->charge_elc * elc_density_response(app)) *
                      app->E0 / app->charge_ion;
  double n = n0 + creal(n1 * phase);
  double ux = creal(app->omega_r * n1 / (k0 * n0) * phase);

  double rho = app->mass_ion * n; // Ion mass density.
  double E = 0.5 * rho * ux * ux + 1.5 * rho * vti * vti; // Ion total energy density.

  // Set ion fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = rho * ux;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E;
}

void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ion_acoustic_ctx *app = ctx;
  double x = xn[0];

  double gas_gamma = app->gas_gamma;
  double mass = app->mass_elc;
  double n0 = app->n0;
  double Te = app->Te;
  double k0 = app->k0;
  double complex omega = app->omega_r + I * app->omega_i;

  // Density, velocity (continuity: u = omega n / (k n0)) and pressure (adiabatic) of the wave.
  double complex phase = cexp(I * k0 * x);
  double complex n1 = elc_density_response(app) * app->E0;
  double n = n0 + creal(n1 * phase);
  double ux = creal(omega * n1 / (k0 * n0) * phase);
  double p = n0 * Te + creal(gas_gamma * Te * n1 * phase);

  // Set mass density, momentum density and total energy density.
  double rho = mass * n;
  fout[0] = rho;
  fout[1] = rho * ux;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p / (gas_gamma - 1.0) + 0.5 * rho * ux * ux;
}

void
evalNuII(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ion_acoustic_ctx *app = ctx;

  // Set ion-ion collision frequency.
  fout[0] = app->nu_ii;
}

void
evalNuEI(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ion_acoustic_ctx *app = ctx;

  // Set electron-ion collision frequency.
  fout[0] = app->nu_ei;
}

void
evalNuIE(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ion_acoustic_ctx *app = ctx;

  // Set ion-electron collision frequency.
  fout[0] = app->nu_ie;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ion_acoustic_ctx *app = ctx;
  double x = xn[0];

  // Set electric field.
  fout[0] = app->E0 * cos(app->k0 * x);
  fout[1] = 0.0, fout[2] = 0.0;
  // Set magnetic field.
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  // Set correction potentials.
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
evalExternalFieldInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct ion_acoustic_ctx *app = ctx;

  double B0 = app->B0;

  // Set external electric and magnetic fields.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = B0;
  fout[4] = 0.0;
  fout[5] = 0.0;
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

  struct ion_acoustic_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Ions (PKPM).
  struct gkyl_vlasov_kinetic_species ion_kinetic = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalIonDistInit, .ctx_func = &ctx},

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .self_nu = evalNuII,
        .self_nu_ctx = &ctx,
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
        .cross_nu = {evalNuIE},
        .cross_nu_ctx = {&ctx},
      },
  };

  struct gkyl_vlasov_fluid_species ion_fluid = {.init = evalIonFluidInit, .ctx = &ctx};

  // Electrons (adiabatic fluid, HLLC fluxes): they collide with the ions through the exchange.
  struct gkyl_wv_euler_inp euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_inew(&euler_inp);
  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_euler,
    .init = evalElcInit,
    .ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 1,
        .collide_with = {"ion"},
        .cross_nu = {evalNuEI},
        .cross_nu_ctx = {&ctx},
      },
  };

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .ext_em = evalExternalFieldInit,
    .ext_em_ctx = &ctx,
  };

  // Vlasov app with a PKPM species (ions) and a fluid species (electrons).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 1,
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
         .name = "ion",
         .charge = ctx.charge_ion,
         .mass = ctx.mass_ion,
         .type = GKYL_SPECIES_PKPM,
         .kinetic = ion_kinetic,
         .fluid = ion_fluid,
       },
       {
         .name = "elc",
         .charge = ctx.charge_elc,
         .mass = ctx.mass_elc,
         .type = GKYL_SPECIES_FLUID,
         .fluid = elc,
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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

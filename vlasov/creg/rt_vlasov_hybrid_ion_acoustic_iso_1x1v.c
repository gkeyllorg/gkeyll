// Ion acoustic wave with kinetic ions and isothermal fluid electrons (hybrid Vlasov-Maxwell, 1x1v),
// the variant of rt_vlasov_hybrid_ion_acoustic_1x1v with an isothermal Euler fluid (p = n Te, Roe
// flux) for the electrons. Maxwellian ions (mi/me = 100, Te/Ti = 2) and the electron fluid carry a
// travelling wave at k lambda_De = 0.05, started from the linear densities and velocities of the
// wave with an ion density amplitude of 1e-4. The ions start as a Maxwellian with these moments,
// which is not the kinetic eigenfunction: the rest of the perturbation phase-mixes during the first
// period, so the figures of merit are taken after it. The ions have LBO self-collisions at nu_ii =
// 2e-4 omega_pi, as in rt_vlasov_hybrid_ion_acoustic_1x1v; there are no collisions with the
// electron fluid. The fluid-EM coupling is the implicit staggered split: the source step takes the
// ion current as known and solves the electron momentum with E, the transport step moves the ions
// with that E. Collisionless linear theory, 1 + chi_i + chi_e = 0 with chi_i = (1 + zeta Z(zeta)) /
// (k lambda_Di)^2, zeta = omega / (sqrt(2) k v_ti), and chi_e = -omega_pe^2 / (omega^2 - k^2 Te /
// me): omega = 0.08339 omega_pi, damping rate 0.02024 omega_pi. Kinetic electrons give omega =
// 0.08590 omega_pi and a damping rate of 0.02508 omega_pi; adiabatic fluid electrons (gamma = 5/3,
// rt_vlasov_hybrid_ion_acoustic_1x1v) 0.09470 and 0.01333. With the ion collisions (linearized
// kinetic equation in Hermite moments, of which the LBO damps moment m >= 3 at m nu_ii, and the
// isothermal electron fluid) the theory gives omega = 0.08347 omega_pi and a damping rate of
// 0.01994 omega_pi. Figures of merit (tensor p1 with the hybrid phase basis, 32 x 48 cells, 1727
// steps, omega_pe dt = 1.31): between t = 1 and 3 wave periods the ion density wave decays at
// 0.01987 omega_pi (-0.4% against the theory with collisions) with omega = 0.08308 omega_pi
// (-0.5%). The total energy (field, ions, and (1/2) rho u^2 + v_t^2 rho ln rho of the electrons)
// changes by less than 1e-10 (2e-3 of twice the initial kinetic energy of the ion flow).

#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_wv_iso_euler.h>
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

struct hybrid_ion_acoustic_ctx {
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
  double vti; // Ion thermal velocity.
  double omega_pi; // Ion plasma frequency.
  double nu_ii; // Ion-ion collision frequency.

  double alpha; // Amplitude of the ion density of the wave, relative to n0.
  double k0; // Wave number.
  double omega_r; // Real frequency of the wave (linear theory).
  double omega_i; // Growth rate of the wave (linear theory; negative: damped).
  double E0; // Amplitude of the electric field of the wave.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: vx-direction).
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
// proportional to exp(i (k x - omega t)), continuity and the momentum equation of an isothermal
// fluid give n_e = -i q_e n0 k E / (Te k^2 - m_e omega^2).
static double complex
elc_density_response(const struct hybrid_ion_acoustic_ctx *app)
{
  double complex omega = app->omega_r + I * app->omega_i;
  double k0 = app->k0;
  return -I * app->charge_elc * app->n0 * k0 / (app->Te * k0 * k0 - app->mass_elc * omega * omega);
}

struct hybrid_ion_acoustic_ctx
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
  double vti = sqrt(Ti / mass_ion); // Ion thermal velocity.
  double omega_pi =
    sqrt(n0 * charge_ion * charge_ion / (epsilon0 * mass_ion)); // Ion plasma frequency.
  double nu_ii = 2.0e-4 * omega_pi; // Ion-ion collision frequency.

  double alpha = 1.0e-4; // Amplitude of the ion density of the wave, relative to n0.
  double k0 = 0.05; // Wave number (k lambda_De = 0.05).
  // Root of the dispersion relation of kinetic ions and isothermal fluid electrons (see the
  // header), in units of the electron plasma frequency.
  double omega_r = 0.008338515405; // Real frequency of the wave.
  double omega_i = -0.002024346176; // Growth rate of the wave.

  // Simulation parameters.
  int Nx = 32; // Cell count (configuration space: x-direction).
  int Nvx = 48; // Cell count (velocity space: vx-direction).
  double Lx = 2.0 * pi / k0; // Domain size (configuration space: x-direction).
  double vx_max = 6.0 * vti; // Domain boundary (velocity space: vx-direction).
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

  struct hybrid_ion_acoustic_ctx ctx = {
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
    .vti = vti,
    .omega_pi = omega_pi,
    .nu_ii = nu_ii,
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
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_ion_acoustic_ctx *app = ctx;
  double x = xn[0], vx = xn[1];

  double pi = app->pi;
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

  // Set distribution function.
  fout[0] = n / sqrt(2.0 * pi * vti * vti) * exp(-(vx - ux) * (vx - ux) / (2.0 * vti * vti));
}

void
evalNuII(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_ion_acoustic_ctx *app = ctx;

  // Set ion-ion collision frequency.
  fout[0] = app->nu_ii;
}

void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_ion_acoustic_ctx *app = ctx;
  double x = xn[0];

  double mass = app->mass_elc;
  double n0 = app->n0;
  double k0 = app->k0;
  double complex omega = app->omega_r + I * app->omega_i;

  // Density and velocity (continuity: u = omega n / (k n0)) of the wave.
  double complex phase = cexp(I * k0 * x);
  double complex n1 = elc_density_response(app) * app->E0;
  double n = n0 + creal(n1 * phase);
  double ux = creal(omega * n1 / (k0 * n0) * phase);

  // Set mass density and momentum density.
  double rho = mass * n;
  fout[0] = rho;
  fout[1] = rho * ux;
  fout[2] = 0.0;
  fout[3] = 0.0;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_ion_acoustic_ctx *app = ctx;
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

  struct hybrid_ion_acoustic_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Ions (kinetic).
  struct gkyl_vlasov_kinetic_species ion = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalIonInit, .ctx_func = &ctx},

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .self_nu = evalNuII,
        .self_nu_ctx = &ctx,
      },

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Electrons (isothermal fluid, Roe fluxes).
  struct gkyl_wv_eqn *elc_iso_euler = gkyl_wv_iso_euler_inew(&(struct gkyl_wv_iso_euler_inp){
    .vt = sqrt(ctx.Te / ctx.mass_elc),
    .rp_type = WV_ISO_EULER_RP_ROE,
    .use_gpu = app_args.use_gpu,
  });
  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_iso_euler,
    .init = evalElcInit,
    .ctx = &ctx,
  };

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Vlasov-Maxwell app. The tensor basis at polynomial order 1 gives the kinetic species the
  // hybrid phase-space basis (order 1 in x, order 2 in v).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = GKYL_BASIS_MODAL_TENSOR,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 2,
    .species =
      {{
         .name = "ion",
         .charge = ctx.charge_ion,
         .mass = ctx.mass_ion,
         .type = GKYL_SPECIES_VLASOV,
         .kinetic = ion,
       },
       {
         .name = "elc",
         .charge = ctx.charge_elc,
         .mass = ctx.mass_elc,
         .type = GKYL_SPECIES_FLUID,
         .fluid = elc,
       }},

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
  gkyl_wv_eqn_release(elc_iso_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// Geospace Environment Modeling (GEM) magnetic reconnection challenge with two DG ten-moment fluids
// and the Maxwell field of the Vlasov app (2x), the counterpart of moments/creg/rt_10m_gem.c. The
// initial conditions follow J. Birn et al. (2001), "Geospace Environmental Modeling (GEM) Magnetic
// Reconnection Challenge", Journal of Geophysical Research: Space Physics 106 (A3): 3715-3719: a
// Harris sheet of half-width 0.5 d_i with background density 0.2, T_i / T_e = 5, m_i / m_e = 25,
// c = 10 v_A, isotropic pressure tensors, and a flux perturbation of 0.1 B_0 d_i; periodic in x,
// with reflecting walls for the fluids and perfectly conducting walls for the field in y. The
// fluid-field coupling is the staggered operator split with the implicit fluid-Maxwell source
// step, followed at the nodes by the rotation of the pressure tensors in the magnetic field and
// their relaxation to isotropy at the rate k0 sqrt(p / rho) with k0 = 5 / d_i (exponential
// integrating factor); with divergence cleaning the transport step advances B and the correction
// potential together through its stages. The fluids use the Roe flux of the Riemann solver
// (rp_type) with the characteristic slope limiter (limit_fluid) and the vertex positivity limiter,
// and the field the central flux (upwind_tau = 0, no slope limiter) with divergence cleaning of the
// magnetic field (mgnErrorSpeedFactor = 1).
//
// Figures of merit at t = 25 / Omega_ci (64 x 32 cells, serendipity p1, 4167 steps): the
// reconnected flux int |B_y(x, y = 0)| dx / 2 grows from 0.0200 to 0.0936 and the field energy
// falls from 1.511 to 1.380, while the total energy (field plus fluid energy tr(P) / 2) changes by
// 7e-6 of its value; the Lua input gives the same figures. At this resolution the current sheet
// (2.5 cells across its half-width) dissipates early: the field energy falls by 0.046 by t = 10 /
// Omega_ci, against 0.013 when resolved. At 256 x 128 cells (-x 256 -y 128) the history of the
// field energy matches that of the finite-volume counterpart at 512 x 256 cells (as many values) to
// three digits through t = 20 / Omega_ci (falls of 0.0130 and 0.0129 at t = 10 / Omega_ci, 0.0467
// and 0.0469 at t = 20 / Omega_ci); in the explosive phase after it the timing differs, and the
// flux at t = 25 / Omega_ci is 0.132 there and 0.145 in the finite volumes. The flux at t = 25 /
// Omega_ci is 0.094, 0.162 and 0.132 at 64 x 32, 128 x 64 and 256 x 128 cells here (0.108 at 64 x
// 32 cells with the Lax flux), and 0.105, 0.109, 0.141 and 0.145 at 64 x 64, 128 x 64, 256 x 128
// and 512 x 256 cells in the finite volumes.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_ten_moment.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct gem_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double di; // Ion skin depth.
  double n0; // Reference in-plane number density.
  double nb_over_n0; // Background number density / reference number density.
  double B0; // Reference magnetic field strength.
  double Ti_over_Te; // Ion temperature / electron temperature.
  double beta; // Total plasma beta.

  double lambda; // Current sheet width.
  double psi0; // Reference magnetic scalar potential.
  double k0; // Closure parameter (relaxation to isotropy at the rate k0 sqrt(p / rho)).

  // Derived physical quantities (using normalized code units).
  double Ti_frac; // Fraction of total temperature from ions.
  double Te_frac; // Fraction of total temperature from electrons.
  double T_tot; // Total temperature.
  double omega_ci; // Ion cyclotron frequency.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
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

struct gem_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_ion = 1.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.
  double mass_elc = 1.0 / 25.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.

  double di = 1.0; // Ion skin depth.
  double n0 = 1.0; // Reference in-plane number density.
  double nb_over_n0 = 0.2; // Background number density / reference number density.
  double B0 = 0.1; // Reference magnetic field strength.
  double Ti_over_Te = 5.0; // Ion temperature / electron temperature.
  double beta = 1.0; // Total plasma beta.

  double lambda = 0.5 * di; // Current sheet width.
  double psi0 = 0.1 * B0 * di; // Reference magnetic scalar potential.
  double k0 = 5.0 / di; // Closure parameter.

  // Derived physical quantities (using normalized code units).
  double Ti_frac = Ti_over_Te / (1.0 + Ti_over_Te); // Fraction of total temperature from ions.
  double Te_frac = 1.0 / (1.0 + Ti_over_Te); // Fraction of total temperature from electrons.
  double T_tot = beta * (B0 * B0) / 2.0 / n0; // Total temperature.
  double omega_ci = fabs(charge_ion * B0 / mass_ion); // Ion cyclotron frequency.

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
  int Ny = 32; // Cell count (y-direction).
  double Lx = 25.6 * di; // Domain size (x-direction).
  double Ly = 12.8 * di; // Domain size (y-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 25.0 / omega_ci; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = 100; // Number of times to calculate field energy.
  int integrated_mom_calcs = 100; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct gem_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .di = di,
    .n0 = n0,
    .nb_over_n0 = nb_over_n0,
    .B0 = B0,
    .Ti_over_Te = Ti_over_Te,
    .beta = beta,
    .lambda = lambda,
    .psi0 = psi0,
    .k0 = k0,
    .Ti_frac = Ti_frac,
    .Te_frac = Te_frac,
    .T_tot = T_tot,
    .omega_ci = omega_ci,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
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
  struct gem_ctx *app = ctx;
  double y = xn[1];

  double mass = app->mass_elc;
  double charge = app->charge_elc;
  double n0 = app->n0;
  double nb_over_n0 = app->nb_over_n0;
  double B0 = app->B0;
  double lambda = app->lambda;
  double T_frac = app->Te_frac;
  double T_tot = app->T_tot;

  double sech_sq =
    (1.0 / cosh(y / lambda)) * (1.0 / cosh(y / lambda)); // Hyperbolic secant squared.

  double n = n0 * (sech_sq + nb_over_n0); // Total number density.
  double Jz = -(B0 / lambda) * sech_sq; // Total current density (z-direction).

  double rho = n * mass; // Mass density.
  double mom_z = (mass / charge) * Jz * T_frac; // Momentum density (z-direction).

  double p = n * T_tot * T_frac; // Pressure (isotropic).

  // Set mass density, momentum density and second moment P = p I + rho u u.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = mom_z;
  fout[4] = p;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = p;
  fout[8] = 0.0;
  fout[9] = p + mom_z * mom_z / rho;
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gem_ctx *app = ctx;
  double y = xn[1];

  double mass = app->mass_ion;
  double charge = app->charge_ion;
  double n0 = app->n0;
  double nb_over_n0 = app->nb_over_n0;
  double B0 = app->B0;
  double lambda = app->lambda;
  double T_frac = app->Ti_frac;
  double T_tot = app->T_tot;

  double sech_sq =
    (1.0 / cosh(y / lambda)) * (1.0 / cosh(y / lambda)); // Hyperbolic secant squared.

  double n = n0 * (sech_sq + nb_over_n0); // Total number density.
  double Jz = -(B0 / lambda) * sech_sq; // Total current density (z-direction).

  double rho = n * mass; // Mass density.
  double mom_z = (mass / charge) * Jz * T_frac; // Momentum density (z-direction).

  double p = n * T_tot * T_frac; // Pressure (isotropic).

  // Set mass density, momentum density and second moment P = p I + rho u u.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = mom_z;
  fout[4] = p;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = p;
  fout[8] = 0.0;
  fout[9] = p + mom_z * mom_z / rho;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gem_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double pi = app->pi;
  double B0 = app->B0;
  double lambda = app->lambda;
  double psi0 = app->psi0;
  double Lx = app->Lx;
  double Ly = app->Ly;

  double Bxb = B0 * tanh(y / lambda); // Magnetic field of the current sheet.

  // Set electric field.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  // Set magnetic field (current sheet plus the perturbation).
  fout[3] = Bxb - psi0 * (pi / Ly) * cos(2.0 * pi * x / Lx) * sin(pi * y / Ly);
  fout[4] = psi0 * (2.0 * pi / Lx) * sin(2.0 * pi * x / Lx) * cos(pi * y / Ly);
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

  struct gem_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .mgnErrorSpeedFactor = 1.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .bcy = {.lower = {.type = GKYL_FIELD_PEC_WALL}, .upper = {.type = GKYL_FIELD_PEC_WALL}},
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electron/ion equations (Roe fluxes).
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_ten_moment_inp ten_moment_inp = {
    .k0 = ctx.k0,
    .rp_type = WV_TEN_MOMENT_RP_ROE,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_ten_moment = gkyl_wv_ten_moment_inew(&ten_moment_inp);
  struct gkyl_wv_eqn *ion_ten_moment = gkyl_wv_ten_moment_inew(&ten_moment_inp);

  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_ten_moment,
    .init = evalElcInit,
    .ctx = &ctx,
    .limit_fluid = true,

    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  struct gkyl_vlasov_fluid_species ion = {
    .equation = ion_ten_moment,
    .init = evalIonInit,
    .ctx = &ctx,
    .limit_fluid = true,

    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {-0.5 * ctx.Lx, -0.5 * ctx.Ly},
    .upper = {0.5 * ctx.Lx, 0.5 * ctx.Ly},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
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
  gkyl_wv_eqn_release(elc_ten_moment);
  gkyl_wv_eqn_release(ion_ten_moment);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

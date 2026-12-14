// Geospace Environment Modeling (GEM) magnetic reconnection challenge with four DG 5-moment (Euler)
// fluids and the Maxwell field of the Vlasov app (2x): rt_dg_5m_gem_2x with the electrons and the
// ions each split into the plasma that starts above the current sheet and the plasma that starts
// below it. The two populations of a species meet in the exhaust, where they enter from opposite
// sides along the reconnected field; as separate fluids, coupled only through the field, they can
// stream through each other, which one fluid per species cannot represent. It is also the test of
// the implicit fluid-Maxwell source step with more than two species.
//
// The upper (lower) population of a species is the fraction f = 1/2 +- (1/2 - split_floor) tanh^3(y
// / split_width) of the Harris sheet and its background, at their temperature, with split_width = 2
// lambda = 1 d_i and split_floor = 0.05. Each population is in force balance on its own: besides
// the drift of the sheet it carries its diamagnetic drift, u_z = T (df/dy) / (q f B_x). The
// fractions add up to 1 and the two diamagnetic currents cancel, so the density, the pressure and
// the current of each species, and with them the field, are those of rt_dg_5m_gem_2x at t = 0. The
// cube makes df/dy vanish at the null of B_x as B_x^2, so the drift is finite there, where the
// populations are equal.
//
// Figures of merit at t = 25 / Omega_ci (64 x 32 cells, serendipity p1, 4167 steps): the
// reconnected flux int |B_y(x, y = 0)| dx / 2 grows from 0.0200 to 0.127 and the field energy
// falls from 1.511 to 1.28, while the total energy (field plus fluid kinetic and internal energy)
// changes by less than 1e-5 of its value. In the exhaust the lower population moves up through the
// upper one: in the cells where the densities of the two differ by less than 10%, u_y(lower) -
// u_y(upper) reaches 0.34 v_A for the ions and stays below 0.16 v_A for the electrons (cell
// averages). Away from the exhaust the populations stay apart: the upper one is 0.75 (ions) and
// 0.76 (electrons) of the density above the midplane and 0.25 and 0.24 of that below it. The Lua
// input gives the same figures.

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

struct gem_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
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

  double split_width; // Width of the layer in which the upper and lower populations overlap.
  double split_floor; // Fraction of a population far on the other side of the sheet.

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
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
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

  double split_width = 2.0 * lambda; // Width of the layer in which the populations overlap.
  double split_floor = 0.05; // Fraction of a population far on the other side of the sheet.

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
    .gas_gamma = gas_gamma,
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
    .split_width = split_width,
    .split_floor = split_floor,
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

// One of the two populations of a species: the plasma that starts above the sheet (side = 1) or
// below it (side = -1), the fraction f = 1/2 + side (1/2 - split_floor) tanh^3(y / split_width) of
// the Harris sheet and its background, at their temperature. Each population is in force balance
// on its own, T d(n f)/dy = q n f u_z B_x, with the drift of the sheet plus its own diamagnetic
// drift, T (df/dy) / (q f B_x): the fractions add up to 1 and the two extra currents cancel, so the
// density, the pressure and the current of the species are those of the sheet. The cube keeps
// the extra drift finite at the null of B_x, where the two populations are equal.
static void
eval_population_init(
  const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, const struct gem_ctx *app,
  double mass, double charge, double T_frac, double side
)
{
  double y = xn[1];

  double gas_gamma = app->gas_gamma;
  double n0 = app->n0;
  double nb_over_n0 = app->nb_over_n0;
  double B0 = app->B0;
  double lambda = app->lambda;
  double T_tot = app->T_tot;
  double split_width = app->split_width;
  double split_floor = app->split_floor;

  double sech_sq =
    (1.0 / cosh(y / lambda)) * (1.0 / cosh(y / lambda)); // Hyperbolic secant squared.

  double n = n0 * (sech_sq + nb_over_n0); // Total number density of the species.
  double Jz = -(B0 / lambda) * sech_sq; // Total current density (z-direction).

  // Fraction of the species in this population, and its derivative divided by tanh(y / lambda)
  // (the profile of B_x); at the null tanh^2(y / split_width) / tanh(y / lambda) takes its limit
  // y lambda / split_width^2.
  double tanh_split = tanh(y / split_width);
  double sech_sq_split = (1.0 / cosh(y / split_width)) * (1.0 / cosh(y / split_width));
  double frac = 0.5 + side * (0.5 - split_floor) * tanh_split * tanh_split * tanh_split;
  double tanh_ratio = fabs(y) > 1.0e-6 * lambda ? tanh_split * tanh_split / tanh(y / lambda) :
                                                  y * lambda / (split_width * split_width);
  double dfrac_over_tanh =
    side * (0.5 - split_floor) * (3.0 / split_width) * tanh_ratio * sech_sq_split;

  double rho = frac * n * mass; // Mass density.
  // Momentum density (z-direction): the share of the current of the sheet and the diamagnetic
  // current of the fraction.
  double mom_z = (mass / charge) * (frac * Jz * T_frac + n * T_tot * T_frac * dfrac_over_tanh / B0);

  // Set mass density, momentum density and total energy density.
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = mom_z;
  fout[4] = frac * n * T_tot * T_frac / (gas_gamma - 1.0) + 0.5 * mom_z * mom_z / rho;
}

void
evalElcUpperInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gem_ctx *app = ctx;
  eval_population_init(xn, fout, app, app->mass_elc, app->charge_elc, app->Te_frac, 1.0);
}

void
evalElcLowerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gem_ctx *app = ctx;
  eval_population_init(xn, fout, app, app->mass_elc, app->charge_elc, app->Te_frac, -1.0);
}

void
evalIonUpperInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gem_ctx *app = ctx;
  eval_population_init(xn, fout, app, app->mass_ion, app->charge_ion, app->Ti_frac, 1.0);
}

void
evalIonLowerInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gem_ctx *app = ctx;
  eval_population_init(xn, fout, app, app->mass_ion, app->charge_ion, app->Ti_frac, -1.0);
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

  // Electron/ion equations (HLLC fluxes).
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_euler_inp euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_inew(&euler_inp);
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_euler_inew(&euler_inp);

  // The upper and lower populations of each species.
  struct gkyl_vlasov_fluid_species elc_upper = {
    .equation = elc_euler,
    .init = evalElcUpperInit,
    .ctx = &ctx,
    .limit_fluid = true,

    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };
  struct gkyl_vlasov_fluid_species elc_lower = elc_upper;
  elc_lower.init = evalElcLowerInit;

  struct gkyl_vlasov_fluid_species ion_upper = {
    .equation = ion_euler,
    .init = evalIonUpperInit,
    .ctx = &ctx,
    .limit_fluid = true,

    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };
  struct gkyl_vlasov_fluid_species ion_lower = ion_upper;
  ion_lower.init = evalIonLowerInit;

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

    .num_species = 4,
    // Sorted by name, the order in which the Lua wrapper passes them to the app.
    .species =
      {
        {
          .name = "elc_lower",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .fluid = elc_lower,
        },
        {
          .name = "elc_upper",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .fluid = elc_upper,
        },
        {
          .name = "ion_lower",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_ion,
          .mass = ctx.mass_ion,
          .fluid = ion_lower,
        },
        {
          .name = "ion_upper",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_ion,
          .mass = ctx.mass_ion,
          .fluid = ion_upper,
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
  gkyl_wv_eqn_release(ion_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

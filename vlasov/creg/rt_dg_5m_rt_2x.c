// Magneto-Rayleigh-Taylor instability with the DG five-moment two-fluid equations (2x, polynomial
// order 1, the HLLC flux, the characteristic slope limiter and the Maxwell field with the implicit
// fluid-field source step): the setup of B. Srinivasan and A. Hakim, "Role of electron inertia and
// electron/ion finite Larmor radius effects in low-beta, magneto-Rayleigh-Taylor instability"
// (arXiv:1809.04634) on a coarser grid, to t = 10 / Omega_ci. The DG twin of
// moments/creg/rt_5m_rt.c, whose header gives the parameters.
//
// Figures of merit (serendipity p1, 24 x 30 cells, 26667 steps): between t = 5 and 10 / Omega_ci
// the modes 3 and 4 of the interface (the n_i = n_avg contour of the cell averages) grow at 0.19
// and 0.16 Omega_ci, against 0.20 and 0.18 in the twin on 48 x 60 cells (as many values), 0.23 and
// 0.23 in the twin on 192 x 240 cells, and the sharp-interface rates 0.28 and 0.32. The number of
// electrons is conserved to 1.5e-12. The L1 difference of the ion density from the twin on 192 x
// 240 cells, averaged to this grid over the middle half of the box in x, is 8.2e-3 (4.4e-3 for the
// twin on 48 x 60 cells). Lua twin: vlasov/luareg/rt_dg_5m_rt_2x_ser_p1.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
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

#define RT_MAX_MODES 64

struct rt_ctx {
  double pi; // Pi.

  double gas_gamma; // Adiabatic index.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double atwood; // Atwood number.
  double g_hat; // Acceleration (in units of v_A Omega_ci).
  double B0; // Magnetic field at x = 0.
  double beta; // Ion plasma beta at x = 0.
  double Te_over_Ti; // Electron temperature / ion temperature.

  double omega_ci; // Ion cyclotron frequency at x = 0.
  double nl; // Number density of the heavy side (x < x_c).
  double nr; // Number density of the light side (x > x_c).
  double n_avg; // Mean of nl and nr.
  double Ti; // Ion temperature.
  double Te; // Electron temperature.
  double vAi; // Ion Alfven speed at x = 0.
  double di; // Ion inertial length at x = 0.
  double grav; // Acceleration (along +x, from the heavy to the light side).

  double width; // Half width of the tanh profile.
  double pert_rms; // Root-mean-square displacement of the interface.
  int mode_min; // Lowest perturbed mode along y.
  int mode_max; // Highest perturbed mode along y.
  double pert_amp[RT_MAX_MODES]; // Displacement amplitude of each mode.
  double pert_phase[RT_MAX_MODES]; // Phase of each mode.

  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double xc; // Interface position.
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

struct rt_ctx
create_ctx(void)
{
  double pi = M_PI;

  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_ion = 25.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double atwood = 0.17; // Atwood number.
  double g_hat = 0.09; // Acceleration (in units of v_A Omega_ci).
  double B0 = 0.1; // Magnetic field at x = 0.
  double beta = 0.071; // Ion plasma beta at x = 0.
  double Te_over_Ti = 0.1; // Electron temperature / ion temperature.

  double omega_ci = charge_ion * B0 / mass_ion; // Ion cyclotron frequency at x = 0.
  double nl = 1.0; // Number density of the heavy side.
  double nr = nl * (1.0 - atwood) / (1.0 + atwood); // Number density of the light side.
  double n_avg = 0.5 * (nl + nr); // Mean density.
  double Ti = (beta / nl) * B0 * B0 / (2.0 * mu0); // Ion temperature.
  double Te = Te_over_Ti * Ti; // Electron temperature.
  double vAi = B0 / sqrt(mu0 * nl * mass_ion); // Ion Alfven speed at x = 0.
  double di = vAi / omega_ci; // Ion inertial length at x = 0.
  double grav = g_hat * omega_ci * vAi; // Acceleration.

  double width = 0.1 * di; // Half width of the tanh profile.
  double pert_rms = 0.01 * di; // Root-mean-square displacement of the interface.
  int mode_min = 3; // Lowest perturbed mode.
  int mode_max = 32; // Highest perturbed mode.

  int Nx = 24; // Cell count (x-direction).
  int Ny = 30; // Cell count (y-direction).
  double Lx = 3.0 * di; // Domain size (x-direction).
  double Ly = 3.75 * di; // Domain size (y-direction).
  double xc = 0.5 * Lx; // Interface position.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 10.0 / omega_ci; // Final simulation time.
  int num_frames = 20; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct rt_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .atwood = atwood,
    .g_hat = g_hat,
    .B0 = B0,
    .beta = beta,
    .Te_over_Ti = Te_over_Ti,
    .omega_ci = omega_ci,
    .nl = nl,
    .nr = nr,
    .n_avg = n_avg,
    .Ti = Ti,
    .Te = Te,
    .vAi = vAi,
    .di = di,
    .grav = grav,
    .width = width,
    .pert_rms = pert_rms,
    .mode_min = mode_min,
    .mode_max = mode_max,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
    .xc = xc,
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

  // Equal amplitudes and pseudo-random phases (fixed seed) of the perturbed modes.
  int num_modes = mode_max - mode_min + 1;
  pcg64_random_t rng = gkyl_pcg64_init(false);
  for (int m = 0; m < num_modes; ++m) {
    ctx.pert_amp[m] = pert_rms * sqrt(2.0 / num_modes);
    ctx.pert_phase[m] = 2.0 * pi * gkyl_pcg64_rand_double(&rng);
  }

  return ctx;
}

// Interface displacement at y.
static double
displacement(const struct rt_ctx *app, double y)
{
  double d = 0.0;
  for (int m = app->mode_min; m <= app->mode_max; ++m) {
    int i = m - app->mode_min;
    d += app->pert_amp[i] * cos(2.0 * app->pi * m * y / app->Ly + app->pert_phase[i]);
  }
  return d;
}

// Number density of the unperturbed profile and its x derivative.
static double
density(const struct rt_ctx *app, double x, double *dn_dx)
{
  double s = tanh((x - app->xc) / app->width);
  *dn_dx = -app->n_avg * app->atwood * (1.0 - s * s) / app->width;
  return app->n_avg * (1.0 - app->atwood * s);
}

// Magnetic field B_z of the equilibrium: d(B_z^2 / (2 mu0) + n (T_i + T_e)) / dx = n (m_i + m_e) g.
static double
mag_field(const struct rt_ctx *app, double x)
{
  double w = app->width, xc = app->xc;
  // Integral of n from 0 to x.
  double col = app->n_avg * (x - app->atwood * w * (log(cosh((x - xc) / w)) - log(cosh(-xc / w))));
  double dn0, dn;
  double n0 = density(app, 0.0, &dn0), n = density(app, x, &dn);
  double T = app->Ti + app->Te;
  return sqrt(
    app->B0 * app->B0 +
    2.0 * app->mu0 * ((app->mass_ion + app->mass_elc) * app->grav * col - (n - n0) * T)
  );
}

// Fluid state of a species: perturbed density, the equilibrium drift along y (E_x = 0:
// q n u_y B_z = T dn/dx - n m g), pressure n T.
static void
species_init(
  const struct rt_ctx *app, double mass, double charge, double temp, double x, double y,
  double *GKYL_RESTRICT fout
)
{
  double dn0;
  double n0 = density(app, x, &dn0);
  double uy = (temp * dn0 - n0 * mass * app->grav) / (charge * n0 * mag_field(app, x));
  double dn;
  double n = density(app, x - displacement(app, y), &dn);

  double rho = n * mass;
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = rho * uy;
  fout[3] = 0.0;
  fout[4] = n * temp / (app->gas_gamma - 1.0) + 0.5 * rho * uy * uy;
}

void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct rt_ctx *app = ctx;
  species_init(app, app->mass_elc, app->charge_elc, app->Te, xn[0], xn[1], fout);
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct rt_ctx *app = ctx;
  species_init(app, app->mass_ion, app->charge_ion, app->Ti, xn[0], xn[1], fout);
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct rt_ctx *app = ctx;

  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = mag_field(app, xn[0]);
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
evalAppAccel(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct rt_ctx *app = ctx;

  fout[0] = app->grav;
  fout[1] = 0.0;
  fout[2] = 0.0;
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

  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  struct rt_ctx ctx = create_ctx();

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  struct gkyl_wv_euler_inp euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_inew(&euler_inp);
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_euler_inew(&euler_inp);

  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_euler,
    .init = evalElcInit,
    .ctx = &ctx,
    .limit_fluid = true,

    .app_accel = evalAppAccel,
    .app_accel_ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  struct gkyl_vlasov_fluid_species ion = {
    .equation = ion_euler,
    .init = evalIonInit,
    .ctx = &ctx,
    .limit_fluid = true,

    .app_accel = evalAppAccel,
    .app_accel_ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .mgnErrorSpeedFactor = 1.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_FIELD_PEC_WALL}, .upper = {.type = GKYL_FIELD_PEC_WALL}},
  };

  struct gkyl_vm app_inp = {
    .cdim = 2,
    .vdim = 0,
    .lower = {0.0, 0.0},
    .upper = {ctx.Lx, ctx.Ly},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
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

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
  };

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

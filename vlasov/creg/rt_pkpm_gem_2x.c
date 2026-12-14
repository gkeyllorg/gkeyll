// Magnetic reconnection of a Harris sheet with a guide field (the GEM reconnection challenge setup)
// with the PKPM system of equations (2x, normalized parallel velocity w = v_par/xi) and LBO
// collisions.
// Electrons and ions (mass ratio 25, v_te/c = 1/4, Ti/Te = 5, electron beta 1/6 in the in-plane
// field B0, guide field B0, background density 0.2 n0) in a sheet of half-width 0.5 d_i, perturbed
// by the flux function psi0 cos(2 pi x/Lx) cos(pi y/Ly) with psi0 = 0.1 B0 d_i, on a domain 8 pi
// d_i by 4 pi d_i, periodic in x, with conducting walls that reflect the species in y. Position
// maps cluster the cells at the X point (x cells from 0.15 to 1.85 of the uniform size) and at the
// sheet (y cells from 0.3 to 1.7). The divergence of B is cleaned at the speed of light, because
// the projected perturbation is not discretely divergence free. Run to t = 22/Omega_ci.
// Figures of merit (12 x 12 x 8 cells), with the reconnected flux psi = (1/2) int |B_y(x, y = 0)|
// dx and the rate d psi/dt between frames: psi = 0.200 B0 d_i initially and 1.188 at t =
// 22/Omega_ci. The rate is 0.016 to 0.031 B0 vA from 6 to 13/Omega_ci and 0.043 from 13 to
// 15/Omega_ci, rises from 15/Omega_ci on (onset), peaks at 0.129 B0 vA between 18 and 19/Omega_ci
// and is 0.073 between 21 and 22/Omega_ci.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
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

struct gem_ctx {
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
  double nb_over_n0; // Background number density / reference number density.
  double vte_over_c; // Electron thermal velocity sqrt(Te/me) / speed of light.
  double beta_elc; // Electron plasma beta (in-plane field).
  double Te_over_Ti; // Electron temperature / ion temperature.
  double guide; // Guide field / in-plane field.

  // Derived physical quantities (using normalized code units).
  double B0; // Asymptotic in-plane magnetic field strength.
  double Bg; // Guide magnetic field strength.

  double Te; // Electron temperature.
  double Ti; // Ion temperature.
  double vte; // Electron thermal velocity sqrt(Te/me).
  double vti; // Ion thermal velocity sqrt(Ti/mi).

  double omega_ci; // Ion cyclotron frequency (in-plane field).
  double d_i; // Ion inertial length.

  double w0; // Current sheet width.
  double psi0; // Flux function perturbation amplitude.

  double nu_elc; // Electron collision frequency.
  double nu_ion; // Ion collision frequency.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Ny; // Cell count (configuration space: y-direction).
  int Nvx; // Cell count (velocity space: normalized parallel velocity w).
  double Lx; // Domain size (configuration space: x-direction).
  double Ly; // Domain size (configuration space: y-direction).
  double map_amp_x; // Amplitude of the position map clustering the cells at the X point.
  double map_amp_y; // Amplitude of the position map clustering the cells at the current sheet.
  double vx_max_elc; // Domain boundary (electron velocity space: w = v_par/xi).
  double vx_max_ion; // Domain boundary (ion velocity space: w = v_par/xi).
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
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_ion = 25.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.

  double n0 = 1.0; // Reference number density.
  double nb_over_n0 = 0.2; // Background number density / reference number density.
  double vte_over_c = 1.0 / 4.0; // Electron thermal velocity sqrt(Te/me) / speed of light.
  double beta_elc = 1.0 / 6.0; // Electron plasma beta (in-plane field).
  double Te_over_Ti = 0.2; // Electron temperature / ion temperature.
  double guide = 1.0; // Guide field / in-plane field.

  // Derived physical quantities (using normalized code units).
  double light_speed = 1.0 / sqrt(epsilon0 * mu0); // Speed of light.
  double Te =
    mass_elc * (vte_over_c * light_speed) * (vte_over_c * light_speed); // Electron temperature.
  double Ti = Te / Te_over_Ti; // Ion temperature.
  double vte = sqrt(Te / mass_elc); // Electron thermal velocity.
  double vti = sqrt(Ti / mass_ion); // Ion thermal velocity.
  double B0 = sqrt(2.0 * mu0 * n0 * Te / beta_elc); // Asymptotic in-plane magnetic field strength.
  double Bg = guide * B0; // Guide magnetic field strength.

  double omega_ci = charge_ion * B0 / mass_ion; // Ion cyclotron frequency (in-plane field).
  double omega_pi =
    sqrt(n0 * charge_ion * charge_ion / (epsilon0 * mass_ion)); // Ion plasma frequency.
  double d_i = light_speed / omega_pi; // Ion inertial length.

  double w0 = 0.5 * d_i; // Current sheet width.
  double psi0 = 0.1 * B0 * d_i; // Flux function perturbation amplitude.

  double nu_elc = 0.01 * omega_ci; // Electron collision frequency.
  double nu_ion = 0.01 * omega_ci / sqrt(mass_ion); // Ion collision frequency.

  // Simulation parameters.
  int Nx = 12; // Cell count (configuration space: x-direction).
  int Ny = 12; // Cell count (configuration space: y-direction).
  int Nvx = 8; // Cell count (velocity space: normalized parallel velocity w).
  double Lx = 8.0 * pi * d_i; // Domain size (configuration space: x-direction).
  double Ly = 4.0 * pi * d_i; // Domain size (configuration space: y-direction).
  double map_amp_x = 0.85; // Amplitude of the position map clustering the cells at the X point.
  double map_amp_y =
    0.7; // Amplitude of the position map clustering the cells at the current sheet.
  double vx_max_elc = 6.0; // Domain boundary (electron velocity space: w = v_par/xi).
  double vx_max_ion = 6.0; // Domain boundary (ion velocity space: w = v_par/xi).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 22.0 / omega_ci; // Final simulation time.
  int num_frames = 22; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct gem_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .n0 = n0,
    .nb_over_n0 = nb_over_n0,
    .vte_over_c = vte_over_c,
    .beta_elc = beta_elc,
    .Te_over_Ti = Te_over_Ti,
    .guide = guide,
    .B0 = B0,
    .Bg = Bg,
    .Te = Te,
    .Ti = Ti,
    .vte = vte,
    .vti = vti,
    .omega_ci = omega_ci,
    .d_i = d_i,
    .w0 = w0,
    .psi0 = psi0,
    .nu_elc = nu_elc,
    .nu_ion = nu_ion,
    .Nx = Nx,
    .Ny = Ny,
    .Nvx = Nvx,
    .Lx = Lx,
    .Ly = Ly,
    .map_amp_x = map_amp_x,
    .map_amp_y = map_amp_y,
    .vx_max_elc = vx_max_elc,
    .vx_max_ion = vx_max_ion,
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

static inline double
sech2(double x)
{
  return 1.0 / (cosh(x) * cosh(x));
}

// Harris sheet with image sheets at y = -/+ Ly (periodicity of the in-plane field), the
// number density of pressure balance with uniform temperatures, and the out-of-plane
// current of the sheet and of the flux perturbation psi0 cos(2 pi x/Lx) cos(pi y/Ly).
static double
harris_bx(const struct gem_ctx *app, double y)
{
  double B0 = app->B0, w0 = app->w0, Ly = app->Ly;
  return -B0 * (tanh(y / w0) - tanh((y + Ly) / w0) - tanh((y - Ly) / w0));
}

static double
harris_n(const struct gem_ctx *app, double y)
{
  double B0 = app->B0, mu0 = app->mu0, n0 = app->n0, nb_over_n0 = app->nb_over_n0;
  double T = app->Te + app->Ti;
  double bx = harris_bx(app, y);
  return 0.5 * (B0 * B0 - bx * bx) / (mu0 * T) + nb_over_n0 * n0;
}

static double
total_jz(const struct gem_ctx *app, double x, double y)
{
  double pi = app->pi, B0 = app->B0, w0 = app->w0, mu0 = app->mu0, psi0 = app->psi0;
  double Lx = app->Lx, Ly = app->Ly;
  double kx = 2.0 * pi / Lx, ky = pi / Ly;
  return (B0 / (w0 * mu0)) * (sech2(y / w0) - sech2((y + Ly) / w0) - sech2((y - Ly) / w0)) -
         (psi0 / mu0) * (kx * kx + ky * ky) * cos(kx * x) * cos(ky * y);
}

void
evalElcDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double w = xn[2]; // Normalized parallel velocity w = v_par/xi.

  // Normalized isotropic Maxwellian: F = exp(-w^2/2)/sqrt(2 pi) (M0 = 1, M2 = 1) and
  // G = (T_perp/T) F = F, independent of position; the density, flow and temperature
  // enter through the fluid state.
  double F = exp(-0.5 * w * w) / sqrt(2.0 * M_PI);

  // Set normalized electron distribution functions.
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
evalElcFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gem_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double mass_elc = app->mass_elc;
  double charge_elc = app->charge_elc;
  double vte = app->vte;
  double Te_frac = app->Te / (app->Te + app->Ti); // Electron share of the current.

  double n = harris_n(app, y); // Electron number density.
  double Jz = total_jz(app, x, y); // Out-of-plane current density.

  double mom_x = 0.0; // Electron total momentum density (x-direction).
  double mom_y = 0.0; // Electron total momentum density (y-direction).
  double mom_z =
    mass_elc * Jz * Te_frac / charge_elc; // Electron total momentum density (z-direction).

  double rho = mass_elc * n; // Electron mass density.
  double vtsq = vte * vte; // Electron T/m.
  double E = 0.5 * (mom_x * mom_x + mom_y * mom_y + mom_z * mom_z) / rho +
             1.5 * rho * vtsq; // Electron total energy density.

  // Set Electron fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = mom_x;
  fout[2] = mom_y;
  fout[3] = mom_z;
  fout[4] = E;
}

void
evalIonDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double w = xn[2]; // Normalized parallel velocity w = v_par/xi.

  // Normalized isotropic Maxwellian: F = exp(-w^2/2)/sqrt(2 pi) (M0 = 1, M2 = 1) and
  // G = (T_perp/T) F = F, independent of position; the density, flow and temperature
  // enter through the fluid state.
  double F = exp(-0.5 * w * w) / sqrt(2.0 * M_PI);

  // Set normalized ion distribution functions.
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
  struct gem_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double mass_ion = app->mass_ion;
  double charge_ion = app->charge_ion;
  double vti = app->vti;
  double Ti_frac = app->Ti / (app->Te + app->Ti); // Ion share of the current.

  double n = harris_n(app, y); // Ion number density.
  double Jz = total_jz(app, x, y); // Out-of-plane current density.

  double mom_x = 0.0; // Ion total momentum density (x-direction).
  double mom_y = 0.0; // Ion total momentum density (y-direction).
  double mom_z = mass_ion * Jz * Ti_frac / charge_ion; // Ion total momentum density (z-direction).

  double rho = mass_ion * n; // Ion mass density.
  double vtsq = vti * vti; // Ion T/m.
  double E = 0.5 * (mom_x * mom_x + mom_y * mom_y + mom_z * mom_z) / rho +
             1.5 * rho * vtsq; // Ion total energy density.

  // Set Ion fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = mom_x;
  fout[2] = mom_y;
  fout[3] = mom_z;
  fout[4] = E;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gem_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double pi = app->pi;
  double psi0 = app->psi0;
  double Lx = app->Lx;
  double Ly = app->Ly;
  double kx = 2.0 * pi / Lx, ky = pi / Ly;

  double Bx = harris_bx(app, y) +
              psi0 * ky * cos(kx * x) * sin(ky * y); // Total magnetic field (x-direction).
  double By = -psi0 * kx * sin(kx * x) * cos(ky * y); // Total magnetic field (y-direction).
  double Bz = app->Bg; // Total magnetic field (z-direction).

  // Set electric field.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  // Set magnetic field.
  fout[3] = Bx;
  fout[4] = By;
  fout[5] = Bz;
  // Set correction potentials.
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
evalElcNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gem_ctx *app = ctx;

  double nu_elc = app->nu_elc;

  // Set electron collision frequency.
  fout[0] = nu_elc;
}

void
evalIonNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gem_ctx *app = ctx;

  double nu_ion = app->nu_ion;

  // Set ion collision frequency.
  fout[0] = nu_ion;
}

// Position map clustering the cells at the X point: x(eta) = eta - a (Lx/2 pi) sin(2 pi eta/Lx),
// which fixes the end points and has the Jacobian dx/deta = 1 - a cos(2 pi eta/Lx), 1 - a at the
// X point and 1 + a at the periodic boundary.
void
mapc2p_pos_x(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct gem_ctx *app = ctx;
  double Lx = app->Lx, a = app->map_amp_x, pi = app->pi;
  double eta = xc[0];

  xp[0] = eta - a * (Lx / (2.0 * pi)) * sin(2.0 * pi * eta / Lx);
}

// Position map clustering the cells at the current sheet: y(eta) = eta - a (Ly/2 pi) sin(2 pi
// eta/Ly), with the Jacobian 1 - a at the sheet and 1 + a at the walls.
void
mapc2p_pos_y(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct gem_ctx *app = ctx;
  double Ly = app->Ly, a = app->map_amp_y, pi = app->pi;
  double eta = xc[0];

  xp[0] = eta - a * (Ly / (2.0 * pi)) * sin(2.0 * pi * eta / Ly);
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
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons.
  struct gkyl_vlasov_kinetic_species elc_kinetic = {
    .lower = {-ctx.vx_max_elc},
    .upper = {ctx.vx_max_elc},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalElcDistInit, .ctx_func = &ctx},

    .collisions = {.collision_id = GKYL_LBO_COLLISIONS, .self_nu = evalElcNu, .self_nu_ctx = &ctx},

    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  struct gkyl_vlasov_fluid_species elc_fluid = {
    .init = evalElcFluidInit,
    .ctx = &ctx,

    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  // Ions.
  struct gkyl_vlasov_kinetic_species ion_kinetic = {
    .lower = {-ctx.vx_max_ion},
    .upper = {ctx.vx_max_ion},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalIonDistInit, .ctx_func = &ctx},

    .collisions = {.collision_id = GKYL_LBO_COLLISIONS, .self_nu = evalIonNu, .self_nu_ctx = &ctx},

    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  struct gkyl_vlasov_fluid_species ion_fluid = {
    .init = evalIonFluidInit,
    .ctx = &ctx,

    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 1.0, // Divergence of B cleaned at the speed of light.

    .init = evalFieldInit,
    .ctx = &ctx,

    .bcy = {.lower = {.type = GKYL_FIELD_PEC_WALL}, .upper = {.type = GKYL_FIELD_PEC_WALL}},
  };

  // PKPM app.
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 1,
    .lower = {-0.5 * ctx.Lx, -0.5 * ctx.Ly},
    .upper = {0.5 * ctx.Lx, 0.5 * ctx.Ly},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .mapc2p_pos[0] = {.mapc2p_pos_func = mapc2p_pos_x, .mapc2p_pos_ctx = &ctx},
        .mapc2p_pos[1] = {.mapc2p_pos_func = mapc2p_pos_y, .mapc2p_pos_ctx = &ctx},
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .num_species = 2,
    .species =
      {{
         .name = "elc",
         .charge = ctx.charge_elc,
         .mass = ctx.mass_elc,
         .type = GKYL_SPECIES_PKPM,
         .kinetic = elc_kinetic,
         .fluid = elc_fluid,
       },
       {
         .name = "ion",
         .charge = ctx.charge_ion,
         .mass = ctx.mass_ion,
         .type = GKYL_SPECIES_PKPM,
         .kinetic = ion_kinetic,
         .fluid = ion_fluid,
       }},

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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

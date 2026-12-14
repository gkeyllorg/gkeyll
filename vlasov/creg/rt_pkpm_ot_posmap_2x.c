// Orszag-Tang vortex on a mesh that is nonuniform in x and y with the PKPM system of equations (2x,
// normalized parallel velocity w = v_par/xi) and LBO collisions: rt_pkpm_ot_2x with position maps.
// Electrons and ions (mass ratio 25, v_Ae/c = 0.5, beta 0.08 and equal temperatures) at uniform
// density in a guide field B0 along z, with the in-plane field 0.2 B0 (-sin(2 pi y/L), sin(4 pi
// x/L)) and flow 0.2 vA (-sin(2 pi y/L), sin(2 pi x/L)), the current carried by the electrons, on a
// doubly periodic box of side L = 20.48 d_i. Both species have fourth-order momentum hyperdiffusion
// (D = 1e-4). The position maps cluster the cells at x = 0 and y = 0 (cells from 0.5 to 1.5 of the
// uniform size in both directions), periodically. Run to t = 25/Omega_ci, through the formation of
// the first current sheets.
// Figures of merit (16 x 16 x 8 cells), from the cell averages of the current J = sum_s (q_s/m_s)
// (rho u)_s in units of n0 e c, with lengths in d_e, the uniform mesh of rt_pkpm_ot_2x in
// parentheses: int |J|^2 dA is 0.929 (0.945) initially, 1.764 (1.882) at t = 20/Omega_ci and 1.873
// (2.058) at 25/Omega_ci. The largest |J_z| rises from 0.0180 (0.0170) to a first maximum of 0.0385
// (0.0373) at 21/Omega_ci, in the sheets at x = L/2, y = 0, and is 0.0359 (0.0348) at 25/Omega_ci.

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

struct ot_ctx {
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
  double vAe; // Electron Alfven velocity.
  double beta; // Plasma beta.

  // Derived physical quantities (using normalized code units).
  double B0; // Reference magnetic field strength.
  double vAi; // Ion Alfven velocity.

  double vte; // Electron thermal velocity.
  double vti; // Ion thermal velocity.

  double omega_ci; // Ion cyclotron frequency.
  double d_i; // Ion inertial length.

  double delta_B0; // Reference magnetic field strength perturbation.
  double delta_u0; // Reference fluid velocity perturbation.

  double nu_elc; // Electron collision frequency.
  double nu_ion; // Ion collision frequency.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Ny; // Cell count (configuration space: y-direction).
  int Nvx; // Cell count (velocity space: normalized parallel velocity w).
  double Lx; // Domain size (configuration space: x-direction).
  double Ly; // Domain size (configuration space: y-direction).
  double map_amp_x; // Amplitude of the position map (x-direction).
  double map_amp_y; // Amplitude of the position map (y-direction).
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

struct ot_ctx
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
  double vAe = 0.5; // Electron Alfven velocity.
  double beta = 0.08; // Plasma beta.

  // Derived physical quantities (using normalized code units).
  double B0 = vAe * sqrt(mu0 * n0 * mass_elc); // Reference magnetic field strength.
  double vAi = vAe / sqrt(mass_ion); // Ion Alfven velocity.

  double vte = vAe * sqrt(beta / 2.0); // Electron thermal velocity.
  double vti = vte / sqrt(mass_ion); // Ion thermal velocity.

  double omega_ci = charge_ion * B0 / mass_ion; // Ion cyclotron frequency.
  double d_i = vAi / omega_ci; // Ion inertial length.

  double delta_B0 = 0.2 * B0; // Reference magnetic field strength perturbation.
  double delta_u0 = 0.2 * vAi; // Reference fluid velocity perturbation.

  double nu_elc = 0.01 * omega_ci; // Electron collision frequency.
  double nu_ion = 0.01 * omega_ci / sqrt(mass_ion); // Ion collision frequency.

  // Simulation parameters.
  int Nx = 16; // Cell count (configuration space: x-direction).
  int Ny = 16; // Cell count (configuration space: y-direction).
  int Nvx = 8; // Cell count (velocity space: normalized parallel velocity w).
  double Lx = 20.48 * d_i; // Domain size (configuration space: x-direction).
  double Ly = 20.48 * d_i; // Domain size (configuration space: y-direction).
  double map_amp_x = 0.5; // Amplitude of the position map (x-direction).
  double map_amp_y = 0.5; // Amplitude of the position map (y-direction).
  double vx_max_elc = 6.0; // Domain boundary (electron velocity space: w = v_par/xi).
  double vx_max_ion = 6.0; // Domain boundary (ion velocity space: w = v_par/xi).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 25.0 / omega_ci; // Final simulation time.
  int num_frames = 25; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct ot_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .n0 = n0,
    .vAe = vAe,
    .beta = beta,
    .B0 = B0,
    .vAi = vAi,
    .vte = vte,
    .vti = vti,
    .omega_ci = omega_ci,
    .d_i = d_i,
    .delta_B0 = delta_B0,
    .delta_u0 = delta_u0,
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
  struct ot_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double pi = app->pi;
  double mu0 = app->mu0;
  double mass_elc = app->mass_elc;
  double charge_ion = app->charge_ion;
  double n0 = app->n0;
  double vte = app->vte;

  double delta_B0 = app->delta_B0;
  double delta_u0 = app->delta_u0;

  double Lx = app->Lx;
  double Ly = app->Ly;

  double Jz = (delta_B0 * (4.0 * pi / Lx) * cos(4.0 * pi * x / Lx) +
               delta_B0 * (2.0 * pi / Ly) * cos(2.0 * pi * y / Ly)) /
              mu0;

  double vx_drift = -delta_u0 * sin(2.0 * pi * y / Ly); // Electron drift velocity (x-direction).
  double vy_drift = delta_u0 * sin(2.0 * pi * x / Lx); // Electron drift velocity (y-direction).
  double vz_drift = -Jz / charge_ion; // Electron drift velocity (z-direction).

  double mom_x = mass_elc * n0 * vx_drift; // Electron total momentum density (x-direction).
  double mom_y = mass_elc * n0 * vy_drift; // Electron total momentum density (y-direction).
  double mom_z = mass_elc * n0 * vz_drift; // Electron total momentum density (z-direction).

  double rho = mass_elc * n0; // Electron mass density.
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
  struct ot_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double pi = app->pi;
  double mass_ion = app->mass_ion;
  double n0 = app->n0;
  double vti = app->vti;

  double delta_u0 = app->delta_u0;

  double Lx = app->Lx;
  double Ly = app->Ly;

  double vx_drift = -delta_u0 * sin(2.0 * pi * y / Ly); // Ion drift velocity (x-direction).
  double vy_drift = delta_u0 * sin(2.0 * pi * x / Lx); // Ion drift velocity (y-direction).
  double vz_drift = 0.0; // Ion drift velocity (z-direction).

  double mom_x = mass_ion * n0 * vx_drift; // Ion total momentum density (x-direction).
  double mom_y = mass_ion * n0 * vy_drift; // Ion total momentum density (y-direction).
  double mom_z = mass_ion * n0 * vz_drift; // Ion total momentum density (z-direction).

  double rho = mass_ion * n0; // Ion mass density.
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
  struct ot_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double pi = app->pi;
  double mu0 = app->mu0;
  double mass_elc = app->mass_elc;
  double charge_ion = app->charge_ion;

  double B0 = app->B0;
  double delta_B0 = app->delta_B0;
  double delta_u0 = app->delta_u0;

  double Lx = app->Lx;
  double Ly = app->Ly;

  double Jz = (delta_B0 * (4.0 * pi / Lx) * cos(4.0 * pi * x / Lx) +
               delta_B0 * (2.0 * pi / Ly) * cos(2.0 * pi * y / Ly)) /
              mu0;

  double Bx = -delta_B0 * sin(2.0 * pi * y / Ly); // Total magnetic field (x-direction).
  double By = delta_B0 * sin(4.0 * pi * x / Lx); // Total magnetic field (y-direction).
  double Bz = B0; // Total magnetic field (z-direction).

  double vx_drift = -delta_u0 * sin(2.0 * pi * y / Ly); // Electron drift velocity (x-direction).
  double vy_drift = delta_u0 * sin(2.0 * pi * x / Lx); // Electron drift velocity (y-direction).
  double vz_drift = -Jz / charge_ion; // Electron drift velocity (z-direction).

  double Ex = -((vy_drift * Bz) - (vz_drift * By)); // Total electric field (x-direction).
  double Ey = -((vz_drift * Bx) - (vx_drift * Bz)); // Total electric field (y-direction).
  double Ez = -((vx_drift * By) - (vy_drift * Bx)); // Total electric field (z-direction).

  // Set electric field.
  fout[0] = Ex;
  fout[1] = Ey;
  fout[2] = Ez;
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
  struct ot_ctx *app = ctx;

  double nu_elc = app->nu_elc;

  // Set electron collision frequency.
  fout[0] = nu_elc;
}

void
evalIonNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ot_ctx *app = ctx;

  double nu_ion = app->nu_ion;

  // Set ion collision frequency.
  fout[0] = nu_ion;
}

// Position maps x(eta) = eta - a (L/2 pi) sin(2 pi eta/L) clustering the cells at x = 0 and
// y = 0: periodic with the domain, with the Jacobian dx/deta = 1 - a cos(2 pi eta/L), 1 - a at the
// periodic boundary and 1 + a at the center of the domain.
void
mapc2p_pos_x(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct ot_ctx *app = ctx;
  double Lx = app->Lx, a = app->map_amp_x, pi = app->pi;
  double eta = xc[0];

  xp[0] = eta - a * (Lx / (2.0 * pi)) * sin(2.0 * pi * eta / Lx);
}

void
mapc2p_pos_y(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct ot_ctx *app = ctx;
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

  struct ot_ctx ctx = create_ctx(); // Context for initialization functions.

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
  };

  struct gkyl_vlasov_fluid_species elc_fluid = {
    .init = evalElcFluidInit,
    .ctx = &ctx,

    .diffusion = {.D = 1.0e-4, .order = 4},
  };

  // Ions.
  struct gkyl_vlasov_kinetic_species ion_kinetic = {
    .lower = {-ctx.vx_max_ion},
    .upper = {ctx.vx_max_ion},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalIonDistInit, .ctx_func = &ctx},

    .collisions = {.collision_id = GKYL_LBO_COLLISIONS, .self_nu = evalIonNu, .self_nu_ctx = &ctx},
  };

  struct gkyl_vlasov_fluid_species ion_fluid = {
    .init = evalIonFluidInit,
    .ctx = &ctx,

    .diffusion = {.D = 1.0e-4, .order = 4},
  };

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // PKPM app.
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 1,
    .lower = {0.0, 0.0},
    .upper = {ctx.Lx, ctx.Ly},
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
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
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

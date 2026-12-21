// Asymmetric magnetic reconnection of the Burch et al. event with the DG five-moment equations (2x,
// polynomial order 1, two Euler fluids and the Maxwell field with the implicit fluid-field source
// step), the initial conditions of Section 3 of J. M. TenBarge, J. Ng, J. Juno, L. Wang, A. M.
// Hakim and A. Bhattacharjee (2019), "An Extended MHD Study of the 16 October 2015 MMS Diffusion
// Region Crossing", Journal of Geophysical Research: Space Physics 124 (11): 8474-8487. The DG twin
// of moments/creg/rt_5m_burch.c.
//
// Figures of merit (serendipity p1, 32 x 64 cells, 3256 steps, t = 250): the field energy falls
// from 0.26747 to 0.26604 (0.26738 to 0.26615 in the twin, 64 x 128 cells); the numbers of both
// species are conserved to 1e-12. The L1 differences from the twin, averaged to this grid, are
// 1.1e-2 in the electron density, 4e-3 in the ion density and 7e-3 in B.
// Lua twin: vlasov/luareg/rt_dg_5m_burch_2x_ser_p1.lua.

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

struct burch_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_ion; // Proton mass.
  double charge_ion; // Proton charge.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double vAe; // Electron Alfven velocity.
  double n0; // Reference number density.
  double beta2; // Magnetosheath plasma beta.
  double Ti1_over_Ti2; // Magnetospheric ion temperature / magnetosheath ion temperature.
  double Te1_over_Te2; // Magnetospheric electron temperature / magnetosheath ion temperature.

  // Derived physical quantities (using normalized code units).
  double light_speed; // Speed of light.
  double B0; // Reference magnetic field strength.
  double omega_pi; // Ion plasma frequency.
  double di; // Ion skin depth.
  double omega0; // Reference frequency.
  double psi0; // Reference magnetic scalar potential.
  double guide1; // Magnetospheric guide field strength.
  double guide2; // Magnetosheath guide field strength.
  double b1; // Magnetospheric magnetic field strength.
  double b2; // Magnetosheath magnetic field strength.
  double n1; // Magnetospheric number density.
  double n2; // Magnetosheath number density.
  double Ti2; // Magnetosheath ion temperature.

  double Te1; // Magnetospheric electron temperature.
  double Ti1; // Magnetospheric ion temperature.

  double Te2; // Magnetosheath electron temperature (so that the system is in force balance).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction);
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

struct burch_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_ion = 1.0; // Proton mass.
  double charge_ion = 1.0; // Proton charge.
  double mass_elc = mass_ion / 100.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double vAe = 0.2; // Electron Alfven velocity.
  double n0 = 1.0; // Reference number density.
  double beta2 = 2.748; // Magnetosheath plasma beta.
  double Ti1_over_Ti2 =
    7.73 / 1.374; // Magnetospheric ion temperature / magnetosheath ion temperature.
  double Te1_over_Te2 =
    1.288 / 1.374; // Magnetospheric electron temperature / magnetosheath ion temperature.

  // Derived physical quantities (using normalized code units).
  double light_speed = 1.0 / sqrt(mu0 * epsilon0); // Speed of light.
  double B0 = vAe * sqrt(n0 * mass_elc); // Reference magnetic field strength.
  double omega_pi =
    sqrt(n0 * charge_ion * charge_ion / (epsilon0 * mass_ion)); // Ion plasma frequency.
  double di = light_speed / omega_pi; // Ion skin depth.
  double omega0 = 1.0 * di; // Reference frequency.
  double psi0 = 0.1 * B0 * di; // Reference magnetic scalar potential.
  double guide1 = 0.099 * B0; // Magnetospheric guide field strength.
  double guide2 = guide1; // Magnetosheath guide field strength.
  double b1 = 1.696 * B0; // Magnetospheric magnetic field strength.
  double b2 = 1.00 * B0; // Magnetosheath magnetic field strength.
  double n1 = 0.062 * n0; // Magnetospheric number density.
  double n2 = 1.0 * n0; // Magnetosheath number density.
  double Ti2 = beta2 * (b2 * b2) / (2.0 * n2 * mu0); // Magnetosheath ion temperature.

  double Te1 = Ti2 * Te1_over_Te2; // Magnetospheric electron temperature.
  double Ti1 = Ti2 * Ti1_over_Ti2; // Magnetospheric ion temperature.

  double Te2 = (0.5 * (b1 * b1 - b2 * b2) + 0.5 * (guide1 * guide1 - guide2 * guide2) +
                n1 * (Ti1 + Te1) - n2 * Ti2) /
               n2; // Magnetosheath electron temperature (so that the system is in force balance).

  // Simulation parameters.
  int Nx = 32; // Cell count (x-direction).
  int Ny = 64; // Cell count (y-direction).
  double Lx = 40.96 * di; // Domain size (x-direction).
  double Ly = 20.48 * di; // Domain size (y-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 250.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct burch_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .vAe = vAe,
    .n0 = n0,
    .beta2 = beta2,
    .Ti1_over_Ti2 = Ti1_over_Ti2,
    .Te1_over_Te2 = Te1_over_Te2,
    .light_speed = light_speed,
    .B0 = B0,
    .omega_pi = omega_pi,
    .di = di,
    .omega0 = omega0,
    .psi0 = psi0,
    .guide1 = guide1,
    .guide2 = guide2,
    .b1 = b1,
    .b2 = b2,
    .n1 = n1,
    .n2 = n2,
    .Ti2 = Ti2,
    .Te1 = Te1,
    .Ti1 = Ti1,
    .Te2 = Te2,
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
  double x = xn[0], y = xn[1];
  struct burch_ctx *app = ctx;

  double pi = app->pi;

  double gas_gamma = app->gas_gamma;
  double mass_elc = app->mass_elc;
  double charge_elc = app->charge_elc;

  double omega0 = app->omega0;
  double psi0 = app->psi0;
  double guide1 = app->guide1;
  double guide2 = app->guide2;
  double b1 = app->b1;
  double b2 = app->b2;
  double n1 = app->n1;
  double Ti2 = app->Ti2;

  double Te1 = app->Te1;
  double Ti1 = app->Ti1;

  double Te2 = app->Te2;

  double Lx = app->Lx;
  double Ly = app->Ly;

  double b1x = 0.5 * (b2 + b1) *
                 (tanh((y - Ly * 0.25) / omega0) - tanh((y - Ly * 0.75) / omega0) +
                  tanh((y - Ly * 1.25) / omega0) - tanh((y + Ly * 0.25) / omega0) + 1.0) +
               0.5 * (b2 - b1); // Magnetospheric magnetic field (x-direction).
  double b1y = 0.0; // Magnetospheric magnetic field (y-direction).
  double b1z = 0.5 * (guide2 - guide1) *
                 (tanh((y - Ly * 0.25) / omega0) - tanh((y - Ly * 0.75) / omega0) +
                  tanh((y - Ly * 1.25) / omega0) - tanh((y + Ly * 0.25) / omega0) + 1.0) +
               0.5 * (guide2 + guide1); // Magnetospheric magnetic field (z-direction).

  double Ti_tot = 0.5 * (Ti2 - Ti1) *
                    (tanh((y - Ly * 0.25) / omega0) - tanh((y - Ly * 0.75) / omega0) +
                     tanh((y - Ly * 1.25) / omega0) - tanh((y + Ly * 0.25) / omega0) + 1.0) +
                  0.5 * (Ti2 + Ti1); // Total ion temperature.
  double Te_tot = 0.5 * (Te2 - Te1) *
                    (tanh((y - Ly * 0.25) / omega0) - tanh((y - Ly * 0.75) / omega0) +
                     tanh((y - Ly * 1.25) / omega0) - tanh((y + Ly * 0.25) / omega0) + 1.0) +
                  0.5 * (Te2 + Te1); // Total electron temperature.
  double n =
    (0.5 * (b1 * b1 - b1x * b1x) + 0.5 * (guide1 * guide1 - b1z * b1z) + n1 * (Ti1 + Te1)) /
    (Ti_tot + Te_tot); // Total number density.

  double Bx = b1x - psi0 * 4.0 * pi / Ly * sin(2.0 * pi * x / Lx) *
                      sin(4.0 * pi * y / Ly); // Total magnetic field (x-direction).
  double By = b1y + psi0 * 2.0 * pi / Lx * cos(2.0 * pi * x / Lx) *
                      (1.0 - cos(4.0 * pi * y / Ly)); // Total magnetic field (y-direction).
  double Bz = b1z; // Total magnetic field (z-direction).

  double Te_frac = Te_tot / (Te_tot + Ti_tot); // Fraction of total temperature from electrons.
  double Ti_frac = Ti_tot / (Te_tot + Ti_tot); // Fraction of total temperature from ions;

  double Jx = 0.5 * (guide2 - guide1) / omega0 *
              ((1.0 / cosh((y - Ly * 0.25) / omega0)) * (1.0 / cosh((y - Ly * 0.25) / omega0)) -
               (1.0 / cosh((y - Ly * 0.75) / omega0)) * (1.0 / cosh((y - Ly * 0.75) / omega0)) +
               (1.0 / cosh((y - Ly * 1.25) / omega0)) * (1.0 / cosh((y - Ly * 1.25) / omega0)) -
               (1.0 / cosh((y + Ly * 0.25) / omega0)) * (1.0 / cosh((y + Ly * 0.25) / omega0))
              ); // Total current density (x-direction).
  double Jy = 0.0; // Total current density (y-direction).
  double Jz = -0.5 * (b2 + b1) / omega0 *
                ((1.0 / cosh((y - Ly * 0.25) / omega0)) * (1.0 / cosh((y - Ly * 0.25) / omega0)) -
                 (1.0 / cosh((y - Ly * 0.75) / omega0)) * (1.0 / cosh((y - Ly * 0.75) / omega0)) +
                 (1.0 / cosh((y - Ly * 1.25) / omega0)) * (1.0 / cosh((y - Ly * 1.25) / omega0)) -
                 (1.0 / cosh((y + Ly * 0.25) / omega0)) * (1.0 / cosh((y + Ly * 0.25) / omega0))) -
              psi0 * sin(2.0 * pi * x / Lx) *
                ((2.0 * pi / Lx) * (2.0 * pi / Lx) * (1.0 - cos(4.0 * pi * y / Ly)) +
                 (4.0 * pi / Ly) * (4.0 * pi / Ly) * cos(4.0 * pi * y / Ly)
                ); // Total current density (z-direction).

  double Jxe = Jx * Te_frac; // Electron current density (x-direction).
  double Jye = Jy * Te_frac; // Electron current density (y-direction).
  double Jze = Jz * Te_frac; // Electron current density (z-direction).

  double rhoe = mass_elc * n; // Electron mass density.
  double mome_x = (mass_elc / charge_elc) * Jxe; // Electron momentum density (x-direction).
  double mome_y = (mass_elc / charge_elc) * Jye; // Electron momentum density (y-direction).
  double mome_z = (mass_elc / charge_elc) * Jze; // Electron momentum density (z-direction).
  double Ee_tot = n * Te_tot / (gas_gamma - 1.0) +
                  0.5 * ((mome_x * mome_x) + (mome_y * mome_y) + (mome_z * mome_z)) /
                    rhoe; // Electron total energy density.

  // Set electron mass density.
  fout[0] = rhoe;
  // Set electron momentum density.
  fout[1] = mome_x;
  fout[2] = mome_y;
  fout[3] = mome_z;
  // Set electron total energy density.
  fout[4] = Ee_tot;
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct burch_ctx *app = ctx;

  double pi = app->pi;

  double gas_gamma = app->gas_gamma;
  double mass_ion = app->mass_ion;
  double charge_ion = app->charge_ion;

  double omega0 = app->omega0;
  double psi0 = app->psi0;
  double guide1 = app->guide1;
  double guide2 = app->guide2;
  double b1 = app->b1;
  double b2 = app->b2;
  double n1 = app->n1;
  double Ti2 = app->Ti2;

  double Te1 = app->Te1;
  double Ti1 = app->Ti1;

  double Te2 = app->Te2;

  double Lx = app->Lx;
  double Ly = app->Ly;

  double b1x = 0.5 * (b2 + b1) *
                 (tanh((y - Ly * 0.25) / omega0) - tanh((y - Ly * 0.75) / omega0) +
                  tanh((y - Ly * 1.25) / omega0) - tanh((y + Ly * 0.25) / omega0) + 1.0) +
               0.5 * (b2 - b1); // Magnetospheric magnetic field (x-direction).
  double b1y = 0.0; // Magnetospheric magnetic field (y-direction).
  double b1z = 0.5 * (guide2 - guide1) *
                 (tanh((y - Ly * 0.25) / omega0) - tanh((y - Ly * 0.75) / omega0) +
                  tanh((y - Ly * 1.25) / omega0) - tanh((y + Ly * 0.25) / omega0) + 1.0) +
               0.5 * (guide2 + guide1); // Magnetospheric magnetic field (z-direction).

  double Ti_tot = 0.5 * (Ti2 - Ti1) *
                    (tanh((y - Ly * 0.25) / omega0) - tanh((y - Ly * 0.75) / omega0) +
                     tanh((y - Ly * 1.25) / omega0) - tanh((y + Ly * 0.25) / omega0) + 1.0) +
                  0.5 * (Ti2 + Ti1); // Total ion temperature.
  double Te_tot = 0.5 * (Te2 - Te1) *
                    (tanh((y - Ly * 0.25) / omega0) - tanh((y - Ly * 0.75) / omega0) +
                     tanh((y - Ly * 1.25) / omega0) - tanh((y + Ly * 0.25) / omega0) + 1.0) +
                  0.5 * (Te2 + Te1); // Total electron temperature.
  double n =
    (0.5 * (b1 * b1 - b1x * b1x) + 0.5 * (guide1 * guide1 - b1z * b1z) + n1 * (Ti1 + Te1)) /
    (Ti_tot + Te_tot); // Total number density.

  double Bx = b1x - psi0 * 4.0 * pi / Ly * sin(2.0 * pi * x / Lx) *
                      sin(4.0 * pi * y / Ly); // Total magnetic field (x-direction).
  double By = b1y + psi0 * 2.0 * pi / Lx * cos(2.0 * pi * x / Lx) *
                      (1.0 - cos(4.0 * pi * y / Ly)); // Total magnetic field (y-direction).
  double Bz = b1z; // Total magnetic field (z-direction).

  double Te_frac = Te_tot / (Te_tot + Ti_tot); // Fraction of total temperature from electrons.
  double Ti_frac = Ti_tot / (Te_tot + Ti_tot); // Fraction of total temperature from ions;

  double Jx = 0.5 * (guide2 - guide1) / omega0 *
              ((1.0 / cosh((y - Ly * 0.25) / omega0)) * (1.0 / cosh((y - Ly * 0.25) / omega0)) -
               (1.0 / cosh((y - Ly * 0.75) / omega0)) * (1.0 / cosh((y - Ly * 0.75) / omega0)) +
               (1.0 / cosh((y - Ly * 1.25) / omega0)) * (1.0 / cosh((y - Ly * 1.25) / omega0)) -
               (1.0 / cosh((y + Ly * 0.25) / omega0)) * (1.0 / cosh((y + Ly * 0.25) / omega0))
              ); // Total current density (x-direction).
  double Jy = 0.0; // Total current density (y-direction).
  double Jz = -0.5 * (b2 + b1) / omega0 *
                ((1.0 / cosh((y - Ly * 0.25) / omega0)) * (1.0 / cosh((y - Ly * 0.25) / omega0)) -
                 (1.0 / cosh((y - Ly * 0.75) / omega0)) * (1.0 / cosh((y - Ly * 0.75) / omega0)) +
                 (1.0 / cosh((y - Ly * 1.25) / omega0)) * (1.0 / cosh((y - Ly * 1.25) / omega0)) -
                 (1.0 / cosh((y + Ly * 0.25) / omega0)) * (1.0 / cosh((y + Ly * 0.25) / omega0))) -
              psi0 * sin(2.0 * pi * x / Lx) *
                ((2.0 * pi / Lx) * (2.0 * pi / Lx) * (1.0 - cos(4.0 * pi * y / Ly)) +
                 (4.0 * pi / Ly) * (4.0 * pi / Ly) * cos(4.0 * pi * y / Ly)
                ); // Total current density (z-direction).

  double Jxi = Jx * Ti_frac; // Ion current density (x-direction).
  double Jyi = Jy * Ti_frac; // Ion current density (y-direction).
  double Jzi = Jz * Ti_frac; // Ion current density (z-direction).

  double rhoi = mass_ion * n; // Ion mass density.
  double momi_x = (mass_ion / charge_ion) * Jxi; // Ion momentum density (x-direction).
  double momi_y = (mass_ion / charge_ion) * Jyi; // Ion momentum density (y-direction).
  double momi_z = (mass_ion / charge_ion) * Jzi; // Ion momentum density (z-direction).
  double Ei_tot = n * Ti_tot / (gas_gamma - 1.0) +
                  0.5 * ((momi_x * momi_x) + (momi_y * momi_y) + (momi_z * momi_z)) /
                    rhoi; // Ion total energy density.

  // Set ion mass density,
  fout[0] = rhoi;
  // Set ion momentum density.
  fout[1] = momi_x;
  fout[2] = momi_y;
  fout[3] = momi_z;
  // Set ion total energy density.
  fout[4] = Ei_tot;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct burch_ctx *app = ctx;

  double pi = app->pi;

  double omega0 = app->omega0;
  double psi0 = app->psi0;
  double guide1 = app->guide1;
  double guide2 = app->guide2;
  double b1 = app->b1;
  double b2 = app->b2;
  double n1 = app->n1;
  double Ti2 = app->Ti2;

  double Te1 = app->Te1;
  double Ti1 = app->Ti1;

  double Te2 = app->Te2;

  double Lx = app->Lx;
  double Ly = app->Ly;

  double b1x = 0.5 * (b2 + b1) *
                 (tanh((y - Ly * 0.25) / omega0) - tanh((y - Ly * 0.75) / omega0) +
                  tanh((y - Ly * 1.25) / omega0) - tanh((y + Ly * 0.25) / omega0) + 1.0) +
               0.5 * (b2 - b1); // Magnetospheric magnetic field (x-direction).
  double b1y = 0.0; // Magnetospheric magnetic field (y-direction).
  double b1z = 0.5 * (guide2 - guide1) *
                 (tanh((y - Ly * 0.25) / omega0) - tanh((y - Ly * 0.75) / omega0) +
                  tanh((y - Ly * 1.25) / omega0) - tanh((y + Ly * 0.25) / omega0) + 1.0) +
               0.5 * (guide2 + guide1); // Magnetospheric magnetic field (z-direction).

  double Ti_tot = 0.5 * (Ti2 - Ti1) *
                    (tanh((y - Ly * 0.25) / omega0) - tanh((y - Ly * 0.75) / omega0) +
                     tanh((y - Ly * 1.25) / omega0) - tanh((y + Ly * 0.25) / omega0) + 1.0) +
                  0.5 * (Ti2 + Ti1); // Total ion temperature.
  double Te_tot = 0.5 * (Te2 - Te1) *
                    (tanh((y - Ly * 0.25) / omega0) - tanh((y - Ly * 0.75) / omega0) +
                     tanh((y - Ly * 1.25) / omega0) - tanh((y + Ly * 0.25) / omega0) + 1.0) +
                  0.5 * (Te2 + Te1); // Total electron temperature.
  double n =
    (0.5 * (b1 * b1 - b1x * b1x) + 0.5 * (guide1 * guide1 - b1z * b1z) + n1 * (Ti1 + Te1)) /
    (Ti_tot + Te_tot); // Total number density.

  double Ex = 0.0; // Total electric field (x-direction).
  double Ey = 0.0; // Total electric field (y-direction).
  double Ez = 0.0; // Total electric field (z-direction).

  double Bx = b1x - psi0 * 4.0 * pi / Ly * sin(2.0 * pi * x / Lx) *
                      sin(4.0 * pi * y / Ly); // Total magnetic field (x-direction).
  double By = b1y + psi0 * 2.0 * pi / Lx * cos(2.0 * pi * x / Lx) *
                      (1.0 - cos(4.0 * pi * y / Ly)); // Total magnetic field (y-direction).
  double Bz = b1z; // Total magnetic field (z-direction).

  // Set electric field.
  fout[0] = Ex, fout[1] = Ey;
  fout[2] = Ez;
  // Set magnetic field.
  fout[3] = Bx, fout[4] = By;
  fout[5] = Bz;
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

  // Construct communicator for use in app (before any device object: on GPUs under MPI the
  // communicator selects this rank's device).
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  struct burch_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Electron/ion equations.
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_new(ctx.gas_gamma, app_args.use_gpu);
  struct gkyl_wv_eqn *ion_euler = gkyl_wv_euler_new(ctx.gas_gamma, app_args.use_gpu);

  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_euler,
    .init = evalElcInit,
    .ctx = &ctx,
    .limit_fluid = true,
  };

  struct gkyl_vlasov_fluid_species ion = {
    .equation = ion_euler,
    .init = evalIonInit,
    .ctx = &ctx,
    .limit_fluid = true,
  };

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .mgnErrorSpeedFactor = 1.0,

    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {0.0, 0.0},
    .upper = {ctx.Lx / ctx.di, ctx.Ly / ctx.di},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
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

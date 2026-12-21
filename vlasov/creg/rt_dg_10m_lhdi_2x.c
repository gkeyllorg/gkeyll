// Lower-hybrid drift instability with the DG ten-moment equations (2x, polynomial order 1, the
// Maxwell field with the implicit fluid-field source step and the closure of the heat flux k0 = 1
// (electrons) and 1/6 (ions)), the initial conditions of Section 5.2 of J. Ng, A. Hakim, J. Juno
// and A. Bhattacharjee (2019), "Drift Instabilities in Thin Current Sheets Using a Two-Fluid Model
// With Pressure Tensor Effects", Journal of Geophysical Research: Space Physics 124 (5): 3331-3346.
// The DG twin of moments/creg/rt_10m_lhdi.c.
//
// Figures of merit (serendipity p1, 32 x 32 cells, 4808 steps): the field energy falls from 44.790
// to 44.663 (44.771 to 44.003 in the twin, 64 x 64 cells), and the energy of E_y, zero at the
// start, reaches 3.1e-5 (4.7e-4 in the twin: the instability is not resolved on either grid); the
// numbers of both species are conserved to 1e-12. The L1 differences from the twin, averaged to
// this grid, are 2.3e-2 in both densities and 1.1e-2 in B.
// Lua twin: vlasov/luareg/rt_dg_10m_lhdi_2x_ser_p1.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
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
#include <gkyl_knutils.h>

struct lhdi_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double Te_over_Ti; // Electron temperature / ion temperature.

  double n0; // Reference number density.
  double nb_over_n0; // Background number density / reference number density.
  double vte; // Electron thermal velocity.

  double beta; // Electron plasma beta.

  double noise_amp; // Noise level for perturbation.
  double mode; // Wave mode to perturb with noise.

  // Derived physical quantities (using normalized code units).
  double Te; // Electron temperature.
  double Ti; // Ion temperature.
  double vti; // Ion thermal velocity.

  double vAe; // Electron Alfven velocity.
  double B0; // Reference magnetic field strength (derived from normalization of mass_elc and n0).
  double vAi; // Ion Alfven velocity.

  double omega_ci; // Ion cyclotron frequency.
  double omega_ce; // Electron cyclotron frequency.

  double larmor_ion; // Ion Larmor radius.
  double larmor_elc; // Electron Larmor radius.

  double l; // Current sheet width.

  double nb; // Background number density.
  double Te_frac; // Fraction of total temperature from electrons.
  double Ti_frac; // Fraction of total temperature from ions.
  double ix; // Current (x-direction).
  double iy; // Current (y-direction).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  double k0_elc; // Closure parameter for electrons.
  double k0_ion; // Closure parameter for ions.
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

struct lhdi_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_ion = 36.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double Te_over_Ti = 0.1; // Electron temperature / ion temperature.

  double n0 = 1.0; // Reference number density.
  double nb_over_n0 = 0.001; // Background number density / reference number density.
  double vte = 0.06; // Electron thermal velocity.

  double beta = 1.0 / 11.0; // Electron plasma beta.

  double noise_amp = 0.0001; // Noise level for perturbation.
  double mode = 8.0; // Wave mode to perturb with noise.

  // Derived physical quantities (using normalized code units).
  double Te = vte * vte * mass_elc / 2.0; // Electron temperature.
  double Ti = Te / Te_over_Ti; // Ion temperature.
  double vti = sqrt(2.0 * Ti / mass_ion); // Ion thermal velocity.

  double vAe = vte / sqrt(beta); // Electron Alfven velocity.
  double B0 =
    vAe; // Reference magnetic field strength (derived from normalization of mass_elc and n0).
  double vAi = vAe / sqrt(mass_ion); // Ion Alfven velocity.

  double omega_ci = charge_ion * B0 / mass_ion; // Ion cyclotron frequency.
  double omega_ce = charge_ion * B0 / mass_elc; // Electron cyclotron frequency.

  double larmor_ion = vti / omega_ci; // Ion Larmor radius.
  double larmor_elc = vte / omega_ce; // Electron Larmor radius.

  double l = larmor_ion; // Current sheet width.

  double nb = n0 * nb_over_n0; // Background number density.
  double Te_frac = Te / (Te + Ti); // Fraction of total temperature from electrons.
  double Ti_frac = 1.0 - Te_frac; // Fraction of total temperature from ions.
  double ix = mode; // Current (x-direction).
  double iy = 1.0; // Current (y-direction).

  // Simulation parameters.
  int Nx = 32; // Cell count (x-direction).
  int Ny = 32; // Cell count (y-direction).
  double Lx = 6.4 * l; // Domain size (x-direction).
  double Ly = 12.8 * l; // Domain size (y-direction).
  double k0_elc = 1.0; // Closure parameter for electrons.
  double k0_ion = 1.0 / 6.0; // Closure parameter for ions.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 1100.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct lhdi_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .Te_over_Ti = Te_over_Ti,
    .n0 = n0,
    .nb_over_n0 = nb_over_n0,
    .vte = vte,
    .beta = beta,
    .noise_amp = noise_amp,
    .mode = mode,
    .Te = Te,
    .Ti = Ti,
    .vti = vti,
    .vAe = vAe,
    .B0 = B0,
    .vAi = vAi,
    .omega_ci = omega_ci,
    .omega_ce = omega_ce,
    .larmor_ion = larmor_ion,
    .larmor_elc = larmor_elc,
    .l = l,
    .nb = n0 * nb_over_n0,
    .Te_frac = Te_frac,
    .Ti_frac = Ti_frac,
    .ix = ix,
    .iy = iy,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
    .k0_elc = k0_elc,
    .k0_ion = k0_ion,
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
  struct lhdi_ctx *app = ctx;

  double pi = app->pi;

  double mass_elc = app->mass_elc;
  double charge_elc = app->charge_elc;

  double n0 = app->n0;

  double noise_amp = app->noise_amp;
  double mode = app->mode;

  double Te = app->Te;

  double B0 = app->B0;

  double l = app->l;

  double Te_frac = app->Te_frac;
  double ix = app->ix;
  double iy = app->iy;

  double Lx = app->Lx;
  double Ly = app->Ly;

  double sech_sq = (1.0 / cosh(y / l)) * (1.0 / cosh(y / l)); // Hyperbolic secant squared.

  double n = n0 * sech_sq; // Total number density.
  double Jx_noise = -noise_amp * (iy * pi / Ly) * sin(iy * pi * y / Ly) *
                    sin(ix * 2.0 * pi * x / Lx) / mode; // Current density noise (x-direction).
  double Jy_noise = -noise_amp * (ix * 2.0 * pi / Lx) * cos(iy * pi * y / Ly) *
                    cos(ix * 2.0 * pi * x / Lx) / mode; // Current density noise (y-direction).

  double Jx = (B0 / l) * (-sech_sq) + Jx_noise; // Total current density, with noise (x-direction).
  double Jy = Jy_noise; // Total current density, with noise (y-direction).

  double rhoe = n * mass_elc; // Electron mass density.
  double mome_x =
    (mass_elc / charge_elc) * Jx * Te_frac; // Electron momentum density (x-direction).
  double mome_y =
    (mass_elc / charge_elc) * Jy * Te_frac; // Electron momentum density (y-direction).
  double mome_z = 0.0; // Electron momentum density (z-direction).
  double pre = n * Te; // Electron pressure (scalar).

  double pre_xx = pre + (mome_x * mome_x) / rhoe; // Electron pressure tensor (xx-component).
  double pre_xy = (mome_x * mome_y) / rhoe; // Electron pressure tensor (xy-component).
  double pre_xz = 0.0; // Electron pressure tensor (xz-component).
  double pre_yy = pre + (mome_y * mome_y) / rhoe; // Electron pressure tensor (yy-component).
  double pre_yz = 0.0; // Electron pressure tensor (yz-component).
  double pre_zz = pre; // Electron pressure tensor (zz-component).

  // Set electron mass density.
  fout[0] = rhoe;
  // Set electron momentum density.
  fout[1] = mome_x;
  fout[2] = mome_y;
  fout[3] = mome_z;
  // Set electron pressure tensor.
  fout[4] = pre_xx;
  fout[5] = pre_xy;
  fout[6] = pre_xz;
  fout[7] = pre_yy;
  fout[8] = pre_yz;
  fout[9] = pre_zz;
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct lhdi_ctx *app = ctx;

  double pi = app->pi;

  double mass_ion = app->mass_ion;
  double charge_ion = app->charge_ion;

  double n0 = app->n0;

  double noise_amp = app->noise_amp;
  double mode = app->mode;

  double Ti = app->Ti;

  double B0 = app->B0;

  double l = app->l;

  double Ti_frac = app->Ti_frac;
  double ix = app->ix;
  double iy = app->iy;

  double Lx = app->Lx;
  double Ly = app->Ly;

  double sech_sq = (1.0 / cosh(y / l)) * (1.0 / cosh(y / l)); // Hyperbolic secant squared.

  double n = n0 * sech_sq; // Total number density.
  double Jx_noise = -noise_amp * (iy * pi / Ly) * sin(iy * pi * y / Ly) *
                    sin(ix * 2.0 * pi * x / Lx) / mode; // Current density noise (x-direction).
  double Jy_noise = -noise_amp * (ix * 2.0 * pi / Lx) * cos(iy * pi * y / Ly) *
                    cos(ix * 2.0 * pi * x / Lx) / mode; // Current density noise (y-direction).

  double Jx = (B0 / l) * (-sech_sq) + Jx_noise; // Total current density, with noise (x-direction).
  double Jy = Jy_noise; // Total current density, with noise (y-direction).

  double rhoi = n * mass_ion; // Ion mass density.
  double momi_x = (mass_ion / charge_ion) * Jx * Ti_frac; // Ion momentum density (x-direction).
  double momi_y = (mass_ion / charge_ion) * Jy * Ti_frac; // Ion momentum density (y-direction).
  double momi_z = 0.0; // Ion momentum density (z-direction).
  double pri = n * Ti; // Ion pressure (scalar).

  double pri_xx = pri + (momi_x * momi_x) / rhoi; // Ion pressure tensor (xx-component).
  double pri_xy = (momi_x * momi_y) / rhoi; // Ion pressure tensor (xy-component).
  double pri_xz = 0.0; // Ion pressure tensor (xz-component).
  double pri_yy = pri + (momi_y * momi_y) / rhoi; // Ion pressure tensor (yy-component).
  double pri_yz = 0.0; // Ion pressure tensor (yz-component).
  double pri_zz = pri; // Ion pressure tensor (zz-component).

  // Set ion mass density.
  fout[0] = rhoi;
  // Set ion momentum density.
  fout[1] = momi_x;
  fout[2] = momi_y;
  fout[3] = momi_z;
  // Set ion pressure tensor.
  fout[4] = pri_xx;
  fout[5] = pri_xy;
  fout[6] = pri_xz;
  fout[7] = pri_yy;
  fout[8] = pri_yz;
  fout[9] = pri_zz;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct lhdi_ctx *app = ctx;

  double pi = app->pi;

  double noise_amp = app->noise_amp;
  double mode = app->mode;

  double B0 = app->B0;

  double l = app->l;

  double ix = app->ix;
  double iy = app->iy;

  double Lx = app->Lx;
  double Ly = app->Ly;

  double Bz_noise = noise_amp * cos(iy * pi * y / Ly) * sin(ix * 2.0 * pi * x / Lx) / mode;

  double Ex = 0.0; // Total electric field (x-direction).
  double Ey = 0.0; // Total electric field (y-direction).
  double Ez = 0.0; // Total electric field (z-direction).

  double Bx = 0.0; // Total magnetic field (x-direction).
  double By = 0.0; // Total magnetic field (y-direction).
  double Bz = -B0 * tanh(y / l) + Bz_noise; // Total magnetic field (z-direction).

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

  struct lhdi_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Electron/ion equations.
  struct gkyl_wv_eqn *elc_ten_moment = gkyl_wv_ten_moment_inew(&(struct gkyl_wv_ten_moment_inp){
    .k0 = ctx.k0_elc,
    .rp_type = WV_TEN_MOMENT_RP_ROE,
    .use_gpu = app_args.use_gpu,
  });
  struct gkyl_wv_eqn *ion_ten_moment = gkyl_wv_ten_moment_inew(&(struct gkyl_wv_ten_moment_inp){
    .k0 = ctx.k0_ion,
    .rp_type = WV_TEN_MOMENT_RP_ROE,
    .use_gpu = app_args.use_gpu,
  });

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

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .mgnErrorSpeedFactor = 1.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .bcy = {.lower = {.type = GKYL_FIELD_PEC_WALL}, .upper = {.type = GKYL_FIELD_PEC_WALL}},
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

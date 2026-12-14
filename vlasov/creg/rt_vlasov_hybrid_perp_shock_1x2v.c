// Perpendicular shock with kinetic ions and fluid electrons (hybrid Vlasov-Maxwell, 1x2v). A
// uniform plasma with a magnetic field along z (mi / me = 25, vA / c = 0.1, beta_i = 1, beta_e =
// 0.5; Maxwellian ions with two velocity dimensions, an adiabatic electron fluid with gamma = 5/3)
// flows at u0 = 0.75 vA into a reflecting, perfectly conducting wall at x = 0, and the upper
// boundary holds the upstream state. A shock forms at the wall and travels upstream, leaving the
// plasma at rest. The fluid-EM coupling is the implicit staggered split: the source step takes the
// ion current as known and solves the electron momentum with E, the transport step moves the ions
// with that E.
//
// Reference: mass, magnetic flux, momentum and energy balance across the shock in the frame of the
// wall, v_s (Q2 - Q1) = F2 - F1 with the Maxwell stress and the Poynting flux of the motional field
// E_y = -u0 B_z, an ion enthalpy of 2 p_i and an electron enthalpy of gamma p_e / (gamma - 1). They
// give the compression r = 1 + u0 / v_s of the density and of B_z, but the shock speed v_s depends
// on how the heating divides between the species, which the conservation laws do not determine.
// With adiabatically compressed electrons (in the run p_e / n_e^gamma rises by 0.2% across the
// shock), v_s = 1.4210 vA, r = 1.5278 (fast Mach number 1.42, Alfven Mach number 2.21), T_i2 / T_i1
// = 1.680 and T_e2 / T_e1 = 1.327.
//
// Figures of merit at t = 10 / Omega_ci (tensor p1 with the hybrid phase basis, 128 x 16 x 14
// cells, 2298 steps; omega_pi dt falls from 0.05, the limit of the light wave, to 0.043, that of
// the ions): the shock (B_z through the mean of its upstream and downstream values) moves at 1.4052
// vA between t = 4 and 10 / Omega_ci (-1.1%), and at 1.316, 1.345, 1.423 and 1.448 vA between
// successive frames. Averages over 2 < x / d_i < 9.9, behind the shock: compression 1.5298 (ions),
// 1.5299 (electrons) and 1.5301 (B_z), +0.13% to +0.15%, with a wave train of 6% rms in the density
// and 5% in B_z; T_i2 / T_i1 = 1.631 (-2.9%), T_e2 / T_e1 = 1.330 (+0.3%). The total energy (field,
// ions and electrons, from the frames) grows by the inflow through the upper boundary to 2.4e-3,
// and the number of ions to 4e-4.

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

struct hybrid_perp_shock_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.

  double n0; // Upstream number density.
  double B0; // Upstream magnetic field (along z).
  double beta_ion; // Upstream ion plasma beta.
  double beta_elc; // Upstream electron plasma beta.
  double Ti; // Upstream ion temperature.
  double Te; // Upstream electron temperature.
  double gas_gamma; // Adiabatic index of the electron fluid.
  double vti; // Upstream ion thermal velocity.
  double vA; // Upstream Alfven speed.
  double u0; // Speed of the upstream flow toward the wall.
  double omega_ci; // Upstream ion cyclotron frequency.
  double di; // Upstream ion inertial length.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  int Nvy; // Cell count (velocity space: vy-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: vx-direction).
  double vy_max; // Domain boundary (velocity space: vy-direction).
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

struct hybrid_perp_shock_ctx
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

  double n0 = 1.0; // Upstream number density.
  double vA = 0.1; // Upstream Alfven speed (of the ions; the speed of light is 1).
  double B0 = vA * sqrt(mu0 * n0 * mass_ion); // Upstream magnetic field (along z).
  double beta_ion = 1.0; // Upstream ion plasma beta.
  double beta_elc = 0.5; // Upstream electron plasma beta.
  double Ti = 0.5 * beta_ion * B0 * B0 / (mu0 * n0); // Upstream ion temperature.
  double Te = 0.5 * beta_elc * B0 * B0 / (mu0 * n0); // Upstream electron temperature.
  double gas_gamma = 5.0 / 3.0; // Adiabatic index of the electron fluid.
  double vti = sqrt(Ti / mass_ion); // Upstream ion thermal velocity.
  double u0 = 0.75 * vA; // Speed of the upstream flow toward the wall.
  double omega_ci = charge_ion * B0 / mass_ion; // Upstream ion cyclotron frequency.
  double omega_pi =
    sqrt(n0 * charge_ion * charge_ion / (epsilon0 * mass_ion)); // Ion plasma frequency.
  double di = 1.0 / (sqrt(epsilon0 * mu0) * omega_pi); // Upstream ion inertial length.

  // Simulation parameters.
  int Nx = 128; // Cell count (configuration space: x-direction).
  int Nvx = 16; // Cell count (velocity space: vx-direction).
  int Nvy = 14; // Cell count (velocity space: vy-direction).
  double Lx = 19.2 * di; // Domain size (configuration space: x-direction).
  // The reflecting wall mirrors the vx cells, so the vx grid is symmetric about zero.
  double vx_max = 8.0 * vti; // Domain boundary (velocity space: vx-direction).
  double vy_max = 7.0 * vti; // Domain boundary (velocity space: vy-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 10.0 / omega_ci; // Final simulation time.
  int num_frames = 5; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct hybrid_perp_shock_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .n0 = n0,
    .B0 = B0,
    .beta_ion = beta_ion,
    .beta_elc = beta_elc,
    .Ti = Ti,
    .Te = Te,
    .gas_gamma = gas_gamma,
    .vti = vti,
    .vA = vA,
    .u0 = u0,
    .omega_ci = omega_ci,
    .di = di,
    .Nx = Nx,
    .Nvx = Nvx,
    .Nvy = Nvy,
    .Lx = Lx,
    .vx_max = vx_max,
    .vy_max = vy_max,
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
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_perp_shock_ctx *app = ctx;
  double vx = xn[1], vy = xn[2];

  double pi = app->pi;
  double vti = app->vti;

  // Set distribution function: the uniform upstream state, a Maxwellian flowing toward the wall.
  double v_sq = (vx + app->u0) * (vx + app->u0) + vy * vy;
  fout[0] = app->n0 / (2.0 * pi * vti * vti) * exp(-v_sq / (2.0 * vti * vti));
}

void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_perp_shock_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double u0 = app->u0;

  // Set mass density, momentum density and total energy density: the uniform upstream state.
  double rho = app->mass_elc * app->n0;
  fout[0] = rho;
  fout[1] = -rho * u0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = app->n0 * app->Te / (gas_gamma - 1.0) + 0.5 * rho * u0 * u0;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct hybrid_perp_shock_ctx *app = ctx;

  // Set electric field: the motional field of the upstream flow, E = -u x B.
  fout[0] = 0.0;
  fout[1] = -app->u0 * app->B0;
  fout[2] = 0.0;
  // Set magnetic field.
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = app->B0;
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

  struct hybrid_perp_shock_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);
  int NVY = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvy);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Ions (kinetic).
  struct gkyl_vlasov_kinetic_species ion = {
    .lower = {-ctx.vx_max, -ctx.vy_max},
    .upper = {ctx.vx_max, ctx.vy_max},
    .cells = {NVX, NVY},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalIonInit, .ctx_func = &ctx},

    // Reflecting wall, and the upstream state held at the upper boundary.
    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},

    .num_diag_moments = 4,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2, GKYL_F_MOMENT_M2IJ},
  };

  // Electrons (adiabatic fluid, HLLC fluxes).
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

    .bcx = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_FIXED_FUNC}},
  };

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .init = evalFieldInit,
    .ctx = &ctx,

    // Conducting wall, and the upstream state held at the upper boundary.
    .bcx = {.lower = {.type = GKYL_FIELD_PEC_WALL}, .upper = {.type = GKYL_FIELD_FIXED_FUNC}},
  };

  // Vlasov-Maxwell app. The tensor basis at polynomial order 1 gives the kinetic species the
  // hybrid phase-space basis (order 1 in x, order 2 in v).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 2,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = GKYL_BASIS_MODAL_TENSOR,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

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
  gkyl_wv_eqn_release(elc_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// Advection in specified electromagnetic fields with the DG 5-moment (Euler) fluid of the Vlasov
// app (1x), the counterpart of moments/creg/rt_5m_em_advect_resonant.c and
// vlasov/creg/rt_vlasov_em_advect_resonant_1x3v.c. The initial conditions follow entry JE32 of
// Ammar's Simulation Journal (https://ammar-hakim.org/sj/je/je32/je32-vlasov-test-ptcl.html),
// rotated so that the oscillating electric field E_z = cos(omega t) is along z and the background
// magnetic field B_0 = 1 along x; omega = Omega_c with Omega_c = q B_0 / m the cyclotron frequency,
// the resonant case. The fields are external (the field itself is static) and the fluid does not
// feed back on them. The fluid-field coupling is explicit (use_explicit_sources): the Lorentz force
// is in the fluid RHS of every SSP-RK3 stage, and the time-step resolves the rate of that source,
// the larger of the cyclotron frequency and twice the acceleration over the thermal speed sqrt(2 e
// / rho).
//
// The uniform fluid follows the exact single-particle solution u_y = (q / m) Omega_c t sin(omega t)
// / (2 omega), u_z = (q / m) (sin(omega t) / omega + t cos(omega t)) / 2, whose amplitude grows
// linearly in time: at t = 100, u_y = -25.318282 and u_z = -42.862761. Figures of merit (2 cells,
// serendipity p1, cfl_frac = 0.1, 28798 steps): u_y = -25.318174 and u_z = -42.862721, errors
// 1.1e-4 and 4.0e-5 (2.3e-6 of the speed, 49.8). The time-step falls from 0.087 to 0.002 as the
// gyrating fluid speeds up (its acceleration grows with its speed while its thermal speed does
// not). The internal energy rises by 1.2e-4 of its initial value (the implicit variant,
// rt_dg_5m_em_advect_resonant_1x, keeps it to round-off, below 5e-10), and the state stays uniform.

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

struct em_advect_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double vt; // Thermal velocity.
  double n0; // Reference number density.
  double B0; // Reference magnetic field strength.
  double omega; // Oscillating field frequency normalized to cyclotron frequency.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  double Lx; // Domain size (configuration space: x-direction).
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

struct em_advect_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.

  double vt = 1.0; // Thermal velocity.
  double n0 = 1.0; // Reference number density.
  double B0 = 1.0; // Reference magnetic field strength.
  double omega = 1.0; // Oscillating field frequency normalized to cyclotron frequency.

  // Simulation parameters.
  int Nx = 2; // Cell count (configuration space: x-direction).
  double Lx = 4.0 * pi; // Domain size (configuration space: x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.1; // CFL coefficient.

  double t_end = 100.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct em_advect_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .vt = vt,
    .n0 = n0,
    .B0 = B0,
    .omega = omega,
    .Nx = Nx,
    .Lx = Lx,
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
  struct em_advect_ctx *app = ctx;

  double gas_gamma = app->gas_gamma;
  double n0 = app->n0;
  double mass_elc = app->mass_elc;
  double vt = app->vt;
  double T = vt * vt * mass_elc;

  double rho_elc = n0 * mass_elc; // Electron mass density.
  double E_elc = n0 * T / (gas_gamma - 1.0); // Electron total energy density.

  // Set electron mass density, momentum density and total energy density.
  fout[0] = rho_elc;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E_elc;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // Set electric field, magnetic field and correction potentials.
  for (int i = 0; i < 8; ++i) {
    fout[i] = 0.0;
  }
}

void
evalExternalFieldInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct em_advect_ctx *app = ctx;

  double B0 = app->B0;
  double omega = app->omega;

  // Set external electric field.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = cos(omega * t);
  // Set external magnetic field.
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

  struct em_advect_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .is_static = true,

    .init = evalFieldInit,
    .ctx = &ctx,

    .ext_em = evalExternalFieldInit,
    .ext_em_ctx = &ctx,
    .ext_em_evolve = true,
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electron equations (HLLC fluxes).
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_euler_inp euler_inp = {
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_euler_inew(&euler_inp);

  struct gkyl_vlasov_fluid_species elc = {.equation = elc_euler, .init = evalElcInit, .ctx = &ctx};

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 1,
    .species = {{
      .name = "elc",
      .type = GKYL_SPECIES_FLUID,
      .charge = ctx.charge_elc,
      .mass = ctx.mass_elc,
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

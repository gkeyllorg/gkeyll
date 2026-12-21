// Circularly polarized Alfven wave with its wave vector at the angle alpha = atan(2) from x (the
// guide field B_0 = 0.05 along it, the wave field across it), wavelength 1, for the 5-moment
// equations (two Euler fluids and Maxwell's equations) with the DG solver of the Vlasov app
// (serendipity p1): an exact nonlinear solution in which the wave field delta B = 0.1 B_0 rotates
// about the guide field, each species moves along the wave field with u_s = -(omega / k) (delta B /
// B_0) / (1 - omega / Omega_s), the electric field E = -(omega / k) delta B is a quarter of a turn
// ahead of the wave field, and the densities and pressures are uniform. m_i / m_e = 1836.2, c = 1,
// v_A / c = 0.05 and q_i / m_i = 100 (k d_i = 6.28e-2): the frequency on the ion-cyclotron branch,
// the root of omega^2 [mu_0 sum_s rho_s / (B_0^2 (1 - omega / Omega_s)) + epsilon_0 mu_0] = k^2, is
// 0.9680 k v_A (the ion inertia lowers it by 3.1e-2, the displacement current by 1.2e-3); it tends
// to k v_A, the frequency of the MHD wave of vlasov/creg/rt_dg_mhd_cp_alfven_2x.c, as q_i / m_i
// grows and v_A / c falls. Periodic box sqrt(5) x sqrt(5)/2 (one wavelength along x and along y),
// 64 x 32 cells, one period, HLLC fluxes, for the field the central flux plus a quarter of the
// upwind penalty of its Riemann solver (upwind_tau = 0.25), the implicit fluid-Maxwell source step,
// cfl_frac 0.9, cleaning of the divergence of B (mgnErrorSpeedFactor = 1).
//
// Figures of merit (3944 steps): after one period the exact solution is the initial condition. The
// wave field of the cell averages (its component along (-sin(alpha), cos(alpha), 0) plus i B_z) has
// the amplitude 0.99384 of the initial one and the phase error 2.5e-3 rad (leading); the L2
// difference of the wave field from the initial one is 7.5e-3 of its norm, and the ion density
// stays uniform to 1.0e-4. Finite-volume counterpart moments/creg/rt_5m_cp_alfven_2d.c: phase error
// 1.6e-2 rad (lagging), L2 difference 1.7e-2. Lua twin:
// vlasov/luareg/rt_dg_5m_cp_alfven_2x_ser_p1.lua.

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

struct alfven_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double gas_gamma; // Adiabatic index.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double n0; // Number density.
  double p0; // Electron/ion pressure.
  double B0; // Guide magnetic field (along the wave vector).
  double pert; // Amplitude of the wave field over the guide field.
  double wavelength; // Wavelength.
  double cos_alpha; // Cosine of the angle of the wave vector from the x-direction.
  double sin_alpha; // Sine of the angle of the wave vector from the x-direction.

  // Derived physical quantities (using normalized code units).
  double k; // Wave number.
  double omega; // Frequency.
  double u_elc; // Amplitude of the electron velocity.
  double u_ion; // Amplitude of the ion velocity.
  double E0; // Amplitude of the electric field.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Ny; // Cell count (configuration space: y-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double Ly; // Domain size (configuration space: y-direction).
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

struct alfven_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double gas_gamma = 5.0 / 3.0; // Adiabatic index.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_ion = 1.0; // Ion mass.
  double charge_ion = 100.0; // Ion charge.
  double mass_elc = 1.0 / 1836.2; // Electron mass.
  double charge_elc = -charge_ion; // Electron charge.

  double n0 = 1.0; // Number density.
  double p0 = 2.5e-5; // Electron/ion pressure.
  double B0 = 0.05; // Guide magnetic field (along the wave vector).
  double pert = 0.1; // Amplitude of the wave field over the guide field.
  double wavelength = 1.0; // Wavelength.
  double cos_alpha =
    1.0 / sqrt(5.0); // Cosine of the angle of the wave vector from the x-direction.
  double sin_alpha = 2.0 / sqrt(5.0); // Sine of the angle of the wave vector from the x-direction.

  // Derived physical quantities (using normalized code units).
  double k = 2.0 * pi / wavelength; // Wave number.
  double rho_elc = n0 * mass_elc; // Electron mass density.
  double rho_ion = n0 * mass_ion; // Ion mass density.
  double Omega_elc = charge_elc * B0 / mass_elc; // Electron cyclotron frequency (signed).
  double Omega_ion = charge_ion * B0 / mass_ion; // Ion cyclotron frequency (signed).
  // Frequency of the wave on the ion-cyclotron branch, the root of
  // omega^2 [mu0 sum_s rho_s / (B0^2 (1 - omega / Omega_s)) + epsilon0 mu0] = k^2
  // by Newton's method from the MHD frequency k v_A.
  double omega = k * B0 / sqrt(mu0 * (rho_elc + rho_ion));
  for (int iter = 0; iter < 50; ++iter) {
    double res_elc = 1.0 - omega / Omega_elc, res_ion = 1.0 - omega / Omega_ion;
    double sum = mu0 * (rho_elc / res_elc + rho_ion / res_ion) / (B0 * B0) + epsilon0 * mu0;
    double dsum =
      mu0 *
      (rho_elc / (Omega_elc * res_elc * res_elc) + rho_ion / (Omega_ion * res_ion * res_ion)) /
      (B0 * B0);
    omega -= (omega * omega * sum - k * k) / (2.0 * omega * sum + omega * omega * dsum);
  }
  double u_elc =
    -(omega / k) * pert / (1.0 - omega / Omega_elc); // Amplitude of the electron velocity.
  double u_ion = -(omega / k) * pert / (1.0 - omega / Omega_ion); // Amplitude of the ion velocity.
  double E0 = -(omega / k) * pert * B0; // Amplitude of the electric field.

  // Simulation parameters.
  int Nx = 64; // Cell count (configuration space: x-direction).
  int Ny = 32; // Cell count (configuration space: y-direction).
  double Lx = wavelength / cos_alpha; // Domain size (configuration space: x-direction).
  double Ly = wavelength / sin_alpha; // Domain size (configuration space: y-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 1.0 * 2.0 * pi / omega; // Final simulation time (one period).
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct alfven_ctx ctx = {
    .pi = pi,
    .gas_gamma = gas_gamma,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .n0 = n0,
    .p0 = p0,
    .B0 = B0,
    .pert = pert,
    .wavelength = wavelength,
    .cos_alpha = cos_alpha,
    .sin_alpha = sin_alpha,
    .k = k,
    .omega = omega,
    .u_elc = u_elc,
    .u_ion = u_ion,
    .E0 = E0,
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
  struct alfven_ctx *app = ctx;
  double cos_alpha = app->cos_alpha, sin_alpha = app->sin_alpha;

  // Phase of the wave; the wave field rotates in the plane of z and of the direction
  // (-sin(alpha), cos(alpha), 0) across the wave vector.
  double phase = app->k * (x * cos_alpha + y * sin_alpha);
  double cos_ph = cos(phase), sin_ph = sin(phase);

  // The velocity is along the wave field.
  double rho = app->n0 * app->mass_elc; // Electron mass density.
  double ux = -app->u_elc * cos_ph * sin_alpha; // Electron velocity (x-direction).
  double uy = app->u_elc * cos_ph * cos_alpha; // Electron velocity (y-direction).
  double uz = app->u_elc * sin_ph; // Electron velocity (z-direction).

  // Set electron mass density.
  fout[0] = rho;
  // Set electron momentum density.
  fout[1] = rho * ux;
  fout[2] = rho * uy;
  fout[3] = rho * uz;
  // Set electron total energy density.
  fout[4] = app->p0 / (app->gas_gamma - 1.0) + 0.5 * rho * (ux * ux + uy * uy + uz * uz);
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct alfven_ctx *app = ctx;
  double cos_alpha = app->cos_alpha, sin_alpha = app->sin_alpha;

  // Phase of the wave; the wave field rotates in the plane of z and of the direction
  // (-sin(alpha), cos(alpha), 0) across the wave vector.
  double phase = app->k * (x * cos_alpha + y * sin_alpha);
  double cos_ph = cos(phase), sin_ph = sin(phase);

  // The velocity is along the wave field.
  double rho = app->n0 * app->mass_ion; // Ion mass density.
  double ux = -app->u_ion * cos_ph * sin_alpha; // Ion velocity (x-direction).
  double uy = app->u_ion * cos_ph * cos_alpha; // Ion velocity (y-direction).
  double uz = app->u_ion * sin_ph; // Ion velocity (z-direction).

  // Set ion mass density.
  fout[0] = rho;
  // Set ion momentum density.
  fout[1] = rho * ux;
  fout[2] = rho * uy;
  fout[3] = rho * uz;
  // Set ion total energy density.
  fout[4] = app->p0 / (app->gas_gamma - 1.0) + 0.5 * rho * (ux * ux + uy * uy + uz * uz);
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct alfven_ctx *app = ctx;
  double cos_alpha = app->cos_alpha, sin_alpha = app->sin_alpha;

  // Phase of the wave; the wave field rotates in the plane of z and of the direction
  // (-sin(alpha), cos(alpha), 0) across the wave vector.
  double phase = app->k * (x * cos_alpha + y * sin_alpha);
  double cos_ph = cos(phase), sin_ph = sin(phase);

  // Set electric field (a quarter of a turn ahead of the wave field).
  fout[0] = app->E0 * sin_ph * sin_alpha;
  fout[1] = -app->E0 * sin_ph * cos_alpha;
  fout[2] = app->E0 * cos_ph;
  // Set magnetic field (the guide field and the wave field).
  fout[3] = app->B0 * cos_alpha - app->pert * app->B0 * cos_ph * sin_alpha;
  fout[4] = app->B0 * sin_alpha + app->pert * app->B0 * cos_ph * cos_alpha;
  fout[5] = app->pert * app->B0 * sin_ph;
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

  struct alfven_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .upwind_tau = 0.25,
    .mgnErrorSpeedFactor = 1.0,

    .init = evalFieldInit,
    .ctx = &ctx,
  };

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

  struct gkyl_vlasov_fluid_species elc = {.equation = elc_euler, .init = evalElcInit, .ctx = &ctx};
  struct gkyl_vlasov_fluid_species ion = {.equation = ion_euler, .init = evalIonInit, .ctx = &ctx};

  // Vlasov app (fluids and field).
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

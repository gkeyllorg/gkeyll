// Circularly polarized Alfven wave of finite amplitude with its wave vector at the angle alpha =
// atan(2) from x (the guide field B_0 = 1 along it, the wave field across it), wavelength 1, for
// special relativistic ideal MHD (ideal gas with gas_gamma = 4/3; c = 1) with the DG solver of the
// Vlasov app (serendipity p1), the counterpart of rt_dg_mhd_cp_alfven_2x.c: an exact nonlinear
// solution in which the wave field delta B = B_0 rotates about the guide field, the velocity v =
// -v_A delta B / B_0 is along the wave field, and the density and the pressure are uniform; omega =
// k v_A with v_A^2 = [B_0^2 / (rho h + B^2)] / {[1 + sqrt(1 - (2 B_0 delta B / (rho h + B^2))^2)] /
// 2}, B^2 = B_0^2 + delta B^2 (L. Del Zanna, O. Zanotti, N. Bucciantini and P. Londrillo (2007),
// "ECHO: a Eulerian conservative high-order scheme for general relativistic magnetohydrodynamics
// and magnetodynamics", Astron. Astrophys. 473, 11). The rest-frame density rho = 1 + m_e / m_i and
// the pressure p = 1 are the totals of the two species of vlasov/creg/rt_dg_sr_5m_cp_alfven_2x.c in
// the limit of large q_i / m_i, in which its wave tends to this one: rho h = 5.0005, v_A = 0.38195,
// Lorentz factor 1.0820. Periodic box sqrt(5) x sqrt(5)/2 (one wavelength along x and along y), 64
// x 32 cells, one period, HLLD fluxes, GLM cleaning (c_h set each step, no damping), cfl_frac 0.9.
//
// Figures of merit (422 steps): after one period the exact solution is the initial condition. The
// wave field of the cell averages (its component along (-sin(alpha), cos(alpha), 0) plus i B_z) has
// the amplitude 0.99931 of the initial one and the phase error 4.2e-4 rad (leading); the L2
// difference of the wave field from the initial one is 8.4e-4 of its norm, and the lab-frame
// density stays uniform to 1.8e-4. Finite-volume counterpart moments/creg/rt_sr_mhd_cp_alfven_2d.c:
// phase error 5.9e-3 rad (lagging), L2 difference 2.2e-2. Lua twin:
// vlasov/luareg/rt_dg_sr_mhd_cp_alfven_2x_ser_p1.lua.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_mhd.h>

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

  // Physical constants (using normalized code units, c = 1).
  double gas_gamma; // Adiabatic index.

  double rho0; // Rest-frame mass density.
  double p0; // Pressure.
  double B0; // Guide magnetic field (along the wave vector).
  double pert; // Amplitude of the wave field over the guide field.
  double wavelength; // Wavelength.
  double cos_alpha; // Cosine of the angle of the wave vector from the x-direction.
  double sin_alpha; // Sine of the angle of the wave vector from the x-direction.

  // Derived physical quantities (using normalized code units, c = 1).
  double k; // Wave number.
  double omega; // Frequency.
  double v0; // Amplitude of the velocity.
  double W0; // Lorentz factor.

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

  struct gkyl_wv_eqn *eqn; // Equation object (for the conserved state of the primitives).
};

struct alfven_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units, c = 1).
  double gas_gamma = 4.0 / 3.0; // Adiabatic index.

  double rho0 =
    1.0 +
    1.0 / 1836.2; // Rest-frame mass density (ions and electrons of the two-fluid counterpart).
  double p0 = 2.0 * 0.5; // Pressure (ions and electrons of the two-fluid counterpart).
  double B0 = 1.0; // Guide magnetic field (along the wave vector).
  double pert = 1.0; // Amplitude of the wave field over the guide field.
  double wavelength = 1.0; // Wavelength.
  double cos_alpha =
    1.0 / sqrt(5.0); // Cosine of the angle of the wave vector from the x-direction.
  double sin_alpha = 2.0 / sqrt(5.0); // Sine of the angle of the wave vector from the x-direction.

  // Derived physical quantities (using normalized code units, c = 1).
  double k = 2.0 * pi / wavelength; // Wave number.
  double enth_fac = gas_gamma / (gas_gamma - 1.0); // Enthalpy density of the gas: rho + enth_fac p.
  // Alfven speed of the wave of finite amplitude (L. Del Zanna et al. 2007), the smaller root of
  // pert^2 B0^2 v^4 - [rho h + B0^2 (1 + pert^2)] v^2 + B0^2 = 0.
  double enth_tot =
    rho0 + enth_fac * p0 + B0 * B0 * (1.0 + pert * pert); // rho h plus the square of the field.
  double amp_fac = 2.0 * pert * B0 * B0 / enth_tot;
  double v_alf =
    sqrt((B0 * B0 / enth_tot) / (0.5 * (1.0 + sqrt(1.0 - amp_fac * amp_fac)))); // Alfven speed.
  double omega = k * v_alf; // Frequency.
  double v0 = -v_alf * pert; // Amplitude of the velocity.
  double W0 = 1.0 / sqrt(1.0 - v0 * v0); // Lorentz factor.

  // Simulation parameters.
  int Nx = 64; // Cell count (configuration space: x-direction).
  int Ny = 32; // Cell count (configuration space: y-direction).
  double Lx = wavelength / cos_alpha; // Domain size (configuration space: x-direction).
  double Ly = wavelength / sin_alpha; // Domain size (configuration space: y-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 2.0 * pi / omega; // Final simulation time (one period).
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
    .rho0 = rho0,
    .p0 = p0,
    .B0 = B0,
    .pert = pert,
    .wavelength = wavelength,
    .cos_alpha = cos_alpha,
    .sin_alpha = sin_alpha,
    .k = k,
    .omega = omega,
    .v0 = v0,
    .W0 = W0,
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
evalMHDInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], y = xn[1];
  struct alfven_ctx *app = ctx;
  double cos_alpha = app->cos_alpha, sin_alpha = app->sin_alpha;

  // Phase of the wave; the wave field rotates in the plane of z and of the direction
  // (-sin(alpha), cos(alpha), 0) across the wave vector.
  double phase = app->k * (x * cos_alpha + y * sin_alpha);
  double cos_ph = cos(phase), sin_ph = sin(phase);

  // The velocity is along the wave field.
  double u_amp = app->W0 * app->v0; // Amplitude of the four-velocity.
  double u[3] = {
    -u_amp * cos_ph * sin_alpha, u_amp * cos_ph * cos_alpha, u_amp * sin_ph
  }; // Four-velocity (spatial part).
  // Magnetic field (lab frame): the guide field and the wave field.
  double B[3] = {
    app->B0 * cos_alpha - app->pert * app->B0 * cos_ph * sin_alpha,
    app->B0 * sin_alpha + app->pert * app->B0 * cos_ph * cos_alpha, app->pert * app->B0 * sin_ph
  };

  // Set D, S, tau, B and the correction potential.
  gkyl_wv_sr_mhd_cons_vars(app->eqn, app->rho0, app->p0 / app->rho0, u, B, 0.0, fout);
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

  // Fluid equations: ideal gas, HLLD fluxes, GLM cleaning with c_h set each step (glm_ch = 0), no
  // damping.
  struct gkyl_wv_eqn *mhd = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = ctx.gas_gamma,
    .rp_type = WV_SR_MHD_RP_HLLD,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_no_damping = true,
    .use_gpu = app_args.use_gpu,
  });
  ctx.eqn = mhd;

  struct gkyl_vlasov_fluid_species fluid = {.equation = mhd, .init = evalMHDInit, .ctx = &ctx};

  // Vlasov app (fluid only).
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

    .num_species = 1,
    .species = {{.name = "mhd", .type = GKYL_SPECIES_FLUID, .fluid = fluid}},

    .skip_field = true,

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
  gkyl_wv_eqn_release(mhd);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

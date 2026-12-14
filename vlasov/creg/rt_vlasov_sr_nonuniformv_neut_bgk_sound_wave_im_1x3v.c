// Sound wave in a relativistically hot neutral gas with implicit BGK collisions in the Euler limit
// (special-relativistic Vlasov, 1x3v, hybrid basis: p = 1 in x, p = 2 in velocity): a right-going
// eigenmode of the linearized Euler equations of the Maxwell-Juttner (Synge) gas in three velocity
// dimensions about a gas at rest with density 1 and temperature 1, n = 1 + w, p = 1 + c_s^2 h w,
// drift velocity v_x = c_s w with w = 10^-4 cos(2 pi x), one wavelength in a periodic domain of 16
// cells, run for two wave periods, t = 2/c_s. The collision frequency 1e4 puts the mean free path,
// about c/nu, at 10^-4 of the wavelength; the collisions are advanced by backward Euler.
// Temperatures are in units of mc^2.
// The sound speed is c_s = sqrt(Theta h'/(h (h' - 1))) = 0.55854, with the specific enthalpy h =
// K_3(1/Theta)/K_2(1/Theta) = 4.3704 at Theta = 1 and h' its derivative in Theta.
// The BGK target is the Maxwell-Juttner distribution with the lab-frame density, momentum and
// energy of f (Landau matching), so the operator conserves all three.
// Quadratic velocity maps cluster the cells at the origin of velocity space.
// Measured from frames 0 and 1: the k = 2 pi Fourier mode of M0 (from the p = 1 expansions) returns
// with a phase change that gives the phase speed c_s (1 - 2.6e-3) and with 0.98803 of its
// amplitude, and the cell averages of M0 differ from the initial ones by 3.4e-2 of the L1 norm of
// the initial wave. Over the run the integrated M0 changes by less than 2e-14 (round-off), and the
// momentum and kinetic energy int (gamma - 1) f (the last integrated-moment column) by less than
// the moment-correction tolerance, 1e-12, of M0 m c and the kinetic energy. The DG fluid test
// rt_dg_sr_euler_sound_wave_synge_3v_1x (p = 1, 32 cells) gives the phase speed c_s (1 + 5.8e-6)
// and 0.99858 of the amplitude.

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

struct sound_wave_ctx {
  // Physical constants (using normalized code units).
  double mass_neut; // Neutral mass.
  double charge_neut; // Neutral charge.

  double n0; // Background number density.
  double T0; // Background temperature (units of the rest-mass energy).
  double h0; // Specific enthalpy of the background.
  double cs; // Sound speed of the background.
  double eps_amp; // Relative amplitude of the density perturbation.
  double nu; // Collision frequency.

  // Derived physical quantities (using normalized code units).
  double vt; // Thermal velocity.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  int Nvy; // Cell count (velocity space: vy-direction).
  int Nvz; // Cell count (velocity space: vz-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: vx-direction).
  double vy_max; // Domain boundary (velocity space: vy-direction).
  double vz_max; // Domain boundary (velocity space: vz-direction).
  double vx_lin; // Velocity map: cell size at the origin relative to a uniform grid (vx-direction).
  double vy_lin; // Velocity map: cell size at the origin relative to a uniform grid (vy-direction).
  double vz_lin; // Velocity map: cell size at the origin relative to a uniform grid (vz-direction).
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

struct sound_wave_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double mass_neut = 1.0; // Neutral mass.
  double charge_neut = 0.0; // Neutral charge.

  double n0 = 1.0; // Background number density.
  double T0 = 1.0; // Background temperature (units of the rest-mass energy).
  double h0 = 4.3704411746314179; // Specific enthalpy of the background.
  double cs = 0.55854238234650024; // Sound speed of the background.
  double eps_amp = 1.0e-4; // Relative amplitude of the density perturbation.
  double nu = 1.0e4; // Collision frequency.

  // Derived physical quantities (using normalized code units).
  double vt = sqrt(T0 / mass_neut); // Thermal velocity.

  // Simulation parameters.
  int Nx = 16; // Cell count (configuration space: x-direction).
  int Nvx = 6; // Cell count (velocity space: vx-direction).
  int Nvy = 6; // Cell count (velocity space: vy-direction).
  int Nvz = 6; // Cell count (velocity space: vz-direction).
  double Lx = 1.0; // Domain size (configuration space: x-direction).
  double vx_max = 20.0 * vt; // Domain boundary (velocity space: vx-direction).
  double vy_max = 20.0 * vt; // Domain boundary (velocity space: vy-direction).
  double vz_max = 20.0 * vt; // Domain boundary (velocity space: vz-direction).
  double vx_lin =
    2.0 * vt; // Velocity map: cell size at the origin relative to a uniform grid (vx-direction).
  double vy_lin =
    2.0 * vt; // Velocity map: cell size at the origin relative to a uniform grid (vy-direction).
  double vz_lin =
    2.0 * vt; // Velocity map: cell size at the origin relative to a uniform grid (vz-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 2.0 * Lx / cs; // Final simulation time (two wave periods).
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct sound_wave_ctx ctx = {
    .mass_neut = mass_neut,
    .charge_neut = charge_neut,
    .n0 = n0,
    .T0 = T0,
    .h0 = h0,
    .cs = cs,
    .eps_amp = eps_amp,
    .nu = nu,
    .vt = vt,
    .Nx = Nx,
    .Nvx = Nvx,
    .Nvy = Nvy,
    .Nvz = Nvz,
    .Lx = Lx,
    .vx_max = vx_max,
    .vy_max = vy_max,
    .vz_max = vz_max,
    .vx_lin = vx_lin,
    .vy_lin = vy_lin,
    .vz_lin = vz_lin,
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

// Right-going eigenmode of the linearized Euler equations about the background at rest:
// n = n0 (1 + w), p = n0 (T0 + cs^2 h0 w), v_x = cs w, with w = eps_amp cos(2 pi x/Lx).
void
evalDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sound_wave_ctx *app = ctx;
  double x = xn[0];

  double wave = app->eps_amp * cos(2.0 * M_PI * x / app->Lx);

  // Set total number density.
  fout[0] = app->n0 * (1.0 + wave);
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sound_wave_ctx *app = ctx;
  double x = xn[0];

  double wave = app->eps_amp * cos(2.0 * M_PI * x / app->Lx);

  // Set isotropic temperature.
  fout[0] = (app->T0 + app->cs * app->cs * app->h0 * wave) / (1.0 + wave);
}

void
evalVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sound_wave_ctx *app = ctx;
  double x = xn[0];

  double vx = app->cs * app->eps_amp * cos(2.0 * M_PI * x / app->Lx);

  // Set total drift velocity (spatial four-velocity).
  fout[0] = vx / sqrt(1.0 - vx * vx);
  fout[1] = 0.0;
  fout[2] = 0.0;
}

void
evalNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct sound_wave_ctx *app = ctx;

  double nu = app->nu;

  // Set collision frequency.
  fout[0] = nu;
}

void
mapc2p_vx(double t, const double *GKYL_RESTRICT vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct sound_wave_ctx *app = ctx;
  double vx_c = vc[0];

  double vx_max = app->vx_max;
  double vx_lin = app->vx_lin;

  // Quadratic velocity map: finest cells at the origin, stretching to the domain boundary.
  vp[0] = vx_lin * vx_c + (vx_max - vx_lin) * vx_c * fabs(vx_c);
}

void
mapc2p_vy(double t, const double *GKYL_RESTRICT vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct sound_wave_ctx *app = ctx;
  double vy_c = vc[0];

  double vy_max = app->vy_max;
  double vy_lin = app->vy_lin;

  // Quadratic velocity map: finest cells at the origin, stretching to the domain boundary.
  vp[0] = vy_lin * vy_c + (vy_max - vy_lin) * vy_c * fabs(vy_c);
}

void
mapc2p_vz(double t, const double *GKYL_RESTRICT vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct sound_wave_ctx *app = ctx;
  double vz_c = vc[0];

  double vz_max = app->vz_max;
  double vz_lin = app->vz_lin;

  // Quadratic velocity map: finest cells at the origin, stretching to the domain boundary.
  vp[0] = vz_lin * vz_c + (vz_max - vz_lin) * vz_c * fabs(vz_c);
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

  struct sound_wave_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);
  int NVY = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvy);
  int NVZ = APP_ARGS_CHOOSE(app_args.vcells[2], ctx.Nvz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Neutrals.
  struct gkyl_vlasov_kinetic_species neut = {
    .model_id = GKYL_MODEL_SR,
    .lower = {-1.0, -1.0, -1.0},
    .upper = {1.0, 1.0, 1.0},
    .cells = {NVX, NVY, NVZ},

    .mapc2p_vel =
      {
        {.mapc2p_vel_func = mapc2p_vx, .mapc2p_vel_ctx = &ctx},
        {.mapc2p_vel_func = mapc2p_vy, .mapc2p_vel_ctx = &ctx},
        {.mapc2p_vel_func = mapc2p_vz, .mapc2p_vel_ctx = &ctx},
      },

    .num_init = 1,
    .projection[0] =
      {
        .proj_id = GKYL_PROJ_VLASOV_LTE,
        .density = evalDensityInit,
        .ctx_density = &ctx,
        .temp = evalTempInit,
        .ctx_temp = &ctx,
        .V_drift = evalVDriftInit,
        .ctx_V_drift = &ctx,
        .correct_all_moms = true,
        .use_last_converged = true,
      },
    .collisions =
      {
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalNu,
        .self_nu_ctx = &ctx,
        .is_implicit = true,
      },

    .correct =
      {.correct_all_moms = true, .iter_eps = 1.0e-12, .max_iter = 100, .use_last_converged = true},

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_LTE},
  };

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 3,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = GKYL_BASIS_MODAL_TENSOR,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 1,
    .species =
      {
        {
          .name = "neut",
          .charge = ctx.charge_neut,
          .mass = ctx.mass_neut,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = neut,
        },
      },

    .skip_field = true,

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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

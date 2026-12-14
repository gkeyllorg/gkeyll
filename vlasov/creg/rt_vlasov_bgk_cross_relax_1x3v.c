// Cross-species relaxation of an electron-ion plasma under BGK collisions (Vlasov, 1x3v).
// Homogeneous electrons (T = 1, drifting at half the ion thermal speed) and ions (mass 100, T =
// 0.5, at rest) with constant collision frequencies nu_ee = nu_ei = 1, nu_ii = 0.1 and nu_ie = (m_e
// / m_i) nu_ei, so that the pair exchanges momentum and energy conservatively. Both species start
// with T_perp / T_par = 1.3 (parallel along v_x). Run for 5 electron collision times. The BGK
// target of each species moves with the flow of its partner, so the relative drift must stay below
// the ion thermal speed for the ion target temperature to remain positive. From the integrated
// moments (-imom) of each species, with u_s = M1_s / M0_s and T_s = m_s (<|v|^2> - |u_s|^2) / 3:
// over the run the particle number of each species changes by less than 5e-14 (relative), the total
// energy by 5.4e-10 and the total momentum (the sum of the momentum columns) by 1.8e-8. The
// momentum and energy drifts come from the 1.8e-8 relative difference between the projected
// electron and ion densities: with nu_ie fixed, the exchange is exactly conservative only for n_e =
// n_i. The drift difference u_e - u_i decays at nu_ei + nu_ie = 1.01 (measured 1.010, log-linear
// fit over 0 <= t <= 5) and the temperature difference T_e - T_i at 2 (nu_ei m_e + nu_ie m_i) /
// (m_e + m_i) = 0.0396 (measured 0.0396, fit over 2 <= t <= 5). From the M1 and M2ij moments of
// frames 0 and 1, with T_par = m (M2_xx / M0 - u_x^2) and T_perp = m (M2_yy + M2_zz) / (2 M0),
// T_perp - T_par at t_end is 4.4e-5 of its initial value for the electrons and 0.574 for the ions,
// against exp(-(nu_ee + nu_ei) t_end) = 4.5e-5 and exp(-(nu_ii + nu_ie) t_end) = 0.577: the
// anisotropy relaxes at half the LBO rates.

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

struct cross_relax_ctx {
  // Physical constants (using normalized code units).
  double mass_elc; // Electron mass.
  double mass_ion; // Ion mass.
  double charge_elc; // Electron charge.
  double charge_ion; // Ion charge.

  double n0; // Reference number density.
  double Te; // Electron temperature.
  double Ti; // Ion temperature.
  double alpha; // Ratio of perpendicular to parallel temperatures.
  double Te_par; // Parallel electron temperature.
  double Te_perp; // Perpendicular electron temperature.
  double Ti_par; // Parallel ion temperature.
  double Ti_perp; // Perpendicular ion temperature.
  double ue; // Electron drift velocity (x-direction).
  double ui; // Ion drift velocity (x-direction).
  double nu_ee; // Electron-electron collision frequency.
  double nu_ei; // Electron-ion collision frequency.
  double nu_ii; // Ion-ion collision frequency.
  double nu_ie; // Ion-electron collision frequency.

  // Derived physical quantities (using normalized code units).
  double vte; // Electron thermal velocity.
  double vti; // Ion thermal velocity.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  int Nvy; // Cell count (velocity space: vy-direction).
  int Nvz; // Cell count (velocity space: vz-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max_elc; // Electron domain boundary (velocity space: vx-direction).
  double vy_max_elc; // Electron domain boundary (velocity space: vy-direction).
  double vz_max_elc; // Electron domain boundary (velocity space: vz-direction).
  double vx_max_ion; // Ion domain boundary (velocity space: vx-direction).
  double vy_max_ion; // Ion domain boundary (velocity space: vy-direction).
  double vz_max_ion; // Ion domain boundary (velocity space: vz-direction).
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

struct cross_relax_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double mass_elc = 1.0; // Electron mass.
  double mass_ion = 100.0; // Ion mass.
  double charge_elc = -1.0; // Electron charge.
  double charge_ion = 1.0; // Ion charge.

  double n0 = 1.0; // Reference number density.
  double Te = 1.0; // Electron temperature.
  double Ti = 0.5; // Ion temperature.
  double alpha = 1.3; // Ratio of perpendicular to parallel temperatures.
  double Te_par = 3.0 * Te / (1.0 + 2.0 * alpha); // Parallel electron temperature.
  double Te_perp = alpha * Te_par; // Perpendicular electron temperature.
  double Ti_par = 3.0 * Ti / (1.0 + 2.0 * alpha); // Parallel ion temperature.
  double Ti_perp = alpha * Ti_par; // Perpendicular ion temperature.
  double nu_ee = 1.0; // Electron-electron collision frequency.
  double nu_ei = 1.0; // Electron-ion collision frequency.
  double nu_ii = 0.1; // Ion-ion collision frequency.
  double nu_ie = (mass_elc / mass_ion) * nu_ei; // Ion-electron collision frequency.

  // Derived physical quantities (using normalized code units).
  double vte = sqrt(Te / mass_elc); // Electron thermal velocity.
  double vti = sqrt(Ti / mass_ion); // Ion thermal velocity.
  double ue = 0.5 * vti; // Electron drift velocity (x-direction).
  double ui = 0.0; // Ion drift velocity (x-direction).

  // Simulation parameters.
  int Nx = 2; // Cell count (configuration space: x-direction).
  int Nvx = 8; // Cell count (velocity space: vx-direction).
  int Nvy = 8; // Cell count (velocity space: vy-direction).
  int Nvz = 8; // Cell count (velocity space: vz-direction).
  double Lx = 5.0; // Domain size (configuration space: x-direction).
  double vx_max_elc = 5.0 * vte; // Electron domain boundary (velocity space: vx-direction).
  double vy_max_elc = 5.0 * vte; // Electron domain boundary (velocity space: vy-direction).
  double vz_max_elc = 5.0 * vte; // Electron domain boundary (velocity space: vz-direction).
  double vx_max_ion = 5.0 * vti; // Ion domain boundary (velocity space: vx-direction).
  double vy_max_ion = 5.0 * vti; // Ion domain boundary (velocity space: vy-direction).
  double vz_max_ion = 5.0 * vti; // Ion domain boundary (velocity space: vz-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 5.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct cross_relax_ctx ctx = {
    .mass_elc = mass_elc,
    .mass_ion = mass_ion,
    .charge_elc = charge_elc,
    .charge_ion = charge_ion,
    .n0 = n0,
    .Te = Te,
    .Ti = Ti,
    .alpha = alpha,
    .Te_par = Te_par,
    .Te_perp = Te_perp,
    .Ti_par = Ti_par,
    .Ti_perp = Ti_perp,
    .ue = ue,
    .ui = ui,
    .nu_ee = nu_ee,
    .nu_ei = nu_ei,
    .nu_ii = nu_ii,
    .nu_ie = nu_ie,
    .vte = vte,
    .vti = vti,
    .Nx = Nx,
    .Nvx = Nvx,
    .Nvy = Nvy,
    .Nvz = Nvz,
    .Lx = Lx,
    .vx_max_elc = vx_max_elc,
    .vy_max_elc = vy_max_elc,
    .vz_max_elc = vz_max_elc,
    .vx_max_ion = vx_max_ion,
    .vy_max_ion = vy_max_ion,
    .vz_max_ion = vz_max_ion,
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
  struct cross_relax_ctx *app = ctx;
  double vx = xn[1], vy = xn[2], vz = xn[3];

  double n0 = app->n0;
  double mass = app->mass_elc;
  double vt_par_sq = app->Te_par / mass;
  double vt_perp_sq = app->Te_perp / mass;
  double u = app->ue;

  // Bi-Maxwellian: parallel direction v_x (drift u, T_par), perpendicular plane (v_y, v_z) (T_perp).
  double norm = n0 / (pow(2.0 * M_PI, 3.0 / 2.0) * vt_perp_sq * sqrt(vt_par_sq));
  double f =
    norm * exp(-(vx - u) * (vx - u) / (2.0 * vt_par_sq) - (vy * vy + vz * vz) / (2.0 * vt_perp_sq));

  // Set distribution function.
  fout[0] = f;
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;
  double vx = xn[1], vy = xn[2], vz = xn[3];

  double n0 = app->n0;
  double mass = app->mass_ion;
  double vt_par_sq = app->Ti_par / mass;
  double vt_perp_sq = app->Ti_perp / mass;
  double u = app->ui;

  // Bi-Maxwellian: parallel direction v_x (drift u, T_par), perpendicular plane (v_y, v_z) (T_perp).
  double norm = n0 / (pow(2.0 * M_PI, 3.0 / 2.0) * vt_perp_sq * sqrt(vt_par_sq));
  double f =
    norm * exp(-(vx - u) * (vx - u) / (2.0 * vt_par_sq) - (vy * vy + vz * vz) / (2.0 * vt_perp_sq));

  // Set distribution function.
  fout[0] = f;
}

void
evalNuEE(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  // Set collision frequency.
  fout[0] = app->nu_ee;
}

void
evalNuEI(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  // Set collision frequency.
  fout[0] = app->nu_ei;
}

void
evalNuII(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  // Set collision frequency.
  fout[0] = app->nu_ii;
}

void
evalNuIE(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct cross_relax_ctx *app = ctx;

  // Set collision frequency.
  fout[0] = app->nu_ie;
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

  struct cross_relax_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);
  int NVY = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvy);
  int NVZ = APP_ARGS_CHOOSE(app_args.vcells[2], ctx.Nvz);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons.
  struct gkyl_vlasov_kinetic_species elc = {
    .model_id = GKYL_MODEL_DEFAULT,
    .lower = {-ctx.vx_max_elc, -ctx.vy_max_elc, -ctx.vz_max_elc},
    .upper = {ctx.vx_max_elc, ctx.vy_max_elc, ctx.vz_max_elc},
    .cells = {NVX, NVY, NVZ},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalElcInit, .ctx_func = &ctx},
    .collisions =
      {
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalNuEE,
        .self_nu_ctx = &ctx,
        .num_cross_collisions = 1,
        .collide_with = {"ion"},
        .cross_nu = {evalNuEI},
        .cross_nu_ctx = {&ctx},
      },

    .correct =
      {.correct_all_moms = true, .iter_eps = 1.0e-12, .max_iter = 100, .use_last_converged = true},

    .num_diag_moments = 4,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2IJ, GKYL_F_MOMENT_LTE},
  };

  // Ions.
  struct gkyl_vlasov_kinetic_species ion = {
    .model_id = GKYL_MODEL_DEFAULT,
    .lower = {-ctx.vx_max_ion, -ctx.vy_max_ion, -ctx.vz_max_ion},
    .upper = {ctx.vx_max_ion, ctx.vy_max_ion, ctx.vz_max_ion},
    .cells = {NVX, NVY, NVZ},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalIonInit, .ctx_func = &ctx},
    .collisions =
      {
        .collision_id = GKYL_BGK_COLLISIONS,
        .self_nu = evalNuII,
        .self_nu_ctx = &ctx,
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
        .cross_nu = {evalNuIE},
        .cross_nu_ctx = {&ctx},
      },

    .correct =
      {.correct_all_moms = true, .iter_eps = 1.0e-12, .max_iter = 100, .use_last_converged = true},

    .num_diag_moments = 4,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2IJ, GKYL_F_MOMENT_LTE},
  };

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 3,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 2,
    .species =
      {
        {
          .name = "elc",
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = elc,
        },
        {
          .name = "ion",
          .charge = ctx.charge_ion,
          .mass = ctx.mass_ion,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = ion,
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

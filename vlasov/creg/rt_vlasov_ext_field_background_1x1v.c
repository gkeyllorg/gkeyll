// A held, nonuniform electron background driven by a static external electric field E_ext = E0
// sin(k x) along x, with kinetic electrons and the Maxwell field (1x1v). Electrons (vt = 0.01,
// lambda_D = 0.01, no ions) with the density n0 (1 + 0.5 cos(k x)), k = 1, are held about that
// state at rest, and start on it. The hold is derived with no electric force of the fields, so the
// external field, E_ext = E0 sin(k x) with E0 = 1e-4, acts on the electrons in full, for every
// type of species (derived with it, the hold of a kinetic species would cancel it for good, and
// that of a fluid would not). For a cold plasma every fluid element oscillates at its local plasma
// frequency about the displacement that shields the external field: u_x = (q / m) E_ext
// sin(omega_p(x) t) / omega_p(x), and the field of the electrons is E_x = -E_ext (1 -
// cos(omega_p(x) t)), with omega_p(x)^2 = omega_pe^2 (1 + 0.5 cos(k x)), so the total field is
// E_ext cos(omega_p(x) t). Thermal corrections are of the order of (k lambda_D)^2. The background
// is not neutral, and the Maxwell field does not see it: E_x starts at zero and follows the
// electron current through Ampere's law (explicit in the SSP-RK3 stages). LBO self-collisions at
// nu = 0.01 omega_pe act on the electrons, as in the PKPM test. The same problem with the other
// models and fields: rt_dg_5m_poisson_ext_pot_background_1x.c, rt_vp_ext_pot_background_1x1v.c,
// rt_pkpm_poisson_ext_pot_background_1x.c, rt_dg_5m_ext_field_background_1x.c.
//
// Figures of merit at t = 4 pi / omega_pe (64 x 16 cells, serendipity p2, velocity grid +-6 vt,
// 1281 steps, omega_pe dt = 0.0098): the cell averages of E_x differ from the cold local solution
// by 5.8e-3 in L2 and those of u_x by 1.0e-2. The density changes by at most 3.8e-4 of itself, the
// compression of the oscillation. A hold derived with the external force in it would cancel that
// force: the electrons would stay at rest.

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

struct langmuir_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double vt; // Thermal velocity.

  double n0; // Number density.
  double a_bg; // Relative amplitude of the density variation of the background.
  double E0; // Amplitude of the external electric field.
  double k; // Wavenumber.

  // Derived physical quantities (using normalized code units).
  double omega_pe; // Plasma frequency.
  double nu_ee; // Electron-electron collision frequency.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: vx-direction).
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

struct langmuir_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.

  double vt = 0.01; // Thermal velocity.
  double n0 = 1.0; // Number density.
  double a_bg = 0.5; // Relative amplitude of the density variation of the background.
  double E0 = 1.0e-4; // Amplitude of the external electric field.
  double k = 1.0; // Wavenumber.

  // Derived physical quantities (using normalized code units).
  double omega_pe = sqrt(n0 * charge_elc * charge_elc / (epsilon0 * mass_elc)); // Plasma frequency.
  double nu_ee = 0.01 * omega_pe; // Electron-electron collision frequency.

  // Simulation parameters.
  int Nx = 64; // Cell count (configuration space: x-direction).
  int Nvx = 16; // Cell count (velocity space: vx-direction).
  double Lx = 2.0 * pi / k; // Domain size (configuration space: x-direction).
  double vx_max = 6.0 * vt; // Domain boundary (velocity space: vx-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 0.5; // CFL coefficient.

  double t_end = 4.0 * pi / omega_pe; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct langmuir_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .vt = vt,
    .n0 = n0,
    .a_bg = a_bg,
    .E0 = E0,
    .k = k,
    .omega_pe = omega_pe,
    .nu_ee = nu_ee,
    .Nx = Nx,
    .Nvx = Nvx,
    .Lx = Lx,
    .vx_max = vx_max,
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

// Maxwellian of the electrons with the density of the background and the flow velocity ux.
static double
elc_maxwellian(const struct langmuir_ctx *app, double x, double vx, double ux)
{
  double pi = app->pi;
  double vt = app->vt;
  double n0 = app->n0;
  double a_bg = app->a_bg;
  double k = app->k;

  double n = n0 * (1.0 + a_bg * cos(k * x)); // Number density.

  return n / sqrt(2.0 * pi * vt * vt) * exp(-(vx - ux) * (vx - ux) / (2.0 * vt * vt));
}

// Background of the electrons: a density that varies along x, at rest, with a uniform temperature.
void
evalElcBackground(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct langmuir_ctx *app = ctx;
  double x = xn[0], vx = xn[1];

  // Set distribution function.
  fout[0] = elc_maxwellian(app, x, vx, 0.0);
}

void
evalElcNu(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct langmuir_ctx *app = ctx;

  double nu_ee = app->nu_ee;

  // Set electron-electron collision frequency.
  fout[0] = nu_ee;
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
  struct langmuir_ctx *app = ctx;
  double x = xn[0];

  double E0 = app->E0;
  double k = app->k;

  // Set external electric and magnetic fields: E_ext = E0 sin(k x) along x.
  fout[0] = E0 * sin(k * x);
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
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

  struct langmuir_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons.
  struct gkyl_vlasov_kinetic_species elc = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalElcBackground, .ctx_func = &ctx},
    // The electrons are held about their background.
    .background = {.proj_id = GKYL_PROJ_FUNC, .func = evalElcBackground, .ctx_func = &ctx},

    .collisions = {.collision_id = GKYL_LBO_COLLISIONS, .self_nu = evalElcNu, .self_nu_ctx = &ctx},

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Field: the Maxwell field, which starts at zero, and the external electric field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .ext_em = evalExternalFieldInit,
    .ext_em_ctx = &ctx,
  };

  // Vlasov-Maxwell app.
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 1,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},

    .num_species = 1,
    .species =
      {
        {
          .name = "elc",
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = elc,
        },
      },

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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

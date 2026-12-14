// A held, nonuniform electron background driven by a static external scalar potential phi_ext =
// (E0 / k) cos(k x), with the PKPM system of equations and the Poisson field (1x, normalized
// parallel velocity w = v_par/xi). Electrons (vt = 0.01, lambda_D = 0.01, no ions) with the
// density n0 (1 + 0.5 cos(k x)), k = 1, are held about that state at rest, and start on it. The
// hold is derived with no electric force of the fields, so the external field, E_ext = E0 sin(k x)
// with E0 = 1e-4, acts on the electrons in full, for every type of species (derived with it, the
// hold of a kinetic species would cancel it for good, and that of a fluid would not). For a cold
// plasma every fluid element oscillates at its local plasma frequency about the displacement that
// shields the external field: u_x = (q / m) E_ext sin(omega_p(x) t) / omega_p(x), and the field of
// the electrons is E_x = -E_ext (1 - cos(omega_p(x) t)), with omega_p(x)^2 = omega_pe^2 (1 + 0.5
// cos(k x)), so the total field is E_ext cos(omega_p(x) t). Thermal corrections are of the order
// of (k lambda_D)^2. The potential of the electrons is solved from their departure from the
// background; the coupling is the kick-drift-kick split, whose kicks take E = -grad(phi + phi_ext)
// (cfl_frac = 0.2). A uniform external magnetic field along x gives PKPM its field direction; LBO
// self-collisions at nu = 0.01 omega_pe act on the electrons. The same problem with the other
// models and fields: rt_dg_5m_poisson_ext_pot_background_1x.c, rt_vp_ext_pot_background_1x1v.c,
// rt_dg_5m_ext_field_background_1x.c, rt_vlasov_ext_field_background_1x1v.c.
//
// Figures of merit at t = 4 pi / omega_pe (64 x 16 cells, 248 steps, omega_pe dt = 0.051): the
// cell averages of the field of the electrons, -grad(phi), differ from the cold local solution by
// 5.9e-3 in L2 and those of u_x by 1.0e-2. The density changes by at most 3.8e-4 of itself, the
// compression of the oscillation.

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
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double vt; // Thermal velocity.
  double B0; // Magnetic field along x (sets the field direction b).
  double n0; // Number density.
  double a_bg; // Relative amplitude of the density variation of the background.
  double E0; // Amplitude of the external electric field.
  double k; // Wavenumber.

  // Derived physical quantities (using normalized code units).
  double omega_pe; // Plasma frequency.
  double nu_ee; // Electron-electron collision frequency.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: normalized parallel velocity w).
  double Lx; // Domain size (configuration space: x-direction).
  double vx_max; // Domain boundary (velocity space: w = v_par/xi).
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
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.

  double vt = 0.01; // Thermal velocity.
  double B0 = 1.0; // Magnetic field along x (sets the field direction b).
  double n0 = 1.0; // Number density.
  double a_bg = 0.5; // Relative amplitude of the density variation of the background.
  double E0 = 1.0e-4; // Amplitude of the external electric field.
  double k = 1.0; // Wavenumber.

  // Derived physical quantities (using normalized code units).
  double omega_pe = sqrt(n0 * charge_elc * charge_elc / (epsilon0 * mass_elc)); // Plasma frequency.
  double nu_ee = 0.01 * omega_pe; // Electron-electron collision frequency.

  // Simulation parameters.
  int Nx = 64; // Cell count (configuration space: x-direction).
  int Nvx = 16; // Cell count (velocity space: normalized parallel velocity w).
  double Lx = 2.0 * pi / k; // Domain size (configuration space: x-direction).
  double vx_max = 6.0; // Domain boundary (velocity space: w = v_par/xi).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.2; // CFL coefficient.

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
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .vt = vt,
    .B0 = B0,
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

void
evalElcDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct langmuir_ctx *app = ctx;
  double w = xn[1];

  double pi = app->pi;

  double F = exp(-0.5 * w * w) / sqrt(2.0 * pi); // Normalized Maxwellian in w = v_par/xi.

  // Set normalized electron distribution functions [F, G] (G = (T_perp/T) F = F).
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

// Fluid background of the electrons: a density that varies along x, at rest, with a uniform
// temperature.
void
evalElcFluidBackground(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct langmuir_ctx *app = ctx;
  double x = xn[0];

  double mass_elc = app->mass_elc;
  double vt = app->vt;
  double n0 = app->n0;
  double a_bg = app->a_bg;
  double k = app->k;

  double n = n0 * (1.0 + a_bg * cos(k * x)); // Electron number density.

  // Set electron fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = mass_elc * n;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 1.5 * n * mass_elc * vt * vt;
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
evalExtPotInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct langmuir_ctx *app = ctx;
  double x = xn[0];

  double E0 = app->E0;
  double k = app->k;

  // Set external potentials [phi, A_x, A_y, A_z]: E_ext = -grad(phi) = E0 sin(k x).
  fout[0] = (E0 / k) * cos(k * x);
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
}

void
evalExternalFieldInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct langmuir_ctx *app = ctx;

  double B0 = app->B0;

  // Set external electric and magnetic fields.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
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

  struct langmuir_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons.
  struct gkyl_vlasov_kinetic_species elc_kinetic = {
    .lower = {-ctx.vx_max},
    .upper = {ctx.vx_max},
    .cells = {NVX},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalElcDistInit, .ctx_func = &ctx},
    // The electrons are held about their background: the normalized Maxwellian here, the fluid
    // background in the fluid block.
    .background = {.proj_id = GKYL_PROJ_FUNC, .func = evalElcDistInit, .ctx_func = &ctx},

    .collisions = {.collision_id = GKYL_LBO_COLLISIONS, .self_nu = evalElcNu, .self_nu_ctx = &ctx},
  };

  struct gkyl_vlasov_fluid_species elc_fluid = {
    .init = evalElcFluidBackground,
    .ctx = &ctx,
    .background = evalElcFluidBackground,
    .background_ctx = &ctx,
    .eval_on_nodes = true,
  };

  // Field: the electrostatic potential of the departure of the electrons from their background, with the external potential,
  // and the static external magnetic field that sets b.
  struct gkyl_vlasov_field field = {
    .field_id = GKYL_FIELD_PHI,
    .epsilon0 = ctx.epsilon0,

    .poisson_bcs = {.lo_type = {GKYL_POISSON_PERIODIC}, .up_type = {GKYL_POISSON_PERIODIC}},

    .external_potentials = evalExtPotInit,
    .external_potentials_ctx = &ctx,

    .ext_em = evalExternalFieldInit,
    .ext_em_ctx = &ctx,
  };

  // PKPM app.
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
          .type = GKYL_SPECIES_PKPM,
          .kinetic = elc_kinetic,
          .fluid = elc_fluid,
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

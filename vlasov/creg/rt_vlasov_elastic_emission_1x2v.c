// Elastic backscattering of electrons from a wall (Vlasov, 1x2v, no field). A uniform Maxwellian
// (density 1, temperature 1, at rest) streams freely between a specular wall at x = 0 and an
// emitting wall at x = Lx that reflects each electron specularly with the energy-dependent
// probability of Cazaux (2012, doi:10.1063/1.3691956), Y = ((1 - sqrt G)/(1 + sqrt G))^2 with
// G = 1 + (E_F + phi)/E, E = m v^2/2, E_F = 7 and phi = 4.5 (in units of the temperature). Both
// reflections conserve the energy, so an electron of speed |v_x| hits the emitting wall m or m + 1
// times by t, m = floor(|v_x| t/(2 Lx)), and the surviving fraction is
//   N(t)/N(0) = int f0 [(1 - r) Y^m + r Y^(m + 1)] d^2v / int f0 d^2v, r = |v_x| t/(2 Lx) - m.
// At t_end = 3 the integrated M0 gives N/N(0) = 0.4615, against 0.4622 from the formula evaluated
// by Gauss-Legendre quadrature over the velocity box, and it stays within 1.2e-3 of the formula
// over the run. The emitted distribution (elc_bc_up_<frame>.gkyl) is written at every frame.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_bc_emission.h>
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

struct elastic_emission_ctx {
  // Physical constants (using normalized code units).
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double n0; // Reference number density.
  double T0; // Reference temperature.

  // Elastic backscattering (Cazaux), energies in units of the temperature.
  double E_F; // Fermi energy of the wall.
  double phi; // Work function of the wall.

  // Derived physical quantities (using normalized code units).
  double vt; // Thermal velocity.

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

struct elastic_emission_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.

  double n0 = 1.0; // Reference number density.
  double T0 = 1.0; // Reference temperature.

  // Elastic backscattering (Cazaux), energies in units of the temperature.
  double E_F = 7.0; // Fermi energy of the wall.
  double phi = 4.5; // Work function of the wall.

  // Derived physical quantities (using normalized code units).
  double vt = sqrt(T0 / mass_elc); // Thermal velocity.

  // Simulation parameters.
  int Nx = 16; // Cell count (configuration space: x-direction).
  int Nvx = 16; // Cell count (velocity space: vx-direction).
  int Nvy = 16; // Cell count (velocity space: vy-direction).
  double Lx = 1.0; // Domain size (configuration space: x-direction).
  double vx_max = 6.0 * vt; // Domain boundary (velocity space: vx-direction).
  double vy_max = 6.0 * vt; // Domain boundary (velocity space: vy-direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 3.0; // Final simulation time.
  int num_frames = 3; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct elastic_emission_ctx ctx = {
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .n0 = n0,
    .T0 = T0,
    .E_F = E_F,
    .phi = phi,
    .vt = vt,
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
evalDensityInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct elastic_emission_ctx *app = ctx;

  double n0 = app->n0;

  // Set number density.
  fout[0] = n0;
}

void
evalTempInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct elastic_emission_ctx *app = ctx;

  double T0 = app->T0;

  // Set isotropic temperature.
  fout[0] = T0;
}

void
evalVDriftInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // Set drift velocity.
  fout[0] = 0.0;
  fout[1] = 0.0;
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

  struct elastic_emission_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);
  int NVY = APP_ARGS_CHOOSE(app_args.vcells[1], ctx.Nvy);

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Elastic backscattering at the wall, with no inelastic (secondary) emission. The model takes
  // the unit charge that converts m v^2 / 2 to the energy unit of E_F and phi; with energies in
  // units of the temperature and T0 = 1 in code units, that charge is 1.
  struct gkyl_emission_elastic_model *elastic_model =
    gkyl_emission_elastic_cazaux_new(1.0, ctx.E_F, ctx.phi, app_args.use_gpu);
  struct gkyl_bc_emission_ctx *emission =
    gkyl_bc_emission_new(0, 0.0, true, 0, 0, elastic_model, 0);

  // Electrons.
  struct gkyl_vlasov_kinetic_species elc = {
    .model_id = GKYL_MODEL_DEFAULT,
    .lower = {-ctx.vx_max, -ctx.vy_max},
    .upper = {ctx.vx_max, ctx.vy_max},
    .cells = {NVX, NVY},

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
      },

    .bcx =
      {
        .lower = {.type = GKYL_SPECIES_REFLECT},
        .upper = {.type = GKYL_SPECIES_EMISSION, .aux_ctx = emission},
      },

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Vlasov app (no field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 2,
    .lower = {0.0},
    .upper = {ctx.Lx},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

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
  gkyl_bc_emission_release(emission);
  gkyl_emission_elastic_model_release(elastic_model);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

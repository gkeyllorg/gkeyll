// Generalized Brio-Wu Riemann problem with two DG ten-moment fluids and the Maxwell field of the
// Vlasov app (1x), the counterpart of moments/creg/rt_10m_riem.c. The initial conditions follow
// entry JE4 of Ammar's Simulation Journal
// (https://ammar-hakim.org/sj/je/je4/je4-twofluid-shock.html), adapted from Section 7.1 of A.
// Hakim, J. Loverich and U. Shumlak (2006), "A high resolution wave propagation scheme for ideal
// Two-Fluid plasma equations", Journal of Computational Physics 219 (1): 418-442: m_i / m_e =
// 1836.2, c = 1, isotropic pressure tensors, and the ion skin depth equal to the width of [0, 1],
// the interval of the original problem, with the jump at x = 0.5. The domain extends 5 beyond it
// on each side (as in rt_dg_5m_riem_1x.c): a light signal from the jump that reaches a copy edge
// returns to [0, 1] no earlier than t = 10.5, after the end of the run. The fluid-field coupling
// is the staggered operator split with the implicit fluid-Maxwell source step, followed at the
// nodes by the rotation of the pressure tensors in the magnetic field and their relaxation to
// isotropy at the rate k0 sqrt(p / rho) with k0 = 5 (exponential integrating factor).
//
// The fluids use the Roe flux of the Riemann solver (rp_type) with the vertex positivity limiter,
// and the field the central flux plus a quarter of the upwind penalty of its Riemann solver
// (upwind_tau = 0.25), with no slope limiter.
//
// Figures of merit at t = 10 (2048 cells, serendipity p1, 6209 steps), from the cell averages of
// the whole domain: the ion density lies between 0.1224 and 1.0205, p_xx of the electrons between
// 4.76e-6 and 5.55e-5, and B_y between -0.00681 and 0.00300. Against the finite-volume counterpart
// on the same domain at 32768 cells (converged values 0.1224 and 1.0207, 4.76e-6 and 5.55e-5,
// -0.00681 and 0.00301), the relative L1 differences on [0, 1] are 5.0e-3 in the ion density,
// 1.4e-2 in the ion velocity, 3.3e-3 and 7.2e-3 in p_xx of the electrons and the ions, and 4.2e-3
// in B_y; the finite-volume solver at 2048 cells has 8.0e-3, 2.5e-2, 5.1e-3, 1.2e-2 and 4.4e-3.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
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

struct riem_ctx {
  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_ion; // Proton mass.
  double charge_ion; // Proton charge.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double rhol_ion; // Left ion mass density.
  double rhor_ion; // Right ion mass density.
  double pl; // Left electron/ion pressure.
  double pr; // Right electron/ion pressure.

  double Bx; // Total magnetic field (x-direction).
  double Bzl; // Left total magnetic field (z-direction).
  double Bzr; // Right total magnetic field (z-direction).

  double k0; // Closure parameter (relaxation to isotropy at the rate k0 sqrt(p / rho)).

  // Derived physical quantities (using normalized code units).
  double rhol_elc; // Left electron mass density.
  double rhor_elc; // Right electron mass density.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  double x_ext; // Extent beyond [0, 1] on each side (configuration space: x-direction).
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

struct riem_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_ion = 1.0; // Proton mass.
  double charge_ion = 1.0; // Proton charge.
  double mass_elc = 1.0 / 1836.2; // Electron mass.
  double charge_elc = -1.0; // Electron charge.

  double rhol_ion = 1.0; // Left ion mass density.
  double rhor_ion = 0.125; // Right ion mass density.
  double pl = 5.0e-5; // Left electron/ion pressure.
  double pr = 5.0e-6; // Right electron/ion pressure.

  double Bx = 0.75e-2; // Total magnetic field (x-direction).
  double Bzl = 1.0e-2; // Left total magnetic field (z-direction).
  double Bzr = -1.0e-2; // Right total magnetic field (z-direction).

  double k0 = 5.0; // Closure parameter.

  // Derived physical quantities (using normalized code units).
  double rhol_elc = rhol_ion * mass_elc / mass_ion; // Left electron mass density.
  double rhor_elc = rhor_ion * mass_elc / mass_ion; // Right electron mass density.

  // Simulation parameters.
  int Nx = 2048; // Cell count (configuration space: x-direction).
  double x_ext = 5.0; // Extent beyond [0, 1] on each side (configuration space: x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 10.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = 100; // Number of times to calculate field energy.
  int integrated_mom_calcs = 100; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct riem_ctx ctx = {
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .rhol_ion = rhol_ion,
    .rhor_ion = rhor_ion,
    .pl = pl,
    .pr = pr,
    .Bx = Bx,
    .Bzl = Bzl,
    .Bzr = Bzr,
    .k0 = k0,
    .rhol_elc = rhol_elc,
    .rhor_elc = rhor_elc,
    .Nx = Nx,
    .x_ext = x_ext,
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
  struct riem_ctx *app = ctx;
  double x = xn[0];

  double rhol = app->rhol_elc;
  double rhor = app->rhor_elc;
  double pl = app->pl;
  double pr = app->pr;

  double rho = 0.0;
  double p = 0.0;

  if (x < 0.5) {
    rho = rhol; // Mass density (left).
    p = pl; // Pressure (left).
  } else {
    rho = rhor; // Mass density (right).
    p = pr; // Pressure (right).
  }

  // Set mass density, momentum density and second moment (isotropic, at rest).
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = p;
  fout[8] = 0.0;
  fout[9] = p;
}

void
evalIonInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct riem_ctx *app = ctx;
  double x = xn[0];

  double rhol = app->rhol_ion;
  double rhor = app->rhor_ion;
  double pl = app->pl;
  double pr = app->pr;

  double rho = 0.0;
  double p = 0.0;

  if (x < 0.5) {
    rho = rhol; // Mass density (left).
    p = pl; // Pressure (left).
  } else {
    rho = rhor; // Mass density (right).
    p = pr; // Pressure (right).
  }

  // Set mass density, momentum density and second moment (isotropic, at rest).
  fout[0] = rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = p;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = p;
  fout[8] = 0.0;
  fout[9] = p;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct riem_ctx *app = ctx;
  double x = xn[0];

  double Bx = app->Bx;
  double Bzl = app->Bzl;
  double Bzr = app->Bzr;

  double Bz = 0.0;

  if (x < 0.5) {
    Bz = Bzl; // Total magnetic field (z-direction, left).
  } else {
    Bz = Bzr; // Total magnetic field (z-direction, right).
  }

  // Set electric field.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  // Set magnetic field.
  fout[3] = Bx;
  fout[4] = 0.0;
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

  struct riem_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .upwind_tau = 0.25,

    .init = evalFieldInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_FIELD_COPY}, .upper = {.type = GKYL_FIELD_COPY}},
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electron/ion equations (Roe fluxes).
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_ten_moment_inp ten_moment_inp = {
    .k0 = ctx.k0,
    .rp_type = WV_TEN_MOMENT_RP_ROE,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_ten_moment = gkyl_wv_ten_moment_inew(&ten_moment_inp);
  struct gkyl_wv_eqn *ion_ten_moment = gkyl_wv_ten_moment_inew(&ten_moment_inp);

  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_ten_moment,
    .init = evalElcInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  struct gkyl_vlasov_fluid_species ion = {
    .equation = ion_ten_moment,
    .init = evalIonInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
  };

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 0,
    .lower = {-ctx.x_ext},
    .upper = {1.0 + ctx.x_ext},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}}},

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
  gkyl_wv_eqn_release(elc_ten_moment);
  gkyl_wv_eqn_release(ion_ten_moment);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// Gyration and relaxation of the pressure tensor of a uniform DG ten-moment electron fluid at rest
// in the uniform magnetic field B = B0 z of the Maxwell field of the Vlasov app (1x, periodic). The
// fluid carries no current, so E stays zero and B constant, and the sources of the implicit source
// step at the nodes are the whole evolution: the pressure tensor rotates with the gyration of the
// electrons, and relaxes to isotropy at the rate nu = k0 sqrt(p / rho) with p = tr(p) / 3 (constant
// in time). With a = (p_xx - p_yy) / 2, the exact solution from p_xy = 0 is
//   a(t) = a0 exp(-nu t) cos(2 Omega t),  p_xy(t) = a0 exp(-nu t) sin(2 Omega t),
// with Omega = |q| B0 / m (the electrons gyrate counter-clockwise about z), while p_zz - p (and
// likewise p_xx + p_yy - 2 p) decays as exp(-nu t) and the trace is constant. The source step
// rotates by the implicit midpoint (Cayley) rule, a phase error of (Omega dt)^2 / 12 per unit
// phase, and relaxes exactly.
//
// Figures of merit at t = 4 (2 cells, serendipity p1, 48 steps): the amplitude sqrt(a^2 + p_xy^2)
// equals a0 exp(-nu t) = 0.18394 to 1.3e-6 and the trace is constant to 2e-14, with p_xz = p_yz =
// p_zz - p = 0; p_xy = 0.18211 (exact 0.18198) and a = -0.02587 (exact -0.02676), a phase lag of
// 4.92e-3 of 2 Omega t = 8. At steps of the same size the amplitude is exact to round-off and the
// lag grows by the Cayley lag of the step, 2 Omega h - 4 atan(Omega h / 2) (4.94e-3 summed over the
// steps of the run); the changes of the step, at which the time-centred pressure tensor
// interpolates its rotation over the step, move the amplitude by at most 1.3e-5 and the lag by
// -1.3e-5 in all.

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

struct gyro_relax_ctx {
  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.

  double rho; // Mass density.
  double pxx; // Pressure tensor (xx-component).
  double pyy; // Pressure tensor (yy-component).
  double pzz; // Pressure tensor (zz-component).
  double B0; // Magnetic field (z-direction).
  double k0; // Closure parameter (relaxation to isotropy at the rate k0 sqrt(p / rho)).

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  double Lx; // Domain size (x-direction).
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

struct gyro_relax_ctx
create_ctx(void)
{
  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.

  double rho = 1.0; // Mass density.
  double pxx = 1.5; // Pressure tensor (xx-component).
  double pyy = 0.5; // Pressure tensor (yy-component).
  double pzz = 1.0; // Pressure tensor (zz-component).
  double B0 = 1.0; // Magnetic field (z-direction).
  double k0 = 0.25; // Closure parameter.

  // Simulation parameters.
  int Nx = 2; // Cell count (x-direction).
  double Lx = 1.0; // Domain size (x-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 0.9; // CFL coefficient.

  double t_end = 4.0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct gyro_relax_ctx ctx = {
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .rho = rho,
    .pxx = pxx,
    .pyy = pyy,
    .pzz = pzz,
    .B0 = B0,
    .k0 = k0,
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
  struct gyro_relax_ctx *app = ctx;

  // Set mass density, momentum density (at rest) and second moment (anisotropic, p_xy = 0).
  fout[0] = app->rho;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = app->pxx;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = app->pyy;
  fout[8] = 0.0;
  fout[9] = app->pzz;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gyro_relax_ctx *app = ctx;

  // Set electric field.
  fout[0] = 0.0;
  fout[1] = 0.0;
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

  struct gyro_relax_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,

    .init = evalFieldInit,
    .ctx = &ctx,
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electron equations (Roe fluxes).
  // Created after the communicator: on GPUs under MPI the communicator selects this rank's
  // device, where the equation's device copy must live.
  struct gkyl_wv_eqn *elc_ten_moment = gkyl_wv_ten_moment_inew(&(struct gkyl_wv_ten_moment_inp){
    .k0 = ctx.k0,
    .rp_type = WV_TEN_MOMENT_RP_ROE,
    .use_gpu = app_args.use_gpu,
  });

  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_ten_moment,
    .init = evalElcInit,
    .ctx = &ctx,
  };

  // Vlasov app (fluid and field).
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
    .species =
      {
        {
          .name = "elc",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_elc,
          .mass = ctx.mass_elc,
          .fluid = elc,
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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

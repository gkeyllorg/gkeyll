// Standing mode in an annular waveguide with the Maxwell solver on a mapped grid (2x). The grid (r,
// theta) on [2, 5] x [0, 2 pi] is mapped by mapc2p to the annulus in the plane, with perfectly
// conducting walls at r = 2 and r = 5 and theta periodic, and carries the m = 2 TM mode E_z = R(r)
// cos(2 theta), R a combination of Bessel functions of order 2 vanishing at both walls, at
// frequency 1.19319; the fields are the Cartesian components (E_x, E_y, E_z, B_x, B_y, B_z). It is
// advanced for two periods, after which the field must coincide with its initial state.
// Discontinuous Galerkin counterpart of rt_maxwell_annular_wg (finite volume, same mode). After two
// periods the field returns to its initial state to 5.2e-5 in the relative L2 norm (each cell
// weighted by its area), with the energy conserved to 6.6e-6. The initial energy is that of the
// mode, (pi/2) int_2^5 R^2 r dr, to 6.6e-11. On twice the cells in each direction the finite-volume
// counterpart returns to its initial state to 2.4e-2.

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

struct annular_wg_ctx {
  double pi; // Pi.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.

  double w_mode; // Frequency of wave mode.
  int bessel_order; // Bessel function order.
  double a_coeff; // Bessel function coefficient (first kind).
  double b_coeff; // Bessel function coefficient (second kind).
  double t_period; // Time period of wave mode.

  int Nr; // Cell count (radial direction).
  int Ntheta; // Cell count (angular direction).
  double Lr; // Domain size (radial direction).
  double Ltheta; // Domain size (angular direction).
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

struct annular_wg_ctx
create_ctx(void)
{
  double pi = M_PI; // Pi.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.

  double w_mode = 1.19318673737701; // Frequency of wave mode.
  int bessel_order = 2; // Bessel function order.
  double a_coeff = 1.0; // Bessel function coefficient (first kind).
  double b_coeff = 0.9904672582498093; // Bessel function coefficient (second kind).
  double t_period = 2.0 * pi / w_mode; // Time period of wave mode.

  int Nr = 16; // Cell count (radial direction).
  int Ntheta = 96; // Cell count (angular direction).
  double Lr = 3.0; // Domain size (radial direction).
  double Ltheta = 2.0 * pi; // Domain size (angular direction).
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 2.0 * t_period; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct annular_wg_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .w_mode = w_mode,
    .bessel_order = bessel_order,
    .a_coeff = a_coeff,
    .b_coeff = b_coeff,
    .t_period = t_period,
    .Nr = Nr,
    .Ntheta = Ntheta,
    .Lr = Lr,
    .Ltheta = Ltheta,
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
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct annular_wg_ctx *app = ctx;
  // Physical coordinates (x, y): cos(2 theta) = (x^2 - y^2)/r^2.
  double x = xn[0], y = xn[1];
  double r2 = x * x + y * y, r = sqrt(r2);

  double w_mode = app->w_mode;
  int bessel_order = app->bessel_order;
  double a_coeff = app->a_coeff;
  double b_coeff = app->b_coeff;

  double Ez_radial =
    (a_coeff * jn(bessel_order, r * w_mode)) + (b_coeff * yn(bessel_order, r * w_mode));

  // Set fields and correction potentials.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = Ez_radial * (x * x - y * y) / r2;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  double r = zc[0], theta = zc[1];

  // Set physical coordinates (x, y) from computational coordinates (r, theta).
  xp[0] = r * cos(theta);
  xp[1] = r * sin(theta);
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

  struct annular_wg_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);

  // Field (Maxwell).
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,
    .bcx = {.lower = {.type = GKYL_FIELD_PEC_WALL}, .upper = {.type = GKYL_FIELD_PEC_WALL}},
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Vlasov app (field only).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {2.0, 0.0},
    .upper = {2.0 + ctx.Lr, ctx.Ltheta},
    .cells = {NR, NTHETA},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .mapc2p = mapc2p,
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
          },
      },

    .num_species = 0,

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

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

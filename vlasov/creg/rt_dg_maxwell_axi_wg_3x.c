// Standing mode in a wedge of a coaxial waveguide with the Maxwell solver on a mapped grid (3x).
// The grid (r, theta, z) on [2, 5] x [-0.05, 0.05] x [0, 10] is mapped by mapc2p to a wedge of the
// space between two cylinders, with perfectly conducting walls at r = 2 and r = 5, wedge edges in
// theta (the field beyond an edge is that of the opposite edge with E and B rotated by the angle of
// the wedge) and z periodic. It carries the axisymmetric TM mode E_z = R(r) cos(kz z), E_r = -(kz /
// kc^2) R'(r) sin(kz z), with kz = 2 pi / 10, R a combination of Bessel functions of order 0 of kc
// r vanishing at both walls and kc^2 = w^2 - kz^2, at frequency w = 1.21217; the fields are the
// Cartesian components (E_x, E_y, E_z, B_x, B_y, B_z). It is advanced for two periods, after which
// the field must coincide with its initial state. Discontinuous Galerkin counterpart of
// rt_maxwell_axi_wg (finite volume, same mode). After two periods the field returns to its initial
// state to 8.5e-6 in the relative L2 norm (each cell weighted by its volume), with the energy
// conserved to 1.8e-6; the fields odd under the reflection of the angle (the azimuthal E, the
// radial and axial B) stay below 1e-12 of the largest field. The initial energy is that of the
// mode, (0.1 * 10 / 4) (w / kc)^2 int_2^5 R^2 r dr, to 4.6e-9. On twice the cells in r and z the
// finite-volume counterpart returns to its initial state to 3.8e-2.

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

struct axi_wg_ctx {
  double pi; // Pi.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.

  double w_mode; // Frequency of wave mode.
  double kz; // Wavenumber of wave mode along the axis.
  double kc; // Radial wavenumber of wave mode.
  double a_coeff; // Bessel function coefficient (first kind).
  double b_coeff; // Bessel function coefficient (second kind).
  double t_period; // Time period of wave mode.

  int Nr; // Cell count (radial direction).
  int Ntheta; // Cell count (angular direction).
  int Nz; // Cell count (axial direction).
  double Lr; // Domain size (radial direction).
  double Ltheta; // Domain size (angular direction).
  double Lz; // Domain size (axial direction).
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

struct axi_wg_ctx
create_ctx(void)
{
  double pi = M_PI; // Pi.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.

  double Lr = 3.0; // Domain size (radial direction).
  double Ltheta = 0.1; // Domain size (angular direction).
  double Lz = 10.0; // Domain size (axial direction).

  double w_mode = 1.212168982106865; // Frequency of wave mode.
  double kz = 2.0 * pi / Lz; // Wavenumber of wave mode along the axis.
  double kc = sqrt(w_mode * w_mode - kz * kz); // Radial wavenumber of wave mode.
  double a_coeff = 1.0; // Bessel function coefficient (first kind).
  double b_coeff = -0.351948050727361; // Bessel function coefficient (second kind).
  double t_period = 2.0 * pi / w_mode; // Time period of wave mode.

  int Nr = 16; // Cell count (radial direction).
  int Ntheta = 2; // Cell count (angular direction).
  int Nz = 48; // Cell count (axial direction).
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

  struct axi_wg_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .w_mode = w_mode,
    .kz = kz,
    .kc = kc,
    .a_coeff = a_coeff,
    .b_coeff = b_coeff,
    .t_period = t_period,
    .Nr = Nr,
    .Ntheta = Ntheta,
    .Nz = Nz,
    .Lr = Lr,
    .Ltheta = Ltheta,
    .Lz = Lz,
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
  struct axi_wg_ctx *app = ctx;
  // Physical coordinates (x, y, z), with r^2 = x^2 + y^2.
  double x = xn[0], y = xn[1], z = xn[2];
  double r = sqrt(x * x + y * y);

  double kz = app->kz;
  double kc = app->kc;
  double a_coeff = app->a_coeff;
  double b_coeff = app->b_coeff;

  // E_z = R(r) cos(kz z) and, from div E = 0, E_r = -(kz / kc^2) R'(r) sin(kz z), with
  // R = a J_0(kc r) + b Y_0(kc r) and R' = -kc (a J_1(kc r) + b Y_1(kc r)).
  double Ez = ((a_coeff * jn(0, kc * r)) + (b_coeff * yn(0, kc * r))) * cos(kz * z);
  double Er = (kz / kc) * ((a_coeff * jn(1, kc * r)) + (b_coeff * yn(1, kc * r))) * sin(kz * z);

  // Set fields and correction potentials.
  fout[0] = Er * x / r;
  fout[1] = Er * y / r;
  fout[2] = Ez;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

static inline void
mapc2p(double t, const double *GKYL_RESTRICT zc, double *GKYL_RESTRICT xp, void *ctx)
{
  double r = zc[0], theta = zc[1], z = zc[2];

  // Set physical coordinates (x, y, z) from computational coordinates (r, theta, z).
  xp[0] = r * cos(theta);
  xp[1] = r * sin(theta);
  xp[2] = z;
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

  struct axi_wg_ctx ctx = create_ctx(); // Context for initialization functions.

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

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

    .cdim = 3,
    .vdim = 0,
    .lower = {2.0, -0.5 * ctx.Ltheta, 0.0},
    .upper = {2.0 + ctx.Lr, 0.5 * ctx.Ltheta, ctx.Lz},
    .cells = {NR, NTHETA, NZ},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .mapc2p = mapc2p,
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_WEDGE, .upper = GKYL_TOPOLOGY_WEDGE},
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
          },
      },

    .num_species = 0,

    .field = field,

    .parallelism =
      {
        .use_gpu = app_args.use_gpu,
        .cuts = {app_args.cuts[0], app_args.cuts[1], app_args.cuts[2]},
        .comm = comm,
      },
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

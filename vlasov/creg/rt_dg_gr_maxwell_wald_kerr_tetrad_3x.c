// Wald's stationary magnetosphere of a Kerr black hole with the general-relativistic Maxwell solver
// (3x). Cartesian Kerr-Schild geometry of a spacetime object with M = 1 and a = 0.95 M; the field
// A = (B_0/2) (psi + 2 a eta) of the axial and time Killing vectors psi and eta, uniform with
// B_0 = 1 along z at infinity, is an exact stationary vacuum solution (Wald 1974). The box lies off
// the axis of the hole, outside the ring singularity, with its inner part inside the horizon, and
// fixed-function conditions hold the solution on all faces. Advanced for five time units, the field
// must remain stationary.
// Upwind flux of the Riemann problem in the locally flat frame of each face; variant of
// rt_dg_gr_maxwell_wald_kerr_3x with the other Riemann solver. Over five time units the field
// changes by 2.6e-4 in the relative L2 norm and the field energy by 4.2e-5.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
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

struct wald_ctx {
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_bh; // Black-hole mass.
  double spin_bh; // Black-hole spin parameter a/M.
  double B_0; // Asymptotic magnetic field strength.

  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  int Nz; // Cell count (z-direction).
  double x_lo; // Lower edge (x-direction).
  double x_up; // Upper edge (x-direction).
  double y_lo; // Lower edge (y-direction).
  double y_up; // Upper edge (y-direction).
  double z_lo; // Lower edge (z-direction).
  double z_up; // Upper edge (z-direction).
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

struct wald_ctx
create_ctx(void)
{
  double mass_bh = 1.0; // Black-hole mass.

  struct wald_ctx ctx = {
    .epsilon0 = 1.0,
    .mu0 = 1.0,
    .mass_bh = mass_bh,
    .spin_bh = 0.95,
    .B_0 = 1.0,
    .Nx = 16,
    .Ny = 16,
    .Nz = 16,
    .x_lo = 1.5 * mass_bh,
    .x_up = 5.5 * mass_bh,
    .y_lo = -2.0 * mass_bh,
    .y_up = 2.0 * mass_bh,
    .z_lo = -2.0 * mass_bh,
    .z_up = 2.0 * mass_bh,
    .poly_order = 2,
    .cfl_frac = 1.0,
    .t_end = 5.0,
    .num_frames = 1,
    .field_energy_calcs = INT_MAX,
    .integrated_mom_calcs = INT_MAX,
    .integrated_L2_f_calcs = INT_MAX,
    .dt_failure_tol = 1.0e-4,
    .num_failures_max = 20,
  };
  return ctx;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct wald_ctx *app = ctx;
  double x = xn[0], y = xn[1], z = xn[2];
  double M = app->mass_bh;
  double a = app->mass_bh * app->spin_bh;
  double B_0 = app->B_0;
  double a2 = a * a;

  // Kerr-Schild radius, r^4 - (x^2 + y^2 + z^2 - a^2) r^2 - a^2 z^2 = 0, and its gradient.
  double R2 = x * x + y * y + z * z;
  double r2 = 0.5 * (R2 - a2 + sqrt((R2 - a2) * (R2 - a2) + 4.0 * a2 * z * z));
  double r = sqrt(r2);
  double den = r2 * r2 + a2 * z * z;
  double dr[3] = {x * r2 * r / den, y * r2 * r / den, z * (r2 + a2) * r / den};

  // Kerr-Schild metric g = eta + 2 H l l: H = M r^3/(r^4 + a^2 z^2) and the null vector
  // l = (1, (r x + a y)/(r^2 + a^2), (r y - a x)/(r^2 + a^2), z/r), with their gradients
  // (dl[j][i] = d_j l_i).
  double S = r2 + a2;
  double H = M * r2 * r / den;
  double l[3] = {(r * x + a * y) / S, (r * y - a * x) / S, z / r};
  double dH[3], dS[3], dl[3][3];
  for (int j = 0; j < 3; ++j) {
    double dden = 4.0 * r2 * r * dr[j] + (j == 2 ? 2.0 * a2 * z : 0.0);
    dH[j] = M * (3.0 * r2 * dr[j] * den - r2 * r * dden) / (den * den);
    dS[j] = 2.0 * r * dr[j];
    dl[j][0] = (dr[j] * x + (j == 0 ? r : 0.0) + (j == 1 ? a : 0.0) - l[0] * dS[j]) / S;
    dl[j][1] = (dr[j] * y + (j == 1 ? r : 0.0) - (j == 0 ? a : 0.0) - l[1] * dS[j]) / S;
    dl[j][2] = ((j == 2 ? 1.0 : 0.0) - l[2] * dr[j]) / r;
  }

  // Wald's potential A_mu = (B_0/2) (psi_mu + 2 a eta_mu) = (B_0/2) (-2 a, -y, x, 0) + Phi l_mu,
  // with Phi = a B_0 H (2 - (x^2 + y^2)/(r^2 + a^2)).
  double rho2 = x * x + y * y;
  double drho2[3] = {2.0 * x, 2.0 * y, 0.0};
  double q = 2.0 - rho2 / S;
  double Phi = a * B_0 * H * q;
  double dPhi[3];
  for (int j = 0; j < 3; ++j) {
    double dq = -(drho2[j] * S - rho2 * dS[j]) / (S * S);
    dPhi[j] = a * B_0 * (dH[j] * q + H * dq);
  }

  // curl A = B_0 z + grad(Phi) x l + Phi curl(l).
  double curlA[3] = {
    dPhi[1] * l[2] - dPhi[2] * l[1] + Phi * (dl[1][2] - dl[2][1]),
    dPhi[2] * l[0] - dPhi[0] * l[2] + Phi * (dl[2][0] - dl[0][2]),
    B_0 + dPhi[0] * l[1] - dPhi[1] * l[0] + Phi * (dl[0][1] - dl[1][0])
  };

  // 3+1 split (|l| = 1): sqrt(gamma) = 1/alpha = sqrt(1 + 2 H), beta^i = 2 H l_i/(1 + 2 H) and
  // gamma^ij = delta_ij - 2 H l_i l_j/(1 + 2 H).
  double sqrt_gamma = sqrt(1.0 + 2.0 * H);
  double alpha = 1.0 / sqrt_gamma;
  double beta[3] = {
    2.0 * H * l[0] / (1.0 + 2.0 * H), 2.0 * H * l[1] / (1.0 + 2.0 * H),
    2.0 * H * l[2] / (1.0 + 2.0 * H)
  };

  // D_i = (F_it - F_ij beta^j)/alpha with F_it = d_i A_t = d_i Phi and
  // F_ij beta^j = (beta x curl A)_i; B^i = (curl A)^i/sqrt(gamma).
  double D_cov[3] = {
    (dPhi[0] - (beta[1] * curlA[2] - beta[2] * curlA[1])) / alpha,
    (dPhi[1] - (beta[2] * curlA[0] - beta[0] * curlA[2])) / alpha,
    (dPhi[2] - (beta[0] * curlA[1] - beta[1] * curlA[0])) / alpha
  };
  double lD = l[0] * D_cov[0] + l[1] * D_cov[1] + l[2] * D_cov[2];

  // Set fields (contravariant D^i, B^i) and correction potentials.
  for (int i = 0; i < 3; ++i) {
    fout[i] = D_cov[i] - 2.0 * H * l[i] * lD / (1.0 + 2.0 * H);
    fout[3 + i] = curlA[i] / sqrt_gamma;
  }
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

  struct wald_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);
  int NZ = APP_ARGS_CHOOSE(app_args.xcells[2], ctx.Nz);

  // Geometry: Kerr in Cartesian Kerr-Schild coordinates.
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_new(false, ctx.mass_bh, ctx.spin_bh, 0.0, 0.0, 0.0);

  // Field (GR Maxwell, D and B).
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .field_id = GKYL_FIELD_GR_D_B,
    .rp_type = GKYL_MAXWELL_FRAME_RP_ROE,
    .upwind_tau = 1.0,

    .elcErrorSpeedFactor = 1.0, // chi = c*elcErrorSpeedFactor = 1.
    .mgnErrorSpeedFactor = 1.0, // gamma = c*mgnErrorSpeedFactor = 1.
    .K_phi = 1.0, // Damping constant (electric field).
    .K_psi = 1.0, // Damping constant (magnetic field).
    .use_geom_sources = true, // Geometric source terms of the correction potentials.

    .init = evalFieldInit,
    .ctx = &ctx,
    .bcx = {.lower = {.type = GKYL_FIELD_FIXED_FUNC}, .upper = {.type = GKYL_FIELD_FIXED_FUNC}},
    .bcy = {.lower = {.type = GKYL_FIELD_FIXED_FUNC}, .upper = {.type = GKYL_FIELD_FIXED_FUNC}},
    .bcz = {.lower = {.type = GKYL_FIELD_FIXED_FUNC}, .upper = {.type = GKYL_FIELD_FIXED_FUNC}},
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Vlasov app (field only).
  struct gkyl_vm app_inp = {

    .cdim = 3,
    .vdim = 0,
    .lower = {ctx.x_lo, ctx.y_lo, ctx.z_lo},
    .upper = {ctx.x_up, ctx.y_up, ctx.z_up},
    .cells = {NX, NY, NZ},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .num_species = 0,

    .spacetime = {.metric = spacetime},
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
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

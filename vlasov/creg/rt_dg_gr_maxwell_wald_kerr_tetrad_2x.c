// Wald's stationary magnetosphere of a Kerr black hole with the general-relativistic Maxwell solver
// (2x). Kerr-Schild (r, theta) geometry with M = 1 and a = 0.95; the uniform-at-infinity magnetic
// field B_0 = 1 threading the hole is an exact stationary vacuum solution
// (Wald 1974, B_0 along +z; Komissarov 2004 [MNRAS 350, 427], Eqs. 101-102, gives B_0 along -z),
// held at the radial boundaries by fixed-function conditions with pole conditions at theta = 0 and
// pi. Advanced for five time units, the field must remain stationary. Upwind flux of the Riemann
// problem in the locally flat frame of each face (the Lax flux through the faces on the theta
// poles); variant of rt_dg_gr_maxwell_wald_kerr_2x with the other Riemann solver. Over five time
// units the field changes by 1.8e-4 in the relative L2 norm, and the field-energy time series stays
// constant to 6.5e-7 (in these curvilinear coordinates it is not the conserved energy, but the
// field is stationary).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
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

struct wald_ctx {
  double pi; // Pi.
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_bh; // Black-hole mass.
  double spin_bh; // Black-hole spin parameter a = J / M (Kerr-Schild coordinates).
  double B_0; // Asymptotic magnetic field strength.

  int Nr; // Cell count (r-direction).
  int Ntheta; // Cell count (theta-direction).
  double r_lo; // Inner radius.
  double r_up; // Outer radius.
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
  double pi = M_PI; // Pi.
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_bh = 1.0; // Black-hole mass.
  double spin_bh = 0.95; // Black-hole spin parameter a = J / M (Kerr-Schild coordinates).
  double B_0 = 1.0; // Asymptotic magnetic field strength.

  int Nr = 48; // Cell count (r-direction).
  int Ntheta = 192; // Cell count (theta-direction).
  double r_lo = 0.9; // Inner radius.
  double r_up = 5.0; // Outer radius.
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

  struct wald_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_bh = mass_bh,
    .spin_bh = spin_bh,
    .B_0 = B_0,
    .Nr = Nr,
    .Ntheta = Ntheta,
    .r_lo = r_lo,
    .r_up = r_up,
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
  struct wald_ctx *app = ctx;
  double r = xn[0], theta = xn[1];
  double M = app->mass_bh;
  double a = app->spin_bh;
  double B_0 = app->B_0;

  // Wald's stationary magnetosphere of a Kerr black hole in Kerr-Schild coordinates
  // (Wald 1974, B_0 along +z; Komissarov 2004 [MNRAS 350, 427], Eqs. 101-102, gives B_0 along -z):
  // contravariant D^i and B^i.
  double ct = cos(theta), st = sin(theta);
  double ct2 = ct * ct, st2 = st * st;
  double a2 = a * a, a4 = a2 * a2, a6 = a4 * a2;
  double r2 = r * r, r3 = r2 * r, r4 = r2 * r2, r5 = r4 * r, r6 = r3 * r3;
  double rho_sq = r2 + a2 * ct2;
  double rho = sqrt(rho_sq);
  double sqrt_fac = sqrt(1.0 + 2.0 * M * r / rho_sq);
  double denom_root = sqrt(2.0 * M * r + rho_sq);
  double poly = r5 + 2.0 * a2 * r3 * ct2 + 2.0 * M * a2 * r2 - M * a4 * ct2 - M * a4 * ct2 * ct2 +
                a4 * r * ct2 * ct2 - M * a2 * r2 * st2;

  double Dr = (B_0 * M * a * sqrt_fac * (st2 - 2.0) * (a2 * st2 - a2 + r2) *
               (a4 - a4 * st2 + r4 + 2.0 * a2 * r2 - a2 * r2 * st2 + 2.0 * M * a2 * r * st2)) /
                ((rho_sq * rho_sq * rho_sq) * (2.0 * M * r + rho_sq)) +
              (2.0 * B_0 * M * a * r * st2 * sqrt_fac * poly) /
                ((rho_sq * rho_sq * rho_sq) * (2.0 * M * r + rho_sq));
  double Dtheta = (2.0 * B_0 * M * a * a * a * r * ct * st * sqrt_fac * (ct2 + 1.0)) /
                  ((rho_sq * rho_sq) * (2.0 * M * r + rho_sq));
  double Dphi =
    (B_0 * M * a2 * sqrt_fac * (st2 - 2.0) * (a2 * st2 - a2 + r2)) / (rho_sq * rho_sq * rho_sq) +
    (2.0 * B_0 * M * r * sqrt_fac * poly) /
      ((rho_sq * rho_sq) * (a2 - a2 * st2 + r2) * (2.0 * M * r + rho_sq));
  double Br = (B_0 * ct *
               (a6 * ct2 * ct2 + r6 + a2 * r4 + 2.0 * a2 * r4 * ct2 + 2.0 * a4 * r2 * ct2 +
                a4 * r2 * ct2 * ct2 - 2.0 * M * a4 * r - 2.0 * M * a4 * r * ct2 * ct2 -
                4.0 * M * a2 * r3 * ct2)) /
              ((rho_sq * rho_sq * rho) * denom_root);
  double Btheta = -(B_0 * st * poly) / ((rho_sq * rho_sq * rho) * denom_root);
  double Bphi =
    (B_0 * a * ct * (a4 * ct2 * ct2 + 2.0 * M * r3 + r4 + 2.0 * a2 * r2 * ct2 - 2.0 * M * a2 * r)) /
    ((rho_sq * rho_sq * rho) * denom_root);

  // Set fields (D^i, B^i) and correction potentials.
  fout[0] = Dr;
  fout[1] = Dtheta;
  fout[2] = Dphi;
  fout[3] = Br;
  fout[4] = Btheta;
  fout[5] = Bphi;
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

  int NR = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nr);
  int NTHETA = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ntheta);

  // Spacetime: a Kerr-Schild black hole.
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
    .use_geom_sources = true, // Geometric source terms of the curvilinear geometry.

    .init = evalFieldInit,
    .ctx = &ctx,
    .bcx = {.lower = {.type = GKYL_FIELD_FIXED_FUNC}, .upper = {.type = GKYL_FIELD_FIXED_FUNC}},
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Vlasov-Maxwell app.
  // Vlasov app (field only).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {ctx.r_lo, 0.0},
    .upper = {ctx.r_up, M_PI},
    .cells = {NR, NTHETA},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .chart = GKYL_CHART_SPHEROIDAL,
        .spheroidal_parameter = ctx.spin_bh,
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_AXIS, .upper = GKYL_TOPOLOGY_AXIS},
          },
      },

    .num_species = 0,

    .spacetime = {.metric = spacetime},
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
  gkyl_gr_spacetime_release(spacetime);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

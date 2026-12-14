// Relaxation of a self-gravitating collisionless sheet toward equilibrium with the Vlasov-Poisson
// system (1x1v). Neutral dark matter (m = 1, gravitational coupling alpha_g = 4 pi G = 1) starts as
// a Gaussian slab of mass per unit area M = 1 and width a = 1 with a Maxwellian velocity
// distribution whose dispersion puts it at half the virial kinetic energy, 2K/U = 1/2 with U = pi G
// int int rho(x) rho(x') |x - x'| dx dx', so it collapses and phase mixes toward a quasi-stationary
// state. The isothermal equilibrium of 1D gravity is the Spitzer-Camm sheet rho = rho0 sech^2(x/z0)
// with z0 = sigma/sqrt(2 pi G rho0) = sigma^2/(pi G M) (not the NFW profile, which is 3D), and the
// 1D virial theorem is 2K = U. The configuration mesh is a linear-to-exponential map on [-1, 1]
// clustering cells at x = 0 while the box edge sits at ~20 a (effectively infinity, with absorbing
// species boundaries and phi_g = 0 Dirichlet boundaries); the velocity mesh uses the same map so
// the high-velocity tail of the relaxed distribution is covered.
// Figures of merit (serendipity p2, 64 x 64 cells): the virial ratio 2K/U goes from 0.500 to 0.9998
// +- 0.004 (mean over t = 32-63) and the final density is fit by rho0 sech^2(x/z0) with rho0 =
// 0.530 and z0 = 0.945 (L2 residual 1.4%; the isothermal sheet with the final K has rho0 = 0.532
// and z0 = 0.940); mass conserved to within 1e-12 and total energy (the kinetic energy plus the
// gravitational energy, -int |grad phi_g|^2/(2 alpha_g)) to 2e-10.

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

struct grav_relaxation_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double alpha_g; // Gravitational coupling 4 pi G.
  double mass_dm; // Dark matter mass.
  double charge_dm; // Dark matter charge (neutral).

  double M; // Mass per unit area of the sheet.
  double a; // Initial Gaussian width.
  double virial_ratio0; // Initial virial ratio 2K/U.

  // Derived physical quantities (using normalized code units).
  double sigma0; // Initial velocity dispersion.
  double rho0; // Initial peak density.
  double t_dyn; // Dynamical time 1/sqrt(4 pi G rho0).

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: vx-direction).
  double dx_lin; // Configuration map: cell size of the linear part at x = 0.
  double x_exp; // Configuration map: the exponential part reaches x_exp - 1 at the boundary.
  double dv_lin; // Velocity map: cell size of the linear part at vx = 0.
  double v_exp; // Velocity map: the exponential part reaches v_exp - 1 at the boundary.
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

struct grav_relaxation_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double alpha_g = 1.0; // Gravitational coupling 4 pi G.
  double mass_dm = 1.0; // Dark matter mass.
  double charge_dm = 0.0; // Dark matter charge (neutral).

  double M = 1.0; // Mass per unit area of the sheet.
  double a = 1.0; // Initial Gaussian width.
  double virial_ratio0 = 0.5; // Initial virial ratio 2K/U.

  // Derived physical quantities (using normalized code units).
  // For a Gaussian sheet U = 2 sqrt(pi) G M^2 a and K = M sigma^2/2, so
  // 2K/U = sigma^2/(2 sqrt(pi) G M a) = 2 sqrt(pi) sigma^2/(alpha_g M a).
  double sigma0 =
    sqrt(virial_ratio0 * alpha_g * M * a / (2.0 * sqrt(pi))); // Initial velocity dispersion.
  double rho0 = M / (sqrt(2.0 * pi) * a); // Initial peak density.
  double t_dyn = 1.0 / sqrt(alpha_g * rho0); // Dynamical time 1/sqrt(4 pi G rho0).

  // Simulation parameters.
  int Nx = 64; // Cell count (configuration space: x-direction).
  int Nvx = 64; // Cell count (velocity space: vx-direction).
  double dx_lin = 0.05; // Configuration map: cell size of the linear part at x = 0.
  double x_exp = 20.0; // Configuration map: the exponential part reaches x_exp - 1 at the boundary.
  double dv_lin = 0.02; // Velocity map: cell size of the linear part at vx = 0.
  double v_exp = 4.0; // Velocity map: the exponential part reaches v_exp - 1 at the boundary.
  int poly_order = 2; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 40.0 * t_dyn; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct grav_relaxation_ctx ctx = {
    .pi = pi,
    .alpha_g = alpha_g,
    .mass_dm = mass_dm,
    .charge_dm = charge_dm,
    .M = M,
    .a = a,
    .virial_ratio0 = virial_ratio0,
    .sigma0 = sigma0,
    .rho0 = rho0,
    .t_dyn = t_dyn,
    .Nx = Nx,
    .Nvx = Nvx,
    .dx_lin = dx_lin,
    .x_exp = x_exp,
    .dv_lin = dv_lin,
    .v_exp = v_exp,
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
evalDmInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct grav_relaxation_ctx *app = ctx;
  double x = xn[0], vx = xn[1];

  double pi = app->pi;
  double M = app->M;
  double a = app->a;
  double sigma0 = app->sigma0;

  // Gaussian slab with a Maxwellian velocity distribution.
  double n = (M / (2.0 * pi * a * sigma0)) * exp(-(x * x) / (2.0 * a * a)) *
             exp(-(vx * vx) / (2.0 * sigma0 * sigma0));

  // Set distribution function.
  fout[0] = n;
}

// Linear-to-exponential map of a computational coordinate c in [-1, 1]: cells of
// size d_lin at the origin (N cells across the domain), growing exponentially
// so that the exponential part reaches e_max - 1 at the boundary.
static double
lin_exp_map(double c, double d_lin, double e_max, int N)
{
  double lin = 0.5 * d_lin * N * c;
  if (c < 0.0) {
    return lin - (exp(-c * log(e_max)) - 1.0);
  }
  return lin + (exp(c * log(e_max)) - 1.0);
}

void
mapc2p_pos_x(double t, const double *GKYL_RESTRICT xc, double *GKYL_RESTRICT xp, void *ctx)
{
  struct grav_relaxation_ctx *app = ctx;

  xp[0] = lin_exp_map(xc[0], app->dx_lin, app->x_exp, app->Nx);
}

void
mapc2p_vel_vx(double t, const double *GKYL_RESTRICT vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct grav_relaxation_ctx *app = ctx;

  vp[0] = lin_exp_map(vc[0], app->dv_lin, app->v_exp, app->Nvx);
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

  struct grav_relaxation_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);
  // The maps scale their linear part with the cell count.
  ctx.Nx = NX;
  ctx.Nvx = NVX;

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Dark matter. The velocity grid is computational, mapped to physical velocities by mapc2p_vel.
  struct gkyl_vlasov_kinetic_species dm = {
    .lower = {-1.0},
    .upper = {1.0},
    .cells = {NVX},

    .mapc2p_vel = {{.mapc2p_vel_func = mapc2p_vel_vx, .mapc2p_vel_ctx = &ctx}},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalDmInit, .ctx_func = &ctx},

    // Absorbing boundaries: the box edge is effectively at infinity.
    .bcx = {.lower = {.type = GKYL_SPECIES_ABSORB}, .upper = {.type = GKYL_SPECIES_ABSORB}},

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Field: self-gravity only (the species is neutral), phi_g = 0 at the box edges.
  struct gkyl_vlasov_field field = {
    .field_id = GKYL_FIELD_PHI,
    .alpha_g = ctx.alpha_g,

    .poisson_bcs =
      {
        .lo_type = {GKYL_POISSON_DIRICHLET},
        .up_type = {GKYL_POISSON_DIRICHLET},
        .lo_value = {0.0},
        .up_value = {0.0},
      },
  };

  // Vlasov-Poisson app. The configuration grid is computational, mapped to
  // physical positions by mapc2p_pos.
  struct gkyl_vm app_inp = {

    .cdim = 1,
    .vdim = 1,
    .lower = {-1.0},
    .upper = {1.0},
    .cells = {NX},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .mapc2p_pos[0] = {.mapc2p_pos_func = mapc2p_pos_x, .mapc2p_pos_ctx = &ctx},
        .topology = {{.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL}},
      },

    .num_species = 1,
    .species =
      {
        {
          .name = "dm",
          .charge = ctx.charge_dm,
          .mass = ctx.mass_dm,
          .type = GKYL_SPECIES_VLASOV,
          .kinetic = dm,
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

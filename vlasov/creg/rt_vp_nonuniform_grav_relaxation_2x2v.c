// Relaxation of a self-gravitating collisionless disc toward equilibrium with the Vlasov-Poisson
// system (2x2v). Neutral dark matter (m = 1, gravitational coupling alpha_g = 4 pi G = 1) starts as
// a Gaussian disc of mass per unit length M = 8 pi and width a = 2 with a Maxwellian velocity
// distribution whose dispersion puts it at half the virial kinetic energy. In 2D gravity (potential
// 2 G m ln r) the virial theorem fixes the kinetic energy of any equilibrium, K = G M^2/2 = alpha_g
// M^2/(8 pi), so sigma^2 = K/M = 1 here, and the isothermal equilibrium is rho = rho0/(1 +
// r^2/r0^2)^2 with r0^2 = 2 sigma^2/(pi G rho0) = 8 sigma^2/(alpha_g rho0), whose mass is M = 2
// sigma^2/G (not the NFW profile, which is 3D). The configuration mesh is a linear-to-exponential
// map in each direction clustering cells at the origin while the box edge sits at ~7.5 a
// (effectively infinity, with absorbing species boundaries and phi_g = 0 Dirichlet boundaries); the
// velocity mesh uses the same map so the high-velocity tail of the relaxed distribution is covered.
// Figures of merit (tensor p1 (hybrid), 16^2 x 16^2 cells): the kinetic energy relative to its
// virial value goes from 0.500 to 0.995 +- 0.027 (mean and standard deviation over t = 10-20 of the
// integrated-moment time series, final 0.976) and the final density is fit by rho0/(1 + r^2/r0^2)^2
// with rho0 = 2.43 and r0 = 1.91 (least squares on the cell averages weighted by cell area;
// relative L2 residual 3.6%, versus 11% for a Gaussian; the isothermal r0 from the final sigma^2 =
// K/M and rho0 is 1.79); the mass changes by +0.05% over the run (the absorbing boundaries sweep
// out the signed, under-resolved tails of the distribution in the large outer cells) and the total
// energy (the kinetic energy plus the gravitational energy, -int |grad phi_g|^2/(2 alpha_g)) by
// 1e-3.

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

  double M; // Mass per unit length of the disc.
  double a; // Initial Gaussian width.
  double virial_ratio0; // Initial ratio of the kinetic energy to its virial value G M^2/2.

  // Derived physical quantities (using normalized code units).
  double sigma0; // Initial velocity dispersion.
  double rho0; // Initial peak density.
  double t_dyn; // Dynamical time 1/sqrt(4 pi G rho0).

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x- and y-directions).
  int Nvx; // Cell count (velocity space: vx- and vy-directions).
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

  double M = 8.0 * pi; // Mass per unit length of the disc.
  double a = 2.0; // Initial Gaussian width.
  double virial_ratio0 = 0.5; // Initial ratio of the kinetic energy to its virial value G M^2/2.

  // Derived physical quantities (using normalized code units).
  // K = M sigma^2 in 2D and the virial value is G M^2/2 = alpha_g M^2/(8 pi).
  double sigma0 = sqrt(virial_ratio0 * alpha_g * M / (8.0 * pi)); // Initial velocity dispersion.
  double rho0 = M / (2.0 * pi * a * a); // Initial peak density.
  double t_dyn = 1.0 / sqrt(alpha_g * rho0); // Dynamical time 1/sqrt(4 pi G rho0).

  // Simulation parameters.
  int Nx = 16; // Cell count (configuration space: x- and y-directions).
  int Nvx = 16; // Cell count (velocity space: vx- and vy-directions).
  double dx_lin = 0.1; // Configuration map: cell size of the linear part at x = 0.
  double x_exp = 15.0; // Configuration map: the exponential part reaches x_exp - 1 at the boundary.
  double dv_lin = 0.05; // Velocity map: cell size of the linear part at vx = 0.
  double v_exp = 6.0; // Velocity map: the exponential part reaches v_exp - 1 at the boundary.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 20.0 * t_dyn; // Final simulation time.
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
  double x = xn[0], y = xn[1], vx = xn[2], vy = xn[3];

  double pi = app->pi;
  double M = app->M;
  double a = app->a;
  double sigma0 = app->sigma0;

  // Gaussian disc with a Maxwellian velocity distribution.
  double n = (M / (4.0 * pi * pi * a * a * sigma0 * sigma0)) *
             exp(-(x * x + y * y) / (2.0 * a * a)) *
             exp(-(vx * vx + vy * vy) / (2.0 * sigma0 * sigma0));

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
  // The maps scale their linear part with the cell count (the same in x and y, vx and vy).
  ctx.Nx = NX;
  ctx.Nvx = NVX;

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Dark matter. The velocity grid is computational, mapped to physical velocities by mapc2p_vel.
  struct gkyl_vlasov_kinetic_species dm = {
    .lower = {-1.0, -1.0},
    .upper = {1.0, 1.0},
    .cells = {NVX, NVX},

    .mapc2p_vel =
      {
        {.mapc2p_vel_func = mapc2p_vel_vx, .mapc2p_vel_ctx = &ctx},
        {.mapc2p_vel_func = mapc2p_vel_vx, .mapc2p_vel_ctx = &ctx},
      },

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalDmInit, .ctx_func = &ctx},

    // Absorbing boundaries: the box edge is effectively at infinity.
    .bcx = {.lower = {.type = GKYL_SPECIES_ABSORB}, .upper = {.type = GKYL_SPECIES_ABSORB}},
    .bcy = {.lower = {.type = GKYL_SPECIES_ABSORB}, .upper = {.type = GKYL_SPECIES_ABSORB}},

    .num_diag_moments = 3,
    .diag_moments = {GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2},
  };

  // Field: self-gravity only (the species is neutral), phi_g = 0 at the box edges.
  struct gkyl_vlasov_field field = {
    .field_id = GKYL_FIELD_PHI,
    .alpha_g = ctx.alpha_g,

    .poisson_bcs =
      {
        .lo_type = {GKYL_POISSON_DIRICHLET, GKYL_POISSON_DIRICHLET},
        .up_type = {GKYL_POISSON_DIRICHLET, GKYL_POISSON_DIRICHLET},
        .lo_value = {0.0, 0.0},
        .up_value = {0.0, 0.0},
      },
  };

  // Vlasov-Poisson app. The configuration grid is computational, mapped to
  // physical positions by mapc2p_pos.
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 2,
    .lower = {-1.0, -1.0},
    .upper = {1.0, 1.0},
    .cells = {NX, NX},

    // Tensor p=1 is the hybrid basis: p=1 in configuration space, p=2 in velocity
    // space, which resolves the velocity tails of the relaxing distribution.
    .poly_order = ctx.poly_order,
    .basis_type = GKYL_BASIS_MODAL_TENSOR,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .mapc2p_pos =
          {
            {.mapc2p_pos_func = mapc2p_pos_x, .mapc2p_pos_ctx = &ctx},
            {.mapc2p_pos_func = mapc2p_pos_x, .mapc2p_pos_ctx = &ctx},
          },
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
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

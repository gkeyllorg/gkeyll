// Buneman instability with the PKPM system of equations (1x, normalized parallel velocity w =
// v_par/xi) on a nonuniform velocity grid, the counterpart of vlasov/creg/rt_vlasov_buneman_1x1v.c
// (kinetic species in one velocity dimension, collisions with the same nu_frac). Parameters follow
// entry JE33 of Ammar's Simulation Journal (https://ammar-hakim.org/sj/je/je33/je33-buneman.html):
// m_i/m_e = 25, electron drift 0.159 so that k v_d = omega_pe for the box mode k = 2 pi, vte =
// 0.02, vti = 0.001, density perturbation 1e-5 with the electric field from Gauss's law. The ghost
// current cancels the net current of the drifting electrons, so that Ampere's law equals the
// periodic Poisson solve. In the PKPM variables the drift is the electron fluid velocity and F is a
// Maxwellian in w. A uniform magnetic field along x sets the field direction. LBO collisions act on
// both species, self- and cross-collisions, at the frequencies the app computes from the local
// moments (Spitzer: nu_sr = nu_frac alpha_E (m_s + m_r) / (2 m_s) n_r / (vtsq_s + vtsq_r)^(3/2), so
// that m_e n_e nu_ei = m_i n_i nu_ie at every point), with nu_frac = 1.8046e-8: at t = 0 the
// formula gives nu_ei = 1.006e-4 omega_pe, nu_ie = (m_e/m_i) nu_ei, nu_ee = 5.93e-5 and nu_ii =
// 1.45e-3 (the kinetic operator of the Vlasov test floors the ion vtsq at dv^2/6 of its velocity
// grid: nu_ei = 1.000e-4 and nu_ii = 3.33e-4 there). The friction slows the drift by 0.38% up to t
// = 40 (it decays at 9.88e-5 over t <= 20; by the formula nu_ei + nu_ie falls from 1.047e-4 as the
// electrons heat, to nu_ei = 8.21e-5 with the temperatures of the run at t = 40) and raises the
// electron temperature by 14.6%, as the formulas d(u_e - u_i)/dt = -(nu_ei + nu_ie) (u_e - u_i) and
// dT_e/dt = (2/3) (m_i/(m_e + m_i)) nu_ei m_e (u_e - u_i)^2 integrated with these rates give
// (0.38%, 9.88e-5 and 14.6%).
// The w grid of both species is the computational grid z in [-1, 1] with the linear-to-exponential
// velocity map of vlasov/creg/rt_vlasov_sr_nonuniformv_pulsar_discharge_1x1v.c, w = vx_lin Nvx z +
// sign(z) (vx_exp^|z| - 1): vx_lin = 0.0875, and the base vx_exp = vx_max + 1 - vx_lin Nvx = 11.4
// makes the grid end at vx_max = 16. The 64 cells are 0.25 wide at the origin, 0.34 at |w| = 3 and
// 1.01 at |w| = 16 (a uniform grid of the central width would need 126 cells to reach 16). The map
// is continuous and linear in each cell, the distributions are stored with its Jacobian, and the
// LBO recovers across cells of unequal width.
// The fluid-field coupling is the staggered operator split with the implicit fluid-Maxwell source
// step, which solves for the ghost current that keeps the mean of E_x over the step;
// rt_pkpm_nonuniformv_buneman_explicit_1x.c is the same problem with the coupling advanced
// explicitly within the SSP-RK3 step.
// Collisionless kinetic linear theory at k = 2 pi: gamma = 0.1976 omega_pe, omega_r = 0.1425
// omega_pe (cold-beam maximum 0.235).
// Figures of merit (48 x 64 cells): the field energy grows at gamma = 0.1921 over t = 20-65,
// saturates at 3.5e-3 at t = 72.6 and is 4.2e-4 at t = 80. The Vlasov test (serendipity p2, 16 x 64
// cells) gives 0.1916, 3.5e-3 at t = 72.9 and 5.5e-4. It has one velocity dimension, which takes
// all of the frictional heat (electron temperature +37.4% up to t = 40, +14.6% here), and its
// figures are quoted as they are, not as the values to reproduce here. At t = 80 the cell averages
// of F in the two end cells of the w grid are at most 4e-5 (electrons) and 3e-4 (ions) of the
// largest cell average. Electron and ion number are conserved to round-off (below 5e-12). The mean
// of E_x is at round-off (below 5e-15) at t = 80, where the largest cell average of E_x is 0.070.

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

struct buneman_ctx {
  // Mathematical constants (dimensionless).
  double pi;

  // Physical constants (using normalized code units).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass_elc; // Electron mass.
  double charge_elc; // Electron charge.
  double mass_ion; // Ion mass.
  double charge_ion; // Ion charge.

  double n0; // Reference number density.
  double Vx_drift_elc; // Electron drift velocity (x-direction).
  double Vx_drift_ion; // Ion drift velocity (x-direction).
  double vte; // Electron thermal velocity.
  double vti; // Ion thermal velocity.
  double alpha; // Applied perturbation amplitude.
  double B0; // Magnetic field along x (sets the field direction b).
  double nu_frac; // Scaling of the computed (Spitzer) collision frequencies.

  double Lx; // Domain size (configuration space: x-direction).
  double kx; // Perturbed wave number (x-direction).
  double omega_pe; // Electron plasma frequency.

  // Simulation parameters.
  int Nx; // Cell count (configuration space: x-direction).
  int Nvx; // Cell count (velocity space: normalized parallel velocity w).
  double vx_max_elc; // Domain boundary (electron velocity space: w = v_par/xi).
  double vx_lin_elc; // Velocity map: cell size of the linear part at the origin.
  double vx_max_ion; // Domain boundary (ion velocity space: w = v_par/xi).
  double vx_lin_ion; // Velocity map: cell size of the linear part at the origin.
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

struct buneman_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI;

  // Physical constants (using normalized code units).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass_elc = 1.0; // Electron mass.
  double charge_elc = -1.0; // Electron charge.
  double mass_ion = 25.0; // Ion mass.
  double charge_ion = 1.0; // Ion charge.

  double n0 = 1.0; // Reference number density.
  double Vx_drift_elc = 0.159; // Electron drift velocity (x-direction).
  double Vx_drift_ion = 0.0; // Ion drift velocity (x-direction).
  double vte = 0.02; // Electron thermal velocity.
  double vti = 0.001; // Ion thermal velocity.
  double alpha = 1.0e-5; // Applied perturbation amplitude.
  double B0 = 1.0; // Magnetic field along x (sets the field direction b).
  double nu_frac = 1.8046e-8; // Scaling of the computed (Spitzer) collision frequencies.

  double Lx = 1.0; // Domain size (configuration space: x-direction).
  double kx = 2.0 * pi / Lx; // Perturbed wave number (x-direction).
  double omega_pe =
    sqrt(n0 * charge_ion * charge_ion / (epsilon0 * mass_elc)); // Electron plasma frequency.

  // Simulation parameters.
  int Nx = 48; // Cell count (configuration space: x-direction).
  int Nvx = 64; // Cell count (velocity space: normalized parallel velocity w).
  double vx_max_elc = 16.0; // Domain boundary (electron velocity space: w = v_par/xi).
  double vx_lin_elc = 0.0875; // Velocity map: cell size of the linear part at the origin.
  double vx_max_ion = 16.0; // Domain boundary (ion velocity space: w = v_par/xi).
  double vx_lin_ion = 0.0875; // Velocity map: cell size of the linear part at the origin.
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 80.0 / omega_pe; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = INT_MAX; // Number of times to calculate field energy.
  int integrated_mom_calcs = INT_MAX; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct buneman_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass_elc = mass_elc,
    .charge_elc = charge_elc,
    .mass_ion = mass_ion,
    .charge_ion = charge_ion,
    .n0 = n0,
    .Vx_drift_elc = Vx_drift_elc,
    .Vx_drift_ion = Vx_drift_ion,
    .vte = vte,
    .vti = vti,
    .alpha = alpha,
    .B0 = B0,
    .nu_frac = nu_frac,
    .Lx = Lx,
    .kx = kx,
    .omega_pe = omega_pe,
    .Nx = Nx,
    .Nvx = Nvx,
    .vx_max_elc = vx_max_elc,
    .vx_lin_elc = vx_lin_elc,
    .vx_max_ion = vx_max_ion,
    .vx_lin_ion = vx_lin_ion,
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
  struct buneman_ctx *app = ctx;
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

void
evalElcFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct buneman_ctx *app = ctx;
  double x = xn[0];

  double mass_elc = app->mass_elc;
  double n0 = app->n0;
  double alpha = app->alpha;
  double kx = app->kx;
  double Vx_drift_elc = app->Vx_drift_elc;
  double vte = app->vte;

  double rho = mass_elc * n0 * (1.0 + alpha * cos(kx * x)); // Electron mass density.
  double ux = Vx_drift_elc; // Electron drift.
  double E = 0.5 * rho * ux * ux + 1.5 * rho * vte * vte; // Electron total energy density.

  // Set electron fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = rho * ux;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E;
}

void
evalIonDistInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct buneman_ctx *app = ctx;
  double w = xn[1];

  double pi = app->pi;

  double F = exp(-0.5 * w * w) / sqrt(2.0 * pi); // Normalized Maxwellian in w = v_par/xi.

  // Set normalized ion distribution functions [F, G] (G = (T_perp/T) F = F).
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

void
evalIonFluidInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct buneman_ctx *app = ctx;

  double mass_ion = app->mass_ion;
  double n0 = app->n0;
  double Vx_drift_ion = app->Vx_drift_ion;
  double vti = app->vti;

  double rho = mass_ion * n0; // Ion mass density.
  double ux = Vx_drift_ion; // Ion drift.
  double E = 0.5 * rho * ux * ux + 1.5 * rho * vti * vti; // Ion total energy density.

  // Set ion fluid state [rho, rho ux, rho uy, rho uz, E].
  fout[0] = rho;
  fout[1] = rho * ux;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = E;
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct buneman_ctx *app = ctx;
  double x = xn[0];

  double alpha = app->alpha;
  double kx = app->kx;

  double Ex = -alpha * sin(kx * x) / kx; // Electric field from Gauss's law.

  // Set electric field, magnetic field and correction potentials.
  fout[0] = Ex;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
}

void
evalExternalFieldInit(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct buneman_ctx *app = ctx;

  double B0 = app->B0;

  // Set external electric and magnetic fields.
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = B0;
  fout[4] = 0.0;
  fout[5] = 0.0;
}

// Linear-to-exponential velocity map: cells of size vx_lin at the origin, growing exponentially
// to the domain boundary vx_max.
static double
mapc2p_lin_exp(double w_c, double vx_max, double vx_lin, int Nvx)
{
  // Base of the exponential part, so that the grid ends at vx_max.
  volatile double lin_max = vx_lin * Nvx;
  double vx_exp = vx_max + 1.0 - lin_max;

  volatile double lin = vx_lin * w_c * Nvx;
  if (w_c < 0.0) {
    volatile double ex = exp(-w_c * log(vx_exp));
    return lin - ex + 1.0;
  } else {
    volatile double ex = exp(w_c * log(vx_exp));
    return lin + ex - 1.0;
  }
}

void
mapc2p_vx_elc(double t, const double *GKYL_RESTRICT wc, double *GKYL_RESTRICT wp, void *ctx)
{
  struct buneman_ctx *app = ctx;

  wp[0] = mapc2p_lin_exp(wc[0], app->vx_max_elc, app->vx_lin_elc, app->Nvx);
}

void
mapc2p_vx_ion(double t, const double *GKYL_RESTRICT wc, double *GKYL_RESTRICT wp, void *ctx)
{
  struct buneman_ctx *app = ctx;

  wp[0] = mapc2p_lin_exp(wc[0], app->vx_max_ion, app->vx_lin_ion, app->Nvx);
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

  struct buneman_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NVX = APP_ARGS_CHOOSE(app_args.vcells[0], ctx.Nvx);
  ctx.Nvx = NVX; // The velocity map uses the cell count.

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electrons.
  struct gkyl_vlasov_kinetic_species elc_kinetic = {
    .lower = {-1.0},
    .upper = {1.0},
    .cells = {NVX},
    .mapc2p_vel = {{.mapc2p_vel_func = mapc2p_vx_elc, .mapc2p_vel_ctx = &ctx}},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalElcDistInit, .ctx_func = &ctx},

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .nu_frac = ctx.nu_frac,
        .num_cross_collisions = 1,
        .collide_with = {"ion"},
      },
  };

  struct gkyl_vlasov_fluid_species elc_fluid = {.init = evalElcFluidInit, .ctx = &ctx};

  // Ions.
  struct gkyl_vlasov_kinetic_species ion_kinetic = {
    .lower = {-1.0},
    .upper = {1.0},
    .cells = {NVX},
    .mapc2p_vel = {{.mapc2p_vel_func = mapc2p_vx_ion, .mapc2p_vel_ctx = &ctx}},

    .num_init = 1,
    .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = evalIonDistInit, .ctx_func = &ctx},

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .nu_frac = ctx.nu_frac,
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
      },
  };

  struct gkyl_vlasov_fluid_species ion_fluid = {.init = evalIonFluidInit, .ctx = &ctx};

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .elcErrorSpeedFactor = 0.0,
    .mgnErrorSpeedFactor = 0.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .ext_em = evalExternalFieldInit,
    .ext_em_ctx = &ctx,

    .use_ghost_current = true,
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

    .num_species = 2,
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
        {
          .name = "ion",
          .charge = ctx.charge_ion,
          .mass = ctx.mass_ion,
          .type = GKYL_SPECIES_PKPM,
          .kinetic = ion_kinetic,
          .fluid = ion_fluid,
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

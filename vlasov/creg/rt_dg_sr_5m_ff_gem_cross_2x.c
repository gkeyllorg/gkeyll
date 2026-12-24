// Magnetic reconnection in a force-free current sheet of a collisional electron-positron plasma
// with two DG special relativistic Euler fluids and the Maxwell field of the Vlasov app (2x): the
// setup of rt_dg_sr_5m_ff_gem_2x with Coulomb collisions between the species, taken by the source
// step with the field (fluid_em_coupling_sr_coll_node_solve), whose friction is the resistivity of
// the plasma, and with the resistive electric field at t = 0. The sheet B = B0 (-tanh(y/w0), 0,
// sqrt(guide^2 + sech^2(y/w0))) has the uniform strength B0 sqrt(1 + guide^2), so the plasma is
// uniform: rest-frame density n0 and temperature 0.01 m c^2 for both species (Synge gas with three
// velocity dimensions), magnetization sigma = B0^2 / (mu0 n0 m c^2) = 1, w0 = 2.5 skin depths c /
// omega_p of one species, guide = 0.01. Each species carries half of the current curl B / mu0 with
// its four-velocity (0.2 c out of the plane at the center of the sheet), and a flux perturbation of
// 0.1 B0 w0 of the form of the GEM challenge starts the reconnection. Periodic in x (8 pi w0), with
// reflecting walls for the fluids and perfectly conducting walls for the field in y (4 pi w0). The
// fluid-field coupling is the staggered operator split with the implicit fluid-Maxwell source step.
//
// Collisions: kappa = nu_frac q^4 ln(Lambda)/(8 pi epsilon_0^2) = 4.196e-4 (nu_frac = 0.006;
// ln(Lambda) = 1.7576 at the reference density n0 and temperature m c^2). The difference of the
// momenta of the species decays at 739 kappa = 0.31 omega_p in the cold plasma at rest and at 125
// kappa = 0.052 omega_p at the drift of the center of the sheet (the friction falls where the drift
// exceeds the thermal speed); it falls further as the sheet heats (at Theta = 0.1, 20.5 kappa at
// rest and 16.5 kappa at that drift).
//
// Initial electric field: E = (kappa n0 / (q m)) f(|u|) u, with u the four-velocity of the species
// of charge q, the field whose force on each species balances the friction (resistive_coef: f from
// a table of the pair matrix at Theta = 0.01). It is parallel to the current, 0.011 B0 c at the
// center of the sheet and up to 0.018 B0 c on its flanks, where the drift is near the thermal
// speed. The momenta of the species are then in balance at t = 0; B is not stationary (curl E is
// not zero: the sheet diffuses).
//
// Figures of merit at t = 87 w0/c (64 x 32 cells, serendipity p1, 1330 steps): the reconnected flux
// int |B_y(x, y = 0)| dx / 2 grows from 0.200 to 0.726 B0 w0 (B_y at y = 0 the mean of the traces
// of the two cells that meet there). The field energy falls from 987.5 to 838.9 and the fluid
// energy (the sum of tau of the two species) rises from 73.23 to 221.8; their sum (that of the
// written state, the time-centred state) changes by at most 5.8e-6 of its value, and the totals of
// D are kept to round-off (below 2e-13). With use_explicit_sources (the collisions, one
// backward-Euler step of gkyl_fluid_coll_cross in each SSP-RK3 stage, and the Lorentz force and the
// currents of Ampere's law in the stages too) the field energy falls to 839.2 and the fluid energy
// rises to 221.5, and the flux grows to 0.724. The final state keeps the symmetry of the problem
// under the half-turn about the z axis ((x, y) -> (-x, -y), which reverses the x and y components
// of E, B and the momenta): E and its image differ by less than 1e-10 of the L2 norm of E. The Lua
// input gives the same figures.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_run.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

#include <rt_arg_parse.h>

struct ff_gem_ctx {
  // Mathematical constants (dimensionless).
  double pi; // Pi.

  // Physical constants (using normalized code units, c = 1).
  double epsilon0; // Permittivity of free space.
  double mu0; // Permeability of free space.
  double mass; // Mass of the electrons and of the positrons.
  double charge_elc; // Electron charge.
  double charge_pos; // Positron charge.

  double n0; // Rest-frame number density of each species.
  double T0; // Temperature (units of the rest-mass energy).
  double sigma; // Magnetization B0^2 / (mu0 n0 m c^2).
  double guide; // Guide-field fraction far from the sheet.
  double nu_frac; // Factor of the collision rates.
  double T_ref; // Reference temperature of the Coulomb logarithm.
  double kappa; // Coefficient of the collisions, nu_frac q^4 ln(Lambda)/(8 pi epsilon_0^2).
  double w0; // Half-width of the current sheet.

  // Derived physical quantities (using normalized code units).
  double B0; // Reference magnetic field strength.
  double psi0; // Flux perturbation.

  // Simulation parameters.
  int Nx; // Cell count (x-direction).
  int Ny; // Cell count (y-direction).
  double Lx; // Domain size (x-direction).
  double Ly; // Domain size (y-direction).
  int poly_order; // Polynomial order.
  double cfl_frac; // CFL coefficient.

  double t_end; // Final simulation time.
  int num_frames; // Number of output frames.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  struct gkyl_wv_eqn *sr_euler; // Equation object (for the conserved state of the primitives).
};

struct ff_gem_ctx
create_ctx(void)
{
  // Mathematical constants (dimensionless).
  double pi = M_PI; // Pi.

  // Physical constants (using normalized code units, c = 1).
  double epsilon0 = 1.0; // Permittivity of free space.
  double mu0 = 1.0; // Permeability of free space.
  double mass = 1.0; // Mass of the electrons and of the positrons.
  double charge_elc = -1.0; // Electron charge.
  double charge_pos = 1.0; // Positron charge.

  double n0 = 1.0; // Rest-frame number density of each species.
  double T0 = 0.01; // Temperature (units of the rest-mass energy).
  double sigma = 1.0; // Magnetization B0^2 / (mu0 n0 m c^2).
  double guide = 0.01; // Guide-field fraction far from the sheet.
  double nu_frac = 0.006; // Factor of the collision rates.
  double T_ref = 1.0; // Reference temperature of the Coulomb logarithm.
  // Coefficient of the collisions: ln(Lambda)/(8 pi) = 0.069930747 at n0 and T_ref (the value the
  // app forms from the reference parameters of the species).
  double kappa = nu_frac * 0.069930747;
  double w0 = 2.5; // Half-width of the current sheet.

  // Derived physical quantities (using normalized code units).
  double B0 = sqrt(sigma * mu0 * n0 * mass); // Reference magnetic field strength.
  double psi0 = 0.1 * B0 * w0; // Flux perturbation.

  // Simulation parameters.
  int Nx = 64; // Cell count (x-direction).
  int Ny = 32; // Cell count (y-direction).
  double Lx = 8.0 * pi * w0; // Domain size (x-direction).
  double Ly = 4.0 * pi * w0; // Domain size (y-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 87.0 * w0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = 100; // Number of times to calculate field energy.
  int integrated_mom_calcs = 100; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct ff_gem_ctx ctx = {
    .pi = pi,
    .epsilon0 = epsilon0,
    .mu0 = mu0,
    .mass = mass,
    .charge_elc = charge_elc,
    .charge_pos = charge_pos,
    .n0 = n0,
    .T0 = T0,
    .sigma = sigma,
    .guide = guide,
    .nu_frac = nu_frac,
    .T_ref = T_ref,
    .kappa = kappa,
    .w0 = w0,
    .B0 = B0,
    .psi0 = psi0,
    .Nx = Nx,
    .Ny = Ny,
    .Lx = Lx,
    .Ly = Ly,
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

// Conserved state [D, S_x, S_y, S_z, tau] of a species of the force-free sheet: uniform rest-frame
// density and temperature, and the spatial four-velocity that carries half of the current
// J = curl B / mu0 of the sheet and of the flux perturbation.
// Four-velocity (spatial part) of a species of the given charge: each species carries half of the
// current curl B / mu0 of the sheet and of the flux perturbation.
static void
species_four_vel(const struct ff_gem_ctx *app, double charge, const double *xn, double u[3])
{
  double x = xn[0], y = xn[1];

  double pi = app->pi;
  double B0 = app->B0;
  double guide = app->guide;
  double w0 = app->w0;
  double psi0 = app->psi0;
  double Lx = app->Lx;
  double Ly = app->Ly;

  double sech_sq = (1.0 / cosh(y / w0)) * (1.0 / cosh(y / w0)); // Hyperbolic secant squared.

  // Total current density (x- and z-directions).
  double Jx = -(B0 / w0) * tanh(y / w0) * sech_sq / sqrt(sech_sq + guide * guide) / app->mu0;
  double Jz =
    ((B0 / w0) * sech_sq - psi0 * cos(2.0 * pi * x / Lx) * cos(pi * y / Ly) *
                             ((2.0 * pi / Lx) * (2.0 * pi / Lx) + (pi / Ly) * (pi / Ly))) /
    app->mu0;

  u[0] = 0.5 * Jx / (charge * app->n0);
  u[1] = 0.0;
  u[2] = 0.5 * Jz / (charge * app->n0);
}

// Coefficient f of the resistive field of the pair, E = (kappa n0 / (q m)) f(|u|) u, with u the
// four-velocity of the species of charge q: the field whose force on each species balances the
// friction of the collisions between two species of equal temperature Theta = 0.01 and opposite
// four-velocities -/+ u (f = l^{zz} 2/(Theta W) for u along z, with l the Coulomb pair matrix of
// gkyl_fluid_coll_cross per unit kappa n^2). ln(f) at |u| = 0, 0.025, ..., 0.25 from the pair
// matrix, interpolated with cubic Lagrange polynomials (error below 3e-4). f falls from 757.7 at
// rest (the Spitzer value) to 127.8 at |u| = 0.2: the friction force f |u| is largest near
// |u| = 0.1, the thermal speed.
static double
resistive_coef(double u_mag)
{
  static const double ln_f[11] = {6.630228, 6.592979, 6.483059, 6.306005, 6.071171, 5.791662,
                                  5.483577, 5.164381, 4.850291, 4.553393, 4.280294};
  double s = fmin(u_mag, 0.25) / 0.025;
  int i0 = (int)floor(s) - 1;
  i0 = i0 < 0 ? 0 : (i0 > 7 ? 7 : i0);
  double t = s - i0, t1 = t - 1.0, t2 = t - 2.0, t3 = t - 3.0;
  return exp(
    -t1 * t2 * t3 / 6.0 * ln_f[i0] + 0.5 * t * t2 * t3 * ln_f[i0 + 1] -
    0.5 * t * t1 * t3 * ln_f[i0 + 2] + t * t1 * t2 / 6.0 * ln_f[i0 + 3]
  );
}

static void
species_init(const struct ff_gem_ctx *app, double charge, const double *xn, double *fout)
{
  double rho = app->n0 * app->mass; // Rest-frame mass density.
  double u[3];
  species_four_vel(app, charge, xn, u);

  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, app->T0 / app->mass, u, fout);
}

void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ff_gem_ctx *app = ctx;
  species_init(app, app->charge_elc, xn, fout);
}

void
evalPosInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ff_gem_ctx *app = ctx;
  species_init(app, app->charge_pos, xn, fout);
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ff_gem_ctx *app = ctx;
  double x = xn[0], y = xn[1];

  double pi = app->pi;
  double B0 = app->B0;
  double guide = app->guide;
  double w0 = app->w0;
  double psi0 = app->psi0;
  double Lx = app->Lx;
  double Ly = app->Ly;

  double sech_sq = (1.0 / cosh(y / w0)) * (1.0 / cosh(y / w0)); // Hyperbolic secant squared.

  // Set electric field: the resistive field, whose force on each species balances the friction of
  // the collisions (parallel to the current), so that the momenta of the species are in balance
  // at t = 0.
  double u_pos[3];
  species_four_vel(app, app->charge_pos, xn, u_pos);
  double u_mag = sqrt(u_pos[0] * u_pos[0] + u_pos[2] * u_pos[2]);
  double resist = app->kappa * app->n0 * resistive_coef(u_mag) / (app->charge_pos * app->mass);
  fout[0] = resist * u_pos[0];
  fout[1] = 0.0;
  fout[2] = resist * u_pos[2];
  // Set magnetic field (force-free sheet of uniform strength plus the flux perturbation).
  fout[3] = -B0 * tanh(y / w0) + psi0 * (pi / Ly) * cos(2.0 * pi * x / Lx) * sin(pi * y / Ly);
  fout[4] = -psi0 * (2.0 * pi / Lx) * sin(2.0 * pi * x / Lx) * cos(pi * y / Ly);
  fout[5] = B0 * sqrt(guide * guide + sech_sq);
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

  struct ff_gem_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .mgnErrorSpeedFactor = 1.0,

    .init = evalFieldInit,
    .ctx = &ctx,

    .bcy = {.lower = {.type = GKYL_FIELD_PEC_WALL}, .upper = {.type = GKYL_FIELD_PEC_WALL}},
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electron/positron equations (Synge gas, HLLC fluxes).
  struct gkyl_wv_sr_euler_inp sr_euler_inp = {
    .eos = WV_SR_EULER_EOS_SYNGE,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = app_args.use_gpu,
  };
  struct gkyl_wv_eqn *elc_euler = gkyl_wv_sr_euler_inew(&sr_euler_inp);
  struct gkyl_wv_eqn *pos_euler = gkyl_wv_sr_euler_inew(&sr_euler_inp);
  ctx.sr_euler = elc_euler;

  // The species collide with each other (Coulomb collisions).
  struct gkyl_vlasov_fluid_species elc = {
    .equation = elc_euler,
    .init = evalElcInit,
    .ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 1,
        .collide_with = {"pos"},
        .nu_frac = ctx.nu_frac,
        .den_ref = ctx.n0,
        .temp_ref = ctx.T_ref,
        .hbar = 1.0,
        .eps0 = ctx.epsilon0,
      },

    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  struct gkyl_vlasov_fluid_species pos = {
    .equation = pos_euler,
    .init = evalPosInit,
    .ctx = &ctx,

    .collisions =
      {
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
        .nu_frac = ctx.nu_frac,
        .den_ref = ctx.n0,
        .temp_ref = ctx.T_ref,
        .hbar = 1.0,
        .eps0 = ctx.epsilon0,
      },

    .bcy = {.lower = {.type = GKYL_SPECIES_REFLECT}, .upper = {.type = GKYL_SPECIES_REFLECT}},
  };

  // Vlasov app (fluids and field).
  struct gkyl_vm app_inp = {

    .cdim = 2,
    .vdim = 0,
    .lower = {-0.5 * ctx.Lx, -0.5 * ctx.Ly},
    .upper = {0.5 * ctx.Lx, 0.5 * ctx.Ly},
    .cells = {NX, NY},

    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,
    .cfl_frac = ctx.cfl_frac,

    .geometry =
      {
        .topology =
          {
            {.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC},
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
          },
      },

    .num_species = 2,
    .species =
      {
        {
          .name = "elc",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_elc,
          .mass = ctx.mass,
          .fluid = elc,
        },
        {
          .name = "pos",
          .type = GKYL_SPECIES_FLUID,
          .charge = ctx.charge_pos,
          .mass = ctx.mass,
          .fluid = pos,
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
  gkyl_wv_eqn_release(elc_euler);
  gkyl_wv_eqn_release(pos_euler);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return status;
}

// Magnetic reconnection in a force-free current sheet of a collisional electron-positron plasma
// with open boundaries: two DG special relativistic Euler fluids and the Maxwell field of the
// Vlasov app (2x).
//
// The sheet B = B0 (-tanh(y/w0), 0, sqrt(guide^2 + sech^2(y/w0))) has a uniform strength, so the
// plasma is uniform (rest-frame density n0, temperature 0.01 m c^2, RC equation of state). Each
// species carries half of the current with the four-velocity u_drift at the center of the sheet, so
// the half-width is w0 = sqrt(sigma) / (2 u_drift) skin depths, with the magnetization sigma = B0^2
// / (mu0 n0 m c^2); the box, the cells and the run time are set in units of w0. The species collide
// (Coulomb collisions, kappa = 0.0699 nu_frac, see rt_dg_sr_5m_ff_gem_cross_2x), and the electric
// field starts as the resistive field that balances the friction. A flux perturbation puts an
// X-point at x = x_pert, off center: the initial condition is otherwise unchanged by the rotation
// by pi about z, and the plasmoid that forms at the center of a symmetric run cannot leave.
//
// Boundaries. Inflow (y) sides: GKYL_FIELD_OPEN for the field (waves and the correction potential
// of div(B) leave, and the incoming waves are those of the initial field) and GKYL_SPECIES_OPEN for
// the fluids (the initial density and temperature where a boundary cell flows in, a copy where it
// flows out). Outflow (x) sides: GKYL_FIELD_OPEN_RELAX for the field (the incoming waves are those
// of a held field that relaxes to the boundary cells over t_relax) and GKYL_SPECIES_COPY for the
// fluids. An outflow side that held the initial field would answer the heating of the sheet, whose
// B_z then falls below the held one, with E_y = c (B_z - B_z^held): an E x B inflow along the sheet
// that brakes the exhaust and, in larger boxes and on finer grids, has disrupted the layer. The
// cleaning of div(B) is damped (mgnErrorDampFactor). The field has no slope limiter, which would
// create a divergence of B that moves the current layer.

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

struct ff_open_ctx {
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
  double u_drift; // Four-velocity of each species at the center of the sheet (units of c).
  double w0; // Half-width of the current sheet.
  double pert_width; // Width of the flux perturbation.
  double x_pert; // Position of the flux perturbation (x-direction).
  double t_relax; // Relaxation time of the held field of the outflow (x) boundaries.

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

struct ff_open_ctx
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
  double u_drift = 0.2; // Four-velocity of each species at the center of the sheet (units of c).

  // Derived physical quantities (using normalized code units).
  double B0 = sqrt(sigma * mu0 * n0 * mass); // Reference magnetic field strength.
  // Half-width of the current sheet: each species carries half of the current B0 / (mu0 w0) of
  // its center with the four-velocity u_drift, so w0 = sqrt(sigma) / (2 u_drift) skin depths.
  double w0 = B0 / (2.0 * mu0 * n0 * charge_pos * u_drift);
  double psi0 = 0.1 * B0 * w0; // Flux perturbation.
  double pert_width = 2.0 * w0; // Width of the flux perturbation.
  // Position of the flux perturbation (x-direction): off center, because the initial condition is
  // otherwise unchanged by the rotation by pi about the z-axis and the run keeps that symmetry to
  // round-off, so that the plasmoid that forms at the center cannot leave.
  double x_pert = 0.5 * w0;
  // Relaxation time of the held field of the outflow (x) boundaries: long against the transit of
  // a wave across a cell, short against the evolution of the sheet.
  double t_relax = 5.0 * w0;

  // Simulation parameters.
  int Nx = 80; // Cell count (x-direction).
  int Ny = 80; // Cell count (y-direction).
  double Lx = 40.0 * w0; // Domain size (x-direction).
  double Ly = 40.0 * w0; // Domain size (y-direction).
  int poly_order = 1; // Polynomial order.
  double cfl_frac = 1.0; // CFL coefficient.

  double t_end = 50.0 * w0; // Final simulation time.
  int num_frames = 1; // Number of output frames.
  int field_energy_calcs = 100; // Number of times to calculate field energy.
  int integrated_mom_calcs = 100; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs =
    INT_MAX; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct ff_open_ctx ctx = {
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
    .u_drift = u_drift,
    .w0 = w0,
    .pert_width = pert_width,
    .x_pert = x_pert,
    .t_relax = t_relax,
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
species_four_vel(const struct ff_open_ctx *app, double charge, const double *xn, double u[3])
{
  double x = xn[0] - app->x_pert, y = xn[1]; // x from the center of the flux perturbation.

  double B0 = app->B0;
  double guide = app->guide;
  double w0 = app->w0;
  double psi0 = app->psi0;
  double a_sq = app->pert_width * app->pert_width;

  double sech_sq = (1.0 / cosh(y / w0)) * (1.0 / cosh(y / w0)); // Hyperbolic secant squared.
  double r_sq = x * x + y * y;
  double pert = psi0 * exp(-0.5 * r_sq / a_sq); // Flux perturbation (minus the flux function).

  // Total current density (x- and z-directions): the sheet, and minus the Laplacian of the flux
  // function of the perturbation.
  double Jx = -(B0 / w0) * tanh(y / w0) * sech_sq / sqrt(sech_sq + guide * guide) / app->mu0;
  double Jz = ((B0 / w0) * sech_sq + pert * (r_sq / a_sq - 2.0) / a_sq) / app->mu0;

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
species_init(const struct ff_open_ctx *app, double charge, const double *xn, double *fout)
{
  double rho = app->n0 * app->mass; // Rest-frame mass density.
  double u[3];
  species_four_vel(app, charge, xn, u);

  gkyl_wv_sr_euler_cons_vars(app->sr_euler, rho, app->T0 / app->mass, u, fout);
}

void
evalElcInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ff_open_ctx *app = ctx;
  species_init(app, app->charge_elc, xn, fout);
}

void
evalPosInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ff_open_ctx *app = ctx;
  species_init(app, app->charge_pos, xn, fout);
}

void
evalFieldInit(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct ff_open_ctx *app = ctx;
  double x = xn[0] - app->x_pert, y = xn[1]; // x from the center of the flux perturbation.

  double B0 = app->B0;
  double guide = app->guide;
  double w0 = app->w0;
  double psi0 = app->psi0;
  double a_sq = app->pert_width * app->pert_width;

  double sech_sq = (1.0 / cosh(y / w0)) * (1.0 / cosh(y / w0)); // Hyperbolic secant squared.
  double pert = psi0 * exp(-0.5 * (x * x + y * y) / a_sq); // Flux perturbation.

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
  // Set magnetic field (force-free sheet of uniform strength plus the flux perturbation, the curl
  // of the flux function -pert z: an X-point at (x_pert, 0)).
  fout[3] = -B0 * tanh(y / w0) + pert * y / a_sq;
  fout[4] = -pert * x / a_sq;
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

  struct ff_open_ctx ctx = create_ctx(); // Context for initialization functions.

  int NX = APP_ARGS_CHOOSE(app_args.xcells[0], ctx.Nx);
  int NY = APP_ARGS_CHOOSE(app_args.xcells[1], ctx.Ny);

  // Field.
  struct gkyl_vlasov_field field = {
    .epsilon0 = ctx.epsilon0,
    .mu0 = ctx.mu0,
    .mgnErrorSpeedFactor = 1.0,
    .mgnErrorDampFactor = 0.2,

    .init = evalFieldInit,
    .ctx = &ctx,

    .bcx = {.lower = {.type = GKYL_FIELD_OPEN_RELAX}, .upper = {.type = GKYL_FIELD_OPEN_RELAX}},
    .bcy = {.lower = {.type = GKYL_FIELD_OPEN}, .upper = {.type = GKYL_FIELD_OPEN}},
    .bc_open_relax_time = ctx.t_relax,
  };

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_vlasov_comms_new(app_args.use_mpi, app_args.use_gpu, false, stderr);

  // Electron/positron equations (RC equation of state, HLLC fluxes).
  struct gkyl_wv_sr_euler_inp sr_euler_inp = {
    .eos = WV_SR_EULER_EOS_RC,
    .gas_gamma = 5.0 / 3.0,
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

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_OPEN}, .upper = {.type = GKYL_SPECIES_OPEN}},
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

    .bcx = {.lower = {.type = GKYL_SPECIES_COPY}, .upper = {.type = GKYL_SPECIES_COPY}},
    .bcy = {.lower = {.type = GKYL_SPECIES_OPEN}, .upper = {.type = GKYL_SPECIES_OPEN}},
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
            {.lower = GKYL_TOPOLOGY_PHYSICAL, .upper = GKYL_TOPOLOGY_PHYSICAL},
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

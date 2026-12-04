// Magnetic reconnection in a force-free current sheet of a collisional electron-positron plasma
// with two DG special relativistic Euler fluids and the Maxwell field of the Vlasov app (2x): the
// setup of rt_dg_sr_5m_ff_gem_2x with Coulomb collisions between the species
// (gkyl_fluid_coll_cross, one backward-Euler step in each SSP-RK3 stage), whose friction is the
// resistivity of the plasma, and with the resistive electric field at t = 0. The sheet B = B0
// (-tanh(y/w0), 0, sqrt(guide^2 + sech^2(y/w0))) has the uniform strength B0 sqrt(1 + guide^2), so
// the plasma is uniform: rest-frame density n0 and temperature 0.01 m c^2 for both species (RC
// equation of state), magnetization sigma = B0^2 / (mu0 n0 m c^2) = 1, w0 = 2.5 skin depths c /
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
// exceeds the thermal speed); it falls further as the sheet heats (16 kappa at Theta = 0.1).
//
// Initial electric field: E = (kappa n0 / (q m)) f(|u|) u, with u the four-velocity of the species
// of charge q, the field whose force on each species balances the friction (resistive_coef: f from
// a table of the pair matrix at Theta = 0.01). It is parallel to the current, 0.011 B0 c at the
// center of the sheet and up to 0.018 B0 c on its flanks, where the drift is near the thermal
// speed. The momenta of the species are then in balance at t = 0; B is not stationary (curl E is
// not zero: the sheet diffuses). Without this field (E = 0 at t = 0) the friction first slows the
// current and E_z at the center rings at the plasma frequency (period 4.5/omega_p) between -0.009
// and 0.024 B0 c over the first 20/omega_p; with it E_z stays between 0.005 and 0.012 (128 x 64).
//
// Figures of merit at t = 87 w0/c (64 x 32 cells, serendipity p1, 1330 steps): the reconnected flux
// int |B_y(x, y = 0)| dx / 2 grows from 0.200 to 0.659 B0 w0 (1.362 without collisions). The field
// energy falls from 987.4 to 842.3 and the fluid energy (the sum of tau of the two species) rises
// from 73.37 to 219.4 (from 987.3 to 944 and to 117 without collisions: the collisions dissipate
// 3.4 times as much field energy); their sum changes by at most 1.3e-3 of its value, and the totals
// of D are kept to round-off (below 1e-13). The run amplifies round-off: the reconnected flux of
// the C and Lua inputs on the CPU and on the GPU lies between 0.66 and 0.71, the energies agree to
// 0.7.
//
// Momentum balance of the positrons at the X-point (128 x 64, 240 frames, cell averages), E_z + (v
// x B)_z = [dS_z/dt + div(S_z v) - R_z]/D with R_z the friction: over 1 <= t < 20 the mean of the
// left side is 8.61e-3 B0 c and the friction term is 8.12e-3 (94%; the sum of the right side is
// 8.70e-3), so E_z is the resistive field; the friction carries 60% of it over 45 <= t < 70 and 31%
// to 35% after t = 95, as the layer heats to Theta = 0.06 to 0.1 and the rate falls to 0.003 to
// 0.018 omega_p, and the inertia of the fluids carries the rest.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_vlasov.h>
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

// Snap a trigger whose next time exceeds t_end only by round-off back to t_end.
static void
snap_trigger_to_t_end(struct gkyl_tm_trigger *trig, double t_end)
{
  if (trig->tcurr > t_end && trig->tcurr <= t_end * (1.0 + 1.0e-10)) {
    trig->tcurr = t_end;
  }
}

void
write_data(struct gkyl_tm_trigger *iot, gkyl_vlasov_app *app, double t_curr, bool force_write)
{
  if (gkyl_tm_trigger_check_and_bump(iot, t_curr) || force_write) {
    int frame = iot->curr - 1;
    if (force_write) {
      frame = iot->curr;
    }

    gkyl_vlasov_app_write(app, t_curr, frame);
    gkyl_vlasov_app_write_field_energy(app);
    gkyl_vlasov_app_write_integrated_mom(app);
    gkyl_vlasov_app_write_integrated_L2_f(app);
    gkyl_vlasov_app_write_mom(app, t_curr, frame);
  }
}

void
calc_field_energy(struct gkyl_tm_trigger *fet, gkyl_vlasov_app *app, double t_curr, bool force_calc)
{
  if (gkyl_tm_trigger_check_and_bump(fet, t_curr) || force_calc) {
    gkyl_vlasov_app_calc_field_energy(app, t_curr);
  }
}

void
calc_integrated_mom(
  struct gkyl_tm_trigger *imt, gkyl_vlasov_app *app, double t_curr, bool force_calc
)
{
  if (gkyl_tm_trigger_check_and_bump(imt, t_curr) || force_calc) {
    gkyl_vlasov_app_calc_integrated_mom(app, t_curr);
  }
}

void
calc_integrated_L2_f(
  struct gkyl_tm_trigger *l2t, gkyl_vlasov_app *app, double t_curr, bool force_calc
)
{
  if (gkyl_tm_trigger_check_and_bump(l2t, t_curr) || force_calc) {
    gkyl_vlasov_app_calc_integrated_L2_f(app, t_curr);
  }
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
    .limit_em = true,

    .init = evalFieldInit,
    .ctx = &ctx,

    .bcy = {GKYL_FIELD_PEC_WALL, GKYL_FIELD_PEC_WALL},
  };

  int nrank = 1; // Number of processors in simulation.
#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Comm_size(MPI_COMM_WORLD, &nrank);
  }
#endif

  int ccells[] = {NX, NY};
  int cdim = sizeof(ccells) / sizeof(ccells[0]);

  int cuts[cdim];
#ifdef GKYL_HAVE_MPI
  for (int d = 0; d < cdim; d++) {
    if (app_args.use_mpi) {
      cuts[d] = app_args.cuts[d];
    } else {
      cuts[d] = 1;
    }
  }
#else
  for (int d = 0; d < cdim; d++) {
    cuts[d] = 1;
  }
#endif

  // Construct communicator for use in app.
  struct gkyl_comm *comm;
#ifdef GKYL_HAVE_MPI
  if (app_args.use_gpu && app_args.use_mpi) {
#ifdef GKYL_HAVE_NCCL
    comm = gkyl_nccl_comm_new(&(struct gkyl_nccl_comm_inp){.mpi_comm = MPI_COMM_WORLD});
#else
    printf(" Using -g and -M together requires NCCL.\n");
    assert(0 == 1);
#endif
  } else if (app_args.use_mpi) {
    comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){.mpi_comm = MPI_COMM_WORLD});
  } else {
    comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = app_args.use_gpu});
  }
#else
  comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = app_args.use_gpu});
#endif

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

    .bcy = {GKYL_SPECIES_REFLECT, GKYL_SPECIES_REFLECT},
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

    .bcy = {GKYL_SPECIES_REFLECT, GKYL_SPECIES_REFLECT},
  };

  int my_rank;
  gkyl_comm_get_rank(comm, &my_rank);
  int comm_size;
  gkyl_comm_get_size(comm, &comm_size);

  int ncuts = 1;
  for (int d = 0; d < cdim; d++) {
    ncuts *= cuts[d];
  }

  if (ncuts != comm_size) {
    if (my_rank == 0) {
      fprintf(stderr, "*** Number of ranks, %d, does not match total cuts, %d!\n", comm_size, ncuts);
    }
    goto mpifinalize;
  }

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

    .num_periodic_dir = 1,
    .periodic_dirs = {0},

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

    .parallelism = {.use_gpu = app_args.use_gpu, .cuts = {cuts[0], cuts[1]}, .comm = comm},
  };

  // Create app object.
  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);
  gkyl_vlasov_app *app = gkyl_vlasov_app_new(&app_inp);

  // Initial and final simulation times.
  double t_curr = 0.0, t_end = ctx.t_end;

  // Initialize simulation.
  int frame_curr = 0;
  if (app_args.is_restart) {
    struct gkyl_app_restart_status status =
      gkyl_vlasov_app_read_from_frame(app, app_args.restart_frame);

    if (status.io_status != GKYL_ARRAY_RIO_SUCCESS) {
      gkyl_vlasov_app_cout(
        app, stderr, "*** Failed to read restart file! (%s)\n",
        gkyl_array_rio_status_msg(status.io_status)
      );
      goto freeresources;
    }

    frame_curr = status.frame;
    t_curr = status.stime;

    gkyl_vlasov_app_cout(app, stdout, "Restarting from frame %d", frame_curr);
    gkyl_vlasov_app_cout(app, stdout, " at time = %g\n", t_curr);
  } else {
    gkyl_vlasov_app_apply_ic(app, t_curr);
  }

  // Create trigger for field energy.
  int field_energy_calcs = ctx.field_energy_calcs;
  struct gkyl_tm_trigger fe_trig = {
    .dt = t_end / field_energy_calcs,
    .tcurr = t_curr,
    .curr = frame_curr,
  };

  calc_field_energy(&fe_trig, app, t_curr, false);

  // Create trigger for integrated moments.
  int integrated_mom_calcs = ctx.integrated_mom_calcs;
  struct gkyl_tm_trigger im_trig = {
    .dt = t_end / integrated_mom_calcs,
    .tcurr = t_curr,
    .curr = frame_curr,
  };

  calc_integrated_mom(&im_trig, app, t_curr, false);

  // Create trigger for integrated L2 norm of the distribution function.
  int integrated_L2_f_calcs = ctx.integrated_L2_f_calcs;
  struct gkyl_tm_trigger l2f_trig = {
    .dt = t_end / integrated_L2_f_calcs,
    .tcurr = t_curr,
    .curr = frame_curr,
  };

  calc_integrated_L2_f(&l2f_trig, app, t_curr, false);

  // Create trigger for IO.
  int num_frames = ctx.num_frames;
  struct gkyl_tm_trigger io_trig = {
    .dt = t_end / num_frames,
    .tcurr = gkyl_tm_trigger_anchor(t_end / num_frames, t_curr),
    .curr = frame_curr,
  };

  write_data(&io_trig, app, t_curr, false);

  // Compute initial guess of maximum stable time-step.
  double dt = t_end - t_curr;

  // The requested time-step is shortened near the end of the simulation so that
  // the final step lands exactly on t_end.
  bool is_dt_clipped = false; // Was the requested dt shortened below the stable dt?
  bool is_last_step = true; // Does the requested dt reach t_end?

  // Initialize small time-step check.
  double dt_init = -1.0, dt_failure_tol = ctx.dt_failure_tol;
  int num_failures = 0, num_failures_max = ctx.num_failures_max;

  long step = 1;
  while ((t_curr < t_end) && (step <= app_args.num_steps)) {
    gkyl_vlasov_app_cout(app, stdout, "Taking time-step %ld at t = %g ...", step, t_curr);
    struct gkyl_update_status status = gkyl_vlasov_update(app, dt);
    gkyl_vlasov_app_cout(app, stdout, " dt = %g\n", status.dt_actual);

    if (!status.success) {
      gkyl_vlasov_app_cout(app, stdout, "** Update method failed! Aborting simulation ....\n");
      break;
    }

    // Only a step that took the full requested dt counts as shortened/final.
    bool took_requested_dt = status.dt_actual == dt;
    bool was_dt_clipped = is_dt_clipped && took_requested_dt;
    if (is_last_step && took_requested_dt) {
      // Avoid round-off leaving t_curr just short of t_end.
      t_curr = t_end;
      // Trigger times are accumulated sums and can exceed t_end by round-off.
      // Snap them so the final frame and diagnostics are still produced.
      snap_trigger_to_t_end(&fe_trig, t_end);
      snap_trigger_to_t_end(&im_trig, t_end);
      snap_trigger_to_t_end(&l2f_trig, t_end);
      snap_trigger_to_t_end(&io_trig, t_end);
    } else {
      t_curr += status.dt_actual;
    }

    // Request the next time-step. If the remaining time fits in one stable step,
    // take exactly the remaining time; if it fits in less than two, split it into
    // two equal steps so the final step is never a sliver of the stable dt.
    double t_left = t_end - t_curr;
    dt = status.dt_suggested;
    is_dt_clipped = false;
    is_last_step = false;
    if (t_left <= dt) {
      dt = t_left;
      is_dt_clipped = true;
      is_last_step = true;
    } else if (t_left < 2.0 * dt) {
      dt = 0.5 * t_left;
      is_dt_clipped = true;
    }

    calc_field_energy(&fe_trig, app, t_curr, false);
    calc_integrated_mom(&im_trig, app, t_curr, false);
    calc_integrated_L2_f(&l2f_trig, app, t_curr, false);
    write_data(&io_trig, app, t_curr, false);

    if (dt_init < 0.0) {
      dt_init = status.dt_actual;
    } else if (!was_dt_clipped && status.dt_actual < dt_failure_tol * dt_init) {
      num_failures += 1;

      gkyl_vlasov_app_cout(app, stdout, "WARNING: Time-step dt = %g", status.dt_actual);
      gkyl_vlasov_app_cout(app, stdout, " is below %g*dt_init ...", dt_failure_tol);
      gkyl_vlasov_app_cout(app, stdout, " num_failures = %d\n", num_failures);
      if (num_failures >= num_failures_max) {
        gkyl_vlasov_app_cout(app, stdout, "ERROR: Time-step was below %g*dt_init ", dt_failure_tol);
        gkyl_vlasov_app_cout(
          app, stdout, "%d consecutive times. Aborting simulation ....\n", num_failures_max
        );

        calc_field_energy(&fe_trig, app, t_curr, true);
        calc_integrated_mom(&im_trig, app, t_curr, true);
        calc_integrated_L2_f(&l2f_trig, app, t_curr, true);
        write_data(&io_trig, app, t_curr, true);

        break;
      }
    } else {
      num_failures = 0;
    }

    step += 1;
  }

  calc_field_energy(&fe_trig, app, t_curr, false);
  calc_integrated_mom(&im_trig, app, t_curr, false);
  calc_integrated_L2_f(&l2f_trig, app, t_curr, false);
  write_data(&io_trig, app, t_curr, false);
  gkyl_vlasov_app_stat_write(app);

  struct gkyl_vlasov_stat stat = gkyl_vlasov_app_stat(app);

  gkyl_vlasov_app_cout(app, stdout, "\n");
  gkyl_vlasov_app_cout(app, stdout, "Number of update calls %ld\n", stat.nup);
  gkyl_vlasov_app_cout(app, stdout, "Number of forward-Euler calls %ld\n", stat.nfeuler);
  gkyl_vlasov_app_cout(app, stdout, "Number of RK stage-2 failures %ld\n", stat.nstage_2_fail);
  if (stat.nstage_2_fail > 0) {
    gkyl_vlasov_app_cout(
      app, stdout, "  Max rel dt diff for RK stage-2 failures %g\n", stat.stage_2_dt_diff[1]
    );
    gkyl_vlasov_app_cout(
      app, stdout, "  Min rel dt diff for RK stage-2 failures %g\n", stat.stage_2_dt_diff[0]
    );
  }
  gkyl_vlasov_app_cout(app, stdout, "Number of RK stage-3 failures %ld\n", stat.nstage_3_fail);
  gkyl_vlasov_app_cout(app, stdout, "Species RHS calc took %g secs\n", stat.species_rhs_tm);
  gkyl_vlasov_app_cout(
    app, stdout, "Species collisions RHS calc took %g secs\n", stat.species_coll_tm
  );
  gkyl_vlasov_app_cout(app, stdout, "Field RHS calc took %g secs\n", stat.field_rhs_tm);
  gkyl_vlasov_app_cout(
    app, stdout, "Species collisional moments took %g secs\n", stat.species_coll_mom_tm
  );
  gkyl_vlasov_app_cout(app, stdout, "Total updates took %g secs\n", stat.total_tm);

  gkyl_vlasov_app_cout(app, stdout, "Number of write calls %ld\n", stat.n_io);
  double io_tm =
    stat.field_io_tm + stat.species_io_tm + stat.field_diag_io_tm + stat.species_diag_io_tm;
  gkyl_vlasov_app_cout(app, stdout, "IO time took %g secs \n", io_tm);

freeresources:
  // Free resources after simulation completion.
  gkyl_comm_release(comm);
  gkyl_wv_eqn_release(elc_euler);
  gkyl_wv_eqn_release(pos_euler);
  gkyl_vlasov_app_release(app);

mpifinalize:
#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return 0;
}

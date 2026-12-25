#include <math.h>

#include <stdio.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_const.h>
#include <gkyl_eqn_type.h>
#include <gkyl_fem_poisson_bctype.h>
#include <gkyl_gen_miller_eqdsk.h>
#include <gkyl_gyrokinetic.h>
#include <gkyl_gyrokinetic_run.h>
#include <gkyl_math.h>

#include <rt_arg_parse.h>

// Vertical-limiter variant of rt_gk_tcv_iwl_adapt_source_num_3x2v_p1.c.
// Recycling decays exponentially in physical major radius away from the wall.
// Computational coordinates are (psi, alpha, normalized poloidal arc length).
// Keep the original outer surface and put the LCFS at 2/5 of the uniform psi grid;
// this slightly changes the inner surface. Nx must therefore be divisible by 5.
// Density, temperature, and core-source Gaussian envelopes use the minor-radius
// coordinate and Miller angle. These profiles are independent of alpha; only the binormal
// domain width needs conversion by Cy. The meter-based y bounds are translated by a
// Miller geometry function.

// Shared by both plates and the recycling profile.
static const double limiter_R = 0.6609822678209822;

// Define the context of the simulation. This stores global parameters.
struct gk_app_ctx {
  int cdim, vdim;
  // Geometry and magnetic field parameters
  double Zvert_axis, Rmajor_axis, a_shift, R0, rminor_LCFS, x_inner, r0, B0, kappa, delta, q0, Cy,
    Bref, x_LCFS;
  struct gkyl_gen_miller_eqdsk_inp miller;
  gkyl_gen_miller_eqdsk *equilibrium; // Flux table for profile callbacks; owned by main.
  const struct gk_geometry *geo; // Borrowed host geometry, valid during the simulation.
  // Plasma parameters
  int num_species;
  double me, qe, mi, qi, n0, Te0, Ti0, c_s, rho_s;
  // Collision parameters
  double nuFrac, nuElc, nuIon;
  // Source parameters
  int num_sources;
  bool adapt_energy_srcCORE, adapt_particle_srcCORE;
  double center_srcCORE[3], sigma_srcCORE[3];
  double energy_srcCORE, particle_srcCORE;
  double floor_srcCORE;
  bool adapt_energy_srcRECY, adapt_particle_srcRECY;
  double decay_length_srcRECY; // Exponential decay length in positive R [m].
  double energy_srcRECY, particle_srcRECY;
  double floor_srcRECY;
  // Grid parameters
  double Lx, Ly, Lz;
  double x_min, x_max, y_min, y_max, z_min, z_max;
  int Nx, Ny, Nz, Nvpar, Nmu;
  int cells[GKYL_MAX_DIM], poly_order;
  double vpar_max_elc, mu_max_elc, vpar_max_ion, mu_max_ion;
  // Simulation control parameters
  double t_end, write_phase_freq;
  int num_frames, int_diag_calc_num, num_failures_max;
  double dt_failure_tol;
};

static void
miller_kappa(double t, const double *xc, double *GKYL_RESTRICT out, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  out[0] = app->kappa;
}

static void
miller_delta(double t, const double *xc, double *GKYL_RESTRICT out, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  out[0] = app->delta;
}

static void
miller_a_shift(double t, const double *xc, double *GKYL_RESTRICT out, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  out[0] = app->a_shift;
}

static double
qsafety(double R, void *ctx)
{
  // Evaluate the cubic fit to the TCV negative-triangularity q profile (discharge 65130).
  return ((497.3420166252413 * R - 1408.736172826569) * R + 1331.4134861681464) * R -
         419.00692601227627;
}

static double
psi_at_rMrlo(const struct gk_app_ctx *app, double rMrlo)
{
  // Convert the minor radial coordinate r-r_min (rMrlo) to poloidal flux (psi).
  return gkyl_gen_miller_eqdsk_psi_at_r(app->equilibrium, rMrlo + app->rminor_LCFS - app->x_inner);
}

static double
rMrlo_at_psi(const struct gk_app_ctx *app, double psi)
{
  // Minor radial coordinate r-r_min (rMrlo) for a given poloidal flux (psi).
  return gkyl_gen_miller_eqdsk_r_at_psi(app->equilibrium, psi) - app->rminor_LCFS + app->x_inner;
}

void
limiter_shape_lower(double s, double *RZ)
{
  // Must return (R(s=0),Z(s=0)) = (0.6609822678209822, 0.1414361745000000).
  RZ[0] = limiter_R;
  RZ[1] = -0.7 * s + 0.1414361745000000;
}

void
limiter_shape_upper(double s, double *RZ)
{
  // Must return (R(s=0),Z(s=0)) = (0.6609822678209822, 0.1414361745000000).
  RZ[0] = limiter_R;
  RZ[1] = 0.7 * s + 0.1414361745000000;
}

struct source_profile_ctx {
  const struct gk_app_ctx *app;
  double center[3], sigma[3], floor;
};

static void
source_profile(double t, const double *xn, double *fout, void *ctx)
{
  // A source Gaussian in the analytic input's radial coordinate and Miller angle.
  const struct source_profile_ctx *src = ctx;
  double x = rMrlo_at_psi(src->app, xn[0]);
  double theta = gkyl_gen_miller_eqdsk_theta_at_theta_tok(src->app->equilibrium, xn[2]);
  double dx = (x - src->center[0]) / src->sigma[0];
  // The analytic input wraps parallel Gaussian distances in the IWL domain.
  double dtheta = remainder(theta - src->center[2], src->app->Lz) / src->sigma[2];
  fout[0] = exp(-0.5 * (dx * dx + dtheta * dtheta)) + src->floor;
}

/**
 * Store the borrowed host geometry before source projection.
 *
 * @param geo Host geometry owned by the app.
 * @param ctx Simulation context.
 */
static void
set_geo_ptr_in_ctx(const struct gk_geometry *geo, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  app->geo = geo;
}

/**
 * Evaluate recycling with exponential penetration from the vertical limiter.
 *
 * @param t Evaluation time.
 * @param xn Computational coordinates (psi, alpha, normalized poloidal arc length).
 * @param fout Output dimensionless source shape in fout[0].
 * @param ctx Simulation context with initialized host geometry.
 */
static void
recycling_profile(double t, const double *xn, double *fout, void *ctx)
{
  const struct gk_app_ctx *app = ctx;
  double cylindrical[3];
  gkyl_gk_geometry_geo_int_comp2cyl_coords(app->geo, xn, cylindrical);
  // Clamp interpolation undershoots at the wall; the peak envelope is one.
  double distance = fmax(0.0, cylindrical[0] - limiter_R);
  fout[0] = exp(-distance / app->decay_length_srcRECY) + app->floor_srcRECY;
}

static void
zero_func(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
}

static void
density_init(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // Density fit at the minor radius corresponding to psi.
  struct gk_app_ctx *app = ctx;
  double x = rMrlo_at_psi(app, xn[0]);
  double n0 = 5e19;
  double x0 = -0.03;
  double c1 = 0.5;
  double c2 = 8.0;
  double c3 = 0.005;
  fout[0] = n0 * (c1 * (1. + tanh(c2 * (-10 * (x + x0)))) + c3);
}

// Electron density initial condition, with a small perturbation along y to break symmetry and
// test conservation.
static void
density_init_elc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  density_init(t, xn, fout, ctx);
  fout[0] *= 1.0 + 1e-3 * sin(2.0 * M_PI * app->Cy * xn[1] / app->Ly);
}

static void
temp_elc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // Electron temperature fit at the minor radius corresponding to psi.
  struct gk_app_ctx *app = ctx;
  double x = rMrlo_at_psi(app, xn[0]);
  double T0 = 200 * GKYL_ELEMENTARY_CHARGE;
  double x0 = -0.03; // position of the transition region
  double c0 = 1.3; // multiplicative factor
  double c1 = 0.5; // control the temperature at the _core
  double c2 = 8.0; // control the width of the transition region
  double c3 = 0.1; // control the temperature at the SOL
  fout[0] = c0 * T0 * (c1 * (1. + tanh(c2 * (-10 * (x + x0)))) + c3);
}

static void
temp_ion(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // Ion temperature fit at the minor radius corresponding to psi.
  struct gk_app_ctx *app = ctx;
  double x = rMrlo_at_psi(app, xn[0]);
  double T0 = 200 * GKYL_ELEMENTARY_CHARGE;
  double x0 = -0.04; // position of the transition region
  double c0 = 1.0; // multiplicative factor
  double c1 = 0.5; // control the temperature at the _core
  double c2 = 3.0; // control the width of the transition region
  double c3 = 0.2; // control the temperature at the SOL
  fout[0] = c0 * T0 * (c1 * (1. + tanh(c2 * (-10 * (x + x0)))) + c3);
}

static void
mapc2p_vel_elc(double t, const double *vc, double *GKYL_RESTRICT vp, void *ctx)
{
  // Map electron velocity coordinates to physical parallel velocity and magnetic moment.
  struct gk_app_ctx *app = ctx;
  double vpar_max_elc = app->vpar_max_elc;
  double mu_max_elc = app->mu_max_elc;
  double cvpar = vc[0], cmu = vc[1];
  // Linear map up to vpar_max/2, then quadratic.
  if (fabs(cvpar) <= 0.5) {
    vp[0] = vpar_max_elc * cvpar;
  } else if (cvpar < -0.5) {
    vp[0] = -vpar_max_elc * 2.0 * pow(cvpar, 2);
  } else {
    vp[0] = vpar_max_elc * 2.0 * pow(cvpar, 2);
  }
  // Quadratic map in mu.
  vp[1] = mu_max_elc * pow(cmu, 2);
}

static void
mapc2p_vel_ion(double t, const double *vc, double *GKYL_RESTRICT vp, void *ctx)
{
  // Map ion velocity coordinates to physical parallel velocity and magnetic moment.
  struct gk_app_ctx *app = ctx;
  double vpar_max_ion = app->vpar_max_ion;
  double mu_max_ion = app->mu_max_ion;
  double cvpar = vc[0], cmu = vc[1];
  // Linear map up to vpar_max/2, then quadratic.
  if (fabs(cvpar) <= 0.5) {
    vp[0] = vpar_max_ion * cvpar;
  } else if (cvpar < -0.5) {
    vp[0] = -vpar_max_ion * 2.0 * pow(cvpar, 2);
  } else {
    vp[0] = vpar_max_ion * 2.0 * pow(cvpar, 2);
  }
  // Quadratic map in mu.
  vp[1] = mu_max_ion * pow(cmu, 2);
}

static bool
create_ctx(struct gk_app_ctx *out)
{
  // Build the Miller equilibrium and derive the simulation parameters from it.
  // Simulation context (out) must remain alive while geometry functions run.
  // Return true when the equilibrium was created successfully.

  int cdim = 3, vdim = 2; // Dimensionality.
  // Universal constant parameters.
  double eps0 = GKYL_EPSILON0, eV = GKYL_ELEMENTARY_CHARGE;
  double mp = GKYL_PROTON_MASS, me = GKYL_ELECTRON_MASS;
  double qi = eV; // ion charge
  double qe = -eV; // electron charge

  // Geometry and magnetic field.
  double Zvert_axis = 0.1414361745; // Magnetic axis height [m], passed explicitly to the generator.
  double Rmajor_axis = 0.8867856264; // Magnetic axis major radius [m].
  double bmag_axis = 1.4; // Magnetic field at the magnetic axis [T].
  double R_LCFSmid = 1.0870056099999; // Major radius of the LCFS at the outboard midplane [m].
  double x_inner = 0.04; // Radial extent inside LCFS
  double x_outer = 0.08; // Radial extent outside LCFS
  double R0 = R_LCFSmid + 0.5 * (x_outer - x_inner); // Physical outboard reference radius [m].
  double a_shift = 0.5; // Parameter in Shafranov shift.
  double kappa = 1.4; // Elongation (=1 for no elongation).
  double delta = -0.38; // Triangularity (=0 for no triangularity).
  double Ly_length_over_rho_s = 150.0; // Length of binormal domain divided by rho_s.

  // Miller shape functions need the final context address.
  *out = (struct gk_app_ctx){
    .cdim = cdim,
    .vdim = vdim,
    .a_shift = a_shift,
    .kappa = kappa,
    .delta = delta,
  };

  out->miller = (struct gkyl_gen_miller_eqdsk_inp){
    .input_coord_limits_type =
      {GKYL_GK_GEOMETRY_COORD_RADIAL_R_OMP, GKYL_GK_GEOMETRY_COORD_BINORMAL_LENGTH, 0},
    .Rmajor_axis = Rmajor_axis,
    .Zvert_axis = Zvert_axis,
    .bmag_axis = -fabs(bmag_axis),
    .Rmajor_LCFS = R_LCFSmid,
    .kappa = miller_kappa,
    .kappa_ctx = out,
    .delta = miller_delta,
    .delta_ctx = out,
    .a_shift = miller_a_shift,
    .a_shift_ctx = out,
    .qsafety = qsafety,
    .has_Rmajor_omp_bounds = true,
  };
  double rminor_LCFS = gkyl_gen_miller_eqdsk_rminor_at_R_omp(&out->miller, R_LCFSmid);
  printf("Rmajor_axis = %.16e\n", Rmajor_axis);
  printf("R_LCFSmid = %.16e\n", R_LCFSmid);
  printf("rminor_LCFS = %.16e\n", rminor_LCFS);
  double outer_R = gkyl_gen_miller_eqdsk_R_omp_at_rminor(&out->miller, rminor_LCFS + x_outer);
  out->miller.Rmajor_omp_bounds[0] = Rmajor_axis;
  out->miller.Rmajor_omp_bounds[1] = outer_R;
  out->equilibrium = gkyl_gen_miller_eqdsk_inew(&out->miller);
  if (!out->equilibrium) {
    return false;
  }

  rminor_LCFS = gkyl_gen_miller_eqdsk_get_info(out->equilibrium)->rminor_LCFS;
  printf("rminor_LCFS = %.16e\n", rminor_LCFS);
  printf("Rmajor_axis-rminor_LCFS = %.16e\n", Rmajor_axis - rminor_LCFS);
  double B0 = gkyl_gen_miller_eqdsk_bmag_at_RZ(out->equilibrium, R0, Zvert_axis);
  if (!isfinite(B0) || B0 <= 0) {
    gkyl_gen_miller_eqdsk_release(out->equilibrium);
    out->equilibrium = NULL;
    return false;
  }

  // Plasma parameters. Chosen based on the value of a cubic sline
  // between the last TS data inside the LCFS and the probe data in
  // in the far SOL, near R=0.475 m.
  int num_species = 2;
  double AMU = 2.01410177811;
  double mi = mp * AMU; // Deuterium ions.
  double Te0 = 100 * eV; // Electron reference temperature [J].
  double Ti0 = 100 * eV; // Ion reference temperature [J].
  double n0 = 2.0e19; // Reference density [1/m^3].
  double Bref = 1.129; // Reference magnetic field [T].
  double vte = sqrt(Te0 / me), vti = sqrt(Ti0 / mi);
  double c_s = sqrt(Te0 / mi);
  double omega_ci = fabs(qi * B0 / mi);
  double rho_s = c_s / omega_ci;

  double Lx = x_inner + x_outer; // Width of the x domain [m].
  out->rminor_LCFS = rminor_LCFS;
  out->x_inner = x_inner;
  double x_LCFS =
    gkyl_round_to_e16_9(gkyl_gen_miller_eqdsk_get_info(out->equilibrium)->psi_boundary);
  double psi_upper = psi_at_rMrlo(out, Lx);
  double psi_lower = (x_LCFS - 0.4 * psi_upper) / 0.6;
  double x_min = gkyl_gen_miller_eqdsk_R_omp_at_psi(out->equilibrium, psi_lower);
  double psi_bounds[2] = {psi_lower, psi_upper};
  double requested_Ly = Ly_length_over_rho_s * rho_s;
  double y_bounds[2] = {-0.5 * requested_Ly, 0.5 * requested_Ly};
  struct gkyl_gen_miller_eqdsk_binormal_extent binormal;
  if (!gkyl_gen_miller_eqdsk_set_binormal_extents(
        out->equilibrium, psi_bounds, y_bounds, &binormal
      )) {
    gkyl_gen_miller_eqdsk_release(out->equilibrium);
    out->equilibrium = NULL;
    return false;
  }
  double r0 = binormal.r0, q0 = binormal.q0, Cy = binormal.Cy, Ly = binormal.Ly;
  double y_min = y_bounds[0], y_max = y_bounds[1];

  double Lz = 2. * M_PI - 1e-10; // Domain size along magnetic field.
  double z_min = -Lz / 2.;
  double z_max = Lz / 2.;

  // Collision frequencies
  double nuFrac = 0.1;
  // Electron-electron collision freq.
  double logLambdaElc = 6.6 - 0.5 * log(n0 / 1e20) + 1.5 * log(Ti0 / eV);
  double nuElc = nuFrac * logLambdaElc * pow(eV, 4) * n0 /
                 (6 * sqrt(2.) * pow(M_PI, 3. / 2.) * pow(eps0, 2) * sqrt(me) * pow(Te0, 3. / 2.));
  // Ion-ion collision freq.
  double logLambdaIon = 6.6 - 0.5 * log(n0 / 1e20) + 1.5 * log(Ti0 / eV);
  double nuIon = nuFrac * logLambdaIon * pow(eV, 4) * n0 /
                 (12 * pow(M_PI, 3. / 2.) * pow(eps0, 2) * sqrt(mi) * pow(Ti0, 3. / 2.));

  // Source parameters
  int num_sources = 2;
  double P_exp = 0.34e6; // P_sol measured [W]
  double vol_frac = 1.0 / binormal.n_tor; // Toroidal fraction of the simulation box.
  // Injection power normalized to the volume fraction and per species [W].
  double P_inj = P_exp * vol_frac / num_species;
  // Core source:
  // - Injects the prescribed power in the core region.
  // - Replaces particles lost through the inner radial boundary.
  bool adapt_energy_srcCORE =
    true; // The source will compensate the losses in energy according to given boundaries.
  bool adapt_particle_srcCORE =
    true; // The source will compensate the losses in particle according to given boundaries.
  double energy_srcCORE = P_inj; // What the source must inject in energy [W]
  double particle_srcCORE = 0.0; // What the source must inject in particle [1/s]
  double center_srcCORE[3] = {0.0, 0.0, -Lz / 4}; // This is the position of the ion source,
  double sigma_srcCORE[3] = {0.03 * Lx, 0.0, Lz / 6}; // the electron source will be at +Lz/4.
  double floor_srcCORE = 1e-10;
  // Recycling source:
  // - Reinjects particles that are absorbed by the wall.
  // - Energy is free to leave the system.
  // - Uniform along the vertical limiter, decaying exponentially into positive R.
  bool adapt_energy_srcRECY = false;
  bool adapt_particle_srcRECY = true;
  double energy_srcRECY = 0.0; // [W]
  double particle_srcRECY = 0.0; // [1/s]
  double decay_length_srcRECY = 0.01; // Major-radius e-folding length [m].
  double floor_srcRECY = 1e-10;

  // Grid parameters (reduced resolution for the regression test, minimal recommended values in comments)
  int Nx = 40 / 4; // The LCFS is at 2/5 of the domain, so Nx must be divisible by 5.
  int Ny = 16 / 4;
  int Nz = 12 / 3;
  int Nvpar = 12 / 3;
  int Nmu = 8 / 4;
  int poly_order = 1;
  // Velocity box dimensions
  double vpar_max_elc = 5. * vte;
  double mu_max_elc = 1. * me * pow(4 * vte, 2) / (2 * B0);
  double vpar_max_ion = 5. * vti;
  double mu_max_ion = 1. * mi * pow(4 * vti, 2) / (2 * B0);
  double t_end = 1.e-6;
  int num_frames = 1;
  double write_phase_freq = 1.0;
  int int_diag_calc_num = num_frames * 100;
  double dt_failure_tol = 1.0e-3; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct gk_app_ctx ctx_tmp = {
    .cdim = cdim,
    .vdim = vdim,
    .Zvert_axis = Zvert_axis,
    .Rmajor_axis = Rmajor_axis,
    .miller = out->miller,
    .equilibrium = out->equilibrium,
    .R0 = R0,
    .rminor_LCFS = rminor_LCFS,
    .x_inner = x_inner,
    .r0 = r0,
    .B0 = B0,
    .a_shift = a_shift,
    .kappa = kappa,
    .delta = delta,
    .q0 = q0,
    .Cy = Cy,
    .c_s = c_s,
    .rho_s = rho_s,
    .Lx = Lx,
    .Ly = Ly,
    .Lz = Lz,
    .x_min = x_min,
    .x_max = outer_R,
    .x_LCFS = x_LCFS,
    .y_min = y_min,
    .y_max = y_max,
    .z_min = z_min,
    .z_max = z_max,
    .Bref = Bref,
    .num_species = num_species,
    .me = me,
    .qe = qe,
    .mi = mi,
    .qi = qi,
    .n0 = n0,
    .Te0 = Te0,
    .Ti0 = Ti0,
    .nuFrac = nuFrac,
    .nuElc = nuElc,
    .nuIon = nuIon,
    .num_sources = num_sources,
    .adapt_energy_srcCORE = adapt_energy_srcCORE,
    .adapt_particle_srcCORE = adapt_particle_srcCORE,
    .center_srcCORE = {center_srcCORE[0], center_srcCORE[1], center_srcCORE[2]},
    .sigma_srcCORE = {sigma_srcCORE[0], sigma_srcCORE[1], sigma_srcCORE[2]},
    .energy_srcCORE = energy_srcCORE,
    .particle_srcCORE = particle_srcCORE,
    .floor_srcCORE = floor_srcCORE,
    .adapt_energy_srcRECY = adapt_energy_srcRECY,
    .adapt_particle_srcRECY = adapt_particle_srcRECY,
    .decay_length_srcRECY = decay_length_srcRECY,
    .energy_srcRECY = energy_srcRECY,
    .particle_srcRECY = particle_srcRECY,
    .floor_srcRECY = floor_srcRECY,
    .Nx = Nx,
    .Ny = Ny,
    .Nz = Nz,
    .Nvpar = Nvpar,
    .Nmu = Nmu,
    .cells = {Nx, Ny, Nz, Nvpar, Nmu},
    .poly_order = poly_order,
    .vpar_max_elc = vpar_max_elc,
    .mu_max_elc = mu_max_elc,
    .vpar_max_ion = vpar_max_ion,
    .mu_max_ion = mu_max_ion,
    .write_phase_freq = write_phase_freq,
    .t_end = t_end,
    .num_frames = num_frames,
    .int_diag_calc_num = int_diag_calc_num,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
  };

  *out = ctx_tmp;
  return true;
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

  struct gk_app_ctx ctx = {0}; // Stable context for Miller callbacks and profiles.
  bool initialized = create_ctx(&ctx);

  int cells_x[ctx.cdim], cells_v[ctx.vdim];
  for (int d = 0; d < ctx.cdim; d++) {
    cells_x[d] = APP_ARGS_CHOOSE(app_args.xcells[d], ctx.cells[d]);
  }
  for (int d = 0; d < ctx.vdim; d++) {
    cells_v[d] = APP_ARGS_CHOOSE(app_args.vcells[d], ctx.cells[ctx.cdim + d]);
  }

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(app_args.use_mpi, app_args.use_gpu, stderr);

  int failed = !initialized || cells_x[0] < 5 || cells_x[0] % 5 != 0;
  int any_failed;
  gkyl_comm_allreduce_host(comm, GKYL_INT, GKYL_MAX, 1, &failed, &any_failed);
  if (any_failed) {
    fprintf(stderr, "TCV Miller input requires a valid equilibrium and Nx divisible by 5.\n");
    gkyl_gen_miller_eqdsk_release(ctx.equilibrium);
    gkyl_gyrokinetic_comms_release(comm);
#ifdef GKYL_HAVE_MPI
    if (app_args.use_mpi) {
      MPI_Finalize();
    }
#endif
    return 1;
  }

  int rank;
  gkyl_comm_get_rank(comm, &rank);
  if (rank == 0) {
    printf(
      "TCV Miller: R_omp=[%.12g, %.12g] m, psi_LCFS=%.12g Wb/rad (2/5 of radial grid).\n",
      ctx.x_min, ctx.x_max, ctx.x_LCFS
    );
  }

  struct source_profile_ctx core_elc = {
    .app = &ctx,
    .center = {ctx.center_srcCORE[0], 0, -ctx.center_srcCORE[2]},
    .sigma = {ctx.sigma_srcCORE[0], 0, ctx.sigma_srcCORE[2]},
    .floor = ctx.floor_srcCORE,
  };
  struct source_profile_ctx core_ion = core_elc;
  core_ion.center[2] = ctx.center_srcCORE[2];

  // Definition of the sources projections.
  struct gkyl_gyrokinetic_projection proj_srcCORE_e = {
    .proj_id = GKYL_PROJ_MAXWELLIAN_GAUSSIAN,
    .configuration_profile = source_profile,
    .configuration_profile_ctx = &core_elc,
    .total_num_particles = ctx.particle_srcCORE,
    .total_kin_energy = ctx.energy_srcCORE,
    .temp_max = 5.0 * ctx.Te0,
    .temp_min = 0.1 * ctx.Te0,
    .f_floor = ctx.floor_srcCORE,
  };
  struct gkyl_gyrokinetic_projection proj_srcCORE_i = {
    .proj_id = GKYL_PROJ_MAXWELLIAN_GAUSSIAN,
    .configuration_profile = source_profile,
    .configuration_profile_ctx = &core_ion,
    .total_num_particles = ctx.particle_srcCORE,
    .total_kin_energy = ctx.energy_srcCORE,
    .temp_max = 5.0 * ctx.Ti0,
    .temp_min = 0.1 * ctx.Ti0,
    .f_floor = ctx.floor_srcCORE,
  };
  struct gkyl_gyrokinetic_projection proj_srcRECY_e = {
    .proj_id = GKYL_PROJ_MAXWELLIAN_GAUSSIAN,
    .configuration_profile = recycling_profile,
    .configuration_profile_ctx = &ctx,
    .total_num_particles = ctx.particle_srcRECY,
    .total_kin_energy = ctx.energy_srcRECY,
    .temp_max = 5.0 * ctx.Te0,
    .temp_min = 0.1 * ctx.Te0,
    .f_floor = ctx.floor_srcRECY,
  };
  struct gkyl_gyrokinetic_projection proj_srcRECY_i = {
    .proj_id = GKYL_PROJ_MAXWELLIAN_GAUSSIAN,
    .configuration_profile = recycling_profile,
    .configuration_profile_ctx = &ctx,
    .total_num_particles = ctx.particle_srcRECY,
    .total_kin_energy = ctx.energy_srcRECY,
    .temp_max = 5.0 * ctx.Ti0,
    .temp_min = 0.1 * ctx.Ti0,
    .f_floor = ctx.floor_srcRECY,
  };

  // Definition of the source adaptation structures.
  struct gkyl_gyrokinetic_adapt_source adapt_srcCORE_e = {
    .adapt_to_species = "elc",
    .adapt_particle = ctx.adapt_particle_srcCORE,
    .adapt_energy = ctx.adapt_energy_srcCORE,
    .num_boundaries = 1, // Only the inner radial boundary.
    .dir = {0},
    .edge = {GKYL_LOWER_EDGE},
  };
  struct gkyl_gyrokinetic_adapt_source adapt_srcCORE_i = {
    .adapt_to_species = "ion",
    .adapt_particle = ctx.adapt_particle_srcCORE,
    .adapt_energy = ctx.adapt_energy_srcCORE,
    .num_boundaries = 1, // Only the inner radial boundary.
    .dir = {0},
    .edge = {GKYL_LOWER_EDGE},
  };
  struct gkyl_gyrokinetic_adapt_source adapt_srcRECY_e = {
    .adapt_to_species = "ion", // Adapted to ions to maintain neutrality.
    .adapt_particle = ctx.adapt_particle_srcRECY,
    .adapt_energy = ctx.adapt_energy_srcRECY,
    .num_boundaries = 3, // outer radial boundary + both z boundaries.
    .dir = {0, 2, 2},
    .edge = {GKYL_UPPER_EDGE, GKYL_LOWER_EDGE, GKYL_UPPER_EDGE},
  };
  struct gkyl_gyrokinetic_adapt_source adapt_srcRECY_i = {
    .adapt_to_species = "ion",
    .adapt_particle = ctx.adapt_particle_srcRECY,
    .adapt_energy = ctx.adapt_energy_srcRECY,
    .num_boundaries = 3, // outer radial boundary + both z boundaries.
    .dir = {0, 2, 2},
    .edge = {GKYL_UPPER_EDGE, GKYL_LOWER_EDGE, GKYL_UPPER_EDGE},
  };

  // Electrons
  struct gkyl_gyrokinetic_species elc = {
    .name = "elc",
    .charge = ctx.qe,
    .mass = ctx.me,
    .vdim = ctx.vdim,
    .lower = {-1.0 / sqrt(2.0), 0.0},
    .upper = {1.0 / sqrt(2.0), 1.0},
    .cells = {cells_v[0], cells_v[1]},
    .polarization_density = ctx.n0,

    .mapc2p = {.mapping = mapc2p_vel_elc, .ctx = &ctx},

    .projection =
      {
        .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
        .ctx_density = &ctx,
        .ctx_upar = &ctx,
        .ctx_temp = &ctx,
        .density = density_init_elc,
        .upar = zero_func,
        .temp = temp_elc,
      },

    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .nu_frac = ctx.nuFrac,
        .den_ref = ctx.n0, // Density used to calculate coulomb logarithm
        .temp_ref = ctx.Te0, // Temperature used to calculate coulomb logarithm
        .num_cross_collisions = 1,
        .collide_with = {"ion"},
      },

    .source =
      {
        .source_id = GKYL_PROJ_SOURCE,
        .num_sources = ctx.num_sources,
        .num_adapt_sources = ctx.num_sources,
        .projection[0] = proj_srcCORE_e,
        .adapt[0] = adapt_srcCORE_e,
        .projection[1] = proj_srcRECY_e,
        .adapt[1] = adapt_srcRECY_e,
        .diagnostics =
          {
            .num_diag_moments = 1,
            .diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
            .num_integrated_diag_moments = 1,
            .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
          },
      },

    .bcs =
      {
        {.dir = 0, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_ABSORB},
        {.dir = 0, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_ABSORB},
        {.dir = 2, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
        {.dir = 2, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
      },

    .num_diag_moments = 9,
    .diag_moments =
      {GKYL_F_MOMENT_HAMILTONIAN, GKYL_F_MOMENT_BIMAXWELLIAN, GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1,
       GKYL_F_MOMENT_M2PAR, GKYL_F_MOMENT_M2PERP, GKYL_F_MOMENT_M2, GKYL_F_MOMENT_M3PAR,
       GKYL_F_MOMENT_M3PERP},

    .num_integrated_diag_moments = 1,
    .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},

    .boundary_flux_diagnostics =
      {
        .num_diag_moments = 1,
        .diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
        .num_integrated_diag_moments = 1,
        .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
      },

    .time_rate_diagnostics = true,
    .num_balance_diags = 2,
    .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY},
  };

  // Ions
  struct gkyl_gyrokinetic_species ion = {
    .name = "ion",
    .charge = ctx.qi,
    .mass = ctx.mi,
    .vdim = ctx.vdim,
    .lower = {-1.0 / sqrt(2.0), 0.0},
    .upper = {1.0 / sqrt(2.0), 1.0},
    .cells = {cells_v[0], cells_v[1]},
    .polarization_density = ctx.n0,

    .mapc2p = {.mapping = mapc2p_vel_ion, .ctx = &ctx},

    .projection =
      {
        .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
        .ctx_density = &ctx,
        .ctx_upar = &ctx,
        .ctx_temp = &ctx,
        .density = density_init,
        .upar = zero_func,
        .temp = temp_ion,
      },

    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .nu_frac = ctx.nuFrac,
        .den_ref = ctx.n0, // Density used to calculate coulomb logarithm
        .temp_ref = ctx.Ti0, // Temperature used to calculate coulomb logarithm
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
      },

    .source =
      {
        .source_id = GKYL_PROJ_SOURCE,
        .num_sources = ctx.num_sources,
        .num_adapt_sources = ctx.num_sources,
        .projection[0] = proj_srcCORE_i,
        .adapt[0] = adapt_srcCORE_i,
        .projection[1] = proj_srcRECY_i,
        .adapt[1] = adapt_srcRECY_i,
        .diagnostics =
          {
            .num_diag_moments = 1,
            .diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
            .num_integrated_diag_moments = 1,
            .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
          },
      },

    .bcs =
      {
        {.dir = 0, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_ABSORB},
        {.dir = 0, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_ABSORB},
        {.dir = 2, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
        {.dir = 2, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
      },

    .num_diag_moments = 9,
    .diag_moments =
      {GKYL_F_MOMENT_HAMILTONIAN, GKYL_F_MOMENT_BIMAXWELLIAN, GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1,
       GKYL_F_MOMENT_M2PAR, GKYL_F_MOMENT_M2PERP, GKYL_F_MOMENT_M2, GKYL_F_MOMENT_M3PAR,
       GKYL_F_MOMENT_M3PERP},

    .num_integrated_diag_moments = 1,
    .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},

    .boundary_flux_diagnostics =
      {
        .num_diag_moments = 1,
        .diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
        .num_integrated_diag_moments = 1,
        .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
      },

    .time_rate_diagnostics = true,
    .num_balance_diags = 2,
    .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY},
  };

  struct gkyl_poisson_bias_line target_corner_bcs[] = {
    {
      .perp_dirs = {0, 2}, // Directions perpendicular to line.
      .perp_coords = {ctx.x_LCFS, ctx.z_min}, // Coordinates of the line in perpendicular directions.
      .val = 0.0, // Biasing value.
    },
    {
      .perp_dirs = {0, 2}, // Directions perpendicular to line.
      .perp_coords = {ctx.x_LCFS, ctx.z_max}, // Coordinates of the line in perpendicular directions.
      .val = 0.0, // Biasing value.
    },
  };

  struct gkyl_poisson_bias_line_list bias_line_list = {.num_bias_line = 2, .bl = target_corner_bcs};

  // field
  struct gkyl_gyrokinetic_field field = {
    .gkfield_id = GKYL_GK_FIELD_ES,
    .polarization_bmag = ctx.Bref,
    .poisson_bcs =
      {
        {.dir = 0, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_FIELD_DIRICHLET, .value = {0.0}},
        {.dir = 0, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_FIELD_DIRICHLET, .value = {0.0}},
      },
    .bias_line_list = &bias_line_list,
    .time_rate_diagnostics = true,
  };

  // The app writes <app-name>-miller.geqdsk and initializes numerical tokamak geometry.
  // It also derives the LCFS split and core twist shifts from that equilibrium.
  struct gkyl_gyrokinetic_geometry geometry = {
    .geometry_id = GKYL_GEOMETRY_MILLER,
    .miller_grid_info = ctx.miller,
    .set_gk_geometry = set_geo_ptr_in_ctx,
    .set_gk_geometry_ctx = &ctx,
    .tok_grid_info =
      {
        .plate_spec = true,
        .plate_func_lower = limiter_shape_lower,
        .plate_func_upper = limiter_shape_upper,
      },
  };

  // Parallelism
  struct gkyl_app_parallelism_inp parallelism = {
    .comm = comm,
    .cuts = {app_args.cuts[0], app_args.cuts[1], app_args.cuts[2]},
    .use_gpu = app_args.use_gpu,
  };

  // Binormal angle alpha uses y = Cy*alpha; rho_s is the reference sound gyroradius.
  struct gkyl_msgpack_map_elem additional_metadata[] = {
    {.key = "limiter_R", .elem_type = GKYL_MP_DOUBLE, .dval = limiter_R},
    {.key = "decay_length_srcRECY", .elem_type = GKYL_MP_DOUBLE, .dval = ctx.decay_length_srcRECY},
    {.key = "Cy", .elem_type = GKYL_MP_DOUBLE, .dval = ctx.Cy},
    {.key = "rho_s", .elem_type = GKYL_MP_DOUBLE, .dval = ctx.rho_s},
    {.key = "Rmajor_axis", .elem_type = GKYL_MP_DOUBLE, .dval = ctx.Rmajor_axis},
    {.key = "Te0", .elem_type = GKYL_MP_DOUBLE, .dval = ctx.Te0},
    {.key = "c_s", .elem_type = GKYL_MP_DOUBLE, .dval = ctx.c_s},
  };

  // GK app
  struct gkyl_gk app_inp = {

    .cfl_frac_omegaH = 1.0e9,
    .cfl_frac = 1.0,

    .cdim = ctx.cdim,
    .lower = {ctx.x_min, ctx.y_min, ctx.z_min},
    .upper = {ctx.x_max, ctx.y_max, ctx.z_max},
    .cells = {cells_x[0], cells_x[1], cells_x[2]},
    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,

    .geometry = geometry,

    .num_periodic_dir = 1,
    .periodic_dirs = {1},

    .diagnostics =
      {.num_balance_diags = 2, .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY}},

    .num_species = ctx.num_species,
    .species = {elc, ion},

    .field = field,

    .parallelism = parallelism,

    .metadata =
      {
        .num_attributes = sizeof(additional_metadata) / sizeof(additional_metadata[0]),
        .attributes = additional_metadata,
      },
  };

  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp.name, sizeof(app_inp.name), "%s", app_args.app_name);

  struct gkyl_gyrokinetic_run_inp run_inp = {
    .app_inp = app_inp,
    .time_stepping =
      {
        .t_end = ctx.t_end,
        .num_frames = ctx.num_frames,
        .write_phase_freq = ctx.write_phase_freq,
        .int_diag_calc_num = ctx.int_diag_calc_num,
        .dt_failure_tol = ctx.dt_failure_tol,
        .num_failures_max = ctx.num_failures_max,
        .is_restart = app_args.is_restart,
        .restart_frame = app_args.restart_frame,
        .num_steps = app_args.num_steps,
      },
  };

  gkyl_gyrokinetic_run_simulation(&run_inp);

  gkyl_gen_miller_eqdsk_release(ctx.equilibrium);

  gkyl_gyrokinetic_comms_release(comm);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return 0;
}

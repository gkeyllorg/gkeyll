#include <math.h>
#include <stdio.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_const.h>
#include <gkyl_eqn_type.h>
#include <gkyl_fem_poisson_bctype.h>
#include <gkyl_gyrokinetic.h>
#include <gkyl_gyrokinetic_run.h>
#include <gkyl_math.h>

#include <rt_arg_parse.h>

// Define the context of the simulation. This stores global parameters.
struct gk_app_ctx {
  int cdim, vdim;
  // Geometry and magnetic field parameters
  double a_shift, Z_axis, R_axis, R0, a_mid, r0, B0, kappa, delta, q0, Cy, Bref;
  double kperp;
  // Plasma parameters
  double me, qe, mi, qi, n0, Te0, Ti0;
  // Collision parameters
  double nuFrac, nuElc, nuIon;
  // Source parameters
  int num_sources;
  double center_src[2], sigma_src[2];
  double energy_src, particle_src;
  double floor_src;
  // Grid parameters
  double x;
  double Lz;
  double z_min, z_max;
  int Nz, Nvpar, Nmu;
  int cells[GKYL_MAX_DIM], poly_order;
  double vpar_max_elc, mu_max_elc, vpar_max_ion, mu_max_ion;
  // Simulation control parameters
  double t_end, write_phase_freq;
  int num_frames, int_diag_calc_num, num_failures_max;
  double dt_failure_tol;
};

// Geometry related functions
double
r_x(double x, double a_mid)
{
  return x + a_mid;
}

// cubic polynomial fit to TCV NT q profile (discharge #65130)
double
qprofile(double R)
{
  double qfit[4] = {484.0615913225881, -1378.25993228584, 1309.3099150729233, -414.13270311478726};
  return qfit[0] * pow(R, 3) + qfit[1] * pow(R, 2) + qfit[2] * R + qfit[3];
}

double
R_rtheta(double r, double theta, void *ctx)
{
  // Major radius as a function of minor radius r and poloidal angle theta.
  struct gk_app_ctx *app = ctx;
  double a_shift = app->a_shift;
  double R_axis = app->R_axis;
  double delta = app->delta;
  return R_axis - a_shift * r * r / (2. * R_axis) + r * cos(theta + asin(delta) * sin(theta));
}

double
Z_rtheta(double r, double theta, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  double Z_axis = app->Z_axis;
  double kappa = app->kappa;
  return Z_axis + kappa * r * sin(theta);
}

double
dRdr(double r, double theta, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  double a_shift = app->a_shift;
  double R_axis = app->R_axis;
  double delta = app->delta;
  return -a_shift * r / (R_axis) + cos(theta + asin(delta) * sin(theta));
}

double
dRdtheta(double r, double theta, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  double delta = app->delta;
  return -r * sin(theta + asin(delta) * sin(theta)) * (1. + asin(delta) * cos(theta));
}

double
dZdr(double r, double theta, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  double kappa = app->kappa;
  return kappa * sin(theta);
}

double
dZdtheta(double r, double theta, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  double kappa = app->kappa;
  return kappa * r * cos(theta);
}

double
Jr(double r, double theta, void *ctx)
{
  return R_rtheta(r, theta, ctx) * (dRdr(r, theta, ctx) * dZdtheta(r, theta, ctx) -
                                    dRdtheta(r, theta, ctx) * dZdr(r, theta, ctx));
}

struct integrand_ctx {
  struct gk_app_ctx *app_ctx;
  double r;
};

double
integrand(double t, void *int_ctx)
{
  struct integrand_ctx *inctx = int_ctx;
  double r = inctx->r;
  struct gk_app_ctx *app = inctx->app_ctx;
  return Jr(r, t, app) / pow(R_rtheta(r, t, app), 2);
}

double
Bphi(double R, void *ctx)
{
  // Toroidal magnetic field.
  struct gk_app_ctx *app = ctx;
  double B0 = app->B0;
  double R0 = app->R0;
  return B0 * R0 / R;
}

double
dPsidr(double r, double theta, void *ctx)
{
  struct gk_app_ctx *app = ctx;
  struct integrand_ctx tmp_ctx = {.app_ctx = app, .r = r};
  struct gkyl_qr_res integral;
  integral = gkyl_dbl_exp(integrand, &tmp_ctx, 0., 2. * M_PI, 7, 1e-10);

  double R = R_rtheta(r, theta, ctx);
  double Bt = Bphi(R, ctx);
  double R_omp = R_rtheta(r, 0.0, ctx);
  return (R * Bt / (2. * M_PI * qprofile(R_omp))) * integral.res;
}

double
alpha(double r, double theta, double phi, void *ctx)
{
  double twrap = theta;
  while (twrap < -M_PI) {
    twrap = twrap + 2. * M_PI;
  }
  while (M_PI < twrap) {
    twrap = twrap - 2. * M_PI;
  }

  struct gk_app_ctx *app = ctx;
  struct integrand_ctx tmp_ctx = {.app_ctx = app, .r = r};
  struct gkyl_qr_res integral;
  if (0. < twrap) {
    integral = gkyl_dbl_exp(integrand, &tmp_ctx, 0., twrap, 7, 1e-10);
  } else {
    integral = gkyl_dbl_exp(integrand, &tmp_ctx, twrap, 0., 7, 1e-10);
    integral.res = -integral.res;
  }

  double R = R_rtheta(r, theta, ctx);
  double Bt = Bphi(R, ctx);

  return phi - R * Bt * integral.res / dPsidr(r, theta, ctx);
}

double
gradr(double r, double theta, void *ctx)
{
  return (R_rtheta(r, theta, ctx) / Jr(r, theta, ctx)) *
         sqrt(pow(dRdtheta(r, theta, ctx), 2) + pow(dZdtheta(r, theta, ctx), 2));
}

void
zero_func(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
}

// Density initial condition (like TCV exp profile)
void
density_init(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double z = xn[0];
  struct gk_app_ctx *app = ctx;
  fout[0] = app->n0 * exp(-pow(z / (app->Lz / 4.), 2));
}

// Electron temperature initial conditions
void
temp_elc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double z = xn[0];
  struct gk_app_ctx *app = ctx;
  fout[0] = app->Te0;
}

// Ion temperature initial conditions
void
temp_ion(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double z = xn[0];
  struct gk_app_ctx *app = ctx;
  fout[0] = app->Ti0;
}

// Geometry evaluation functions for the gk app
void
mapc2p(double t, const double *xc, double *GKYL_RESTRICT xp, void *ctx)
{
  double x = xc[0], y = xc[1], z = xc[2];
  struct gk_app_ctx *app = ctx;
  double Cy = app->Cy;
  double a_mid = app->a_mid;
  double r = r_x(x, a_mid);
  // Map to cylindrical (R, Z, phi) coordinates.
  double R = R_rtheta(r, z, ctx);
  double Z = Z_rtheta(r, z, ctx);
  double phi = y / Cy + alpha(r, z, 0, ctx);
  // Map to Cartesian (X, Y, Z) coordinates.
  double X = R * cos(phi);
  double Y = R * sin(phi);
  xp[0] = X;
  xp[1] = Y;
  xp[2] = Z;
}

// Taken from rt gk d3d 3x2c, is this the non uniform v grid mapping?
void
mapc2p_vel_elc(double t, const double *vc, double *GKYL_RESTRICT vp, void *ctx)
{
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

void
mapc2p_vel_ion(double t, const double *vc, double *GKYL_RESTRICT vp, void *ctx)
{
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

void
bfield_func(double t, const double *xc, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xc[0], y = xc[1], z = xc[2];
  struct gk_app_ctx *app = ctx;
  double a_mid = app->a_mid;
  double Cy = app->Cy;
  double r = r_x(x, a_mid);
  double Bt = Bphi(R_rtheta(r, z, ctx), ctx);
  double Bp = dPsidr(r, z, ctx) / R_rtheta(r, z, ctx) * gradr(r, z, ctx);

  double drdtheta = dRdtheta(r, z, ctx);
  double dzdtheta = dZdtheta(r, z, ctx);
  double den = sqrt(pow(drdtheta, 2) + pow(dzdtheta, 2));
  double B_r = Bp * drdtheta / den;
  double B_z = Bp * dzdtheta / den;
  double phi = y / Cy + alpha(r, z, 0, ctx);
  double R = R_rtheta(r, z, ctx);

  // xc are computational coords.
  // Set Cartesian components of magnetic field.
  fout[0] = B_r * cos(phi) + Bt * sin(phi);
  fout[1] = B_r * sin(phi) - Bt * cos(phi);
  fout[2] = B_z;
}

struct gk_app_ctx
create_ctx(void)
{
  int cdim = 1, vdim = 2; // Dimensionality.
  // Universal constant parameters.
  double eps0 = GKYL_EPSILON0, eV = GKYL_ELEMENTARY_CHARGE;
  double mp = GKYL_PROTON_MASS, me = GKYL_ELECTRON_MASS;
  double qi = eV; // ion charge
  double qe = -eV; // electron charge

  // Geometry and magnetic field.
  double a_shift = 0.5; // Parameter in Shafranov shift.
  double Z_axis = 0.1414361745; // Magnetic axis height [m].
  double R_axis = 0.8867856264; // Magnetic axis major radius [m].
  double B_axis = 1.4; // Magnetic field at the magnetic axis [T].
  double R_LCFSmid = 1.0870056099999; // Major radius of the LCFS at the outboard midplane [m
  double x = 0.02; // Radial position, in terms of distance from the LCFS.
  double Rmid_max = R_LCFSmid + x; // Maximum midplane major radius of simulation box [m].
  double R0 = Rmid_max; // Major radius of the simulation box [m].

  // Perpendicular wavenumber (k_perp) times ion sound gyroradius (rho_s).
  double kperpRhos = 0.15;

  // Minor radius at outboard midplane [m]. Redefine it with
  // Shafranov shift, to ensure LCFS radial location.
  double a_mid =
    fabs(a_shift) < 1e-13 ?
      R_LCFSmid - R_axis :
      R_axis / a_shift -
        sqrt(R_axis * (R_axis - 2 * a_shift * R_LCFSmid + 2 * a_shift * R_axis)) / a_shift;

  double r0 = R0 - R_axis; // Minor radius of the simulation box [m].
  double B0 = B_axis * (R_axis / R0); // Magnetic field magnitude in the simulation box [T].
  double kappa = 1.4; // Elongation (=1 for no elongation).
  double delta = -0.38; // Triangularity (=0 for no triangularity).

  // Plasma parameters. Chosen based on the value of a cubic sline
  // between the last TS data inside the LCFS and the probe data in
  // in the far SOL, near R=0.475 m.
  double AMU = 2.01410177811;
  double mi = mp * AMU; // Deuterium ions.
  double Te0 = 10 * eV;
  double Ti0 = 10 * eV;
  double n0 = 1.0e18; // [1/m^3]
  double Bref = B0; // Reference magnetic field [T].
  double vte = sqrt(Te0 / me), vti = sqrt(Ti0 / mi); // Thermal speeds.
  double c_s = sqrt(Te0 / mi);
  double omega_ci = fabs(qi * B0 / mi);
  double rho_s = c_s / omega_ci;

  // Configuration domain parameters
  double q0 = qprofile(R0); // Safety factor in the center of domain.
  double Cy = r0 / q0; // Normalization in binormal coordinate.

  double Lz = 2. * M_PI; // Domain size along magnetic field.
  double z_min = -Lz / 2.;
  double z_max = Lz / 2.;

  // Collision frequencies
  // We note that initial profile are unstable for the full collision frequency (nu=1.0).
  // This factor can be increased once a saturated state is reached.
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
  int num_sources = 1;
  double P_exp = 0.34e6; // P_sol measured [W]
  // Fixed source:
  // - Injects energy only in the core region (0.25MW per species).
  // - The particles injection is only the one that are lost through the inner radial boundary.
  double energy_src = P_exp; // What the source must inject in energy [W]
  double particle_src = Ti0 / P_exp; // What the source must inject in particle [1/s]
  double center_src[2] = {0.0}; // This is the position of the ion source,
  double sigma_src[2] = {Lz / 6}; //  the electron source will be at +Lz/2.
  double floor_src = 1e-10;

  // Grid parameters
  int Nz = 16;
  int Nvpar = 8;
  int Nmu = 8;
  int poly_order = 1;
  // Velocity box dimensions
  double vpar_max_elc = 5. * vte;
  double mu_max_elc = me * pow(4 * vte, 2) / (2 * B0);
  double vpar_max_ion = 5. * vti;
  double mu_max_ion = mi * pow(4 * vti, 2) / (2 * B0);
  double t_end = 1.e-6; // Should take 8 time steps
  int num_frames = 1;
  double write_phase_freq = 1.0;
  int int_diag_calc_num = num_frames * 100;
  double dt_failure_tol = 1.0e-3; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct gk_app_ctx ctx = {
    .cdim = cdim,
    .vdim = vdim,
    .a_shift = a_shift,
    .R_axis = R_axis,
    .R0 = R0,
    .a_mid = a_mid,
    .r0 = r0,
    .B0 = B0,
    .kappa = kappa,
    .delta = delta,
    .q0 = q0,
    .Cy = Cy,
    .Lz = Lz,
    .z_min = z_min,
    .z_max = z_max,
    .kperp = kperpRhos / rho_s,
    .Bref = Bref,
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

    .center_src = {center_src[0]},
    .sigma_src = {sigma_src[0]},
    .energy_src = energy_src,
    .particle_src = particle_src,
    .floor_src = floor_src,

    .Nz = Nz,
    .Nvpar = Nvpar,
    .Nmu = Nmu,
    .cells = {Nz, Nvpar, Nmu},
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
  return ctx;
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

  struct gk_app_ctx ctx = create_ctx(); // context for init functions

  int cells_x[ctx.cdim], cells_v[ctx.vdim];
  for (int d = 0; d < ctx.cdim; d++) {
    cells_x[d] = APP_ARGS_CHOOSE(app_args.xcells[d], ctx.cells[d]);
  }
  for (int d = 0; d < ctx.vdim; d++) {
    cells_v[d] = APP_ARGS_CHOOSE(app_args.vcells[d], ctx.cells[ctx.cdim + d]);
  }

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(app_args.use_mpi, app_args.use_gpu, stderr);

  // Projection parameters for the sources.
  struct gkyl_gyrokinetic_projection proj_src_e = {
    .proj_id = GKYL_PROJ_MAXWELLIAN_GAUSSIAN,
    .gaussian_mean = {ctx.center_src[0]},
    .gaussian_std_dev = {ctx.sigma_src[0]},
    .total_num_particles = ctx.particle_src,
    .total_kin_energy = ctx.energy_src,
    .temp_max = 5.0 * ctx.Te0,
    .temp_min = 0.1 * ctx.Te0,
    .f_floor = ctx.floor_src,
  };
  struct gkyl_gyrokinetic_projection proj_src_i = {
    .proj_id = GKYL_PROJ_MAXWELLIAN_GAUSSIAN,
    .gaussian_mean = {ctx.center_src[0]},
    .gaussian_std_dev = {ctx.sigma_src[0]},
    .total_num_particles = ctx.particle_src,
    .total_kin_energy = ctx.energy_src,
    .temp_max = 5.0 * ctx.Te0,
    .temp_min = 0.1 * ctx.Te0,
    .f_floor = ctx.floor_src,
  };

  // Fill the species structures.
  struct gkyl_gyrokinetic_species elc = {
    .name = "elc",
    .charge = ctx.qe,
    .mass = ctx.me,
    .vdim = ctx.vdim,
    .cells = {cells_v[0], cells_v[1]},
    .polarization_density = ctx.n0,

    .lower = {-1.0 / sqrt(2.0), 0.0},
    .upper = {1.0 / sqrt(2.0), 1.0},
    .mapc2p = {.mapping = mapc2p_vel_elc, .ctx = &ctx},

    .projection =
      {
        .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
        .ctx_density = &ctx,
        .ctx_upar = &ctx,
        .ctx_temp = &ctx,
        .density = density_init,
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
        .projection[0] = proj_src_e,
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
        {
          .dir = 0,
          .edge = GKYL_LOWER_EDGE,
          .type = GKYL_BC_GK_SPECIES_SHEATH_SURROGATE,
          .aux_str = "gyrokinetic/data/nn_model/nn_model_sheath_bc_conv_MPE.kann",
        },
        {
          .dir = 0,
          .edge = GKYL_UPPER_EDGE,
          .type = GKYL_BC_GK_SPECIES_SHEATH_SURROGATE,
          .aux_str = "gyrokinetic/data/nn_model/nn_model_sheath_bc_conv_MPE.kann",
        },
      },

    .num_diag_moments = 9,
    .diag_moments =
      {GKYL_F_MOMENT_HAMILTONIAN, GKYL_F_MOMENT_BIMAXWELLIAN, GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1,
       GKYL_F_MOMENT_M2PAR, GKYL_F_MOMENT_M2PERP, GKYL_F_MOMENT_M2, GKYL_F_MOMENT_M3PAR,
       GKYL_F_MOMENT_M3PERP},
    .num_integrated_diag_moments = 1,
    .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
    .boundary_flux_diagnostics =
      {.num_integrated_diag_moments = 1, .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN}},
    .num_time_rate_diagnostics = 1,
    .time_rate_diagnostics = {GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT_INTEGRATED_MOMENTS},
    .num_balance_diags = 2,
    .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY},
  };

  // ions
  struct gkyl_gyrokinetic_species ion = {
    .name = "ion",
    .charge = ctx.qi,
    .mass = ctx.mi,
    .vdim = ctx.vdim,
    .cells = {cells_v[0], cells_v[1]},
    .polarization_density = ctx.n0,

    .lower = {-1.0 / sqrt(2.0), 0.0},
    .upper = {1.0 / sqrt(2.0), 1.0},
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
        .projection[0] = proj_src_i,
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
        {.dir = 0, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
        {.dir = 0, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
      },

    .num_diag_moments = 9,
    .diag_moments =
      {GKYL_F_MOMENT_HAMILTONIAN, GKYL_F_MOMENT_BIMAXWELLIAN, GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1,
       GKYL_F_MOMENT_M2PAR, GKYL_F_MOMENT_M2PERP, GKYL_F_MOMENT_M2, GKYL_F_MOMENT_M3PAR,
       GKYL_F_MOMENT_M3PERP},
    .num_integrated_diag_moments = 1,
    .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
    .boundary_flux_diagnostics =
      {.num_integrated_diag_moments = 1, .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN}},
    .num_time_rate_diagnostics = 1,
    .time_rate_diagnostics = {GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT_INTEGRATED_MOMENTS},
    .num_balance_diags = 2,
    .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY},
  };

  // Field.
  struct gkyl_gyrokinetic_field field = {
    .kperpSq = ctx.kperp * ctx.kperp,
    .polarization_bmag = ctx.Bref,
    .time_rate_diagnostics = true,
  };

  // Geometry
  struct gkyl_gyrokinetic_geometry geometry = {
    .geometry_id = GKYL_GEOMETRY_MAPC2P,
    .world = {0.},
    .mapc2p = mapc2p, // Mapping of computational to physical space.
    .c2p_ctx = &ctx,
    .bfield_func = bfield_func, // magnetic field
    .bfield_ctx = &ctx,
  };

  // Parallelism
  struct gkyl_app_parallelism_inp parallelism = {
    .comm = comm,
    .cuts = {app_args.cuts[0]},
    .use_gpu = app_args.use_gpu,
  };

  // GK app
  struct gkyl_gk app_inp = {
    .cfl_frac_omegaH = 1.0,
    .cfl_frac = 1.0,

    .cdim = ctx.cdim,
    .lower = {ctx.z_min},
    .upper = {ctx.z_max},
    .cells = {cells_x[0]},
    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,

    .geometry = geometry,

    .num_periodic_dir = 0,

    .diagnostics =
      {.num_balance_diags = 2, .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY}},

    .num_species = 2,
    .species = {elc, ion},

    .field = field,

    .parallelism = parallelism,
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
    .print_verbosity = {.enabled = true, .frequency = 0.01, .disable_timings = true},
  };

  gkyl_gyrokinetic_run_simulation(&run_inp);

  gkyl_gyrokinetic_comms_release(comm);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return 0;
}

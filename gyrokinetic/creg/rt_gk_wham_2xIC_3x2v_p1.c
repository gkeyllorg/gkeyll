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

// Define the context of the simulation. This is basically all the globals
struct gk_mirror_ctx {
  int cdim, vdim; // Dimensionality.

  // Plasma parameters
  double mi;
  double qi;
  double me;
  double qe;
  double Te0;
  double n0;
  double B_p;
  double beta;
  double tau;
  double Ti0;
  double kperpRhos;
  // Collision frequencies.
  double logLambdaElc;
  double logLambdaIon;
  double nuElc;
  double nuIon;
  double nuElcIon;
  double nuIonElc;
  // Thermal speeds.
  double vti;
  double vte;
  double c_s;
  // Gyrofrequencies and gyroradii.
  double omega_ci;
  double rho_s;
  double kperp; // Perpendicular wavenumber in SI units.
  // Axial coordinate Z extents. Endure that Z=0 is not on
  double z_min;
  double z_max;
  double psi_min;
  double psi_max;
  double z_m;
  // Physics parameters at mirror throat
  double n_m;
  double Te_m;
  double Ti_m;
  double Ti_perp0;
  double Ti_par0;
  double Ti_perp_m;
  double Ti_par_m;
  double Te_perp0;
  double Te_par0;
  double Te_perp_m;
  double Te_par_m;
  double cs_m;
  // Source parameters
  double NSrcIon;
  double lineLengthSrcIon;
  double sigSrcIon;
  double NSrcFloorIon;
  double TSrc0Ion;
  double TSrcFloorIon;
  double NSrcElc;
  double lineLengthSrcElc;
  double sigSrcElc;
  double NSrcFloorElc;
  double TSrc0Elc;
  double TSrcFloorElc;
  // Grid parameters
  double vpar_max_ion;
  double vpar_max_elc;
  double mu_max_ion;
  double mu_max_elc;
  int Nx;
  int Ny;
  int Nz;
  int Nvpar;
  int Nmu;
  int cells[GKYL_MAX_DIM]; // Number of cells in all directions.
  int poly_order;
  double t_end; // End time.
  int num_frames; // Number of output frames.
  double
    write_phase_freq; // Frequency of writing phase-space diagnostics (as a fraction of num_frames).
  int int_diag_calc_num; // Number of integrated diagnostics computations (=INT_MAX for every step).
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.
};

// -- Source functions.
void
eval_density_elc_source(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct gk_mirror_ctx *app = ctx;
  double psi = xn[0]; // Magnetic flux function psi of field line.
  double z = xn[1];
  double NSrc = app->NSrcElc;
  double zSrc = app->lineLengthSrcElc;
  double sigSrc = app->sigSrcElc;
  double NSrcFloor = app->NSrcFloorElc;
  if (fabs(z) <= app->z_m) {
    fout[0] = fmax(
      NSrcFloor, (NSrc / sqrt(2.0 * M_PI * pow(sigSrc, 2.))) *
                   exp(-1 * pow((z - zSrc), 2) / (2.0 * pow(sigSrc, 2.)))
    );
  } else {
    fout[0] = 1e-16;
  }
}

void
eval_upar_elc_source(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
}

void
eval_temp_elc_source(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  double psi = xn[0]; // Magnetic flux function psi of field line.
  double z = xn[1];
  double sigSrc = app->sigSrcElc;
  double TSrc0 = app->TSrc0Elc;
  double Tfloor = app->TSrcFloorElc;
  if (fabs(z) <= 2.0 * sigSrc) {
    fout[0] = TSrc0;
  } else {
    fout[0] = Tfloor;
  }
}

void
eval_density_ion_source(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  struct gk_mirror_ctx *app = ctx;
  double psi = xn[0]; // Magnetic flux function psi of field line.
  double z = xn[1];
  double NSrc = app->NSrcIon;
  double zSrc = app->lineLengthSrcIon;
  double sigSrc = app->sigSrcIon;
  double NSrcFloor = app->NSrcFloorIon;
  if (fabs(z) <= app->z_m) {
    fout[0] = fmax(
      NSrcFloor, (NSrc / sqrt(2.0 * M_PI * pow(sigSrc, 2))) *
                   exp(-1 * pow((z - zSrc), 2) / (2.0 * pow(sigSrc, 2)))
    );
  } else {
    fout[0] = 1e-16;
  }
}

void
eval_upar_ion_source(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = 0.0;
}

void
eval_temp_ion_source(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  double psi = xn[0]; // Magnetic flux function psi of field line.
  double z = xn[1];
  double sigSrc = app->sigSrcIon;
  double TSrc0 = app->TSrc0Ion;
  double Tfloor = app->TSrcFloorIon;
  if (fabs(z) <= 2.0 * sigSrc) {
    fout[0] = TSrc0;
  } else {
    fout[0] = Tfloor;
  }
}

// Potential initial condition
void
eval_potential(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  double psi = xn[0]; // Magnetic flux function psi of field line.
  double z = xn[1];
  double z_m = app->z_m;
  double sigma = 0.9 * z_m;
  double center_potential = 5.0 * app->Te0 / app->qi;
  if (fabs(z) <= sigma) {
    fout[0] = 0.5 * center_potential * (1. + tanh(10. * sigma * fabs(sigma - fabs(z))));
  } else {
    fout[0] = 0.0;
  }
}

// Electrons initial conditions
void
eval_density_elc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  double psi = xn[0]; // Magnetic flux function psi of field line.
  double z = xn[1];
  double z_m = app->z_m;
  double sigma = 0.9 * z_m;
  if (fabs(z) <= sigma) {
    fout[0] = 0.5 * app->n0 * (1. + tanh(10. * sigma * fabs(sigma - fabs(z))));
  } else {
    fout[0] = 0.5 * app->n0 * exp(-5 * (fabs(sigma - fabs(z))));
  }
}

void
eval_upar_elc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  double psi = xn[0]; // Magnetic flux function psi of field line.
  double z = xn[1];
  double cs_m = app->cs_m;
  double z_m = app->z_m;
  double z_max = app->z_max;
  if (fabs(z) <= z_m) {
    fout[0] = 0.0;
  } else {
    fout[0] =
      fabs(z) / z * cs_m * tanh(3 * (z_max - z_m) * fabs(fabs(z) - z_m)); // Maybe put a 5 here
  }
}

void
eval_temp_par_elc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  double psi = xn[0]; // Magnetic flux function psi of field line.
  double z = xn[1];
  double z_m = app->z_m;
  double Te_par0 = app->Te_par0;
  double Te_par_m = app->Te_par_m;
  if (fabs(z) <= z_m) {
    fout[0] = Te_par_m + (Te_par0 - Te_par_m) * tanh(4 * fabs(z_m - fabs(z)));
  } else {
    fout[0] = Te_par_m;
  }
}

void
eval_temp_perp_elc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  double psi = xn[0]; // Magnetic flux function psi of field line.
  double z = xn[1];
  double z_m = app->z_m;
  double Te_perp0 = app->Te_perp0;
  double Te_perp_m = app->Te_perp_m;
  if (fabs(z) <= z_m) {
    fout[0] = Te_perp_m - Te_perp0 * tanh(3. * fabs(z_m - fabs(z)));
  } else {
    fout[0] = Te_perp_m * GKYL_MAX2(1.e-3, exp(-5. * (fabs(z_m - fabs(z)))));
  }
}

// Ion initial conditions
void
eval_density_ion(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  double psi = xn[0]; // Magnetic flux function psi of field line.
  double z = xn[1];
  double z_m = app->z_m;
  double sigma = 0.9 * z_m;
  if (fabs(z) <= sigma) {
    fout[0] = 0.5 * app->n0 * (1. + tanh(10. * sigma * fabs(sigma - fabs(z))));
  } else {
    fout[0] = 0.5 * app->n0 * exp(-5 * (fabs(sigma - fabs(z))));
  }
}

void
eval_upar_ion(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  double psi = xn[0]; // Magnetic flux function psi of field line.
  double z = xn[1];
  double cs_m = app->cs_m;
  double z_m = app->z_m;
  double z_max = app->z_max;
  if (fabs(z) <= z_m) {
    fout[0] = 0.0;
  } else {
    fout[0] =
      fabs(z) / z * cs_m * tanh(3 * (z_max - z_m) * fabs(fabs(z) - z_m)); // Maybe put a 5 here
  }
}
void
eval_temp_par_ion(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  double psi = xn[0]; // Magnetic flux function psi of field line.
  double z = xn[1];
  double z_m = app->z_m;
  double Ti_par0 = app->Ti_par0;
  double Ti_par_m = app->Ti_par_m;
  if (fabs(z) <= z_m) {
    fout[0] = Ti_par_m + (Ti_par0 - Ti_par_m) * tanh(4 * fabs(z_m - fabs(z)));
  } else {
    fout[0] = Ti_par_m * GKYL_MAX2(1.e-2, 4 * log(fabs(fabs(z) - z_m) + 1));
  }
}

void
eval_temp_perp_ion(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  double psi = xn[0]; // Magnetic flux function psi of field line.
  double z = xn[1];
  double z_m = app->z_m;
  double Ti_perp0 = app->Ti_perp0;
  double Ti_perp_m = app->Ti_perp_m;
  if (fabs(z) <= z_m) {
    fout[0] = Ti_perp_m + (Ti_perp0 - Ti_perp_m) * tanh(3. * fabs(z_m - fabs(z)));
  } else {
    fout[0] = Ti_perp_m * GKYL_MAX2(1.e-3, exp(-5. * (fabs(z_m - fabs(z)))));
  }
}

// Evaluate collision frequencies
void
evalNuElc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  fout[0] = app->nuElc;
}

void
evalNuIon(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  fout[0] = app->nuIon;
}

void
evalNuElcIon(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  fout[0] = app->nuElcIon;
}

void
evalNuIonElc(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  fout[0] = app->nuIonElc;
}

void
mapc2p_vel_ion(double t, const double *vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  double vpar_max_ion = app->vpar_max_ion;
  double mu_max_ion = app->mu_max_ion;

  double cvpar = vc[0], cmu = vc[1];
  double b = 1.45;
  double linear_velocity_threshold = 1. / 3.;
  double frac_linear = 1 / b * atan(linear_velocity_threshold * tan(b));
  if (fabs(cvpar) < frac_linear) {
    double func_frac = tan(frac_linear * b) / tan(b);
    vp[0] = vpar_max_ion * func_frac * cvpar / frac_linear;
  } else {
    vp[0] = vpar_max_ion * tan(cvpar * b) / tan(b);
  }
  // Quadratic map in mu.
  vp[1] = mu_max_ion * pow(cmu, 2);
}

void
mapc2p_vel_elc(double t, const double *vc, double *GKYL_RESTRICT vp, void *ctx)
{
  struct gk_mirror_ctx *app = ctx;
  double vpar_max_elc = app->vpar_max_elc;
  double mu_max_elc = app->mu_max_elc;

  double cvpar = vc[0], cmu = vc[1];
  double b = 1.45;
  double linear_velocity_threshold = 1. / 6.;
  double frac_linear = 1 / b * atan(linear_velocity_threshold * tan(b));
  if (fabs(cvpar) < frac_linear) {
    double func_frac = tan(frac_linear * b) / tan(b);
    vp[0] = vpar_max_elc * func_frac * cvpar / frac_linear;
  } else {
    vp[0] = vpar_max_elc * tan(cvpar * b) / tan(b);
  }
  // Quadratic map in mu.
  vp[1] = mu_max_elc * pow(cmu, 2);
}

struct gk_mirror_ctx
create_ctx(void)
{
  int cdim = 3, vdim = 2; // Dimensionality.

  // Universal constant parameters.
  double eps0 = GKYL_EPSILON0;
  double mu0 = GKYL_MU0; // Not sure if this is right
  double eV = GKYL_ELEMENTARY_CHARGE;
  double mp = GKYL_PROTON_MASS; // ion mass
  double me = GKYL_ELECTRON_MASS;
  double qi = eV; // ion charge
  double qe = -eV; // electron charge

  // Plasma parameters.
  double mi = 2.014 * mp;
  double Te0 = 940 * eV;
  double n0 = 3e19;
  double B_p = 0.53;
  double beta = 0.4;
  double tau = pow(B_p, 2.) * beta / (2.0 * mu0 * n0 * Te0) - 1.;
  double Ti0 = tau * Te0;
  double kperpRhos = 0.1;

  // Collision frequencies.
  double nuFrac = 1.0;
  double logLambdaElc = 6.6 - 0.5 * log(n0 / 1e20) + 1.5 * log(Te0 / eV);
  double logLambdaIon = 6.6 - 0.5 * log(n0 / 1e20) + 1.5 * log(Ti0 / eV);
  double nuElc =
    nuFrac * logLambdaElc * pow(eV, 4.) * n0 /
    (6. * sqrt(2.) * pow(M_PI, 3. / 2.) * pow(eps0, 2.) * sqrt(me) * pow(Te0, 3. / 2.));
  double nuIon = nuFrac * logLambdaIon * pow(eV, 4.) * n0 /
                 (12 * pow(M_PI, 3. / 2.) * pow(eps0, 2.) * sqrt(mi) * pow(Ti0, 3. / 2.));
  double nuElcIon = nuElc * sqrt(2.0);
  double nuIonElc = nuElcIon * (me / mi);

  // Thermal speeds.
  double vti = sqrt(Ti0 / mi);
  double vte = sqrt(Te0 / me);
  double c_s = sqrt(Te0 / mi);

  // Gyrofrequencies and gyroradii.
  double omega_ci = eV * B_p / mi;
  double rho_s = c_s / omega_ci;

  // Perpendicular wavenumber in SI units:
  double kperp = kperpRhos / rho_s;

  // Geometry parameters.
  double z_min = -2.0;
  double z_max = 2.0;
  double z_m = 0.982544;
  double psi_min = 1e-5;
  double psi_max = 1e-3;

  // Source parameters
  double NSrcIon = 3.1715e23 / 8.0;
  double lineLengthSrcIon = 0.0;
  double sigSrcIon = z_m / 4.0;
  double NSrcFloorIon = 0.05 * NSrcIon;
  double TSrc0Ion = Ti0 * 1.25;
  double TSrcFloorIon = TSrc0Ion / 8.0;
  double NSrcElc = NSrcIon;
  double lineLengthSrcElc = lineLengthSrcIon;
  double sigSrcElc = sigSrcIon;
  double NSrcFloorElc = NSrcFloorIon;
  double TSrc0Elc = TSrc0Ion / tau;
  double TSrcFloorElc = TSrcFloorIon / tau;

  // Initial conditions parameters
  double Ti_perp0 = 10000 * eV;
  double Ti_perp_m = 15000 * eV;
  double Ti_par0 = 7500 * eV;
  double Ti_par_m = 1000 * eV;

  double Te_par0 = 1800 * eV;
  double Te_par_m = 300 * eV;
  double Te_perp0 = 2000 * eV;
  double Te_perp_m = 3000 * eV;

  // Physics parameters at mirror throat
  double n_m = 1.105617e19;
  double Te_m = 346.426583 * eV;
  double Ti_m = 3081.437703 * eV;
  double cs_m = 4.037740e5;

  // Grid parameters
  double vpar_max_elc = 20 * vte;
  double mu_max_elc = me * pow(3. * vte, 2.) / (2. * B_p);
  double vpar_max_ion = 20 * vti;
  double mu_max_ion = mi * pow(3. * vti, 2.) / (2. * B_p);
  int Nx = 4;
  int Ny = 4;
  int Nz = 8;
  int Nvpar = 8; // Number of cells in the paralell velocity direction 96
  int Nmu = 16; // Number of cells in the mu direction 192
  int poly_order = 1;

  double t_end = 1.5e-10;
  int num_frames = 1;
  double write_phase_freq =
    0.2; // Frequency of writing phase-space diagnostics (as a fraction of num_frames).
  int int_diag_calc_num = num_frames * 100;
  double dt_failure_tol = 1.0e-4; // Minimum allowable fraction of initial time-step.
  int num_failures_max = 20; // Maximum allowable number of consecutive small time-steps.

  struct gk_mirror_ctx ctx = {
    .cdim = cdim,
    .vdim = vdim,
    .mi = mi,
    .qi = qi,
    .me = me,
    .qe = qe,
    .Te0 = Te0,
    .n0 = n0,
    .B_p = B_p,
    .beta = beta,
    .tau = tau,
    .Ti0 = Ti0,
    .kperpRhos = kperpRhos,
    .logLambdaElc = logLambdaElc,
    .logLambdaIon = logLambdaIon,
    .nuElc = nuElc,
    .nuIon = nuIon,
    .nuElcIon = nuElcIon,
    .nuIonElc = nuIonElc,
    .vti = vti,
    .vte = vte,
    .c_s = c_s,
    .omega_ci = omega_ci,
    .rho_s = rho_s,
    .kperp = kperp,
    .z_min = z_min,
    .z_max = z_max,
    .z_m = z_m,
    .psi_min = psi_min,
    .psi_max = psi_max,
    .Ti_perp0 = Ti_perp0,
    .Ti_par0 = Ti_par0,
    .Ti_perp_m = Ti_perp_m,
    .Ti_par_m = Ti_par_m,
    .Te_par0 = Te_par0,
    .Te_par_m = Te_par_m,
    .Te_perp0 = Te_perp0,
    .Te_perp_m = Te_perp_m,
    .cs_m = cs_m,
    .NSrcIon = NSrcIon,
    .lineLengthSrcIon = lineLengthSrcIon,
    .sigSrcIon = sigSrcIon,
    .NSrcFloorIon = NSrcFloorIon,
    .TSrc0Ion = TSrc0Ion,
    .TSrcFloorIon = TSrcFloorIon,
    .NSrcElc = NSrcElc,
    .lineLengthSrcElc = lineLengthSrcElc,
    .sigSrcElc = sigSrcElc,
    .NSrcFloorElc = NSrcFloorElc,
    .TSrc0Elc = TSrc0Elc,
    .TSrcFloorElc = TSrcFloorElc,
    .vpar_max_ion = vpar_max_ion,
    .vpar_max_elc = vpar_max_elc,
    .mu_max_ion = mu_max_ion,
    .mu_max_elc = mu_max_elc,
    .Nx = Nx,
    .Ny = Ny,
    .Nz = Nz,
    .Nvpar = Nvpar,
    .Nmu = Nmu,
    .cells = {Nx, Ny, Nz, Nvpar, Nmu},
    .poly_order = poly_order,
    .t_end = t_end,
    .num_frames = num_frames,
    .write_phase_freq = write_phase_freq,
    .int_diag_calc_num = int_diag_calc_num,
    .dt_failure_tol = dt_failure_tol,
    .num_failures_max = num_failures_max,
  };
  return ctx;
}

// Run the 2D simulation that generates the initial conditions.
static void
run_2x_sim(
  struct gk_mirror_ctx ctx, const struct gkyl_app_args app_args, int *cells_x, int *cells_v,
  struct gkyl_comm *comm
)
{
  struct gkyl_gyrokinetic_projection elc_ic = {
    .proj_id = GKYL_PROJ_BIMAXWELLIAN,
    .ctx_density = &ctx,
    .density = eval_density_elc,
    .ctx_upar = &ctx,
    .upar = eval_upar_elc,
    .ctx_temppar = &ctx,
    .temppar = eval_temp_par_elc,
    .ctx_tempperp = &ctx,
    .tempperp = eval_temp_perp_elc,
  };

  struct gkyl_gyrokinetic_species elc = {
    .name = "elc",
    .charge = ctx.qe,
    .mass = ctx.me,
    .vdim = ctx.vdim,
    .lower = {-1.0, 0.0},
    .upper = {1.0, 1.0},
    .cells = {cells_v[0], cells_v[1]},

    .polarization_density = ctx.n0,

    .mapc2p = {.mapping = mapc2p_vel_elc, .ctx = &ctx},

    .projection = elc_ic,

    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .self_nu = evalNuElc,
        .self_nu_ctx = &ctx,
        .num_cross_collisions = 1,
        .collide_with = {"ion"},
        .cross_nu = {evalNuElcIon},
        .cross_nu_ctx = &ctx,
        .den_ref = ctx.n0,
        .temp_ref = ctx.Te0,
      },

    .source =
      {
        .source_id = GKYL_PROJ_SOURCE,
        .num_sources = 1,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
            .ctx_density = &ctx,
            .density = eval_density_elc_source,
            .ctx_upar = &ctx,
            .upar = eval_upar_elc_source,
            .ctx_temp = &ctx,
            .temp = eval_temp_elc_source,
          },
        .diagnostics =
          {
            .num_integrated_diag_moments = 1,
            .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
          },
      },

    .bcs =
      {
        {
          .dir = 0,
          .edge = GKYL_LOWER_EDGE,
          .type = GKYL_BC_GK_SPECIES_FIXED_FUNC,
          .projection = elc_ic,
        },
        {
          .dir = 0,
          .edge = GKYL_UPPER_EDGE,
          .type = GKYL_BC_GK_SPECIES_FIXED_FUNC,
          .projection = elc_ic,
        },
        {.dir = 1, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
        {.dir = 1, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
      },

    .num_diag_moments = 8,
    .diag_moments =
      {GKYL_F_MOMENT_BIMAXWELLIAN, GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2,
       GKYL_F_MOMENT_M2PAR, GKYL_F_MOMENT_M2PERP, GKYL_F_MOMENT_M3PAR, GKYL_F_MOMENT_M3PERP},

    .num_integrated_diag_moments = 2,
    .integrated_diag_moments = {GKYL_F_MOMENT_M0M1M2PARM2PERP, GKYL_F_MOMENT_HAMILTONIAN},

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

  struct gkyl_gyrokinetic_projection ion_ic = {
    .proj_id = GKYL_PROJ_BIMAXWELLIAN,
    .ctx_density = &ctx,
    .density = eval_density_ion,
    .ctx_upar = &ctx,
    .upar = eval_upar_ion,
    .ctx_temppar = &ctx,
    .temppar = eval_temp_par_ion,
    .ctx_tempperp = &ctx,
    .tempperp = eval_temp_perp_ion,
  };

  struct gkyl_gyrokinetic_species ion = {
    .name = "ion",
    .charge = ctx.qi,
    .mass = ctx.mi,
    .vdim = ctx.vdim,
    .lower = {-1.0, 0.0},
    .upper = {1.0, 1.0},
    .cells = {cells_v[0], cells_v[1]},

    .polarization_density = ctx.n0,

    .mapc2p = {.mapping = mapc2p_vel_ion, .ctx = &ctx},

    .projection = ion_ic,

    .scale_with_polarization = true,

    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .self_nu = evalNuIon,
        .self_nu_ctx = &ctx,
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
        .cross_nu = {evalNuIonElc},
        .cross_nu_ctx = &ctx,
        .den_ref = ctx.n0,
        .temp_ref = ctx.Ti0,
      },

    .source =
      {
        .source_id = GKYL_PROJ_SOURCE,
        .num_sources = 1,
        .projection[0] =
          {
            .proj_id = GKYL_PROJ_MAXWELLIAN_PRIM,
            .ctx_density = &ctx,
            .density = eval_density_ion_source,
            .ctx_upar = &ctx,
            .upar = eval_upar_ion_source,
            .ctx_temp = &ctx,
            .temp = eval_temp_ion_source,
          },
        .diagnostics =
          {
            .num_integrated_diag_moments = 1,
            .integrated_diag_moments = {GKYL_F_MOMENT_HAMILTONIAN},
          },
      },

    .bcs =
      {
        {
          .dir = 0,
          .edge = GKYL_LOWER_EDGE,
          .type = GKYL_BC_GK_SPECIES_FIXED_FUNC,
          .projection = ion_ic,
        },
        {
          .dir = 0,
          .edge = GKYL_UPPER_EDGE,
          .type = GKYL_BC_GK_SPECIES_FIXED_FUNC,
          .projection = ion_ic,
        },
        {.dir = 1, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
        {.dir = 1, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
      },

    .num_diag_moments = 8,
    .diag_moments =
      {GKYL_F_MOMENT_BIMAXWELLIAN, GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2,
       GKYL_F_MOMENT_M2PAR, GKYL_F_MOMENT_M2PERP, GKYL_F_MOMENT_M3PAR, GKYL_F_MOMENT_M3PERP},

    .num_integrated_diag_moments = 2,
    .integrated_diag_moments = {GKYL_F_MOMENT_M0M1M2PARM2PERP, GKYL_F_MOMENT_HAMILTONIAN},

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

  struct gkyl_gyrokinetic_field field = {
    .polarization_bmag = ctx.B_p,
    .poisson_bcs =
      {
        {.dir = 0, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_FIELD_NEUMANN, .value = {0.0}},
        {.dir = 0, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_FIELD_DIRICHLET, .value = {0.0}},
      },
    .polarization_potential = eval_potential,
    .polarization_potential_ctx = &ctx,
    .time_rate_diagnostics = true,
  };

  struct gkyl_mirror_geo_grid_inp grid_inp = {
    .filename_psi = "gyrokinetic/data/unit/wham_hires.geqdsk_psi.gkyl", // psi file to use
    .rclose = 0.2, // closest R to region of interest
    .zmin = -2.0, // Z of lower boundary
    .zmax = 2.0, // Z of upper boundary
    .include_axis = false, // Include R=0 axis in grid
    .fl_coord = GKYL_GEOMETRY_MIRROR_GRID_GEN_SQRT_PSI_CART_Z, // coordinate system for psi grid
  };

  // GK app
  struct gkyl_gk app_inp = {
    .name = "gk_wham_2x2v_p1",
    .cdim = ctx.cdim - 1,
    .lower = {ctx.psi_min, ctx.z_min},
    .upper = {ctx.psi_max, ctx.z_max},
    .cells = {cells_x[0], cells_x[2]},
    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,

    .geometry = {.geometry_id = GKYL_GEOMETRY_MIRROR, .world = {0.0}, .mirror_grid_info = grid_inp},

    .num_periodic_dir = 0,
    .periodic_dirs = {},

    .diagnostics =
      {.num_balance_diags = 2, .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY}},

    .num_species = 2,
    .species = {elc, ion},

    .field = field,

    .parallelism =
      {.use_gpu = app_args.use_gpu, .cuts = {app_args.cuts[0], app_args.cuts[1]}, .comm = comm},
  };

  struct gkyl_gyrokinetic_run_inp run_inp_2x = {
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
        .num_steps = 1,
      },
  };

  gkyl_gyrokinetic_run_simulation(&run_inp_2x);
}

// Run the 3D simulation using the final frame of the 2D sim as IC.
static void
run_3x_sim(
  struct gk_mirror_ctx ctx, const struct gkyl_app_args app_args, int *cells_x, int *cells_v,
  struct gkyl_comm *comm
)
{
  // Recreate projection ICs for use in boundary conditions.
  struct gkyl_gyrokinetic_projection elc_ic = {
    .proj_id = GKYL_PROJ_BIMAXWELLIAN,
    .ctx_density = &ctx,
    .density = eval_density_elc,
    .ctx_upar = &ctx,
    .upar = eval_upar_elc,
    .ctx_temppar = &ctx,
    .temppar = eval_temp_par_elc,
    .ctx_tempperp = &ctx,
    .tempperp = eval_temp_perp_elc,
  };

  struct gkyl_gyrokinetic_projection ion_ic = {
    .proj_id = GKYL_PROJ_BIMAXWELLIAN,
    .ctx_density = &ctx,
    .density = eval_density_ion,
    .ctx_upar = &ctx,
    .upar = eval_upar_ion,
    .ctx_temppar = &ctx,
    .temppar = eval_temp_par_ion,
    .ctx_tempperp = &ctx,
    .tempperp = eval_temp_perp_ion,
  };

  // ...................................................... //
  // 3D simulation using final frame of 2D sim as IC.
  // ...................................................... //

  struct gkyl_gyrokinetic_species elc3d = {
    .name = "elc",
    .charge = ctx.qe,
    .mass = ctx.me,
    .vdim = ctx.vdim,
    .lower = {-1.0, 0.0},
    .upper = {1.0, 1.0},
    .cells = {cells_v[0], cells_v[1]},

    .polarization_density = ctx.n0,

    .mapc2p = {.mapping = mapc2p_vel_elc, .ctx = &ctx},

    .init_from_file = {.type = GKYL_IC_IMPORT_F, .file_name = "gk_wham_2x2v_p1-elc_0.gkyl"},

    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .self_nu = evalNuElc,
        .self_nu_ctx = &ctx,
        .num_cross_collisions = 1,
        .collide_with = {"ion"},
        .cross_nu = {evalNuElcIon},
        .cross_nu_ctx = &ctx,
        .den_ref = ctx.n0,
        .temp_ref = ctx.Te0,
      },

    .bcs =
      {
        {
          .dir = 0,
          .edge = GKYL_LOWER_EDGE,
          .type = GKYL_BC_GK_SPECIES_FIXED_FUNC,
          .projection = elc_ic,
        },
        {
          .dir = 0,
          .edge = GKYL_UPPER_EDGE,
          .type = GKYL_BC_GK_SPECIES_FIXED_FUNC,
          .projection = elc_ic,
        },
        {.dir = 2, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
        {.dir = 2, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
      },

    .num_diag_moments = 8,
    .diag_moments =
      {GKYL_F_MOMENT_BIMAXWELLIAN, GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2,
       GKYL_F_MOMENT_M2PAR, GKYL_F_MOMENT_M2PERP, GKYL_F_MOMENT_M3PAR, GKYL_F_MOMENT_M3PERP},

    .num_integrated_diag_moments = 2,
    .integrated_diag_moments = {GKYL_F_MOMENT_M0M1M2PARM2PERP, GKYL_F_MOMENT_HAMILTONIAN},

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

  struct gkyl_gyrokinetic_species ion3d = {
    .name = "ion",
    .charge = ctx.qi,
    .mass = ctx.mi,
    .vdim = ctx.vdim,
    .lower = {-1.0, 0.0},
    .upper = {1.0, 1.0},
    .cells = {cells_v[0], cells_v[1]},

    .polarization_density = ctx.n0,

    .mapc2p = {.mapping = mapc2p_vel_ion, .ctx = &ctx},

    .init_from_file = {.type = GKYL_IC_IMPORT_F, .file_name = "gk_wham_2x2v_p1-ion_0.gkyl"},

    .collisionless = {.type = GKYL_GK_COLLISIONLESS_ES},

    .collisions =
      {
        .collision_id = GKYL_LBO_COLLISIONS,
        .self_nu = evalNuIon,
        .self_nu_ctx = &ctx,
        .num_cross_collisions = 1,
        .collide_with = {"elc"},
        .cross_nu = {evalNuIonElc},
        .cross_nu_ctx = &ctx,
        .den_ref = ctx.n0,
        .temp_ref = ctx.Ti0,
      },

    .bcs =
      {
        {
          .dir = 0,
          .edge = GKYL_LOWER_EDGE,
          .type = GKYL_BC_GK_SPECIES_FIXED_FUNC,
          .projection = ion_ic,
        },
        {
          .dir = 0,
          .edge = GKYL_UPPER_EDGE,
          .type = GKYL_BC_GK_SPECIES_FIXED_FUNC,
          .projection = ion_ic,
        },
        {.dir = 2, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
        {.dir = 2, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING},
      },

    .num_diag_moments = 8,
    .diag_moments =
      {GKYL_F_MOMENT_BIMAXWELLIAN, GKYL_F_MOMENT_M0, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_M2,
       GKYL_F_MOMENT_M2PAR, GKYL_F_MOMENT_M2PERP, GKYL_F_MOMENT_M3PAR, GKYL_F_MOMENT_M3PERP},

    .num_integrated_diag_moments = 2,
    .integrated_diag_moments = {GKYL_F_MOMENT_M0M1M2PARM2PERP, GKYL_F_MOMENT_HAMILTONIAN},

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

  struct gkyl_gyrokinetic_field field3d = {
    .polarization_bmag = ctx.B_p,
    .poisson_bcs =
      {
        {.dir = 0, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_FIELD_NEUMANN, .value = {0.0}},
        {.dir = 0, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_FIELD_DIRICHLET, .value = {0.0}},
        {.dir = 1, .edge = GKYL_LOWER_EDGE, .type = GKYL_BC_GK_FIELD_PERIODIC},
        {.dir = 1, .edge = GKYL_UPPER_EDGE, .type = GKYL_BC_GK_FIELD_PERIODIC},
      },
    .time_rate_diagnostics = true,
  };

  // GK app
  struct gkyl_mirror_geo_grid_inp grid_inp = {
    .filename_psi = "gyrokinetic/data/unit/wham_hires.geqdsk_psi.gkyl",
    .rclose = 0.2,
    .zmin = -2.0,
    .zmax = 2.0,
    .include_axis = false,
    .fl_coord = GKYL_GEOMETRY_MIRROR_GRID_GEN_SQRT_PSI_CART_Z,
  };

  struct gkyl_gk app_inp_3x = {
    .cdim = ctx.cdim,
    .lower = {ctx.psi_min, -M_PI, ctx.z_min},
    .upper = {ctx.psi_max, M_PI, ctx.z_max},
    .cells = {cells_x[0], cells_x[1], cells_x[2]},
    .poly_order = ctx.poly_order,
    .basis_type = app_args.basis_type,

    .geometry = {.geometry_id = GKYL_GEOMETRY_MIRROR, .mirror_grid_info = grid_inp},

    .num_periodic_dir = 1,
    .periodic_dirs = {1},

    .diagnostics =
      {.num_balance_diags = 2, .balance_diags = {GKYL_GK_BALANCE_PARTICLE, GKYL_GK_BALANCE_ENERGY}},

    .num_species = 2,
    .species = {elc3d, ion3d},

    .field = field3d,

    .parallelism =
      {
        .use_gpu = app_args.use_gpu,
        .cuts = {app_args.cuts[0], app_args.cuts[0], app_args.cuts[1]},
        .comm = comm,
      },
  };

  // Set app output name from the executable name (argv[0]).
  snprintf(app_inp_3x.name, sizeof(app_inp_3x.name), "%s", app_args.app_name);
  struct gkyl_gyrokinetic_run_inp run_inp3x = {
    .app_inp = app_inp_3x,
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
        .num_steps = 1,
      },
  };

  gkyl_gyrokinetic_run_simulation(&run_inp3x);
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

  struct gk_mirror_ctx ctx = create_ctx(); // Context for init functions.

  int cells_x[ctx.cdim], cells_v[ctx.vdim];
  for (int d = 0; d < ctx.cdim; d++) {
    cells_x[d] = APP_ARGS_CHOOSE(app_args.xcells[d], ctx.cells[d]);
  }
  for (int d = 0; d < ctx.vdim; d++) {
    cells_v[d] = APP_ARGS_CHOOSE(app_args.vcells[d], ctx.cells[ctx.cdim + d]);
  }

  // Construct communicator for use in app.
  struct gkyl_comm *comm = gkyl_gyrokinetic_comms_new(app_args.use_mpi, app_args.use_gpu, stderr);

  run_2x_sim(ctx, app_args, cells_x, cells_v, comm);
  run_3x_sim(ctx, app_args, cells_x, cells_v, comm);

  gkyl_gyrokinetic_comms_release(comm);

#ifdef GKYL_HAVE_MPI
  if (app_args.use_mpi) {
    MPI_Finalize();
  }
#endif

  return 0;
}
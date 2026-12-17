#pragma once

// Closed-form triad geometries (vierbein, its inverse and gradient, and Hamiltonians) of the
// annulus, cylindrical (r, z), spherical (r, theta) and Kerr-Schild coordinates, as reference
// values for the geometry the app builds from its chart and spacetime.

#include <gkyl_vlasov_triad_geom.h>
#include <gkyl_vlasov_triad_geom_priv.h>

#include "ctest_triad_preset_types.h"

static void
eval_vierbein_inv_from_vierbein(
  int vdim, evalf_t eval_vierbein, double t, const double *GKYL_RESTRICT xn,
  double *GKYL_RESTRICT fout, void *ctx
)
{
  double vierbein[GKYL_MAX_DIM * GKYL_MAX_DIM] = {0.0};
  vierbein_inv_t compute_vierbein_inv_from_vierbein = choose_vierbein_inv_kern(vdim);

  eval_vierbein(t, xn, vierbein, ctx);
  compute_vierbein_inv_from_vierbein(vierbein, fout);
}

void
eval_flat_vierbein_1v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  // Downstairs components of the Vierbeins

  // e_ij = e_i(x) . \sigma_j(x)
  double e_xx = 1.0; // Vierbein Coefficients (x-x coefficient).

  fout[0] = e_xx;
}

void
eval_flat_vierbein_2v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  // Downstairs components of the Vierbeins

  // e_ij = e_i(x) . \sigma_j(x)
  double e_xx = 1.0; // Vierbein Coefficients (x-x coefficient).
  double e_xy = 0.0; // Vierbein Coefficients (x-y coefficient).
  double e_yx = 0.0; // Vierbein Coefficients (y-x coefficient).
  double e_yy = 1.0; // Vierbein Coefficients (y-y coefficient).

  fout[0] = e_xx;
  fout[1] = e_xy;
  fout[2] = e_yx;
  fout[3] = e_yy;
}

void
eval_flat_vierbein_3v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  // Downstairs components of the Vierbeins

  // e_ij = e_i(x) . \sigma_j(x)
  double e_xx = 1.0; // Vierbein Coefficients (x-x coefficient).
  double e_xy = 0.0; // Vierbein Coefficients (x-y coefficient).
  double e_xz = 0.0; // Vierbein Coefficients (x-z coefficient).

  double e_yx = 0.0; // Vierbein Coefficients (y-x coefficient).
  double e_yy = 1.0; // Vierbein Coefficients (y-y coefficient).
  double e_yz = 0.0; // Vierbein Coefficients (y-z coefficient).

  double e_zx = 0.0; // Vierbein Coefficients (z-x coefficient).
  double e_zy = 0.0; // Vierbein Coefficients (z-y coefficient).
  double e_zz = 1.0; // Vierbein Coefficients (z-z coefficient).

  fout[0] = e_xx;
  fout[1] = e_xy;
  fout[2] = e_xz;

  fout[3] = e_yx;
  fout[4] = e_yy;
  fout[5] = e_yz;

  fout[6] = e_zx;
  fout[7] = e_zy;
  fout[8] = e_zz;
}

void
eval_spherical_rtheta_vierbein_3v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  // Downstairs components of the Vierbeins
  double r = xn[0], theta = xn[1];

  // e_ij = e_i(x) . \sigma_j(x)
  double e_rr = 1.0; // Vierbein Coefficients (r-r coefficient).
  double e_rt = 0.0; // Vierbein Coefficients (r-theta coefficient).
  double e_rp = 0.0; // Vierbein Coefficients (r-phi coefficient).

  double e_tr = 0.0; // Vierbein Coefficients (theta-r coefficient).
  double e_tt = r; // Vierbein Coefficients (theta-theta coefficient).
  double e_tp = 0.0; // Vierbein Coefficients (theta-phi coefficient).

  double e_pr = 0.0; // Vierbein Coefficients (phi-r coefficient).
  double e_pt = 0.0; // Vierbein Coefficients (phi-theta coefficient).
  double e_pp = r * sin(theta); // Vierbein Coefficients (phi-phi coefficient).

  fout[0] = e_rr;
  fout[1] = e_rt;
  fout[2] = e_rp;

  fout[3] = e_tr;
  fout[4] = e_tt;
  fout[5] = e_tp;

  fout[6] = e_pr;
  fout[7] = e_pt;
  fout[8] = e_pp;
}

void
eval_flat_vierbein_inv_1v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  eval_vierbein_inv_from_vierbein(1, eval_flat_vierbein_1v, t, xn, fout, ctx);
}

void
eval_flat_vierbein_inv_2v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  eval_vierbein_inv_from_vierbein(2, eval_flat_vierbein_2v, t, xn, fout, ctx);
}

void
eval_flat_vierbein_inv_3v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  eval_vierbein_inv_from_vierbein(3, eval_flat_vierbein_3v, t, xn, fout, ctx);
}

void
eval_spherical_rtheta_vierbein_inv_3v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  eval_vierbein_inv_from_vierbein(3, eval_spherical_rtheta_vierbein_3v, t, xn, fout, ctx);
}

void
eval_flat_vierbein_gradient_1v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  fout[0] = 0.0;
}

void
eval_flat_vierbein_gradient_2v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  for (int i = 0; i < 8; ++i) {
    fout[i] = 0.0;
  }
}

void
eval_flat_vierbein_gradient_3v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  for (int i = 0; i < 27; ++i) {
    fout[i] = 0.0;
  }
}

void
eval_spherical_rtheta_vierbein_gradient_3v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  // Downstairs components of the Vierbein Gradients
  double r = xn[0], theta = xn[1];

  // d (e_ij) / dr
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;

  fout[3] = 0.0;
  fout[4] = 1.0;
  fout[5] = 0.0;

  fout[6] = 0.0;
  fout[7] = 0.0;
  fout[8] = sin(theta);

  // d (e_ij) / dtheta
  fout[9] = 0.0;
  fout[10] = 0.0;
  fout[11] = 0.0;

  fout[12] = 0.0;
  fout[13] = 0.0;
  fout[14] = 0.0;

  fout[15] = 0.0;
  fout[16] = 0.0;
  fout[17] = r * cos(theta);

  // d (e_ij) / dphi
  fout[18] = 0.0;
  fout[19] = 0.0;
  fout[20] = 0.0;

  fout[21] = 0.0;
  fout[22] = 0.0;
  fout[23] = 0.0;

  fout[24] = 0.0;
  fout[25] = 0.0;
  fout[26] = 0.0;
}

void
eval_annulus_vierbein_2v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  // Downstairs components of the Vierbeins
  double q_r = xn[0];

  // e_ij = e_i(x) . \sigma_j(x)
  double e_rr = 1.0; // Vierbein Coefficients (r-r coefficient).
  double e_rt = 0.0; // Vierbein Coefficients (r-theta coefficient).
  double e_tr = 0.0; // Vierbein Coefficients (theta-r coefficient).
  double e_tt = q_r; // Vierbein Coefficients (theta-theta coefficient).

  fout[0] = e_rr;
  fout[1] = e_rt;
  fout[2] = e_tr;
  fout[3] = e_tt;
}

void
eval_annulus_vierbein_inv_2v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  eval_vierbein_inv_from_vierbein(2, eval_annulus_vierbein_2v, t, xn, fout, ctx);
}

void
eval_annulus_vierbein_gradient_2v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  // Downstairs components of the Vierbein Gradients
  double q_r = xn[0];

  // d (e_ij) / dr
  double d_e_rr_dr = 0.0; // Vierbein Gradient Coefficients (r-r coefficient).
  double d_e_rt_dr = 0.0; // Vierbein Gradient Coefficients (r-theta coefficient).
  double d_e_tr_dr = 0.0; // Vierbein Gradient Coefficients (theta-r coefficient).
  double d_e_tt_dr = 1.0; // Vierbein Gradient Coefficients (theta-theta coefficient).

  // d (e_ij) / dtheta
  double d_e_rr_dt = 0.0; // Vierbein Gradient Coefficients (r-r coefficient).
  double d_e_rt_dt = 0.0; // Vierbein Gradient Coefficients (r-theta coefficient).
  double d_e_tr_dt = 0.0; // Vierbein Gradient Coefficients (theta-r coefficient).
  double d_e_tt_dt = 0.0; // Vierbein Gradient Coefficients (theta-theta coefficient).

  fout[0] = d_e_rr_dr;
  fout[1] = d_e_rt_dr;
  fout[2] = d_e_tr_dr;
  fout[3] = d_e_tt_dr;

  fout[4] = d_e_rr_dt;
  fout[5] = d_e_rt_dt;
  fout[6] = d_e_tr_dt;
  fout[7] = d_e_tt_dt;
}

static inline double
flat_hamil(const double *GKYL_RESTRICT xn, int cdim, int vdim)
{
  double p_sq = 0.0;
  for (int d = 0; d < vdim; ++d) {
    double p_hat = xn[cdim + d];
    p_sq += p_hat * p_hat;
  }
  return sqrt(1.0 + p_sq);
}

void
eval_flat_hamil_1x1v(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = flat_hamil(xn, 1, 1);
}

void
eval_flat_hamil_2x1v(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = flat_hamil(xn, 2, 1);
}

void
eval_flat_hamil_3x1v(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = flat_hamil(xn, 3, 1);
}

void
eval_flat_hamil_1x2v(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = flat_hamil(xn, 1, 2);
}

void
eval_flat_hamil_2x2v(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = flat_hamil(xn, 2, 2);
}

void
eval_flat_hamil_3x2v(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = flat_hamil(xn, 3, 2);
}

void
eval_flat_hamil_1x3v(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = flat_hamil(xn, 1, 3);
}

void
eval_flat_hamil_2x3v(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = flat_hamil(xn, 2, 3);
}

void
eval_flat_hamil_3x3v(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  fout[0] = flat_hamil(xn, 3, 3);
}

// Upper triangular Cholesky factor of the Kerr-Schild spatial metric in the spheroidal chart
// (r, theta, phi), u[i][a] with u[i][a] = 0 for a < i, and its derivatives in r and theta,
// du[k][i][a]. With W = rho^2 + 2 M r and Q = rho^4 + a^2 sin^2(theta) W the nonzero entries are
// u_00 = rho sqrt(W / Q), u_02 = -a sin(theta) W / (rho sqrt(Q)), u_11 = rho and
// u_22 = sin(theta) sqrt(Q) / rho.
static void
ks_upper_triad(double M, double a, double r, double theta, double u[3][3], double du[2][3][3])
{
  double s = sin(theta), c = cos(theta);
  double rho_sq = r * r + a * a * c * c, rho = sqrt(rho_sq);
  double w = rho_sq + 2.0 * M * r, q = rho_sq * rho_sq + a * a * s * s * w;
  // Derivatives in r and theta of rho^2, W, sin^2(theta) and log(sin(theta)).
  const double drho_sq[2] = {2.0 * r, -2.0 * a * a * s * c};
  const double dw[2] = {2.0 * r + 2.0 * M, -2.0 * a * a * s * c};
  const double ds_sq[2] = {0.0, 2.0 * s * c};
  const double dlog_s[2] = {0.0, c / s};
  for (int i = 0; i < 3; ++i) {
    for (int b = 0; b < 3; ++b) {
      u[i][b] = du[0][i][b] = du[1][i][b] = 0.0;
    }
  }
  u[0][0] = rho * sqrt(w / q);
  u[0][2] = -a * s * w / (rho * sqrt(q));
  u[1][1] = rho;
  u[2][2] = s * sqrt(q) / rho;
  for (int k = 0; k < 2; ++k) {
    double dq = 2.0 * rho_sq * drho_sq[k] + a * a * (ds_sq[k] * w + s * s * dw[k]);
    double lr = 0.5 * drho_sq[k] / rho_sq, lw = dw[k] / w, lq = 0.5 * dq / q;
    du[k][0][0] = u[0][0] * (lr + 0.5 * lw - lq);
    du[k][0][2] = u[0][2] * (dlog_s[k] + lw - lr - lq);
    du[k][1][1] = 0.5 * drho_sq[k] / rho;
    du[k][2][2] = u[2][2] * (dlog_s[k] + lq - lr);
  }
}

// Hamiltonian of a unit mass in the Kerr-Schild spacetime with momentum along the legs of
// ks_upper_triad (mom_sq its square, pr and pphi its components along the legs of u_00 and u_22):
// alpha sqrt(1 + p^2) - p_a u_ra beta^r, with alpha = rho / sqrt(W) and beta^r = 2 M r / W.
static double
ks_upper_hamil(double M, double a, double r, double theta, double mom_sq, double pr, double pphi)
{
  double s = sin(theta), c = cos(theta);
  double rho_sq = r * r + a * a * c * c;
  double w = rho_sq + 2.0 * M * r, q = rho_sq * rho_sq + a * a * s * s * w;
  return sqrt(rho_sq / w) *
         (sqrt(1.0 + mom_sq) - (2.0 * M * r / sqrt(q)) * (pr - a * s * sqrt(w) * pphi / rho_sq));
}

void
eval_ks_rphi_hamil_1x2v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  // Kerr-Schild in the plane theta = pi/2.
  const struct triad_preset_ctx *geom = ctx;
  double pr = xn[1], pphi = xn[2];
  fout[0] = ks_upper_hamil(
    geom->mass_bh, geom->spin_bh, xn[0], 0.5 * M_PI, pr * pr + pphi * pphi, pr, pphi
  );
}

void
eval_ks_rphi_hamil_2x2v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  // Kerr-Schild in the plane theta = pi/2.
  const struct triad_preset_ctx *geom = ctx;
  double pr = xn[2], pphi = xn[3];
  fout[0] = ks_upper_hamil(
    geom->mass_bh, geom->spin_bh, xn[0], 0.5 * M_PI, pr * pr + pphi * pphi, pr, pphi
  );
}

void
eval_ks_r_hamil_1x3v(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  // Kerr-Schild at theta = pi/2.
  const struct triad_preset_ctx *geom = ctx;
  double pr = xn[1], ptheta = xn[2], pphi = xn[3];
  double mom_sq = pr * pr + ptheta * ptheta + pphi * pphi;
  fout[0] = ks_upper_hamil(geom->mass_bh, geom->spin_bh, xn[0], 0.5 * M_PI, mom_sq, pr, pphi);
}

void
eval_ks_rtheta_hamil_2x3v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  const struct triad_preset_ctx *geom = ctx;
  double pr = xn[2], ptheta = xn[3], pphi = xn[4];
  double mom_sq = pr * pr + ptheta * ptheta + pphi * pphi;
  fout[0] = ks_upper_hamil(geom->mass_bh, geom->spin_bh, xn[0], xn[1], mom_sq, pr, pphi);
}

void
eval_ks_rphi_vierbein_2v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  // The (r, phi) block of ks_upper_triad at theta = pi/2.
  const struct triad_preset_ctx *geom = ctx;
  double u[3][3], du[2][3][3];
  ks_upper_triad(geom->mass_bh, geom->spin_bh, xn[0], 0.5 * M_PI, u, du);
  fout[0] = u[0][0];
  fout[1] = u[0][2];
  fout[2] = 0.0;
  fout[3] = u[2][2];
}

void
eval_ks_rphi_vierbein_gradient_2v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  // Gradient in r of the (r, phi) block of ks_upper_triad at theta = pi/2; none in phi.
  const struct triad_preset_ctx *geom = ctx;
  double u[3][3], du[2][3][3];
  ks_upper_triad(geom->mass_bh, geom->spin_bh, xn[0], 0.5 * M_PI, u, du);
  fout[0] = du[0][0][0];
  fout[1] = du[0][0][2];
  fout[2] = 0.0;
  fout[3] = du[0][2][2];
  for (int k = 4; k < 8; ++k) {
    fout[k] = 0.0;
  }
}

void
eval_ks_r_vierbein_3v(double t, const double *xn, double *restrict fout, void *ctx)
{
  // ks_upper_triad at theta = pi/2.
  const struct triad_preset_ctx *geom = ctx;
  double u[3][3], du[2][3][3];
  ks_upper_triad(geom->mass_bh, geom->spin_bh, xn[0], 0.5 * M_PI, u, du);
  for (int i = 0; i < 3; ++i) {
    for (int b = 0; b < 3; ++b) {
      fout[3 * i + b] = u[i][b];
    }
  }
}

void
eval_ks_r_vierbein_gradient_3v(double t, const double *xn, double *restrict fout, void *ctx)
{
  // Gradient in r of ks_upper_triad at theta = pi/2; none in theta and phi.
  const struct triad_preset_ctx *geom = ctx;
  double u[3][3], du[2][3][3];
  ks_upper_triad(geom->mass_bh, geom->spin_bh, xn[0], 0.5 * M_PI, u, du);
  for (int i = 0; i < 3; ++i) {
    for (int b = 0; b < 3; ++b) {
      fout[3 * i + b] = du[0][i][b];
    }
  }
  for (int k = 9; k < 27; ++k) {
    fout[k] = 0.0;
  }
}

void
eval_ks_rtheta_vierbein_3v(double t, const double *xn, double *restrict fout, void *ctx)
{
  const struct triad_preset_ctx *geom = ctx;
  double u[3][3], du[2][3][3];
  ks_upper_triad(geom->mass_bh, geom->spin_bh, xn[0], xn[1], u, du);
  for (int i = 0; i < 3; ++i) {
    for (int b = 0; b < 3; ++b) {
      fout[3 * i + b] = u[i][b];
    }
  }
}

void
eval_ks_rtheta_vierbein_gradient_3v(double t, const double *xn, double *restrict fout, void *ctx)
{
  // Gradient in r and theta of ks_upper_triad; none in phi.
  const struct triad_preset_ctx *geom = ctx;
  double u[3][3], du[2][3][3];
  ks_upper_triad(geom->mass_bh, geom->spin_bh, xn[0], xn[1], u, du);
  for (int k = 0; k < 2; ++k) {
    for (int i = 0; i < 3; ++i) {
      for (int b = 0; b < 3; ++b) {
        fout[9 * k + 3 * i + b] = du[k][i][b];
      }
    }
  }
  for (int k = 18; k < 27; ++k) {
    fout[k] = 0.0;
  }
}

void
eval_ks_vierbein_3v(double t, const double *xn, double *restrict fout, void *ctx)
{
  // ks_upper_triad at (r, theta); it does not depend on phi.
  eval_ks_rtheta_vierbein_3v(t, xn, fout, ctx);
}

void
eval_ks_vierbein_cart_3v(double t, const double *xn, double *restrict fout, void *ctx)
{
  // Parameters
  const struct triad_preset_ctx *geom = ctx;
  double a = geom->spin_bh;
  double M = geom->mass_bh;

  // Coordinates
  double x = xn[0];
  double y = xn[1];
  double z = xn[2];

  // Intermediate Variables

  // Metric spatial covariant components

  // Vierbein: e_i^a = g_i . sigma^a
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
  fout[8] = 0.0;
}

void
eval_ks_vierbein_gradient_3v(double t, const double *xn, double *restrict fout, void *ctx)
{
  // Gradient in r and theta of ks_upper_triad; none in phi.
  eval_ks_rtheta_vierbein_gradient_3v(t, xn, fout, ctx);
}

void
eval_ks_vierbein_gradient_cart_3v(double t, const double *xn, double *restrict fout, void *ctx)
{
  const struct triad_preset_ctx *geom = ctx;
  double a = geom->spin_bh;
  double M = geom->mass_bh;

  double x = xn[0];
  double y = xn[1];
  double z = xn[2];

  // Intermediate Variables

  // Gradient w.r.t. r: d(e_i^a)/dr
  fout[0] = 0.0;
  fout[1] = 0.0;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.0;
  fout[5] = 0.0;
  fout[6] = 0.0;
  fout[7] = 0.0;
  fout[8] = 0.0;

  // Gradient w.r.t. theta: d(e_i^a)/dtheta
  fout[9] = 0.0;
  fout[10] = 0.0;
  fout[11] = 0.0;
  fout[12] = 0.0;
  fout[13] = 0.0;
  fout[14] = 0.0;
  fout[15] = 0.0;
  fout[16] = 0.0;
  fout[17] = 0.0;

  // Gradient w.r.t. theta: d(e_i^a)/dphi
  fout[18] = 0.0;
  fout[19] = 0.0;
  fout[20] = 0.0;
  fout[21] = 0.0;
  fout[22] = 0.0;
  fout[23] = 0.0;
  fout[24] = 0.0;
  fout[25] = 0.0;
  fout[26] = 0.0;
}

void
eval_rz_cylindrical_vierbein_3v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  // Downstairs components of the Vierbeins
  double q_r = xn[0];

  // e_ij = e_i(x) . \sigma_j(x)
  double e_rr = 1.0; // Vierbein Coefficients (r-r coefficient).
  double e_rz = 0.0;
  double e_rt = 0.0; // Vierbein Coefficients (r-theta coefficient).

  double e_zr = 0.0;
  double e_zz = 1.0;
  double e_zt = 0.0;

  double e_tr = 0.0; // Vierbein Coefficients (theta-r coefficient).
  double e_tz = 0.0;
  double e_tt = q_r; // Vierbein Coefficients (theta-theta coefficient).

  fout[0] = e_rr;
  fout[1] = e_rz;
  fout[2] = e_rt;

  fout[3] = e_zr;
  fout[4] = e_zz;
  fout[5] = e_zt;

  fout[6] = e_tr;
  fout[7] = e_tz;
  fout[8] = e_tt;
}

void
eval_rz_cylindrical_vierbein_gradient_3v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  // Downstairs components of the Vierbein Gradients
  double q_r = xn[0];

  // d (e_ij) / dr
  double d_e_rr_dr = 0.0; // Vierbein Gradient Coefficients (r-r coefficient).
  double d_e_rz_dr = 0.0;
  double d_e_rt_dr = 0.0; // Vierbein Gradient Coefficients (r-theta coefficient).

  double d_e_zr_dr = 0.0;
  double d_e_zz_dr = 0.0;
  double d_e_zt_dr = 0.0;

  double d_e_tr_dr = 0.0; // Vierbein Gradient Coefficients (theta-r coefficient).
  double d_e_tz_dr = 0.0;
  double d_e_tt_dr = 1.0; // Vierbein Gradient Coefficients (theta-theta coefficient).

  // d(e_ij) / dz
  double d_e_rr_dz = 0.0; // Vierbein Gradient Coefficients (r-r coefficient).
  double d_e_rz_dz = 0.0;
  double d_e_rt_dz = 0.0; // Vierbein Gradient Coefficients (r-theta coefficient).

  double d_e_zr_dz = 0.0;
  double d_e_zz_dz = 0.0;
  double d_e_zt_dz = 0.0;

  double d_e_tr_dz = 0.0; // Vierbein Gradient Coefficients (theta-r coefficient).
  double d_e_tz_dz = 0.0;
  double d_e_tt_dz = 0.0; // Vierbein Gradient Coefficients (theta-theta coefficient).

  // d (e_ij) / dtheta
  double d_e_rr_dt = 0.0; // Vierbein Gradient Coefficients (r-r coefficient).
  double d_e_rz_dt = 0.0;
  double d_e_rt_dt = 0.0; // Vierbein Gradient Coefficients (r-theta coefficient).

  double d_e_zr_dt = 0.0;
  double d_e_zz_dt = 0.0;
  double d_e_zt_dt = 0.0;

  double d_e_tr_dt = 0.0; // Vierbein Gradient Coefficients (theta-r coefficient).
  double d_e_tz_dt = 0.0;
  double d_e_tt_dt = 0.0; // Vierbein Gradient Coefficients (theta-theta coefficient).

  fout[0] = d_e_rr_dr;
  fout[1] = d_e_rz_dr;
  fout[2] = d_e_rt_dr;
  fout[3] = d_e_zr_dr;
  fout[4] = d_e_zz_dr;
  fout[5] = d_e_zt_dr;
  fout[6] = d_e_tr_dr;
  fout[7] = d_e_tz_dr;
  fout[8] = d_e_tt_dr;

  fout[9 + 0] = d_e_rr_dz;
  fout[9 + 1] = d_e_rz_dz;
  fout[9 + 2] = d_e_rt_dz;
  fout[9 + 3] = d_e_zr_dz;
  fout[9 + 4] = d_e_zz_dz;
  fout[9 + 5] = d_e_zt_dz;
  fout[9 + 6] = d_e_tr_dz;
  fout[9 + 7] = d_e_tz_dz;
  fout[9 + 8] = d_e_tt_dz;

  fout[18 + 0] = d_e_rr_dt;
  fout[18 + 1] = d_e_rz_dt;
  fout[18 + 2] = d_e_rt_dt;
  fout[18 + 3] = d_e_zr_dt;
  fout[18 + 4] = d_e_zz_dt;
  fout[18 + 5] = d_e_zt_dt;
  fout[18 + 6] = d_e_tr_dt;
  fout[18 + 7] = d_e_tz_dt;
  fout[18 + 8] = d_e_tt_dt;
}

void
eval_ks_hamil_3x3v(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  const struct triad_preset_ctx *geom = ctx;
  double pr = xn[3], ptheta = xn[4], pphi = xn[5];
  double mom_sq = pr * pr + ptheta * ptheta + pphi * pphi;
  fout[0] = ks_upper_hamil(geom->mass_bh, geom->spin_bh, xn[0], xn[1], mom_sq, pr, pphi);
}

void
eval_ks_hamil_cart_3x3v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  // Grab the geometry
  const struct triad_preset_ctx *geom = ctx;
  double a = geom->spin_bh;
  double M = geom->mass_bh;

  double x = xn[0];
  double y = xn[1];
  double z = xn[2];

  double px_hat = xn[3];
  double py_hat = xn[4];
  double pz_hat = xn[5];

  // Build the Hamiltonian for Kerr-Schild in 3D
  double H = 0.0;

  fout[0] = H;
}

void
eval_rz_cylindrical_vierbein_inv_3v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  eval_vierbein_inv_from_vierbein(3, eval_rz_cylindrical_vierbein_3v, t, xn, fout, ctx);
}

void
eval_ks_rphi_vierbein_inv_2v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  eval_vierbein_inv_from_vierbein(2, eval_ks_rphi_vierbein_2v, t, xn, fout, ctx);
}

void
eval_ks_r_vierbein_inv_3v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  eval_vierbein_inv_from_vierbein(3, eval_ks_r_vierbein_3v, t, xn, fout, ctx);
}

void
eval_ks_rtheta_vierbein_inv_3v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  eval_vierbein_inv_from_vierbein(3, eval_ks_rtheta_vierbein_3v, t, xn, fout, ctx);
}

void
eval_ks_vierbein_inv_3v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  eval_vierbein_inv_from_vierbein(3, eval_ks_vierbein_3v, t, xn, fout, ctx);
}

void
eval_ks_vierbein_inv_cart_3v(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
)
{
  eval_vierbein_inv_from_vierbein(3, eval_ks_vierbein_cart_3v, t, xn, fout, ctx);
}

// for use in kernel tables
typedef struct {
  evalf_t kernels[3];
} hamil_kern_list;
typedef struct {
  evalf_t kernels[3];
} vierbein_kern_list;
typedef struct {
  evalf_t kernels[3];
} vierbein_gradient_kern_list;

static const hamil_kern_list flat_hamil_list[] = {
  {eval_flat_hamil_1x1v, eval_flat_hamil_2x1v, eval_flat_hamil_3x1v},
  {eval_flat_hamil_1x2v, eval_flat_hamil_2x2v, eval_flat_hamil_3x2v},
  {eval_flat_hamil_1x3v, eval_flat_hamil_2x3v, eval_flat_hamil_3x3v}
};

static const hamil_kern_list ks_rphi_hamil_list[] = {
  {NULL, NULL, NULL},
  {eval_ks_rphi_hamil_1x2v, eval_ks_rphi_hamil_2x2v, NULL},
  {NULL, NULL, NULL}
};

static const hamil_kern_list ks_r_hamil_list[] =
  {{NULL, NULL, NULL}, {NULL, NULL, NULL}, {eval_ks_r_hamil_1x3v, NULL, NULL}};

static const hamil_kern_list ks_rtheta_hamil_list[] =
  {{NULL, NULL, NULL}, {NULL, NULL, NULL}, {NULL, eval_ks_rtheta_hamil_2x3v, eval_ks_hamil_3x3v}};

static const hamil_kern_list ks_hamil_3v_list[] =
  {{NULL, NULL, NULL}, {NULL, NULL, NULL}, {NULL, NULL, eval_ks_hamil_3x3v}};

static const hamil_kern_list ks_hamil_cart_3v_list[] =
  {{NULL, NULL, NULL}, {NULL, NULL, NULL}, {NULL, NULL, eval_ks_hamil_cart_3x3v}};

static const vierbein_kern_list flat_vierbein_list[] =
  {{eval_flat_vierbein_1v}, {eval_flat_vierbein_2v}, {eval_flat_vierbein_3v}};

static const vierbein_kern_list flat_vierbein_inv_list[] =
  {{eval_flat_vierbein_inv_1v}, {eval_flat_vierbein_inv_2v}, {eval_flat_vierbein_inv_3v}};

static const vierbein_gradient_kern_list flat_vierbein_gradient_list[] = {
  {eval_flat_vierbein_gradient_1v},
  {eval_flat_vierbein_gradient_2v},
  {eval_flat_vierbein_gradient_3v}
};

static const vierbein_kern_list annulus_vierbein_list[] =
  {{NULL}, {eval_annulus_vierbein_2v}, {NULL}};

static const vierbein_kern_list annulus_vierbein_inv_list[] =
  {{NULL}, {eval_annulus_vierbein_inv_2v}, {NULL}};

static const vierbein_gradient_kern_list annulus_vierbein_gradient_list[] =
  {{NULL}, {eval_annulus_vierbein_gradient_2v}, {NULL}};

static const vierbein_kern_list ks_rphi_vierbein_list[] =
  {{NULL}, {eval_ks_rphi_vierbein_2v}, {NULL}};

static const vierbein_kern_list ks_rphi_vierbein_inv_list[] =
  {{NULL}, {eval_ks_rphi_vierbein_inv_2v}, {NULL}};

static const vierbein_gradient_kern_list ks_rphi_vierbein_gradient_list[] =
  {{NULL}, {eval_ks_rphi_vierbein_gradient_2v}, {NULL}};

static const vierbein_kern_list ks_r_vierbein_list[] = {{NULL}, {NULL}, {eval_ks_r_vierbein_3v}};

static const vierbein_kern_list ks_r_vierbein_inv_list[] =
  {{NULL}, {NULL}, {eval_ks_r_vierbein_inv_3v}};

static const vierbein_gradient_kern_list ks_r_vierbein_gradient_list[] =
  {{NULL}, {NULL}, {eval_ks_r_vierbein_gradient_3v}};

static const vierbein_kern_list ks_rtheta_vierbein_list[] =
  {{NULL}, {NULL}, {eval_ks_rtheta_vierbein_3v}};

static const vierbein_kern_list ks_rtheta_vierbein_inv_list[] =
  {{NULL}, {NULL}, {eval_ks_rtheta_vierbein_inv_3v}};

static const vierbein_gradient_kern_list ks_rtheta_vierbein_gradient_list[] =
  {{NULL}, {NULL}, {eval_ks_rtheta_vierbein_gradient_3v}};

static const vierbein_kern_list ks_vierbein_list[] = {{NULL}, {NULL}, {eval_ks_vierbein_3v}};

static const vierbein_kern_list ks_vierbein_inv_list[] = {{NULL}, {NULL}, {eval_ks_vierbein_inv_3v}};

static const vierbein_kern_list ks_vierbein_cart_list[] =
  {{NULL}, {NULL}, {eval_ks_vierbein_cart_3v}};

static const vierbein_kern_list ks_vierbein_inv_cart_list[] =
  {{NULL}, {NULL}, {eval_ks_vierbein_inv_cart_3v}};

static const vierbein_gradient_kern_list ks_vierbein_gradient_list[] =
  {{NULL}, {NULL}, {eval_ks_vierbein_gradient_3v}};

static const vierbein_gradient_kern_list ks_vierbein_gradient_cart_list[] =
  {{NULL}, {NULL}, {eval_ks_vierbein_gradient_cart_3v}};

static const vierbein_kern_list rz_cylindrical_vierbein_list[] =
  {{NULL}, {NULL}, {eval_rz_cylindrical_vierbein_3v}};

static const vierbein_kern_list rz_cylindrical_vierbein_inv_list[] =
  {{NULL}, {NULL}, {eval_rz_cylindrical_vierbein_inv_3v}};

static const vierbein_gradient_kern_list rz_cylindrical_vierbein_gradient_list[] =
  {{NULL}, {NULL}, {eval_rz_cylindrical_vierbein_gradient_3v}};

static const vierbein_kern_list spherical_rtheta_vierbein_list[] =
  {{NULL}, {NULL}, {eval_spherical_rtheta_vierbein_3v}};

static const vierbein_kern_list spherical_rtheta_vierbein_inv_list[] =
  {{NULL}, {NULL}, {eval_spherical_rtheta_vierbein_inv_3v}};

static const vierbein_gradient_kern_list spherical_rtheta_vierbein_gradient_list[] =
  {{NULL}, {NULL}, {eval_spherical_rtheta_vierbein_gradient_3v}};

static evalf_t
choose_vierbein_kern(enum triad_preset_type type, int vdim)
{
  switch (type) {
    case TRIAD_PRESET_FLAT:
      return flat_vierbein_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_ANNULUS:
      return annulus_vierbein_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_CYLINDRICAL_RZ:
      return rz_cylindrical_vierbein_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_SPHERICAL_RTHETA:
      return spherical_rtheta_vierbein_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_RPHI:
      return ks_rphi_vierbein_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_R:
      return ks_r_vierbein_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_RTHETA:
      return ks_rtheta_vierbein_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_3V:
      return ks_vierbein_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_CART_GR_KERR_SCHILD_3V:
      return ks_vierbein_cart_list[vdim - 1].kernels[0];
      break;
    default:
      assert(false);
  }
}

static evalf_t
choose_vierbein_inv_preset_kern(enum triad_preset_type type, int vdim)
{
  switch (type) {
    case TRIAD_PRESET_FLAT:
      return flat_vierbein_inv_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_ANNULUS:
      return annulus_vierbein_inv_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_CYLINDRICAL_RZ:
      return rz_cylindrical_vierbein_inv_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_SPHERICAL_RTHETA:
      return spherical_rtheta_vierbein_inv_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_RPHI:
      return ks_rphi_vierbein_inv_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_R:
      return ks_r_vierbein_inv_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_RTHETA:
      return ks_rtheta_vierbein_inv_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_3V:
      return ks_vierbein_inv_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_CART_GR_KERR_SCHILD_3V:
      return ks_vierbein_inv_cart_list[vdim - 1].kernels[0];
      break;
    default:
      assert(false);
  }
}

static evalf_t
choose_vierbein_gradient_kern(enum triad_preset_type type, int vdim)
{
  switch (type) {
    case TRIAD_PRESET_FLAT:
      return flat_vierbein_gradient_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_ANNULUS:
      return annulus_vierbein_gradient_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_CYLINDRICAL_RZ:
      return rz_cylindrical_vierbein_gradient_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_SPHERICAL_RTHETA:
      return spherical_rtheta_vierbein_gradient_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_RPHI:
      return ks_rphi_vierbein_gradient_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_R:
      return ks_r_vierbein_gradient_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_RTHETA:
      return ks_rtheta_vierbein_gradient_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_3V:
      return ks_vierbein_gradient_list[vdim - 1].kernels[0];
      break;
    case TRIAD_PRESET_CART_GR_KERR_SCHILD_3V:
      return ks_vierbein_gradient_cart_list[vdim - 1].kernels[0];
      break;
    default:
      assert(false);
  }
}

static evalf_t
choose_hamil_kern(enum triad_preset_type type, int cdim, int vdim)
{
  switch (type) {
    case TRIAD_PRESET_FLAT:
      return flat_hamil_list[vdim - 1].kernels[cdim - 1];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_RPHI:
      return ks_rphi_hamil_list[vdim - 1].kernels[cdim - 1];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_R:
      return ks_r_hamil_list[vdim - 1].kernels[cdim - 1];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_RTHETA:
      return ks_rtheta_hamil_list[vdim - 1].kernels[cdim - 1];
      break;
    case TRIAD_PRESET_GR_KERR_SCHILD_3V:
      return ks_hamil_3v_list[vdim - 1].kernels[cdim - 1];
      break;
    case TRIAD_PRESET_CART_GR_KERR_SCHILD_3V:
      return ks_hamil_cart_3v_list[vdim - 1].kernels[cdim - 1];
      break;
    default:
      assert(false);
  }
}

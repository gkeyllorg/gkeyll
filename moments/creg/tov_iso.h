// Isotropic TOV initial data on the frozen areal TOV table.
// Standard construction (e.g. Baumgarte & Shapiro, Numerical Relativity, TOV in isotropic coordinates): the areal solution
// m(r), P(r), Phi(r) is mapped to the isotropic radius rbar by d ln rbar/dr = 1/(r sqrt(1 - 2m/r)), matched to isotropic
// Schwarzschild at the surface, R = Rbar (1 + M/(2 Rbar))^2. Then gamma_ij = psi^4 delta_ij with psi^2 = r/rbar,
// alpha = exp(Phi(r)), beta^i = 0, K_ij = 0. With s = sqrt(1 - 2m/r) and dr/drbar = psi^2 s:
//   psi'  = -psi (1 - s)/(2 rbar),
//   psi'' = -psi' (1 - s)/(2 rbar) + psi s'/(2 rbar) + psi (1 - s)/(2 rbar^2),  s' = ds/drbar = -(m'/r - m/r^2) psi^2,
// which satisfies psi'' + 2 psi'/rbar = -2 pi psi^5 e (the conformally flat, K = 0 Hamiltonian constraint) identically.
// m' = 4 pi r^2 e is continuous at the surface, so psi'' is too (chi = psi^-2 is C^2 at Rbar). Exterior: analytic.
// m and Phi are C^1 cubic Hermite interpolants through the TOV nodes with the TOV equations' derivatives (tov_iso_mphi).
// f(r) = ln(rbar/r) is tabulated by Simpson's rule on a uniform areal grid (h ~ 1e-3) from the surface inward and evaluated
// by cubic Hermite interpolation with the exact df/dr = (1 - s)/(r s); r(rbar) by Newton.
#pragma once

#include <math.h>
#include <stdio.h>
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_gr_spacetime_diff.h>
#include "tov_solver.h"

struct tov_iso {
  struct gkyl_gr_spacetime spacetime; // First member.
  const struct gkyl_tov *tov; // Borrowed frozen TOV table.
  double M, R, Rbar; // Gravitational mass, areal and isotropic surface radius.
  double e_c; // Central total energy density.
  int n; // Table nodes r_k = k h, k = 0..n, r_n = R.
  double h;
  double *f, *fp; // f = ln(rbar/r) and df/dr at the nodes.
  double dr_tov; // TOV table step; table nodes r_j = j dr_tov, j = 0..nt.
  int nt;
  double *mt, *mpt, *pht, *phpt; // m, m' = 4 pi r^2 e, Phi, Phi' at the TOV nodes.
};

// m(r), m'(r), Phi(r), Phi'(r) for 0 <= r <= R by cubic Hermite through the TOV nodes with the TOV equations' own
// derivatives (m' = 4 pi r^2 e, Phi' = (m + 4 pi r^3 P)/(r (r - 2m))). The table's linear interpolant has slopes that differ
// from m' and Phi' by O(dr_tov/r) near the centre, which would make psi'' (built from m') inconsistent with psi' (built from
// m); here every metric quantity uses one C^1 m and one C^1 Phi.
static void
tov_iso_mphi(const struct tov_iso *iso, double r, double *m, double *mp, double *ph, double *php)
{
  double h = iso->dr_tov;
  int k = (int) floor(r / h);
  if (k >= iso->nt) k = iso->nt - 1;
  if (k < 0) k = 0;
  double t = (r - k * h) / h, t2 = t * t, t3 = t2 * t;
  double h00 = 2.0 * t3 - 3.0 * t2 + 1.0, h10 = t3 - 2.0 * t2 + t, h01 = -2.0 * t3 + 3.0 * t2, h11 = t3 - t2;
  double d00 = 6.0 * t2 - 6.0 * t, d10 = 3.0 * t2 - 4.0 * t + 1.0, d01 = -6.0 * t2 + 6.0 * t, d11 = 3.0 * t2 - 2.0 * t;
  *m = h00 * iso->mt[k] + h10 * h * iso->mpt[k] + h01 * iso->mt[k + 1] + h11 * h * iso->mpt[k + 1];
  *mp = (d00 * iso->mt[k] + d10 * h * iso->mpt[k] + d01 * iso->mt[k + 1] + d11 * h * iso->mpt[k + 1]) / h;
  *ph = h00 * iso->pht[k] + h10 * h * iso->phpt[k] + h01 * iso->pht[k + 1] + h11 * h * iso->phpt[k + 1];
  *php = (d00 * iso->pht[k] + d10 * h * iso->phpt[k] + d01 * iso->pht[k + 1] + d11 * h * iso->phpt[k + 1]) / h;
}

// df/dr = (1 - s)/(r s), written without the cancellation in 1 - s.
static double
tov_iso_dfdr(const struct tov_iso *iso, double r)
{
  if (r <= 0.0) return 0.0;
  double m, mp, ph, php;
  tov_iso_mphi(iso, r, &m, &mp, &ph, &php);
  double c = 2.0 * m / r;
  double s = sqrt(1.0 - c);
  return (c / (1.0 + s)) / (r * s);
}

// f(r) and df/dr for 0 <= r <= R (cubic Hermite on the table).
static void
tov_iso_f(const struct tov_iso *iso, double r, double *f, double *df)
{
  if (r <= 0.0) { *f = iso->f[0]; *df = 0.0; return; }
  if (r >= iso->R) { *f = iso->f[iso->n]; *df = iso->fp[iso->n]; return; }
  int k = (int) floor(r / iso->h);
  if (k >= iso->n) k = iso->n - 1;
  double h = iso->h, t = (r - k * h) / h;
  double t2 = t * t, t3 = t2 * t;
  double h00 = 2.0 * t3 - 3.0 * t2 + 1.0, h10 = t3 - 2.0 * t2 + t, h01 = -2.0 * t3 + 3.0 * t2, h11 = t3 - t2;
  *f = h00 * iso->f[k] + h10 * h * iso->fp[k] + h01 * iso->f[k + 1] + h11 * h * iso->fp[k + 1];
  double d00 = 6.0 * t2 - 6.0 * t, d10 = 3.0 * t2 - 4.0 * t + 1.0, d01 = -6.0 * t2 + 6.0 * t, d11 = 3.0 * t2 - 2.0 * t;
  *df = (d00 * iso->f[k] + d10 * h * iso->fp[k] + d01 * iso->f[k + 1] + d11 * h * iso->fp[k + 1]) / h;
}

// Areal radius at isotropic radius rbar.
static double
tov_iso_areal_of(const struct tov_iso *iso, double rbar)
{
  if (rbar >= iso->Rbar) {
    double a = 1.0 + iso->M / (2.0 * rbar);
    return rbar * a * a;
  }
  if (rbar <= 1.0e-14) return 0.0;
  double r = rbar * iso->R / iso->Rbar, lrb = log(rbar);
  for (int it = 0; it < 60; ++it) {
    double f, df;
    tov_iso_f(iso, r, &f, &df);
    double g = log(r) + f - lrb, dg = 1.0 / r + df;
    double rn = r - g / dg;
    if (rn <= 0.0) rn = 0.5 * r;
    if (rn > iso->R) rn = iso->R;
    if (fabs(rn - r) <= 1.0e-15 * r) { r = rn; break; }
    r = rn;
  }
  return r;
}

// psi, psi', psi'', alpha, alpha' at isotropic radius rbar.
static void
tov_iso_radial(const struct tov_iso *iso, double rbar, double *psi, double *dpsi, double *d2psi,
  double *alpha, double *dalpha)
{
  double M = iso->M;
  if (rbar >= iso->Rbar) {
    double a = M / (2.0 * rbar);
    *psi = 1.0 + a;
    *dpsi = -M / (2.0 * rbar * rbar);
    *d2psi = M / (rbar * rbar * rbar);
    *alpha = (1.0 - a) / (1.0 + a);
    *dalpha = M / (rbar * rbar * (1.0 + a) * (1.0 + a));
    return;
  }
  if (rbar <= 1.0e-12) {
    double p = exp(-0.5 * iso->f[0]);
    *psi = p;
    *dpsi = 0.0;
    *d2psi = -(2.0 * M_PI / 3.0) * pow(p, 5.0) * iso->e_c;
    *alpha = exp(iso->pht[0]);
    *dalpha = 0.0;
    return;
  }
  double r = tov_iso_areal_of(iso, rbar), m, mp, ph, php;
  tov_iso_mphi(iso, r, &m, &mp, &ph, &php);
  double p = sqrt(r / rbar);
  double c = 2.0 * m / r, s = sqrt(1.0 - c), oms = c / (1.0 + s); // oms = 1 - s
  double dp = -p * oms / (2.0 * rbar);
  double ds = -(mp / r - m / (r * r)) * p * p;
  *psi = p;
  *dpsi = dp;
  *d2psi = -dp * oms / (2.0 * rbar) + p * ds / (2.0 * rbar) + p * oms / (2.0 * rbar * rbar);
  *alpha = exp(ph);
  *dalpha = (*alpha) * php * p * p * s;
}

static double
tov_iso_rad(const struct gkyl_gr_spacetime *spacetime, double x, double y, double z, double n[3])
{
  double r = sqrt(x * x + y * y + z * z);
  if (r > 1.0e-12) { n[0] = x / r; n[1] = y / r; n[2] = z / r; }
  else { n[0] = n[1] = n[2] = 0.0; }
  return r;
}

#define TOV_ISO_SELF(spacetime) container_of(spacetime, struct tov_iso, spacetime)

static void
tov_iso_spatial_metric_tensor(const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***g)
{
  double n[3], rb = tov_iso_rad(spacetime, x, y, z, n), p, dp, d2p, a, da;
  tov_iso_radial(TOV_ISO_SELF(spacetime), rb, &p, &dp, &d2p, &a, &da);
  double p4 = p * p * p * p;
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) (*g)[i][j] = (i == j) ? p4 : 0.0;
}

static void
tov_iso_spatial_inv_metric_tensor(const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***gi)
{
  double n[3], rb = tov_iso_rad(spacetime, x, y, z, n), p, dp, d2p, a, da;
  tov_iso_radial(TOV_ISO_SELF(spacetime), rb, &p, &dp, &d2p, &a, &da);
  double p4 = p * p * p * p;
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) (*gi)[i][j] = (i == j) ? 1.0 / p4 : 0.0;
}

static void
tov_iso_spatial_metric_det(const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *det)
{
  double n[3], rb = tov_iso_rad(spacetime, x, y, z, n), p, dp, d2p, a, da;
  tov_iso_radial(TOV_ISO_SELF(spacetime), rb, &p, &dp, &d2p, &a, &da);
  *det = pow(p, 12.0);
}

static void
tov_iso_lapse_function(const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *lapse)
{
  double n[3], rb = tov_iso_rad(spacetime, x, y, z, n), p, dp, d2p, a, da;
  tov_iso_radial(TOV_ISO_SELF(spacetime), rb, &p, &dp, &d2p, &a, &da);
  *lapse = a;
}

static void
tov_iso_shift_vector(const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double **shift)
{
  for (int i = 0; i < 3; ++i) (*shift)[i] = 0.0;
}

static void
tov_iso_spacetime_metric_tensor(const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***g4)
{
  double n[3], rb = tov_iso_rad(spacetime, x, y, z, n), p, dp, d2p, a, da;
  tov_iso_radial(TOV_ISO_SELF(spacetime), rb, &p, &dp, &d2p, &a, &da);
  double p4 = p * p * p * p;
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) (*g4)[i][j] = 0.0;
  (*g4)[0][0] = -a * a;
  for (int i = 1; i < 4; ++i) (*g4)[i][i] = p4;
}

static void
tov_iso_spacetime_inv_metric_tensor(const struct gkyl_gr_spacetime *spacetime, const double t, const double x,
  const double y, const double z, double ***g4i)
{
  double n[3], rb = tov_iso_rad(spacetime, x, y, z, n), p, dp, d2p, a, da;
  tov_iso_radial(TOV_ISO_SELF(spacetime), rb, &p, &dp, &d2p, &a, &da);
  double p4 = p * p * p * p;
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) (*g4i)[i][j] = 0.0;
  (*g4i)[0][0] = -1.0 / (a * a);
  for (int i = 1; i < 4; ++i) (*g4i)[i][i] = 1.0 / p4;
}

static void
tov_iso_spacetime_metric_det(const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *det)
{
  double n[3], rb = tov_iso_rad(spacetime, x, y, z, n), p, dp, d2p, a, da;
  tov_iso_radial(TOV_ISO_SELF(spacetime), rb, &p, &dp, &d2p, &a, &da);
  *det = -a * a * pow(p, 12.0);
}

static void
tov_iso_spatial_metric_tensor_der(const struct gkyl_gr_spacetime *spacetime, const double t, const double x,
  const double y, const double z, const double dx, const double dy, const double dz, double ****dg)
{
  double n[3], rb = tov_iso_rad(spacetime, x, y, z, n), p, dp, d2p, a, da;
  tov_iso_radial(TOV_ISO_SELF(spacetime), rb, &p, &dp, &d2p, &a, &da);
  double c = 4.0 * p * p * p * dp;
  for (int k = 0; k < 3; ++k) for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
    (*dg)[k][i][j] = (i == j) ? c * n[k] : 0.0;
}

static void
tov_iso_spacetime_metric_tensor_der(const struct gkyl_gr_spacetime *spacetime, const double t, const double x,
  const double y, const double z, const double dt, const double dx, const double dy, const double dz, double ****dg4)
{
  gkyl_gr_spacetime_metric_tensor_diff(spacetime, t, x, y, z, dt, dx, dy, dz, dg4);
}

static void
tov_iso_lapse_function_der(const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double **dlapse)
{
  double n[3], rb = tov_iso_rad(spacetime, x, y, z, n), p, dp, d2p, a, da;
  tov_iso_radial(TOV_ISO_SELF(spacetime), rb, &p, &dp, &d2p, &a, &da);
  for (int i = 0; i < 3; ++i) (*dlapse)[i] = da * n[i];
}

static void
tov_iso_shift_vector_der(const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ***dshift)
{
  for (int j = 0; j < 3; ++j) for (int i = 0; i < 3; ++i) (*dshift)[j][i] = 0.0;
}

static void
tov_iso_extrinsic_curvature_tensor(const struct gkyl_gr_spacetime *spacetime, const double t, const double x,
  const double y, const double z, const double dx, const double dy, const double dz, double ***K)
{
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) (*K)[i][j] = 0.0;
}

// Gradient and Hessian of psi (bssn = false) or chi = psi^-2 (bssn = true).
static void
tov_iso_conformal_derivatives(const struct gkyl_gr_spacetime *spacetime, double x, double y, double z, bool bssn,
  double *val, double grad[3], double hess[3][3])
{
  double n[3], rb = tov_iso_rad(spacetime, x, y, z, n), p, dp, d2p, a, da;
  tov_iso_radial(TOV_ISO_SELF(spacetime), rb, &p, &dp, &d2p, &a, &da);
  double v = p, d1 = dp, d2 = d2p;
  if (bssn) {
    v = 1.0 / (p * p);
    d1 = -2.0 * dp / (p * p * p);
    d2 = 6.0 * dp * dp / (p * p * p * p) - 2.0 * d2p / (p * p * p);
  }
  double d1r = (rb > 1.0e-12) ? d1 / rb : d2; // Regular centre: Hessian = d2 delta_ij.
  *val = v;
  for (int i = 0; i < 3; ++i) {
    grad[i] = d1 * n[i];
    for (int j = 0; j < 3; ++j) hess[i][j] = (d2 - d1r) * n[i] * n[j] + ((i == j) ? d1r : 0.0);
  }
}

static void
tov_iso_conformal_factor(const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *psi)
{
  double g[3], hs[3][3];
  tov_iso_conformal_derivatives(spacetime, x, y, z, false, psi, g, hs);
}

static void
tov_iso_bssn_conformal_factor(const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *chi)
{
  double g[3], hs[3][3];
  tov_iso_conformal_derivatives(spacetime, x, y, z, true, chi, g, hs);
}

static void
tov_iso_conformal_factor_der(const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double **d)
{
  double v, g[3], hs[3][3];
  tov_iso_conformal_derivatives(spacetime, x, y, z, false, &v, g, hs);
  for (int i = 0; i < 3; ++i) (*d)[i] = g[i];
}

static void
tov_iso_bssn_conformal_factor_der(const struct gkyl_gr_spacetime *spacetime, const double t, const double x,
  const double y, const double z, const double dx, const double dy, const double dz, double **d)
{
  double v, g[3], hs[3][3];
  tov_iso_conformal_derivatives(spacetime, x, y, z, true, &v, g, hs);
  for (int i = 0; i < 3; ++i) (*d)[i] = g[i];
}

static void
tov_iso_conformal_factor_der2(const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ***d2)
{
  double v, g[3], hs[3][3];
  tov_iso_conformal_derivatives(spacetime, x, y, z, false, &v, g, hs);
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) (*d2)[i][j] = hs[i][j];
}

static void
tov_iso_bssn_conformal_factor_der2(const struct gkyl_gr_spacetime *spacetime, const double t, const double x,
  const double y, const double z, const double dx, const double dy, const double dz, double ***d2)
{
  double v, g[3], hs[3][3];
  tov_iso_conformal_derivatives(spacetime, x, y, z, true, &v, g, hs);
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) (*d2)[i][j] = hs[i][j];
}

static void
tov_iso_excision_region(const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, bool *in_excision_region)
{
  *in_excision_region = false;
}

static void
tov_iso_spatial_christoffel(const struct gkyl_gr_spacetime *s, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ****o)
{ gkyl_gr_spatial_christoffel_fd(s, t, x, y, z, dx, dy, dz, o); }
static void
tov_iso_spacetime_christoffel(const struct gkyl_gr_spacetime *s, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz, double ****o)
{ gkyl_gr_spacetime_christoffel_fd(s, t, x, y, z, dt, dx, dy, dz, o); }
static void
tov_iso_spatial_riemann_tensor(const struct gkyl_gr_spacetime *s, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double *****o)
{ gkyl_gr_spatial_riemann_tensor_fd(s, t, x, y, z, dx, dy, dz, o); }
static void
tov_iso_spacetime_riemann_tensor(const struct gkyl_gr_spacetime *s, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz, double *****o)
{ gkyl_gr_spacetime_riemann_tensor_fd(s, t, x, y, z, dt, dx, dy, dz, o); }
static void
tov_iso_spatial_ricci_tensor(const struct gkyl_gr_spacetime *s, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ***o)
{ gkyl_gr_spatial_ricci_tensor_fd(s, t, x, y, z, dx, dy, dz, o); }
static void
tov_iso_spacetime_ricci_tensor(const struct gkyl_gr_spacetime *s, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz, double ***o)
{ gkyl_gr_spacetime_ricci_tensor_fd(s, t, x, y, z, dt, dx, dy, dz, o); }
static void
tov_iso_spatial_ricci_scalar(const struct gkyl_gr_spacetime *s, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double *o)
{ gkyl_gr_spatial_ricci_scalar_fd(s, t, x, y, z, dx, dy, dz, o); }
static void
tov_iso_spacetime_ricci_scalar(const struct gkyl_gr_spacetime *s, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz, double *o)
{ gkyl_gr_spacetime_ricci_scalar_fd(s, t, x, y, z, dt, dx, dy, dz, o); }
static void
tov_iso_spatial_weyl_tensor(const struct gkyl_gr_spacetime *s, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double *****o)
{ gkyl_gr_spatial_weyl_tensor_fd(s, t, x, y, z, dx, dy, dz, o); }
static void
tov_iso_spacetime_weyl_tensor(const struct gkyl_gr_spacetime *s, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz, double *****o)
{ gkyl_gr_spacetime_weyl_tensor_fd(s, t, x, y, z, dt, dx, dy, dz, o); }

static void
tov_iso_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_gr_spacetime *base = container_of(ref, struct gkyl_gr_spacetime, ref_count);
  struct tov_iso *iso = container_of(base, struct tov_iso, spacetime);
  gkyl_free(iso->f); gkyl_free(iso->fp);
  gkyl_free(iso->mt); gkyl_free(iso->mpt); gkyl_free(iso->pht); gkyl_free(iso->phpt); gkyl_free(iso);
}

// Start-up self-checks, printed as [ISO]: the Hamiltonian identity, finite differences of psi, continuity at Rbar.
static void
tov_iso_selfcheck(const struct tov_iso *iso)
{
  double ham = 0.0, ham_at = 0.0, fd1 = 0.0, fd1_at = 0.0, fd2 = 0.0, fd2_at = 0.0, eps = 1.0e-4, de = 0.0, de_at = 0.0;
  double fda = 0.0, fda_at = 0.0;
  for (int k = 1; k <= 2400; ++k) {
    double rb = 12.0 * k / 2400.0, p, dp, d2p, a, da, pp, dpp, d2pp, pm, dpm, d2pm;
    tov_iso_radial(iso, rb, &p, &dp, &d2p, &a, &da);
    double e = 0.0, et = 0.0;
    if (rb < iso->Rbar) {
      double r = tov_iso_areal_of(iso, rb), m, mp, ph, php;
      tov_iso_mphi(iso, r, &m, &mp, &ph, &php);
      e = mp / (4.0 * M_PI * r * r);
      struct tov_eval_bl bl = { 0 }; gkyl_tov_eval_bl(iso->tov, r, &bl); et = bl.e;
    }
    double hres = fabs(d2p + 2.0 * dp / rb + 2.0 * M_PI * pow(p, 5.0) * e);
    if (hres > ham) { ham = hres; ham_at = rb; }
    if (fabs(e - et) > de) { de = fabs(e - et); de_at = rb; }
    if (fabs(rb - iso->Rbar) < 2.0 * eps) continue;
    double ap, am, dap, dam;
    tov_iso_radial(iso, rb + eps, &pp, &dpp, &d2pp, &ap, &dap);
    tov_iso_radial(iso, rb - eps, &pm, &dpm, &d2pm, &am, &dam);
    double e1 = fabs((pp - pm) / (2.0 * eps) - dp), e2 = fabs((dpp - dpm) / (2.0 * eps) - d2p);
    double e3 = fabs((ap - am) / (2.0 * eps) - da);
    if (e1 > fd1) { fd1 = e1; fd1_at = rb; }
    if (e2 > fd2) { fd2 = e2; fd2_at = rb; }
    if (e3 > fda) { fda = e3; fda_at = rb; }
  }
  double pi, dpi, d2pi, ai, dai, po, dpo, d2po, ao, dao;
  tov_iso_radial(iso, iso->Rbar * (1.0 - 1.0e-12), &pi, &dpi, &d2pi, &ai, &dai);
  tov_iso_radial(iso, iso->Rbar, &po, &dpo, &d2po, &ao, &dao);
  double pc, dpc, d2pc, ac, dac;
  tov_iso_radial(iso, 0.0, &pc, &dpc, &d2pc, &ac, &dac);
  printf("[ISO] M=%.6f R=%.6f Rbar=%.6f psi_c=%.6f alpha_c=%.6f chi_c=%.6f table h=%.3e n=%d\n",
    iso->M, iso->R, iso->Rbar, pc, ac, 1.0 / (pc * pc), iso->h, iso->n);
  printf("[ISO] max|psi''+2psi'/rbar+2pi psi^5 e| on (0,12] = %.3e at rbar=%.4f (e = m'/(4 pi r^2) of the C^1 m; max|e - table e|"
    " %.3e at %.4f)\n", ham, ham_at, de, de_at);
  printf("[ISO] FD (eps=%g) max|dpsi err| %.3e at %.4f, max|d2psi err| %.3e at %.4f, max|dalpha err| %.3e at %.4f\n",
    eps, fd1, fd1_at, fd2, fd2_at, fda, fda_at);
  printf("[ISO] at Rbar inside/outside: psi %.12f / %.12f, psi' %.6e / %.6e, psi'' %.6e / %.6e, alpha %.12f / %.12f,"
    " alpha' %.6e / %.6e\n", pi, po, dpi, dpo, d2pi, d2po, ai, ao, dai, dao);
}

static struct gkyl_gr_spacetime*
tov_iso_spacetime_new(const struct gkyl_tov *tov, double dr_tov)
{
  struct tov_iso *iso = gkyl_calloc(1, sizeof(struct tov_iso));
  iso->tov = tov;
  iso->M = gkyl_tov_star_mass(tov);
  iso->R = gkyl_tov_star_radius(tov);
  iso->Rbar = 0.5 * ((iso->R - iso->M) + sqrt(iso->R * iso->R - 2.0 * iso->M * iso->R));
  struct tov_eval_bl bc = { 0 };
  gkyl_tov_eval_bl(tov, 0.0, &bc);
  iso->e_c = bc.e;

  iso->dr_tov = dr_tov;
  iso->nt = (int) lround(iso->R / dr_tov);
  iso->mt = gkyl_malloc(sizeof(double[iso->nt + 1])); iso->mpt = gkyl_malloc(sizeof(double[iso->nt + 1]));
  iso->pht = gkyl_malloc(sizeof(double[iso->nt + 1])); iso->phpt = gkyl_malloc(sizeof(double[iso->nt + 1]));
  for (int j = 0; j <= iso->nt; ++j) {
    double r = j * dr_tov;
    struct tov_eval_bl b = { 0 };
    gkyl_tov_eval_bl(tov, r, &b);
    iso->mt[j] = b.m; iso->pht[j] = b.Phi;
    iso->mpt[j] = 4.0 * M_PI * r * r * b.e;
    iso->phpt[j] = (j == 0) ? 0.0 : (b.m + 4.0 * M_PI * r * r * r * b.P) / (r * (r - 2.0 * b.m));
  }
  iso->mt[iso->nt] = iso->M; iso->mpt[iso->nt] = 0.0; // surface node: P = e = 0 there
  iso->pht[iso->nt] = 0.5 * log(1.0 - 2.0 * iso->M / iso->R);
  iso->phpt[iso->nt] = iso->M / (iso->R * (iso->R - 2.0 * iso->M));
  iso->n = (int) ceil(iso->R / 1.0e-3);
  iso->h = iso->R / iso->n;
  iso->f = gkyl_malloc(sizeof(double[iso->n + 1]));
  iso->fp = gkyl_malloc(sizeof(double[iso->n + 1]));
  iso->f[iso->n] = log(iso->Rbar / iso->R);
  for (int k = 0; k <= iso->n; ++k) iso->fp[k] = tov_iso_dfdr(iso, k * iso->h);
  for (int k = iso->n; k > 0; --k) {
    double rm = (k - 0.5) * iso->h;
    iso->f[k - 1] = iso->f[k] - iso->h * (iso->fp[k] + 4.0 * tov_iso_dfdr(iso, rm) + iso->fp[k - 1]) / 6.0;
  }

  struct gkyl_gr_spacetime *st = &iso->spacetime;
  st->spatial_metric_tensor_func = tov_iso_spatial_metric_tensor;
  st->spacetime_metric_tensor_func = tov_iso_spacetime_metric_tensor;
  st->spatial_inv_metric_tensor_func = tov_iso_spatial_inv_metric_tensor;
  st->spacetime_inv_metric_tensor_func = tov_iso_spacetime_inv_metric_tensor;
  st->spatial_metric_det_func = tov_iso_spatial_metric_det;
  st->spacetime_metric_det_func = tov_iso_spacetime_metric_det;
  st->spatial_metric_tensor_der_func = tov_iso_spatial_metric_tensor_der;
  st->spacetime_metric_tensor_der_func = tov_iso_spacetime_metric_tensor_der;
  st->lapse_function_func = tov_iso_lapse_function;
  st->shift_vector_func = tov_iso_shift_vector;
  st->lapse_function_der_func = tov_iso_lapse_function_der;
  st->shift_vector_der_func = tov_iso_shift_vector_der;
  st->spatial_christoffel_func = tov_iso_spatial_christoffel;
  st->spacetime_christoffel_func = tov_iso_spacetime_christoffel;
  st->spatial_riemann_tensor_func = tov_iso_spatial_riemann_tensor;
  st->spacetime_riemann_tensor_func = tov_iso_spacetime_riemann_tensor;
  st->spatial_ricci_tensor_func = tov_iso_spatial_ricci_tensor;
  st->spacetime_ricci_tensor_func = tov_iso_spacetime_ricci_tensor;
  st->spatial_ricci_scalar_func = tov_iso_spatial_ricci_scalar;
  st->spacetime_ricci_scalar_func = tov_iso_spacetime_ricci_scalar;
  st->spatial_weyl_tensor_func = tov_iso_spatial_weyl_tensor;
  st->spacetime_weyl_tensor_func = tov_iso_spacetime_weyl_tensor;
  st->extrinsic_curvature_tensor_func = tov_iso_extrinsic_curvature_tensor;
  st->conformal_factor_func = tov_iso_conformal_factor;
  st->bssn_conformal_factor_func = tov_iso_bssn_conformal_factor;
  st->conformal_factor_der_func = tov_iso_conformal_factor_der;
  st->bssn_conformal_factor_der_func = tov_iso_bssn_conformal_factor_der;
  st->conformal_factor_der2_func = tov_iso_conformal_factor_der2;
  st->bssn_conformal_factor_der2_func = tov_iso_bssn_conformal_factor_der2;
  st->excision_region_func = tov_iso_excision_region;
  st->flags = 0;
  GKYL_CLEAR_CU_ALLOC(st->flags);
  st->ref_count = gkyl_ref_count_init(tov_iso_free);
  st->on_dev = st;

  tov_iso_selfcheck(iso);
  return st;
}

// Areal radius at coordinate radius rbar (for the fluid IC's table lookup).
static double
tov_iso_areal(const struct gkyl_gr_spacetime *spacetime, double rbar)
{
  return tov_iso_areal_of(TOV_ISO_SELF(spacetime), rbar);
}

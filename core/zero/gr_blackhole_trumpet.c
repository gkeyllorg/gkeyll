#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_chart.h>
#include <gkyl_gr_blackhole_trumpet.h>
#include <gkyl_gr_spacetime_diff.h>

// The most nodes of the table of the areal radius against the isotropic one.
#define TRUMPET_NODES_MAX 2048

// Step of the table in s = ln(r / M).
static const double trumpet_step = 0.02;
// Isotropic radii (over M) of the ends of the table. Below, ln(R - R_0) and ln(alpha) continue
// linearly in s; above, R comes from the expansion of ln(R / r) in M / R.
static const double trumpet_iso_min = 1.0e-10;
static const double trumpet_iso_max = 1.0e4;

// Nodes and weights of the 8-point Gauss-Legendre rule on [-1, 1].
static const double trumpet_gl_node[8] = {-0.96028985649753623168, -0.79666647741362673959,
                                          -0.52553240991632898582, -0.18343464249564980494,
                                          0.18343464249564980494,  0.52553240991632898582,
                                          0.79666647741362673959,  0.96028985649753623168};
static const double trumpet_gl_weight[8] = {0.10122853629037625915, 0.22238103445337447054,
                                            0.31370664587788728734, 0.36268378337836198297,
                                            0.36268378337836198297, 0.31370664587788728734,
                                            0.22238103445337447054, 0.10122853629037625915};

struct gr_blackhole_trumpet {
  struct gkyl_gr_spacetime spacetime; // Base spacetime object.

  double mass; // Mass of the black hole.
  double pos[3]; // Position of the black hole.
  double excision_radius; // Isotropic radius of the surface of the excision region.

  // In units of the mass.
  double rad_crit; // Areal radius of the critical point, R_c.
  double lapse_crit; // Lapse at the critical point, alpha_c.
  double slope_crit; // d alpha / dR of the trumpet at the critical point.
  double coef_sq; // C^2.
  double throat; // Areal radius of the throat, R_0.

  int num_nodes; // Nodes of the table.
  // Node n, in increasing s = ln r: s, w = ln(R - R_0), dw/ds, d^2w/ds^2, alpha and d alpha/ds.
  double table[TRUMPET_NODES_MAX][6];
};

// (expm1(z) - z) / z^2 = sum_n z^n / (n + 2)! and its derivative, by 14 terms of the series:
// for |z| <= 0.31 the first term left out is below 1e-17 of the sum.
static void
trumpet_series_exp(double z, double *g, double *dg)
{
  double coef[14];
  coef[0] = 0.5;
  for (int n = 1; n < 14; ++n) {
    coef[n] = coef[n - 1] / (n + 2);
  }
  *g = coef[13];
  *dg = 13.0 * coef[13];
  for (int n = 12; n >= 0; --n) {
    *g = coef[n] + (z * *g);
  }
  for (int n = 12; n >= 1; --n) {
    *dg = (n * coef[n]) + (z * *dg);
  }
}

// (u - log1p(u)) / u^2 = sum_n (-u)^n / (n + 2) and log1p(u) / u = sum_n (-u)^n / (n + 1), by 16
// terms of the series: for |u| < 0.1 the first term left out is below 1e-17.
static void
trumpet_series_log(double u, double *hfun, double *lfun)
{
  *hfun = 1.0 / 17.0;
  *lfun = 1.0 / 16.0;
  for (int n = 14; n >= 0; --n) {
    *hfun = (1.0 / (n + 2)) - (u * *hfun);
    *lfun = (1.0 / (n + 1)) - (u * *lfun);
  }
}

// Root sigma of Phi(sigma, delta) = F(alpha_c + sigma delta, R_c + delta) / delta^2, by Newton
// from sigma, for |delta| < R_c / 10. F = alpha^2 - f - C^2 exp(alpha) / R^4 and its first
// derivatives vanish at the critical point, so with u = delta / R_c, v = sigma - 4 log1p(u) /
// (u R_c) and K = C^2 exp(alpha_c) / R_c^4 = 2 alpha_c:
// Phi = sigma^2 + 2 / (R_c^2 (R_c + delta)) - K (v^2 (expm1(z) - z) / z^2 + 4 (u - log1p(u)) /
// (u R_c)^2), z = v delta. The trumpet is the root near d alpha / dR at the critical point.
static double
trumpet_sigma(const struct gr_blackhole_trumpet *bh, double delta, double sigma)
{
  double rad_crit = bh->rad_crit;
  double coef_k = 2.0 * bh->lapse_crit;
  double hfun, lfun;
  trumpet_series_log(delta / rad_crit, &hfun, &lfun);
  double offset = 4.0 * lfun / rad_crit;
  double fixed = (2.0 / (rad_crit * rad_crit * (rad_crit + delta))) -
                 (4.0 * coef_k * hfun / (rad_crit * rad_crit));

  for (int it = 0; it < 32; ++it) {
    double v = sigma - offset;
    double g, dg;
    trumpet_series_exp(v * delta, &g, &dg);
    double phi = (sigma * sigma) + fixed - (coef_k * v * v * g);
    double dphi = (2.0 * sigma) - (coef_k * v * ((2.0 * g) + (v * dg * delta)));
    double step = phi / dphi;
    sigma -= step;
    if (fabs(step) <= 4.0e-16 * fabs(sigma)) {
      break;
    }
  }
  return sigma;
}

// Root of F = alpha^2 + (R - R_0) Q(R) / R^4 - C^2 expm1(alpha) / R^4 by Newton from lapse, with
// (R - R_0) Q(R) = -R^4 + 2 R^3 - C^2, so the cancellation at the throat is exact.
static double
trumpet_lapse_newton(const struct gr_blackhole_trumpet *bh, double dthroat, double lapse)
{
  double throat = bh->throat;
  double rad = throat + dthroat;
  double rad_sq = rad * rad;
  double rad4 = rad_sq * rad_sq;
  double b = 2.0 - throat;
  double quot = -(rad_sq * rad) + (b * rad_sq) + (throat * b * rad) + (throat * throat * b);
  double fixed = dthroat * quot / rad4;
  double coef = bh->coef_sq / rad4;

  for (int it = 0; it < 32; ++it) {
    double expm = expm1(lapse);
    double fun = (lapse * lapse) + fixed - (coef * expm);
    double dfun = (2.0 * lapse) - (coef * (1.0 + expm));
    double step = fun / dfun;
    lapse -= step;
    if (fabs(step) <= 4.0e-16 * fabs(lapse)) {
      break;
    }
  }
  return lapse;
}

// Lapse of the trumpet at R = R_0 + dthroat (in units of M), and sigma = (alpha - alpha_c) /
// (R - R_c). Within R_c / 10 of the critical point, where the two roots of F meet, the root is that
// of Phi in sigma by Newton from the slope at the critical point: there sigma lies within 0.08 of
// it, and the other root of Phi near -1.6. Elsewhere the root of F by Newton from guess, a lapse
// on the same side of the minimum of F in alpha.
static double
trumpet_lapse(const struct gr_blackhole_trumpet *bh, double dthroat, double guess, double *sigma)
{
  double delta = (bh->throat + dthroat) - bh->rad_crit;
  if (fabs(delta) < 0.1 * bh->rad_crit) {
    *sigma = trumpet_sigma(bh, delta, bh->slope_crit);
    return bh->lapse_crit + (*sigma * delta);
  }
  double lapse = trumpet_lapse_newton(bh, dthroat, guess);
  *sigma = (lapse - bh->lapse_crit) / delta;
  return lapse;
}

// d alpha / dR of the trumpet at R (in units of M), from sigma = (alpha - alpha_c) / (R - R_c):
// alpha' = -F_R / F_alpha, with R^2 F_R = 6 - 4 R (1 - alpha^2) and
// F_alpha = 2 alpha - alpha^2 + 1 - 2 / R both multiples of R - R_c, divided by it exactly with
// 4 R_c (1 - alpha_c^2) = 6 and 2 alpha_c - alpha_c^2 + 1 = 2 / R_c.
static double
trumpet_dlapse(const struct gr_blackhole_trumpet *bh, double rad, double sigma)
{
  double lapse_crit = bh->lapse_crit;
  double delta = rad - bh->rad_crit;
  double num = (4.0 * (1.0 - (lapse_crit * lapse_crit))) -
               (4.0 * rad * sigma * ((2.0 * lapse_crit) + (sigma * delta)));
  double den =
    rad * rad *
    ((((2.0 - (2.0 * lapse_crit)) - (sigma * delta)) * sigma) + (2.0 / (bh->rad_crit * rad)));
  return num / den;
}

// Node of the table at w = ln(R - R_0) (in units of M), with ds = dR / (alpha R): w, dw/ds,
// d^2w/ds^2, alpha and d alpha/ds in node[1] to node[5].
static void
trumpet_node(const struct gr_blackhole_trumpet *bh, double w, double guess, double node[6])
{
  double dthroat = exp(w);
  double rad = bh->throat + dthroat;
  double sigma;
  double lapse = trumpet_lapse(bh, dthroat, guess, &sigma);
  double dlapse = trumpet_dlapse(bh, rad, sigma);
  double dw = lapse * rad / dthroat;

  node[1] = w;
  node[2] = dw;
  node[3] = dw * (((dlapse * rad) + lapse) - dw);
  node[4] = lapse;
  node[5] = dlapse * lapse * rad;
}

// s(w1) - s(w0) = int_w0^w1 (R - R_0) / (alpha R) dw by the 8-point Gauss-Legendre rule, its
// points taken from w0 to w1. On entry lapse is the lapse at w0; on exit, at the last point.
static double
trumpet_segment(const struct gr_blackhole_trumpet *bh, double w0, double w1, double *lapse)
{
  double half = 0.5 * (w1 - w0), mid = 0.5 * (w1 + w0);
  double sum = 0.0;
  for (int q = 0; q < 8; ++q) {
    double dthroat = exp(mid + (half * trumpet_gl_node[q]));
    double sigma;
    *lapse = trumpet_lapse(bh, dthroat, *lapse, &sigma);
    sum += trumpet_gl_weight[q] * dthroat / (*lapse * (bh->throat + dthroat));
  }
  return half * sum;
}

// ln(r / M) at the critical point: ln R_c - I(R_c), I(R) = int_R^inf (1 / alpha - 1) dR' / R',
// by the 8-point rule on 16 panels of t = R_c / R', I = int_0^1 (1 / alpha(R_c / t) - 1) dt / t,
// whose integrand is analytic on [0, 1].
static double
trumpet_iso_log_crit(const struct gr_blackhole_trumpet *bh)
{
  double sum = 0.0, lapse = 1.0;
  for (int p = 0; p < 16; ++p) {
    for (int q = 0; q < 8; ++q) {
      double t = (p + 0.5 + (0.5 * trumpet_gl_node[q])) / 16.0;
      double sigma;
      lapse = trumpet_lapse(bh, (bh->rad_crit / t) - bh->throat, lapse, &sigma);
      sum += trumpet_gl_weight[q] * ((1.0 / lapse) - 1.0) / (32.0 * t);
    }
  }
  return log(bh->rad_crit) - sum;
}

// The table of w = ln(R - R_0) against s = ln r, from r = trumpet_iso_min to trumpet_iso_max, with
// nodes about trumpet_step apart in s.
static void
trumpet_build_table(struct gr_blackhole_trumpet *bh)
{
  double s_min = log(trumpet_iso_min), s_max = log(trumpet_iso_max);
  double(*table)[6] = bh->table;
  double node_crit[6];
  node_crit[0] = trumpet_iso_log_crit(bh);
  trumpet_node(bh, log(bh->rad_crit - bh->throat), bh->lapse_crit, node_crit);

  // Inward from the critical point, in decreasing s, then reversed.
  int n = 0;
  double node[6];
  for (int c = 0; c < 6; ++c) {
    node[c] = node_crit[c];
  }
  while (node[0] > s_min) {
    double w = node[1] - (trumpet_step * node[2]);
    double lapse = node[4];
    double s = node[0] + trumpet_segment(bh, node[1], w, &lapse);
    trumpet_node(bh, w, node[4], node);
    node[0] = s;
    assert(n < TRUMPET_NODES_MAX);
    for (int c = 0; c < 6; ++c) {
      table[n][c] = node[c];
    }
    n += 1;
  }
  for (int k = 0; k < n / 2; ++k) {
    for (int c = 0; c < 6; ++c) {
      double tmp = table[k][c];
      table[k][c] = table[n - 1 - k][c];
      table[n - 1 - k][c] = tmp;
    }
  }

  // Outward from the critical point.
  for (int c = 0; c < 6; ++c) {
    node[c] = node_crit[c];
  }
  assert(n < TRUMPET_NODES_MAX);
  for (int c = 0; c < 6; ++c) {
    table[n][c] = node[c];
  }
  n += 1;
  while (node[0] < s_max) {
    double w = node[1] + (trumpet_step * node[2]);
    double lapse = node[4];
    double s = node[0] + trumpet_segment(bh, node[1], w, &lapse);
    trumpet_node(bh, w, node[4], node);
    node[0] = s;
    assert(n < TRUMPET_NODES_MAX);
    for (int c = 0; c < 6; ++c) {
      table[n][c] = node[c];
    }
    n += 1;
  }
  bh->num_nodes = n;
}

// R - R_0 and the lapse at the isotropic radius iso (all in units of M), and
// sigma = (alpha - alpha_c) / (R - R_c). Within the table, w = ln(R - R_0) is the quintic Hermite
// interpolant of the nodes and the lapse the root from the cubic Hermite interpolant.
static void
trumpet_at_iso(
  const struct gr_blackhole_trumpet *bh, double iso, double *dthroat, double *lapse, double *sigma
)
{
  const double(*table)[6] = bh->table;
  int last = bh->num_nodes - 1;
  double s = log(iso);
  double guess;

  if (s <= table[0][0]) {
    double ds = s - table[0][0];
    *dthroat = exp(table[0][1] + (table[0][2] * ds));
    guess = table[0][4] * exp(table[0][5] * ds / table[0][4]);
  } else if (s >= table[last][0]) {
    // R = r exp(I(R)), I = 1 / R + 3 / (4 R^2) + 5 / (6 R^3) + (35 / 8 - C^2 e / 2) / (4 R^4),
    // to below 1e-17 for R > 1e4.
    double coef4 = ((35.0 / 8.0) - (0.5 * bh->coef_sq * exp(1.0))) / 4.0;
    double rad = iso;
    for (int it = 0; it < 4; ++it) {
      double inv = 1.0 / rad;
      rad = iso * exp(inv * (1.0 + (inv * (0.75 + (inv * ((5.0 / 6.0) + (inv * coef4)))))));
    }
    *dthroat = rad - bh->throat;
    guess = sqrt(1.0 - (2.0 / rad));
  } else {
    int lo = 0, hi = last;
    while (hi - lo > 1) {
      int mid = (lo + hi) / 2;
      if (table[mid][0] <= s) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const double *n0 = table[lo], *n1 = table[lo + 1];
    double len = n1[0] - n0[0];
    double t = (s - n0[0]) / len;
    double t2 = t * t, t3 = t2 * t;
    double t4 = t3 * t, t5 = t4 * t;
    double w = (n0[1] * (1.0 - (10.0 * t3) + (15.0 * t4) - (6.0 * t5))) +
               (len * n0[2] * (t - (6.0 * t3) + (8.0 * t4) - (3.0 * t5))) +
               (len * len * n0[3] * 0.5 * (t2 - (3.0 * t3) + (3.0 * t4) - t5)) +
               (len * len * n1[3] * 0.5 * (t3 - (2.0 * t4) + t5)) +
               (len * n1[2] * (-(4.0 * t3) + (7.0 * t4) - (3.0 * t5))) +
               (n1[1] * ((10.0 * t3) - (15.0 * t4) + (6.0 * t5)));
    *dthroat = exp(w);
    guess = (n0[4] * (1.0 - (3.0 * t2) + (2.0 * t3))) + (len * n0[5] * (t - (2.0 * t2) + t3)) +
            (n1[4] * ((3.0 * t2) - (2.0 * t3))) + (len * n1[5] * (t3 - t2));
  }
  *lapse = trumpet_lapse(bh, *dthroat, guess, sigma);
}

static void
blackhole_trumpet_excision_region(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, bool *in_excision_region
)
{
  const struct gr_blackhole_trumpet *blackhole_trumpet =
    container_of(spacetime, struct gr_blackhole_trumpet, spacetime);
  double pos[3] = {
    x - blackhole_trumpet->pos[0], y - blackhole_trumpet->pos[1], z - blackhole_trumpet->pos[2]
  };
  double iso_rad = sqrt((pos[0] * pos[0]) + (pos[1] * pos[1]) + (pos[2] * pos[2]));

  *in_excision_region = iso_rad <= blackhole_trumpet->excision_radius;
}

// With (X, Y, Z) the position relative to the hole and r its length: alpha(R(r)),
// gamma_ij = (R / r)^2 delta_ij and beta^i = b X^i with b = sqrt(alpha^2 - f) / R =
// C exp(alpha / 2) / R^3. Derivatives are analytic, from dR/dr = alpha R / r: d(R / r)/dr =
// R (alpha - 1) / r^2 and db/dr = b (alpha' / 2 - 3 / R) dR/dr.
static void
blackhole_trumpet_metric_point(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, struct gkyl_gr_metric_point *metric_point
)
{
  const struct gr_blackhole_trumpet *blackhole_trumpet =
    container_of(spacetime, struct gr_blackhole_trumpet, spacetime);
  double mass = blackhole_trumpet->mass;
  double pos[3] = {
    x - blackhole_trumpet->pos[0], y - blackhole_trumpet->pos[1], z - blackhole_trumpet->pos[2]
  };
  double iso_rad = sqrt((pos[0] * pos[0]) + (pos[1] * pos[1]) + (pos[2] * pos[2]));

  double dthroat, lapse, sigma;
  trumpet_at_iso(blackhole_trumpet, iso_rad / mass, &dthroat, &lapse, &sigma);
  double rad_unit = blackhole_trumpet->throat + dthroat;
  double rad = mass * rad_unit;
  double dlapse_drad = trumpet_dlapse(blackhole_trumpet, rad_unit, sigma) / mass;

  double drad = lapse * rad / iso_rad;
  double conf_root = rad / iso_rad;
  double conf = conf_root * conf_root;
  double dconf = 2.0 * conf_root * rad * (lapse - 1.0) / (iso_rad * iso_rad);
  double vel = sqrt(blackhole_trumpet->coef_sq) * exp(0.5 * lapse) / (rad_unit * rad_unit);
  double coef_shift = vel / rad;
  double dlapse = dlapse_drad * drad;
  double dcoef_shift = coef_shift * ((0.5 * dlapse) - (3.0 * drad / rad));

  metric_point->lapse = lapse;
  for (int i = 0; i < 3; i++) {
    metric_point->shift[i] = coef_shift * pos[i];
    for (int j = 0; j < 3; j++) {
      metric_point->metric[i][j] = i == j ? conf : 0.0;
    }
  }
  for (int k = 0; k < 3; k++) {
    double diso_rad = pos[k] / iso_rad;
    metric_point->dlapse[k] = dlapse * diso_rad;
    for (int i = 0; i < 3; i++) {
      metric_point->dshift[k][i] = (dcoef_shift * diso_rad * pos[i]) + (i == k ? coef_shift : 0.0);
      for (int j = 0; j < 3; j++) {
        metric_point->dmetric[k][i][j] = i == j ? dconf * diso_rad : 0.0;
      }
    }
  }
}

// (r, theta, phi) are the spherical coordinates of the isotropic ones; R, theta and phi are the
// Schwarzschild ones, and dR = (alpha R / r) dr. The trumpet time T has
// dt_Schw = dT - (sqrt(alpha^2 - f) / (alpha f)) dR, so the ingoing Kerr time, dt_Kerr =
// dt_Schw + (2 M / (R f)) dR, has dt_Kerr = dT + (1 / (alpha (alpha + sqrt(alpha^2 - f))) - 1) dR.
static void
blackhole_trumpet_hole_point(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, struct gkyl_gr_hole_point *hole_point
)
{
  const struct gr_blackhole_trumpet *blackhole_trumpet =
    container_of(spacetime, struct gr_blackhole_trumpet, spacetime);
  double mass = blackhole_trumpet->mass;
  double pos[3] = {
    x - blackhole_trumpet->pos[0], y - blackhole_trumpet->pos[1], z - blackhole_trumpet->pos[2]
  };
  double chart_pos[3], cart_pos[3], jac[3][3], jac_inv[3][3], hess[3][3][3];
  gkyl_chart_from_cart(GKYL_CHART_SPH, 0.0, pos, chart_pos);
  gkyl_chart_to_cart(GKYL_CHART_SPH, 0.0, chart_pos, cart_pos, jac, jac_inv, hess);

  double iso_rad = chart_pos[0];
  double dthroat, lapse, sigma;
  trumpet_at_iso(blackhole_trumpet, iso_rad / mass, &dthroat, &lapse, &sigma);
  double rad_unit = blackhole_trumpet->throat + dthroat;
  double rad = mass * rad_unit;
  double drad = lapse * rad / iso_rad;
  double vel = sqrt(blackhole_trumpet->coef_sq) * exp(0.5 * lapse) / (rad_unit * rad_unit);
  double dtime = (1.0 / (lapse * (lapse + vel))) - 1.0;

  *hole_point = (struct gkyl_gr_hole_point){
    .mass = mass,
    .mspin = 0.0,
    .rad = rad,
    .theta = chart_pos[1],
    .rot = {-pos[1], pos[0], 0.0},
  };
  hole_point->jac[0][0] = 1.0;
  for (int j = 0; j < 3; j++) {
    hole_point->jac[0][j + 1] = dtime * drad * jac_inv[0][j];
    hole_point->jac[1][j + 1] = drad * jac_inv[0][j];
    hole_point->jac[2][j + 1] = jac_inv[1][j];
    hole_point->jac[3][j + 1] = jac_inv[2][j];
  }
}

void
gkyl_gr_blackhole_trumpet_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_gr_spacetime *base = container_of(ref, struct gkyl_gr_spacetime, ref_count);

  if (gkyl_gr_spacetime_is_cu_dev(base)) {
    // Free inner on_dev object.
    struct gr_blackhole_trumpet *gr_blackhole_trumpet =
      container_of(base->on_dev, struct gr_blackhole_trumpet, spacetime);
    gkyl_cu_free(gr_blackhole_trumpet);
  }

  struct gr_blackhole_trumpet *gr_blackhole_trumpet =
    container_of(base, struct gr_blackhole_trumpet, spacetime);
  gkyl_free(gr_blackhole_trumpet);
}

struct gkyl_gr_spacetime *
gkyl_gr_blackhole_trumpet_new(bool use_gpu, double mass, double pos_x, double pos_y, double pos_z)
{
  return gkyl_gr_blackhole_trumpet_inew(&(struct gkyl_gr_blackhole_trumpet_inp){
    .use_gpu = use_gpu,
    .mass = mass,
    .pos_x = pos_x,
    .pos_y = pos_y,
    .pos_z = pos_z,
  });
}

struct gkyl_gr_spacetime *
gkyl_gr_blackhole_trumpet_inew(const struct gkyl_gr_blackhole_trumpet_inp *inp)
{
  assert(inp->mass > 0.0);

  struct gr_blackhole_trumpet *gr_blackhole_trumpet =
    gkyl_malloc(sizeof(struct gr_blackhole_trumpet));

  gr_blackhole_trumpet->mass = inp->mass;

  gr_blackhole_trumpet->pos[0] = inp->pos_x;
  gr_blackhole_trumpet->pos[1] = inp->pos_y;
  gr_blackhole_trumpet->pos[2] = inp->pos_z;

  double rad_crit = 0.25 * (3.0 + sqrt(10.0));
  double lapse_crit = sqrt(10.0) - 3.0;
  double coef_sq = 0.5 * rad_crit * rad_crit * rad_crit * exp(-lapse_crit);
  gr_blackhole_trumpet->rad_crit = rad_crit;
  gr_blackhole_trumpet->lapse_crit = lapse_crit;
  gr_blackhole_trumpet->coef_sq = coef_sq;
  // The larger root of (1 - alpha_c) p^2 + (8 alpha_c / R_c) p + 2 / R_c^3 - 20 alpha_c / R_c^2,
  // the second-order part of F about the critical point.
  double qa = 1.0 - lapse_crit, qb = 8.0 * lapse_crit / rad_crit;
  double qc =
    (2.0 / (rad_crit * rad_crit * rad_crit)) - (20.0 * lapse_crit / (rad_crit * rad_crit));
  gr_blackhole_trumpet->slope_crit = (-qb + sqrt((qb * qb) - (4.0 * qa * qc))) / (2.0 * qa);
  // The throat, the root of -R^4 + 2 R^3 - C^2 between 1 and 3 / 2, by bisection to the last bit.
  double lo = 1.0, hi = 1.5;
  for (int it = 0; it < 64; ++it) {
    double mid = 0.5 * (lo + hi);
    double val = (mid * mid * mid * (2.0 - mid)) - coef_sq;
    if (val < 0.0) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  gr_blackhole_trumpet->throat = 0.5 * (lo + hi);

  trumpet_build_table(gr_blackhole_trumpet);

  // The horizon, R = 2 M, at s = ln r of the critical point plus the integral of ds from there.
  double w_crit = log(rad_crit - gr_blackhole_trumpet->throat);
  double w_hor = log(2.0 - gr_blackhole_trumpet->throat);
  double s_hor = 0.0, lapse = lapse_crit;
  for (int p = 0; p < 8; ++p) {
    double w0 = w_crit + ((w_hor - w_crit) * p / 8.0);
    double w1 = w_crit + ((w_hor - w_crit) * (p + 1) / 8.0);
    s_hor += trumpet_segment(gr_blackhole_trumpet, w0, w1, &lapse);
  }
  double rad_horizon = inp->mass * exp(trumpet_iso_log_crit(gr_blackhole_trumpet) + s_hor);
  gr_blackhole_trumpet->excision_radius = inp->excision_radius > 0.0 ? inp->excision_radius :
                                                                       rad_horizon;

  gr_blackhole_trumpet->spacetime.spatial_metric_tensor_func =
    gkyl_gr_spacetime_point_spatial_metric_tensor;
  gr_blackhole_trumpet->spacetime.spacetime_metric_tensor_func =
    gkyl_gr_spacetime_point_spacetime_metric_tensor;

  gr_blackhole_trumpet->spacetime.spatial_inv_metric_tensor_func =
    gkyl_gr_spacetime_spatial_inv_metric_tensor;
  gr_blackhole_trumpet->spacetime.spacetime_inv_metric_tensor_func =
    gkyl_gr_spacetime_spacetime_inv_metric_tensor;

  gr_blackhole_trumpet->spacetime.spatial_metric_det_func = gkyl_gr_spacetime_spatial_metric_det;
  gr_blackhole_trumpet->spacetime.spacetime_metric_det_func =
    gkyl_gr_spacetime_spacetime_metric_det;

  gr_blackhole_trumpet->spacetime.spatial_metric_tensor_der_func =
    gkyl_gr_spatial_metric_tensor_diff;
  gr_blackhole_trumpet->spacetime.spacetime_metric_tensor_der_func =
    gkyl_gr_spacetime_metric_tensor_diff;

  gr_blackhole_trumpet->spacetime.lapse_function_func = gkyl_gr_spacetime_point_lapse_function;
  gr_blackhole_trumpet->spacetime.shift_vector_func = gkyl_gr_spacetime_point_shift_vector;

  gr_blackhole_trumpet->spacetime.lapse_function_der_func = gkyl_gr_lapse_function_diff;
  gr_blackhole_trumpet->spacetime.shift_vector_der_func = gkyl_gr_shift_vector_diff;

  gr_blackhole_trumpet->spacetime.spatial_christoffel_func = gkyl_gr_spatial_christoffel_fd;
  gr_blackhole_trumpet->spacetime.spacetime_christoffel_func = gkyl_gr_spacetime_christoffel_fd;

  gr_blackhole_trumpet->spacetime.spatial_riemann_tensor_func = gkyl_gr_spatial_riemann_tensor_fd;
  gr_blackhole_trumpet->spacetime.spacetime_riemann_tensor_func =
    gkyl_gr_spacetime_riemann_tensor_fd;

  gr_blackhole_trumpet->spacetime.spatial_ricci_tensor_func = gkyl_gr_spatial_ricci_tensor_fd;
  gr_blackhole_trumpet->spacetime.spacetime_ricci_tensor_func = gkyl_gr_spacetime_ricci_tensor_fd;

  gr_blackhole_trumpet->spacetime.spatial_ricci_scalar_func = gkyl_gr_spatial_ricci_scalar_fd;
  gr_blackhole_trumpet->spacetime.spacetime_ricci_scalar_func = gkyl_gr_spacetime_ricci_scalar_fd;

  gr_blackhole_trumpet->spacetime.spatial_weyl_tensor_func = gkyl_gr_spatial_weyl_tensor_fd;
  gr_blackhole_trumpet->spacetime.spacetime_weyl_tensor_func = gkyl_gr_spacetime_weyl_tensor_fd;

  gr_blackhole_trumpet->spacetime.extrinsic_curvature_tensor_func =
    gkyl_gr_spacetime_extrinsic_curvature_tensor;

  gr_blackhole_trumpet->spacetime.conformal_factor_func = gkyl_gr_spacetime_conformal_factor;
  gr_blackhole_trumpet->spacetime.bssn_conformal_factor_func =
    gkyl_gr_spacetime_bssn_conformal_factor;

  gr_blackhole_trumpet->spacetime.conformal_factor_der_func = gkyl_gr_conformal_factor_diff;
  gr_blackhole_trumpet->spacetime.bssn_conformal_factor_der_func =
    gkyl_gr_bssn_conformal_factor_diff;

  gr_blackhole_trumpet->spacetime.conformal_factor_der2_func = gkyl_gr_conformal_factor_diff2;
  gr_blackhole_trumpet->spacetime.bssn_conformal_factor_der2_func =
    gkyl_gr_bssn_conformal_factor_diff2;

  gr_blackhole_trumpet->spacetime.excision_region_func = blackhole_trumpet_excision_region;
  gr_blackhole_trumpet->spacetime.metric_point_func = blackhole_trumpet_metric_point;
  gr_blackhole_trumpet->spacetime.hole_point_func = blackhole_trumpet_hole_point;

  gr_blackhole_trumpet->spacetime.flags = 0;
  GKYL_CLEAR_CU_ALLOC(gr_blackhole_trumpet->spacetime.flags);
  gr_blackhole_trumpet->spacetime.ref_count = gkyl_ref_count_init(gkyl_gr_blackhole_trumpet_free);
  gr_blackhole_trumpet->spacetime.on_dev =
    &gr_blackhole_trumpet->spacetime; // On the CPU, the spacetime object points to itself.

  return &gr_blackhole_trumpet->spacetime;
}

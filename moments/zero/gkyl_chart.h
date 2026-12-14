#pragma once

#include <math.h>

#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_util.h>

// Kinds of the coordinates of a chart, by their relation to the Cartesian-like coordinates
// (X, Y, Z) in which the spacetimes are written. A grid carries the first coordinates of its
// chart; the others are those of a symmetry of the solution.
enum gkyl_chart_kind {
  GKYL_CHART_CART = 0, // Cartesian (x, y, z): the identity.
  GKYL_CHART_CYL, // Cylindrical (r, z, phi): X = r cos(phi), Y = r sin(phi), Z = z.
  // Spherical (r, theta, phi): X = r sin(theta) cos(phi), Y = r sin(theta) sin(phi),
  // Z = r cos(theta).
  GKYL_CHART_SPH,
  GKYL_CHART_POLAR, // Polar (r, phi, z): the cylindrical chart with the angle second.
  // Spheroidal (r, theta, phi) with a parameter a: X + i Y = (r + i a) exp(i phi) sin(theta),
  // Z = r cos(theta), the coordinates in which the horizons of a Kerr-Schild black hole of spin a
  // are surfaces of constant r. The spherical chart for a = 0.
  GKYL_CHART_SPHEROIDAL
};

// Context of gkyl_chart_eval_metric_point: the chart, the spacetime and the number of coordinates
// the caller passes.
struct gkyl_chart_metric_ctx {
  enum gkyl_chart_kind chart; // Kind of the chart.
  double chart_param; // Parameter of the chart (a of the spheroidal chart).
  int ndim; // Number of coordinates in xn.
  // Spacetime, written in the Cartesian-like coordinates (0: flat space).
  const struct gkyl_gr_spacetime *spacetime;
};

/**
 * Cartesian-like coordinates of a point of a chart, with the first and second derivatives of the
 * transformation. On an axis of the chart (and at the origin of the spherical chart) the inverse
 * derivatives that have no limit are set to zero.
 *
 * @param chart Kind of the chart.
 * @param chart_param Parameter of the chart.
 * @param x Coordinates of the point in the chart (3 of them).
 * @param x_cart On output, the Cartesian-like coordinates X^a.
 * @param jac On output, jac[a][i] = dX^a/dx^i.
 * @param jac_inv On output, jac_inv[i][a] = dx^i/dX^a.
 * @param hess On output, hess[a][i][j] = d^2 X^a/dx^i dx^j.
 */
GKYL_CU_DH static inline void
gkyl_chart_to_cart(
  enum gkyl_chart_kind chart, double chart_param, const double *x, double *x_cart, double jac[3][3],
  double jac_inv[3][3], double hess[3][3][3]
)
{
  for (int a = 0; a < 3; ++a) {
    x_cart[a] = x[a];
    for (int i = 0; i < 3; ++i) {
      jac[a][i] = jac_inv[a][i] = a == i ? 1.0 : 0.0;
      for (int j = 0; j < 3; ++j) {
        hess[a][i][j] = 0.0;
      }
    }
  }
  switch (chart) {
    case GKYL_CHART_CART:
      break;

    case GKYL_CHART_CYL:
    case GKYL_CHART_POLAR: {
      int ir = 0, iz = chart == GKYL_CHART_CYL ? 1 : 2, iphi = chart == GKYL_CHART_CYL ? 2 : 1;
      double r = x[ir], sin_ph = sin(x[iphi]), cos_ph = cos(x[iphi]);
      double r_inv = r != 0.0 ? 1.0 / r : 0.0;
      x_cart[0] = r * cos_ph;
      x_cart[1] = r * sin_ph;
      x_cart[2] = x[iz];
      for (int a = 0; a < 3; ++a) {
        for (int i = 0; i < 3; ++i) {
          jac[a][i] = jac_inv[i][a] = 0.0;
        }
      }
      jac[0][ir] = cos_ph;
      jac[0][iphi] = -r * sin_ph;
      jac[1][ir] = sin_ph;
      jac[1][iphi] = r * cos_ph;
      jac[2][iz] = 1.0;
      jac_inv[ir][0] = cos_ph;
      jac_inv[ir][1] = sin_ph;
      jac_inv[iz][2] = 1.0;
      jac_inv[iphi][0] = -sin_ph * r_inv;
      jac_inv[iphi][1] = cos_ph * r_inv;
      hess[0][ir][iphi] = hess[0][iphi][ir] = -sin_ph;
      hess[0][iphi][iphi] = -r * cos_ph;
      hess[1][ir][iphi] = hess[1][iphi][ir] = cos_ph;
      hess[1][iphi][iphi] = -r * sin_ph;
      break;
    }

    case GKYL_CHART_SPH:
    case GKYL_CHART_SPHEROIDAL: {
      double a_sph = chart == GKYL_CHART_SPHEROIDAL ? chart_param : 0.0;
      double r = x[0], sin_th = sin(x[1]), cos_th = cos(x[1]), sin_ph = sin(x[2]),
             cos_ph = cos(x[2]);
      double rho_sq = r * r + a_sph * a_sph * cos_th * cos_th;
      double rho_sq_inv = rho_sq != 0.0 ? 1.0 / rho_sq : 0.0;
      double axis_inv = rho_sq * sin_th != 0.0 ? 1.0 / (rho_sq * sin_th) : 0.0;
      // (r + i a) exp(i phi).
      double w_re = r * cos_ph - a_sph * sin_ph, w_im = r * sin_ph + a_sph * cos_ph;
      x_cart[0] = w_re * sin_th;
      x_cart[1] = w_im * sin_th;
      x_cart[2] = r * cos_th;
      jac[0][0] = cos_ph * sin_th;
      jac[0][1] = w_re * cos_th;
      jac[0][2] = -w_im * sin_th;
      jac[1][0] = sin_ph * sin_th;
      jac[1][1] = w_im * cos_th;
      jac[1][2] = w_re * sin_th;
      jac[2][0] = cos_th;
      jac[2][1] = -r * sin_th;
      jac[2][2] = 0.0;
      jac_inv[0][0] = sin_th * r * w_re * rho_sq_inv;
      jac_inv[0][1] = sin_th * r * w_im * rho_sq_inv;
      jac_inv[0][2] = (r * r + a_sph * a_sph) * cos_th * rho_sq_inv;
      jac_inv[1][0] = cos_th * w_re * rho_sq_inv;
      jac_inv[1][1] = cos_th * w_im * rho_sq_inv;
      jac_inv[1][2] = -r * sin_th * rho_sq_inv;
      jac_inv[2][0] = (-r * sin_ph - a_sph * cos_th * cos_th * cos_ph) * axis_inv;
      jac_inv[2][1] = (r * cos_ph - a_sph * cos_th * cos_th * sin_ph) * axis_inv;
      jac_inv[2][2] = a_sph * cos_th * rho_sq_inv;
      hess[0][0][1] = hess[0][1][0] = cos_ph * cos_th;
      hess[0][0][2] = hess[0][2][0] = -sin_ph * sin_th;
      hess[0][1][1] = -w_re * sin_th;
      hess[0][1][2] = hess[0][2][1] = -w_im * cos_th;
      hess[0][2][2] = -w_re * sin_th;
      hess[1][0][1] = hess[1][1][0] = sin_ph * cos_th;
      hess[1][0][2] = hess[1][2][0] = cos_ph * sin_th;
      hess[1][1][1] = -w_im * sin_th;
      hess[1][1][2] = hess[1][2][1] = w_re * cos_th;
      hess[1][2][2] = -w_im * sin_th;
      hess[2][0][1] = hess[2][1][0] = -sin_th;
      hess[2][1][1] = -r * cos_th;
      break;
    }
  }
}

/**
 * Metric at a point in the coordinates of a chart, from the metric at the same point in the
 * Cartesian-like coordinates: lapse, shift and spatial metric transform as a scalar, a vector and
 * a tensor, and their derivatives take the change of the basis from the second derivatives of
 * the transformation.
 *
 * @param jac Derivatives of the transformation (gkyl_chart_to_cart).
 * @param jac_inv Inverse derivatives of the transformation.
 * @param hess Second derivatives of the transformation.
 * @param mp_cart Metric at the point in the Cartesian-like coordinates.
 * @param mp On output, the metric at the point in the coordinates of the chart.
 */
GKYL_CU_DH static inline void
gkyl_chart_pullback_metric_point(
  const double jac[3][3], const double jac_inv[3][3], const double hess[3][3][3],
  const struct gkyl_gr_metric_point *mp_cart, struct gkyl_gr_metric_point *mp
)
{
  *mp = (struct gkyl_gr_metric_point){.lapse = mp_cart->lapse};
  for (int k = 0; k < 3; ++k) {
    for (int c = 0; c < 3; ++c) {
      mp->dlapse[k] += jac[c][k] * mp_cart->dlapse[c];
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int a = 0; a < 3; ++a) {
      mp->shift[i] += jac_inv[i][a] * mp_cart->shift[a];
    }
  }
  for (int k = 0; k < 3; ++k) {
    // Derivative of the Cartesian-like components along the coordinate k of the chart, less the
    // part from the change of the basis.
    double dshift_cart[3] = {0.0};
    for (int a = 0; a < 3; ++a) {
      for (int c = 0; c < 3; ++c) {
        dshift_cart[a] += jac[c][k] * mp_cart->dshift[c][a];
      }
      for (int j = 0; j < 3; ++j) {
        dshift_cart[a] -= hess[a][j][k] * mp->shift[j];
      }
    }
    for (int i = 0; i < 3; ++i) {
      for (int a = 0; a < 3; ++a) {
        mp->dshift[k][i] += jac_inv[i][a] * dshift_cart[a];
      }
    }
  }
  // gamma_ab jac^b_j.
  double metric_jac[3][3] = {{0.0}};
  for (int a = 0; a < 3; ++a) {
    for (int j = 0; j < 3; ++j) {
      for (int b = 0; b < 3; ++b) {
        metric_jac[a][j] += mp_cart->metric[a][b] * jac[b][j];
      }
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int a = 0; a < 3; ++a) {
        mp->metric[i][j] += jac[a][i] * metric_jac[a][j];
      }
    }
  }
  for (int k = 0; k < 3; ++k) {
    // Derivative of gamma_ab along the coordinate k of the chart.
    double dmetric_cart[3][3] = {{0.0}};
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        for (int c = 0; c < 3; ++c) {
          dmetric_cart[a][b] += jac[c][k] * mp_cart->dmetric[c][a][b];
        }
      }
    }
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        double sum = 0.0;
        for (int a = 0; a < 3; ++a) {
          double dmetric_jac = 0.0;
          for (int b = 0; b < 3; ++b) {
            dmetric_jac += dmetric_cart[a][b] * jac[b][j];
          }
          sum += jac[a][i] * dmetric_jac + hess[a][i][k] * metric_jac[a][j] +
                 hess[a][j][k] * metric_jac[a][i];
        }
        mp->dmetric[k][i][j] = sum;
      }
    }
  }
}

/**
 * Coordinates of a point of a chart from the coordinates a grid carries: the coordinates beyond
 * ndim take the values of the symmetry of the solution, 0, and theta = pi/2 in the spherical and
 * spheroidal charts.
 *
 * @param chart Kind of the chart.
 * @param ndim Number of coordinates in xn.
 * @param xn Coordinates the grid carries (ndim of them).
 * @param x On output, the coordinates of the point in the chart (3 of them).
 */
GKYL_CU_DH static inline void
gkyl_chart_coords(enum gkyl_chart_kind chart, int ndim, const double *xn, double *x)
{
  x[0] = 0.0;
  x[1] = chart == GKYL_CHART_SPH || chart == GKYL_CHART_SPHEROIDAL ? 0.5 * M_PI : 0.0;
  x[2] = 0.0;
  for (int i = 0; i < ndim; ++i) {
    x[i] = xn[i];
  }
}

/**
 * Metric of a spacetime at a point, in the coordinates of a chart, with its first derivatives:
 * the metric of the spacetime at the Cartesian-like coordinates of the point (unit lapse, no
 * shift and the unit spatial metric in flat space), pulled back to the chart.
 *
 * @param chart_ctx Chart and spacetime.
 * @param t Time.
 * @param x Coordinates of the point in the chart (3 of them).
 * @param mp On output, the metric at the point.
 */
static inline void
gkyl_chart_metric_point(
  const struct gkyl_chart_metric_ctx *chart_ctx, double t, const double *x,
  struct gkyl_gr_metric_point *mp
)
{
  double x_cart[3], jac[3][3], jac_inv[3][3], hess[3][3][3];
  gkyl_chart_to_cart(chart_ctx->chart, chart_ctx->chart_param, x, x_cart, jac, jac_inv, hess);
  struct gkyl_gr_metric_point mp_cart = {.lapse = 1.0};
  mp_cart.metric[0][0] = mp_cart.metric[1][1] = mp_cart.metric[2][2] = 1.0;
  if (chart_ctx->spacetime) {
    gkyl_gr_spacetime_metric_point(
      chart_ctx->spacetime, t, x_cart[0], x_cart[1], x_cart[2], &mp_cart
    );
  }
  gkyl_chart_pullback_metric_point(jac, jac_inv, hess, &mp_cart, mp);
}

/**
 * Metric of a spacetime in the coordinates of a chart at a point, for updaters that take an
 * evalf_t. Sets the members of a struct gkyl_gr_metric_point in their order
 * (GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM values). The coordinates beyond the ndim of the
 * context are those of a symmetry of the solution (gkyl_chart_coords), and the derivatives of the
 * metric along them are dropped (gkyl_gr_metric_point_slab).
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the struct gkyl_gr_metric_point of the point.
 * @param ctx Pointer to a struct gkyl_chart_metric_ctx.
 */
static inline void
gkyl_chart_eval_metric_point(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_chart_metric_ctx *chart_ctx = (const struct gkyl_chart_metric_ctx *)ctx;
  double x[3];
  gkyl_chart_coords(chart_ctx->chart, chart_ctx->ndim, xn, x);
  struct gkyl_gr_metric_point mp;
  gkyl_chart_metric_point(chart_ctx, t, x, &mp);
  gkyl_gr_metric_point_slab(chart_ctx->ndim, &mp);
  const double *vals = (const double *)&mp;
  for (int k = 0; k < (int)(sizeof(mp) / sizeof(double)); ++k) {
    fout[k] = vals[k];
  }
}

/**
 * Size of the dependence of the metric of a spacetime in a chart on the coordinates a grid does
 * not carry, at a point: the largest derivative of the lapse, of the shift and of the spatial
 * metric along the coordinates beyond the ndim of the context, each in orthonormal measure (the
 * shift times the scale factor of its component, the metric over those of its two components).
 * Zero when those coordinates are coordinates of a symmetry of the spacetime, which
 * gkyl_chart_eval_metric_point assumes when it drops these derivatives.
 *
 * @param chart_ctx Chart, spacetime and number of coordinates in xn.
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @return Largest derivative along the coordinates the grid does not carry.
 */
static inline double
gkyl_chart_symmetry_error(const struct gkyl_chart_metric_ctx *chart_ctx, double t, const double *xn)
{
  double x[3];
  gkyl_chart_coords(chart_ctx->chart, chart_ctx->ndim, xn, x);
  struct gkyl_gr_metric_point mp;
  gkyl_chart_metric_point(chart_ctx, t, x, &mp);
  double scale[3], err = 0.0;
  for (int i = 0; i < 3; ++i) {
    scale[i] = sqrt(mp.metric[i][i]);
  }
  for (int k = chart_ctx->ndim; k < 3; ++k) {
    err = fmax(err, fabs(mp.dlapse[k]));
    for (int i = 0; i < 3; ++i) {
      err = fmax(err, fabs(mp.dshift[k][i]) * scale[i]);
      for (int j = 0; j < 3; ++j) {
        double norm = scale[i] * scale[j];
        err = fmax(err, norm > 0.0 ? fabs(mp.dmetric[k][i][j]) / norm : 0.0);
      }
    }
  }
  return err;
}

/**
 * Lapse of a spacetime in a chart at a point, for updaters that take an evalf_t. Sets 1 value.
 * In this function and in the five below the coordinates beyond the ndim of the context are those
 * of a symmetry of the solution (gkyl_chart_coords).
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the lapse.
 * @param ctx Pointer to a struct gkyl_chart_metric_ctx.
 */
void gkyl_chart_eval_lapse(double t, const double *xn, double *fout, void *ctx);

/**
 * Shift of a spacetime in a chart at a point (contravariant components). Sets 3 values.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the shift.
 * @param ctx Pointer to a struct gkyl_chart_metric_ctx.
 */
void gkyl_chart_eval_shift(double t, const double *xn, double *fout, void *ctx);

/**
 * Spatial metric of a spacetime in a chart at a point. Sets 6 values: the components 11, 12, 13,
 * 22, 23, 33.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the metric.
 * @param ctx Pointer to a struct gkyl_chart_metric_ctx.
 */
void gkyl_chart_eval_metric(double t, const double *xn, double *fout, void *ctx);

/**
 * Inverse spatial metric of a spacetime in a chart at a point. Sets 6 values: the components 11,
 * 12, 13, 22, 23, 33.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the inverse metric.
 * @param ctx Pointer to a struct gkyl_chart_metric_ctx.
 */
void gkyl_chart_eval_metric_inv(double t, const double *xn, double *fout, void *ctx);

/**
 * Square root of the determinant of the spatial metric of a spacetime in a chart at a point.
 * Sets 1 value.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the square root of the determinant.
 * @param ctx Pointer to a struct gkyl_chart_metric_ctx.
 */
void gkyl_chart_eval_sqrt_det(double t, const double *xn, double *fout, void *ctx);

/**
 * Divergence factor of the inverse metric of a spacetime in a chart at a point,
 * d_j(sqrt(gamma) gamma^ij)/sqrt(gamma), from the derivatives of the metric. Sets 3 values.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the factor.
 * @param ctx Pointer to a struct gkyl_chart_metric_ctx.
 */
void gkyl_chart_eval_div_metric_inv(double t, const double *xn, double *fout, void *ctx);

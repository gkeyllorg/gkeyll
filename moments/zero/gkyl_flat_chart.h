#pragma once

#include <math.h>

#include <gkyl_gr_metric_point.h>
#include <gkyl_util.h>

// Charts of flat space: the coordinates and the spatial metric gamma_ij of each.
enum gkyl_flat_chart {
  GKYL_FLAT_CHART_CART = 0, // Cartesian (x, y, z): the identity.
  GKYL_FLAT_CHART_CYL, // Cylindrical (r, z, phi): diag(1, 1, r^2).
  GKYL_FLAT_CHART_SPH // Spherical (r, theta, phi): diag(1, r^2, r^2 sin^2(theta)).
};

// Context of gkyl_flat_chart_eval_metric_point: the chart and the number of coordinates the
// caller passes.
struct gkyl_flat_chart_ctx {
  enum gkyl_flat_chart chart; // Chart.
  int ndim; // Number of coordinates in xn.
};

/**
 * Metric of a chart of flat space at a point, with its first derivatives: unit lapse, no shift,
 * and the spatial metric of the chart.
 *
 * @param chart Chart.
 * @param x Coordinates of the point in the chart (3 of them).
 * @param mp On output, the metric at the point.
 */
GKYL_CU_DH static inline void
gkyl_flat_chart_metric_point(
  enum gkyl_flat_chart chart, const double *x, struct gkyl_gr_metric_point *mp
)
{
  *mp = (struct gkyl_gr_metric_point){.lapse = 1.0};
  mp->metric[0][0] = mp->metric[1][1] = mp->metric[2][2] = 1.0;
  switch (chart) {
    case GKYL_FLAT_CHART_CART:
      break;

    case GKYL_FLAT_CHART_CYL:
      mp->metric[2][2] = x[0] * x[0];
      mp->dmetric[0][2][2] = 2.0 * x[0];
      break;

    case GKYL_FLAT_CHART_SPH: {
      double r = x[0], sin_th = sin(x[1]), cos_th = cos(x[1]);
      mp->metric[1][1] = r * r;
      mp->metric[2][2] = r * r * sin_th * sin_th;
      mp->dmetric[0][1][1] = 2.0 * r;
      mp->dmetric[0][2][2] = 2.0 * r * sin_th * sin_th;
      mp->dmetric[1][2][2] = 2.0 * r * r * sin_th * cos_th;
      break;
    }
  }
}

/**
 * Metric of a chart of flat space at a point, for updaters that take an evalf_t. Sets the members
 * of a struct gkyl_gr_metric_point in their order (GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM
 * values). The coordinates beyond the ndim of the context are those of a symmetry of the solution:
 * 0, and theta = pi/2 in the spherical chart, and the derivatives of the metric along them are
 * dropped (gkyl_gr_metric_point_slab).
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the struct gkyl_gr_metric_point of the point.
 * @param ctx Pointer to a struct gkyl_flat_chart_ctx.
 */
static inline void
gkyl_flat_chart_eval_metric_point(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_flat_chart_ctx *chart_ctx = (const struct gkyl_flat_chart_ctx *)ctx;
  double x[3] = {0.0, chart_ctx->chart == GKYL_FLAT_CHART_SPH ? 0.5 * M_PI : 0.0, 0.0};
  for (int i = 0; i < chart_ctx->ndim; ++i) {
    x[i] = xn[i];
  }
  struct gkyl_gr_metric_point mp;
  gkyl_flat_chart_metric_point(chart_ctx->chart, x, &mp);
  gkyl_gr_metric_point_slab(chart_ctx->ndim, &mp);
  const double *vals = (const double *)&mp;
  for (int k = 0; k < (int)(sizeof(mp) / sizeof(double)); ++k) {
    fout[k] = vals[k];
  }
}

#pragma once

#include <gkyl_evalf_def.h>
#include <gkyl_gr_spacetime.h>

// Context of the functions below: the spacetime and the number of coordinates the caller passes
// (the remaining coordinates of the spacetime are set to zero).
struct gkyl_gr_spacetime_eval_ctx {
  const struct gkyl_gr_spacetime *spacetime; // Spacetime object.
  int ndim; // Number of coordinates in xn.
};

/**
 * Lapse of a spacetime at a point, for updaters that take an evalf_t. Sets 1 value.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the lapse.
 * @param ctx Pointer to a struct gkyl_gr_spacetime_eval_ctx.
 */
void gkyl_gr_spacetime_eval_lapse(double t, const double *xn, double *fout, void *ctx);

/**
 * Shift of a spacetime at a point. Sets 3 values, beta^x, beta^y, beta^z.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the shift.
 * @param ctx Pointer to a struct gkyl_gr_spacetime_eval_ctx.
 */
void gkyl_gr_spacetime_eval_shift(double t, const double *xn, double *fout, void *ctx);

/**
 * Spatial metric of a spacetime at a point. Sets 6 values, the upper triangle
 * xx, xy, xz, yy, yz, zz of gamma_ij.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the metric.
 * @param ctx Pointer to a struct gkyl_gr_spacetime_eval_ctx.
 */
void gkyl_gr_spacetime_eval_metric(double t, const double *xn, double *fout, void *ctx);

/**
 * Inverse spatial metric of a spacetime at a point. Sets 6 values, the upper triangle
 * xx, xy, xz, yy, yz, zz of gamma^ij.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the inverse metric.
 * @param ctx Pointer to a struct gkyl_gr_spacetime_eval_ctx.
 */
void gkyl_gr_spacetime_eval_metric_inv(double t, const double *xn, double *fout, void *ctx);

/**
 * Square root of the determinant of the spatial metric of a spacetime at a point. Sets 1 value.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, sqrt(det gamma_ij).
 * @param ctx Pointer to a struct gkyl_gr_spacetime_eval_ctx.
 */
void gkyl_gr_spacetime_eval_sqrt_det(double t, const double *xn, double *fout, void *ctx);

/**
 * Divergence factor of the inverse metric of a spacetime at a point,
 * d_j(sqrt(gamma) gamma^ij)/sqrt(gamma), from the derivatives of the metric, summed over the ndim
 * coordinates j of the context (the derivatives of the metric along the others are dropped,
 * gkyl_gr_metric_point_slab). Sets 3 values.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the factor.
 * @param ctx Pointer to a struct gkyl_gr_spacetime_eval_ctx.
 */
void gkyl_gr_spacetime_eval_div_metric_inv(double t, const double *xn, double *fout, void *ctx);

// Number of values gkyl_gr_spacetime_eval_metric_point sets.
#define GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM \
  ((int)(sizeof(struct gkyl_gr_metric_point) / sizeof(double)))

/**
 * Lapse, shift and spatial metric of a spacetime at a point with their first spatial
 * derivatives. Sets GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM values, the members of a
 * struct gkyl_gr_metric_point in their order.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the struct gkyl_gr_metric_point of the point.
 * @param ctx Pointer to a struct gkyl_gr_spacetime_eval_ctx.
 */
void gkyl_gr_spacetime_eval_metric_point(double t, const double *xn, double *fout, void *ctx);

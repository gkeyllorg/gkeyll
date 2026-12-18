#include <gkyl_cocos.h>
#include <gkyl_gen_miller_eqdsk_priv.h>
#include <gkyl_alloc.h>
#include <gkyl_math.h>
#include <gkyl_util.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { MILLER_MAX_NODES = 262145, MILLER_CONTOUR_NODES = 4097, MILLER_ARC_MODES = 1024 };

// Finite-difference offset for radial derivatives of the shaping profiles, relative to r.
static const double gen_miller_diff_frac = 1e-5;

struct gkyl_gen_miller_eqdsk {
  struct gkyl_gen_miller_eqdsk_inp inp;
  struct gkyl_gen_miller_eqdsk_info info;
  double fpol, s_guard;
  double *s, *g, *slope, *flux, *mid, *new_s, *new_g, *new_mid;
  double *psi_rz, *qpsi, *guard;
  bool sampled;
};

/**
 * Construct a quiet NaN from its IEEE binary64 bit representation.
 *
 * @return Quiet NaN used to signal an invalid evaluation.
 */
static double
gen_miller_nan(void)
{
  uint64_t bits = UINT64_C(0x7ff8000000000000);
  double value;
  memcpy(&value, &bits, sizeof value);
  return value;
}

/**
 * Report a Miller generation failure to stderr.
 *
 * @param message Null-terminated diagnostic message.
 * @return False, for use directly in a failure return statement.
 */
static bool
gen_miller_error(const char *message)
{
  fprintf(stderr, "Miller GEQDSK: %s\n", message);
  return false;
}

/**
 * Evaluate one shaping callback at a minor radius.
 *
 * @param func Shaping callback, or NULL to select the default.
 * @param ctx Callback context.
 * @param radius Miller minor radius [m].
 * @param value Default value, returned when func is NULL.
 * @return Profile value at the radius.
 */
static double
gen_miller_profile(
  void (*func)(double t, const double *xc, double *GKYL_RESTRICT out, void *ctx), void *ctx,
  double radius, double value
)
{
  if (func) {
    double xc[1] = {radius};
    func(0, xc, &value, ctx);
  }
  return value;
}

/**
 * Evaluate the shaping profiles, without their derivatives, at a minor radius.
 *
 * @param inp Miller geometry input.
 * @param radius Miller minor radius [m].
 * @param shape Output shaping parameters; derivatives are set to zero.
 * @return True on success, false for nonfinite values, kappa<=0, or |delta|>=1.
 */
static bool
gen_miller_shape_values(
  const struct gkyl_gen_miller_eqdsk_inp *inp, double radius, struct gen_miller_shape *shape
)
{
  *shape = (struct gen_miller_shape){
    .kappa = gen_miller_profile(inp->kappa, inp->kappa_ctx, radius, 1),
    .delta = gen_miller_profile(inp->delta, inp->delta_ctx, radius, 0),
    .a_shift = gen_miller_profile(inp->a_shift, inp->a_shift_ctx, radius, 0),
  };
  if (!gkyl_is_dfinite(shape->kappa) || !gkyl_is_dfinite(shape->delta) ||
      !gkyl_is_dfinite(shape->a_shift) || shape->kappa <= 0 || fabs(shape->delta) >= 1) {
    return false;
  }
  shape->eta = asin(shape->delta);
  return true;
}

/**
 * Select the radii of the second-order difference stencil, as done for the
 * tangent vectors in calc_metric: central in the interior, one-sided at the
 * outer edge of the radial coverage.
 *
 * @param radius Miller minor radius where the derivative is needed [m].
 * @param r_max Largest radius where the profiles may be evaluated [m].
 * @param nodes Output radii of the two off-center stencil nodes [m].
 * @return Whether the stencil is one-sided.
 */
static bool
gen_miller_stencil(double radius, double r_max, double nodes[2])
{
  bool one_sided = radius * (1 + gen_miller_diff_frac) > r_max;
  nodes[0] = radius * (1 - gen_miller_diff_frac);
  nodes[1] = radius * (one_sided ? 1 - 2 * gen_miller_diff_frac : 1 + gen_miller_diff_frac);
  return one_sided;
}

/**
 * Evaluate r*df/dr from stencil values. Differences are formed first so that
 * constant profiles have exactly zero derivatives.
 *
 * @param one_sided Stencil type returned by gen_miller_stencil.
 * @param f0 Profile at the radius of interest.
 * @param f1 Profile at the first off-center node.
 * @param f2 Profile at the second off-center node.
 * @return r*df/dr.
 */
static double
gen_miller_rderiv(bool one_sided, double f0, double f1, double f2)
{
  return (one_sided ? 4 * (f0 - f1) - (f0 - f2) : f2 - f1) / (2 * gen_miller_diff_frac);
}

bool
gen_miller_shape_at_r(
  const struct gkyl_gen_miller_eqdsk_inp *inp, double radius, double r_max,
  struct gen_miller_shape *shape
)
{
  if (!inp || !shape || !gkyl_is_dfinite(radius) || radius < 0) {
    return false;
  }
  // Freeze the shape outside the coverage, allowing for round-off at its edge.
  bool frozen = radius > r_max * (1 + 4 * DBL_EPSILON);
  radius = fmin(radius, r_max);
  if (!gen_miller_shape_values(inp, radius, shape)) {
    return false;
  }
  if (frozen || radius == 0) {
    return true;
  }
  double nodes[2];
  bool one_sided = gen_miller_stencil(radius, r_max, nodes);
  struct gen_miller_shape near, far;
  if (!gen_miller_shape_values(inp, nodes[0], &near) ||
      !gen_miller_shape_values(inp, nodes[1], &far)) {
    return false;
  }
  shape->rdkappa = gen_miller_rderiv(one_sided, shape->kappa, near.kappa, far.kappa);
  shape->rdeta = gen_miller_rderiv(one_sided, shape->eta, near.eta, far.eta);
  shape->rda_shift = gen_miller_rderiv(one_sided, shape->a_shift, near.a_shift, far.a_shift);
  return true;
}

/**
 * Map Miller minor radius to outboard major radius on the increasing branch.
 * Only the shift profile is evaluated.
 *
 * @param inp Miller geometry input with a valid axis.
 * @param radius Nonnegative Miller minor radius [m].
 * @param r_max Largest radius where the shift profile may be evaluated [m].
 * @param derivative Optional output for dR_omp/dr.
 * @return Outboard major radius [m], or NaN for dR_omp/dr<=0 or nonfinite arithmetic.
 */
static double
gen_miller_R_omp_at_r(
  const struct gkyl_gen_miller_eqdsk_inp *inp, double radius, double r_max, double *derivative
)
{
  double a_shift = gen_miller_profile(inp->a_shift, inp->a_shift_ctx, radius, 0), rda_shift = 0;
  if (inp->a_shift && radius > 0) {
    double nodes[2];
    bool one_sided = gen_miller_stencil(radius, r_max, nodes);
    rda_shift = gen_miller_rderiv(
      one_sided, a_shift, gen_miller_profile(inp->a_shift, inp->a_shift_ctx, nodes[0], 0),
      gen_miller_profile(inp->a_shift, inp->a_shift_ctx, nodes[1], 0)
    );
  }
  double dR_omp = 1 - (a_shift + 0.5 * rda_shift) * radius / inp->Rmajor_axis;
  double R_omp = inp->Rmajor_axis - a_shift * radius * radius / (2 * inp->Rmajor_axis) + radius;
  if (!gkyl_is_dfinite(dR_omp) || dR_omp <= 0 || !gkyl_is_dfinite(R_omp) || R_omp <= 0) {
    return gen_miller_nan();
  }
  if (derivative) {
    *derivative = dR_omp;
  }
  return R_omp;
}

// Locate a target with respect to the surface of a given minor radius: negative
// if the target is outside, positive if it is on or inside, 0 for an invalid or folded surface.
typedef int (*gen_miller_side_t)(double radius, const void *ctx);

/**
 * Find the minor radius of the surface through a target by bracketed bisection.
 * Without an upper bracket, march outwards and stop at the first surface that
 * contains the target; approach folds or undefined profiles by halving the step.
 *
 * @param side Function locating the target with respect to a surface.
 * @param ctx Context of the side function.
 * @param lower Radius of a surface that does not contain the target [m].
 * @param upper Radius of a surface that contains the target [m], or lower if unknown.
 * @param step Initial marching step [m].
 * @return Miller minor radius [m], or NaN if the target cannot be bracketed.
 */
static double
gen_miller_find_r(gen_miller_side_t side, const void *ctx, double lower, double upper, double step)
{
  for (int iter = 0; upper <= lower; ++iter) {
    double trial = lower + step;
    if (iter == 2048 || trial <= lower) {
      return gen_miller_nan();
    }
    int where = side(trial, ctx);
    if (where > 0) {
      upper = trial;
    } else if (where < 0) {
      lower = trial;
    } else {
      step *= 0.5;
    }
    if (iter % 32 == 31) {
      step *= 1.5;
    }
  }

  for (int iter = 0; iter < 100; ++iter) {
    double middle = 0.5 * (lower + upper);
    if (middle <= lower || middle >= upper) {
      break;
    }
    int where = side(middle, ctx);
    if (where == 0) {
      return gen_miller_nan();
    }
    if (where < 0) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  return 0.5 * (lower + upper);
}

struct gen_miller_point_ctx {
  const struct gkyl_gen_miller_eqdsk_inp *inp;
  double r_max, Rmajor, Zvert;
};

/**
 * Locate an outboard-midplane point with respect to a surface.
 *
 * @param radius Miller minor radius of the surface [m].
 * @param ctx Point and geometry (struct gen_miller_point_ctx).
 * @return Side of the surface, see gen_miller_side_t.
 */
static int
gen_miller_omp_side(double radius, const void *ctx)
{
  const struct gen_miller_point_ctx *point = ctx;
  double R_omp = gen_miller_R_omp_at_r(point->inp, radius, point->r_max, NULL);
  return !gkyl_is_dfinite(R_omp) ? 0 : R_omp < point->Rmajor ? -1 : 1;
}

double
gkyl_gen_miller_eqdsk_R_omp_at_rminor(const struct gkyl_gen_miller_eqdsk_inp *inp, double rminor)
{
  if (!inp || !gkyl_is_dfinite(rminor) || rminor < 0 || !gkyl_is_dfinite(inp->Rmajor_axis) ||
      inp->Rmajor_axis <= 0) {
    return gen_miller_nan();
  }
  return gen_miller_R_omp_at_r(inp, rminor, rminor, NULL);
}

double
gkyl_gen_miller_eqdsk_rminor_at_R_omp(const struct gkyl_gen_miller_eqdsk_inp *inp, double R_omp)
{
  if (!inp || !gkyl_is_dfinite(R_omp) || !gkyl_is_dfinite(inp->Rmajor_axis) ||
      inp->Rmajor_axis <= 0 || R_omp < inp->Rmajor_axis) {
    return gen_miller_nan();
  }
  double offset = R_omp - inp->Rmajor_axis;
  if (offset == 0) {
    return 0;
  }
  struct gen_miller_point_ctx point = {inp, DBL_MAX, R_omp, inp->Zvert_axis};
  double rminor = gen_miller_find_r(gen_miller_omp_side, &point, 0, 0, offset / 32);
  if (!gkyl_is_dfinite(rminor)) {
    return gen_miller_nan();
  }
  // Within sqrt(epsilon) of the turning point the root is not resolved in double precision.
  double derivative;
  double mapped_R = gen_miller_R_omp_at_r(inp, rminor, rminor, &derivative);
  if (!gkyl_is_dfinite(mapped_R) || fabs(mapped_R - R_omp) > 1e-12 * inp->Rmajor_axis ||
      derivative <= sqrt(64 * DBL_EPSILON)) {
    return gen_miller_nan();
  }
  return rminor;
}

/**
 * Evaluate the Miller surface map for a resolved shape.
 *
 * @param inp Miller geometry input.
 * @param shape Shaping parameters at the minor radius.
 * @param radius Miller minor radius [m].
 * @param theta Miller poloidal angle [rad].
 * @param rz Output cylindrical R,Z [m].
 */
static void
gen_miller_RZ_map(
  const struct gkyl_gen_miller_eqdsk_inp *inp, const struct gen_miller_shape *shape, double radius,
  double theta, double rz[2]
)
{
  rz[0] = inp->Rmajor_axis - shape->a_shift * radius * radius / (2 * inp->Rmajor_axis) +
          radius * cos(theta + shape->eta * sin(theta));
  rz[1] = inp->Zvert_axis + shape->kappa * radius * sin(theta);
}

void
gkyl_gen_miller_eqdsk_RZ_at_rtheta(
  const gkyl_gen_miller_eqdsk *up, double radius, double theta, double rz[2]
)
{
  struct gen_miller_shape shape;
  if (!gen_miller_shape_at_r(&up->inp, radius, up->info.rminor_guard, &shape)) {
    rz[0] = rz[1] = gen_miller_nan();
    return;
  }
  gen_miller_RZ_map(&up->inp, &shape, radius, theta, rz);
}

/**
 * Evaluate (R_r*Z_theta - R_theta*Z_r)/r, including its finite axis limit and
 * the radial variation of the shape.
 *
 * @param inp Miller geometry input.
 * @param shape Shaping parameters and derivatives at the minor radius.
 * @param radius Miller minor radius in meters.
 * @param theta Poloidal angle in radians.
 * @return Dimensionless R-Z map determinant divided by minor radius.
 */
static double
gen_miller_RZdet_over_r(
  const struct gkyl_gen_miller_eqdsk_inp *inp, const struct gen_miller_shape *shape, double radius,
  double theta
)
{
  double sint = sin(theta), cost = cos(theta), angle = theta + shape->eta * sint;
  double sina = sin(angle);
  double R_r = cos(angle) - (shape->a_shift + 0.5 * shape->rda_shift) * radius / inp->Rmajor_axis -
               shape->rdeta * sint * sina;
  return shape->kappa * R_r * cost +
         (shape->kappa + shape->rdkappa) * (1 + shape->eta * cost) * sina * sint;
}

/**
 * Express a point in the auxiliary coordinates u=r*cos(theta), v=r*sin(theta)
 * of the surface with minor radius r. The point lies on that surface if hypot(u,v)=r,
 * and inside it if hypot(u,v)<r.
 *
 * @param inp Miller geometry input.
 * @param shape Shaping parameters at the minor radius.
 * @param radius Miller minor radius of the surface [m], positive.
 * @param Rmajor Cylindrical major radius of the point [m].
 * @param Zvert Vertical coordinate of the point [m].
 * @param uv Output coordinates u,v [m]; u is not set if |v|>radius.
 * @return False if |v|>radius, where the surface does not reach the point's height.
 */
static bool
gen_miller_uv_at_RZ(
  const struct gkyl_gen_miller_eqdsk_inp *inp, const struct gen_miller_shape *shape, double radius,
  double Rmajor, double Zvert, double uv[2]
)
{
  uv[1] = (Zvert - inp->Zvert_axis) / shape->kappa;
  if (fabs(uv[1]) > radius) {
    return false;
  }
  // R = R_center + r*cos(theta+beta), with beta = eta*sin(theta) = eta*v/r and |beta|<pi/2.
  double beta = shape->eta * uv[1] / radius;
  double R_center = inp->Rmajor_axis - shape->a_shift * radius * radius / (2 * inp->Rmajor_axis);
  uv[0] = (Rmajor - R_center + uv[1] * sin(beta)) / cos(beta);
  return true;
}

/**
 * Locate a point of the poloidal plane with respect to a surface.
 *
 * @param radius Miller minor radius of the surface [m].
 * @param ctx Point and geometry (struct gen_miller_point_ctx).
 * @return Side of the surface, see gen_miller_side_t.
 */
static int
gen_miller_RZ_side(double radius, const void *ctx)
{
  const struct gen_miller_point_ctx *point = ctx;
  struct gen_miller_shape shape;
  if (!gen_miller_shape_at_r(point->inp, radius, point->r_max, &shape)) {
    return 0;
  }
  // The surface must move outwards at both midplanes.
  double shift_rate = (shape.a_shift + 0.5 * shape.rda_shift) * radius / point->inp->Rmajor_axis;
  if (!gkyl_is_dfinite(shift_rate) || fabs(shift_rate) >= 1) {
    return 0;
  }
  double uv[2];
  if (!gen_miller_uv_at_RZ(point->inp, &shape, radius, point->Rmajor, point->Zvert, uv)) {
    return -1;
  }
  return hypot(uv[0], uv[1]) > radius ? -1 : 1;
}

bool
gen_miller_rtheta_at_RZ(
  const struct gkyl_gen_miller_eqdsk_inp *inp, double r_max, double Rmajor, double Zvert,
  double rtheta[2]
)
{
  double scale = hypot(Rmajor - inp->Rmajor_axis, Zvert - inp->Zvert_axis);
  if (!gkyl_is_dfinite(scale)) {
    return false;
  }
  rtheta[0] = rtheta[1] = 0;
  if (scale == 0) {
    return true;
  }

  struct gen_miller_point_ctx point = {inp, r_max, Rmajor, Zvert};
  double lower = 0, upper = 0;
  if (r_max < DBL_MAX) {
    int where = gen_miller_RZ_side(r_max, &point);
    if (where == 0) {
      return false;
    }
    upper = r_max;
    lower = where > 0 ? 0 : r_max;
  }
  double radius = gen_miller_find_r(gen_miller_RZ_side, &point, lower, upper, scale / 32);
  struct gen_miller_shape shape;
  if (!gkyl_is_dfinite(radius) || radius <= 0 ||
      !gen_miller_shape_at_r(inp, radius, r_max, &shape)) {
    return false;
  }

  // Bisection can stop one round-off below the surface tip, where |v|=r.
  double uv[2];
  if (!gen_miller_uv_at_RZ(inp, &shape, radius * (1 + 4 * DBL_EPSILON), Rmajor, Zvert, uv)) {
    return false;
  }
  double theta = atan2(uv[1], uv[0]), rz[2];
  gen_miller_RZ_map(inp, &shape, radius, theta, rz);
  double residual = hypot(rz[0] - Rmajor, rz[1] - Zvert);
  if (!gkyl_is_dfinite(residual) || residual > 1e-12 * inp->Rmajor_axis ||
      gen_miller_RZdet_over_r(inp, &shape, radius, theta) <= 0) {
    return false;
  }
  rtheta[0] = radius;
  rtheta[1] = theta;
  return true;
}

/**
 * Evaluate the user safety-factor callback at the outboard major radius of a surface.
 *
 * @param up Generator containing the callback and its context.
 * @param radius Miller minor radius in meters.
 * @return Callback value of q; validity checks are performed by the caller.
 */
static double
gen_miller_q_at_r(const gkyl_gen_miller_eqdsk *up, double radius)
{
  double R_omp = gen_miller_R_omp_at_r(&up->inp, radius, up->info.rminor_guard, NULL);
  return gkyl_is_dfinite(R_omp) ? up->inp.qsafety(R_omp, up->inp.qsafety_ctx) : gen_miller_nan();
}

/**
 * Compute dpsi/ds by refining periodic trapezoidal quadrature in poloidal angle.
 * The smooth angular integrand permits spectral convergence; successive integrals
 * are compared against an explicit tolerance.
 *
 * @param up Generator containing the geometry, q profile, and quadrature tolerance.
 * @param s Squared Miller minor radius in square meters.
 * @return dpsi/ds [Wb/(rad m^2)], or NaN for invalid q, geometry, or failed convergence.
 */
static double
gen_miller_dpsids_at_s(const gkyl_gen_miller_eqdsk *up, double s)
{
  double radius = sqrt(s), q = gen_miller_q_at_r(up, radius), previous = 0;
  struct gen_miller_shape shape;
  if (!gkyl_is_dfinite(q) || q <= 0 ||
      !gen_miller_shape_at_r(&up->inp, radius, up->info.rminor_guard, &shape)) {
    return gen_miller_nan();
  }

  for (int count = 32; count <= 16384; count *= 2) {
    double sum = 0;
    for (int j = 0; j < count; ++j) {
      double theta = 2 * M_PI * j / count, rz[2];
      gen_miller_RZ_map(&up->inp, &shape, radius, theta, rz);
      double det = gen_miller_RZdet_over_r(&up->inp, &shape, radius, theta);
      if (rz[0] <= 0 || det <= 0) {
        return gen_miller_nan();
      }
      sum += up->inp.Rmajor_axis * det / rz[0];
    }
    double integral = sum * 2 * M_PI / count;
    if (count > 32 && fabs(integral - previous) <= up->inp.rtol * 0.05 * fmax(1, fabs(integral))) {
      return fabs(up->fpol) * integral / (4 * M_PI * up->inp.Rmajor_axis * q);
    }
    previous = integral;
  }

  return gen_miller_nan();
}

/**
 * Limit a one-sided PCHIP endpoint derivative to preserve the local profile shape.
 *
 * @param h0 Width of the interval adjacent to the endpoint.
 * @param h1 Width of the next interval toward the interior.
 * @param m0 Secant slope on the endpoint interval.
 * @param m1 Secant slope on the next interval.
 * @return Limited derivative at the endpoint.
 */
static double
gen_miller_endpoint_slope(double h0, double h1, double m0, double m1)
{
  double result = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
  if (result * m0 <= 0) {
    return 0;
  }

  if (m0 * m1 <= 0 && fabs(result) > fabs(3 * m0)) {
    return 3 * m0;
  }

  return result;
}

/**
 * Compute shape-preserving PCHIP derivatives for the current dpsi/ds table.
 *
 * @param up Generator with populated s and g arrays; its slope array is updated.
 */
static void
gen_miller_slopes(gkyl_gen_miller_eqdsk *up)
{
  int count = up->info.num_nodes_radial;
  for (int j = 1; j < count - 1; ++j) {
    double h0 = up->s[j] - up->s[j - 1], h1 = up->s[j + 1] - up->s[j];
    double m0 = (up->g[j] - up->g[j - 1]) / h0, m1 = (up->g[j + 1] - up->g[j]) / h1;
    double w0 = 2 * h1 + h0, w1 = h1 + 2 * h0;
    up->slope[j] = m0 * m1 <= 0 ? 0 : (w0 + w1) / (w0 / m0 + w1 / m1);
  }

  double h0 = up->s[1] - up->s[0], h1 = up->s[2] - up->s[1];
  up->slope[0] =
    gen_miller_endpoint_slope(h0, h1, (up->g[1] - up->g[0]) / h0, (up->g[2] - up->g[1]) / h1);
  h0 = up->s[count - 1] - up->s[count - 2];
  h1 = up->s[count - 2] - up->s[count - 3];
  up->slope[count - 1] = gen_miller_endpoint_slope(
    h0, h1, (up->g[count - 1] - up->g[count - 2]) / h0, (up->g[count - 2] - up->g[count - 3]) / h1
  );
}

/**
 * Evaluate the cubic Hermite interpolant of dpsi/ds at an interval midpoint.
 *
 * @param up Generator with a radial table and PCHIP slopes.
 * @param index Index of the interval between s[index] and s[index+1].
 * @return Interpolated dpsi/ds at the midpoint.
 */
static double
gen_miller_midpoint(const gkyl_gen_miller_eqdsk *up, int index)
{
  return 0.5 * (up->g[index] + up->g[index + 1]) +
         (up->s[index + 1] - up->s[index]) * (up->slope[index] - up->slope[index + 1]) / 8;
}

/**
 * Integrate the cubic Hermite interpolant of dpsi/ds over part of one interval.
 *
 * @param up Generator with a radial table and PCHIP slopes.
 * @param index Index of the interval to integrate.
 * @param x Offset in s from the interval start, between zero and the interval width.
 * @return Flux increment from s[index] to s[index]+x [Wb/rad].
 */
static double
gen_miller_integral(const gkyl_gen_miller_eqdsk *up, int index, double x)
{
  double h = up->s[index + 1] - up->s[index], t = x / h;
  double left = up->g[index], right = up->g[index + 1];
  double dl = up->slope[index] * h, dr = up->slope[index + 1] * h;
  double a2 = 3 * (right - left) - 2 * dl - dr, a3 = 2 * (left - right) + dl + dr;
  return h * t * (left + t * (dl / 2 + t * (a2 / 3 + t * a3 / 4)));
}

/**
 * Adaptively refine the radial dpsi/ds table using midpoint quadrature checks,
 * then integrate its PCHIP representation to obtain flux from the axis.
 *
 * @param up Generator with preallocated table storage; tables and radial metadata are updated.
 * @return True on convergence, false for invalid quadrature or exhausted refinement limits.
 */
static bool
gen_miller_build_table(gkyl_gen_miller_eqdsk *up)
{
  up->info.num_nodes_radial = 65;

  for (int j = 0; j < 65; ++j) {
    up->s[j] = up->s_guard * pow(j / 64.0, 4);
    up->g[j] = gen_miller_dpsids_at_s(up, up->s[j]);
    up->mid[j] = -1;
    if (!gkyl_is_dfinite(up->g[j]) || up->g[j] <= 0) {
      return false;
    }
  }

  for (int pass = 0; pass < 120; ++pass) {
    gen_miller_slopes(up);
    int count = up->info.num_nodes_radial, next = 0;
    double gmax = 0, error = 0;
    for (int j = 0; j < count; ++j) {
      gmax = fmax(gmax, up->g[j]);
    }

    for (int j = 0; j < count - 1; ++j) {
      double middle = 0.5 * (up->s[j] + up->s[j + 1]);
      if (up->mid[j] <= 0) {
        up->mid[j] = gen_miller_dpsids_at_s(up, middle);
      }
      if (!gkyl_is_dfinite(up->mid[j]) || up->mid[j] <= 0) {
        return false;
      }
      double relative =
        fabs(gen_miller_midpoint(up, j) - up->mid[j]) / fmax(up->mid[j], gmax * 1e-8);
      error = fmax(error, relative);
      if (next + 3 >= MILLER_MAX_NODES) {
        return false;
      }
      up->new_s[next] = up->s[j];
      up->new_g[next] = up->g[j];
      up->new_mid[next++] = relative > up->inp.rtol ? -1 : up->mid[j];
      if (relative > up->inp.rtol) {
        up->new_s[next] = middle;
        up->new_g[next] = up->mid[j];
        up->new_mid[next++] = -1;
      }
    }

    if (next == count - 1) {
      up->info.radial_error = error;
      up->flux[0] = 0;
      for (int j = 0; j < count - 1; ++j) {
        up->flux[j + 1] = up->flux[j] + gen_miller_integral(up, j, up->s[j + 1] - up->s[j]);
      }
      up->info.psi_guard = up->flux[count - 1];
      return true;
    }

    up->new_s[next] = up->s[count - 1];
    up->new_g[next] = up->g[count - 1];
    up->new_mid[next++] = -1;
    memcpy(up->s, up->new_s, next * sizeof(double));
    memcpy(up->g, up->new_g, next * sizeof(double));
    memcpy(up->mid, up->new_mid, next * sizeof(double));
    up->info.num_nodes_radial = next;
  }
  return false;
}

/**
 * Evaluate integrated radial flux, with continuation linear in s beyond the guard.
 *
 * @param up Generator with a completed radial flux table.
 * @param s Nonnegative squared Miller minor radius in square meters.
 * @return Poloidal flux divided by 2*pi [Wb/rad].
 */
static double
gen_miller_psi_at_s(const gkyl_gen_miller_eqdsk *up, double s)
{
  int lo = 0, hi = up->info.num_nodes_radial - 1;
  if (s >= up->s_guard) {
    return up->info.psi_guard + up->g[hi] * (s - up->s_guard);
  }

  while (hi - lo > 1) {
    int middle = (lo + hi) / 2;
    if (up->s[middle] <= s) {
      lo = middle;
    } else {
      hi = middle;
    }
  }

  return up->flux[lo] + gen_miller_integral(up, lo, s - up->s[lo]);
}

double
gkyl_gen_miller_eqdsk_psi_at_r(const gkyl_gen_miller_eqdsk *up, double radius)
{
  if (!gkyl_is_dfinite(radius) || radius < 0 ||
      radius > up->info.rminor_guard * (1 + 4 * DBL_EPSILON)) {
    return gen_miller_nan();
  }
  return gen_miller_psi_at_s(up, radius * radius);
}

double
gkyl_gen_miller_eqdsk_psi_at_R_omp(const gkyl_gen_miller_eqdsk *up, double R_omp)
{
  return gkyl_gen_miller_eqdsk_psi_at_r(up, gkyl_gen_miller_eqdsk_rminor_at_R_omp(&up->inp, R_omp));
}

double
gkyl_gen_miller_eqdsk_r_at_psi(const gkyl_gen_miller_eqdsk *up, double psi)
{
  if (!gkyl_is_dfinite(psi) || psi < 0 || psi > up->info.psi_guard) {
    return gen_miller_nan();
  }

  if (psi == 0) {
    return 0;
  }

  double lo = 0, hi = up->s_guard;
  for (int iter = 0; iter < 52; ++iter) {
    double middle = (lo + hi) / 2;
    if (gen_miller_psi_at_s(up, middle) < psi) {
      lo = middle;
    } else {
      hi = middle;
    }
  }

  return sqrt((lo + hi) / 2);
}

double
gkyl_gen_miller_eqdsk_R_omp_at_psi(const gkyl_gen_miller_eqdsk *up, double psi)
{
  return gkyl_gen_miller_eqdsk_R_omp_at_rminor(&up->inp, gkyl_gen_miller_eqdsk_r_at_psi(up, psi));
}

bool
gkyl_gen_miller_eqdsk_set_binormal_extents(
  const gkyl_gen_miller_eqdsk *up, const double psi_bounds[2], const double y_bounds[2],
  struct gkyl_gen_miller_eqdsk_binormal_extent *out
)
{
  if (!up || !psi_bounds || !y_bounds || !out || !gkyl_is_dfinite(psi_bounds[0]) ||
      !gkyl_is_dfinite(psi_bounds[1]) || psi_bounds[0] >= psi_bounds[1] ||
      !gkyl_is_dfinite(y_bounds[0]) || !gkyl_is_dfinite(y_bounds[1]) ||
      y_bounds[0] >= y_bounds[1]) {
    return false;
  }

  double rlo = gkyl_gen_miller_eqdsk_r_at_psi(up, psi_bounds[0]);
  double rhi = gkyl_gen_miller_eqdsk_r_at_psi(up, psi_bounds[1]);
  double r0 = 0.5 * (rlo + rhi);

  double R0 = gkyl_gen_miller_eqdsk_R_omp_at_rminor(&up->inp, r0);

  double q0 = gkyl_is_dfinite(R0) ? up->inp.qsafety(R0, up->inp.qsafety_ctx) : gen_miller_nan();

  double Cy = r0 / q0;

  double requested_Ly = y_bounds[1] - y_bounds[0];
  double modes = round(2 * M_PI * Cy / requested_Ly);
  if (!gkyl_is_dfinite(r0) || r0 <= 0 || !gkyl_is_dfinite(q0) || q0 <= 0 ||
      !gkyl_is_dfinite(Cy) || Cy <= 0 || !gkyl_is_dfinite(requested_Ly) || requested_Ly <= 0 ||
      !gkyl_is_dfinite(modes) || modes < 1 || modes > INT_MAX) {
    return false;
  }
  int n_tor = (int)modes;

  double Ly = 2 * M_PI * Cy / n_tor;
  double center = 0.5 * y_bounds[0] + 0.5 * y_bounds[1];
  double lower = (center - 0.5 * Ly) / Cy, upper = (center + 0.5 * Ly) / Cy;
  if (!gkyl_is_dfinite(Ly) || !gkyl_is_dfinite(lower) || !gkyl_is_dfinite(upper) ||
      lower >= upper) {
    return false;
  }

  *out = (struct gkyl_gen_miller_eqdsk_binormal_extent){
    .r0 = r0,
    .q0 = q0,
    .Cy = Cy,
    .n_tor = n_tor,
    .Ly = Ly,
    .alpha_bounds = {lower, upper},
  };
  return true;
}

/**
 * Evaluate the poloidal arc-length integrand normalized by minor radius.
 *
 * @param shape Shaping parameters at the minor radius.
 * @param theta Miller poloidal angle [rad].
 * @return Dimensionless sqrt(R_theta^2 + Z_theta^2)/r, including its axis limit.
 */
static double
gen_miller_arc_speed(const struct gen_miller_shape *shape, double theta)
{
  double cost = cos(theta);
  double Rt = -(1 + shape->eta * cost) * sin(theta + shape->eta * sin(theta));
  return hypot(Rt, shape->kappa * cost);
}

/**
 * Expand the normalized poloidal arc length of a surface in a sine series,
 * theta_tok = theta + sum_n coef[n]*sin(n*theta). The arc-length integrand is smooth,
 * even, and periodic, so its cosine coefficients converge exponentially.
 *
 * @param shape Shaping parameters at the minor radius.
 * @param coef Output coefficients, of size MILLER_ARC_MODES; coef[0] is unused.
 * @return Number of entries set in coef, or 0 if the series is not resolved.
 */
static int
gen_miller_arc_series(const struct gen_miller_shape *shape, double *coef)
{
  double speed[MILLER_ARC_MODES + 1], cosine[2 * MILLER_ARC_MODES];
  for (int count = 32; count <= MILLER_ARC_MODES; count *= 2) {
    double mean = 0, tail = 0;
    for (int j = 0; j < 2 * count; ++j) {
      cosine[j] = cos(M_PI * j / count);
    }
    for (int j = 0; j <= count; ++j) {
      // Trapezoidal weights on [0,pi], normalized to a unit sum.
      speed[j] = gen_miller_arc_speed(shape, M_PI * j / count) / (j % count ? count : 2 * count);
      mean += speed[j];
    }
    for (int n = 1; n < count; ++n) {
      double sum = 0;
      for (int j = 0; j <= count; ++j) {
        sum += speed[j] * cosine[(n * j) % (2 * count)];
      }
      coef[n] = 2 * sum / (n * mean);
      if (4 * n >= 3 * count) {
        tail = fmax(tail, fabs(n * coef[n]));
      }
    }
    if (tail < 1e-13) {
      return count;
    }
  }
  return 0;
}

/**
 * Evaluate angle + sum_n sign^n*coef[n]*sin(n*angle) and its derivative.
 *
 * @param count Number of entries in coef.
 * @param coef Arc-length series coefficients.
 * @param sign 1 for angles measured from the outboard midplane, -1 from the inboard one.
 * @param angle Miller angle measured from the selected midplane [rad].
 * @param derivative Output derivative with respect to the angle.
 * @return Normalized arc length from the selected midplane [rad].
 */
static double
gen_miller_arc_eval(int count, const double *coef, int sign, double angle, double *derivative)
{
  double cosa = cos(angle), sin_prev = 0, sin_n = sin(angle), cos_prev = 1, cos_n = cosa;
  double value = angle, factor = 1;
  *derivative = 1;
  for (int n = 1; n < count; ++n) {
    factor *= sign;
    value += factor * coef[n] * sin_n;
    *derivative += factor * n * coef[n] * cos_n;
    double sin_next = 2 * cosa * sin_n - sin_prev, cos_next = 2 * cosa * cos_n - cos_prev;
    sin_prev = sin_n;
    sin_n = sin_next;
    cos_prev = cos_n;
    cos_n = cos_next;
  }
  return value;
}

double
gkyl_gen_miller_eqdsk_theta_tok_at_theta(
  const struct gkyl_gen_miller_eqdsk_inp *inp, double rminor, double thetaMiller
)
{
  struct gen_miller_shape shape;
  if (!gkyl_is_dfinite(thetaMiller) || fabs(thetaMiller) > M_PI ||
      !gen_miller_shape_at_r(inp, rminor, rminor, &shape)) {
    return gen_miller_nan();
  }
  if (thetaMiller == 0 || fabs(thetaMiller) == M_PI || (shape.kappa == 1 && shape.delta == 0)) {
    return thetaMiller;
  }

  double coef[MILLER_ARC_MODES], derivative;
  int count = gen_miller_arc_series(&shape, coef);
  if (count == 0) {
    return gen_miller_nan();
  }
  // Measure from the nearest midplane so tiny endpoint exclusions remain resolved.
  double angle = fabs(thetaMiller);
  double theta_tok = angle <= M_PI / 2 ?
                       gen_miller_arc_eval(count, coef, 1, angle, &derivative) :
                       M_PI - gen_miller_arc_eval(count, coef, -1, M_PI - angle, &derivative);
  return copysign(fmax(0, fmin(M_PI, theta_tok)), thetaMiller);
}

double
gkyl_gen_miller_eqdsk_theta_at_theta_tok(
  const gkyl_gen_miller_eqdsk *up, double rminor, double theta_tok
)
{
  struct gen_miller_shape shape;
  if (!gkyl_is_dfinite(theta_tok) || fabs(theta_tok) > M_PI || !gkyl_is_dfinite(rminor) ||
      rminor > up->info.rminor_guard * (1 + 4 * DBL_EPSILON) ||
      !gen_miller_shape_at_r(&up->inp, rminor, up->info.rminor_guard, &shape)) {
    return gen_miller_nan();
  }
  if (theta_tok == 0 || fabs(theta_tok) == M_PI) {
    return theta_tok;
  }

  double coef[MILLER_ARC_MODES];
  int count = gen_miller_arc_series(&shape, coef);
  if (count == 0) {
    return gen_miller_nan();
  }
  // Newton iteration on the increasing arc length, safeguarded by bisection.
  double target = fabs(theta_tok), theta = target, lower = 0, upper = M_PI;
  for (int iter = 0; iter < 100; ++iter) {
    double derivative;
    double residual = gen_miller_arc_eval(count, coef, 1, theta, &derivative) - target;
    if (residual > 0) {
      upper = theta;
    } else {
      lower = theta;
    }
    double next = theta - residual / derivative;
    if (!(next >= lower && next <= upper)) {
      next = 0.5 * (lower + upper);
    }
    bool converged = fabs(next - theta) <= 4 * DBL_EPSILON * M_PI;
    theta = next;
    if (converged) {
      break;
    }
  }
  return copysign(theta, theta_tok);
}

const struct gkyl_gen_miller_eqdsk_info *
gkyl_gen_miller_eqdsk_get_info(const gkyl_gen_miller_eqdsk *up)
{
  return &up->info;
}

void
gkyl_gen_miller_eqdsk_release(gkyl_gen_miller_eqdsk *up)
{
  if (!up) {
    return;
  }
  gkyl_free(up->s);
  gkyl_free(up->g);
  gkyl_free(up->slope);
  gkyl_free(up->flux);
  gkyl_free(up->mid);
  gkyl_free(up->new_s);
  gkyl_free(up->new_g);
  gkyl_free(up->new_mid);
  gkyl_free(up->psi_rz);
  gkyl_free(up->qpsi);
  gkyl_free(up->guard);
  gkyl_free(up);
}

gkyl_gen_miller_eqdsk *
gkyl_gen_miller_eqdsk_inew(const struct gkyl_gen_miller_eqdsk_inp *inp)
{
  if (!inp || !inp->qsafety) {
    gen_miller_error("Miller geometry requires a qsafety callback");
    return 0;
  }

  gkyl_gen_miller_eqdsk *up = gkyl_calloc(1, sizeof *up);

  up->inp = *inp;
  // Set default values for inputs if not given.
  if (up->inp.rtol == 0) {
    up->inp.rtol = 1e-10;
  }
  if (up->inp.guard_fraction == 0) {
    up->inp.guard_fraction = 0.05;
  }
  if (up->inp.num_nodes_Rmajor == 0) {
    up->inp.num_nodes_Rmajor = 257;
  }
  if (up->inp.num_nodes_Zvert == 0) {
    up->inp.num_nodes_Zvert = 257;
  }

  // Check inputs have finite and reasonable values.
  double params[] = {inp->Rmajor_axis, inp->Zvert_axis, inp->bmag_axis,
                     inp->Rmajor_LCFS, up->inp.rtol,    up->inp.guard_fraction};
  bool valid = true;
  for (int j = 0; j < sizeof params / sizeof params[0]; ++j) {
    valid = valid && gkyl_is_dfinite(params[j]);
  }
  if (!valid || inp->Rmajor_axis <= 0 || inp->bmag_axis == 0 ||
      inp->Rmajor_LCFS <= inp->Rmajor_axis || up->inp.rtol < 1e-13 || up->inp.rtol > 1e-3 ||
      up->inp.guard_fraction <= 0 || up->inp.num_nodes_Rmajor < 5 ||
      up->inp.num_nodes_Zvert < 5 || up->inp.num_nodes_Rmajor > 999 ||
      up->inp.num_nodes_Zvert > 999 || up->inp.num_nodes_Rmajor % 2 == 0 ||
      up->inp.num_nodes_Zvert % 2 == 0) {
    gen_miller_error("Invalid Miller parameters or odd R-Z node counts (5..999)");
    goto fail;
  }

  up->fpol = inp->Rmajor_axis * inp->bmag_axis;
  up->info.num_nodes_Rmajor = up->inp.num_nodes_Rmajor;
  up->info.num_nodes_Zvert = up->inp.num_nodes_Zvert;
  up->info.rminor_LCFS = gkyl_gen_miller_eqdsk_rminor_at_R_omp(&up->inp, inp->Rmajor_LCFS);

  if (!gkyl_is_dfinite(up->info.rminor_LCFS)) {
    gen_miller_error("LCFS exceeds the increasing midplane branch");
    goto fail;
  }
  up->info.rminor_required = up->info.rminor_LCFS;

  if (inp->has_Rmajor_omp_bounds) {
    double lower = gkyl_gen_miller_eqdsk_rminor_at_R_omp(&up->inp, inp->Rmajor_omp_bounds[0]);
    double upper = gkyl_gen_miller_eqdsk_rminor_at_R_omp(&up->inp, inp->Rmajor_omp_bounds[1]);
    if (!gkyl_is_dfinite(lower) || !gkyl_is_dfinite(upper) || lower >= upper) {
      gen_miller_error("Invalid outboard midplane coverage bounds");
      goto fail;
    }
    up->info.rminor_required = fmax(up->info.rminor_required, upper);
  }

  up->info.rminor_guard = up->info.rminor_required * (1 + up->inp.guard_fraction);
  up->s_guard = up->info.rminor_guard * up->info.rminor_guard;

  if (!gkyl_is_dfinite(up->s_guard) || up->info.rminor_guard <= 0) {
    gen_miller_error("LCFS or guard exceeds the increasing midplane branch");
    goto fail;
  }

  for (int ir = 0; ir <= 256; ++ir) {
    double radius = up->info.rminor_guard * ir / 256, q = gen_miller_q_at_r(up, radius);
    struct gen_miller_shape shape;
    if (!gen_miller_shape_at_r(&up->inp, radius, up->info.rminor_guard, &shape)) {
      gen_miller_error("Shaping must be finite, with kappa>0 and |delta|<1, up to the guard");
      goto fail;
    }
    if (!gkyl_is_dfinite(q) || q <= 0) {
      gen_miller_error("Nonpositive/nonfinite q or folded midplane map before guard");
      goto fail;
    }
    for (int it = 0; it <= 1024; ++it) {
      double theta = 2 * M_PI * it / 1024, rz[2];
      gen_miller_RZ_map(&up->inp, &shape, radius, theta, rz);
      if (rz[0] <= 0 || gen_miller_RZdet_over_r(&up->inp, &shape, radius, theta) <= 0) {
        gen_miller_error("Physical Miller surfaces fold or cross R=0");
        goto fail;
      }
    }
  }

  size_t bytes = MILLER_MAX_NODES * sizeof(double);
  up->s = gkyl_malloc(bytes);
  up->g = gkyl_malloc(bytes);
  up->slope = gkyl_malloc(bytes);
  up->flux = gkyl_malloc(bytes);
  up->mid = gkyl_malloc(bytes);
  up->new_s = gkyl_malloc(bytes);
  up->new_g = gkyl_malloc(bytes);
  up->new_mid = gkyl_malloc(bytes);
  up->psi_rz =
    gkyl_malloc((size_t)up->info.num_nodes_Rmajor * up->info.num_nodes_Zvert * sizeof(double));
  up->qpsi = gkyl_malloc(up->info.num_nodes_Rmajor * sizeof(double));
  up->guard = gkyl_malloc(2 * MILLER_CONTOUR_NODES * sizeof(double));

  if (!gen_miller_build_table(up)) {
    gen_miller_error("Miller flux quadrature/interpolation failed; check q and rtol");
    goto fail;
  }

  up->info.psi_boundary = gen_miller_psi_at_s(up, up->info.rminor_LCFS * up->info.rminor_LCFS);

  double bounds[] = {DBL_MAX, -DBL_MAX, DBL_MAX, -DBL_MAX};
  for (int j = 0; j < MILLER_CONTOUR_NODES; ++j) {
    double *rz = up->guard + 2 * j;
    gkyl_gen_miller_eqdsk_RZ_at_rtheta(
      up, up->info.rminor_guard, 2 * M_PI * j / (MILLER_CONTOUR_NODES - 1), rz
    );
    bounds[0] = fmin(bounds[0], rz[0]);
    bounds[1] = fmax(bounds[1], rz[0]);
    bounds[2] = fmin(bounds[2], rz[1]);
    bounds[3] = fmax(bounds[3], rz[1]);
  }
  double rpad = 0.02 * (bounds[1] - bounds[0]), zpad = 0.02 * (bounds[3] - bounds[2]);
  bounds[0] -= rpad;
  bounds[1] += rpad;
  bounds[2] -= zpad;
  bounds[3] += zpad;
  memcpy(
    up->info.RmajorZvert_bounds, inp->has_RmajorZvert_bounds ? inp->RmajorZvert_bounds : bounds,
    sizeof bounds
  );

  for (int j = 0; j < 4; ++j) {
    valid = valid && gkyl_is_dfinite(up->info.RmajorZvert_bounds[j]);
  }

  const double *box = up->info.RmajorZvert_bounds;
  if (!valid || !(0 < box[0] && box[0] < inp->Rmajor_axis && inp->Rmajor_axis < box[1] &&
                  box[2] < inp->Zvert_axis && inp->Zvert_axis < box[3])) {
    gen_miller_error("R-Z bounds must contain axis and have Rmin>0");
    goto fail;
  }

  return up;

fail:
  gkyl_gen_miller_eqdsk_release(up);
  return 0;
}

/**
 * Round a flux value exactly as it will be serialized in the GEQDSK header.
 *
 * @param psi Flux [Wb/rad].
 * @return Flux rounded to ten significant decimal digits.
 */
static double
gen_miller_serialized_flux(double psi)
{
  char text[32];
  snprintf(text, sizeof text, "%.9E", psi);
  return strtod(text, NULL);
}

bool
gen_miller_flux_bounds(
  enum gkyl_gk_geometry_coord_type type, const double bounds[2], double psi_axis, double psi_lcfs,
  double psi_bounds[2]
)
{
  if (!bounds || !psi_bounds || !gkyl_is_dfinite(psi_axis) || !gkyl_is_dfinite(psi_lcfs) ||
      !gkyl_is_dfinite(bounds[0]) || !gkyl_is_dfinite(bounds[1]) || bounds[0] >= bounds[1]) {
    return false;
  }
  double span = psi_lcfs - psi_axis, values[2];
  if (!gkyl_is_dfinite(span) || span == 0) {
    return false;
  }
  for (int j = 0; j < 2; ++j) {
    if (type == GKYL_GK_GEOMETRY_COORD_RADIAL_RHO_POL) {
      if (bounds[j] <= 0) {
        return false;
      }
      values[j] = psi_axis + bounds[j] * bounds[j] * span;
    } else if (type == GKYL_GK_GEOMETRY_COORD_UNSPECIFIED ||
               type == GKYL_GK_GEOMETRY_COORD_RADIAL_PSI_POL) {
      values[j] = bounds[j];
    } else {
      return false;
    }
    double normalized_flux = (values[j] - psi_axis) / span;
    if (!gkyl_is_dfinite(values[j]) || !gkyl_is_dfinite(normalized_flux) || normalized_flux <= 0) {
      return false;
    }
  }
  if (values[0] == values[1]) {
    return false;
  }
  psi_bounds[0] = fmin(values[0], values[1]);
  psi_bounds[1] = fmax(values[0], values[1]);
  return true;
}

/**
 * Convert an outboard radius, matching the serialized LCFS for that exact surface.
 *
 * @param up Initialized generator.
 * @param R_omp Outboard major radius [m].
 * @return Flux [Wb/rad], or NaN outside physical coverage.
 */
static double
gen_miller_domain_psi_at_R_omp(const gkyl_gen_miller_eqdsk *up, double R_omp)
{
  return R_omp == up->inp.Rmajor_LCFS ? gen_miller_serialized_flux(up->info.psi_boundary) :
                                        gkyl_gen_miller_eqdsk_psi_at_R_omp(up, R_omp);
}

gkyl_gen_miller_eqdsk *
gkyl_gen_miller_eqdsk_inew_for_domain(
  const struct gkyl_gen_miller_eqdsk_inp *inp, const double x_bounds[2], double psi_bounds[2]
)
{
  if (!inp || !x_bounds || !psi_bounds || !gkyl_is_dfinite(x_bounds[0]) ||
      !gkyl_is_dfinite(x_bounds[1]) || x_bounds[0] >= x_bounds[1] ||
      (inp->input_coord_limits_type[0] != GKYL_GK_GEOMETRY_COORD_UNSPECIFIED &&
      inp->input_coord_limits_type[0] != GKYL_GK_GEOMETRY_COORD_RADIAL_PSI_POL &&
      inp->input_coord_limits_type[0] != GKYL_GK_GEOMETRY_COORD_RADIAL_RHO_POL &&
      inp->input_coord_limits_type[0] != GKYL_GK_GEOMETRY_COORD_RADIAL_R_OMP)) {
    gen_miller_error("Invalid radial extent type or domain bounds");
    return NULL;
  }
  struct gkyl_gen_miller_eqdsk_inp work = *inp;
  bool outboard = inp->input_coord_limits_type[0] == GKYL_GK_GEOMETRY_COORD_RADIAL_R_OMP;
  if (outboard) {
    if (x_bounds[0] <= inp->Rmajor_axis ||
        (inp->has_Rmajor_omp_bounds &&
         (x_bounds[0] < inp->Rmajor_omp_bounds[0] || x_bounds[1] > inp->Rmajor_omp_bounds[1]))) {
      gen_miller_error("Outboard domain must exclude the axis and lie within explicit coverage");
      return NULL;
    }
    if (!work.has_Rmajor_omp_bounds) {
      work.has_Rmajor_omp_bounds = true;
      memcpy(work.Rmajor_omp_bounds, x_bounds, sizeof work.Rmajor_omp_bounds);
    }
  }
  // Each trial uses the same validated constructor and physical flux quadrature.
  // Advancing the required radius to the previous guard avoids overshooting the
  // minimum guard needed for a target that is not yet bracketed.
  for (int trial = 0; trial < 256; ++trial) {
    gkyl_gen_miller_eqdsk *up = gkyl_gen_miller_eqdsk_inew(&work);
    if (!up) {
      return NULL;
    }
    double resolved[2];
    if (outboard) {
      resolved[0] = gen_miller_domain_psi_at_R_omp(up, x_bounds[0]);
      resolved[1] = gen_miller_domain_psi_at_R_omp(up, x_bounds[1]);
    } else if (!gen_miller_flux_bounds(
                 inp->input_coord_limits_type[0], x_bounds,
                 gen_miller_serialized_flux(up->info.psi_axis),
                 gen_miller_serialized_flux(up->info.psi_boundary), resolved
               )) {
      gen_miller_error("Flux domain must be finite, nonzero-width, and outside the axis");
      gkyl_gen_miller_eqdsk_release(up);
      return NULL;
    }
    if (!gkyl_is_dfinite(resolved[0]) || !gkyl_is_dfinite(resolved[1]) ||
        resolved[0] >= resolved[1]) {
      gen_miller_error("Could not resolve radial domain to finite increasing flux bounds");
      gkyl_gen_miller_eqdsk_release(up);
      return NULL;
    }
    if (outboard || inp->has_Rmajor_omp_bounds) {
      double cover[2] = {
        gen_miller_domain_psi_at_R_omp(up, work.Rmajor_omp_bounds[0]),
        gen_miller_domain_psi_at_R_omp(up, work.Rmajor_omp_bounds[1])
      };
      double tol = 64 * DBL_EPSILON * fmax(fabs(cover[0]), fabs(cover[1]));
      if (resolved[0] < fmin(cover[0], cover[1]) - tol ||
          resolved[1] > fmax(cover[0], cover[1]) + tol) {
        gen_miller_error("Explicit outboard coverage does not contain the simulation domain");
        gkyl_gen_miller_eqdsk_release(up);
        return NULL;
      }
      memcpy(psi_bounds, resolved, sizeof resolved);
      return up;
    }

    double required_flux = gkyl_gen_miller_eqdsk_psi_at_r(up, up->info.rminor_required);
    double tol = (2 * up->inp.rtol + 64 * DBL_EPSILON) * fabs(up->info.psi_boundary) +
                 fabs(gen_miller_serialized_flux(up->info.psi_boundary) - up->info.psi_boundary);
    if (resolved[1] <= required_flux + tol && resolved[1] <= up->info.psi_guard) {
      memcpy(psi_bounds, resolved, sizeof resolved);
      return up;
    }
    double next_required = up->info.rminor_guard;
    if (resolved[1] <= up->info.psi_guard) {
      next_required = gkyl_gen_miller_eqdsk_r_at_psi(up, resolved[1]);
      // Allow for the flux-table tolerance when rebuilding on the final interval.
      next_required *= 1 + 4 * up->inp.rtol;
    }
    double next_R_omp = gkyl_gen_miller_eqdsk_R_omp_at_rminor(&work, next_required);
    bool progress = gkyl_is_dfinite(next_R_omp) && next_required > up->info.rminor_required;
    gkyl_gen_miller_eqdsk_release(up);
    if (!progress) {
      gen_miller_error("Cannot extend physical Miller coverage to the requested flux domain");
      return NULL;
    }
    work.has_Rmajor_omp_bounds = true;
    work.Rmajor_omp_bounds[0] = work.Rmajor_axis;
    work.Rmajor_omp_bounds[1] = next_R_omp;
  }
  gen_miller_error(
    "Radial coverage search exceeded 256 trials; supply explicit coverage or increase guard_fraction"
  );
  return NULL;
}

/**
 * Interpolate dpsi/d(r^2) using the same Hermite profile integrated for flux.
 *
 * @param up Generator with a constructed radial table.
 * @param s Squared Miller minor radius [m^2] within the guard.
 * @return Flux derivative [Wb/(rad m^2)].
 */
static double
gen_miller_g_at_s(const gkyl_gen_miller_eqdsk *up, double s)
{
  int lo = 0, hi = up->info.num_nodes_radial - 1;
  while (hi - lo > 1) {
    int middle = (lo + hi) / 2;
    if (up->s[middle] <= s) {
      lo = middle;
    } else {
      hi = middle;
    }
  }
  double h = up->s[lo + 1] - up->s[lo], t = (s - up->s[lo]) / h;
  double left = up->g[lo], right = up->g[lo + 1];
  double dl = up->slope[lo] * h, dr = up->slope[lo + 1] * h;
  double a2 = 3 * (right - left) - 2 * dl - dr;
  double a3 = 2 * (left - right) + dl + dr;
  return left + t * (dl + t * (a2 + t * a3));
}

double
gkyl_gen_miller_eqdsk_bmag_at_RZ(const gkyl_gen_miller_eqdsk *up, double Rmajor, double Zvert)
{
  // Sanity checks.
  if (!up || !gkyl_is_dfinite(Rmajor) || !gkyl_is_dfinite(Zvert) || Rmajor <= 0) {
    gkyl_exit("Miller magnetic field: invalid query coordinates or equilibrium.");
  }
  double rtheta[2], r_guard = up->info.rminor_guard;
  struct gen_miller_shape shape;
  if (!gen_miller_rtheta_at_RZ(&up->inp, r_guard, Rmajor, Zvert, rtheta) ||
      rtheta[0] > r_guard || !gen_miller_shape_at_r(&up->inp, rtheta[0], r_guard, &shape)) {
    gkyl_exit("Miller magnetic field: query outside physical coverage or inverse failed.");
  }

  // |grad(psi)| = psi'(r)*|grad(r)|, where |grad(r)| = hypot(R_theta,Z_theta)/det is finite
  // at the axis.
  double dpsi_dr = 2 * rtheta[0] * gen_miller_g_at_s(up, rtheta[0] * rtheta[0]);
  double grad_r = gen_miller_arc_speed(&shape, rtheta[1]) /
                  gen_miller_RZdet_over_r(&up->inp, &shape, rtheta[0], rtheta[1]);
  double bmag = hypot(dpsi_dr * grad_r, up->fpol) / Rmajor;
  if (!gkyl_is_dfinite(bmag)) {
    gkyl_exit("Miller magnetic field: nonfinite magnitude.");
  }
  return bmag;
}

bool
gkyl_gen_miller_eqdsk_advance(gkyl_gen_miller_eqdsk *up)
{
  up->sampled = false;
  const double *bounds = up->info.RmajorZvert_bounds;
  double dr = (bounds[1] - bounds[0]) / (up->info.num_nodes_Rmajor - 1);
  double dz = (bounds[3] - bounds[2]) / (up->info.num_nodes_Zvert - 1);
  up->info.clearance_cells = DBL_MAX;

  for (int contour = 0; contour < 2; ++contour) {
    double radius = contour == 0 ? up->info.rminor_LCFS : up->info.rminor_required;
    for (int j = 0; j < MILLER_CONTOUR_NODES; ++j) {
      double rz[2], distance = DBL_MAX;
      gkyl_gen_miller_eqdsk_RZ_at_rtheta(up, radius, 2 * M_PI * j / (MILLER_CONTOUR_NODES - 1), rz);
      distance = fmin((rz[0] - bounds[0]) / dr, (bounds[1] - rz[0]) / dr);
      distance = fmin(distance, fmin((rz[1] - bounds[2]) / dz, (bounds[3] - rz[1]) / dz));
      // Distances to guard samples suffice here: 4097 angular samples resolve
      // the sub-cell distance well on the supported <=999-node R-Z meshes.
      for (int k = 0; k < MILLER_CONTOUR_NODES; ++k) {
        double diffR = (rz[0] - up->guard[2 * k]) / dr, diffZ = (rz[1] - up->guard[2 * k + 1]) / dz;
        distance = fmin(distance, sqrt(diffR * diffR + diffZ * diffZ));
      }
      up->info.clearance_cells = fmin(up->info.clearance_cells, distance);
    }
  }

  if (up->info.clearance_cells < 3) {
    return gen_miller_error("Need 3 cells of clearance: refine R-Z mesh or enlarge guard/bounds");
  }

  for (int iz = 0; iz < up->info.num_nodes_Zvert; ++iz) {
    for (int ir = 0; ir < up->info.num_nodes_Rmajor; ++ir) {
      double Rmajor = bounds[0] + ir * dr, Zvert = bounds[2] + iz * dz;
      double rtheta[2];
      if (!gen_miller_rtheta_at_RZ(&up->inp, up->info.rminor_guard, Rmajor, Zvert, rtheta)) {
        fprintf(stderr, "Miller GEQDSK: inverse failed at R=%g Z=%g\n", Rmajor, Zvert);
        return false;
      }
      up->psi_rz[(size_t)iz * up->info.num_nodes_Rmajor + ir] =
        gen_miller_psi_at_s(up, rtheta[0] * rtheta[0]);
    }
  }

  for (int j = 0; j < up->info.num_nodes_Rmajor; ++j) {
    double psi = up->info.psi_boundary * j / (up->info.num_nodes_Rmajor - 1);
    double Rmajor = gkyl_gen_miller_eqdsk_R_omp_at_psi(up, psi);
    up->qpsi[j] = up->inp.qsafety(Rmajor, up->inp.qsafety_ctx);
    if (!gkyl_is_dfinite(up->qpsi[j]) || up->qpsi[j] <= 0) {
      return gen_miller_error("Invalid q at a GEQDSK flux node");
    }
    // Positive outward flux and positive input |q|; COCOS reference theta is CCW.
    up->qpsi[j] *= gkyl_cocos_tokamak.sigma_Bp_cocos *
                   gkyl_cocos_tokamak.sigma_rhothetavarphi_cocos * copysign(1.0, up->fpol);
  }

  up->sampled = true;

  return true;
}

/**
 * Write finite values as GEQDSK records with up to five E16.9 fields per line.
 *
 * @param stream Open output stream; ownership remains with the caller.
 * @param count Number of values to write.
 * @param values Array containing count values.
 * @return True on success, false for nonfinite values, invalid field widths, or write errors.
 */
static bool
gen_miller_write_values(FILE *stream, size_t count, const double *values)
{
  for (size_t j = 0; j < count; ++j) {
    if (!gkyl_is_dfinite(values[j]) || fprintf(stream, "%16.9E", values[j]) != 16) {
      return false;
    }
    if ((j + 1) % 5 == 0 || j + 1 == count) {
      if (fputc('\n', stream) == EOF) {
        return false;
      }
    }
  }
  return true;
}

bool
gkyl_gen_miller_eqdsk_write(const gkyl_gen_miller_eqdsk *up, const char *filename)
{
  if (!up->sampled) {
    return gen_miller_error("Call Miller advance before writing");
  }
  char temporary[2048];
  int length = snprintf(temporary, sizeof temporary, "%s.XXXXXX", filename);
  if (length < 0 || length >= sizeof temporary) {
    return gen_miller_error("Miller output path is too long");
  }
  int descriptor = mkstemp(temporary);
  if (descriptor < 0) {
    return gen_miller_error("Cannot create Miller output file");
  }
  FILE *stream = fdopen(descriptor, "w");
  if (!stream) {
    close(descriptor);
    unlink(temporary);
    return gen_miller_error("Cannot open Miller output stream");
  }
  const double *bounds = up->info.RmajorZvert_bounds;
  double header[] = {
    bounds[1] - bounds[0],
    bounds[3] - bounds[2],
    up->inp.Rmajor_axis,
    bounds[0],
    (bounds[2] + bounds[3]) / 2,
    up->inp.Rmajor_axis,
    up->inp.Zvert_axis,
    0,
    up->info.psi_boundary,
    up->inp.bmag_axis,
    0,
    0,
    0,
    up->inp.Rmajor_axis,
    0,
    up->inp.Zvert_axis,
    0,
    up->info.psi_boundary,
    0,
    0
  };

  bool ok = fprintf(
              stream, "%-48s%4d%4d%4d\n", "GKEYLL SYNTHETIC MILLER COCOS 3", 0,
              up->info.num_nodes_Rmajor, up->info.num_nodes_Zvert
            ) > 0;
  ok = ok && gen_miller_write_values(stream, 20, header);

  double profile[999];
  for (int array = 0; array < 4; ++array) {
    for (int j = 0; j < up->info.num_nodes_Rmajor; ++j) {
      profile[j] = array == 0 ? up->fpol : 0;
    }
    ok = ok && gen_miller_write_values(stream, up->info.num_nodes_Rmajor, profile);
  }

  ok = ok && gen_miller_write_values(
               stream, (size_t)up->info.num_nodes_Rmajor * up->info.num_nodes_Zvert, up->psi_rz
             );
  ok = ok && gen_miller_write_values(stream, up->info.num_nodes_Rmajor, up->qpsi);
  ok = ok && fprintf(stream, "%5d%5d\n", 257, 0) > 0;

  double boundary[514];
  for (int j = 0; j < 257; ++j) {
    gkyl_gen_miller_eqdsk_RZ_at_rtheta(
      up, up->info.rminor_LCFS, 2 * M_PI * j / 256, boundary + 2 * j
    );
  }
  ok = ok && gen_miller_write_values(stream, 514, boundary);

  if (fclose(stream) != 0) {
    ok = false;
  }
  if (ok && rename(temporary, filename) != 0) {
    ok = false;
  }
  if (!ok) {
    unlink(temporary);
    return gen_miller_error("Failed to write/replace Miller GEQDSK");
  }

  return true;
}

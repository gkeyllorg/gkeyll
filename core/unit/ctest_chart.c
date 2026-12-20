#include <acutest.h>
#include <math.h>
#include <string.h>

#include <gkyl_chart.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_gr_spacetime_eval.h>

#define NUM_VALS ((int)(sizeof(struct gkyl_gr_metric_point) / sizeof(double)))

// Sample point n of a chart with a radius in (r_min, r_min + r_len), away from the axis.
static void
sample_point(enum gkyl_chart_kind chart, int n, double r_min, double r_len, double *x)
{
  double frac[3] = {
    fmod(n * 0.6180339887, 1.0), fmod(n * 0.7548776662, 1.0), fmod(n * 0.5698402910, 1.0)
  };
  double r = r_min + r_len * frac[0], phi = 6.2 * frac[2];
  switch (chart) {
    case GKYL_CHART_CART:
      x[0] = r * (2.0 * frac[1] - 1.0);
      x[1] = r * (2.0 * frac[2] - 1.0);
      x[2] = r;
      break;

    case GKYL_CHART_CYL:
      x[0] = r;
      x[1] = 2.0 * frac[1] - 1.0;
      x[2] = phi;
      break;

    default:
      x[0] = r;
      x[1] = 0.2 + 2.7 * frac[1];
      x[2] = phi;
      break;
  }
}

// Largest difference of the members of two metric points over the largest member of the second.
static double
max_rel_diff(const struct gkyl_gr_metric_point *mp, const struct gkyl_gr_metric_point *mp_ref)
{
  const double *vals = (const double *)mp, *vals_ref = (const double *)mp_ref;
  double diff = 0.0, scale = 0.0;
  for (int k = 0; k < NUM_VALS; ++k) {
    diff = fmax(diff, fabs(vals[k] - vals_ref[k]));
    scale = fmax(scale, fabs(vals_ref[k]));
  }
  return diff / scale;
}

// Flat space in the cylindrical, spherical and spheroidal charts against the closed forms of the
// metric and of its derivatives.
static void
test_flat(void)
{
  double a_sph = 0.7;
  enum gkyl_chart_kind charts[3] = {GKYL_CHART_CYL, GKYL_CHART_SPH, GKYL_CHART_SPHEROIDAL};
  for (int c = 0; c < 3; ++c) {
    struct gkyl_chart_metric_ctx ctx = {.chart = charts[c], .chart_param = a_sph, .ndim = 3};
    double worst = 0.0;
    for (int n = 0; n < 500; ++n) {
      double x[3];
      sample_point(charts[c], n, 0.05, 3.0, x);
      struct gkyl_gr_metric_point mp, mp_ref = {.lapse = 1.0};
      gkyl_chart_metric_point(&ctx, 0.0, x, &mp);
      if (charts[c] == GKYL_CHART_CYL) {
        mp_ref.metric[0][0] = mp_ref.metric[1][1] = 1.0;
        mp_ref.metric[2][2] = x[0] * x[0];
        mp_ref.dmetric[0][2][2] = 2.0 * x[0];
      } else {
        double a_chart = charts[c] == GKYL_CHART_SPHEROIDAL ? a_sph : 0.0;
        double r = x[0], sin_th = sin(x[1]), cos_th = cos(x[1]);
        double rho_sq = r * r + a_chart * a_chart * cos_th * cos_th;
        mp_ref.metric[0][0] = 1.0;
        mp_ref.metric[0][2] = mp_ref.metric[2][0] = -a_chart * sin_th * sin_th;
        mp_ref.metric[1][1] = rho_sq;
        mp_ref.metric[2][2] = (r * r + a_chart * a_chart) * sin_th * sin_th;
        mp_ref.dmetric[0][1][1] = 2.0 * r;
        mp_ref.dmetric[0][2][2] = 2.0 * r * sin_th * sin_th;
        mp_ref.dmetric[1][0][2] = mp_ref.dmetric[1][2][0] = -2.0 * a_chart * sin_th * cos_th;
        mp_ref.dmetric[1][1][1] = -2.0 * a_chart * a_chart * sin_th * cos_th;
        mp_ref.dmetric[1][2][2] = 2.0 * (r * r + a_chart * a_chart) * sin_th * cos_th;
      }
      worst = fmax(worst, max_rel_diff(&mp, &mp_ref));
    }
    TEST_CHECK(worst < 1.0e-14);
    TEST_MSG("chart %d: flat metric differs from its closed form by %g", charts[c], worst);
  }
}

// The Cartesian chart returns the metric of the spacetime as it is.
static void
test_cart(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.6, 0.1, -0.2, 0.3);
  struct gkyl_chart_metric_ctx ctx = {.chart = GKYL_CHART_CART, .ndim = 3, .spacetime = spacetime};
  for (int n = 0; n < 100; ++n) {
    double x[3];
    sample_point(GKYL_CHART_CART, n, 3.0, 5.0, x);
    struct gkyl_gr_metric_point mp, mp_ref;
    gkyl_chart_metric_point(&ctx, 0.0, x, &mp);
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, x[0], x[1], x[2], &mp_ref);
    const double *vals = (const double *)&mp, *vals_ref = (const double *)&mp_ref;
    for (int k = 0; k < NUM_VALS; ++k) {
      TEST_CHECK(vals[k] == vals_ref[k]);
    }
  }
  gkyl_gr_spacetime_release(spacetime);
}

// A Schwarzschild black hole (Cartesian Kerr-Schild coordinates) in the spherical chart against
// the closed form of the metric in spherical Kerr-Schild coordinates and of its derivatives.
static void
test_schwarzschild(void)
{
  double mass = 1.3;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, mass, 0.0, 0.0, 0.0, 0.0);
  struct gkyl_chart_metric_ctx ctx = {.chart = GKYL_CHART_SPH, .ndim = 3, .spacetime = spacetime};
  double worst = 0.0;
  for (int n = 0; n < 500; ++n) {
    double x[3];
    sample_point(GKYL_CHART_SPH, n, 0.3, 30.0, x);
    double r = x[0], sin_th = sin(x[1]), cos_th = cos(x[1]), fac = 1.0 + 2.0 * mass / r;
    struct gkyl_gr_metric_point mp, mp_ref = {.lapse = 1.0 / sqrt(fac)};
    gkyl_chart_metric_point(&ctx, 0.0, x, &mp);
    mp_ref.dlapse[0] = mass / (r * r) / (fac * sqrt(fac));
    mp_ref.shift[0] = 2.0 * mass / (r + 2.0 * mass);
    mp_ref.dshift[0][0] = -2.0 * mass / ((r + 2.0 * mass) * (r + 2.0 * mass));
    mp_ref.metric[0][0] = fac;
    mp_ref.metric[1][1] = r * r;
    mp_ref.metric[2][2] = r * r * sin_th * sin_th;
    mp_ref.dmetric[0][0][0] = -2.0 * mass / (r * r);
    mp_ref.dmetric[0][1][1] = 2.0 * r;
    mp_ref.dmetric[0][2][2] = 2.0 * r * sin_th * sin_th;
    mp_ref.dmetric[1][2][2] = 2.0 * r * r * sin_th * cos_th;
    worst = fmax(worst, max_rel_diff(&mp, &mp_ref));
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("Schwarzschild in the spherical chart differs from its closed form by %g", worst);
  gkyl_gr_spacetime_release(spacetime);
}

// A Kerr black hole in the spheroidal chart of its spin: the spatial metric, the lapse and the
// shift of spheroidal Kerr-Schild coordinates, and horizons on surfaces of constant r (the
// outgoing radial coordinate speed -beta^r + alpha sqrt(gamma^rr) vanishes on r = r+ at every
// theta, is negative inside and positive outside).
static void
test_kerr_spheroidal(void)
{
  double mass = 1.0, spin = 0.9;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, mass, spin, 0.0, 0.0, 0.0);
  struct gkyl_chart_metric_ctx ctx = {
    .chart = GKYL_CHART_SPHEROIDAL,
    .chart_param = spin,
    .ndim = 3,
    .spacetime = spacetime,
  };
  double worst = 0.0;
  for (int n = 0; n < 500; ++n) {
    double x[3];
    sample_point(GKYL_CHART_SPHEROIDAL, n, 0.8, 10.0, x);
    double r = x[0], sin_th = sin(x[1]), cos_th = cos(x[1]);
    double rho_sq = r * r + spin * spin * cos_th * cos_th, fac = 1.0 + 2.0 * mass * r / rho_sq;
    struct gkyl_gr_metric_point mp;
    gkyl_chart_metric_point(&ctx, 0.0, x, &mp);
    double metric_ref[3][3] = {
      {fac, 0.0, -spin * fac * sin_th * sin_th},
      {0.0, rho_sq, 0.0},
      {-spin * fac * sin_th * sin_th, 0.0,
       sin_th * sin_th * (rho_sq + spin * spin * fac * sin_th * sin_th)}
    };
    double shift_ref[3] = {2.0 * mass * r / (rho_sq + 2.0 * mass * r), 0.0, 0.0};
    worst = fmax(worst, fabs(mp.lapse - 1.0 / sqrt(fac)));
    for (int i = 0; i < 3; ++i) {
      worst = fmax(worst, fabs(mp.shift[i] - shift_ref[i]));
      for (int j = 0; j < 3; ++j) {
        worst = fmax(worst, fabs(mp.metric[i][j] - metric_ref[i][j]) / (r * r + spin * spin));
      }
    }
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("Kerr in the spheroidal chart differs from spheroidal Kerr-Schild by %g", worst);

  double r_plus = mass + sqrt(mass * mass - spin * spin);
  double radii[3] = {0.8 * r_plus, r_plus, 1.2 * r_plus};
  double speed_min[3] = {1.0e300, 1.0e300, 1.0e300}, speed_max[3] = {-1.0e300, -1.0e300, -1.0e300};
  for (int k = 0; k < 3; ++k) {
    for (int n = 0; n <= 100; ++n) {
      double x[3] = {radii[k], 0.05 + (M_PI - 0.1) * n / 100.0, 0.4};
      struct gkyl_gr_metric_point mp;
      gkyl_chart_metric_point(&ctx, 0.0, x, &mp);
      double inv[3][3];
      gkyl_gr_metric_point_inv(&mp, inv);
      double speed = -mp.shift[0] + mp.lapse * sqrt(inv[0][0]);
      speed_min[k] = fmin(speed_min[k], speed);
      speed_max[k] = fmax(speed_max[k], speed);
    }
  }
  TEST_CHECK(speed_max[0] < -1.0e-2);
  TEST_CHECK(fabs(speed_min[1]) < 1.0e-13 && fabs(speed_max[1]) < 1.0e-13);
  TEST_CHECK(speed_min[2] > 1.0e-2);
  TEST_MSG(
    "outgoing radial speed: inside [%g, %g], on r+ [%g, %g], outside [%g, %g]", speed_min[0],
    speed_max[0], speed_min[1], speed_max[1], speed_min[2], speed_max[2]
  );
  gkyl_gr_spacetime_release(spacetime);
}

// A Kerr black hole in every chart: the derivatives of the metric against fourth-order differences
// of its values in the coordinates of the chart, and no dependence on the angle about the axis.
static void
test_kerr_derivatives(void)
{
  double mass = 1.0, spin = 0.9;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, mass, spin, 0.0, 0.0, 0.0);
  enum gkyl_chart_kind charts[4] = {
    GKYL_CHART_CART, GKYL_CHART_CYL, GKYL_CHART_SPH, GKYL_CHART_SPHEROIDAL
  };
  for (int c = 0; c < 4; ++c) {
    struct gkyl_chart_metric_ctx ctx = {
      .chart = charts[c],
      .chart_param = spin,
      .ndim = 3,
      .spacetime = spacetime,
    };
    int iphi = 2;
    double worst_diff = 0.0, worst_dphi = 0.0;
    for (int n = 0; n < 60; ++n) {
      double x[3];
      sample_point(charts[c], n, 2.5, 8.0, x);
      struct gkyl_gr_metric_point mp;
      gkyl_chart_metric_point(&ctx, 0.0, x, &mp);
      double step = 1.0e-3, offsets[4] = {-2.0, -1.0, 1.0, 2.0};
      double weights[4] = {1.0 / 12.0, -8.0 / 12.0, 8.0 / 12.0, -1.0 / 12.0};
      for (int k = 0; k < 3; ++k) {
        struct gkyl_gr_metric_point diff = {0};
        for (int s = 0; s < 4; ++s) {
          double x_off[3] = {x[0], x[1], x[2]};
          x_off[k] += offsets[s] * step;
          struct gkyl_gr_metric_point mp_off;
          gkyl_chart_metric_point(&ctx, 0.0, x_off, &mp_off);
          diff.lapse += weights[s] * mp_off.lapse / step;
          for (int i = 0; i < 3; ++i) {
            diff.shift[i] += weights[s] * mp_off.shift[i] / step;
            for (int j = 0; j < 3; ++j) {
              diff.metric[i][j] += weights[s] * mp_off.metric[i][j] / step;
            }
          }
        }
        double scale = 1.0;
        for (int i = 0; i < 3; ++i) {
          scale = fmax(scale, fabs(mp.metric[i][i]));
        }
        worst_diff = fmax(worst_diff, fabs(diff.lapse - mp.dlapse[k]));
        for (int i = 0; i < 3; ++i) {
          worst_diff = fmax(worst_diff, fabs(diff.shift[i] - mp.dshift[k][i]));
          for (int j = 0; j < 3; ++j) {
            worst_diff = fmax(worst_diff, fabs(diff.metric[i][j] - mp.dmetric[k][i][j]) / scale);
          }
        }
        if (charts[c] != GKYL_CHART_CART && k == iphi) {
          worst_dphi = fmax(worst_dphi, fabs(mp.dlapse[k]));
          for (int i = 0; i < 3; ++i) {
            worst_dphi = fmax(worst_dphi, fabs(mp.dshift[k][i]));
            for (int j = 0; j < 3; ++j) {
              worst_dphi = fmax(worst_dphi, fabs(mp.dmetric[k][i][j]) / scale);
            }
          }
        }
      }
    }
    TEST_CHECK(worst_diff < 1.0e-9);
    TEST_MSG("chart %d: derivatives differ from differences by %g", charts[c], worst_diff);
    TEST_CHECK(worst_dphi < 1.0e-12);
    TEST_MSG("chart %d: derivative along the angle about the axis %g", charts[c], worst_dphi);
  }
  gkyl_gr_spacetime_release(spacetime);
}

// On an axis of a chart and at the origin of the spherical chart every member is finite.
static void
test_axis(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  enum gkyl_chart_kind charts[3] = {GKYL_CHART_CYL, GKYL_CHART_SPH, GKYL_CHART_SPHEROIDAL};
  double points[3][3][3] = {
    {{0.0, 3.0, 1.3}, {0.0, -3.0, 0.2}, {0.0, 5.0, 0.0}},
    {{3.0, 0.0, 1.3}, {3.0, M_PI, 1.3}, {5.0, 0.0, 0.0}},
    {{3.0, 0.0, 1.3}, {3.0, M_PI, 1.3}, {5.0, 0.0, 0.0}}
  };
  for (int c = 0; c < 3; ++c) {
    for (int s = 0; s < 2; ++s) {
      struct gkyl_chart_metric_ctx ctx = {
        .chart = charts[c],
        .chart_param = 0.9,
        .ndim = 3,
        .spacetime = s == 0 ? 0 : spacetime,
      };
      for (int n = 0; n < 3; ++n) {
        struct gkyl_gr_metric_point mp;
        gkyl_chart_metric_point(&ctx, 0.0, points[c][n], &mp);
        const double *vals = (const double *)&mp;
        for (int k = 0; k < NUM_VALS; ++k) {
          TEST_CHECK(fabs(vals[k]) <= 1.0e300);
        }
      }
    }
  }
  // The origin of the spherical chart of flat space.
  struct gkyl_chart_metric_ctx ctx = {.chart = GKYL_CHART_SPH, .ndim = 3};
  double origin[3] = {0.0, 1.0, 0.3};
  struct gkyl_gr_metric_point mp;
  gkyl_chart_metric_point(&ctx, 0.0, origin, &mp);
  const double *vals = (const double *)&mp;
  for (int k = 0; k < NUM_VALS; ++k) {
    TEST_CHECK(fabs(vals[k]) <= 1.0e300);
  }
  gkyl_gr_spacetime_release(spacetime);
}

// The coordinates a grid does not carry: their symmetry values, the derivatives along them
// dropped, and the size of the dependence of the metric on them. With the angle about the axis
// left out it is zero for a black hole on the axis of the chart, not for one off the axis. With
// theta left out too (the radius alone, on the equator) it is zero for a black hole without spin
// and not for one with spin, whose metric is not symmetric along theta.
static void
test_symmetry(void)
{
  struct gkyl_gr_spacetime *on_axis = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  struct gkyl_gr_spacetime *off_axis = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.5, 0.0, 0.0);
  enum gkyl_chart_kind charts[3] = {GKYL_CHART_CYL, GKYL_CHART_SPH, GKYL_CHART_SPHEROIDAL};
  for (int c = 0; c < 3; ++c) {
    struct gkyl_chart_metric_ctx ctx = {
      .chart = charts[c],
      .chart_param = 0.9,
      .ndim = 2,
      .spacetime = on_axis,
    };
    double worst_on = 0.0, least_off = 1.0e300, worst_flat = 0.0;
    for (int n = 0; n < 100; ++n) {
      double x[3];
      sample_point(charts[c], n, 2.5, 8.0, x);
      ctx.spacetime = on_axis;
      worst_on = fmax(worst_on, gkyl_chart_symmetry_error(&ctx, 0.0, x));
      ctx.spacetime = off_axis;
      least_off = fmin(least_off, gkyl_chart_symmetry_error(&ctx, 0.0, x));
      ctx.spacetime = 0;
      worst_flat = fmax(worst_flat, gkyl_chart_symmetry_error(&ctx, 0.0, x));

      // The adapter: the angle at its symmetry value, the derivatives along it dropped.
      ctx.spacetime = on_axis;
      double vals[NUM_VALS];
      gkyl_chart_eval_metric_point(0.0, x, vals, &ctx);
      struct gkyl_gr_metric_point mp, mp_ref;
      memcpy(&mp, vals, sizeof(mp));
      double x_sym[3] = {x[0], x[1], 0.0};
      gkyl_chart_metric_point(&ctx, 0.0, x_sym, &mp_ref);
      gkyl_gr_metric_point_slab(2, &mp_ref);
      TEST_CHECK(memcmp(&mp, &mp_ref, sizeof(mp)) == 0);
      TEST_CHECK(mp.dlapse[2] == 0.0 && mp.dmetric[2][0][0] == 0.0 && mp.dshift[2][0] == 0.0);
    }
    TEST_CHECK(worst_on < 1.0e-12);
    TEST_MSG("chart %d: symmetry error of a hole on the axis %g", charts[c], worst_on);
    TEST_CHECK(worst_flat < 1.0e-12);
    TEST_MSG("chart %d: symmetry error of flat space %g", charts[c], worst_flat);
    TEST_CHECK(least_off > 1.0e-6);
    TEST_MSG("chart %d: symmetry error of a hole off the axis %g", charts[c], least_off);
  }
  // The spherical chart with the radius alone: theta at pi/2.
  struct gkyl_gr_spacetime *no_spin = gkyl_gr_blackhole_new(false, 1.0, 0.0, 0.0, 0.0, 0.0);
  struct gkyl_chart_metric_ctx ctx = {.chart = GKYL_CHART_SPH, .ndim = 1, .spacetime = no_spin};
  double x[3], xn[1] = {4.0};
  gkyl_chart_coords(&ctx, xn, x);
  TEST_CHECK(x[0] == 4.0 && x[1] == 0.5 * M_PI && x[2] == 0.0);
  double err_no_spin = gkyl_chart_symmetry_error(&ctx, 0.0, xn);
  ctx.spacetime = 0;
  double err_flat = gkyl_chart_symmetry_error(&ctx, 0.0, xn);
  ctx.spacetime = on_axis;
  double err_spin = gkyl_chart_symmetry_error(&ctx, 0.0, xn);
  TEST_CHECK(err_no_spin < 1.0e-12 && err_flat < 1.0e-12);
  TEST_CHECK(err_spin > 1.0e-6);
  TEST_MSG("radius alone: no spin %g, flat %g, spin %g", err_no_spin, err_flat, err_spin);
  gkyl_gr_spacetime_release(no_spin);
  gkyl_gr_spacetime_release(on_axis);
  gkyl_gr_spacetime_release(off_axis);
}

// The lapse, shift, metric, inverse metric, volume element and divergence factor of the inverse
// metric for updaters: in the Cartesian chart those of the spacetime itself (to round-off: the
// same arithmetic compiled in another file); in the spherical
// chart of flat space and in the spheroidal chart of a Kerr black hole the closed forms.
static void
test_eval(void)
{
  double mass = 1.0, spin = 0.9;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, mass, spin, 0.0, 0.0, 0.0);
  evalf_t chart_funcs[6] = {gkyl_chart_eval_lapse,      gkyl_chart_eval_shift,
                            gkyl_chart_eval_metric,     gkyl_chart_eval_sqrt_det,
                            gkyl_chart_eval_metric_inv, gkyl_chart_eval_div_metric_inv};
  evalf_t spacetime_funcs[6] = {gkyl_gr_spacetime_eval_lapse,
                                gkyl_gr_spacetime_eval_shift,
                                gkyl_gr_spacetime_eval_metric,
                                gkyl_gr_spacetime_eval_sqrt_det,
                                gkyl_gr_spacetime_eval_metric_inv,
                                gkyl_gr_spacetime_eval_div_metric_inv};
  int num_vals[6] = {1, 3, 6, 1, 6, 3};
  double worst_cart = 0.0;
  for (int ndim = 1; ndim <= 3; ++ndim) {
    struct gkyl_chart_metric_ctx chart_ctx = {
      .chart = GKYL_CHART_CART,
      .ndim = ndim,
      .spacetime = spacetime,
    };
    struct gkyl_gr_spacetime_eval_ctx spacetime_ctx = {.spacetime = spacetime, .ndim = ndim};
    for (int n = 0; n < 50; ++n) {
      double x[3];
      sample_point(GKYL_CHART_CART, n, 3.0, 5.0, x);
      for (int k = 0; k < 6; ++k) {
        double vals[6], vals_ref[6];
        chart_funcs[k](0.0, x, vals, &chart_ctx);
        spacetime_funcs[k](0.0, x, vals_ref, &spacetime_ctx);
        for (int i = 0; i < num_vals[k]; ++i) {
          worst_cart = fmax(worst_cart, fabs(vals[i] - vals_ref[i]));
        }
      }
    }
  }
  TEST_CHECK(worst_cart < 1.0e-14);
  TEST_MSG("Cartesian chart against the spacetime: largest difference %g", worst_cart);

  // The divergence factor is that of the coordinates of the grid: against central differences of
  // sqrt(gamma) gamma^ij along the first ndim coordinates, and on a 2x grid it differs from the
  // sum over the three coordinates.
  double worst_div = 0.0, largest_dropped = 0.0;
  for (int ndim = 1; ndim <= 3; ++ndim) {
    struct gkyl_chart_metric_ctx chart_ctx = {
      .chart = GKYL_CHART_CART,
      .ndim = ndim,
      .spacetime = spacetime,
    };
    struct gkyl_chart_metric_ctx chart_ctx_3x = chart_ctx;
    chart_ctx_3x.ndim = 3;
    for (int n = 0; n < 50; ++n) {
      double x[3];
      sample_point(GKYL_CHART_CART, n, 3.0, 5.0, x);
      for (int k = ndim; k < 3; ++k) {
        x[k] = 0.0;
      }
      // Points of the grid away from the black hole.
      double radius_sq = 0.0;
      for (int k = 0; k < ndim; ++k) {
        radius_sq += x[k] * x[k];
      }
      if (radius_sq < 9.0) {
        continue;
      }
      double div[3], div_ref[3] = {0.0, 0.0, 0.0}, div_3x[3], sqrt_det[1], step = 1.0e-5;
      gkyl_chart_eval_div_metric_inv(0.0, x, div, &chart_ctx);
      gkyl_chart_eval_div_metric_inv(0.0, x, div_3x, &chart_ctx_3x);
      gkyl_chart_eval_sqrt_det(0.0, x, sqrt_det, &chart_ctx);
      // Component (i, j) of the symmetric inverse metric in the values of gkyl_chart_eval_metric_inv.
      int sym_idx[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
      for (int j = 0; j < ndim; ++j) {
        double x_up[3] = {x[0], x[1], x[2]}, x_lo[3] = {x[0], x[1], x[2]};
        x_up[j] += step;
        x_lo[j] -= step;
        double inv_up[6], inv_lo[6], sqrt_det_up[1], sqrt_det_lo[1];
        gkyl_chart_eval_metric_inv(0.0, x_up, inv_up, &chart_ctx_3x);
        gkyl_chart_eval_metric_inv(0.0, x_lo, inv_lo, &chart_ctx_3x);
        gkyl_chart_eval_sqrt_det(0.0, x_up, sqrt_det_up, &chart_ctx_3x);
        gkyl_chart_eval_sqrt_det(0.0, x_lo, sqrt_det_lo, &chart_ctx_3x);
        for (int i = 0; i < 3; ++i) {
          div_ref[i] +=
            (sqrt_det_up[0] * inv_up[sym_idx[i][j]] - sqrt_det_lo[0] * inv_lo[sym_idx[i][j]]) /
            (2.0 * step * sqrt_det[0]);
        }
      }
      for (int i = 0; i < 3; ++i) {
        worst_div = fmax(worst_div, fabs(div[i] - div_ref[i]));
        if (ndim == 2) {
          largest_dropped = fmax(largest_dropped, fabs(div[i] - div_3x[i]));
        }
      }
    }
  }
  TEST_CHECK(worst_div < 1.0e-8);
  TEST_MSG("divergence factor against differences along the grid: largest difference %g", worst_div);
  TEST_CHECK(largest_dropped > 1.0e-3);
  TEST_MSG("2x: largest part of the factor along the dropped coordinate %g", largest_dropped);

  // Flat space, spherical chart, (r, theta) grid.
  struct gkyl_chart_metric_ctx flat_ctx = {.chart = GKYL_CHART_SPH, .ndim = 2};
  // A Kerr black hole, spheroidal chart of its spin, (r, theta) grid.
  struct gkyl_chart_metric_ctx kerr_ctx = {
    .chart = GKYL_CHART_SPHEROIDAL,
    .chart_param = spin,
    .ndim = 2,
    .spacetime = spacetime,
  };
  double worst_flat = 0.0, worst_kerr = 0.0;
  for (int n = 0; n < 200; ++n) {
    double x[3];
    sample_point(GKYL_CHART_SPH, n, 0.8, 10.0, x);
    double r = x[0], sin_th = sin(x[1]), cos_th = cos(x[1]);
    double lapse[1], shift[3], metric[6], metric_inv[6], sqrt_det[1], div[3];
    gkyl_chart_eval_lapse(0.0, x, lapse, &flat_ctx);
    gkyl_chart_eval_shift(0.0, x, shift, &flat_ctx);
    gkyl_chart_eval_metric(0.0, x, metric, &flat_ctx);
    gkyl_chart_eval_metric_inv(0.0, x, metric_inv, &flat_ctx);
    gkyl_chart_eval_sqrt_det(0.0, x, sqrt_det, &flat_ctx);
    gkyl_chart_eval_div_metric_inv(0.0, x, div, &flat_ctx);
    double metric_ref[6] = {1.0, 0.0, 0.0, r * r, 0.0, r * r * sin_th * sin_th};
    double div_ref[3] = {2.0 / r, cos_th / (sin_th * r * r), 0.0};
    worst_flat = fmax(worst_flat, fabs(lapse[0] - 1.0));
    worst_flat = fmax(worst_flat, fabs(sqrt_det[0] / (r * r * sin_th) - 1.0));
    for (int i = 0; i < 3; ++i) {
      worst_flat = fmax(worst_flat, fabs(shift[i]));
      worst_flat = fmax(worst_flat, fabs(div[i] - div_ref[i]) * r);
    }
    for (int i = 0; i < 6; ++i) {
      worst_flat = fmax(worst_flat, fabs(metric[i] - metric_ref[i]) / (r * r));
    }
    worst_flat = fmax(worst_flat, fabs(metric_inv[0] - 1.0));
    worst_flat = fmax(worst_flat, fabs(metric_inv[3] * r * r - 1.0));
    worst_flat = fmax(worst_flat, fabs(metric_inv[5] * r * r * sin_th * sin_th - 1.0));

    // Volume element of spheroidal Kerr-Schild coordinates: rho^2 sin(theta) sqrt(1 + 2 M r/rho^2).
    double rho_sq = r * r + spin * spin * cos_th * cos_th;
    gkyl_chart_eval_sqrt_det(0.0, x, sqrt_det, &kerr_ctx);
    double sqrt_det_ref = rho_sq * sin_th * sqrt(1.0 + 2.0 * mass * r / rho_sq);
    worst_kerr = fmax(worst_kerr, fabs(sqrt_det[0] / sqrt_det_ref - 1.0));
  }
  TEST_CHECK(worst_flat < 1.0e-12);
  TEST_MSG("flat space in the spherical chart: largest error %g", worst_flat);
  TEST_CHECK(worst_kerr < 1.0e-12);
  TEST_MSG("volume element of Kerr in the spheroidal chart: largest error %g", worst_kerr);
  gkyl_gr_spacetime_release(spacetime);
}

// Directions of a caller that are not the coordinates of the chart in their order, and held
// coordinates: the completion of the named coordinates, the point of the chart, the metric in the
// order of the directions against the members of the metric in the order of the chart (equal:
// the same values in another order), the cylindrical chart with the angle second against the
// closed form of its metric, the sphere of radius 2, and the symmetry measure over the directions
// of a state, without the held ones.
static void
test_dirs(void)
{
  const int named[5][3] = {{0, 0, 0}, {0, 2, 0}, {1, 2, 0}, {2, 0, 0}, {1, 1, 0}};
  const int expected[5][3] = {{0, 1, 2}, {0, 2, 1}, {1, 2, 0}, {2, 0, 1}, {1, 0, 2}};
  for (int n = 0; n < 5; ++n) {
    int dirs[3];
    gkyl_chart_dirs(named[n], dirs);
    TEST_CHECK(dirs[0] == expected[n][0] && dirs[1] == expected[n][1] && dirs[2] == expected[n][2]);
  }

  // Kerr-Schild hole in the spheroidal chart on a grid of (r, phi): theta at pi/2.
  double mass = 1.0, spin = 0.9;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, mass, spin, 0.0, 0.0, 0.0);
  struct gkyl_chart_metric_ctx ctx = {
    .chart = GKYL_CHART_SPHEROIDAL,
    .chart_param = spin * mass,
    .ndim = 2,
    .spacetime = spacetime,
    .coords = {0, 2},
  };
  const int dirs[3] = {0, 2, 1};
  for (int n = 0; n < 200; ++n) {
    double x[3], x_ref[3];
    sample_point(GKYL_CHART_SPHEROIDAL, n, 1.2, 8.0, x_ref);
    x_ref[1] = 0.5 * M_PI;
    double xn[2] = {x_ref[0], x_ref[2]};
    gkyl_chart_coords(&ctx, xn, x);
    TEST_CHECK(x[0] == x_ref[0] && x[1] == x_ref[1] && x[2] == x_ref[2]);
    struct gkyl_gr_metric_point mp, mp_ref;
    gkyl_chart_metric_point_dirs(&ctx, 0.0, xn, &mp);
    gkyl_chart_metric_point(&ctx, 0.0, x_ref, &mp_ref);
    bool is_same = mp.lapse == mp_ref.lapse;
    for (int i = 0; i < 3; ++i) {
      is_same = is_same && mp.shift[i] == mp_ref.shift[dirs[i]];
      is_same = is_same && mp.dlapse[i] == mp_ref.dlapse[dirs[i]];
      for (int j = 0; j < 3; ++j) {
        is_same = is_same && mp.metric[i][j] == mp_ref.metric[dirs[i]][dirs[j]];
        is_same = is_same && mp.dshift[i][j] == mp_ref.dshift[dirs[i]][dirs[j]];
        for (int k = 0; k < 3; ++k) {
          is_same = is_same && mp.dmetric[k][i][j] == mp_ref.dmetric[dirs[k]][dirs[i]][dirs[j]];
        }
      }
    }
    TEST_CHECK(is_same);
    // A state of two directions on the equatorial surface depends on (r, phi) alone; one of three
    // directions is symmetric about the surface (theta - pi/2 -> pi/2 - theta).
    TEST_CHECK(gkyl_chart_symmetry_error_dirs(&ctx, 2, 0.0, xn) == 0.0);
    TEST_CHECK(gkyl_chart_symmetry_error_dirs(&ctx, 3, 0.0, xn) < 1.0e-12);
  }
  gkyl_gr_spacetime_release(spacetime);

  // The cylindrical chart with the angle second, on a grid of (r, phi, z): metric diag(1, r^2, 1).
  struct gkyl_chart_metric_ctx ctx_cyl = {.chart = GKYL_CHART_CYL, .ndim = 3, .coords = {0, 2}};
  double worst = 0.0;
  for (int n = 0; n < 200; ++n) {
    double x[3], x_cyl[3];
    sample_point(GKYL_CHART_CYL, n, 0.5, 4.0, x_cyl);
    x[0] = x_cyl[0];
    x[1] = x_cyl[2];
    x[2] = x_cyl[1];
    struct gkyl_gr_metric_point mp, mp_ref = {.lapse = 1.0};
    mp_ref.metric[0][0] = mp_ref.metric[2][2] = 1.0;
    mp_ref.metric[1][1] = x[0] * x[0];
    mp_ref.dmetric[0][1][1] = 2.0 * x[0];
    gkyl_chart_metric_point_dirs(&ctx_cyl, 0.0, x, &mp);
    worst = fmax(worst, max_rel_diff(&mp, &mp_ref));
  }
  TEST_CHECK(worst < 1.0e-15);
  TEST_MSG("cylindrical chart with the angle second against its closed form: %g", worst);

  // The sphere of radius 2 on a grid of (theta, phi): the metric of its surface is
  // diag(4, 4 sin^2(theta)); the radius is not a direction of a state of two directions, and a
  // state of three directions drops the derivatives along it, which is held.
  struct gkyl_chart_metric_ctx ctx_sphere = {
    .chart = GKYL_CHART_SPH,
    .ndim = 2,
    .coords = {1, 2},
    .is_held = {true, false, false},
    .held = {2.0, 0.0, 0.0},
  };
  worst = 0.0;
  for (int n = 0; n < 200; ++n) {
    double x[3];
    sample_point(GKYL_CHART_SPH, n, 1.0, 1.0, x);
    double xn[2] = {x[1], x[2]}, sin_th = sin(x[1]);
    struct gkyl_gr_metric_point mp;
    gkyl_chart_metric_point_dirs(&ctx_sphere, 0.0, xn, &mp);
    worst = fmax(worst, fabs(mp.metric[0][0] - 4.0) / 4.0);
    worst = fmax(worst, fabs(mp.metric[1][1] - 4.0 * sin_th * sin_th) / 4.0);
    worst = fmax(worst, fabs(mp.metric[0][1]) / 4.0);
    worst = fmax(worst, fabs(mp.dmetric[0][1][1] - 8.0 * sin_th * cos(x[1])) / 4.0);
    TEST_CHECK(gkyl_chart_symmetry_error_dirs(&ctx_sphere, 2, 0.0, xn) == 0.0);
    TEST_CHECK(gkyl_chart_symmetry_error_dirs(&ctx_sphere, 3, 0.0, xn) == 0.0);
  }
  TEST_CHECK(worst < 1.0e-14);
  TEST_MSG("surface of the sphere of radius 2: %g", worst);
}

// The coordinates of a chart from the Cartesian-like ones, against the point that gave them, and
// the angles of points the chart leaves without one.
static void
test_from_cart(void)
{
  double a_sph = 0.7;
  enum gkyl_chart_kind charts[4] = {
    GKYL_CHART_CART, GKYL_CHART_CYL, GKYL_CHART_SPH, GKYL_CHART_SPHEROIDAL
  };
  for (int c = 0; c < 4; ++c) {
    double worst = 0.0;
    for (int n = 0; n < 500; ++n) {
      double x[3], x_back[3], x_cart[3], jac[3][3], jac_inv[3][3], hess[3][3][3];
      sample_point(charts[c], n, 0.05, 3.0, x);
      gkyl_chart_to_cart(charts[c], a_sph, x, x_cart, jac, jac_inv, hess);
      gkyl_chart_from_cart(charts[c], a_sph, x_cart, x_back);
      for (int i = 0; i < 3; ++i) {
        // Angles agree up to a turn.
        double diff = x_back[i] - x[i];
        if (charts[c] != GKYL_CHART_CART && i == 2) {
          diff = remainder(diff, 2.0 * M_PI);
        }
        worst = fmax(worst, fabs(diff));
      }
    }
    TEST_CHECK(worst < 1.0e-13);
    TEST_MSG("chart %d, coordinates from the Cartesian-like ones: %g", c, worst);
  }

  double x[3];
  gkyl_chart_from_cart(GKYL_CHART_CYL, 0.0, (double[3]){0.0, 0.0, 1.5}, x);
  TEST_CHECK(x[0] == 0.0 && x[1] == 1.5 && x[2] == 0.0);
  gkyl_chart_from_cart(GKYL_CHART_SPH, 0.0, (double[3]){0.0, 0.0, 0.0}, x);
  TEST_CHECK(x[0] == 0.0 && x[1] == 0.0 && x[2] == 0.0);
  gkyl_chart_from_cart(GKYL_CHART_SPHEROIDAL, a_sph, (double[3]){0.0, 0.0, -1.5}, x);
  TEST_CHECK(x[0] == 1.5 && x[1] == M_PI && x[2] == 0.0);
}

TEST_LIST = {
  {"flat", test_flat},
  {"cart", test_cart},
  {"schwarzschild", test_schwarzschild},
  {"kerr_spheroidal", test_kerr_spheroidal},
  {"kerr_derivatives", test_kerr_derivatives},
  {"axis", test_axis},
  {"symmetry", test_symmetry},
  {"eval", test_eval},
  {"dirs", test_dirs},
  {"from_cart", test_from_cart},
  {NULL, NULL}
};

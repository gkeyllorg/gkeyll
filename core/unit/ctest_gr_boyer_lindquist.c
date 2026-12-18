#include <acutest.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_chart.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_boyer_lindquist.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_spacetime.h>

// Point n of a sample of the exterior of a hole of mass `mass` and spin `spin`, in the spheroidal
// chart: radius between 1.15 times that of the horizon and 12 mass, away from the axis.
static void
sample_point(int n, double mass, double spin, double *sph)
{
  double rad_min = 1.15 * mass * (1.0 + sqrt(1.0 - spin * spin));
  sph[0] = rad_min + (12.0 * mass - rad_min) * fmod(n * 0.6180339887, 1.0);
  sph[1] = 0.2 + 2.7 * fmod(n * 0.7548776662, 1.0);
  sph[2] = -3.1 + 6.2 * fmod(n * 0.5698402910, 1.0);
}

// The Kerr metric in Boyer-Lindquist coordinates: lapse, beta^phi, gamma_rr, gamma_theta theta and
// gamma_phi phi at (r, theta).
static void
kerr_closed_form(double mass, double mspin, double rad, double theta, double *out)
{
  double sin_sq = sin(theta) * sin(theta), cos_sq = cos(theta) * cos(theta);
  double sum = rad * rad + mspin * mspin;
  double sigma = rad * rad + mspin * mspin * cos_sq;
  double delta = sum - 2.0 * mass * rad;
  double area = sum * sum - mspin * mspin * delta * sin_sq;
  out[0] = sqrt(sigma * delta / area);
  out[1] = -2.0 * mass * mspin * rad / area;
  out[2] = sigma / delta;
  out[3] = sigma;
  out[4] = area * sin_sq / sigma;
}

// The closed form as a metric point of the coordinates (r, theta, phi), its derivatives by
// fourth-order central differences with a step in r that scales with the distance to the horizon.
static void
kerr_closed_form_point(double mass, double mspin, const double *x, struct gkyl_gr_metric_point *ref)
{
  double val[5];
  kerr_closed_form(mass, mspin, x[0], x[1], val);
  *ref = (struct gkyl_gr_metric_point){.lapse = val[0]};
  ref->shift[2] = val[1];
  for (int i = 0; i < 3; ++i) {
    ref->metric[i][i] = val[2 + i];
  }
  double rad_horizon = mass + sqrt(mass * mass - mspin * mspin);
  for (int k = 0; k < 2; ++k) {
    double step = k == 0 ? 1.0e-3 * (x[0] - rad_horizon) : 1.0e-3;
    double pts[4][5], weight[4] = {1.0, -8.0, 8.0, -1.0};
    for (int s = 0; s < 4; ++s) {
      double off = (s < 2 ? s - 2 : s - 1) * step;
      kerr_closed_form(
        mass, mspin, x[0] + (k == 0 ? off : 0.0), x[1] + (k == 1 ? off : 0.0), pts[s]
      );
    }
    double der[5] = {0.0};
    for (int m = 0; m < 5; ++m) {
      for (int s = 0; s < 4; ++s) {
        der[m] += weight[s] * pts[s][m] / (12.0 * step);
      }
    }
    ref->dlapse[k] = der[0];
    ref->dshift[k][2] = der[1];
    for (int i = 0; i < 3; ++i) {
      ref->dmetric[k][i][i] = der[2 + i];
    }
  }
}

// Largest differences of the values and of the derivatives of two metric points, with components
// in orthonormal measure (scale: lengths of the coordinate vectors) and derivatives per len[k].
static void
metric_point_diff(
  const struct gkyl_gr_metric_point *mp, const struct gkyl_gr_metric_point *ref,
  const double *scale, const double *len, double *worst_val, double *worst_der
)
{
  *worst_val = fmax(*worst_val, fabs(mp->lapse - ref->lapse));
  for (int k = 0; k < 3; ++k) {
    *worst_val = fmax(*worst_val, fabs(mp->shift[k] - ref->shift[k]) * scale[k]);
    *worst_der = fmax(*worst_der, fabs(mp->dlapse[k] - ref->dlapse[k]) * len[k]);
    for (int i = 0; i < 3; ++i) {
      *worst_val =
        fmax(*worst_val, fabs(mp->metric[k][i] - ref->metric[k][i]) / (scale[k] * scale[i]));
      *worst_der = fmax(*worst_der, fabs(mp->dshift[k][i] - ref->dshift[k][i]) * scale[i] * len[k]);
      for (int j = 0; j < 3; ++j) {
        *worst_der = fmax(
          *worst_der,
          fabs(mp->dmetric[k][i][j] - ref->dmetric[k][i][j]) * len[k] / (scale[i] * scale[j])
        );
      }
    }
  }
}

// The metric of the object, taken to the spheroidal chart with parameter a, against the closed
// forms of Boyer-Lindquist coordinates and their derivatives.
static void
test_closed_form(void)
{
  double mass = 1.3, spins[4] = {0.0, 0.5, -0.7, 0.95};
  for (int s = 0; s < 4; ++s) {
    double mspin = mass * spins[s];
    struct gkyl_gr_spacetime *spacetime =
      gkyl_gr_boyer_lindquist_new(false, mass, spins[s], 0.0, 0.0, 0.0);
    struct gkyl_chart_metric_ctx ctx = {
      .chart = GKYL_CHART_SPHEROIDAL,
      .chart_param = mspin,
      .ndim = 3,
      .spacetime = spacetime,
    };
    double worst_val = 0.0, worst_der = 0.0;
    for (int n = 0; n < 500; ++n) {
      double x[3];
      sample_point(n, mass, spins[s], x);
      struct gkyl_gr_metric_point mp, ref;
      gkyl_chart_metric_point(&ctx, 0.0, x, &mp);
      kerr_closed_form_point(mass, mspin, x, &ref);
      double scale[3] = {sqrt(ref.metric[0][0]), sqrt(ref.metric[1][1]), sqrt(ref.metric[2][2])};
      double len[3] = {mass, 1.0, 1.0};
      metric_point_diff(&mp, &ref, scale, len, &worst_val, &worst_der);
    }
    TEST_CHECK(worst_val < 1.0e-13);
    TEST_MSG(
      "spin %g, metric in the spheroidal chart against the closed form: %g", spins[s], worst_val
    );
    TEST_CHECK(worst_der < 1.0e-9);
    TEST_MSG("spin %g, derivatives against those of the closed form: %g", spins[s], worst_der);
    gkyl_gr_spacetime_release(spacetime);
  }
}

// Without spin: the Cartesian-like form of Schwarzschild coordinates, alpha = sqrt(f) and
// gamma_ij = delta_ij + (1 / f - 1) n_i n_j with f = 1 - 2 M / r and n_i = X^i / r.
static void
test_schwarzschild(void)
{
  double mass = 1.3;
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_boyer_lindquist_new(false, mass, 0.0, 0.0, 0.0, 0.0);
  double worst = 0.0;
  for (int n = 0; n < 500; ++n) {
    double sph[3];
    sample_point(n, mass, 0.0, sph);
    double normal[3] = {sin(sph[1]) * cos(sph[2]), sin(sph[1]) * sin(sph[2]), cos(sph[1])};
    double fac = 1.0 - 2.0 * mass / sph[0];
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(
      spacetime, 0.0, sph[0] * normal[0], sph[0] * normal[1], sph[0] * normal[2], &mp
    );
    worst = fmax(worst, fabs(mp.lapse - sqrt(fac)));
    for (int i = 0; i < 3; ++i) {
      worst = fmax(worst, fabs(mp.shift[i]));
      for (int j = 0; j < 3; ++j) {
        double ref = (i == j ? 1.0 : 0.0) + (1.0 / fac - 1.0) * normal[i] * normal[j];
        worst = fmax(worst, fabs(mp.metric[i][j] - ref) * fac);
      }
    }
  }
  TEST_CHECK(worst < 1.0e-14);
  TEST_MSG("metric without spin against Schwarzschild coordinates: %g", worst);
  gkyl_gr_spacetime_release(spacetime);
}

// Without spin, out to 10^4 M: the derivatives of the lapse and of the metric against those of
// the closed form, d_k alpha = M n_k / (r^2 alpha) and the derivative of (1 / f - 1) n_i n_j, in
// units of their size M / r^2.
static void
test_far(void)
{
  double mass = 1.3;
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_boyer_lindquist_new(false, mass, 0.0, 0.0, 0.0, 0.0);
  double worst = 0.0;
  for (int n = 0; n < 500; ++n) {
    double sph[3];
    sample_point(n, mass, 0.0, sph);
    double rad = mass * pow(10.0, 1.0 + 3.0 * fmod(n * 0.6180339887, 1.0));
    double normal[3] = {sin(sph[1]) * cos(sph[2]), sin(sph[1]) * sin(sph[2]), cos(sph[1])};
    double radial = 2.0 * mass / (rad - 2.0 * mass);
    double dradial = -2.0 * mass / ((rad - 2.0 * mass) * (rad - 2.0 * mass));
    double size = mass / (rad * rad);
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(
      spacetime, 0.0, rad * normal[0], rad * normal[1], rad * normal[2], &mp
    );
    for (int k = 0; k < 3; ++k) {
      worst = fmax(worst, fabs(mp.dlapse[k] - size * normal[k] / mp.lapse) / size);
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          double dnormal_i = ((k == i ? 1.0 : 0.0) - normal[k] * normal[i]) / rad;
          double dnormal_j = ((k == j ? 1.0 : 0.0) - normal[k] * normal[j]) / rad;
          double ref = dradial * normal[k] * normal[i] * normal[j] +
                       radial * (dnormal_i * normal[j] + normal[i] * dnormal_j);
          worst = fmax(worst, fabs(mp.dmetric[k][i][j] - ref) / size);
        }
      }
    }
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("derivatives out to 10^4 M, in units of M / r^2: %g", worst);
  gkyl_gr_spacetime_release(spacetime);
}

// On the axis of the hole, where the spheroidal chart is singular: alpha^2 = Delta / (r^2 + a^2),
// no shift, gamma = diag(1, 1, (r^2 + a^2) / Delta), and derivatives against central differences.
static void
test_axis(void)
{
  double mass = 0.9, spin = 0.8, mspin = mass * spin;
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_boyer_lindquist_new(false, mass, spin, 0.0, 0.0, 0.0);
  double worst = 0.0, worst_der = 0.0;
  for (int n = 0; n < 40; ++n) {
    double x[3] = {0.0, 0.0, (n % 2 == 0 ? 1.0 : -1.0) * mass * (2.0 + 0.25 * n)};
    double sum = x[2] * x[2] + mspin * mspin, delta = sum - 2.0 * mass * fabs(x[2]);
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, x[0], x[1], x[2], &mp);
    worst = fmax(worst, fabs(mp.lapse - sqrt(delta / sum)));
    for (int i = 0; i < 3; ++i) {
      worst = fmax(worst, fabs(mp.shift[i]));
      for (int j = 0; j < 3; ++j) {
        double ref = i != j ? 0.0 : (i == 2 ? sum / delta : 1.0);
        worst = fmax(worst, fabs(mp.metric[i][j] - ref));
      }
    }
    for (int k = 0; k < 3; ++k) {
      double step = 1.0e-5 * mass, xp[3] = {x[0], x[1], x[2]}, xm[3] = {x[0], x[1], x[2]};
      xp[k] += step;
      xm[k] -= step;
      struct gkyl_gr_metric_point mpp, mpm;
      gkyl_gr_spacetime_metric_point(spacetime, 0.0, xp[0], xp[1], xp[2], &mpp);
      gkyl_gr_spacetime_metric_point(spacetime, 0.0, xm[0], xm[1], xm[2], &mpm);
      worst_der =
        fmax(worst_der, fabs(mp.dlapse[k] - (mpp.lapse - mpm.lapse) / (2.0 * step)) * mass);
      for (int i = 0; i < 3; ++i) {
        double dshift = (mpp.shift[i] - mpm.shift[i]) / (2.0 * step);
        worst_der = fmax(worst_der, fabs(mp.dshift[k][i] - dshift) * mass);
        for (int j = 0; j < 3; ++j) {
          double dmetric = (mpp.metric[i][j] - mpm.metric[i][j]) / (2.0 * step);
          worst_der = fmax(worst_der, fabs(mp.dmetric[k][i][j] - dmetric) * mass);
        }
      }
    }
  }
  TEST_CHECK(worst < 1.0e-14);
  TEST_MSG("metric on the axis against its closed form: %g", worst);
  TEST_CHECK(worst_der < 1.0e-7);
  TEST_MSG("derivatives on the axis against central differences: %g", worst_der);
  gkyl_gr_spacetime_release(spacetime);
}

// The scalars of the Killing vectors, g_tt, g_t phi and g_phi phi, and sqrt(-g) = Sigma sin(theta)
// of the spheroidal chart, against those of the Kerr-Schild object at the same (r, theta).
static void
test_kerr_schild(void)
{
  double mass = 1.1, spins[3] = {0.0, 0.6, 0.95};
  for (int s = 0; s < 3; ++s) {
    double mspin = mass * spins[s];
    struct gkyl_gr_spacetime *spacetimes[2] = {
      gkyl_gr_boyer_lindquist_new(false, mass, spins[s], 0.0, 0.0, 0.0),
      gkyl_gr_blackhole_new(false, mass, spins[s], 0.0, 0.0, 0.0)
    };
    double worst = 0.0, worst_det = 0.0;
    for (int n = 0; n < 500; ++n) {
      double x[3], scalars[2][3];
      sample_point(n, mass, spins[s], x);
      double sigma = x[0] * x[0] + mspin * mspin * cos(x[1]) * cos(x[1]);
      double len_phi = sqrt(x[0] * x[0] + mspin * mspin) * sin(x[1]);
      for (int c = 0; c < 2; ++c) {
        struct gkyl_chart_metric_ctx ctx = {
          .chart = GKYL_CHART_SPHEROIDAL,
          .chart_param = mspin,
          .ndim = 3,
          .spacetime = spacetimes[c],
        };
        struct gkyl_gr_metric_point mp;
        gkyl_chart_metric_point(&ctx, 0.0, x, &mp);
        double cov_shift[3] = {0.0}, inv[3][3];
        for (int i = 0; i < 3; ++i) {
          for (int j = 0; j < 3; ++j) {
            cov_shift[i] += mp.metric[i][j] * mp.shift[j];
          }
        }
        scalars[c][0] = -mp.lapse * mp.lapse;
        for (int i = 0; i < 3; ++i) {
          scalars[c][0] += cov_shift[i] * mp.shift[i];
        }
        scalars[c][1] = cov_shift[2] / len_phi;
        scalars[c][2] = mp.metric[2][2] / (len_phi * len_phi);
        double sqrt_det = mp.lapse * sqrt(gkyl_gr_metric_point_inv(&mp, inv));
        worst_det = fmax(worst_det, fabs(sqrt_det / (sigma * sin(x[1])) - 1.0));
      }
      for (int m = 0; m < 3; ++m) {
        worst = fmax(worst, fabs(scalars[0][m] - scalars[1][m]));
      }
    }
    TEST_CHECK(worst < 1.0e-13);
    TEST_MSG("spin %g, g_tt, g_t phi and g_phi phi against Kerr-Schild: %g", spins[s], worst);
    TEST_CHECK(worst_det < 1.0e-13);
    TEST_MSG("spin %g, sqrt(-g) against Sigma sin(theta): %g", spins[s], worst_det);
    gkyl_gr_spacetime_release(spacetimes[0]);
    gkyl_gr_spacetime_release(spacetimes[1]);
  }
}

// The metric point of the object against its lapse, shift and spatial metric functions, its
// derivatives against central differences, and the excision region, for a spinning hole off the
// origin.
static void
test_interface(void)
{
  double mass = 0.8, spin = 0.7, pos[3] = {0.3, -0.2, 0.5};
  double rad_horizon = mass * (1.0 + sqrt(1.0 - spin * spin));
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_boyer_lindquist_new(false, mass, spin, pos[0], pos[1], pos[2]);
  struct gkyl_gr_spacetime *spacetime_wide =
    gkyl_gr_boyer_lindquist_inew(&(struct gkyl_gr_boyer_lindquist_inp){
      .mass = mass,
      .spin = spin,
      .pos_x = pos[0],
      .pos_y = pos[1],
      .pos_z = pos[2],
      .excision_radius = 13.0 * mass,
    });
  double **metric = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; ++i) {
    metric[i] = gkyl_malloc(sizeof(double[3]));
  }
  double *shift = gkyl_malloc(sizeof(double[3]));
  double worst = 0.0, worst_der = 0.0;
  for (int n = 0; n < 200; ++n) {
    double sph[3], rel[3], jac[3][3], jac_inv[3][3], hess[3][3][3];
    sample_point(n, mass, spin, sph);
    gkyl_chart_to_cart(GKYL_CHART_SPHEROIDAL, mass * spin, sph, rel, jac, jac_inv, hess);
    double x[3] = {pos[0] + rel[0], pos[1] + rel[1], pos[2] + rel[2]};
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, x[0], x[1], x[2], &mp);
    double lapse;
    spacetime->lapse_function_func(spacetime, 0.0, x[0], x[1], x[2], &lapse);
    spacetime->shift_vector_func(spacetime, 0.0, x[0], x[1], x[2], &shift);
    spacetime->spatial_metric_tensor_func(spacetime, 0.0, x[0], x[1], x[2], &metric);
    worst = fmax(worst, fabs(mp.lapse - lapse));
    for (int i = 0; i < 3; ++i) {
      worst = fmax(worst, fabs(mp.shift[i] - shift[i]));
      for (int j = 0; j < 3; ++j) {
        worst = fmax(worst, fabs(mp.metric[i][j] - metric[i][j]));
      }
    }
    double scale = fmax(mp.metric[0][0], fmax(mp.metric[1][1], mp.metric[2][2]));
    for (int k = 0; k < 3; ++k) {
      double step = 1.0e-5 * (sph[0] - rad_horizon);
      double xp[3] = {x[0], x[1], x[2]}, xm[3] = {x[0], x[1], x[2]};
      xp[k] += step;
      xm[k] -= step;
      struct gkyl_gr_metric_point mpp, mpm;
      gkyl_gr_spacetime_metric_point(spacetime, 0.0, xp[0], xp[1], xp[2], &mpp);
      gkyl_gr_spacetime_metric_point(spacetime, 0.0, xm[0], xm[1], xm[2], &mpm);
      double len = sph[0] - rad_horizon;
      worst_der =
        fmax(worst_der, fabs(mp.dlapse[k] - (mpp.lapse - mpm.lapse) / (2.0 * step)) * len);
      for (int i = 0; i < 3; ++i) {
        double dshift = (mpp.shift[i] - mpm.shift[i]) / (2.0 * step);
        worst_der = fmax(worst_der, fabs(mp.dshift[k][i] - dshift) * len);
        for (int j = 0; j < 3; ++j) {
          double dmetric = (mpp.metric[i][j] - mpm.metric[i][j]) / (2.0 * step);
          worst_der = fmax(worst_der, fabs(mp.dmetric[k][i][j] - dmetric) * len / scale);
        }
      }
    }
    // The same angles at 0.95 of the radius of the horizon.
    double sph_in[3] = {0.95 * rad_horizon, sph[1], sph[2]}, rel_in[3];
    gkyl_chart_to_cart(GKYL_CHART_SPHEROIDAL, mass * spin, sph_in, rel_in, jac, jac_inv, hess);
    bool is_inside, is_outside, is_inside_wide;
    spacetime->excision_region_func(spacetime, 0.0, x[0], x[1], x[2], &is_outside);
    spacetime->excision_region_func(
      spacetime, 0.0, pos[0] + rel_in[0], pos[1] + rel_in[1], pos[2] + rel_in[2], &is_inside
    );
    spacetime_wide->excision_region_func(spacetime_wide, 0.0, x[0], x[1], x[2], &is_inside_wide);
    TEST_CHECK(is_inside && !is_outside && is_inside_wide);
  }
  TEST_CHECK(worst == 0.0);
  TEST_MSG("metric point against the lapse, shift and metric functions: %g", worst);
  TEST_CHECK(worst_der < 1.0e-8);
  TEST_MSG("derivatives against central differences: %g", worst_der);
  for (int i = 0; i < 3; ++i) {
    gkyl_free(metric[i]);
  }
  gkyl_free(metric);
  gkyl_free(shift);
  gkyl_gr_spacetime_release(spacetime);
  gkyl_gr_spacetime_release(spacetime_wide);
}

TEST_LIST = {
  {"closed_form", test_closed_form},
  {"schwarzschild", test_schwarzschild},
  {"far", test_far},
  {"axis", test_axis},
  {"kerr_schild", test_kerr_schild},
  {"interface", test_interface},
  {NULL, NULL}
};

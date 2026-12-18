#include <acutest.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_chart.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_schwarzschild.h>
#include <gkyl_gr_spacetime.h>

// Point n of a sample of the exterior of a hole of mass `mass` at `pos`: radius in (2.2, 12) mass,
// away from the axis of the spherical chart.
static void
sample_point(int n, double mass, double *sph)
{
  sph[0] = mass * (2.2 + 9.8 * fmod(n * 0.6180339887, 1.0));
  sph[1] = 0.2 + 2.7 * fmod(n * 0.7548776662, 1.0);
  sph[2] = 6.2 * fmod(n * 0.5698402910, 1.0);
}

// The metric of the object, taken to the spherical chart, against the closed forms of
// Schwarzschild coordinates: alpha = sqrt(f), no shift, gamma = diag(1 / f, r^2,
// r^2 sin^2(theta)), f = 1 - 2 M / r, and their derivatives.
static void
test_closed_form(void)
{
  double mass = 1.3;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_schwarzschild_new(false, mass, 0.0, 0.0, 0.0);
  struct gkyl_chart_metric_ctx ctx = {.chart = GKYL_CHART_SPH, .ndim = 3, .spacetime = spacetime};
  double worst = 0.0;
  for (int n = 0; n < 500; ++n) {
    double x[3];
    sample_point(n, mass, x);
    double rad = x[0], sin_th = sin(x[1]), cos_th = cos(x[1]);
    double fac = 1.0 - 2.0 * mass / rad, dfac = 2.0 * mass / (rad * rad);
    struct gkyl_gr_metric_point mp, ref = {.lapse = sqrt(fac)};
    gkyl_chart_metric_point(&ctx, 0.0, x, &mp);
    ref.metric[0][0] = 1.0 / fac;
    ref.metric[1][1] = rad * rad;
    ref.metric[2][2] = rad * rad * sin_th * sin_th;
    ref.dlapse[0] = 0.5 * dfac / sqrt(fac);
    ref.dmetric[0][0][0] = -dfac / (fac * fac);
    ref.dmetric[0][1][1] = 2.0 * rad;
    ref.dmetric[0][2][2] = 2.0 * rad * sin_th * sin_th;
    ref.dmetric[1][2][2] = 2.0 * rad * rad * sin_th * cos_th;
    // Members in orthonormal measure: lengths in units of the mass.
    double scale[3] = {sqrt(ref.metric[0][0]), rad, rad * sin_th};
    worst = fmax(worst, fabs(mp.lapse - ref.lapse));
    for (int k = 0; k < 3; ++k) {
      double len = k == 0 ? mass : 1.0;
      worst = fmax(worst, fabs(mp.shift[k]) * scale[k]);
      worst = fmax(worst, fabs(mp.dlapse[k] - ref.dlapse[k]) * len);
      for (int i = 0; i < 3; ++i) {
        worst = fmax(worst, fabs(mp.metric[k][i] - ref.metric[k][i]) / (scale[k] * scale[i]));
        worst = fmax(worst, fabs(mp.dshift[k][i]) * scale[i] * len);
        for (int j = 0; j < 3; ++j) {
          worst = fmax(
            worst, fabs(mp.dmetric[k][i][j] - ref.dmetric[k][i][j]) * len / (scale[i] * scale[j])
          );
        }
      }
    }
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("metric in the spherical chart against Schwarzschild coordinates: %g", worst);
  gkyl_gr_spacetime_release(spacetime);
}

// The metric point of the object against its lapse, shift and spatial metric functions, its
// derivatives against central differences, and the excision region, for a hole off the origin.
static void
test_interface(void)
{
  double mass = 0.8, pos[3] = {0.3, -0.2, 0.5};
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_schwarzschild_new(false, mass, pos[0], pos[1], pos[2]);
  double **metric = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; ++i) {
    metric[i] = gkyl_malloc(sizeof(double[3]));
  }
  double *shift = gkyl_malloc(sizeof(double[3]));
  double worst = 0.0, worst_der = 0.0;
  for (int n = 0; n < 200; ++n) {
    double sph[3];
    sample_point(n, mass, sph);
    double x[3] = {
      pos[0] + sph[0] * sin(sph[1]) * cos(sph[2]), pos[1] + sph[0] * sin(sph[1]) * sin(sph[2]),
      pos[2] + sph[0] * cos(sph[1])
    };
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
        worst = fmax(worst, fabs(mp.metric[i][j] - metric[i][j]) / fabs(mp.metric[i][i]));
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
        for (int j = 0; j < 3; ++j) {
          double diff = (mpp.metric[i][j] - mpm.metric[i][j]) / (2.0 * step);
          worst_der = fmax(worst_der, fabs(mp.dmetric[k][i][j] - diff) * mass);
        }
      }
    }
    bool is_inside, is_outside;
    double in_fac = 1.9 * mass / sph[0];
    spacetime->excision_region_func(spacetime, 0.0, x[0], x[1], x[2], &is_outside);
    spacetime->excision_region_func(
      spacetime, 0.0, pos[0] + in_fac * (x[0] - pos[0]), pos[1] + in_fac * (x[1] - pos[1]),
      pos[2] + in_fac * (x[2] - pos[2]), &is_inside
    );
    TEST_CHECK(is_inside && !is_outside);
  }
  TEST_CHECK(worst < 1.0e-14);
  TEST_MSG("metric point against the lapse, shift and metric functions: %g", worst);
  TEST_CHECK(worst_der < 1.0e-6);
  TEST_MSG("derivatives against central differences: %g", worst_der);
  for (int i = 0; i < 3; ++i) {
    gkyl_free(metric[i]);
  }
  gkyl_free(metric);
  gkyl_free(shift);
  gkyl_gr_spacetime_release(spacetime);
}

TEST_LIST = {{"closed_form", test_closed_form}, {"interface", test_interface}, {NULL, NULL}};

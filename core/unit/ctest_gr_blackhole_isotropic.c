#include <acutest.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_chart.h>
#include <gkyl_gr_blackhole_isotropic.h>
#include <gkyl_gr_boyer_lindquist.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_spacetime.h>

// Point n of a sample of the exterior of a hole of mass `mass` and spin `spin`, in the spherical
// chart of the quasi-isotropic coordinates: radius between 1.3 times that of the horizon (floored
// at 0.1 mass) and 12 mass, away from the axis.
static void
sample_point(int n, double mass, double spin, double *sph)
{
  double rad_min = fmax(0.65 * mass * sqrt(1.0 - spin * spin), 0.1 * mass);
  sph[0] = rad_min + (12.0 * mass - rad_min) * fmod(n * 0.6180339887, 1.0);
  sph[1] = 0.2 + 2.7 * fmod(n * 0.7548776662, 1.0);
  sph[2] = -3.1 + 6.2 * fmod(n * 0.5698402910, 1.0);
}

// Boyer-Lindquist radius of the quasi-isotropic radius iso_rad, with its first two derivatives.
static double
boyer_lindquist_rad(double mass, double mspin, double iso_rad, double *drad, double *ddrad)
{
  double horizon_sq = 0.25 * (mass * mass - mspin * mspin);
  *drad = 1.0 - horizon_sq / (iso_rad * iso_rad);
  *ddrad = 2.0 * horizon_sq / (iso_rad * iso_rad * iso_rad);
  return iso_rad + mass + horizon_sq / iso_rad;
}

// The metric of the object in the spherical chart (rho, theta, phi) against the metric of the
// Boyer-Lindquist object in its spheroidal chart (r, theta, phi) at r(rho), pulled back through
// r(rho): the same lapse, beta^phi, gamma_theta theta and gamma_phi phi, and
// gamma_rho rho = gamma_rr (dr/drho)^2 = Sigma / rho^2.
static void
test_boyer_lindquist(void)
{
  double mass = 1.2, spins[4] = {0.0, 0.5, -0.7, 0.95};
  for (int s = 0; s < 4; ++s) {
    double mspin = mass * spins[s];
    struct gkyl_gr_spacetime *spacetime =
      gkyl_gr_blackhole_isotropic_new(false, mass, spins[s], 0.0, 0.0, 0.0);
    struct gkyl_gr_spacetime *spacetime_ref =
      gkyl_gr_boyer_lindquist_new(false, mass, spins[s], 0.0, 0.0, 0.0);
    struct gkyl_chart_metric_ctx ctx = {.chart = GKYL_CHART_SPH, .ndim = 3, .spacetime = spacetime};
    struct gkyl_chart_metric_ctx ctx_ref = {
      .chart = GKYL_CHART_SPHEROIDAL,
      .chart_param = mspin,
      .ndim = 3,
      .spacetime = spacetime_ref,
    };
    double worst_val = 0.0, worst_der = 0.0, worst_conf = 0.0;
    for (int n = 0; n < 500; ++n) {
      double x[3], drad, ddrad;
      sample_point(n, mass, spins[s], x);
      double x_ref[3] = {boyer_lindquist_rad(mass, mspin, x[0], &drad, &ddrad), x[1], x[2]};
      struct gkyl_gr_metric_point mp, mp_ref, ref;
      gkyl_chart_metric_point(&ctx, 0.0, x, &mp);
      gkyl_chart_metric_point(&ctx_ref, 0.0, x_ref, &mp_ref);

      // Components along r take one factor dr/drho each; so do derivatives along r.
      double fac[3] = {drad, 1.0, 1.0};
      ref.lapse = mp_ref.lapse;
      for (int i = 0; i < 3; ++i) {
        ref.shift[i] = mp_ref.shift[i] / fac[i];
        for (int j = 0; j < 3; ++j) {
          ref.metric[i][j] = mp_ref.metric[i][j] * fac[i] * fac[j];
        }
      }
      for (int k = 0; k < 3; ++k) {
        ref.dlapse[k] = mp_ref.dlapse[k] * fac[k];
        for (int i = 0; i < 3; ++i) {
          ref.dshift[k][i] = mp_ref.dshift[k][i] * fac[k] / fac[i];
          for (int j = 0; j < 3; ++j) {
            ref.dmetric[k][i][j] = mp_ref.dmetric[k][i][j] * fac[k] * fac[i] * fac[j];
          }
        }
      }
      // The derivative of dr/drho along rho.
      for (int i = 0; i < 3; ++i) {
        ref.dshift[0][0] -= i == 0 ? mp_ref.shift[0] * ddrad / (drad * drad) : 0.0;
        ref.dmetric[0][0][i] += mp_ref.metric[0][i] * ddrad * fac[i];
        ref.dmetric[0][i][0] += mp_ref.metric[i][0] * ddrad * fac[i];
      }

      double scale[3] = {sqrt(ref.metric[0][0]), sqrt(ref.metric[1][1]), sqrt(ref.metric[2][2])};
      worst_val = fmax(worst_val, fabs(mp.lapse - ref.lapse));
      for (int k = 0; k < 3; ++k) {
        double len = k == 0 ? mass : 1.0;
        worst_val = fmax(worst_val, fabs(mp.shift[k] - ref.shift[k]) * scale[k]);
        worst_der = fmax(worst_der, fabs(mp.dlapse[k] - ref.dlapse[k]) * len);
        for (int i = 0; i < 3; ++i) {
          worst_val =
            fmax(worst_val, fabs(mp.metric[k][i] - ref.metric[k][i]) / (scale[k] * scale[i]));
          worst_der = fmax(worst_der, fabs(mp.dshift[k][i] - ref.dshift[k][i]) * scale[i] * len);
          for (int j = 0; j < 3; ++j) {
            worst_der = fmax(
              worst_der,
              fabs(mp.dmetric[k][i][j] - ref.dmetric[k][i][j]) * len / (scale[i] * scale[j])
            );
          }
        }
      }
      double sigma = x_ref[0] * x_ref[0] + mspin * mspin * cos(x[1]) * cos(x[1]);
      worst_conf = fmax(worst_conf, fabs(mp.metric[0][0] * x[0] * x[0] / sigma - 1.0));
    }
    TEST_CHECK(worst_val < 1.0e-12);
    TEST_MSG("spin %g, metric against the Boyer-Lindquist one at r(rho): %g", spins[s], worst_val);
    TEST_CHECK(worst_der < 1.0e-11);
    TEST_MSG("spin %g, derivatives against the Boyer-Lindquist ones: %g", spins[s], worst_der);
    TEST_CHECK(worst_conf < 1.0e-13);
    TEST_MSG("spin %g, gamma_rho rho against Sigma / rho^2: %g", spins[s], worst_conf);
    gkyl_gr_spacetime_release(spacetime);
    gkyl_gr_spacetime_release(spacetime_ref);
  }
}

// Without spin, on both sides of the horizon rho = M / 2: alpha = (1 - M / (2 rho)) /
// (1 + M / (2 rho)), no shift and gamma_ij = (1 + M / (2 rho))^4 delta_ij.
static void
test_schwarzschild(void)
{
  double mass = 1.3;
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_isotropic_new(false, mass, 0.0, 0.0, 0.0, 0.0);
  double worst = 0.0;
  for (int n = 0; n < 500; ++n) {
    double sph[3];
    sample_point(n, mass, 0.0, sph);
    sph[0] *= n % 4 == 0 ? 0.3 : 1.0;
    double half = 0.5 * mass / sph[0], conf = pow(1.0 + half, 4.0);
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(
      spacetime, 0.0, sph[0] * sin(sph[1]) * cos(sph[2]), sph[0] * sin(sph[1]) * sin(sph[2]),
      sph[0] * cos(sph[1]), &mp
    );
    worst = fmax(worst, fabs(mp.lapse - (1.0 - half) / (1.0 + half)));
    for (int i = 0; i < 3; ++i) {
      worst = fmax(worst, fabs(mp.shift[i]));
      for (int j = 0; j < 3; ++j) {
        worst = fmax(worst, fabs(mp.metric[i][j] / conf - (i == j ? 1.0 : 0.0)));
      }
    }
  }
  TEST_CHECK(worst < 1.0e-14);
  TEST_MSG("metric without spin against the isotropic closed form: %g", worst);
  gkyl_gr_spacetime_release(spacetime);
}

// Out to 10^4 M, in units of their size M / rho^2: without spin, the derivatives of the lapse and
// of the metric against those of the closed form; with spin, the derivatives of the lapse and of
// gamma_rho rho along rho against those of the Boyer-Lindquist object.
static void
test_far(void)
{
  double mass = 1.3, spin = 0.9, mspin = mass * spin;
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_isotropic_new(false, mass, 0.0, 0.0, 0.0, 0.0);
  struct gkyl_gr_spacetime *spacetime_spin =
    gkyl_gr_blackhole_isotropic_new(false, mass, spin, 0.0, 0.0, 0.0);
  struct gkyl_gr_spacetime *spacetime_ref =
    gkyl_gr_boyer_lindquist_new(false, mass, spin, 0.0, 0.0, 0.0);
  struct gkyl_chart_metric_ctx ctx = {
    .chart = GKYL_CHART_SPH,
    .ndim = 3,
    .spacetime = spacetime_spin,
  };
  struct gkyl_chart_metric_ctx ctx_ref = {
    .chart = GKYL_CHART_SPHEROIDAL,
    .chart_param = mspin,
    .ndim = 3,
    .spacetime = spacetime_ref,
  };
  double worst = 0.0, worst_spin = 0.0;
  for (int n = 0; n < 500; ++n) {
    double sph[3];
    sample_point(n, mass, 0.0, sph);
    sph[0] = mass * pow(10.0, 1.0 + 3.0 * fmod(n * 0.6180339887, 1.0));
    double normal[3] = {sin(sph[1]) * cos(sph[2]), sin(sph[1]) * sin(sph[2]), cos(sph[1])};
    double half = 0.5 * mass / sph[0], size = mass / (sph[0] * sph[0]);
    double dlapse = 2.0 * half / (sph[0] * (1.0 + half) * (1.0 + half));
    double dconf = -4.0 * pow(1.0 + half, 3.0) * half / sph[0];
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(
      spacetime, 0.0, sph[0] * normal[0], sph[0] * normal[1], sph[0] * normal[2], &mp
    );
    for (int k = 0; k < 3; ++k) {
      worst = fmax(worst, fabs(mp.dlapse[k] - dlapse * normal[k]) / size);
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          double ref = i == j ? dconf * normal[k] : 0.0;
          worst = fmax(worst, fabs(mp.dmetric[k][i][j] - ref) / size);
        }
      }
    }

    double drad, ddrad;
    double sph_ref[3] = {boyer_lindquist_rad(mass, mspin, sph[0], &drad, &ddrad), sph[1], sph[2]};
    struct gkyl_gr_metric_point mp_ref;
    gkyl_chart_metric_point(&ctx, 0.0, sph, &mp);
    gkyl_chart_metric_point(&ctx_ref, 0.0, sph_ref, &mp_ref);
    double dmetric_ref =
      mp_ref.dmetric[0][0][0] * drad * drad * drad + 2.0 * mp_ref.metric[0][0] * drad * ddrad;
    worst_spin = fmax(worst_spin, fabs(mp.dlapse[0] - mp_ref.dlapse[0] * drad) / size);
    worst_spin = fmax(worst_spin, fabs(mp.dmetric[0][0][0] - dmetric_ref) / size);
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("without spin, derivatives out to 10^4 M, in units of M / rho^2: %g", worst);
  TEST_CHECK(worst_spin < 1.0e-13);
  TEST_MSG("spin %g, derivatives against Boyer-Lindquist out to 10^4 M: %g", spin, worst_spin);
  gkyl_gr_spacetime_release(spacetime);
  gkyl_gr_spacetime_release(spacetime_spin);
  gkyl_gr_spacetime_release(spacetime_ref);
}

// The metric point of the object against its lapse, shift and spatial metric functions, its
// derivatives against central differences (points on the axis included), and the excision region,
// for a spinning hole off the origin.
static void
test_interface(void)
{
  double mass = 0.8, spin = 0.7, pos[3] = {0.3, -0.2, 0.5};
  double rad_horizon = 0.5 * mass * sqrt(1.0 - spin * spin);
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_isotropic_new(false, mass, spin, pos[0], pos[1], pos[2]);
  struct gkyl_gr_spacetime *spacetime_wide =
    gkyl_gr_blackhole_isotropic_inew(&(struct gkyl_gr_blackhole_isotropic_inp){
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
    double sph[3];
    sample_point(n, mass, spin, sph);
    sph[1] = n % 10 == 0 ? 0.0 : sph[1];
    double normal[3] = {sin(sph[1]) * cos(sph[2]), sin(sph[1]) * sin(sph[2]), cos(sph[1])};
    double x[3] = {
      pos[0] + sph[0] * normal[0], pos[1] + sph[0] * normal[1], pos[2] + sph[0] * normal[2]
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
        worst = fmax(worst, fabs(mp.metric[i][j] - metric[i][j]));
      }
    }
    double scale = fmax(mp.metric[0][0], fmax(mp.metric[1][1], mp.metric[2][2]));
    for (int k = 0; k < 3; ++k) {
      double step = 1.0e-5 * sph[0], xp[3] = {x[0], x[1], x[2]}, xm[3] = {x[0], x[1], x[2]};
      xp[k] += step;
      xm[k] -= step;
      struct gkyl_gr_metric_point mpp, mpm;
      gkyl_gr_spacetime_metric_point(spacetime, 0.0, xp[0], xp[1], xp[2], &mpp);
      gkyl_gr_spacetime_metric_point(spacetime, 0.0, xm[0], xm[1], xm[2], &mpm);
      worst_der =
        fmax(worst_der, fabs(mp.dlapse[k] - (mpp.lapse - mpm.lapse) / (2.0 * step)) * sph[0]);
      for (int i = 0; i < 3; ++i) {
        double dshift = (mpp.shift[i] - mpm.shift[i]) / (2.0 * step);
        worst_der = fmax(worst_der, fabs(mp.dshift[k][i] - dshift) * sph[0]);
        for (int j = 0; j < 3; ++j) {
          double dmetric = (mpp.metric[i][j] - mpm.metric[i][j]) / (2.0 * step);
          worst_der = fmax(worst_der, fabs(mp.dmetric[k][i][j] - dmetric) * sph[0] / scale);
        }
      }
    }
    bool is_inside, is_outside, is_inside_wide;
    double in_fac = 0.95 * rad_horizon / sph[0];
    spacetime->excision_region_func(spacetime, 0.0, x[0], x[1], x[2], &is_outside);
    spacetime->excision_region_func(
      spacetime, 0.0, pos[0] + in_fac * (x[0] - pos[0]), pos[1] + in_fac * (x[1] - pos[1]),
      pos[2] + in_fac * (x[2] - pos[2]), &is_inside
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
  {"boyer_lindquist", test_boyer_lindquist},
  {"schwarzschild", test_schwarzschild},
  {"far", test_far},
  {"interface", test_interface},
  {NULL, NULL}
};

#include <acutest.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole_trumpet.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_spacetime.h>

// Isotropic radius r, areal radius R and lapse alpha of the trumpet, in units of the mass, from a
// 30-digit solution of the lapse equation and quadrature of ln(R / r) = int_R^inf (1 / alpha - 1)
// dR' / R'. The third and fourth straddle the critical point R_c = 1.5405694 M.
static const double trumpet_ref[8][3] = {
  {0.029119267245374151901, 1.33, 0.01444173536461705834},
  {0.19121776425516625103, 1.45, 0.10386758476068690363},
  {0.30336778502686516962, 1.5405, 0.16223551111487276036},
  {0.30348916676481337088, 1.5406, 0.16229623025491879983},
  {0.54969129579901980674, 1.75, 0.27408929346299360631},
  {1.4761072383853258572, 2.6, 0.53758229284663538286},
  {5.456334856408368685, 6.5, 0.83325330088530062489},
  {38.993597071648391446, 40.0, 0.97468025995573047289}
};

// Isotropic radius of the horizon R = 2 M, in units of the mass, from the same solution.
static const double trumpet_horizon = 0.83040408922192837102;

// Point n of a sample of the slice off the hole: isotropic radius between 0.02 and 50 mass,
// logarithmically, away from the axis.
static void
sample_point(int n, double mass, const double pos[3], double x[3], double *iso_rad)
{
  double rad = mass * 0.02 * pow(2500.0, fmod(n * 0.6180339887, 1.0));
  double theta = 0.2 + 2.7 * fmod(n * 0.7548776662, 1.0);
  double phi = -3.1 + 6.2 * fmod(n * 0.5698402910, 1.0);
  x[0] = pos[0] + rad * sin(theta) * cos(phi);
  x[1] = pos[1] + rad * sin(theta) * sin(phi);
  x[2] = pos[2] + rad * cos(theta);
  *iso_rad = rad;
}

// The lapse and the conformal factor (R / r)^2 of the metric at the reference radii, along a
// direction off the axes, against the 30-digit solution; the excision region against the horizon.
static void
test_reference(void)
{
  double mass = 1.3, pos[3] = {0.2, -0.1, 0.4};
  double normal[3] = {0.48, -0.6, 0.64};
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_trumpet_new(false, mass, pos[0], pos[1], pos[2]);
  double worst = 0.0;
  for (int n = 0; n < 8; ++n) {
    double rad = mass * trumpet_ref[n][0];
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(
      spacetime, 0.0, pos[0] + rad * normal[0], pos[1] + rad * normal[1], pos[2] + rad * normal[2],
      &mp
    );
    double conf = pow(trumpet_ref[n][1] / trumpet_ref[n][0], 2.0);
    worst = fmax(worst, fabs(mp.lapse / trumpet_ref[n][2] - 1.0));
    worst = fmax(worst, fabs(mp.metric[0][0] / conf - 1.0));
    worst = fmax(worst, fabs(mp.metric[1][1] / conf - 1.0));
    worst = fmax(worst, fabs(mp.metric[0][1]));
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("lapse and conformal factor against the 30-digit solution: %g", worst);

  bool is_inside, is_outside;
  double in = mass * trumpet_horizon * (1.0 - 1.0e-12);
  double out = mass * trumpet_horizon * (1.0 + 1.0e-12);
  spacetime->excision_region_func(
    spacetime, 0.0, pos[0] + in * normal[0], pos[1] + in * normal[1], pos[2] + in * normal[2],
    &is_inside
  );
  spacetime->excision_region_func(
    spacetime, 0.0, pos[0] + out * normal[0], pos[1] + out * normal[1], pos[2] + out * normal[2],
    &is_outside
  );
  TEST_CHECK(is_inside && !is_outside);
  TEST_MSG("excision region against the horizon r = %.17g M", trumpet_horizon);
  gkyl_gr_spacetime_release(spacetime);
}

// The 1+log condition is stationary: beta^k d_k alpha = 2 alpha K, with K the trace of
// K_ij = (L_beta gamma)_ij / (2 alpha). The Hamiltonian constraint R + K^2 - K_ij K^ij = 0, with
// the scalar curvature of the conformally flat metric psi^4 delta_ij, R = -8 psi^-5 Laplacian(psi),
// from fourth-order central differences of the analytic d_k psi. Both relative to their largest
// term, the Laplacian counted as the sum of the magnitudes of its three terms.
static void
test_stationary(void)
{
  double mass = 0.7, pos[3] = {-0.3, 0.1, 0.25};
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_trumpet_new(false, mass, pos[0], pos[1], pos[2]);
  double worst_gauge = 0.0, worst_ham = 0.0;
  for (int n = 0; n < 300; ++n) {
    double x[3], iso_rad;
    sample_point(n, mass, pos, x, &iso_rad);
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, x[0], x[1], x[2], &mp);
    double kij[3][3];
    gkyl_gr_metric_point_extrinsic_curvature(&mp, kij);
    double inv = 1.0 / mp.metric[0][0];
    double trace = 0.0, square = 0.0, advect = 0.0;
    for (int i = 0; i < 3; ++i) {
      trace += inv * kij[i][i];
      advect += mp.shift[i] * mp.dlapse[i];
      for (int j = 0; j < 3; ++j) {
        square += inv * inv * kij[i][j] * kij[i][j];
      }
    }
    worst_gauge = fmax(
      worst_gauge,
      fabs(advect - 2.0 * mp.lapse * trace) / fmax(fabs(advect), 2.0 * mp.lapse * fabs(trace))
    );

    double psi = pow(mp.metric[0][0], 0.25), lap = 0.0, lap_size = 0.0;
    for (int k = 0; k < 3; ++k) {
      double step = 3.0e-4 * iso_rad, dpsi[4];
      double off[4] = {-2.0, -1.0, 1.0, 2.0};
      for (int m = 0; m < 4; ++m) {
        double xs[3] = {x[0], x[1], x[2]};
        xs[k] += off[m] * step;
        struct gkyl_gr_metric_point mps;
        gkyl_gr_spacetime_metric_point(spacetime, 0.0, xs[0], xs[1], xs[2], &mps);
        dpsi[m] = mps.dmetric[k][0][0] / (4.0 * pow(mps.metric[0][0], 0.75));
      }
      double dd = (dpsi[0] - 8.0 * dpsi[1] + 8.0 * dpsi[2] - dpsi[3]) / (12.0 * step);
      lap += dd;
      lap_size += fabs(dd);
    }
    double ricci = -8.0 * lap / pow(psi, 5.0);
    double ham = ricci + trace * trace - square;
    worst_ham = fmax(
      worst_ham, fabs(ham) / fmax(8.0 * lap_size / pow(psi, 5.0), fmax(trace * trace, square))
    );
  }
  TEST_CHECK(worst_gauge < 1.0e-12);
  TEST_MSG("beta^k d_k alpha - 2 alpha K, relative: %g", worst_gauge);
  TEST_CHECK(worst_ham < 1.0e-9);
  TEST_MSG("Hamiltonian constraint, relative: %g", worst_ham);
  gkyl_gr_spacetime_release(spacetime);
}

// The metric point against the lapse, shift and metric functions, and its derivatives against
// central differences, in units of the isotropic radius, at the sample points and at points
// within 1e-9 M of the critical point, where the two roots of the lapse equation meet.
static void
test_interface(void)
{
  double mass = 0.8, pos[3] = {0.3, -0.2, 0.5};
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_blackhole_trumpet_new(false, mass, pos[0], pos[1], pos[2]);
  struct gkyl_gr_spacetime *spacetime_wide =
    gkyl_gr_blackhole_trumpet_inew(&(struct gkyl_gr_blackhole_trumpet_inp){
      .mass = mass,
      .pos_x = pos[0],
      .pos_y = pos[1],
      .pos_z = pos[2],
      .excision_radius = 60.0 * mass,
    });
  double **metric = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; ++i) {
    metric[i] = gkyl_malloc(sizeof(double[3]));
  }
  double *shift = gkyl_malloc(sizeof(double[3]));
  double worst = 0.0, worst_der = 0.0;
  for (int n = 0; n < 220; ++n) {
    double x[3], iso_rad;
    sample_point(n, mass, pos, x, &iso_rad);
    if (n >= 200) {
      // r_c = 0.30345204271479996627 M, the isotropic radius of the critical point.
      double rad = mass * (0.30345204271479996627 + 1.0e-10 * (n - 210));
      for (int k = 0; k < 3; ++k) {
        x[k] = pos[k] + (x[k] - pos[k]) * rad / iso_rad;
      }
      iso_rad = rad;
    }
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
    double scale = mp.metric[0][0];
    for (int k = 0; k < 3; ++k) {
      double step = 1.0e-5 * iso_rad, xp[3] = {x[0], x[1], x[2]}, xm[3] = {x[0], x[1], x[2]};
      xp[k] += step;
      xm[k] -= step;
      struct gkyl_gr_metric_point mpp, mpm;
      gkyl_gr_spacetime_metric_point(spacetime, 0.0, xp[0], xp[1], xp[2], &mpp);
      gkyl_gr_spacetime_metric_point(spacetime, 0.0, xm[0], xm[1], xm[2], &mpm);
      worst_der =
        fmax(worst_der, fabs(mp.dlapse[k] - (mpp.lapse - mpm.lapse) / (2.0 * step)) * iso_rad);
      for (int i = 0; i < 3; ++i) {
        double dshift = (mpp.shift[i] - mpm.shift[i]) / (2.0 * step);
        worst_der = fmax(worst_der, fabs(mp.dshift[k][i] - dshift) * iso_rad);
        for (int j = 0; j < 3; ++j) {
          double dmetric = (mpp.metric[i][j] - mpm.metric[i][j]) / (2.0 * step);
          worst_der = fmax(worst_der, fabs(mp.dmetric[k][i][j] - dmetric) * iso_rad / scale);
        }
      }
    }
    bool is_inside_wide;
    spacetime_wide->excision_region_func(spacetime_wide, 0.0, x[0], x[1], x[2], &is_inside_wide);
    TEST_CHECK(is_inside_wide);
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

// Past the ends of the table of the areal radius, r = 1e-10 M and 1e4 M, the lapse and the
// conformal factor continue: their values just inside and just outside each end agree to the
// change their derivatives give. Far out, alpha -> 1 - M / r and R / r -> 1 + M / r.
static void
test_ends(void)
{
  double mass = 1.0;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_trumpet_new(false, mass, 0.0, 0.0, 0.0);
  double ends[2] = {1.0e-10, 1.0e4};
  double worst = 0.0;
  for (int e = 0; e < 2; ++e) {
    struct gkyl_gr_metric_point mpm, mpp;
    double rm = mass * ends[e] * (1.0 - 1.0e-9), rp = mass * ends[e] * (1.0 + 1.0e-9);
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, rm, 0.0, 0.0, &mpm);
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, rp, 0.0, 0.0, &mpp);
    double dl = 0.5 * (mpm.dlapse[0] + mpp.dlapse[0]) * (rp - rm);
    double dc = 0.5 * (mpm.dmetric[0][0][0] + mpp.dmetric[0][0][0]) * (rp - rm);
    worst = fmax(worst, fabs(mpp.lapse - mpm.lapse - dl) / mpp.lapse);
    worst = fmax(worst, fabs(mpp.metric[0][0] - mpm.metric[0][0] - dc) / mpp.metric[0][0]);
  }
  TEST_CHECK(worst < 1.0e-14);
  TEST_MSG("jump across the ends of the table, relative: %g", worst);

  double far = 3.0e5 * mass;
  struct gkyl_gr_metric_point mp;
  gkyl_gr_spacetime_metric_point(spacetime, 0.0, 0.0, far, 0.0, &mp);
  double eps = mass / far;
  TEST_CHECK(fabs(mp.lapse - (1.0 - eps)) < 2.0 * eps * eps);
  TEST_CHECK(fabs(sqrt(mp.metric[1][1]) - (1.0 + eps)) < 2.0 * eps * eps);
  gkyl_gr_spacetime_release(spacetime);
}

TEST_LIST = {
  {"reference", test_reference},
  {"stationary", test_stationary},
  {"interface", test_interface},
  {"ends", test_ends},
  {NULL, NULL}
};

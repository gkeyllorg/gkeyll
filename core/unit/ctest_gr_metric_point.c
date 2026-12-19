#include <acutest.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_brill_lindquist.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_spacetime.h>

// Sample points, outside the horizons of the spacetimes below.
static const double sample_points[][3] =
  {{1.3, 0.4, 0.7}, {-0.9, 1.1, -0.3}, {0.8, 0.0, 0.0}, {0.2, -0.7, 1.5}, {-1.6, -0.5, 0.4}};
#define NUM_SAMPLE_POINTS ((int)(sizeof(sample_points) / sizeof(sample_points[0])))

// Flatten a metric point into 1 + 3 + 9 values (lapse, shift, metric).
static void
flatten_values(const struct gkyl_gr_metric_point *mp, double *vals)
{
  vals[0] = mp->lapse;
  for (int i = 0; i < 3; ++i) {
    vals[1 + i] = mp->shift[i];
    for (int j = 0; j < 3; ++j) {
      vals[4 + 3 * i + j] = mp->metric[i][j];
    }
  }
}

// Sixth-order central difference of the 13 values of a metric point in direction dir.
static void
diff_values(const struct gkyl_gr_spacetime *spacetime, const double *xc, int dir, double *dvals)
{
  const double h = 4.0e-3;
  const double offsets[6] = {-3.0, -2.0, -1.0, 1.0, 2.0, 3.0};
  const double weights[6] = {-1.0 / 60.0, 9.0 / 60.0,  -45.0 / 60.0,
                             45.0 / 60.0, -9.0 / 60.0, 1.0 / 60.0};
  for (int n = 0; n < 13; ++n) {
    dvals[n] = 0.0;
  }
  for (int m = 0; m < 6; ++m) {
    double xp[3] = {xc[0], xc[1], xc[2]};
    xp[dir] += offsets[m] * h;
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, xp[0], xp[1], xp[2], &mp);
    double vals[13];
    flatten_values(&mp, vals);
    for (int n = 0; n < 13; ++n) {
      dvals[n] += weights[m] * vals[n] / h;
    }
  }
}

// Values against the functions of the spacetime, derivatives against differences of the values.
static void
check_spacetime(const struct gkyl_gr_spacetime *spacetime, double eps_val, double eps_der)
{
  double **metric = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; ++i) {
    metric[i] = gkyl_malloc(sizeof(double[3]));
  }
  double *shift = gkyl_malloc(sizeof(double[3]));

  for (int p = 0; p < NUM_SAMPLE_POINTS; ++p) {
    const double *xc = sample_points[p];
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, xc[0], xc[1], xc[2], &mp);

    double lapse;
    spacetime->lapse_function_func(spacetime, 0.0, xc[0], xc[1], xc[2], &lapse);
    spacetime->shift_vector_func(spacetime, 0.0, xc[0], xc[1], xc[2], &shift);
    spacetime->spatial_metric_tensor_func(spacetime, 0.0, xc[0], xc[1], xc[2], &metric);
    TEST_CHECK(gkyl_compare(mp.lapse, lapse, eps_val));
    for (int i = 0; i < 3; ++i) {
      TEST_CHECK(fabs(mp.shift[i] - shift[i]) < eps_val);
      for (int j = 0; j < 3; ++j) {
        TEST_CHECK(fabs(mp.metric[i][j] - metric[i][j]) < eps_val);
        TEST_CHECK(mp.metric[i][j] == mp.metric[j][i]);
      }
    }

    for (int k = 0; k < 3; ++k) {
      double dvals[13];
      diff_values(spacetime, xc, k, dvals);
      TEST_CHECK(fabs(mp.dlapse[k] - dvals[0]) < eps_der);
      TEST_MSG("point %d: d_%d lapse %.15e, difference %.15e", p, k, mp.dlapse[k], dvals[0]);
      for (int i = 0; i < 3; ++i) {
        TEST_CHECK(fabs(mp.dshift[k][i] - dvals[1 + i]) < eps_der);
        TEST_MSG(
          "point %d: d_%d shift_%d %.15e, difference %.15e", p, k, i, mp.dshift[k][i], dvals[1 + i]
        );
        for (int j = 0; j < 3; ++j) {
          TEST_CHECK(fabs(mp.dmetric[k][i][j] - dvals[4 + 3 * i + j]) < eps_der);
          TEST_MSG(
            "point %d: d_%d metric_%d%d %.15e, difference %.15e", p, k, i, j, mp.dmetric[k][i][j],
            dvals[4 + 3 * i + j]
          );
        }
      }
    }
  }

  for (int i = 0; i < 3; ++i) {
    gkyl_free(metric[i]);
  }
  gkyl_free(metric);
  gkyl_free(shift);
}

void
test_minkowski(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);
  check_spacetime(spacetime, 1.0e-15, 1.0e-12);
  gkyl_gr_spacetime_release(spacetime);
}

void
test_schwarzschild(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.3, 0.0, 0.0, 0.0, 0.0);
  check_spacetime(spacetime, 1.0e-14, 1.0e-9);
  gkyl_gr_spacetime_release(spacetime);
}

void
test_kerr(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.3, 0.9, 0.1, -0.2, 0.05);
  check_spacetime(spacetime, 1.0e-14, 1.0e-9);
  gkyl_gr_spacetime_release(spacetime);
}

// A spacetime whose derivatives are differences of its own functions.
void
test_differenced(void)
{
  struct gkyl_gr_spacetime *spacetime =
    gkyl_gr_brill_lindquist_new(false, 0.2, 0.1, 0.0, 0.0, 0.0, 0.3, 0.3, 0.0);
  check_spacetime(spacetime, 1.0e-14, 1.0e-8);
  gkyl_gr_spacetime_release(spacetime);
}

void
test_inv(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.3, 0.9, 0.1, -0.2, 0.05);
  for (int p = 0; p < NUM_SAMPLE_POINTS; ++p) {
    const double *xc = sample_points[p];
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, xc[0], xc[1], xc[2], &mp);
    double inv[3][3];
    double det = gkyl_gr_metric_point_inv(&mp, inv);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        double prod = 0.0;
        for (int k = 0; k < 3; ++k) {
          prod += mp.metric[i][k] * inv[k][j];
        }
        TEST_CHECK(fabs(prod - (i == j ? 1.0 : 0.0)) < 1.0e-14);
      }
    }
    // Kerr-Schild: sqrt(det gamma) alpha = 1.
    TEST_CHECK(gkyl_compare(sqrt(det) * mp.lapse, 1.0, 1.0e-14));
  }
  gkyl_gr_spacetime_release(spacetime);
}

// York sign and value of K: trace against the closed form of Schwarzschild in Kerr-Schild
// coordinates, K = 2 M alpha^3 (1 + 3 M/r)/r^2, and components against the function of the
// spacetime (which differences the Kerr-Schild scalar and vector and returns minus the York K).
void
test_extrinsic_curvature(void)
{
  double mass = 0.3;
  struct gkyl_gr_spacetime *schw = gkyl_gr_blackhole_new(false, mass, 0.0, 0.0, 0.0, 0.0);
  struct gkyl_gr_spacetime *kerr = gkyl_gr_blackhole_new(false, mass, 0.9, 0.1, -0.2, 0.05);
  double **kij_func = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; ++i) {
    kij_func[i] = gkyl_malloc(sizeof(double[3]));
  }

  for (int p = 0; p < NUM_SAMPLE_POINTS; ++p) {
    const double *xc = sample_points[p];
    struct gkyl_gr_metric_point mp;
    double kij[3][3], inv[3][3];

    gkyl_gr_spacetime_metric_point(schw, 0.0, xc[0], xc[1], xc[2], &mp);
    gkyl_gr_metric_point_extrinsic_curvature(&mp, kij);
    gkyl_gr_metric_point_inv(&mp, inv);
    double trace = 0.0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        trace += inv[i][j] * kij[i][j];
        TEST_CHECK(fabs(kij[i][j] - kij[j][i]) < 1.0e-15);
      }
    }
    double rad = sqrt(xc[0] * xc[0] + xc[1] * xc[1] + xc[2] * xc[2]);
    double trace_exact =
      2.0 * mass * mp.lapse * mp.lapse * mp.lapse * (1.0 + 3.0 * mass / rad) / (rad * rad);
    TEST_CHECK(gkyl_compare(trace, trace_exact, 1.0e-13));
    TEST_MSG("point %d: trace K %.15e, closed form %.15e", p, trace, trace_exact);

    gkyl_gr_spacetime_metric_point(kerr, 0.0, xc[0], xc[1], xc[2], &mp);
    gkyl_gr_metric_point_extrinsic_curvature(&mp, kij);
    kerr->extrinsic_curvature_tensor_func(
      kerr, 0.0, xc[0], xc[1], xc[2], 1.0e-5, 1.0e-5, 1.0e-5, &kij_func
    );
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        TEST_CHECK(fabs(kij[i][j] + kij_func[i][j]) < 1.0e-8);
        TEST_MSG(
          "point %d: K_%d%d from the derivatives %.12e, minus the function %.12e", p, i, j,
          kij[i][j], -kij_func[i][j]
        );
      }
    }
  }

  for (int i = 0; i < 3; ++i) {
    gkyl_free(kij_func[i]);
  }
  gkyl_free(kij_func);
  gkyl_gr_spacetime_release(schw);
  gkyl_gr_spacetime_release(kerr);
}

void
test_triad(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.3, 0.9, 0.1, -0.2, 0.05);
  const double h = 4.0e-3;
  const double offsets[6] = {-3.0, -2.0, -1.0, 1.0, 2.0, 3.0};
  const double weights[6] = {-1.0 / 60.0, 9.0 / 60.0,  -45.0 / 60.0,
                             45.0 / 60.0, -9.0 / 60.0, 1.0 / 60.0};
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
  for (int p = 0; p < NUM_SAMPLE_POINTS; ++p) {
    const double *xc = sample_points[p];
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, xc[0], xc[1], xc[2], &mp);

    // Every block couples to the directions outside it at these points, so the factor of a block
    // differs from the block of the factor of the whole metric.
    for (int num = 1; num <= 3; ++num) {
      double triad[3][3], triad_inv[3][3], dtriad[3][3][3];
      gkyl_gr_metric_point_triad(num, &mp, triad, triad_inv);
      gkyl_gr_metric_point_triad_grad(num, &mp, triad, triad_inv, dtriad);

      // Upper triangular factor of the block and its inverse, zero outside the block.
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          if (j < i || i >= num || j >= num) {
            TEST_CHECK(triad[i][j] == 0.0 && triad_inv[i][j] == 0.0);
            TEST_MSG("point %d, block %d: entry %d%d is not zero", p, num, i, j);
            continue;
          }
          double prod = 0.0, ident = 0.0;
          for (int a = 0; a < num; ++a) {
            prod += triad[i][a] * triad[j][a];
            ident += triad[i][a] * triad_inv[a][j];
          }
          TEST_CHECK(fabs(prod - mp.metric[i][j]) < 1.0e-14);
          TEST_MSG(
            "point %d, block %d: (U U^T)_%d%d %.15e, metric %.15e", p, num, i, j, prod,
            mp.metric[i][j]
          );
          TEST_CHECK(fabs(ident - (i == j ? 1.0 : 0.0)) < 1.0e-14);
          TEST_MSG("point %d, block %d: (U U^-1)_%d%d %.15e", p, num, i, j, ident);
        }
      }

      // The columns of the triad of the whole metric are the legs of the frame of the coordinate
      // directions with the index lowered.
      if (num == 3) {
        struct gkyl_gr_face_frame frame;
        gkyl_gr_metric_point_face_frame(&mp, ex, ey, ez, &frame);
        const double *legs[3] = {frame.norm, frame.tau1, frame.tau2};
        for (int i = 0; i < 3; ++i) {
          for (int a = 0; a < 3; ++a) {
            double low = 0.0;
            for (int j = 0; j < 3; ++j) {
              low += mp.metric[i][j] * legs[a][j];
            }
            TEST_CHECK(fabs(low - triad[i][a]) < 1.0e-13);
            TEST_MSG(
              "point %d: leg %d, component %d: %.15e, triad %.15e", p, a, i, low, triad[i][a]
            );
          }
        }
      }

      for (int k = 0; k < 3; ++k) {
        double diff[3][3] = {{0.0}};
        for (int m = 0; m < 6; ++m) {
          double xp[3] = {xc[0], xc[1], xc[2]};
          xp[k] += offsets[m] * h;
          struct gkyl_gr_metric_point side;
          gkyl_gr_spacetime_metric_point(spacetime, 0.0, xp[0], xp[1], xp[2], &side);
          double triad_side[3][3], triad_inv_side[3][3];
          gkyl_gr_metric_point_triad(num, &side, triad_side, triad_inv_side);
          for (int i = 0; i < 3; ++i) {
            for (int a = 0; a < 3; ++a) {
              diff[i][a] += weights[m] * triad_side[i][a] / h;
            }
          }
        }
        for (int i = 0; i < 3; ++i) {
          for (int a = 0; a < 3; ++a) {
            TEST_CHECK(fabs(dtriad[k][i][a] - diff[i][a]) < 1.0e-9);
            TEST_MSG(
              "point %d, block %d: d_%d triad_%d%d %.15e, difference %.15e", p, num, k, i, a,
              dtriad[k][i][a], diff[i][a]
            );
          }
        }
      }
    }
  }
  gkyl_gr_spacetime_release(spacetime);
}

// A covector raised and lowered again with the spacetime metric, the four-velocity rebuilt from
// its spatial components, the velocity the normal observers measure, and the energy of a particle
// against -p_t, in Kerr-Schild coordinates outside and inside the horizon.
void
test_four_vel(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.6, 0.0, 0.0, 0.0);
  double points[4][3] = {{4.1, 0.4, 0.7}, {-2.3, 3.1, 1.9}, {0.9, 1.1, -0.4}, {-0.7, 0.3, 0.5}};
  for (int p = 0; p < 4; ++p) {
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, points[p][0], points[p][1], points[p][2], &mp);
    double inv[3][3], gtt = gkyl_gr_metric_point_gtt(&mp);
    gkyl_gr_metric_point_inv(&mp, inv);
    double rad =
      sqrt(points[p][0] * points[p][0] + points[p][1] * points[p][1] + points[p][2] * points[p][2]);

    // An infalling particle: covariant momentum along -x^i / r with a tangential part, mass 1.
    double pcov[3] = {
      -0.8 * points[p][0] / rad + 0.2, -0.8 * points[p][1] / rad - 0.1, -0.8 * points[p][2] / rad
    };
    double energy = gkyl_gr_metric_point_energy(&mp, inv, 1.0, pcov);
    double ucon[3], ut = gkyl_gr_metric_point_raise(&mp, inv, -energy, pcov, ucon);

    // Lowered again: u_i = gamma_ij (u^j + beta^j u^t) and u_t = g_tt u^t + beta_j u^j.
    double norm = gtt * ut * ut, ut_cov = gtt * ut;
    for (int i = 0; i < 3; ++i) {
      double low = 0.0, shift_cov = 0.0;
      for (int j = 0; j < 3; ++j) {
        low += mp.metric[i][j] * (ucon[j] + mp.shift[j] * ut);
        shift_cov += mp.metric[i][j] * mp.shift[j];
        norm += mp.metric[i][j] * ucon[i] * ucon[j];
      }
      norm += 2.0 * shift_cov * ucon[i] * ut;
      ut_cov += shift_cov * ucon[i];
      TEST_CHECK(fabs(low - pcov[i]) < 1.0e-13);
    }
    TEST_CHECK(fabs(ut_cov + energy) < 1.0e-13);
    TEST_CHECK(fabs(norm + 1.0) < 1.0e-12);
    TEST_MSG("point %d: u.u = %.16g", p, norm);

    TEST_CHECK(fabs(gkyl_gr_metric_point_four_vel_time(&mp, ucon) / ut - 1.0) < 1.0e-12);
    TEST_MSG(
      "point %d: U^t %.16g against %.16g", p, gkyl_gr_metric_point_four_vel_time(&mp, ucon), ut
    );

    // W^2 (1 - gamma_ij v^i v^j) = 1.
    double vel[3], vel_sq = 0.0;
    double lorentz = gkyl_gr_metric_point_eulerian_vel(&mp, ucon, vel);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        vel_sq += mp.metric[i][j] * vel[i] * vel[j];
      }
    }
    TEST_CHECK(fabs(lorentz * lorentz * (1.0 - vel_sq) - 1.0) < 1.0e-12);
    TEST_MSG("point %d: W^2 (1 - v^2) = %.16g", p, lorentz * lorentz * (1.0 - vel_sq));
  }
  // The last two points are inside the ergosphere and the horizon: g_tt is positive there.
  struct gkyl_gr_metric_point mp;
  gkyl_gr_spacetime_metric_point(spacetime, 0.0, points[3][0], points[3][1], points[3][2], &mp);
  TEST_CHECK(gkyl_gr_metric_point_gtt(&mp) > 0.0);
  gkyl_gr_spacetime_release(spacetime);
}

TEST_LIST = {
  {"minkowski", test_minkowski},
  {"schwarzschild", test_schwarzschild},
  {"kerr", test_kerr},
  {"differenced", test_differenced},
  {"inv", test_inv},
  {"extrinsic_curvature", test_extrinsic_curvature},
  {"triad", test_triad},
  {"four_vel", test_four_vel},
  {NULL, NULL}
};

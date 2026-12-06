#include <acutest.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_brill_lindquist.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>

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
  for (int p = 0; p < NUM_SAMPLE_POINTS; ++p) {
    const double *xc = sample_points[p];
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, xc[0], xc[1], xc[2], &mp);
    double triad[3][3], dtriad[3][3][3];
    gkyl_gr_metric_point_triad(&mp, triad, dtriad);

    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        double prod = 0.0;
        for (int a = 0; a < 3; ++a) {
          prod += triad[i][a] * triad[j][a];
        }
        TEST_CHECK(fabs(prod - mp.metric[i][j]) < 1.0e-14);
      }
    }

    for (int k = 0; k < 3; ++k) {
      double diff[3][3] = {{0.0}};
      for (int m = 0; m < 6; ++m) {
        double xp[3] = {xc[0], xc[1], xc[2]};
        xp[k] += offsets[m] * h;
        struct gkyl_gr_metric_point side;
        gkyl_gr_spacetime_metric_point(spacetime, 0.0, xp[0], xp[1], xp[2], &side);
        double triad_side[3][3], dtriad_side[3][3][3];
        gkyl_gr_metric_point_triad(&side, triad_side, dtriad_side);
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
            "point %d: d_%d triad_%d%d %.15e, difference %.15e", p, k, i, a, dtriad[k][i][a],
            diff[i][a]
          );
        }
      }
    }
  }
  gkyl_gr_spacetime_release(spacetime);
}

// Frame of the lower faces of a cell of a uniform grid in each direction.
static void
check_face_frames(const struct gkyl_gr_spacetime *spacetime, int ndim, bool is_flat)
{
  double lower[3] = {-2.0, -2.0, -2.0}, upper[3] = {2.0, 2.0, 2.0};
  int cells[3] = {4, 4, 4};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  struct gkyl_range range;
  gkyl_range_init_from_shape(&range, ndim, cells);
  struct gkyl_wave_geom *wave_geom = gkyl_wave_geom_new(&grid, &range, 0, 0, false);
  int idx[3] = {1, 2, 3};
  const struct gkyl_wave_cell_geom *cell_geom = gkyl_wave_geom_get(wave_geom, idx);

  for (int p = 0; p < NUM_SAMPLE_POINTS; ++p) {
    const double *xc = sample_points[p];
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, xc[0], xc[1], xc[2], &mp);
    double inv[3][3];
    gkyl_gr_metric_point_inv(&mp, inv);

    for (int d = 0; d < ndim; ++d) {
      struct gkyl_gr_face_frame frame;
      gkyl_gr_metric_point_face_frame(
        &mp, cell_geom->norm[d], cell_geom->tau1[d], cell_geom->tau2[d], &frame
      );
      const double *legs[3] = {frame.norm, frame.tau1, frame.tau2};

      if (is_flat) {
        for (int i = 0; i < 3; ++i) {
          TEST_CHECK(frame.norm[i] == cell_geom->norm[d][i]);
          TEST_CHECK(frame.tau1[i] == cell_geom->tau1[d][i]);
          TEST_CHECK(frame.tau2[i] == cell_geom->tau2[d][i]);
        }
        TEST_CHECK(frame.lenr == 1.0);
        TEST_CHECK(frame.shift[0] == 0.0 && frame.shift[1] == 0.0 && frame.shift[2] == 0.0);
      }

      // Orthonormal in the metric.
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          double prod = 0.0;
          for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
              prod += mp.metric[i][j] * legs[a][i] * legs[b][j];
            }
          }
          TEST_CHECK(fabs(prod - (a == b ? 1.0 : 0.0)) < 1.0e-14);
        }
      }

      // The grid is uniform, so the covector of face d is dx^d: the normal is
      // gamma^{di}/sqrt(gamma^{dd}), lenr is alpha sqrt(gamma^{dd}), shift[0] is beta^d.
      for (int i = 0; i < 3; ++i) {
        TEST_CHECK(gkyl_compare(frame.norm[i] * sqrt(inv[d][d]), inv[d][i], 1.0e-14));
      }
      TEST_CHECK(gkyl_compare(frame.lenr, mp.lapse * sqrt(inv[d][d]), 1.0e-14));
      TEST_CHECK(frame.shift[0] == mp.shift[d]);

      // The shift rebuilt from its frame components.
      for (int i = 0; i < 3; ++i) {
        double beta = 0.0;
        for (int a = 0; a < 3; ++a) {
          beta += frame.shift[a] * legs[a][i];
        }
        beta *= mp.lapse / frame.lenr;
        TEST_CHECK(fabs(beta - mp.shift[i]) < 1.0e-14);
      }

      // Reciprocal triple against the legs with the index lowered.
      double conorm[3], cotau1[3], cotau2[3];
      gkyl_gr_metric_point_recip_triple(frame.norm, frame.tau1, frame.tau2, conorm, cotau1, cotau2);
      const double *colegs[3] = {conorm, cotau1, cotau2};
      for (int a = 0; a < 3; ++a) {
        for (int i = 0; i < 3; ++i) {
          double low = 0.0;
          for (int j = 0; j < 3; ++j) {
            low += mp.metric[i][j] * legs[a][j];
          }
          TEST_CHECK(fabs(low - colegs[a][i]) < 1.0e-14);
        }
      }
    }
  }
  gkyl_wave_geom_release(wave_geom);
}

void
test_face_frame(void)
{
  struct gkyl_gr_spacetime *mink = gkyl_gr_minkowski_new(false);
  struct gkyl_gr_spacetime *kerr = gkyl_gr_blackhole_new(false, 0.3, 0.9, 0.1, -0.2, 0.05);
  for (int ndim = 1; ndim <= 3; ++ndim) {
    check_face_frames(mink, ndim, true);
    check_face_frames(kerr, ndim, false);
  }
  gkyl_gr_spacetime_release(mink);
  gkyl_gr_spacetime_release(kerr);
}

TEST_LIST = {
  {"minkowski", test_minkowski},
  {"schwarzschild", test_schwarzschild},
  {"kerr", test_kerr},
  {"differenced", test_differenced},
  {"inv", test_inv},
  {"extrinsic_curvature", test_extrinsic_curvature},
  {"triad", test_triad},
  {"face_frame", test_face_frame},
  {NULL, NULL}
};

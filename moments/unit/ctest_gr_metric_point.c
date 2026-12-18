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

      // The second tangent keeps the direction of the second flat tangent.
      const double *t2 = cell_geom->tau2[d];
      double cross[3] = {
        frame.tau2[1] * t2[2] - frame.tau2[2] * t2[1],
        frame.tau2[2] * t2[0] - frame.tau2[0] * t2[2], frame.tau2[0] * t2[1] - frame.tau2[1] * t2[0]
      };
      double t2_dot = frame.tau2[0] * t2[0] + frame.tau2[1] * t2[1] + frame.tau2[2] * t2[2];
      TEST_CHECK(t2_dot > 0.0);
      for (int i = 0; i < 3; ++i) {
        TEST_CHECK(fabs(cross[i]) < 1.0e-14 * t2_dot);
        TEST_MSG("direction %d: tau2 x flat tau2 component %d: %g", d, i, cross[i]);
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

// Frames of the faces of a uniform grid in each direction at two metric points, and the frame of
// the first carried to the second.
struct carry_case {
  struct gkyl_gr_face_frame frame, frame_to, carried;
};

static void
carry_case_init(
  const struct gkyl_gr_metric_point *mp, const struct gkyl_gr_metric_point *mp_to,
  const struct gkyl_wave_cell_geom *cg, int d, struct carry_case *cc
)
{
  gkyl_gr_metric_point_face_frame(mp, cg->norm[d], cg->tau1[d], cg->tau2[d], &cc->frame);
  gkyl_gr_metric_point_face_frame(mp_to, cg->norm[d], cg->tau1[d], cg->tau2[d], &cc->frame_to);
  gkyl_gr_metric_point_carry_frame(&cc->frame, &cc->frame_to, &cc->carried);
}

// Metric point with the lapse 1, no shift and a diagonal spatial metric.
static struct gkyl_gr_metric_point
diag_metric_point(double gxx, double gyy, double gzz)
{
  struct gkyl_gr_metric_point mp = {0};
  mp.lapse = 1.0;
  mp.metric[0][0] = gxx;
  mp.metric[1][1] = gyy;
  mp.metric[2][2] = gzz;
  return mp;
}

void
test_carry_frame(void)
{
  double lower[3] = {-2.0, -2.0, -2.0}, upper[3] = {2.0, 2.0, 2.0};
  int cells[3] = {4, 4, 4};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 3, lower, upper, cells);
  struct gkyl_range range;
  gkyl_range_init_from_shape(&range, 3, cells);
  struct gkyl_wave_geom *wave_geom = gkyl_wave_geom_new(&grid, &range, 0, 0, false);
  const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wave_geom, (int[]){1, 2, 3});

  // The identity metric: the frames of the coordinate directions are the coordinate directions,
  // and the carried legs are those of the frame, exactly.
  struct gkyl_gr_metric_point flat = diag_metric_point(1.0, 1.0, 1.0);
  for (int d = 0; d < 3; ++d) {
    struct carry_case cc;
    carry_case_init(&flat, &flat, cg, d, &cc);
    struct gkyl_gr_face_frame coord;
    gkyl_gr_metric_point_coord_frame(&cc.frame, &coord);
    for (int i = 0; i < 3; ++i) {
      TEST_CHECK(coord.norm[i] == (i == 0 ? 1.0 : 0.0));
      TEST_CHECK(coord.tau1[i] == (i == 1 ? 1.0 : 0.0));
      TEST_CHECK(coord.tau2[i] == (i == 2 ? 1.0 : 0.0));
      TEST_CHECK(cc.carried.norm[i] == cc.frame.norm[i]);
      TEST_CHECK(cc.carried.tau1[i] == cc.frame.tau1[i]);
      TEST_CHECK(cc.carried.tau2[i] == cc.frame.tau2[i]);
    }
  }

  // Diagonal metrics: the frame of the coordinate directions is e_a / sqrt(gamma_aa), so a carried
  // leg has the components of the leg times sqrt(gamma_aa / gamma'_aa). Cylindrical coordinates
  // (r, phi, z) from r = 0.2 to r = 0.25, and spherical coordinates (r, theta, phi) from
  // (0.2, 0.3) to (0.25, 0.45).
  struct gkyl_gr_metric_point diag[2][2] = {
    {diag_metric_point(1.0, 0.2 * 0.2, 1.0), diag_metric_point(1.0, 0.25 * 0.25, 1.0)},
    {diag_metric_point(1.0, 0.2 * 0.2, pow(0.2 * sin(0.3), 2)),
     diag_metric_point(1.0, 0.25 * 0.25, pow(0.25 * sin(0.45), 2))}
  };
  for (int c = 0; c < 2; ++c) {
    for (int d = 0; d < 3; ++d) {
      struct carry_case cc;
      carry_case_init(&diag[c][0], &diag[c][1], cg, d, &cc);
      const double *legs[3] = {cc.frame.norm, cc.frame.tau1, cc.frame.tau2};
      const double *carried[3] = {cc.carried.norm, cc.carried.tau1, cc.carried.tau2};
      for (int k = 0; k < 3; ++k) {
        for (int a = 0; a < 3; ++a) {
          double expect = legs[k][a] * sqrt(diag[c][0].metric[a][a] / diag[c][1].metric[a][a]);
          TEST_CHECK(fabs(carried[k][a] - expect) < 1.0e-14 * fmax(1.0, fabs(expect)));
        }
      }
    }
  }

  // The Kerr spacetime in Kerr-Schild coordinates (non-orthogonal), between pairs of sample
  // points. A covector at the second point with the components v in the frame of the coordinate
  // directions there has along the carried legs the components that a covector at the first point
  // with the same v has along the legs of the frame. The frames of the coordinate directions are
  // built here from the metric of the spacetime, not from the legs.
  struct gkyl_gr_spacetime *kerr = gkyl_gr_blackhole_new(false, 0.3, 0.9, 0.1, -0.2, 0.05);
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
  const double v[3] = {0.37, -1.21, 0.58};
  for (int p = 0; p < NUM_SAMPLE_POINTS; ++p) {
    const double *x0 = sample_points[p], *x1 = sample_points[(p + 1) % NUM_SAMPLE_POINTS];
    struct gkyl_gr_metric_point mp[2];
    gkyl_gr_spacetime_metric_point(kerr, 0.0, x0[0], x0[1], x0[2], &mp[0]);
    gkyl_gr_spacetime_metric_point(kerr, 0.0, x1[0], x1[1], x1[2], &mp[1]);
    // Covectors s[n]_i = gamma_ij sum_a v_a c_a^j at each point.
    double s[2][3];
    struct gkyl_gr_face_frame coord[2];
    for (int n = 0; n < 2; ++n) {
      gkyl_gr_metric_point_face_frame(&mp[n], ex, ey, ez, &coord[n]);
      const double *c[3] = {coord[n].norm, coord[n].tau1, coord[n].tau2};
      for (int i = 0; i < 3; ++i) {
        s[n][i] = 0.0;
        for (int j = 0; j < 3; ++j) {
          s[n][i] += mp[n].metric[i][j] * (v[0] * c[0][j] + v[1] * c[1][j] + v[2] * c[2][j]);
        }
      }
    }
    for (int d = 0; d < 3; ++d) {
      struct carry_case cc;
      carry_case_init(&mp[0], &mp[1], cg, d, &cc);
      // The frame of the coordinate directions from the legs against that from the metric.
      struct gkyl_gr_face_frame coord_legs;
      gkyl_gr_metric_point_coord_frame(&cc.frame_to, &coord_legs);
      for (int i = 0; i < 3; ++i) {
        TEST_CHECK(fabs(coord_legs.norm[i] - coord[1].norm[i]) < 1.0e-13);
        TEST_CHECK(fabs(coord_legs.tau1[i] - coord[1].tau1[i]) < 1.0e-13);
        TEST_CHECK(fabs(coord_legs.tau2[i] - coord[1].tau2[i]) < 1.0e-13);
      }
      const double *legs[3] = {cc.frame.norm, cc.frame.tau1, cc.frame.tau2};
      const double *carried[3] = {cc.carried.norm, cc.carried.tau1, cc.carried.tau2};
      for (int k = 0; k < 3; ++k) {
        double comp = 0.0, comp_to = 0.0;
        for (int i = 0; i < 3; ++i) {
          comp += legs[k][i] * s[0][i];
          comp_to += carried[k][i] * s[1][i];
        }
        TEST_CHECK(fabs(comp_to - comp) < 1.0e-13);
        TEST_MSG("point %d dir %d leg %d: %.17g vs %.17g", p, d, k, comp_to, comp);
      }
      // The carried legs are orthonormal in the metric of the second point.
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          double prod = 0.0;
          for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
              prod += mp[1].metric[i][j] * carried[a][i] * carried[b][j];
            }
          }
          TEST_CHECK(fabs(prod - (a == b ? 1.0 : 0.0)) < 1.0e-13);
        }
      }
      // Carried to its own point, a frame keeps its legs.
      struct gkyl_gr_face_frame same;
      gkyl_gr_metric_point_carry_frame(&cc.frame, &cc.frame, &same);
      for (int i = 0; i < 3; ++i) {
        TEST_CHECK(fabs(same.norm[i] - cc.frame.norm[i]) < 1.0e-14);
        TEST_CHECK(fabs(same.tau1[i] - cc.frame.tau1[i]) < 1.0e-14);
        TEST_CHECK(fabs(same.tau2[i] - cc.frame.tau2[i]) < 1.0e-14);
      }
    }
  }
  gkyl_gr_spacetime_release(kerr);
  gkyl_wave_geom_release(wave_geom);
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
  {"carry_frame", test_carry_frame},
  {NULL, NULL}
};

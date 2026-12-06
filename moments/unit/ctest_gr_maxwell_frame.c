#include <acutest.h>
#include <math.h>
#include <stdlib.h>

#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_maxwell_frame.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_maxwell_priv.h>

static const double sample_points[][3] = {{1.3, 0.4, 0.7},  {-0.9, 1.1, -0.3}, {0.8, 0.0, 0.0},
                                          {0.2, -0.7, 1.5}, {-1.6, -0.5, 0.4}, {0.45, 0.35, 0.3}};
#define NUM_SAMPLE_POINTS ((int)(sizeof(sample_points) / sizeof(sample_points[0])))

static double
levi_civita(int i, int j, int k)
{
  return 0.5 * (i - j) * (j - k) * (k - i);
}

static double
rand_unit(void)
{
  return 2.0 * rand() / RAND_MAX - 1.0;
}

// Flux of the state q = sqrt(gamma) [D^i, B^i, phi, psi] in coordinate direction dir, written in
// coordinates: E_k = alpha gamma_kl D^l/sqrt(gamma) + [klm] beta^l B^m,
// H_k = alpha gamma_kl B^l/sqrt(gamma) - [klm] beta^l D^m, F(D^i) = -[i dir k] H_k +
// chi gamma^{i dir} phi, F(B^i) = [i dir k] E_k + gam gamma^{i dir} psi, F(phi) = chi D^dir,
// F(psi) = gam B^dir.
static void
coord_flux(
  const struct gkyl_gr_metric_point *mp, int dir, double chi, double gam, const double *q,
  double *flux
)
{
  double inv[3][3];
  double sqrt_det = sqrt(gkyl_gr_metric_point_inv(mp, inv));
  const double *dvec = &q[0], *bvec = &q[3];
  double efld[3], hfld[3];
  for (int k = 0; k < 3; ++k) {
    efld[k] = 0.0;
    hfld[k] = 0.0;
    for (int l = 0; l < 3; ++l) {
      efld[k] += mp->lapse * mp->metric[k][l] * dvec[l] / sqrt_det;
      hfld[k] += mp->lapse * mp->metric[k][l] * bvec[l] / sqrt_det;
      for (int m = 0; m < 3; ++m) {
        efld[k] += levi_civita(k, l, m) * mp->shift[l] * bvec[m];
        hfld[k] -= levi_civita(k, l, m) * mp->shift[l] * dvec[m];
      }
    }
  }
  for (int i = 0; i < 3; ++i) {
    flux[i] = chi * inv[i][dir] * q[6];
    flux[3 + i] = gam * inv[i][dir] * q[7];
    for (int k = 0; k < 3; ++k) {
      flux[i] -= levi_civita(i, dir, k) * hfld[k];
      flux[3 + i] += levi_civita(i, dir, k) * efld[k];
    }
  }
  flux[6] = chi * dvec[dir];
  flux[7] = gam * bvec[dir];
}

// Inverse of an 8 x 8 matrix by Gauss-Jordan elimination with partial pivoting.
static void
invert8(const double a[8][8], double ainv[8][8])
{
  double m[8][16];
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      m[i][j] = a[i][j];
      m[i][8 + j] = i == j ? 1.0 : 0.0;
    }
  }
  for (int c = 0; c < 8; ++c) {
    int piv = c;
    for (int r = c + 1; r < 8; ++r) {
      if (fabs(m[r][c]) > fabs(m[piv][c])) {
        piv = r;
      }
    }
    for (int j = 0; j < 16; ++j) {
      double tmp = m[c][j];
      m[c][j] = m[piv][j];
      m[piv][j] = tmp;
    }
    double d = 1.0 / m[c][c];
    for (int j = 0; j < 16; ++j) {
      m[c][j] *= d;
    }
    for (int r = 0; r < 8; ++r) {
      if (r != c) {
        double f = m[r][c];
        for (int j = 0; j < 16; ++j) {
          m[r][j] -= f * m[c][j];
        }
      }
    }
  }
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      ainv[i][j] = m[i][8 + j];
    }
  }
}

// |A| = A sign(A), with sign(A) from the Newton iteration S <- (S + S^-1)/2.
static void
matrix_abs(const double a[8][8], double aabs[8][8])
{
  double s[8][8], sinv[8][8];
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      s[i][j] = a[i][j];
    }
  }
  for (int it = 0; it < 200; ++it) {
    invert8(s, sinv);
    double change = 0.0;
    for (int i = 0; i < 8; ++i) {
      for (int j = 0; j < 8; ++j) {
        double snew = 0.5 * (s[i][j] + sinv[i][j]);
        change = fmax(change, fabs(snew - s[i][j]));
        s[i][j] = snew;
      }
    }
    if (change < 1.0e-15) {
      break;
    }
  }
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      aabs[i][j] = 0.0;
      for (int k = 0; k < 8; ++k) {
        aabs[i][j] += a[i][k] * s[k][j];
      }
    }
  }
}

// Frame of the lower face of a cell in direction dir, at a metric point.
static void
face_frame(
  const struct gkyl_gr_metric_point *mp, const struct gkyl_wave_cell_geom *cell_geom, int dir,
  struct gkyl_gr_face_frame *frame
)
{
  gkyl_gr_metric_point_face_frame(
    mp, cell_geom->norm[dir], cell_geom->tau1[dir], cell_geom->tau2[dir], frame
  );
}

// The frame flux (Lax or upwind) of two states, in coordinate components.
static void
frame_numerical_flux(
  const struct gkyl_gr_face_frame *frame, double chi, double gam, bool upwind, const double *ql,
  const double *qr, double *flux
)
{
  double c_phi = chi * frame->lenr / frame->lapse, c_psi = gam * frame->lenr / frame->lapse;
  double ql_loc[8], qr_loc[8], flux_loc[8];
  gkyl_gr_maxwell_frame_rot_to_local(frame->tau1, frame->tau2, frame->norm, ql, ql_loc);
  gkyl_gr_maxwell_frame_rot_to_local(frame->tau1, frame->tau2, frame->norm, qr, qr_loc);
  if (upwind) {
    gkyl_gr_maxwell_frame_upwind_flux(
      frame->lenr, frame->shift, c_phi, c_psi, ql_loc, qr_loc, flux_loc
    );
  } else {
    gkyl_gr_maxwell_frame_lax_flux(
      frame->lenr, frame->shift, c_phi, c_psi, ql_loc, qr_loc, flux_loc
    );
  }
  gkyl_gr_maxwell_frame_rot_to_global(frame->tau1, frame->tau2, frame->norm, flux_loc, flux);
}

static void
check_spacetime(const struct gkyl_gr_spacetime *spacetime, double chi, double gam, bool is_flat)
{
  double lower[3] = {-2.0, -2.0, -2.0}, upper[3] = {2.0, 2.0, 2.0};
  int cells[3] = {4, 4, 4};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 3, lower, upper, cells);
  struct gkyl_range range;
  gkyl_range_init_from_shape(&range, 3, cells);
  struct gkyl_wave_geom *wave_geom = gkyl_wave_geom_new(&grid, &range, 0, 0, false);
  int idx[3] = {1, 2, 3};
  const struct gkyl_wave_cell_geom *cell_geom = gkyl_wave_geom_get(wave_geom, idx);

  srand(11);
  for (int p = 0; p < NUM_SAMPLE_POINTS; ++p) {
    const double *xc = sample_points[p];
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, xc[0], xc[1], xc[2], &mp);
    double inv[3][3];
    gkyl_gr_metric_point_inv(&mp, inv);

    for (int dir = 0; dir < 3; ++dir) {
      struct gkyl_gr_face_frame frame;
      face_frame(&mp, cell_geom, dir, &frame);

      double ql[8], qr[8];
      for (int i = 0; i < 8; ++i) {
        ql[i] = rand_unit();
        qr[i] = rand_unit();
      }

      // Round trip of the rotations.
      double q_loc[8], q_back[8];
      gkyl_gr_maxwell_frame_rot_to_local(frame.tau1, frame.tau2, frame.norm, ql, q_loc);
      gkyl_gr_maxwell_frame_rot_to_global(frame.tau1, frame.tau2, frame.norm, q_loc, q_back);
      for (int i = 0; i < 8; ++i) {
        TEST_CHECK(fabs(q_back[i] - ql[i]) < 1.0e-14);
      }

      // Either numerical flux of two equal states is the flux of the equations in coordinates.
      double fl[8], fr[8], flux[8];
      coord_flux(&mp, dir, chi, gam, ql, fl);
      coord_flux(&mp, dir, chi, gam, qr, fr);
      for (int upwind = 0; upwind < 2; ++upwind) {
        frame_numerical_flux(&frame, chi, gam, upwind, ql, ql, flux);
        for (int i = 0; i < 8; ++i) {
          TEST_CHECK(fabs(flux[i] - fl[i]) < 1.0e-13);
          TEST_MSG(
            "point %d dir %d comp %d: frame flux %.15e, coordinate flux %.15e", p, dir, i, flux[i],
            fl[i]
          );
        }
      }

      // Lax flux with the largest coordinate speed.
      double sgnn = sqrt(inv[dir][dir]);
      double smax = fmax(fmax(chi, gam) * sgnn, mp.lapse * sgnn + fabs(mp.shift[dir]));
      frame_numerical_flux(&frame, chi, gam, false, ql, qr, flux);
      for (int i = 0; i < 8; ++i) {
        double ref = 0.5 * (fl[i] + fr[i]) - 0.5 * smax * (qr[i] - ql[i]);
        TEST_CHECK(fabs(flux[i] - ref) < 1.0e-13);
      }

      // Upwind flux against |A| of the coordinate flux matrix. The iteration for |A| needs
      // non-zero speeds: with a zero correction speed the reference uses 1e-7 in its place, and
      // the comparison is at that accuracy.
      double chi_ref = fmax(chi, 1.0e-7), gam_ref = fmax(gam, 1.0e-7);
      double tol = (chi_ref == chi && gam_ref == gam) ? 1.0e-11 : 1.0e-6;
      double amat[8][8], aabs[8][8];
      for (int j = 0; j < 8; ++j) {
        double unit[8] = {0.0}, col[8];
        unit[j] = 1.0;
        coord_flux(&mp, dir, chi_ref, gam_ref, unit, col);
        for (int i = 0; i < 8; ++i) {
          amat[i][j] = col[i];
        }
      }
      matrix_abs(amat, aabs);
      // |A| is finite and squares to A A.
      for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
          double abs_sq = 0.0, a_sq = 0.0;
          for (int k = 0; k < 8; ++k) {
            abs_sq += aabs[i][k] * aabs[k][j];
            a_sq += amat[i][k] * amat[k][j];
          }
          TEST_CHECK(isfinite(aabs[i][j]));
          TEST_CHECK(fabs(abs_sq - a_sq) < 1.0e-9);
        }
      }
      frame_numerical_flux(&frame, chi, gam, true, ql, qr, flux);
      for (int i = 0; i < 8; ++i) {
        double ref = 0.5 * (fl[i] + fr[i]);
        for (int j = 0; j < 8; ++j) {
          ref -= 0.5 * aabs[i][j] * (qr[j] - ql[j]);
        }
        TEST_CHECK(isfinite(flux[i]));
        TEST_CHECK(fabs(flux[i] - ref) < tol);
        TEST_MSG(
          "point %d dir %d comp %d: upwind flux %.15e, from |A| %.15e", p, dir, i, flux[i], ref
        );
      }

      if (is_flat) {
        // The flux of the flat equations (x is the normal; the frame is the identity for dir 0).
        double flat[8];
        gkyl_maxwell_flux(1.0, chi, gam, q_loc, flat);
        double q_flux[8];
        gkyl_gr_maxwell_frame_flux(frame.lenr, frame.shift, chi, gam, q_loc, q_flux);
        for (int i = 0; i < 8; ++i) {
          TEST_CHECK(q_flux[i] == flat[i]);
        }
      }
    }
  }
  gkyl_wave_geom_release(wave_geom);
}

void
test_minkowski(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);
  check_spacetime(spacetime, 1.0, 1.0, true);
  check_spacetime(spacetime, 0.7, 1.3, true);
  gkyl_gr_spacetime_release(spacetime);
}

void
test_schwarzschild(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.3, 0.0, 0.0, 0.0, 0.0);
  check_spacetime(spacetime, 1.0, 1.0, false);
  check_spacetime(spacetime, 0.7, 1.3, false);
  gkyl_gr_spacetime_release(spacetime);
}

void
test_kerr(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.3, 0.9, 0.1, -0.2, 0.05);
  check_spacetime(spacetime, 1.0, 1.0, false);
  check_spacetime(spacetime, 0.7, 1.3, false);
  check_spacetime(spacetime, 0.0, 0.0, false);
  gkyl_gr_spacetime_release(spacetime);
}

TEST_LIST = {
  {"minkowski", test_minkowski},
  {"schwarzschild", test_schwarzschild},
  {"kerr", test_kerr},
  {NULL, NULL}
};

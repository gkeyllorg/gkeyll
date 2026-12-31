#include <acutest.h>
#include <math.h>
#include <stdlib.h>

#include <gkyl_const.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_maxwell_frame.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_maxwell.h>
#include <gkyl_wv_maxwell_priv.h>
#include "ctest_wv_face.h"

static const double sample_points[][3] = {{1.3, 0.4, 0.7},  {-0.9, 1.1, -0.3}, {0.8, 0.0, 0.0},
                                          {0.2, -0.7, 1.5}, {-1.6, -0.5, 0.4}, {0.45, 0.35, 0.3}};
#define NUM_SAMPLE_POINTS ((int)(sizeof(sample_points) / sizeof(sample_points[0])))

static double
levi_civita(int i, int j, int k)
{
  return 0.5 * (i - j) * (j - k) * (k - i);
}

// Face flux of gkyl_maxwell_frame_face_flux through a face of the frame given, prepared with the
// correction speeds e_fact and b_fact.
static double
frame_face_flux(
  enum gkyl_maxwell_frame_rp rp_type, double tau, double c, double e_fact, double b_fact,
  const struct gkyl_gr_face_frame *frame, const double *ql, const double *qr, double *flux
)
{
  struct gkyl_maxwell_frame_face face;
  gkyl_maxwell_frame_face_init(
    e_fact, b_fact, 1.0, frame->norm, frame->tau1, frame->tau2, frame->lenr, frame->shift, &face
  );
  return gkyl_maxwell_frame_face_flux(
    gkyl_maxwell_frame_numerical_flux_func(rp_type), tau, c, &face, ql, qr, flux
  );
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
  gkyl_maxwell_frame_rot_to_local(frame->tau1, frame->tau2, frame->norm, ql, ql_loc);
  gkyl_maxwell_frame_rot_to_local(frame->tau1, frame->tau2, frame->norm, qr, qr_loc);
  if (upwind) {
    gkyl_maxwell_frame_roe_flux(
      frame->lenr, frame->shift, c_phi, c_psi, 1.0, ql_loc, qr_loc, flux_loc
    );
  } else {
    gkyl_maxwell_frame_lax_flux(frame->lenr, frame->shift, c_phi, c_psi, ql_loc, qr_loc, flux_loc);
  }
  gkyl_maxwell_frame_rot_to_global(frame->tau1, frame->tau2, frame->norm, flux_loc, flux);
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
      gkyl_maxwell_frame_rot_to_local(frame.tau1, frame.tau2, frame.norm, ql, q_loc);
      gkyl_maxwell_frame_rot_to_global(frame.tau1, frame.tau2, frame.norm, q_loc, q_back);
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
        gkyl_maxwell_frame_flux(frame.lenr, frame.shift, chi, gam, q_loc, q_flux);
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

// Wave geometry of a Cartesian grid: its cells give the flat triple of each face.
static struct gkyl_wave_geom *
flat_wave_geom(void)
{
  double lower[3] = {-2.0, -2.0, -2.0}, upper[3] = {2.0, 2.0, 2.0};
  int cells[3] = {4, 4, 4};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 3, lower, upper, cells);
  struct gkyl_range range;
  gkyl_range_init_from_shape(&range, 3, cells);
  return gkyl_wave_geom_new(&grid, &range, 0, 0, false);
}

// Random state of the equations with the speed of light c: E and psi of order 1, B and phi of
// order 1/c.
static void
rand_state(double c, double *q)
{
  for (int i = 0; i < 8; ++i) {
    q[i] = rand_unit();
  }
  for (int i = 3; i < 7; ++i) {
    q[i] /= c;
  }
}

// Scale of component i of a state of rand_state: 1 for E and psi, 1/c for B and phi.
static double
comp_scale(double c, int i)
{
  return (i >= 3 && i < 7) ? 1.0 / c : 1.0;
}

// Face flux of flat space with the speed of light c, in the frames of the three faces of a
// Cartesian cell, against the Cartesian flux (gkyl_maxwell_flux) with the Roe fluctuations of the
// finite-volume Maxwell equation object (Roe flux) or the largest speed c max(1, e_fact, b_fact)
// (Lax flux).
static void
check_flat(double c, double e_fact, double b_fact)
{
  struct gkyl_wave_geom *wave_geom = flat_wave_geom();
  int idx[3] = {1, 2, 3};
  const struct gkyl_wave_cell_geom *cell_geom = gkyl_wave_geom_get(wave_geom, idx);
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);
  struct gkyl_gr_metric_point mp;
  gkyl_gr_spacetime_metric_point(spacetime, 0.0, 0.3, -0.2, 0.5, &mp);
  struct gkyl_wv_eqn *maxwell = gkyl_wv_maxwell_new(c, e_fact, b_fact, false);

  const double smax_ref = c * fmax(1.0, fmax(e_fact, b_fact));
  const double taus[3] = {0.0, 0.37, 1.0};
  srand(7);
  for (int dir = 0; dir < 3; ++dir) {
    struct gkyl_gr_face_frame frame;
    face_frame(&mp, cell_geom, dir, &frame);
    for (int trial = 0; trial < 4; ++trial) {
      double ql[8], qr[8];
      rand_state(c, ql);
      rand_state(c, qr);
      double ql_loc[8], qr_loc[8], dq[8], fl[8], fr[8];
      gkyl_maxwell_frame_rot_to_local(frame.tau1, frame.tau2, frame.norm, ql, ql_loc);
      gkyl_maxwell_frame_rot_to_local(frame.tau1, frame.tau2, frame.norm, qr, qr_loc);
      for (int i = 0; i < 8; ++i) {
        dq[i] = qr_loc[i] - ql_loc[i];
      }
      gkyl_maxwell_flux(c, e_fact, b_fact, ql_loc, fl);
      gkyl_maxwell_flux(c, e_fact, b_fact, qr_loc, fr);
      double waves[6 * 8], speeds[6], amdq[8], apdq[8];
      gkyl_wv_eqn_waves(
        maxwell, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, dq, ql_loc, qr_loc, 1.0, 1.0,
        waves, speeds
      );
      gkyl_wv_eqn_qfluct(
        maxwell, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql_loc, qr_loc, 1.0, 1.0,
        waves, speeds, amdq, apdq
      );

      for (int it = 0; it < 3; ++it) {
        for (int roe = 0; roe < 2; ++roe) {
          enum gkyl_maxwell_frame_rp rp_type = roe ? GKYL_MAXWELL_FRAME_RP_ROE :
                                                     GKYL_MAXWELL_FRAME_RP_LAX;
          double ref_loc[8], ref[8], flux[8];
          for (int i = 0; i < 8; ++i) {
            double diss = roe ? taus[it] * (apdq[i] - amdq[i]) : smax_ref * dq[i];
            ref_loc[i] = 0.5 * (fl[i] + fr[i]) - 0.5 * diss;
          }
          gkyl_maxwell_frame_rot_to_global(frame.tau1, frame.tau2, frame.norm, ref_loc, ref);
          double smax = frame_face_flux(rp_type, taus[it], c, e_fact, b_fact, &frame, ql, qr, flux);
          TEST_CHECK(fabs(smax - smax_ref) <= 1.0e-15 * smax_ref);
          for (int i = 0; i < 8; ++i) {
            // Every term of row i is of the size of smax times the state in row i.
            double scale = smax_ref * (fabs(ql[i]) + fabs(qr[i]));
            TEST_CHECK(fabs(flux[i] - ref[i]) <= 1.0e-14 * scale);
            TEST_MSG(
              "c %g dir %d roe %d tau %g comp %d: face flux %.16e, reference %.16e", c, dir, roe,
              taus[it], i, flux[i], ref[i]
            );
          }
        }
      }
    }
  }
  gkyl_wv_eqn_release(maxwell);
  gkyl_gr_spacetime_release(spacetime);
  gkyl_wave_geom_release(wave_geom);
}

void
test_flat(void)
{
  const double cs[3] = {1.0, 2.0, GKYL_SPEED_OF_LIGHT};
  for (int k = 0; k < 3; ++k) {
    check_flat(cs[k], 1.0, 1.0);
    check_flat(cs[k], 0.7, 1.3);
    check_flat(cs[k], 0.0, 0.0);
  }
}

static double
dot3(const double *a, const double *b)
{
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Random right-handed orthonormal triple: a unit normal n and tangents t1, t2 = n x t1.
static void
rand_triple(double *n, double *t1, double *t2)
{
  double a[3] = {rand_unit(), rand_unit(), rand_unit()};
  double b[3] = {rand_unit(), rand_unit(), rand_unit()};
  double len_a = sqrt(dot3(a, a));
  for (int i = 0; i < 3; ++i) {
    n[i] = a[i] / len_a;
  }
  double bn = dot3(b, n);
  for (int i = 0; i < 3; ++i) {
    t1[i] = b[i] - bn * n[i];
  }
  double len_t1 = sqrt(dot3(t1, t1));
  for (int i = 0; i < 3; ++i) {
    t1[i] /= len_t1;
  }
  t2[0] = n[1] * t1[2] - n[2] * t1[1];
  t2[1] = n[2] * t1[0] - n[0] * t1[2];
  t2[2] = n[0] * t1[1] - n[1] * t1[0];
}

// Wall fluxes (gkyl_maxwell_frame_face_wall_flux) through faces of flat space with random unit
// normals, with the speed of light c:
//   * the face flux between the state and its reflection in the frame of the face, built in
//     Cartesian components, on the side edge_sign gives;
//   * with lenr and shift times an area, and the area given to gkyl_maxwell_frame_face_init, the
//     flux and the speed are those of the unit area times the area;
//   * with the upwind Roe flux (tau = 1) a perfect electrical conductor has no tangential E at the
//     face, so the flux of B is along the normal, and a symmetry plane has no tangential B, so the
//     flux of E is along the normal.
static void
check_wall_flux(double c, double e_fact, double b_fact)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);
  struct gkyl_gr_metric_point mp;
  gkyl_gr_spacetime_metric_point(spacetime, 0.0, 0.3, -0.2, 0.5, &mp);
  const double pec[8] = {1.0, -1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0};
  const double sym[8] = {-1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0};
  const double smax_ref = c * fmax(1.0, fmax(e_fact, b_fact));
  enum gkyl_maxwell_frame_rp rps[4] = {
    GKYL_MAXWELL_FRAME_RP_ROE, GKYL_MAXWELL_FRAME_RP_ROE, GKYL_MAXWELL_FRAME_RP_ROE,
    GKYL_MAXWELL_FRAME_RP_LAX
  };
  const double taus[4] = {0.0, 0.4, 1.0, 0.0};
  srand(11);
  for (int trial = 0; trial < 6; ++trial) {
    double n[3], t1[3], t2[3];
    rand_triple(n, t1, t2);
    struct gkyl_gr_face_frame frame;
    gkyl_gr_metric_point_face_frame(&mp, n, t1, t2, &frame);
    double area = 0.5 + 0.25 * trial, shift_a[3];
    for (int i = 0; i < 3; ++i) {
      shift_a[i] = area * frame.shift[i];
    }
    struct gkyl_maxwell_frame_face face, face_a;
    gkyl_maxwell_frame_face_init(
      e_fact, b_fact, 1.0, frame.norm, frame.tau1, frame.tau2, frame.lenr, frame.shift, &face
    );
    gkyl_maxwell_frame_face_init(
      e_fact, b_fact, area, frame.norm, frame.tau1, frame.tau2, area * frame.lenr, shift_a, &face_a
    );
    double q[8];
    rand_state(c, q);
    for (int is_pec = 0; is_pec < 2; ++is_pec) {
      const double *sign = is_pec ? pec : sym;
      // The reflection in Cartesian components.
      double q_refl[8];
      for (int f = 0; f < 2; ++f) {
        const double *v = &q[3 * f];
        double vn = dot3(v, frame.norm), v1 = dot3(v, frame.tau1), v2 = dot3(v, frame.tau2);
        for (int i = 0; i < 3; ++i) {
          q_refl[3 * f + i] = sign[3 * f] * vn * frame.norm[i] +
                              sign[3 * f + 1] * v1 * frame.tau1[i] +
                              sign[3 * f + 2] * v2 * frame.tau2[i];
        }
      }
      q_refl[6] = sign[6] * q[6];
      q_refl[7] = sign[7] * q[7];
      for (int r = 0; r < 4; ++r) {
        for (int es = -1; es <= 1; es += 2) {
          double flux[8], flux_a[8], ref[8];
          double smax = gkyl_maxwell_frame_face_wall_flux(
            gkyl_maxwell_frame_numerical_flux_func(rps[r]), taus[r], c, &face, sign, es, q, flux
          );
          double smax_a = gkyl_maxwell_frame_face_wall_flux(
            gkyl_maxwell_frame_numerical_flux_func(rps[r]), taus[r], c, &face_a, sign, es, q, flux_a
          );
          const double *ql = es < 0 ? q_refl : q, *qr = es < 0 ? q : q_refl;
          double smax_face = gkyl_maxwell_frame_face_flux(
            gkyl_maxwell_frame_numerical_flux_func(rps[r]), taus[r], c, &face, ql, qr, ref
          );
          TEST_CHECK(fabs(smax - smax_face) <= 1.0e-14 * smax_ref);
          TEST_CHECK(fabs(smax_a - area * smax) <= 1.0e-14 * area * smax_ref);
          for (int i = 0; i < 8; ++i) {
            // Every term of row i is of the size of smax times a component of the size of row i.
            double scale = smax_ref * comp_scale(c, i);
            TEST_CHECK(fabs(flux[i] - ref[i]) <= 1.0e-14 * scale);
            TEST_MSG(
              "c %g %s rp %d tau %g edge %d comp %d: wall flux %.16e, face flux %.16e", c,
              is_pec ? "PEC" : "SYM", rps[r], taus[r], es, i, flux[i], ref[i]
            );
            TEST_CHECK(fabs(flux_a[i] - area * flux[i]) <= 1.0e-14 * area * scale);
          }
          if (rps[r] == GKYL_MAXWELL_FRAME_RP_ROE && taus[r] == 1.0) {
            // The tangential part of the flux of B (PEC) or of E (symmetry plane).
            const double *f_t = is_pec ? &flux[3] : &flux[0];
            double scale = smax_ref * comp_scale(c, is_pec ? 3 : 0);
            TEST_CHECK(fabs(dot3(f_t, frame.tau1)) <= 1.0e-14 * scale);
            TEST_CHECK(fabs(dot3(f_t, frame.tau2)) <= 1.0e-14 * scale);
            TEST_MSG(
              "c %g %s edge %d: tangential flux %.3e %.3e", c, is_pec ? "PEC" : "SYM", es,
              dot3(f_t, frame.tau1), dot3(f_t, frame.tau2)
            );
          }
        }
      }
    }
  }
  gkyl_gr_spacetime_release(spacetime);
}

void
test_wall_flux(void)
{
  const double cs[3] = {1.0, 2.0, GKYL_SPEED_OF_LIGHT};
  for (int k = 0; k < 3; ++k) {
    check_wall_flux(cs[k], 1.0, 1.0);
    check_wall_flux(cs[k], 0.7, 1.3);
    check_wall_flux(cs[k], 0.0, 0.0);
  }
}

// Roe flux in the frames of the faces of a curvilinear chart of flat space (lapse 1, zero shift,
// spatial metric gamma_ij), with the speed of light c. A jump made of the characteristics that
// move to the right through the face (speeds c lenr, c c_phi, c c_psi) leaves the flux of the left
// state, and one made of those that move to the left the flux of the right state. With tau = 0
// the flux is the mean of the two fluxes, and it is linear in tau.
static void
check_characteristics(double c, const double metric[3][3])
{
  struct gkyl_wave_geom *wave_geom = flat_wave_geom();
  int idx[3] = {1, 2, 3};
  const struct gkyl_wave_cell_geom *cell_geom = gkyl_wave_geom_get(wave_geom, idx);
  struct gkyl_gr_metric_point mp = {.lapse = 1.0};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      mp.metric[i][j] = metric[i][j];
    }
  }
  const double e_fact = 0.7, b_fact = 1.3;
  const enum gkyl_maxwell_frame_rp roe = GKYL_MAXWELL_FRAME_RP_ROE;

  srand(5);
  for (int dir = 0; dir < 3; ++dir) {
    struct gkyl_gr_face_frame frame;
    face_frame(&mp, cell_geom, dir, &frame);
    for (int trial = 0; trial < 4; ++trial) {
      double ql[8], amp[4];
      rand_state(c, ql);
      for (int k = 0; k < 4; ++k) {
        amp[k] = rand_unit();
      }
      // Frame components [D^(n), D^(1), D^(2), B^(n), B^(1), B^(2), phi, psi] of the jumps:
      // D^(1) +- c B^(2), D^(2) -+ c B^(1), D^(n) +- c phi and c B^(n) +- psi.
      double right_loc[8] = {amp[2],      amp[0],     amp[1],     amp[3] / c,
                             -amp[1] / c, amp[0] / c, amp[2] / c, amp[3]};
      double left_loc[8] = {amp[2],     amp[0],      amp[1],      amp[3] / c,
                            amp[1] / c, -amp[0] / c, -amp[2] / c, -amp[3]};
      double jump_r[8], jump_l[8], qr_r[8], qr_l[8];
      gkyl_maxwell_frame_rot_to_global(frame.tau1, frame.tau2, frame.norm, right_loc, jump_r);
      gkyl_maxwell_frame_rot_to_global(frame.tau1, frame.tau2, frame.norm, left_loc, jump_l);
      for (int i = 0; i < 8; ++i) {
        qr_r[i] = ql[i] + jump_r[i];
        qr_l[i] = ql[i] + jump_l[i];
      }

      double f_ql[8], f_qr_r[8], f_qr_l[8];
      frame_face_flux(roe, 1.0, c, e_fact, b_fact, &frame, ql, ql, f_ql);
      frame_face_flux(roe, 1.0, c, e_fact, b_fact, &frame, qr_r, qr_r, f_qr_r);
      frame_face_flux(roe, 1.0, c, e_fact, b_fact, &frame, qr_l, qr_l, f_qr_l);

      double flux_r[8], flux_l[8], flux0[8], flux1[8], flux_t[8];
      frame_face_flux(roe, 1.0, c, e_fact, b_fact, &frame, ql, qr_r, flux_r);
      frame_face_flux(roe, 1.0, c, e_fact, b_fact, &frame, ql, qr_l, flux_l);
      frame_face_flux(roe, 0.0, c, e_fact, b_fact, &frame, ql, qr_r, flux0);
      frame_face_flux(roe, 1.0, c, e_fact, b_fact, &frame, ql, qr_r, flux1);
      frame_face_flux(roe, 0.37, c, e_fact, b_fact, &frame, ql, qr_r, flux_t);
      for (int i = 0; i < 8; ++i) {
        double scale = fabs(f_ql[i]) + fabs(f_qr_r[i]) + fabs(f_qr_l[i]);
        TEST_CHECK(fabs(flux_r[i] - f_ql[i]) <= 1.0e-13 * scale);
        TEST_MSG(
          "c %g dir %d comp %d: right jump %.16e, F(ql) %.16e", c, dir, i, flux_r[i], f_ql[i]
        );
        TEST_CHECK(fabs(flux_l[i] - f_qr_l[i]) <= 1.0e-13 * scale);
        TEST_MSG(
          "c %g dir %d comp %d: left jump %.16e, F(qr) %.16e", c, dir, i, flux_l[i], f_qr_l[i]
        );
        TEST_CHECK(fabs(flux0[i] - 0.5 * (f_ql[i] + f_qr_r[i])) <= 1.0e-13 * scale);
        TEST_CHECK(fabs(flux_t[i] - (flux0[i] + 0.37 * (flux1[i] - flux0[i]))) <= 1.0e-13 * scale);
      }
    }
  }
  gkyl_wave_geom_release(wave_geom);
}

void
test_characteristics(void)
{
  const double cylindrical[3][3] = {{1.0, 0.0, 0.0}, {0.0, 4.0, 0.0}, {0.0, 0.0, 1.0}};
  const double st = sin(0.7);
  const double spherical[3][3] = {{1.0, 0.0, 0.0}, {0.0, 4.0, 0.0}, {0.0, 0.0, 4.0 * st * st}};
  const double skewed[3][3] = {{1.5, 0.3, 0.1}, {0.3, 2.0, -0.2}, {0.1, -0.2, 1.2}};
  const double cs[3] = {1.0, 2.0, GKYL_SPEED_OF_LIGHT};
  for (int k = 0; k < 3; ++k) {
    check_characteristics(cs[k], cylindrical);
    check_characteristics(cs[k], spherical);
    check_characteristics(cs[k], skewed);
  }
}

// Characteristic decomposition with the speed of light c, in a frame with lenr, normal shift b_n
// and correction speeds c_phi, c_psi (no transverse shift): the amplitudes give back the jump;
// the six waves sum to the jump, and with their speeds to the jump of the flux; the Lax waves sum
// to the jump and, with the speeds -+smax, to the jump of the flux; with c = 1 the Roe flux is
// the mean flux minus half the sum of |s| times the waves, for every tau.
static void
check_decomposition(double c)
{
  srand(3);
  for (int trial = 0; trial < 20; ++trial) {
    double lenr = 0.5 + rand_unit() * rand_unit(), b_n = 0.4 * rand_unit();
    double shift[3] = {b_n, 0.0, 0.0};
    double c_phi = fabs(rand_unit()), c_psi = fabs(rand_unit());
    double ql[8], qr[8], dq[8];
    rand_state(c, ql);
    rand_state(c, qr);
    for (int i = 0; i < 8; ++i) {
      dq[i] = qr[i] - ql[i];
    }
    double amp[8], back[8];
    gkyl_maxwell_frame_char_amp(c, dq, amp);
    gkyl_maxwell_frame_char_recomp(c, amp, back);
    for (int i = 0; i < 8; ++i) {
      TEST_CHECK(fabs(back[i] - dq[i]) <= 1.0e-14 * comp_scale(c, i));
      TEST_MSG("c %g trial %d comp %d: %.16e %.16e", c, trial, i, back[i], dq[i]);
    }

    double waves[6 * 8], fl[8], fr[8];
    gkyl_maxwell_frame_waves(c, dq, waves);
    gkyl_maxwell_frame_flux_c(c, lenr, shift, c_phi, c_psi, ql, fl);
    gkyl_maxwell_frame_flux_c(c, lenr, shift, c_phi, c_psi, qr, fr);
    const double s[6] = {-c * c_psi, c * c_psi,         -c * c_phi,
                         c * c_phi,  c * (-lenr - b_n), c * (lenr - b_n)};
    for (int i = 0; i < 8; ++i) {
      double sum = 0.0, sum_s = 0.0;
      for (int k = 0; k < 6; ++k) {
        sum += waves[8 * k + i];
        sum_s += s[k] * waves[8 * k + i];
      }
      double df = fr[i] - fl[i];
      TEST_CHECK(fabs(sum - dq[i]) <= 1.0e-14 * comp_scale(c, i));
      TEST_CHECK(fabs(sum_s - df) <= 1.0e-14 * c * (fabs(fl[i]) + fabs(fr[i]) + 1.0 / c));
      TEST_MSG("c %g trial %d comp %d: sum s W %.16e, dF %.16e", c, trial, i, sum_s, df);
    }

    double smax = c * gkyl_maxwell_frame_max_speed(lenr, shift, c_phi, c_psi), lax[16];
    gkyl_maxwell_frame_lax_waves(ql, qr, fl, fr, smax, lax);
    for (int i = 0; i < 8; ++i) {
      double df = fr[i] - fl[i];
      TEST_CHECK(fabs(lax[i] + lax[8 + i] - dq[i]) <= 1.0e-14 * comp_scale(c, i));
      TEST_CHECK(
        fabs(smax * (lax[8 + i] - lax[i]) - df) <= 1.0e-14 * (fabs(fl[i]) + fabs(fr[i]) + smax)
      );
    }

    if (c == 1.0) {
      const double taus[3] = {0.0, 0.37, 1.0};
      for (int it = 0; it < 3; ++it) {
        double roe[8];
        gkyl_maxwell_frame_roe_flux(lenr, shift, c_phi, c_psi, taus[it], ql, qr, roe);
        for (int i = 0; i < 8; ++i) {
          double ref = 0.5 * (fl[i] + fr[i]);
          for (int k = 0; k < 6; ++k) {
            ref -= 0.5 * taus[it] * fabs(s[k]) * waves[8 * k + i];
          }
          TEST_CHECK(fabs(roe[i] - ref) <= 1.0e-14 * (fabs(fl[i]) + fabs(fr[i]) + 1.0));
          TEST_MSG(
            "tau %g trial %d comp %d: Roe %.16e, from waves %.16e", taus[it], trial, i, roe[i], ref
          );
        }
      }
    }
  }
}

void
test_decomposition(void)
{
  const double cs[3] = {1.0, 2.0, GKYL_SPEED_OF_LIGHT};
  for (int k = 0; k < 3; ++k) {
    check_decomposition(cs[k]);
  }
}

// Metric of a node from a metric point: gamma_ij, gamma^ij (in the order xx, xy, xz, yy, yz, zz)
// and sqrt(det gamma_ij).
static struct gkyl_gr_node_metric
node_metric(const struct gkyl_gr_metric_point *mp)
{
  const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  double inv[3][3];
  struct gkyl_gr_node_metric nm;
  nm.lapse = mp->lapse;
  nm.sqrt_det = sqrt(gkyl_gr_metric_point_inv(mp, inv));
  for (int i = 0; i < 3; ++i) {
    nm.shift[i] = mp->shift[i];
  }
  for (int k = 0; k < 6; ++k) {
    nm.metric[k] = mp->metric[comp[k][0]][comp[k][1]];
    nm.metric_inv[k] = inv[comp[k][0]][comp[k][1]];
  }
  return nm;
}

// Fluxes of gkyl_maxwell_node_flux with the speed of light c: along each direction, c S^-1 F(S q)
// with F the flux in coordinates (coord_flux), the face flux of the frame of a face of that
// direction for equal states on its two sides, and in flat space in Cartesian coordinates the
// flux of gkyl_maxwell_flux (x direction).
static void
check_node_flux(
  const struct gkyl_gr_spacetime *spacetime, double c, double e_fact, double b_fact, bool is_flat
)
{
  struct gkyl_wave_geom *wave_geom = flat_wave_geom();
  int idx[3] = {1, 2, 3};
  const struct gkyl_wave_cell_geom *cell_geom = gkyl_wave_geom_get(wave_geom, idx);
  const double s[8] = {1.0, 1.0, 1.0, c, c, c, c, 1.0};

  srand(17);
  for (int p = 0; p < NUM_SAMPLE_POINTS; ++p) {
    const double *xc = sample_points[p];
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(spacetime, 0.0, xc[0], xc[1], xc[2], &mp);
    struct gkyl_gr_node_metric nm = node_metric(&mp);
    for (int trial = 0; trial < 3; ++trial) {
      double q[8], q_s[8];
      rand_state(c, q);
      double norm_s = 0.0;
      for (int i = 0; i < 8; ++i) {
        q_s[i] = s[i] * q[i];
        norm_s += fabs(q_s[i]);
      }
      double flux[3][8];
      gkyl_maxwell_node_flux(c, e_fact, b_fact, &nm, q, flux);

      for (int dir = 0; dir < 3; ++dir) {
        double ref_s[8], face[8];
        coord_flux(&mp, dir, e_fact, b_fact, q_s, ref_s);
        struct gkyl_gr_face_frame frame;
        face_frame(&mp, cell_geom, dir, &frame);
        frame_face_flux(GKYL_MAXWELL_FRAME_RP_LAX, 0.0, c, e_fact, b_fact, &frame, q, q, face);
        for (int i = 0; i < 8; ++i) {
          // Every term of row i is of the size of c/s_i times the scaled state.
          double scale = c / s[i] * norm_s;
          double ref = c / s[i] * ref_s[i];
          TEST_CHECK(fabs(flux[dir][i] - ref) <= 1.0e-13 * scale);
          TEST_MSG(
            "c %g point %d dir %d comp %d: node flux %.16e, coordinate flux %.16e", c, p, dir, i,
            flux[dir][i], ref
          );
          TEST_CHECK(fabs(flux[dir][i] - face[i]) <= 1.0e-13 * scale);
          TEST_MSG(
            "c %g point %d dir %d comp %d: node flux %.16e, face flux %.16e", c, p, dir, i,
            flux[dir][i], face[i]
          );
        }
      }
      if (is_flat) {
        double flat[8];
        gkyl_maxwell_flux(c, e_fact, b_fact, q, flat);
        for (int i = 0; i < 8; ++i) {
          TEST_CHECK(fabs(flux[0][i] - flat[i]) <= 1.0e-15 * c / s[i] * norm_s);
        }
      }
    }
  }
  gkyl_wave_geom_release(wave_geom);
}

void
test_node_flux(void)
{
  struct gkyl_gr_spacetime *spacetimes[3] = {
    gkyl_gr_minkowski_new(false), gkyl_gr_blackhole_new(false, 0.3, 0.0, 0.0, 0.0, 0.0),
    gkyl_gr_blackhole_new(false, 0.3, 0.9, 0.1, -0.2, 0.05)
  };
  const double cs[3] = {1.0, 2.0, GKYL_SPEED_OF_LIGHT};
  for (int st = 0; st < 3; ++st) {
    for (int k = 0; k < 3; ++k) {
      check_node_flux(spacetimes[st], cs[k], 1.0, 1.0, st == 0);
      check_node_flux(spacetimes[st], cs[k], 0.7, 1.3, st == 0);
    }
    gkyl_gr_spacetime_release(spacetimes[st]);
  }
}

TEST_LIST = {
  {"minkowski", test_minkowski},
  {"schwarzschild", test_schwarzschild},
  {"kerr", test_kerr},
  {"flat", test_flat},
  {"wall_flux", test_wall_flux},
  {"characteristics", test_characteristics},
  {"decomposition", test_decomposition},
  {"node_flux", test_node_flux},
  {NULL, NULL}
};

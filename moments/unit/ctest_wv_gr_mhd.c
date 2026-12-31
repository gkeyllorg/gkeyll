#include <acutest.h>
#include <math.h>
#include <stdlib.h>

#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_euler_source_priv.h>
#include <gkyl_gr_mhd_source_priv.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_gr_mhd.h>
#include <gkyl_wv_gr_mhd_priv.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_sr_mhd.h>
#include "ctest_wv_char_speeds.h"
#include "ctest_wv_face.h"

static const double gas_gamma = 5.0 / 3.0;

// Uniform deviate in (lo, hi).
// Fluctuations of the waves of the object with their speeds through the face of the test, lenr s -
// shift, as a solver passes them (gkyl_wave_prop).
static void
face_qfluct(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double phil, double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  int nw = type == GKYL_WV_LOW_ORDER_FLUX ? 2 : eqn->num_waves;
  double sf[9], lenr = ctest_wv_geom->lenr[ctest_wv_dir],
                shift = ctest_wv_geom->shift[ctest_wv_dir][0];
  for (int k = 0; k < nw; ++k) {
    sf[k] = lenr * s[k] - shift;
  }
  gkyl_wv_eqn_qfluct(
    eqn, ctest_wv_geom, ctest_wv_dir, type, ql, qr, phil, phir, waves, sf, amdq, apdq
  );
}

// Projections of the object on its characteristic fields, and their speeds, at the face of the
// test.
static void
face_cons_to_riem(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *qin, double *wout
)
{
  gr_mhd_cons_to_riem(eqn, ctest_wv_geom, ctest_wv_dir, qstate, qin, wout);
}

static void
face_riem_to_cons(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *win, double *qout
)
{
  gr_mhd_riem_to_cons(eqn, ctest_wv_geom, ctest_wv_dir, qstate, win, qout);
}

static void
face_riem_speeds(const struct gkyl_wv_eqn *eqn, const double *qlocal, double *speeds)
{
  gr_mhd_riem_speeds(eqn, ctest_wv_geom, ctest_wv_dir, qlocal, speeds);
}

static double
rnd(double lo, double hi)
{
  return lo + (hi - lo) * drand48();
}

// Largest relative difference of two arrays, against a scale of at least 1.
static double
rel_diff(int n, const double *a, const double *b)
{
  double scale = 1.0, diff = 0.0;
  for (int i = 0; i < n; ++i) {
    scale = fmax(scale, fmax(fabs(a[i]), fabs(b[i])));
    diff = fmax(diff, fabs(a[i] - b[i]));
  }
  return diff / scale;
}

// The solvers, and those of SR MHD they use in the frame of a face.
enum { NUM_RP = 3 };
static const enum gkyl_wv_gr_mhd_rp gr_rps[NUM_RP] = {
  WV_GR_MHD_RP_HLLD, WV_GR_MHD_RP_HLL, WV_GR_MHD_RP_LAX
};
static const enum gkyl_wv_sr_mhd_rp sr_rps[NUM_RP] = {
  WV_SR_MHD_RP_HLLD, WV_SR_MHD_RP_HLL, WV_SR_MHD_RP_LAX
};

static struct gkyl_wv_eqn *
gr_mhd_new_wall(
  enum gkyl_wv_gr_mhd_rp rp, enum gkyl_wv_mhd_div_constraint divb, double ch,
  enum gkyl_wv_excision_bc excision_bc
)
{
  return gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = gas_gamma,
    .rp_type = rp,
    .divergence_constraint = divb,
    .glm_ch = ch,
    .glm_alpha = 0.2,
    .excision_bc = excision_bc,
  });
}

static struct gkyl_wv_eqn *
gr_mhd_new(enum gkyl_wv_gr_mhd_rp rp, enum gkyl_wv_mhd_div_constraint divb, double ch)
{
  return gr_mhd_new_wall(rp, divb, ch, GKYL_WV_EXCISION_COPY);
}

// Metric of a Kerr hole (M = 1, a = 0.7, Kerr-Schild) at a random point with r in (1.2, 8) (inside
// and outside of the horizon r = 1.71), and the point.
static void
random_metric(const struct gkyl_gr_spacetime *st, double *xp, struct gkyl_gr_metric_point *mp)
{
  double r = rnd(1.2, 8.0), th = rnd(0.2, M_PI - 0.2), ph = rnd(0.0, 2.0 * M_PI);
  xp[0] = r * sin(th) * cos(ph);
  xp[1] = r * sin(th) * sin(ph);
  xp[2] = r * cos(th);
  st->metric_point_func(st, 0.0, xp[0], xp[1], xp[2], mp);
}

// Random admissible primitive variables at a point (velocity and field with their index up).
static void
random_prim(const struct gkyl_gr_metric_point *mp, double *rho, double *pr, double *vel, double *mag)
{
  struct gr_mhd_frame fr;
  gr_mhd_frame_from_metric(mp, &fr);
  double vf[3], bf[3], vn = 0.0;
  for (int a = 0; a < 3; ++a) {
    vf[a] = rnd(-1.0, 1.0);
    bf[a] = rnd(-2.0, 2.0);
    vn += vf[a] * vf[a];
  }
  double vmag = rnd(0.0, 0.9) / sqrt(vn);
  for (int i = 0; i < 3; ++i) {
    vel[i] = mag[i] = 0.0;
    for (int a = 0; a < 3; ++a) {
      vel[i] += fr.e[a][i] * vf[a] * vmag;
      mag[i] += fr.e[a][i] * bf[a];
    }
  }
  *rho = rnd(0.1, 2.0);
  *pr = rnd(0.01, 1.0);
}

// Geometry of the faces of a cell with the frame of a face perpendicular to direction d.
static struct gkyl_wave_cell_geom
face_geom(const struct gkyl_gr_metric_point *mp, int d)
{
  double legs[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
  struct gkyl_gr_face_frame ff;
  gkyl_gr_metric_point_face_frame(mp, legs[d], legs[(d + 1) % 3], legs[(d + 2) % 3], &ff);
  struct gkyl_wave_cell_geom cg = {.kappa = 1.0};
  cg.lenr[d] = ff.lenr;
  for (int i = 0; i < 3; ++i) {
    cg.norm[d][i] = ff.norm[i];
    cg.tau1[d][i] = ff.tau1[i];
    cg.tau2[d][i] = ff.tau2[i];
    cg.shift[d][i] = ff.shift[i];
  }
  return cg;
}

static void
test_ctor(void)
{
  const int nwaves[NUM_RP] = {7, 4, 4};
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *eqn = gr_mhd_new(gr_rps[r], GKYL_MHD_DIVB_GLM, 0.0);
    TEST_CHECK(eqn->type == GKYL_EQN_GR_MHD);
    TEST_CHECK(gkyl_wv_gr_mhd_rp_type(eqn) == gr_rps[r]);
    TEST_CHECK(gkyl_wv_sr_mhd_rp_type(eqn) == sr_rps[r]);
    TEST_CHECK(gkyl_wv_gr_mhd_excision_bc(eqn) == GKYL_WV_EXCISION_COPY);
    TEST_CHECK(gkyl_wv_eqn_is_mhd(eqn));
    TEST_CHECK(eqn->num_equations == 9);
    TEST_CHECK(eqn->num_waves == nwaves[r]);
    TEST_CHECK(eqn->num_diag == 9);
    TEST_CHECK(eqn->flux_func && eqn->flux_jump);
    TEST_CHECK(eqn->waves_func && eqn->qfluct_func && eqn->check_inv_func && eqn->max_speed_func);
    TEST_CHECK(gkyl_wv_mhd_divergence_constraint(eqn) == GKYL_MHD_DIVB_GLM);
    TEST_CHECK(gkyl_wv_mhd_glm_ch_is_adaptive(eqn));
    TEST_CHECK(gkyl_wv_mhd_glm_alpha(eqn) == 0.2);
    gkyl_wv_mhd_set_glm_ch(eqn, 0.6);
    TEST_CHECK(gkyl_wv_mhd_glm_ch(eqn) == 0.6);
    gkyl_wv_eqn_release(eqn);
  }
  // The default solver is HLL.
  struct gkyl_wv_eqn *eqn = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = gas_gamma,
  });
  TEST_CHECK(gkyl_wv_gr_mhd_rp_type(eqn) == WV_GR_MHD_RP_HLL);
  gkyl_wv_eqn_release(eqn);
}

// With the flat face of Minkowski space the object is the SR MHD object, but for its two
// divergence waves: those of the SR object hold the jump of the flux over their speed, those of
// this object the jump of the state (the same for D, B_n and psi), with the same fluctuations.
static void
test_flat(void)
{
  struct gkyl_gr_metric_point mp = {.lapse = 1.0};
  for (int i = 0; i < 3; ++i) {
    mp.metric[i][i] = 1.0;
  }
  struct gkyl_wave_cell_geom cg = face_geom(&mp, 0);
  srand48(7);
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *gr = gr_mhd_new(gr_rps[r], GKYL_MHD_DIVB_GLM, 0.8);
    struct gkyl_wv_eqn *sr = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = gas_gamma,
      .rp_type = sr_rps[r],
      .divergence_constraint = GKYL_MHD_DIVB_GLM,
      .glm_ch = 0.8,
    });
    ctest_wv_set_face(&cg, 0);
    for (int n = 0; n < 50; ++n) {
      double ql[9], qr[9], rho, pr, vel[3], mag[3];
      random_prim(&mp, &rho, &pr, vel, mag);
      gkyl_wv_gr_mhd_cons_vars(gr, &mp, rho, pr, vel, mag, rnd(-0.5, 0.5), ql);
      random_prim(&mp, &rho, &pr, vel, mag);
      gkyl_wv_gr_mhd_cons_vars(gr, &mp, rho, pr, vel, mag, rnd(-0.5, 0.5), qr);

      // SR state of the same primitive variables.
      double w = 1.0 / sqrt(1.0 - (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]));
      double u[3] = {w * vel[0], w * vel[1], w * vel[2]}, qsr[9];
      gkyl_wv_sr_mhd_cons_vars(sr, rho, pr / rho, u, mag, qr[8], qsr);
      TEST_CHECK(rel_diff(9, qsr, qr) < 1.0e-14);

      double delta[9], wg[81], ws[81], sg[9], ss[9], ag[9], pg[9], as[9], ps[9];
      for (int i = 0; i < 9; ++i) {
        delta[i] = qr[i] - ql[i];
      }
      // The characteristic amplitudes of the jump at the left state, and back.
      double rg[9], rs[9], back[9];
      gr_mhd_cons_to_riem(gr, ctest_wv_geom, ctest_wv_dir, ql, delta, rg);
      sr_mhd_cons_to_riem(sr, ql, delta, rs);
      gr_mhd_riem_to_cons(gr, ctest_wv_geom, ctest_wv_dir, ql, rg, back);
      TEST_CHECK(rel_diff(9, rg, rs) < 1.0e-10);
      TEST_CHECK(rel_diff(9, back, delta) < 1.0e-10);
      double mg = gkyl_wv_eqn_waves(
        gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, wg, sg
      );
      double ms = gkyl_wv_eqn_waves(
        sr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, ws, ss
      );
      face_qfluct(gr, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, wg, sg, ag, pg);
      gkyl_wv_eqn_qfluct(
        sr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, ws, ss, as, ps
      );
      TEST_CHECK(fabs(mg - ms) < 1.0e-14);
      int last = gr->num_waves - 1;
      TEST_CHECK(rel_diff(9 * (gr->num_waves - 2), &wg[9], &ws[9]) < 1.0e-13);
      const int same[3] = {0, 5, 8};
      for (int i = 0; i < 3; ++i) {
        TEST_CHECK(fabs(wg[same[i]] - ws[same[i]]) < 1.0e-13);
        TEST_CHECK(fabs(wg[9 * last + same[i]] - ws[9 * last + same[i]]) < 1.0e-13);
      }
      TEST_CHECK(rel_diff(gr->num_waves, sg, ss) < 1.0e-14);
      TEST_CHECK(rel_diff(9, ag, as) < 1.0e-13);
      TEST_CHECK(rel_diff(9, pg, ps) < 1.0e-13);
    }
    gkyl_wv_eqn_release(gr);
    gkyl_wv_eqn_release(sr);
  }
}

// Faces of a Kerr hole, inside and outside of the horizon: the frame components keep the
// invariants, the fluctuations sum to the jump of the flux through the face (with the speeds of
// wave_prop, lenr s - shift), the waves sum to the jump of the state, masked sides carry nothing.
static void
test_face(void)
{
  struct gkyl_gr_spacetime *st = gkyl_gr_blackhole_new(false, 1.0, 0.7, 0.0, 0.0, 0.0);
  srand48(11);
  for (int r = 0; r < NUM_RP; ++r) {
    for (int g = 0; g < 2; ++g) {
      enum gkyl_wv_mhd_div_constraint divb = g == 0 ? GKYL_MHD_DIVB_GLM : GKYL_MHD_DIVB_NONE;
      struct gkyl_wv_eqn *eqn = gr_mhd_new(gr_rps[r], divb, 0.9);
      for (int n = 0; n < 200; ++n) {
        double xp[3];
        struct gkyl_gr_metric_point mp;
        random_metric(st, xp, &mp);
        int d = n % 3;
        struct gkyl_wave_cell_geom cg = face_geom(&mp, d);
        ctest_wv_set_face(&cg, d);

        double ql[9], qr[9], rho, pr, vel[3], mag[3];
        random_prim(&mp, &rho, &pr, vel, mag);
        gkyl_wv_gr_mhd_cons_vars(eqn, &mp, rho, pr, vel, mag, rnd(-0.5, 0.5), ql);
        random_prim(&mp, &rho, &pr, vel, mag);
        gkyl_wv_gr_mhd_cons_vars(eqn, &mp, rho, pr, vel, mag, rnd(-0.5, 0.5), qr);
        TEST_CHECK(
          gkyl_wv_eqn_check_inv(eqn, ctest_wv_geom, ctest_wv_dir, ql) &&
          gkyl_wv_eqn_check_inv(eqn, ctest_wv_geom, ctest_wv_dir, qr)
        );

        // Invariants of the frame: gamma^ij S_i S_j, gamma_ij B^i B^j, S_i B^i.
        double inv[3][3], qlo[9], qback[9];
        gkyl_gr_metric_point_inv(&mp, inv);
        gkyl_wv_eqn_rotate_to_local(eqn, cg.tau1[d], cg.tau2[d], cg.norm[d], ql, qlo);
        gkyl_wv_eqn_rotate_to_global(eqn, cg.tau1[d], cg.tau2[d], cg.norm[d], qlo, qback);
        TEST_CHECK(rel_diff(9, qback, ql) < 1.0e-13);
        double s2 = 0.0, b2 = 0.0, sb = 0.0, s2l = 0.0, b2l = 0.0, sbl = 0.0;
        for (int i = 0; i < 3; ++i) {
          sb += ql[1 + i] * ql[5 + i];
          sbl += qlo[1 + i] * qlo[5 + i];
          s2l += qlo[1 + i] * qlo[1 + i];
          b2l += qlo[5 + i] * qlo[5 + i];
          for (int j = 0; j < 3; ++j) {
            s2 += inv[i][j] * ql[1 + i] * ql[1 + j];
            b2 += mp.metric[i][j] * ql[5 + i] * ql[5 + j];
          }
        }
        TEST_CHECK(fabs(s2 - s2l) < 1.0e-12 * fmax(1.0, s2));
        TEST_CHECK(fabs(b2 - b2l) < 1.0e-12 * fmax(1.0, b2));
        TEST_CHECK(fabs(sb - sbl) < 1.0e-12 * fmax(1.0, fabs(sb)));

        double qll[9], qrl[9], delta[9], fl[9], fr[9];
        gkyl_wv_eqn_rotate_to_local(eqn, cg.tau1[d], cg.tau2[d], cg.norm[d], ql, qll);
        gkyl_wv_eqn_rotate_to_local(eqn, cg.tau1[d], cg.tau2[d], cg.norm[d], qr, qrl);
        for (int i = 0; i < 9; ++i) {
          delta[i] = qrl[i] - qll[i];
        }
        eqn->flux_func(eqn, ctest_wv_geom, ctest_wv_dir, qll, fl);
        eqn->flux_func(eqn, ctest_wv_geom, ctest_wv_dir, qrl, fr);
        for (int k = 0; k < 2; ++k) {
          enum gkyl_wv_flux_type ft = k == 0 ? GKYL_WV_HIGH_ORDER_FLUX : GKYL_WV_LOW_ORDER_FLUX;
          double waves[81], s[9], amdq[9], apdq[9], fjump[9], wsum[9] = {0.0};
          gkyl_wv_eqn_waves(
            eqn, ctest_wv_geom, ctest_wv_dir, ft, delta, qll, qrl, 1.0, 1.0, waves, s
          );
          // The low-order flux is the local Lax flux of the full system: two waves.
          int nw = k == 0 ? eqn->num_waves : 2;
          for (int mw = 0; mw < nw; ++mw) {
            s[mw] = cg.lenr[d] * s[mw] - cg.shift[d][0];
            for (int i = 0; i < 9; ++i) {
              wsum[i] += waves[9 * mw + i];
            }
          }
          gkyl_wv_eqn_qfluct(
            eqn, ctest_wv_geom, ctest_wv_dir, ft, qll, qrl, 1.0, 1.0, waves, s, amdq, apdq
          );
          for (int i = 0; i < 9; ++i) {
            fjump[i] = amdq[i] + apdq[i];
          }
          double fd[9];
          for (int i = 0; i < 9; ++i) {
            fd[i] = fr[i] - fl[i];
          }
          TEST_CHECK(rel_diff(9, fjump, fd) < 1.0e-12);
          TEST_CHECK(rel_diff(9, wsum, delta) < 1.0e-12);
          TEST_MSG("rp %d divb %d n %d flux %d", r, g, n, k);

          // A masked side: no waves, no fluctuations.
          double mw_max = gkyl_wv_eqn_waves(
            eqn, ctest_wv_geom, ctest_wv_dir, ft, delta, qll, qrl, -1.0, 1.0, waves, s
          );
          face_qfluct(eqn, ft, qll, qrl, 1.0, -1.0, waves, s, amdq, apdq);
          double tot = fabs(mw_max);
          for (int i = 0; i < 9; ++i) {
            tot += fabs(amdq[i]) + fabs(apdq[i]);
          }
          for (int i = 0; i < 9 * nw; ++i) {
            tot += fabs(waves[i]);
          }
          TEST_CHECK(tot == 0.0);
        }
      }
      gkyl_wv_eqn_release(eqn);
    }
  }
  gkyl_gr_spacetime_release(st);
}

// Conserved and primitive variables are inverse to one another.
static void
test_state_funcs(void)
{
  struct gkyl_gr_spacetime *st = gkyl_gr_blackhole_new(false, 1.0, 0.7, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *eqn = gr_mhd_new(WV_GR_MHD_RP_HLL, GKYL_MHD_DIVB_GLM, 0.0);
  srand48(3);
  for (int n = 0; n < 200; ++n) {
    double xp[3], q[9], v[9], rho, pr, vel[3], mag[3], psi = rnd(-1.0, 1.0);
    struct gkyl_gr_metric_point mp;
    random_metric(st, xp, &mp);
    random_prim(&mp, &rho, &pr, vel, mag);
    gkyl_wv_gr_mhd_cons_vars(eqn, &mp, rho, pr, vel, mag, psi, q);
    TEST_CHECK(gkyl_wv_gr_mhd_prim_vars(eqn, &mp, q, v));
    double ref[9] = {rho, pr, vel[0], vel[1], vel[2], mag[0], mag[1], mag[2], psi};
    TEST_CHECK(rel_diff(9, v, ref) < 1.0e-10);
    TEST_MSG("n %d diff %g", n, rel_diff(9, v, ref));
  }
  gkyl_wv_eqn_release(eqn);
  gkyl_gr_spacetime_release(st);
}

// Geometric source of the momentum, of the energy and of the field (without GLM), against the
// stress of the comoving field
// in coordinate components: S^ij = (rho h + b^2) W^2 v^i v^j + (p + b^2/2) gamma^ij - b^i b^j,
// S_i = (rho h + b^2) W^2 v_i - b^0 b_i, E = (rho h + b^2) W^2 - p - b^2/2 - (b^0)^2, with
// b^0 = W v.B, b^i = B^i/W + b^0 v^i, and -sqrt(gamma) B^j d_j beta^i. Without field, the source
// of GR Euler.
static void
test_source_stress(void)
{
  struct gkyl_gr_spacetime *st = gkyl_gr_blackhole_new(false, 1.0, 0.7, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *eqn = gr_mhd_new(WV_GR_MHD_RP_HLL, GKYL_MHD_DIVB_NONE, 0.0);
  struct sr_euler_eos eos = sr_euler_eos_init(WV_SR_EULER_EOS_IDEAL, gas_gamma, 3);
  srand48(5);
  for (int n = 0; n < 200; ++n) {
    double xp[3], q[9], rho, pr, vel[3], mag[3];
    struct gkyl_gr_metric_point mp;
    random_metric(st, xp, &mp);
    random_prim(&mp, &rho, &pr, vel, mag);
    if (n % 4 == 0) {
      mag[0] = mag[1] = mag[2] = 0.0;
    }
    gkyl_wv_gr_mhd_cons_vars(eqn, &mp, rho, pr, vel, mag, 0.0, q);
    struct gr_mhd_source_cell cell = {.mp = mp};
    gr_mhd_frame_from_metric(&mp, &cell.frame);
    for (int i = 0; i < 3; ++i) {
      cell.dlapse_face[i] = mp.dlapse[i];
      for (int j = 0; j < 3; ++j) {
        cell.dshift_face[i][j] = mp.dshift[i][j];
      }
    }
    double rate[9];
    gr_mhd_source_rate(&eos, 0.0, &cell, q, rate);

    double inv[3][3], g[3][3];
    gkyl_gr_metric_point_inv(&mp, inv);
    double det = 0.0, vlow[3], v2 = 0.0, vb = 0.0, bb = 0.0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        g[i][j] = mp.metric[i][j];
      }
    }
    det = g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1]) -
          g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0]) +
          g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]);
    for (int i = 0; i < 3; ++i) {
      vlow[i] = 0.0;
      for (int j = 0; j < 3; ++j) {
        vlow[i] += g[i][j] * vel[j];
        bb += g[i][j] * mag[i] * mag[j];
      }
      v2 += vlow[i] * vel[i];
      vb += vlow[i] * mag[i];
    }
    double w = 1.0 / sqrt(1.0 - v2), b0 = w * vb, b2 = bb / (w * w) + vb * vb;
    double h = 1.0 + gas_gamma / (gas_gamma - 1.0) * pr / rho, wt = (rho * h + b2) * w * w;
    double bcon[3], blow[3], sij[3][3], scov[3], scon[3], smix[3][3];
    for (int i = 0; i < 3; ++i) {
      bcon[i] = mag[i] / w + b0 * vel[i];
    }
    for (int i = 0; i < 3; ++i) {
      blow[i] = g[i][0] * bcon[0] + g[i][1] * bcon[1] + g[i][2] * bcon[2];
      scov[i] = wt * vlow[i] - b0 * blow[i];
      for (int j = 0; j < 3; ++j) {
        sij[i][j] = wt * vel[i] * vel[j] + (pr + 0.5 * b2) * inv[i][j] - bcon[i] * bcon[j];
      }
    }
    for (int j = 0; j < 3; ++j) {
      scon[j] = inv[j][0] * scov[0] + inv[j][1] * scov[1] + inv[j][2] * scov[2];
      for (int k = 0; k < 3; ++k) {
        smix[j][k] = sij[j][0] * g[0][k] + sij[j][1] * g[1][k] + sij[j][2] * g[2][k];
      }
    }
    double energy = wt - pr - 0.5 * b2 - b0 * b0, sq = sqrt(det), ref[5] = {0.0};
    for (int j = 0; j < 3; ++j) {
      double acc = -energy * mp.dlapse[j];
      for (int i = 0; i < 3; ++i) {
        acc += scov[i] * mp.dshift[j][i];
        for (int k = 0; k < 3; ++k) {
          acc += 0.5 * mp.lapse * sij[i][k] * mp.dmetric[j][i][k];
        }
      }
      ref[1 + j] = sq * acc;
    }
    double acc = 0.0;
    for (int j = 0; j < 3; ++j) {
      acc -= scon[j] * mp.dlapse[j];
      for (int k = 0; k < 3; ++k) {
        acc += smix[j][k] * mp.dshift[j][k];
        for (int i = 0; i < 3; ++i) {
          acc += 0.5 * sij[i][j] * mp.shift[k] * mp.dmetric[k][i][j];
        }
      }
    }
    ref[4] = sq * acc;
    TEST_CHECK(rel_diff(5, rate, ref) < 1.0e-11);
    TEST_MSG("n %d diff %g", n, rel_diff(5, rate, ref));
    TEST_CHECK(fabs(sq - cell.frame.sqrt_det) < 1.0e-13 * sq);
    // Induction: -sqrt(gamma) B^j d_j beta^i; psi has no source without GLM.
    for (int i = 0; i < 3; ++i) {
      double rb = 0.0;
      for (int j = 0; j < 3; ++j) {
        rb -= q[5 + j] * mp.dshift[j][i];
      }
      TEST_CHECK(fabs(rate[5 + i] - rb) < 1.0e-13 * fmax(1.0, fabs(rb)));
    }
    TEST_CHECK(rate[8] == 0.0);

    if (n % 4 == 0) {
      double qh[5] = {q[0], q[1], q[2], q[3], q[4]}, rh[5];
      gr_euler_source_rate(&eos, &mp, qh, rh);
      TEST_CHECK(rel_diff(5, rate, rh) < 1.0e-11);
    }
  }
  gkyl_wv_eqn_release(eqn);
  gkyl_gr_spacetime_release(st);
}

// GLM terms against central differences of sqrt(gamma) beta^i and sqrt(gamma) alpha gamma^ij:
//   psi: c_h sqrt(gamma) B^i d_i alpha - psi d_i (sqrt(gamma) beta^i),
//   B^i: c_h psi d_j (sqrt(gamma) alpha gamma^ij) (with the induction term -sqrt(gamma) B^j d_j beta^i).
static void
test_source_glm(void)
{
  struct gkyl_gr_spacetime *st = gkyl_gr_blackhole_new(false, 1.0, 0.7, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *eqn = gr_mhd_new(WV_GR_MHD_RP_HLL, GKYL_MHD_DIVB_GLM, 0.0);
  struct sr_euler_eos eos = sr_euler_eos_init(WV_SR_EULER_EOS_IDEAL, gas_gamma, 3);
  double ch = 0.7, hd = 1.0e-5;
  srand48(9);
  for (int n = 0; n < 100; ++n) {
    double xp[3], q[9], rho, pr, vel[3], mag[3];
    struct gkyl_gr_metric_point mp;
    random_metric(st, xp, &mp);
    random_prim(&mp, &rho, &pr, vel, mag);
    gkyl_wv_gr_mhd_cons_vars(eqn, &mp, rho, pr, vel, mag, rnd(-1.0, 1.0), q);
    struct gr_mhd_source_cell cell = {.mp = mp};
    gr_mhd_frame_from_metric(&mp, &cell.frame);
    for (int i = 0; i < 3; ++i) {
      cell.dlapse_face[i] = mp.dlapse[i];
      for (int j = 0; j < 3; ++j) {
        cell.dshift_face[i][j] = mp.dshift[i][j];
      }
    }
    double rate[9];
    gr_mhd_source_rate(&eos, ch, &cell, q, rate);

    // d_j (sqrt(gamma) beta^j) and d_j (sqrt(gamma) alpha gamma^ij), by central differences.
    double div_a = 0.0, div_g[3] = {0.0, 0.0, 0.0};
    for (int j = 0; j < 3; ++j) {
      for (int sgn = -1; sgn <= 1; sgn += 2) {
        double x[3] = {xp[0], xp[1], xp[2]};
        x[j] += sgn * hd;
        struct gkyl_gr_metric_point m;
        st->metric_point_func(st, 0.0, x[0], x[1], x[2], &m);
        struct gr_mhd_frame fr;
        gr_mhd_frame_from_metric(&m, &fr);
        double inv[3][3];
        gkyl_gr_metric_point_inv(&m, inv);
        div_a += sgn * fr.sqrt_det * m.shift[j] / (2.0 * hd);
        for (int i = 0; i < 3; ++i) {
          div_g[i] += sgn * fr.sqrt_det * m.lapse * inv[i][j] / (2.0 * hd);
        }
      }
    }
    double sq = cell.frame.sqrt_det, rpsi = -q[8] * div_a / sq;
    for (int i = 0; i < 3; ++i) {
      rpsi += ch * q[5 + i] * mp.dlapse[i];
      double rb = ch * q[8] * div_g[i] / sq;
      for (int j = 0; j < 3; ++j) {
        rb -= q[5 + j] * mp.dshift[j][i];
      }
      TEST_CHECK(fabs(rate[5 + i] - rb) < 1.0e-7 * fmax(1.0, fabs(rb)));
    }
    TEST_CHECK(fabs(rate[8] - rpsi) < 1.0e-7 * fmax(1.0, fabs(rpsi)));
    TEST_MSG("n %d psi %g ref %g", n, rate[8], rpsi);
  }
  gkyl_wv_eqn_release(eqn);
  gkyl_gr_spacetime_release(st);
}

// Face of a flat metric whose frame is the coordinate basis, with lenr and the shift through it.
static void
flat_face(struct gkyl_wv_eqn *eqn, double lenr, double shift)
{
  struct gkyl_wave_cell_geom cg = {.kappa = 1.0};
  cg.lenr[0] = lenr;
  cg.shift[0][0] = shift;
  for (int i = 0; i < 3; ++i) {
    cg.norm[0][i] = i == 0 ? 1.0 : 0.0;
    cg.tau1[0][i] = i == 1 ? 1.0 : 0.0;
    cg.tau2[0][i] = i == 2 ? 1.0 : 0.0;
  }
  ctest_wv_set_face(&cg, 0);
}

// Flux through the face of the test between two states in its frame: the
// flux of the left state through the face plus the left-going fluctuation.
static void
face_numerical_flux(struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *flux)
{
  double delta[9], waves[81], s[9], amdq[9], apdq[9];
  for (int i = 0; i < 9; ++i) {
    delta[i] = qr[i] - ql[i];
  }
  gkyl_wv_eqn_waves(
    eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, waves, s
  );
  face_qfluct(eqn, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, waves, s, amdq, apdq);
  eqn->flux_func(eqn, ctest_wv_geom, ctest_wv_dir, ql, flux);
  for (int i = 0; i < 9; ++i) {
    flux[i] += amdq[i];
  }
}

// Largest face flux of the components that vanish at a perfectly conducting wall at rest in the
// coordinates: D, S_t (no mass and no tangential stress through the wall) and B_t (no tangential
// electric field in its rest frame), relative to scale.
static double
wall_flux_defect(const double *flux, double scale)
{
  const int comps[5] = {0, 2, 3, 6, 7};
  double defect = 0.0;
  for (int k = 0; k < 5; ++k) {
    defect = fmax(defect, fabs(flux[comps[k]]) / scale);
  }
  return defect;
}

// The image of a state in a wall, on flat faces with lenr and a shift (the wall moves at
// v = shift/lenr in the frame of the face): the image of the image is the state; a gas at rest
// with the wall and without a normal field is its own image; between a state and its image the
// fluxes of D, S_t and B_t through the face vanish for every solver without a shift (the problem
// is a mirror image), and for HLL and HLLD (boost-invariant: their outer speeds are signal speeds)
// with a shift where the state has no normal field (B_n = 0: the divergence scheme acts between
// the states, in the frame of the face, where B_n jumps).
static void
test_wall_image(void)
{
  srand48(29);
  struct gkyl_gr_metric_point flat_mp = {.lapse = 1.0};
  for (int i = 0; i < 3; ++i) {
    flat_mp.metric[i][i] = 1.0;
  }
  struct gkyl_wv_eqn *eqns[NUM_RP];
  for (int r = 0; r < NUM_RP; ++r) {
    eqns[r] = gr_mhd_new(gr_rps[r], GKYL_MHD_DIVB_GLM, 0.9);
  }
  const struct sr_euler_eos *eos = &container_of(eqns[0], struct wv_gr_mhd, sr.eqn)->sr.eos;
  double worst_twice = 0.0, worst_rest = 0.0, worst_flux_rest[NUM_RP] = {0.0};
  double worst_flux_moving[2] = {0.0}, worst_ghost = 0.0, worst_ghost_rest = 0.0;
  for (int n = 0; n < 400; ++n) {
    double rho, pr, vel[3], mag[3], q[9], q_image[9], q_twice[9];
    random_prim(&flat_mp, &rho, &pr, vel, mag);
    double lenr = rnd(0.1, 2.0), v = rnd(-0.8, 0.8), shift = v * lenr, sq = rnd(0.5, 2.0);
    gkyl_wv_gr_mhd_cons_vars(eqns[0], &flat_mp, rho, pr, vel, mag, rnd(-0.5, 0.5), q);
    for (int i = 0; i < 9; ++i) {
      q[i] *= sq;
    }
    gr_mhd_wall_image(eos, lenr, shift, sq, q, q_image);
    gr_mhd_wall_image(eos, lenr, shift, sq, q_image, q_twice);
    double scale = q[0] + q[4] + sq * pr;
    for (int i = 0; i < 9; ++i) {
      worst_twice = fmax(worst_twice, fabs(q_twice[i] - q[i]) / scale);
    }

    // The wall boundary condition of the object is the image on the face of the test
    // (sqrt(gamma) = 1 on the flat face), to the rounding of the copy of
    // gr_mhd_wall_image in the library (products may be contracted differently); without a shift,
    // exactly the reflection of S_n and B_n.
    double ghost[9];
    for (int z = 0; z < 2; ++z) {
      double sh = z == 0 ? shift : 0.0;
      flat_face(eqns[0], lenr, sh);
      gr_mhd_wall_image(eos, lenr, sh, 1.0, q, q_image);
      eqns[0]->wall_bc_func(eqns[0], ctest_wv_geom, ctest_wv_dir, 0.0, 9, q, ghost, 0);
      for (int i = 0; i < 9; ++i) {
        double ref = z == 0 ? q_image[i] : (i == 1 || i == 5 ? -q[i] : q[i]);
        worst_ghost = fmax(worst_ghost, fabs(ghost[i] - ref) / (z == 0 ? scale : 1.0));
        worst_ghost_rest = fmax(worst_ghost_rest, z == 1 ? fabs(ghost[i] - ref) : 0.0);
      }
    }

    // Without a shift, any state; the live state on either side.
    gkyl_wv_gr_mhd_cons_vars(eqns[0], &flat_mp, rho, pr, vel, mag, rnd(-0.5, 0.5), q);
    gr_mhd_wall_image(eos, lenr, 0.0, 1.0, q, q_image);
    scale = q[0] + q[4] + pr;
    bool live_left = n % 2 == 0;
    const double *ql = live_left ? q : q_image, *qr = live_left ? q_image : q;
    for (int r = 0; r < NUM_RP; ++r) {
      double flux[9];
      flat_face(eqns[r], lenr, 0.0);
      face_numerical_flux(eqns[r], ql, qr, flux);
      worst_flux_rest[r] = fmax(worst_flux_rest[r], wall_flux_defect(flux, lenr * scale));
    }

    // With a shift, a state without normal field.
    double mag_t[3] = {0.0, mag[1], mag[2]};
    gkyl_wv_gr_mhd_cons_vars(eqns[0], &flat_mp, rho, pr, vel, mag_t, rnd(-0.5, 0.5), q);
    gr_mhd_wall_image(eos, lenr, shift, 1.0, q, q_image);
    scale = q[0] + q[4] + pr;
    ql = live_left ? q : q_image;
    qr = live_left ? q_image : q;
    for (int r = 0; r < 2; ++r) {
      double flux[9];
      flat_face(eqns[r], lenr, shift);
      face_numerical_flux(eqns[r], ql, qr, flux);
      worst_flux_moving[r] = fmax(worst_flux_moving[r], wall_flux_defect(flux, lenr * scale));
    }

    // At rest with the wall, without normal field.
    double vel_wall[3] = {v, 0.5 * vel[1] * sqrt(1.0 - v * v), 0.5 * vel[2] * sqrt(1.0 - v * v)};
    gkyl_wv_gr_mhd_cons_vars(eqns[0], &flat_mp, rho, pr, vel_wall, mag_t, rnd(-0.5, 0.5), q);
    gr_mhd_wall_image(eos, lenr, shift, 1.0, q, q_image);
    for (int i = 0; i < 9; ++i) {
      worst_rest = fmax(worst_rest, fabs(q_image[i] - q[i]) / (q[0] + q[4] + pr));
    }
  }
  TEST_CHECK(worst_twice < 1.0e-9);
  TEST_MSG("image of the image: %g", worst_twice);
  TEST_CHECK(worst_rest < 1.0e-9);
  TEST_MSG("gas at rest with the wall: %g", worst_rest);
  TEST_CHECK(worst_ghost < 1.0e-10);
  TEST_MSG("wall boundary condition against the image: %g", worst_ghost);
  TEST_CHECK(worst_ghost_rest == 0.0);
  TEST_MSG("wall boundary condition without a shift: %g", worst_ghost_rest);
  for (int r = 0; r < NUM_RP; ++r) {
    TEST_CHECK(worst_flux_rest[r] < 1.0e-12);
    TEST_MSG("solver %d, wall without shift: %g", r, worst_flux_rest[r]);
  }
  for (int r = 0; r < 2; ++r) {
    TEST_CHECK(worst_flux_moving[r] < 1.0e-7);
    TEST_MSG("solver %d, moving wall: %g", r, worst_flux_moving[r]);
  }
  for (int r = 0; r < NUM_RP; ++r) {
    gkyl_wv_eqn_release(eqns[r]);
  }
}

// With GKYL_WV_EXCISION_REFLECT, a masked side is the image of the live side in a wall at rest in
// the coordinates: at faces of a Kerr spacetime outside of its horizon, for every solver and both
// flux types, the waves, speeds and the fluctuation of the live cell are those between the live
// state and its image as two live states; the masked cell takes no fluctuation.
static void
test_excision_wall(void)
{
  srand48(31);
  struct gkyl_gr_spacetime *st = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  double points[3][3] = {{2.5, 0.4, 0.3}, {-1.9, 1.6, -0.5}, {0.3, -2.2, 1.1}};
  int num_faces = 0;
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *eqn =
      gr_mhd_new_wall(gr_rps[r], GKYL_MHD_DIVB_GLM, 0.9, GKYL_WV_EXCISION_REFLECT);
    TEST_CHECK(gkyl_wv_gr_mhd_excision_bc(eqn) == GKYL_WV_EXCISION_REFLECT);
    double worst = 0.0;
    for (int pt = 0; pt < 3; ++pt) {
      struct gkyl_gr_metric_point mp;
      st->metric_point_func(st, 0.0, points[pt][0], points[pt][1], points[pt][2], &mp);
      for (int d = 0; d < 3; ++d) {
        struct gkyl_wave_cell_geom cg = face_geom(&mp, d);
        double lenr = cg.lenr[d], shift = cg.shift[d][0];
        TEST_CHECK(lenr > fabs(shift));
        ctest_wv_set_face(&cg, d);
        num_faces += 1;
        for (int n = 0; n < 20; ++n) {
          double rho, pr, vel[3], mag[3], q[9], q_other[9], q_live[9], q_masked[9], q_image[9];
          double delta[9] = {0.0};
          random_prim(&mp, &rho, &pr, vel, mag);
          gkyl_wv_gr_mhd_cons_vars(eqn, &mp, rho, pr, vel, mag, rnd(-0.5, 0.5), q);
          random_prim(&mp, &rho, &pr, vel, mag);
          gkyl_wv_gr_mhd_cons_vars(eqn, &mp, rho, pr, vel, mag, rnd(-0.5, 0.5), q_other);
          gkyl_wv_eqn_rotate_to_local(eqn, cg.tau1[d], cg.tau2[d], cg.norm[d], q, q_live);
          gkyl_wv_eqn_rotate_to_local(eqn, cg.tau1[d], cg.tau2[d], cg.norm[d], q_other, q_masked);
          // The image of the library (the wall boundary condition on the face): the copy of
          // gr_mhd_wall_image in this file may round differently (contraction of products).
          eqn->wall_bc_func(eqn, ctest_wv_geom, ctest_wv_dir, 0.0, 9, q_live, q_image, 0);
          // The masked cell is the lower one, then the upper one; its state is not read.
          for (int m = 0; m < 2; ++m) {
            double phil = m == 0 ? -1.0 : 1.0, phir = -phil;
            const double *ql = m == 0 ? q_masked : q_live, *qr = m == 0 ? q_live : q_masked;
            const double *ql_ref = m == 0 ? q_image : q_live, *qr_ref = m == 0 ? q_live : q_image;
            for (int k = 0; k < 2; ++k) {
              enum gkyl_wv_flux_type ft = k == 0 ? GKYL_WV_HIGH_ORDER_FLUX : GKYL_WV_LOW_ORDER_FLUX;
              int nw = k == 0 ? eqn->num_waves : 2;
              double waves[81], s[9], amdq[9], apdq[9], waves_ref[81], s_ref[9], amdq_ref[9],
                apdq_ref[9];
              double smax = gkyl_wv_eqn_waves(
                eqn, ctest_wv_geom, ctest_wv_dir, ft, delta, ql, qr, phil, phir, waves, s
              );
              double smax_ref = gkyl_wv_eqn_waves(
                eqn, ctest_wv_geom, ctest_wv_dir, ft, delta, ql_ref, qr_ref, 1.0, 1.0, waves_ref,
                s_ref
              );
              face_qfluct(eqn, ft, ql, qr, phil, phir, waves, s, amdq, apdq);
              face_qfluct(eqn, ft, ql_ref, qr_ref, 1.0, 1.0, waves_ref, s_ref, amdq_ref, apdq_ref);
              double wave_size = 0.0, diff = fabs(smax - smax_ref);
              for (int i = 0; i < 9 * nw; ++i) {
                diff = fmax(diff, fabs(waves[i] - waves_ref[i]));
                wave_size = fmax(wave_size, fabs(waves[i]));
              }
              for (int i = 0; i < nw; ++i) {
                diff = fmax(diff, fabs(s[i] - s_ref[i]));
              }
              const double *fluct_live = m == 0 ? apdq : amdq, *fluct_masked = m == 0 ? amdq : apdq;
              const double *fluct_ref = m == 0 ? apdq_ref : amdq_ref;
              for (int i = 0; i < 9; ++i) {
                diff = fmax(diff, fabs(fluct_live[i] - fluct_ref[i]));
                TEST_CHECK(fluct_masked[i] == 0.0);
              }
              // A state that moves with respect to the wall is not its own image.
              TEST_CHECK(wave_size > 0.0);
              worst = fmax(worst, diff / (1.0 + wave_size));
            }
          }
          // Both sides masked: nothing.
          double waves[81], s[9], amdq[9], apdq[9];
          double smax = gkyl_wv_eqn_waves(
            eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, q_live, q_masked,
            -1.0, -1.0, waves, s
          );
          face_qfluct(
            eqn, GKYL_WV_HIGH_ORDER_FLUX, q_live, q_masked, -1.0, -1.0, waves, s, amdq, apdq
          );
          double tot = fabs(smax);
          for (int i = 0; i < 9; ++i) {
            tot += fabs(amdq[i]) + fabs(apdq[i]);
          }
          TEST_CHECK(tot == 0.0);
        }
      }
    }
    TEST_CHECK(worst < 1.0e-12);
    TEST_MSG("solver %d: masked side against the image as a live state: %g", r, worst);
    gkyl_wv_eqn_release(eqn);
  }
  TEST_CHECK(num_faces == 9 * NUM_RP);
  gkyl_gr_spacetime_release(st);
}

// With GKYL_WV_EXCISION_FIXED_FUNC the masked cells hold a state: the face between a masked and a
// live cell has the waves, the speeds and (for the live cell) the fluctuation of two live cells
// with those states, the masked cell takes no fluctuation, and a face between two masked cells has
// nothing. With GKYL_WV_EXCISION_COPY the face of a masked cell has no waves and no fluctuations.
static void
test_excision_held(void)
{
  srand48(37);
  struct gkyl_gr_spacetime *st = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  struct gkyl_gr_metric_point mp;
  st->metric_point_func(st, 0.0, 2.5, 0.4, 0.3, &mp);
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *held =
      gr_mhd_new_wall(gr_rps[r], GKYL_MHD_DIVB_GLM, 0.9, GKYL_WV_EXCISION_FIXED_FUNC);
    struct gkyl_wv_eqn *copy = gr_mhd_new(gr_rps[r], GKYL_MHD_DIVB_GLM, 0.9);
    TEST_CHECK(gkyl_wv_gr_mhd_excision_bc(held) == GKYL_WV_EXCISION_FIXED_FUNC);
    for (int d = 0; d < 3; ++d) {
      struct gkyl_wave_cell_geom cg = face_geom(&mp, d);
      ctest_wv_set_face(&cg, d);
      ctest_wv_set_face(&cg, d);
      for (int n = 0; n < 20; ++n) {
        double rho, pr, vel[3], mag[3], q[9], ql[9], qr[9], delta[9] = {0.0};
        random_prim(&mp, &rho, &pr, vel, mag);
        gkyl_wv_gr_mhd_cons_vars(held, &mp, rho, pr, vel, mag, rnd(-0.5, 0.5), q);
        gkyl_wv_eqn_rotate_to_local(held, cg.tau1[d], cg.tau2[d], cg.norm[d], q, ql);
        random_prim(&mp, &rho, &pr, vel, mag);
        gkyl_wv_gr_mhd_cons_vars(held, &mp, rho, pr, vel, mag, rnd(-0.5, 0.5), q);
        gkyl_wv_eqn_rotate_to_local(held, cg.tau1[d], cg.tau2[d], cg.norm[d], q, qr);
        for (int k = 0; k < 2; ++k) {
          enum gkyl_wv_flux_type ft = k == 0 ? GKYL_WV_HIGH_ORDER_FLUX : GKYL_WV_LOW_ORDER_FLUX;
          int nw = k == 0 ? held->num_waves : 2;
          double waves_ref[81], s_ref[9], amdq_ref[9], apdq_ref[9];
          double smax_ref = gkyl_wv_eqn_waves(
            held, ctest_wv_geom, ctest_wv_dir, ft, delta, ql, qr, 1.0, 1.0, waves_ref, s_ref
          );
          face_qfluct(held, ft, ql, qr, 1.0, 1.0, waves_ref, s_ref, amdq_ref, apdq_ref);
          // The masked cell is the lower one, the upper one, then both.
          for (int m = 0; m < 3; ++m) {
            double phil = m == 1 ? 1.0 : -1.0, phir = m == 0 ? 1.0 : -1.0;
            double waves[81], s[9], amdq[9], apdq[9];
            double smax = gkyl_wv_eqn_waves(
              held, ctest_wv_geom, ctest_wv_dir, ft, delta, ql, qr, phil, phir, waves, s
            );
            face_qfluct(held, ft, ql, qr, phil, phir, waves, s, amdq, apdq);
            bool is_same = m == 2 ? smax == 0.0 : smax == smax_ref;
            for (int i = 0; i < 9 * nw; ++i) {
              is_same = is_same && waves[i] == (m == 2 ? 0.0 : waves_ref[i]);
            }
            for (int i = 0; i < nw; ++i) {
              is_same = is_same && s[i] == (m == 2 ? 0.0 : s_ref[i]);
            }
            for (int i = 0; i < 9; ++i) {
              is_same = is_same && amdq[i] == (phil < 0.0 ? 0.0 : amdq_ref[i]);
              is_same = is_same && apdq[i] == (phir < 0.0 ? 0.0 : apdq_ref[i]);
            }
            TEST_CHECK(is_same);
            TEST_MSG("solver %d, direction %d, flux type %d, masked side %d", r, d, k, m);

            // Copy: nothing at a face of a masked cell.
            smax = gkyl_wv_eqn_waves(
              copy, ctest_wv_geom, ctest_wv_dir, ft, delta, ql, qr, phil, phir, waves, s
            );
            face_qfluct(copy, ft, ql, qr, phil, phir, waves, s, amdq, apdq);
            double tot = fabs(smax);
            for (int i = 0; i < 9 * nw; ++i) {
              tot += fabs(waves[i]);
            }
            for (int i = 0; i < 9; ++i) {
              tot += fabs(amdq[i]) + fabs(apdq[i]);
            }
            TEST_CHECK(tot == 0.0);
          }
        }
      }
    }
    gkyl_wv_eqn_release(held);
    gkyl_wv_eqn_release(copy);
  }
  gkyl_gr_spacetime_release(st);
}

static double
minmod_limiter(double r, int type)
{
  return fmax(0.0, fmin(1.0, r));
}

// Joint limiter of the waves of the Lax flux: present for the Lax flux only; each of D, the
// momentum (as one vector), tau and the field with psi (as one variable) takes its own factor, on
// every wave (the Lax pair and the two divergence waves).
static void
test_lax_limiter(void)
{
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *eqn = gr_mhd_new(gr_rps[r], GKYL_MHD_DIVB_GLM, 0.9);
    TEST_CHECK((eqn->joint_limiter_func != 0) == (gr_rps[r] == WV_GR_MHD_RP_LAX));
    gkyl_wv_eqn_release(eqn);
  }
  struct gkyl_wv_eqn *lax = gr_mhd_new(WV_GR_MHD_RP_LAX, GKYL_MHD_DIVB_GLM, 0.9);
  TEST_CHECK(lax->num_waves == 4);
  // Waves of the face and of its two neighbours, each variable of the neighbours a multiple of
  // that of the face. D: -0.5 below (factor 0). Momentum: 0.5 below, 2 above (factor 0.5). tau: 1
  // on both sides (factor 1). Field and psi, one variable: 0.25 below, 1 above (factor 0.25); the
  // four waves of psi sum to zero (no jump of the state).
  double base[9] = {1.0, 3.0, 4.0, 0.5, 2.0, 0.25, 2.0, -1.0, 1.0};
  double wfac[4] = {0.1, 0.2, 0.3, 0.4}, wfac_psi[4] = {-0.5, 0.2, -0.2, 0.5};
  double fac_l[9] = {-0.5, 0.5, 0.5, 0.5, 1.0, 0.25, 0.25, 0.25, 0.25};
  double fac_r[9] = {2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  double waves[36], wavesl[36], wavesr[36], out[36];
  for (int w = 0; w < 4; ++w) {
    for (int i = 0; i < 9; ++i) {
      waves[9 * w + i] =
        (i == 8 ? wfac_psi[w] : wfac[w]) * base[i] + (i < 8 ? 0.01 * (w + 1) : 0.0);
      wavesl[9 * w + i] = fac_l[i] * waves[9 * w + i];
      wavesr[9 * w + i] = fac_r[i] * waves[9 * w + i];
    }
  }
  lax->joint_limiter_func(lax, minmod_limiter, 0, wavesl, waves, wavesr, out);
  double fac[9] = {0.0, 0.5, 0.5, 0.5, 1.0, 0.25, 0.25, 0.25, 0.25};
  for (int w = 0; w < 4; ++w) {
    for (int i = 0; i < 9; ++i) {
      TEST_CHECK(fabs(out[9 * w + i] - fac[i] * waves[9 * w + i]) < 1.0e-15);
      TEST_MSG("wave %d component %d", w, i);
    }
  }
  gkyl_wv_eqn_release(lax);
}

// The characteristic fields of the object are those of the flux at a fixed normal field, and it
// gives the product of the Jacobian of the whole flux with a vector (flux_jac_vec_func) in place
// of the parts of a vector (char_parts_func). Its projections on the fields (gr_mhd_cons_to_riem,
// gr_mhd_riem_to_cons) with their speeds (gr_mhd_riem_speeds) are the eigen-decomposition of the
// Jacobian at a fixed normal field: the round trip of a vector, and the eigenvector relation of
// the seven waves of MHD against centred differences of the flux; the product of the Jacobian
// with a vector against the same differences, at random states.
// The Jacobian is that of the flux through a face of a spacetime, lenr A - shift.
static void
test_char_speeds(void)
{
  double gas_gamma = 5.0 / 3.0;
  // Face of a spacetime: a triple orthonormal in a diagonal metric (sqrt(gamma) = 1.188), lenr
  // and a shift with a part along the face.
  struct gkyl_wave_cell_geom cg = {
    .kappa = 1.0,
    .lenr = {1.7},
    .norm = {{1.0 / 1.2, 0.0, 0.0}},
    .tau1 = {{0.0, 1.0 / 0.9, 0.0}},
    .tau2 = {{0.0, 0.0, 1.0 / 1.1}},
    .shift = {{0.3, 0.4, -0.2}},
  };
  double lenr = cg.lenr[0], shift = cg.shift[0][0], sqrt_det = 1.2 * 0.9 * 1.1;
  unsigned seed = 1;
  for (int n = 0; n < 20; ++n) {
    // Without the correction of the divergence and with GLM.
    bool is_glm = n % 2 == 1;
    struct gkyl_wv_eqn *eqn = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = gas_gamma,
      .divergence_constraint = is_glm ? GKYL_MHD_DIVB_GLM : GKYL_MHD_DIVB_NONE,
      .glm_ch = 1.0,
    });
    ctest_wv_set_face(&cg, 0);
    double rho = ctest_wv_rand_in(&seed, 0.5, 1.5), pr = ctest_wv_rand_in(&seed, 0.3, 1.3);
    double vel[3], vel_sq = 0.0;
    for (int i = 0; i < 3; ++i) {
      vel[i] = ctest_wv_rand_in(&seed, -0.4, 0.4);
      vel_sq += vel[i] * vel[i];
    }
    double mag[3], mag_sq = 0.0, vel_mag = 0.0;
    for (int i = 0; i < 3; ++i) {
      mag[i] = ctest_wv_rand_in(&seed, -0.6, 0.6);
      mag_sq += mag[i] * mag[i];
      vel_mag += vel[i] * mag[i];
    }
    double lorentz = 1.0 / sqrt(1.0 - vel_sq),
           enth = 1.0 + gas_gamma / (gas_gamma - 1.0) * pr / rho;
    double q[9];
    q[0] = rho * lorentz;
    for (int i = 0; i < 3; ++i) {
      q[1 + i] = (rho * enth * lorentz * lorentz + mag_sq) * vel[i] - vel_mag * mag[i];
      q[5 + i] = mag[i];
    }
    q[4] = rho * enth * lorentz * lorentz - pr - rho * lorentz + 0.5 * mag_sq +
           0.5 * (vel_sq * mag_sq - vel_mag * vel_mag);
    q[8] = ctest_wv_rand_in(&seed, -0.1, 0.1);
    // The state of the object holds the factor sqrt(gamma).
    for (int i = 0; i < 9; ++i) {
      q[i] *= sqrt_det;
    }
    double vec[9];
    for (int i = 0; i < 9; ++i) {
      vec[i] = ctest_wv_rand_in(&seed, -1.0, 1.0);
    }
    TEST_CHECK(eqn->char_parts_func == 0 && eqn->flux_jac_vec_func != 0);
    TEST_CHECK(
      ctest_wv_proj_round_trip(eqn, face_cons_to_riem, face_riem_to_cons, q, vec) < 1.0e-12
    );
    TEST_CHECK(ctest_wv_char_speeds_jac_diff(eqn, 0, lenr, shift, q, vec) < 1.0e-6);
    for (int p = 1; p < 8; ++p) {
      TEST_CHECK(
        ctest_wv_proj_eig_diff(eqn, face_riem_to_cons, face_riem_speeds, 0, lenr, shift, q, p) <
        1.0e-6
      );
    }
    gkyl_wv_eqn_release(eqn);
  }
}

// The product of the Jacobian of the flux with a vector is the change of the flux with the state,
// without the characteristic fields: at a state and for a vector without transverse velocity and
// field its transverse components are exactly zero, and without a field and a potential so are
// those of the field and of the potential, for both divergence schemes and every equation of
// state.
static void
test_flux_jac_vec_zeros(void)
{
  const enum gkyl_wv_sr_euler_eos eos[3] = {
    WV_SR_EULER_EOS_IDEAL, WV_SR_EULER_EOS_RC, WV_SR_EULER_EOS_SYNGE
  };
  for (int n = 0; n < 6; ++n) {
    struct gkyl_wv_eqn *eqn = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
      .eos = eos[n % 3],
      .gas_gamma = 5.0 / 3.0,
      .vdim = 3,
      .divergence_constraint = n < 3 ? GKYL_MHD_DIVB_GLM : GKYL_MHD_DIVB_NONE,
      .glm_ch = 1.0,
    });
    // Face of a spacetime: a triple orthonormal in a diagonal metric, lenr and a shift with a part
    // along the face.
    struct gkyl_wave_cell_geom cg = {
      .kappa = 1.0,
      .lenr = {1.7},
      .norm = {{1.0 / 1.2, 0.0, 0.0}},
      .tau1 = {{0.0, 1.0 / 0.9, 0.0}},
      .tau2 = {{0.0, 0.0, 1.0 / 1.1}},
      .shift = {{0.3, 0.4, -0.2}},
    };
    ctest_wv_set_face(&cg, 0);
    double out[9];

    double q_aligned[9] = {1.2, 2.1, 0.0, 0.0, 2.5, 0.5, 0.0, 0.0, 0.05};
    double vec_aligned[9] = {0.3, -0.7, 0.0, 0.0, 0.9, 0.2, 0.0, 0.0, -0.4};
    eqn->flux_jac_vec_func(eqn, ctest_wv_geom, ctest_wv_dir, q_aligned, vec_aligned, out);
    TEST_CHECK(out[2] == 0.0 && out[3] == 0.0 && out[6] == 0.0 && out[7] == 0.0);
    TEST_MSG("case %d: transverse components %g %g %g %g", n, out[2], out[3], out[6], out[7]);
    TEST_CHECK(out[1] != 0.0 && out[4] != 0.0);

    double q_gas[9] = {1.2, 2.1, -0.6, 0.3, 2.5, 0.0, 0.0, 0.0, 0.0};
    double vec_gas[9] = {0.3, -0.7, 0.5, 0.2, 0.9, 0.0, 0.0, 0.0, 0.0};
    eqn->flux_jac_vec_func(eqn, ctest_wv_geom, ctest_wv_dir, q_gas, vec_gas, out);
    TEST_CHECK(out[5] == 0.0 && out[6] == 0.0 && out[7] == 0.0 && out[8] == 0.0);
    TEST_MSG("case %d: field components %g %g %g %g", n, out[5], out[6], out[7], out[8]);
    TEST_CHECK(out[2] != 0.0 && out[3] != 0.0);

    gkyl_wv_eqn_release(eqn);
  }
}

TEST_LIST = {
  {"ctor", test_ctor},
  {"flat", test_flat},
  {"face", test_face},
  {"state_funcs", test_state_funcs},
  {"source_stress", test_source_stress},
  {"source_glm", test_source_glm},
  {"wall_image", test_wall_image},
  {"excision_wall", test_excision_wall},
  {"excision_held", test_excision_held},
  {"lax_limiter", test_lax_limiter},
  {"char_speeds", test_char_speeds},
  {"flux_jac_vec_zeros", test_flux_jac_vec_zeros},
  {NULL, NULL}
};

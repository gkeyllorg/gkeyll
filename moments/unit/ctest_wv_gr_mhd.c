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

static const double gas_gamma = 5.0 / 3.0;

// Uniform deviate in (lo, hi).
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

static struct gkyl_wv_eqn *
gr_mhd_new(enum gkyl_wv_sr_mhd_rp rp, enum gkyl_wv_mhd_div_constraint divb, double ch)
{
  return gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = gas_gamma,
    .rp_type = rp,
    .divergence_constraint = divb,
    .glm_ch = ch,
    .glm_alpha = 0.2,
  });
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
  const enum gkyl_wv_sr_mhd_rp rps[] = {WV_SR_MHD_RP_HLL, WV_SR_MHD_RP_LAX, WV_SR_MHD_RP_ROE};
  const int nwaves[] = {4, 4, 9};
  for (int r = 0; r < 3; ++r) {
    struct gkyl_wv_eqn *eqn = gr_mhd_new(rps[r], GKYL_MHD_DIVB_GLM, 0.0);
    TEST_CHECK(eqn->type == GKYL_EQN_GR_MHD);
    TEST_CHECK(gkyl_wv_eqn_is_mhd(eqn));
    TEST_CHECK(eqn->num_equations == 9);
    TEST_CHECK(eqn->num_waves == nwaves[r]);
    TEST_CHECK(eqn->num_diag == 9);
    TEST_CHECK(eqn->set_face_geom_func && eqn->flux_func && eqn->flux_jump);
    TEST_CHECK(eqn->waves_func && eqn->qfluct_func && eqn->check_inv_func && eqn->max_speed_func);
    TEST_CHECK(gkyl_wv_mhd_divergence_constraint(eqn) == GKYL_MHD_DIVB_GLM);
    TEST_CHECK(gkyl_wv_mhd_glm_ch_is_adaptive(eqn));
    TEST_CHECK(gkyl_wv_mhd_glm_alpha(eqn) == 0.2);
    gkyl_wv_mhd_set_glm_ch(eqn, 0.6);
    TEST_CHECK(gkyl_wv_mhd_glm_ch(eqn) == 0.6);
    gkyl_wv_eqn_release(eqn);
  }
}

// With the flat face of Minkowski space the object is the SR MHD object.
static void
test_flat(void)
{
  const enum gkyl_wv_sr_mhd_rp rps[] = {WV_SR_MHD_RP_HLL, WV_SR_MHD_RP_LAX, WV_SR_MHD_RP_ROE};
  struct gkyl_gr_metric_point mp = {.lapse = 1.0};
  for (int i = 0; i < 3; ++i) {
    mp.metric[i][i] = 1.0;
  }
  struct gkyl_wave_cell_geom cg = face_geom(&mp, 0);
  srand48(7);
  for (int r = 0; r < 3; ++r) {
    struct gkyl_wv_eqn *gr = gr_mhd_new(rps[r], GKYL_MHD_DIVB_GLM, 0.8);
    struct gkyl_wv_eqn *sr = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = gas_gamma,
      .rp_type = rps[r],
      .divergence_constraint = GKYL_MHD_DIVB_GLM,
      .glm_ch = 0.8,
    });
    gr->set_face_geom_func(gr, &cg, 0);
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
      double mg = gkyl_wv_eqn_waves(gr, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, wg, sg);
      double ms = gkyl_wv_eqn_waves(sr, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, ws, ss);
      gkyl_wv_eqn_qfluct(gr, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, wg, sg, ag, pg);
      gkyl_wv_eqn_qfluct(sr, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, ws, ss, as, ps);
      TEST_CHECK(fabs(mg - ms) < 1.0e-14);
      TEST_CHECK(rel_diff(9 * gr->num_waves, wg, ws) < 1.0e-13);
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
  const enum gkyl_wv_sr_mhd_rp rps[] = {WV_SR_MHD_RP_HLL, WV_SR_MHD_RP_LAX, WV_SR_MHD_RP_ROE};
  struct gkyl_gr_spacetime *st = gkyl_gr_blackhole_new(false, 1.0, 0.7, 0.0, 0.0, 0.0);
  srand48(11);
  for (int r = 0; r < 3; ++r) {
    for (int g = 0; g < 2; ++g) {
      enum gkyl_wv_mhd_div_constraint divb = g == 0 ? GKYL_MHD_DIVB_GLM : GKYL_MHD_DIVB_NONE;
      struct gkyl_wv_eqn *eqn = gr_mhd_new(rps[r], divb, 0.9);
      for (int n = 0; n < 200; ++n) {
        double xp[3];
        struct gkyl_gr_metric_point mp;
        random_metric(st, xp, &mp);
        int d = n % 3;
        struct gkyl_wave_cell_geom cg = face_geom(&mp, d);
        eqn->set_face_geom_func(eqn, &cg, d);

        double ql[9], qr[9], rho, pr, vel[3], mag[3];
        random_prim(&mp, &rho, &pr, vel, mag);
        gkyl_wv_gr_mhd_cons_vars(eqn, &mp, rho, pr, vel, mag, rnd(-0.5, 0.5), ql);
        random_prim(&mp, &rho, &pr, vel, mag);
        gkyl_wv_gr_mhd_cons_vars(eqn, &mp, rho, pr, vel, mag, rnd(-0.5, 0.5), qr);
        TEST_CHECK(gkyl_wv_eqn_check_inv(eqn, ql) && gkyl_wv_eqn_check_inv(eqn, qr));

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
        eqn->flux_func(eqn, qll, fl);
        eqn->flux_func(eqn, qrl, fr);
        for (int k = 0; k < 2; ++k) {
          enum gkyl_wv_flux_type ft = k == 0 ? GKYL_WV_HIGH_ORDER_FLUX : GKYL_WV_LOW_ORDER_FLUX;
          double waves[81], s[9], amdq[9], apdq[9], fjump[9], wsum[9] = {0.0};
          gkyl_wv_eqn_waves(eqn, ft, delta, qll, qrl, 1.0, 1.0, waves, s);
          // The low-order flux is the local Lax flux of the full system: two waves.
          int nw = k == 0 ? eqn->num_waves : 2;
          for (int mw = 0; mw < nw; ++mw) {
            s[mw] = cg.lenr[d] * s[mw] - cg.shift[d][0];
            for (int i = 0; i < 9; ++i) {
              wsum[i] += waves[9 * mw + i];
            }
          }
          gkyl_wv_eqn_qfluct(eqn, ft, qll, qrl, 1.0, 1.0, waves, s, amdq, apdq);
          for (int i = 0; i < 9; ++i) {
            fjump[i] = amdq[i] + apdq[i];
          }
          double fd[9];
          for (int i = 0; i < 9; ++i) {
            fd[i] = fr[i] - fl[i];
          }
          TEST_CHECK(rel_diff(9, fjump, fd) < 1.0e-12);
          bool roe = k == 0 && rps[r] == WV_SR_MHD_RP_ROE;
          TEST_CHECK(rel_diff(9, wsum, delta) < (roe ? 1.0e-7 : 1.0e-12));
          TEST_MSG("rp %d divb %d n %d flux %d", r, g, n, k);

          // A masked side: no waves, no fluctuations.
          double mw_max = gkyl_wv_eqn_waves(eqn, ft, delta, qll, qrl, -1.0, 1.0, waves, s);
          gkyl_wv_eqn_qfluct(eqn, ft, qll, qrl, 1.0, -1.0, waves, s, amdq, apdq);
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
  struct gkyl_wv_eqn *eqn = gr_mhd_new(WV_SR_MHD_RP_HLL, GKYL_MHD_DIVB_GLM, 0.0);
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
  struct gkyl_wv_eqn *eqn = gr_mhd_new(WV_SR_MHD_RP_HLL, GKYL_MHD_DIVB_NONE, 0.0);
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
  struct gkyl_wv_eqn *eqn = gr_mhd_new(WV_SR_MHD_RP_HLL, GKYL_MHD_DIVB_GLM, 0.0);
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

TEST_LIST = {
  {"ctor", test_ctor},
  {"flat", test_flat},
  {"face", test_face},
  {"state_funcs", test_state_funcs},
  {"source_stress", test_source_stress},
  {"source_glm", test_source_glm},
  {NULL, NULL}
};

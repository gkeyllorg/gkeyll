#include <acutest.h>
#include <math.h>
#include <stdlib.h>

#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_euler_source_priv.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_gr_euler_priv.h>
#include <gkyl_wv_sr_euler.h>

#include "ctest_wv_char_speeds.h"

#define NUM_RP 3
static const enum gkyl_wv_gr_euler_rp gr_rps[NUM_RP] = {
  WV_GR_EULER_RP_HLLC, WV_GR_EULER_RP_HLL, WV_GR_EULER_RP_LAX
};
static const enum gkyl_wv_sr_euler_rp sr_rps[NUM_RP] = {
  WV_SR_EULER_RP_HLLC, WV_SR_EULER_RP_HLL, WV_SR_EULER_RP_LAX
};

static double
rand_in(double lo, double up)
{
  return lo + (up - lo) * rand() / (double)RAND_MAX;
}

// Random density, pressure and velocity with gamma_ij v^i v^j < 0.8.
static void
rand_prim(const struct gkyl_gr_metric_point *mp, double *rho, double *pr, double *vel)
{
  *rho = rand_in(0.1, 3.0);
  *pr = *rho * pow(10.0, rand_in(-3.0, 1.0));
  double vel_sq = 0.0;
  for (int i = 0; i < 3; ++i) {
    vel[i] = rand_in(-1.0, 1.0);
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      vel_sq += mp->metric[i][j] * vel[i] * vel[j];
    }
  }
  double fac = sqrt(rand_in(0.0, 0.8) / vel_sq);
  for (int i = 0; i < 3; ++i) {
    vel[i] *= fac;
  }
}

static struct gkyl_wv_eqn *
new_gr(enum gkyl_wv_gr_euler_rp rp)
{
  return gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = 5.0 / 3.0,
    .rp_type = rp,
  });
}

// Geometry of the face normal to direction dir at a point of a spacetime.
static void
face_geom(
  const struct gkyl_gr_spacetime *spacetime, const double *xp, int dir,
  struct gkyl_gr_metric_point *mp, struct gkyl_wave_cell_geom *cg
)
{
  double flat[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
  spacetime->metric_point_func(spacetime, 0.0, xp[0], xp[1], xp[2], mp);
  struct gkyl_gr_face_frame frame;
  gkyl_gr_metric_point_face_frame(mp, flat[dir], flat[(dir + 1) % 3], flat[(dir + 2) % 3], &frame);
  cg->kappa = 1.0;
  cg->lenr[dir] = frame.lenr;
  for (int i = 0; i < 3; ++i) {
    cg->norm[dir][i] = frame.norm[i];
    cg->tau1[dir][i] = frame.tau1[i];
    cg->tau2[dir][i] = frame.tau2[i];
    cg->shift[dir][i] = frame.shift[i];
  }
}

// With the identity metric the characteristic parts of a jump, waves, speeds and fluctuations are
// those of the special relativistic object.
void
test_flat(void)
{
  srand(11);
  struct gkyl_gr_metric_point mp = {
    .lapse = 1.0,
    .metric = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
  };
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *gr = new_gr(gr_rps[r]);
    struct gkyl_wv_eqn *sr = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = 5.0 / 3.0,
      .rp_type = sr_rps[r],
    });
    TEST_CHECK(gr->num_waves == sr->num_waves);
    for (int n = 0; n < 200; ++n) {
      double rho, pr, vel[3], ql[5], qr[5], delta[5];
      rand_prim(&mp, &rho, &pr, vel);
      gkyl_wv_gr_euler_cons_vars(gr, &mp, rho, pr, vel, ql);
      rand_prim(&mp, &rho, &pr, vel);
      gkyl_wv_gr_euler_cons_vars(gr, &mp, rho, pr, vel, qr);
      for (int i = 0; i < 5; ++i) {
        delta[i] = qr[i] - ql[i];
      }
      // The parts of the jump in the characteristic fields of the left state with their speeds,
      // and their sum (the acoustic waves of the coldest states nearly merge with the middle one).
      double rg[25], rs[25], cg[5], cs[5], back[5] = {0.0};
      gr->char_parts_func(gr, ctest_wv_geom, ctest_wv_dir, ql, delta, rg, cg);
      sr->char_parts_func(sr, ctest_wv_geom, ctest_wv_dir, ql, delta, rs, cs);
      for (int p = 0; p < 5; ++p) {
        TEST_CHECK(fabs(cg[p] - cs[p]) < 1.0e-14);
        for (int i = 0; i < 5; ++i) {
          TEST_CHECK(fabs(rg[5 * p + i] - rs[5 * p + i]) < 1.0e-10 * (1.0 + fabs(rs[5 * p + i])));
          back[i] += rg[5 * p + i];
        }
      }
      for (int i = 0; i < 5; ++i) {
        TEST_CHECK(fabs(back[i] - delta[i]) < 1.0e-10 * (1.0 + fabs(delta[i])));
      }
      double wg[15], ws[15], sg[3], ss[3], amg[5], apg[5], ams[5], aps[5];
      gkyl_wv_eqn_waves(
        gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, wg, sg
      );
      gkyl_wv_eqn_waves(
        sr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, ws, ss
      );
      gkyl_wv_eqn_qfluct(
        gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, wg, sg, amg, apg
      );
      gkyl_wv_eqn_qfluct(
        sr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, ws, ss, ams, aps
      );
      for (int k = 0; k < gr->num_waves; ++k) {
        TEST_CHECK(fabs(sg[k] - ss[k]) < 1.0e-14);
      }
      for (int i = 0; i < 5 * gr->num_waves; ++i) {
        TEST_CHECK(fabs(wg[i] - ws[i]) < 1.0e-13 * (1.0 + fabs(ws[i])));
      }
      for (int i = 0; i < 5; ++i) {
        TEST_CHECK(fabs(amg[i] - ams[i]) < 1.0e-13 * (1.0 + fabs(ams[i])));
        TEST_CHECK(fabs(apg[i] - aps[i]) < 1.0e-13 * (1.0 + fabs(aps[i])));
      }
    }
    gkyl_wv_eqn_release(gr);
    gkyl_wv_eqn_release(sr);
  }
}

// On faces of a Kerr spacetime: the frame round trip, the primitive round trip, the invariant
// domain, and for each solver the waves sum to the jump and the fluctuations, with the speeds
// through the face, sum to the jump of the flux through the face.
void
test_kerr_faces(void)
{
  srand(5);
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  double points[4][3] = {{2.5, 0.4, 0.3}, {-1.9, 1.6, -0.5}, {0.3, -2.2, 1.1}, {1.2, 1.1, 0.0}};
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *gr = new_gr(gr_rps[r]);
    for (int pt = 0; pt < 4; ++pt) {
      for (int dir = 0; dir < 3; ++dir) {
        struct gkyl_gr_metric_point mp;
        struct gkyl_wave_cell_geom cg;
        face_geom(spacetime, points[pt], dir, &mp, &cg);
        ctest_wv_set_face(&cg, dir);
        const double *norm = cg.norm[dir], *tau1 = cg.tau1[dir], *tau2 = cg.tau2[dir];
        double lenr = cg.lenr[dir], shift = cg.shift[dir][0];
        for (int n = 0; n < 50; ++n) {
          double rho, pr, vel[3], ql[5], qr[5], qll[5], qrl[5], back[5], prim[5], delta[5];
          rand_prim(&mp, &rho, &pr, vel);
          gkyl_wv_gr_euler_cons_vars(gr, &mp, rho, pr, vel, ql);
          gkyl_wv_gr_euler_prim_vars(gr, &mp, ql, prim);
          TEST_CHECK(fabs(prim[0] - rho) < 1.0e-9 * rho && fabs(prim[4] - pr) < 1.0e-8 * (rho + pr));
          for (int i = 0; i < 3; ++i) {
            TEST_CHECK(fabs(prim[1 + i] - vel[i]) < 1.0e-9);
          }
          TEST_CHECK(gkyl_wv_eqn_check_inv(gr, ctest_wv_geom, ctest_wv_dir, ql));
          rand_prim(&mp, &rho, &pr, vel);
          gkyl_wv_gr_euler_cons_vars(gr, &mp, rho, pr, vel, qr);

          gkyl_wv_eqn_rotate_to_local(gr, tau1, tau2, norm, ql, qll);
          gkyl_wv_eqn_rotate_to_local(gr, tau1, tau2, norm, qr, qrl);
          gkyl_wv_eqn_rotate_to_global(gr, tau1, tau2, norm, qll, back);
          for (int i = 0; i < 5; ++i) {
            TEST_CHECK(fabs(back[i] - ql[i]) < 1.0e-12 * (1.0 + fabs(ql[i])));
            delta[i] = qrl[i] - qll[i];
          }

          double waves[15], s[3], amdq[5], apdq[5], fl[5], fr[5];
          gkyl_wv_eqn_waves(
            gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, qll, qrl, 1.0, 1.0,
            waves, s
          );
          for (int k = 0; k < gr->num_waves; ++k) {
            s[k] = lenr * s[k] - shift;
          }
          gkyl_wv_eqn_qfluct(
            gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, qll, qrl, 1.0, 1.0, waves, s,
            amdq, apdq
          );
          gr->flux_func(gr, ctest_wv_geom, ctest_wv_dir, qll, fl);
          gr->flux_func(gr, ctest_wv_geom, ctest_wv_dir, qrl, fr);
          for (int i = 0; i < 5; ++i) {
            double wsum = 0.0, scale = 1.0 + fabs(qll[i]) + fabs(qrl[i]);
            for (int k = 0; k < gr->num_waves; ++k) {
              wsum += waves[5 * k + i];
            }
            TEST_CHECK(fabs(wsum - delta[i]) < 1.0e-11 * scale);
            TEST_CHECK(fabs(amdq[i] + apdq[i] - (fr[i] - fl[i])) < 1.0e-10 * scale);
          }

          // Next to a masked cell (lower, then upper) the masked side is a copy of the live one:
          // no waves and no fluctuations, and the speeds are those of the live state.
          for (int m = 0; m < 2; ++m) {
            double phil = m == 0 ? -1.0 : 1.0, phir = -phil;
            gkyl_wv_eqn_waves(
              gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, qll, qrl, phil, phir,
              waves, s
            );
            gkyl_wv_eqn_qfluct(
              gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, qll, qrl, phil, phir, waves,
              s, amdq, apdq
            );
            double amax_live =
              gkyl_wv_eqn_max_speed(gr, ctest_wv_geom, ctest_wv_dir, m == 0 ? qr : ql);
            double smax = 0.0;
            for (int k = 0; k < gr->num_waves; ++k) {
              smax = fmax(smax, fabs(lenr * s[k] - shift));
            }
            TEST_CHECK(fabs(smax - amax_live) < 1.0e-6 * amax_live);
            for (int i = 0; i < 5 * gr->num_waves; ++i) {
              TEST_CHECK(waves[i] == 0.0);
            }
            for (int i = 0; i < 5; ++i) {
              TEST_CHECK(amdq[i] == 0.0 && apdq[i] == 0.0);
            }
          }
        }
      }
    }
    gkyl_wv_eqn_release(gr);
  }
  gkyl_gr_spacetime_release(spacetime);
}

// The source against the form with the stress-energy tensor of the spacetime,
// s_j = alpha sqrt(gamma) T^mu^nu d_j g_mu_nu / 2 and
// s_tau = alpha sqrt(gamma) [T^00 (beta^i beta^j K_ij - beta^i d_i alpha)
//         + T^0i (2 beta^j K_ij - d_i alpha) + T^ij K_ij].
void
test_source(void)
{
  srand(3);
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *gr = new_gr(WV_GR_EULER_RP_HLLC);
  struct sr_euler_eos eos = sr_euler_eos_init(WV_SR_EULER_EOS_IDEAL, 5.0 / 3.0, 3);
  double points[3][3] = {{2.5, 0.4, 0.3}, {-1.9, 1.6, -0.5}, {0.3, -2.2, 1.1}};
  for (int pt = 0; pt < 3; ++pt) {
    struct gkyl_gr_metric_point mp;
    spacetime->metric_point_func(spacetime, 0.0, points[pt][0], points[pt][1], points[pt][2], &mp);
    double inv[3][3], kij[3][3];
    gkyl_gr_metric_point_inv(&mp, inv);
    gkyl_gr_metric_point_extrinsic_curvature(&mp, kij);
    double alpha = mp.lapse;
    for (int n = 0; n < 50; ++n) {
      double rho, pr, vel[3], q[5], rate[5];
      rand_prim(&mp, &rho, &pr, vel);
      gkyl_wv_gr_euler_cons_vars(gr, &mp, rho, pr, vel, q);
      gr_euler_source_rate(&eos, &mp, q, rate);
      double vel_sq = 0.0;
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          vel_sq += mp.metric[i][j] * vel[i] * vel[j];
        }
      }
      double lorentz = 1.0 / sqrt(1.0 - vel_sq);
      double sqrt_det = q[0] / (rho * lorentz);
      double rhw2 = rho * (1.0 + 2.5 * pr / rho) * lorentz * lorentz;

      // T^mu^nu = rho h u^mu u^nu + p g^mu^nu, u^0 = W/alpha, u^i = W (v^i - beta^i/alpha).
      double four_vel[4] = {lorentz / alpha, 0.0, 0.0, 0.0}, inv_g[4][4], stress[4][4];
      inv_g[0][0] = -1.0 / (alpha * alpha);
      for (int i = 0; i < 3; ++i) {
        four_vel[1 + i] = lorentz * (vel[i] - mp.shift[i] / alpha);
        inv_g[0][1 + i] = inv_g[1 + i][0] = mp.shift[i] / (alpha * alpha);
        for (int j = 0; j < 3; ++j) {
          inv_g[1 + i][1 + j] = inv[i][j] - mp.shift[i] * mp.shift[j] / (alpha * alpha);
        }
      }
      for (int m = 0; m < 4; ++m) {
        for (int l = 0; l < 4; ++l) {
          stress[m][l] = rhw2 / (lorentz * lorentz) * four_vel[m] * four_vel[l] + pr * inv_g[m][l];
        }
      }

      double scale = alpha * sqrt_det;
      for (int j = 0; j < 3; ++j) {
        // d_j g_00 = -2 alpha d_j alpha + d_j (gamma_kl beta^k beta^l), d_j g_0i = d_j (gamma_ik beta^k).
        double dg00 = -2.0 * alpha * mp.dlapse[j], ref = 0.0;
        for (int k = 0; k < 3; ++k) {
          double dg0k = 0.0;
          for (int l = 0; l < 3; ++l) {
            dg00 += mp.dmetric[j][k][l] * mp.shift[k] * mp.shift[l] +
                    2.0 * mp.metric[k][l] * mp.shift[k] * mp.dshift[j][l];
            dg0k += mp.dmetric[j][k][l] * mp.shift[l] + mp.metric[k][l] * mp.dshift[j][l];
            ref += 0.5 * stress[1 + k][1 + l] * mp.dmetric[j][k][l];
          }
          ref += stress[0][1 + k] * dg0k;
        }
        ref += 0.5 * stress[0][0] * dg00;
        TEST_CHECK(fabs(rate[1 + j] - scale * ref) < 1.0e-10 * (1.0 + fabs(scale * ref)));
        TEST_MSG("point %d momentum %d: %.14e against %.14e", pt, j, rate[1 + j], scale * ref);
      }
      double ref = 0.0;
      for (int i = 0; i < 3; ++i) {
        ref -= stress[0][0] * mp.shift[i] * mp.dlapse[i] + stress[0][1 + i] * mp.dlapse[i];
        for (int j = 0; j < 3; ++j) {
          ref += (stress[0][0] * mp.shift[i] * mp.shift[j] + 2.0 * stress[0][1 + i] * mp.shift[j] +
                  stress[1 + i][1 + j]) *
                 kij[i][j];
        }
      }
      TEST_CHECK(rate[0] == 0.0);
      TEST_CHECK(fabs(rate[4] - scale * ref) < 1.0e-10 * (1.0 + fabs(scale * ref)));
      TEST_MSG("point %d energy: %.14e against %.14e", pt, rate[4], scale * ref);
    }
  }
  gkyl_wv_eqn_release(gr);
  gkyl_gr_spacetime_release(spacetime);
}

static double
minmod_limiter(double r, int type)
{
  return fmax(0.0, fmin(1.0, r));
}

// Joint limiter of the Lax pair: present for the Lax flux only; each of D, the momentum (as one
// vector) and tau takes its own factor, on both waves.
void
test_lax_limiter(void)
{
  struct gkyl_wv_eqn *hllc = new_gr(WV_GR_EULER_RP_HLLC);
  struct gkyl_wv_eqn *hll = new_gr(WV_GR_EULER_RP_HLL);
  struct gkyl_wv_eqn *lax = new_gr(WV_GR_EULER_RP_LAX);
  TEST_CHECK(hllc->joint_limiter_func == 0 && hll->joint_limiter_func == 0);
  TEST_CHECK(lax->joint_limiter_func != 0);

  // Waves of the face and of its two neighbours. D: the waves of the lower face are -0.5 times
  // those of the face (factor 0). Momentum: the waves of the lower face are 0.5 times those of
  // the face plus a part with no projection on them, those of the upper face twice those of the
  // face (factor 0.5). tau: the two waves cancel (no jump of the state); the waves of the lower
  // face are 0.25 times those of the face and those of the upper face equal them (factor 0.25).
  double waves[10] = {0.4, 1.0, 2.0, 0.0, -0.7, 0.6, 0.0, 1.0, 2.0, 0.7};
  double orth[10] = {0.0, 2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 2.0, -1.0, 0.0};
  double fac_l[5] = {-0.5, 0.5, 0.5, 0.5, 0.25}, fac_r[5] = {2.0, 2.0, 2.0, 2.0, 1.0};
  double wavesl[10], wavesr[10], out[10];
  for (int w = 0; w < 2; ++w) {
    for (int i = 0; i < 5; ++i) {
      wavesl[5 * w + i] = fac_l[i] * waves[5 * w + i] + orth[5 * w + i];
      wavesr[5 * w + i] = fac_r[i] * waves[5 * w + i];
    }
  }
  lax->joint_limiter_func(lax, minmod_limiter, 0, wavesl, waves, wavesr, out);
  double fac[5] = {0.0, 0.5, 0.5, 0.5, 0.25};
  for (int w = 0; w < 2; ++w) {
    for (int i = 0; i < 5; ++i) {
      TEST_CHECK(fabs(out[5 * w + i] - fac[i] * waves[5 * w + i]) < 1.0e-15);
      TEST_MSG("wave %d component %d", w, i);
    }
  }

  gkyl_wv_eqn_release(hllc);
  gkyl_wv_eqn_release(hll);
  gkyl_wv_eqn_release(lax);
}

// The numerical flux of a face with its lenr and shift, and the functions of a node. With lenr 1
// and shift 0 the flux is that of the special relativistic object. On faces of a Kerr spacetime
// it is the flux of the left state through the face plus the left-going fluctuation of the wave
// functions of the object with the speeds through the face, and the flux of a state through the
// face when the two states are equal. The primitive variables of a node are those of
// gkyl_wv_gr_euler_prim_vars, its flux in closed form is the flux in the frame of the face rotated back, its
// speeds are those of the frame through the face, and its source is that of the cell source.
void
test_numerical_flux(void)
{
  srand(17);
  struct gkyl_gr_metric_point flat_mp = {
    .lapse = 1.0,
    .metric = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
  };
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *gr = new_gr(gr_rps[r]);
    struct gkyl_wv_eqn *sr = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = 5.0 / 3.0,
      .rp_type = sr_rps[r],
    });
    const struct sr_euler_eos *gr_eos = &container_of(gr, struct wv_gr_euler, sr.eqn)->sr.eos;
    const struct sr_euler_eos *sr_eos = &container_of(sr, struct wv_sr_euler, eqn)->eos;
    double worst = 0.0;
    for (int n = 0; n < 200; ++n) {
      double ql[5], qr[5], fg[5], fs[5];
      double rho, pr, vel[3];
      rand_prim(&flat_mp, &rho, &pr, vel);
      gkyl_wv_gr_euler_cons_vars(gr, &flat_mp, rho, pr, vel, ql);
      rand_prim(&flat_mp, &rho, &pr, vel);
      gkyl_wv_gr_euler_cons_vars(gr, &flat_mp, rho, pr, vel, qr);
      double sg = gr_euler_numerical_flux_func(gr_rps[r])(gr_eos, ql, qr, 1.0, 0.0, fg);
      double ss = sr_euler_numerical_flux_func(sr_rps[r])(sr_eos, ql, qr, fs);
      worst = fmax(worst, fabs(sg - ss));
      for (int i = 0; i < 5; ++i) {
        worst = fmax(worst, fabs(fg[i] - fs[i]) / (1.0 + fabs(fs[i])));
      }
    }
    TEST_CHECK(worst < 1.0e-14);
    TEST_MSG("flat flux, solver %d: %g", r, worst);
    gkyl_wv_eqn_release(sr);
    gkyl_wv_eqn_release(gr);
  }

  struct sr_euler_eos eos = sr_euler_eos_init(WV_SR_EULER_EOS_IDEAL, 5.0 / 3.0, 3);
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  double points[4][3] = {{2.5, 0.4, 0.3}, {-1.9, 1.6, -0.5}, {0.3, -2.2, 1.1}, {1.2, 1.1, 0.0}};
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *gr = new_gr(gr_rps[r]);
    const struct sr_euler_eos *gr_eos = &container_of(gr, struct wv_gr_euler, sr.eqn)->sr.eos;
    double worst_fluct = 0.0, worst_same = 0.0, worst_prim = 0.0, worst_node = 0.0;
    double worst_speed = 0.0, worst_src = 0.0;
    for (int pt = 0; pt < 4; ++pt) {
      for (int dir = 0; dir < 3; ++dir) {
        struct gkyl_gr_metric_point mp;
        struct gkyl_wave_cell_geom cg;
        face_geom(spacetime, points[pt], dir, &mp, &cg);
        ctest_wv_set_face(&cg, dir);
        const double *norm = cg.norm[dir], *tau1 = cg.tau1[dir], *tau2 = cg.tau2[dir];
        double lenr = cg.lenr[dir], shift = cg.shift[dir][0];
        struct gkyl_gr_node_geom node = {.metric = mp};
        gkyl_gr_metric_point_face_frame(&mp, ex, ey, ez, &node.frame);
        double inv[3][3];
        double sqrt_det = sqrt(gkyl_gr_metric_point_inv(&mp, inv));
        for (int n = 0; n < 50; ++n) {
          double ql[5], qr[5], qll[5], qrl[5], delta[5];
          double rho, pr, vel[3];
          rand_prim(&mp, &rho, &pr, vel);
          gkyl_wv_gr_euler_cons_vars(gr, &mp, rho, pr, vel, ql);
          rand_prim(&mp, &rho, &pr, vel);
          gkyl_wv_gr_euler_cons_vars(gr, &mp, rho, pr, vel, qr);
          gkyl_wv_eqn_rotate_to_local(gr, tau1, tau2, norm, ql, qll);
          gkyl_wv_eqn_rotate_to_local(gr, tau1, tau2, norm, qr, qrl);
          for (int i = 0; i < 5; ++i) {
            delta[i] = qrl[i] - qll[i];
          }

          // Flux of the left state plus the left-going fluctuation.
          double waves[3 * 5], s[3], amdq[5], apdq[5], fl[5], flux[5];
          gkyl_wv_eqn_waves(
            gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, qll, qrl, 1.0, 1.0,
            waves, s
          );
          for (int k = 0; k < gr->num_waves; ++k) {
            s[k] = lenr * s[k] - shift;
          }
          gkyl_wv_eqn_qfluct(
            gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, qll, qrl, 1.0, 1.0, waves, s,
            amdq, apdq
          );
          gr->flux_func(gr, ctest_wv_geom, ctest_wv_dir, qll, fl);
          gr_euler_numerical_flux_func(gr_rps[r])(gr_eos, qll, qrl, lenr, shift, flux);
          for (int i = 0; i < 5; ++i) {
            double scale = 1.0 + fabs(qll[i]) + fabs(qrl[i]);
            worst_fluct = fmax(worst_fluct, fabs(flux[i] - (fl[i] + amdq[i])) / scale);
          }

          // Equal states: the flux of the state through the face, and its largest speed.
          double speed =
            gr_euler_numerical_flux_func(gr_rps[r])(gr_eos, qll, qll, lenr, shift, flux);
          for (int i = 0; i < 5; ++i) {
            worst_same = fmax(worst_same, fabs(flux[i] - fl[i]) / (1.0 + fabs(qll[i])));
          }

          // Node functions.
          double prim[6], pv[5], fnode[5], fback[5], jac_dual[3] = {0.0};
          gr_euler_node_prim(gr_eos, node.frame.norm, node.frame.tau1, node.frame.tau2, ql, prim);
          gkyl_wv_gr_euler_prim_vars(gr, &mp, ql, pv);
          for (int i = 0; i < 3; ++i) {
            worst_prim = fmax(worst_prim, fabs(prim[i] - pv[1 + i]));
          }
          worst_prim = fmax(worst_prim, fabs(prim[3] - sqrt_det * pv[4]) / (ql[0] + ql[4]));
          jac_dual[dir] = 1.0;
          gr_euler_node_flux(mp.lapse, mp.shift, 1.0, jac_dual, ql, prim, fnode);
          gkyl_wv_eqn_rotate_to_global(gr, tau1, tau2, norm, fl, fback);
          for (int i = 0; i < 5; ++i) {
            worst_node = fmax(worst_node, fabs(fnode[i] - fback[i]) / (1.0 + fabs(ql[i])));
          }
          double lm_frame, lp_frame;
          struct sr_euler_prim pframe;
          sr_euler_prim_vars(&eos, qll, &pframe);
          sr_euler_speeds(&pframe, &lm_frame, &lp_frame);
          double lam = fmax(fabs(lenr * lm_frame - shift), fabs(lenr * lp_frame - shift));
          worst_speed = fmax(worst_speed, fabs(speed - lam));

          double rate[5], rate_mom[3];
          gr_euler_source_rate(&eos, &mp, ql, rate);
          double rate_energy = gr_euler_source_node_rate(
            &mp, node.frame.norm, node.frame.tau1, node.frame.tau2, &ql[1], ql[4] + ql[0], prim,
            rate_mom
          );
          double scale = 1.0 + fabs(ql[0]);
          worst_src = fmax(worst_src, fabs(rate_energy - rate[4]) / scale);
          for (int i = 0; i < 3; ++i) {
            worst_src = fmax(worst_src, fabs(rate_mom[i] - rate[1 + i]) / scale);
          }
        }
      }
    }
    TEST_CHECK(worst_fluct < 1.0e-13);
    TEST_MSG("flux against flux + fluctuation, solver %d: %g", r, worst_fluct);
    TEST_CHECK(worst_same < 1.0e-13);
    TEST_MSG("flux of equal states, solver %d: %g", r, worst_same);
    TEST_CHECK(worst_prim < 1.0e-9);
    TEST_MSG("node primitive variables: %g", worst_prim);
    TEST_CHECK(worst_node < 1.0e-12);
    TEST_MSG("node flux: %g", worst_node);
    // The solvers with two acoustic speeds widen them by 1e-8 of the largest.
    TEST_CHECK(worst_speed < (gr_rps[r] == WV_GR_EULER_RP_LAX ? 1.0e-12 : 1.0e-8));
    TEST_MSG("largest speed of equal states, solver %d: %g", r, worst_speed);
    TEST_CHECK(worst_src < 1.0e-12);
    TEST_MSG("node source: %g", worst_src);
    gkyl_wv_eqn_release(gr);
  }
  gkyl_gr_spacetime_release(spacetime);
}

// The flux of a wall. A state is chosen in the rest frame of the wall, where the flux of the
// solver between the state and its mirror image has the normal momentum alone, p_w (the pressure
// for a gas at rest with the wall), and boosted to the frame of the face, in which the wall moves
// at shift/lenr. There the flux through the face is lenr p_w for the normal momentum and shift p_w
// for tau, with no flux of mass and of tangential momentum, and the speed is the largest of the solver
// taken to the frame of the face.
void
test_wall_flux(void)
{
  srand(23);
  struct gkyl_gr_metric_point flat_mp = {
    .lapse = 1.0,
    .metric = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
  };
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *gr = new_gr(gr_rps[r]);
    const struct sr_euler_eos *eos = &container_of(gr, struct wv_gr_euler, sr.eqn)->sr.eos;
    double worst_sym = 0.0, worst_rest = 0.0, worst_flux = 0.0, worst_speed = 0.0;
    bool is_zero = true;
    for (int n = 0; n < 400; ++n) {
      double rho, pr, vel_w[3], vel[3], qw[5], q[5], fw[5], flux[5];
      rand_prim(&flat_mp, &rho, &pr, vel_w);
      bool at_rest = n % 3 == 0;
      for (int i = 0; at_rest && i < 3; ++i) {
        vel_w[i] = 0.0;
      }
      int edge = n % 2 ? 1 : -1;
      double lenr = rand_in(0.1, 2.0), v = rand_in(-0.95, 0.95), shift = v * lenr;

      // In the rest frame of the wall.
      gkyl_wv_gr_euler_cons_vars(gr, &flat_mp, rho, pr, vel_w, qw);
      double qm[5] = {qw[0], -qw[1], qw[2], qw[3], qw[4]};
      const double *ql = edge < 0 ? qm : qw, *qr = edge < 0 ? qw : qm;
      double s_w = fmin(gr_euler_numerical_flux_func(gr_rps[r])(eos, ql, qr, 1.0, 0.0, fw), 1.0);
      for (int i = 0; i < 5; ++i) {
        worst_sym = fmax(worst_sym, i == 1 ? 0.0 : fabs(fw[i]) / (qw[0] + qw[4] + fw[1]));
      }
      worst_rest = fmax(worst_rest, at_rest ? fabs(fw[1] / pr - 1.0) : 0.0);

      // In the frame of the face.
      double den = 1.0 + v * vel_w[0];
      vel[0] = (vel_w[0] + v) / den;
      vel[1] = vel_w[1] * sqrt(1.0 - v * v) / den;
      vel[2] = vel_w[2] * sqrt(1.0 - v * v) / den;
      gkyl_wv_gr_euler_cons_vars(gr, &flat_mp, rho, pr, vel, q);
      double s = gr_euler_wall_numerical_flux(
        gr_euler_numerical_flux_func(gr_rps[r]), eos, lenr, shift, edge, q, flux
      );
      is_zero = is_zero && flux[0] == 0.0 && flux[2] == 0.0 && flux[3] == 0.0;
      worst_flux = fmax(worst_flux, fabs(flux[1] / (lenr * fw[1]) - 1.0));
      worst_flux = fmax(worst_flux, fabs(flux[4] - shift * fw[1]) / (lenr * fw[1]));
      double lm = (-s_w + v) / (1.0 - s_w * v), lp = (s_w + v) / (1.0 + s_w * v);
      double s_ref = fmax(fabs(lenr * lm - shift), fabs(lenr * lp - shift));
      worst_speed = fmax(worst_speed, fabs(s / s_ref - 1.0));
    }
    TEST_CHECK(worst_sym < 1.0e-13);
    TEST_MSG("fluxes that vanish by symmetry, solver %d: %g", r, worst_sym);
    TEST_CHECK(worst_rest < 1.0e-9);
    TEST_MSG("pressure of a gas at rest, solver %d: %g", r, worst_rest);
    TEST_CHECK(is_zero);
    TEST_CHECK(worst_flux < 1.0e-9);
    TEST_MSG("flux of the wall, solver %d: %g", r, worst_flux);
    TEST_CHECK(worst_speed < 1.0e-9);
    TEST_MSG("speed of the wall, solver %d: %g", r, worst_speed);
    gkyl_wv_eqn_release(gr);
  }
}

// The image of a state in a wall. The image of the image is the state, a gas at rest with the wall is
// its own image, and the flux of the solver between a state and its image, through the face in
// which the wall moves at shift/lenr, is that of the wall: no mass and no tangential momentum.
// HLLC and HLL only: the Lax flux depends on the frame it is taken in. Their outer speeds are widened
// by 1e-8 of the largest speed, in either frame, which bounds the agreement of the fluxes.
void
test_wall_image(void)
{
  srand(29);
  struct gkyl_gr_metric_point flat_mp = {
    .lapse = 1.0,
    .metric = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
  };
  struct gkyl_wv_eqn *gr = new_gr(WV_GR_EULER_RP_HLLC);
  const struct sr_euler_eos *eos = &container_of(gr, struct wv_gr_euler, sr.eqn)->sr.eos;
  const enum gkyl_wv_gr_euler_rp rps[2] = {WV_GR_EULER_RP_HLLC, WV_GR_EULER_RP_HLL};
  double worst_twice = 0.0, worst_rest = 0.0, worst_flux = 0.0;
  for (int n = 0; n < 400; ++n) {
    double rho, pr, vel[3], q[5], q_image[5], q_twice[5];
    rand_prim(&flat_mp, &rho, &pr, vel);
    int edge = n % 2 ? 1 : -1;
    double lenr = rand_in(0.1, 2.0), v = rand_in(-0.8, 0.8), shift = v * lenr;
    gkyl_wv_gr_euler_cons_vars(gr, &flat_mp, rho, pr, vel, q);
    gr_euler_wall_image(eos, lenr, shift, q, q_image);
    gr_euler_wall_image(eos, lenr, shift, q_image, q_twice);
    double scale = q_image[0] + q_image[4] + pr;
    for (int i = 0; i < 5; ++i) {
      worst_twice = fmax(worst_twice, fabs(q_twice[i] - q[i]) / scale);
    }

    const double *ql = edge < 0 ? q_image : q, *qr = edge < 0 ? q : q_image;
    for (int r = 0; r < 2; ++r) {
      double flux[5], flux_wall[5];
      gr_euler_numerical_flux_func(rps[r])(eos, ql, qr, lenr, shift, flux);
      gr_euler_wall_numerical_flux(
        gr_euler_numerical_flux_func(rps[r]), eos, lenr, shift, edge, q, flux_wall
      );
      for (int i = 0; i < 5; ++i) {
        worst_flux = fmax(worst_flux, fabs(flux[i] - flux_wall[i]) / (lenr * scale));
      }
    }

    double vel_wall[3] = {v, 0.5 * vel[1] * sqrt(1.0 - v * v), 0.5 * vel[2] * sqrt(1.0 - v * v)};
    gkyl_wv_gr_euler_cons_vars(gr, &flat_mp, rho, pr, vel_wall, q);
    gr_euler_wall_image(eos, lenr, shift, q, q_image);
    for (int i = 0; i < 5; ++i) {
      worst_rest = fmax(worst_rest, fabs(q_image[i] - q[i]) / (q[0] + q[4] + pr));
    }
  }
  TEST_CHECK(worst_twice < 1.0e-9);
  TEST_MSG("image of the image: %g", worst_twice);
  TEST_CHECK(worst_rest < 1.0e-9);
  TEST_MSG("gas at rest with the wall: %g", worst_rest);
  TEST_CHECK(worst_flux < 1.0e-7);
  TEST_MSG("flux between a state and its image: %g", worst_flux);
  gkyl_wv_eqn_release(gr);
}

// The masked side of a face of the surface of the masked cells, at faces of a Kerr spacetime
// outside of its horizon, for every solver: the waves, the speeds and the fluctuations of the live
// cell are those between the live state and, as a second live state, its image in a wall at rest
// in the coordinates (GKYL_WV_EXCISION_REFLECT; the state of the masked cell is not read) or the
// state the masked cell holds (GKYL_WV_EXCISION_FIXED_FUNC). The masked cell takes no
// fluctuation.
static void
excision_bc_case(enum gkyl_wv_excision_bc bc)
{
  srand(31);
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  double points[3][3] = {{2.5, 0.4, 0.3}, {-1.9, 1.6, -0.5}, {0.3, -2.2, 1.1}};
  int num_faces = 0;
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *gr = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = 5.0 / 3.0,
      .rp_type = gr_rps[r],
      .excision_bc = bc,
    });
    TEST_CHECK(gkyl_wv_gr_euler_excision_bc(gr) == bc);
    double worst = 0.0, worst_masked = 0.0;
    const struct sr_euler_eos *eos = &container_of(gr, struct wv_gr_euler, sr.eqn)->sr.eos;
    for (int pt = 0; pt < 3; ++pt) {
      for (int dir = 0; dir < 3; ++dir) {
        struct gkyl_gr_metric_point mp;
        struct gkyl_wave_cell_geom cg;
        face_geom(spacetime, points[pt], dir, &mp, &cg);
        double lenr = cg.lenr[dir], shift = cg.shift[dir][0];
        TEST_CHECK(lenr > fabs(shift));
        ctest_wv_set_face(&cg, dir);
        num_faces += 1;
        for (int n = 0; n < 20; ++n) {
          double rho, pr, vel[3], q[5], q_other[5], q_live[5], q_masked[5], q_image[5], delta[5];
          rand_prim(&mp, &rho, &pr, vel);
          gkyl_wv_gr_euler_cons_vars(gr, &mp, rho, pr, vel, q);
          rand_prim(&mp, &rho, &pr, vel);
          gkyl_wv_gr_euler_cons_vars(gr, &mp, rho, pr, vel, q_other);
          gkyl_wv_eqn_rotate_to_local(gr, cg.tau1[dir], cg.tau2[dir], cg.norm[dir], q, q_live);
          gkyl_wv_eqn_rotate_to_local(
            gr, cg.tau1[dir], cg.tau2[dir], cg.norm[dir], q_other, q_masked
          );
          gr_euler_wall_image(eos, lenr, shift, q_live, q_image);
          for (int i = 0; i < 5; ++i) {
            delta[i] = 0.0;
          }
          // The masked cell is the lower one, then the upper one.
          const double *q_side = bc == GKYL_WV_EXCISION_REFLECT ? q_image : q_masked;
          for (int m = 0; m < 2; ++m) {
            double phil = m == 0 ? -1.0 : 1.0, phir = -phil;
            const double *ql = m == 0 ? q_masked : q_live, *qr = m == 0 ? q_live : q_masked;
            const double *ql_ref = m == 0 ? q_side : q_live, *qr_ref = m == 0 ? q_live : q_side;
            double waves[15], s[3], amdq[5], apdq[5], waves_ref[15], s_ref[3], amdq_ref[5],
              apdq_ref[5];
            double smax = gkyl_wv_eqn_waves(
              gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, phil, phir,
              waves, s
            );
            double smax_ref = gkyl_wv_eqn_waves(
              gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql_ref, qr_ref, 1.0,
              1.0, waves_ref, s_ref
            );
            gkyl_wv_eqn_qfluct(
              gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, phil, phir, waves,
              s, amdq, apdq
            );
            gkyl_wv_eqn_qfluct(
              gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql_ref, qr_ref, 1.0, 1.0,
              waves_ref, s_ref, amdq_ref, apdq_ref
            );
            double wave_size = 0.0, diff = fabs(smax - smax_ref);
            for (int i = 0; i < 5 * gr->num_waves; ++i) {
              diff = fmax(diff, fabs(waves[i] - waves_ref[i]));
              wave_size = fmax(wave_size, fabs(waves[i]));
            }
            for (int k = 0; k < gr->num_waves; ++k) {
              diff = fmax(diff, fabs(s[k] - s_ref[k]));
            }
            const double *fluct_live = m == 0 ? apdq : amdq, *fluct_masked = m == 0 ? amdq : apdq;
            const double *fluct_ref = m == 0 ? apdq_ref : amdq_ref;
            for (int i = 0; i < 5; ++i) {
              diff = fmax(diff, fabs(fluct_live[i] - fluct_ref[i]));
              worst_masked = fmax(worst_masked, fabs(fluct_masked[i]));
            }
            // The two states differ: a state that moves with respect to the wall is not its own
            // image.
            TEST_CHECK(wave_size > 0.0);
            worst = fmax(worst, diff / (1.0 + wave_size));
          }
        }
      }
    }
    TEST_CHECK(worst < 1.0e-12);
    TEST_MSG("solver %d: masked side against a second live state: %g", r, worst);
    TEST_CHECK(worst_masked == 0.0);
    TEST_MSG("solver %d: largest fluctuation of the masked cell: %g", r, worst_masked);
    gkyl_wv_eqn_release(gr);
  }
  TEST_CHECK(num_faces == 9 * NUM_RP);
  gkyl_gr_spacetime_release(spacetime);
}

void
test_excision_wall(void)
{
  excision_bc_case(GKYL_WV_EXCISION_REFLECT);
}

void
test_excision_held(void)
{
  excision_bc_case(GKYL_WV_EXCISION_FIXED_FUNC);
}

#ifdef GKYL_HAVE_CUDA
#include "ctest_wv_eqn_eval.h"
#include "ctest_wv_face.h"

// The device copy of the object (both equations of state, every solver) gives the wave functions
// of the host object at the faces of a point of a Kerr spacetime.
void
test_dev(void)
{
  srand(7);
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  double xp[3] = {2.5, 0.4, 0.3};
  enum gkyl_wv_sr_euler_eos eos[2] = {WV_SR_EULER_EOS_IDEAL, WV_SR_EULER_EOS_SYNGE};
  enum { NPAIRS = 20 };
  for (int e = 0; e < 2; ++e) {
    for (int r = 0; r < NUM_RP; ++r) {
      struct gkyl_wv_eqn *gr = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
        .eos = eos[e],
        .gas_gamma = 5.0 / 3.0,
        .vdim = 3,
        .rp_type = gr_rps[r],
        .use_gpu = true,
      });
      TEST_CHECK(gkyl_wv_eqn_is_cu_dev(gr));
      double worst = 0.0;
      for (int dir = 0; dir < 3; ++dir) {
        struct gkyl_gr_metric_point mp;
        struct gkyl_wave_cell_geom cg;
        face_geom(spacetime, xp, dir, &mp, &cg);
        double ql[5 * NPAIRS], qr[5 * NPAIRS];
        for (int p = 0; p < NPAIRS; ++p) {
          double rho, pr, vel[3];
          rand_prim(&mp, &rho, &pr, vel);
          gkyl_wv_gr_euler_cons_vars(gr, &mp, rho, pr, vel, ql + 5 * p);
          rand_prim(&mp, &rho, &pr, vel);
          gkyl_wv_gr_euler_cons_vars(gr, &mp, rho, pr, vel, qr + 5 * p);
        }
        worst = fmax(worst, wv_eqn_eval_dev_diff(gr, &cg, dir, NPAIRS, ql, qr));
      }
      TEST_CHECK(worst < 1.0e-12);
      TEST_MSG("eos %d solver %d: device difference %.3e", e, r, worst);
      gkyl_wv_eqn_release(gr);
    }
  }
  gkyl_gr_spacetime_release(spacetime);
}
#endif

// The parts of a vector in the characteristic fields of a state with their speeds are the
// eigen-decomposition of the Jacobian of the flux in the frame of a face: the parts add up to the
// vector, and the eigenvector relation of every part and the product of the Jacobian with the
// vector hold against centred differences of the flux, at random states.
// The Jacobian is that of the flux through a face of a spacetime, lenr A - shift.
static void
test_char_speeds(void)
{
  double gas_gamma = 5.0 / 3.0;
  struct gkyl_wv_eqn *eqn = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = gas_gamma,
  });
  // Face of a spacetime: unit triple, lenr and a shift with a part along the face.
  struct gkyl_wave_cell_geom cg = {
    .kappa = 1.0,
    .lenr = {1.7},
    .norm = {{1.0, 0.0, 0.0}},
    .tau1 = {{0.0, 1.0, 0.0}},
    .tau2 = {{0.0, 0.0, 1.0}},
    .shift = {{0.3, 0.4, -0.2}},
  };
  double lenr = cg.lenr[0], shift = cg.shift[0][0];
  ctest_wv_set_face(&cg, 0);
  unsigned seed = 1;
  for (int n = 0; n < 20; ++n) {
    double rho = ctest_wv_rand_in(&seed, 0.5, 1.5), pr = ctest_wv_rand_in(&seed, 0.3, 1.3);
    double vel[3], vel_sq = 0.0;
    for (int i = 0; i < 3; ++i) {
      vel[i] = ctest_wv_rand_in(&seed, -0.4, 0.4);
      vel_sq += vel[i] * vel[i];
    }
    double lorentz = 1.0 / sqrt(1.0 - vel_sq),
           enth = 1.0 + gas_gamma / (gas_gamma - 1.0) * pr / rho;
    double q[5] = {
      rho * lorentz, 0.0, 0.0, 0.0, rho * enth * lorentz * lorentz - pr - rho * lorentz
    };
    for (int i = 0; i < 3; ++i) {
      q[1 + i] = rho * enth * lorentz * lorentz * vel[i];
    }
    double vec[5];
    for (int i = 0; i < 5; ++i) {
      vec[i] = ctest_wv_rand_in(&seed, -1.0, 1.0);
    }
    TEST_CHECK(ctest_wv_char_parts_sum_diff(eqn, q, vec) < 1.0e-12);
    TEST_CHECK(ctest_wv_char_speeds_jac_diff(eqn, 0, lenr, shift, q, vec) < 1.0e-6);
    for (int p = 0; p < 5; ++p) {
      TEST_CHECK(ctest_wv_char_parts_eig_diff(eqn, 0, lenr, shift, q, vec, p) < 1.0e-6);
    }
  }
  gkyl_wv_eqn_release(eqn);
}

TEST_LIST = {
  {"flat", test_flat},
  {"kerr_faces", test_kerr_faces},
  {"source", test_source},
  {"lax_limiter", test_lax_limiter},
  {"numerical_flux", test_numerical_flux},
  {"wall_flux", test_wall_flux},
  {"wall_image", test_wall_image},
  {"excision_wall", test_excision_wall},
  {"excision_held", test_excision_held},
  {"char_speeds", test_char_speeds},
#ifdef GKYL_HAVE_CUDA
  {"dev", test_dev},
#endif
  {NULL, NULL}
};

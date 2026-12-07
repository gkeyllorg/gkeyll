#include <acutest.h>
#include <math.h>
#include <stdlib.h>

#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_euler_source_priv.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_sr_euler.h>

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

// With the identity metric the waves, speeds and fluctuations are those of the special
// relativistic object.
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
      double wg[15], ws[15], sg[3], ss[3], amg[5], apg[5], ams[5], aps[5];
      gkyl_wv_eqn_waves(gr, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, wg, sg);
      gkyl_wv_eqn_waves(sr, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, ws, ss);
      gkyl_wv_eqn_qfluct(gr, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, wg, sg, amg, apg);
      gkyl_wv_eqn_qfluct(sr, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, ws, ss, ams, aps);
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
        gr->set_face_geom_func(gr, &cg, dir);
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
          TEST_CHECK(gkyl_wv_eqn_check_inv(gr, ql));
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
          gkyl_wv_eqn_waves(gr, GKYL_WV_HIGH_ORDER_FLUX, delta, qll, qrl, 1.0, 1.0, waves, s);
          for (int k = 0; k < gr->num_waves; ++k) {
            s[k] = lenr * s[k] - shift;
          }
          gkyl_wv_eqn_qfluct(gr, GKYL_WV_HIGH_ORDER_FLUX, qll, qrl, 1.0, 1.0, waves, s, amdq, apdq);
          gr->flux_func(gr, qll, fl);
          gr->flux_func(gr, qrl, fr);
          for (int i = 0; i < 5; ++i) {
            double wsum = 0.0, scale = 1.0 + fabs(qll[i]) + fabs(qrl[i]);
            for (int k = 0; k < gr->num_waves; ++k) {
              wsum += waves[5 * k + i];
            }
            TEST_CHECK(fabs(wsum - delta[i]) < 1.0e-11 * scale);
            TEST_CHECK(fabs(amdq[i] + apdq[i] - (fr[i] - fl[i])) < 1.0e-10 * scale);
          }

          // Next to a masked cell the masked cell takes nothing, and what the other takes is
          // the difference of its own flux and the flux through the face.
          gkyl_wv_eqn_waves(gr, GKYL_WV_HIGH_ORDER_FLUX, delta, qll, qrl, -1.0, 1.0, waves, s);
          for (int k = 0; k < gr->num_waves; ++k) {
            s[k] = lenr * s[k] - shift;
          }
          gkyl_wv_eqn_qfluct(gr, GKYL_WV_HIGH_ORDER_FLUX, qll, qrl, -1.0, 1.0, waves, s, amdq, apdq);
          for (int i = 0; i < 5; ++i) {
            double wsum = 0.0;
            for (int k = 0; k < gr->num_waves; ++k) {
              wsum += waves[5 * k + i];
            }
            TEST_CHECK(amdq[i] == 0.0);
            TEST_CHECK(fabs(wsum - qrl[i]) < 1.0e-11 * (1.0 + fabs(qrl[i])));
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
  TEST_CHECK(hllc->lax_limiter_func == 0 && hll->lax_limiter_func == 0);
  TEST_CHECK(lax->lax_limiter_func != 0);

  // Jumps across the face and across its neighbours: D at an extremum on the lower side (factor
  // 0); the momentum with projections 0.5 and 2 on its jump (factor 0.5), although its
  // components taken one by one have ratios of both signs; tau with equal jumps (factor 1).
  double jump[5] = {1.0, 3.0, 4.0, 0.0, 2.0};
  double jumpl[5] = {-0.5, 4.0, 0.125, 7.0, 2.0};
  double jumpr[5] = {2.0, 6.0, 8.0, -1.0, 2.0};
  double waves[10], ref[10];
  for (int i = 0; i < 5; ++i) {
    waves[i] = 0.3 * jump[i] + 0.1 * (i + 1);
    waves[5 + i] = jump[i] - waves[i];
    ref[i] = waves[i];
    ref[5 + i] = waves[5 + i];
  }
  lax->lax_limiter_func(lax, minmod_limiter, 0, jumpl, jump, jumpr, waves);
  double fac[5] = {0.0, 0.5, 0.5, 0.5, 1.0};
  for (int i = 0; i < 5; ++i) {
    TEST_CHECK(fabs(waves[i] - fac[i] * ref[i]) < 1.0e-15);
    TEST_CHECK(fabs(waves[5 + i] - fac[i] * ref[5 + i]) < 1.0e-15);
  }

  gkyl_wv_eqn_release(hllc);
  gkyl_wv_eqn_release(hll);
  gkyl_wv_eqn_release(lax);
}

TEST_LIST = {
  {"flat", test_flat},
  {"kerr_faces", test_kerr_faces},
  {"source", test_source},
  {"lax_limiter", test_lax_limiter},
  {NULL, NULL}
};

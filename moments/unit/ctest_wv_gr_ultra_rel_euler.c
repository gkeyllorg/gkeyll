#include <acutest.h>
#include <math.h>
#include <stdlib.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_euler_source.h>
#include <gkyl_gr_euler_source_priv.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>
#include <gkyl_wv_gr_ultra_rel_euler_priv.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>

#include "ctest_wv_char_speeds.h"

#define NUM_RP 3
static const enum gkyl_wv_gr_ultra_rel_euler_rp gr_rps[NUM_RP] = {
  WV_GR_ULTRA_REL_EULER_RP_HLLC, WV_GR_ULTRA_REL_EULER_RP_HLL, WV_GR_ULTRA_REL_EULER_RP_LAX
};
static const enum gkyl_wv_sr_ultra_rel_euler_rp sr_rps[NUM_RP] = {
  WV_SR_ULTRA_REL_EULER_RP_HLLC, WV_SR_ULTRA_REL_EULER_RP_HLL, WV_SR_ULTRA_REL_EULER_RP_LAX
};

#define NUM_GAS_GAMMA 2
static const double gas_gammas[NUM_GAS_GAMMA] = {4.0 / 3.0, 2.0};

static double
rand_in(double lo, double up)
{
  return lo + (up - lo) * rand() / (double)RAND_MAX;
}

// Random rest-frame energy density and velocity with gamma_ij v^i v^j < vel_sq_max.
static void
rand_prim(const struct gkyl_gr_metric_point *mp, double vel_sq_max, double *e, double *vel)
{
  *e = pow(10.0, rand_in(-2.0, 1.0));
  double vel_sq = 0.0;
  for (int i = 0; i < 3; ++i) {
    vel[i] = rand_in(-1.0, 1.0);
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      vel_sq += mp->metric[i][j] * vel[i] * vel[j];
    }
  }
  double fac = sqrt(rand_in(0.0, vel_sq_max) / vel_sq);
  for (int i = 0; i < 3; ++i) {
    vel[i] *= fac;
  }
}

static struct gkyl_wv_eqn *
new_gr(double gas_gamma, enum gkyl_wv_gr_ultra_rel_euler_rp rp)
{
  return gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){
    .gas_gamma = gas_gamma,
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
  for (int g = 0; g < NUM_GAS_GAMMA; ++g) {
    for (int r = 0; r < NUM_RP; ++r) {
      struct gkyl_wv_eqn *gr = new_gr(gas_gammas[g], gr_rps[r]);
      struct gkyl_wv_eqn *sr = gkyl_wv_sr_ultra_rel_euler_inew(
        &(struct gkyl_wv_sr_ultra_rel_euler_inp){.gas_gamma = gas_gammas[g], .rp_type = sr_rps[r]}
      );
      TEST_CHECK(gr->type == GKYL_EQN_GR_ULTRA_REL_EULER);
      TEST_CHECK(gr->num_equations == 4);
      TEST_CHECK(gr->num_waves == sr->num_waves);
      TEST_CHECK(gkyl_wv_gr_ultra_rel_euler_rp_type(gr) == gr_rps[r]);
      double worst = 0.0;
      for (int n = 0; n < 200; ++n) {
        double e, vel[3], ql[4], qr[4], qflat[4], delta[4];
        rand_prim(&mp, 0.8, &e, vel);
        gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &mp, e, vel, ql);
        gkyl_wv_sr_ultra_rel_euler_cons_vars(sr, e, vel, qflat);
        for (int i = 0; i < 4; ++i) {
          TEST_CHECK(fabs(ql[i] - qflat[i]) < 1.0e-14 * (1.0 + fabs(qflat[i])));
        }
        rand_prim(&mp, 0.8, &e, vel);
        gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &mp, e, vel, qr);
        for (int i = 0; i < 4; ++i) {
          delta[i] = qr[i] - ql[i];
        }
        // The parts of the jump in the characteristic fields of the left state with their speeds,
        // and their sum.
        double rg[16], rs[16], cg[4], cs[4], back[4] = {0.0};
        gr->char_parts_func(gr, ctest_wv_geom, ctest_wv_dir, ql, delta, rg, cg);
        sr->char_parts_func(sr, ctest_wv_geom, ctest_wv_dir, ql, delta, rs, cs);
        for (int p = 0; p < 4; ++p) {
          TEST_CHECK(fabs(cg[p] - cs[p]) < 1.0e-14);
          for (int i = 0; i < 4; ++i) {
            TEST_CHECK(fabs(rg[4 * p + i] - rs[4 * p + i]) < 1.0e-12 * (1.0 + fabs(rs[4 * p + i])));
            back[i] += rg[4 * p + i];
          }
        }
        for (int i = 0; i < 4; ++i) {
          TEST_CHECK(fabs(back[i] - delta[i]) < 1.0e-12 * (1.0 + fabs(delta[i])));
        }
        double wg[12], ws[12], sg[3], ss[3], amg[4], apg[4], ams[4], aps[4];
        gkyl_wv_eqn_waves(
          gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, wg, sg
        );
        gkyl_wv_eqn_waves(
          sr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, ws, ss
        );
        gkyl_wv_eqn_qfluct(
          gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, wg, sg, amg,
          apg
        );
        gkyl_wv_eqn_qfluct(
          sr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, ws, ss, ams,
          aps
        );
        for (int k = 0; k < gr->num_waves; ++k) {
          worst = fmax(worst, fabs(sg[k] - ss[k]));
        }
        for (int i = 0; i < 4 * gr->num_waves; ++i) {
          worst = fmax(worst, fabs(wg[i] - ws[i]) / (1.0 + fabs(ws[i])));
        }
        for (int i = 0; i < 4; ++i) {
          worst = fmax(worst, fabs(amg[i] - ams[i]) / (1.0 + fabs(ams[i])));
          worst = fmax(worst, fabs(apg[i] - aps[i]) / (1.0 + fabs(aps[i])));
        }
      }
      TEST_CHECK(worst < 1.0e-13);
      TEST_MSG("gas_gamma %g solver %d: flat difference %.3e", gas_gammas[g], r, worst);
      gkyl_wv_eqn_release(gr);
      gkyl_wv_eqn_release(sr);
    }
  }
}

// Characteristic speeds lambda-+ along the normal of a state in the frame of a face, from its
// velocity in the frame: (v_x (1 - c^2) -+ c sqrt((1 - v^2) (1 - v_x^2 - c^2 v_t^2))) /
// (1 - v^2 c^2), with c^2 = gas_gamma - 1 and v_t the tangential velocity.
static void
frame_speeds(const struct gkyl_wv_eqn *sr, const double *qlocal, double *lm, double *lp)
{
  double prim[4];
  gkyl_wv_sr_ultra_rel_euler_prim_vars(sr, qlocal, prim);
  double c2 = gkyl_wv_sr_ultra_rel_euler_gas_gamma(sr) - 1.0, vx = prim[1];
  double vt2 = prim[2] * prim[2] + prim[3] * prim[3], v2 = vx * vx + vt2;
  double root = sqrt(c2 * (1.0 - v2) * (1.0 - vx * vx - c2 * vt2));
  *lm = (vx * (1.0 - c2) - root) / (1.0 - v2 * c2);
  *lp = (vx * (1.0 - c2) + root) / (1.0 - v2 * c2);
}

// Waves of two states in the frame of a face with their speeds through the face, lenr s - shift.
static void
face_waves(
  const struct gkyl_wv_eqn *gr, double lenr, double shift, const double *qll, const double *qrl,
  double phil, double phir, double *waves, double *s
)
{
  double delta[4];
  for (int i = 0; i < 4; ++i) {
    delta[i] = qrl[i] - qll[i];
  }
  gkyl_wv_eqn_waves(
    gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, qll, qrl, phil, phir, waves, s
  );
  for (int k = 0; k < gr->num_waves; ++k) {
    s[k] = lenr * s[k] - shift;
  }
}

// On faces of a Kerr spacetime: the frame round trip, the invariant domain, the largest speed of
// a state through the face, and for each solver the waves sum to the jump and the fluctuations,
// with the speeds through the face, sum to the jump of the flux through the face. The Lax waves
// move at -+ the largest |lenr lambda - shift| of the two states. Next to a masked cell there are
// no waves and no fluctuations, and the largest speed is that of the live state.
static void
kerr_faces(double gas_gamma)
{
  srand(5);
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *sr = gkyl_wv_sr_ultra_rel_euler_inew(&(struct gkyl_wv_sr_ultra_rel_euler_inp){
    .gas_gamma = gas_gamma,
    .rp_type = WV_SR_ULTRA_REL_EULER_RP_HLLC,
  });
  double points[4][3] = {{2.5, 0.4, 0.3}, {-1.9, 1.6, -0.5}, {0.3, -2.2, 1.1}, {1.2, 1.1, 0.0}};
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *gr = new_gr(gas_gamma, gr_rps[r]);
    double worst_frame = 0.0, worst_speed = 0.0, worst_sum = 0.0, worst_fluct = 0.0;
    double worst_masked = 0.0;
    for (int pt = 0; pt < 4; ++pt) {
      for (int dir = 0; dir < 3; ++dir) {
        struct gkyl_gr_metric_point mp;
        struct gkyl_wave_cell_geom cg;
        face_geom(spacetime, points[pt], dir, &mp, &cg);
        ctest_wv_set_face(&cg, dir);
        const double *norm = cg.norm[dir], *tau1 = cg.tau1[dir], *tau2 = cg.tau2[dir];
        double lenr = cg.lenr[dir], shift = cg.shift[dir][0];
        for (int n = 0; n < 50; ++n) {
          double e, vel[3], ql[4], qr[4], qll[4], qrl[4], back[4];
          rand_prim(&mp, 0.8, &e, vel);
          gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &mp, e, vel, ql);
          rand_prim(&mp, 0.8, &e, vel);
          gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &mp, e, vel, qr);
          gkyl_wv_eqn_rotate_to_local(gr, tau1, tau2, norm, ql, qll);
          gkyl_wv_eqn_rotate_to_local(gr, tau1, tau2, norm, qr, qrl);
          gkyl_wv_eqn_rotate_to_global(gr, tau1, tau2, norm, qll, back);
          for (int i = 0; i < 4; ++i) {
            worst_frame = fmax(worst_frame, fabs(back[i] - ql[i]) / (1.0 + fabs(ql[i])));
          }

          // The domain is E above the length of the momentum in the metric (its length in the
          // frame); a NaN is outside.
          double mom_len = sqrt(qll[1] * qll[1] + qll[2] * qll[2] + qll[3] * qll[3]);
          double edge[4] = {1.01 * mom_len, ql[1], ql[2], ql[3]};
          TEST_CHECK(
            gkyl_wv_eqn_check_inv(gr, ctest_wv_geom, ctest_wv_dir, ql) &&
            gkyl_wv_eqn_check_inv(gr, ctest_wv_geom, ctest_wv_dir, qr)
          );
          TEST_CHECK(gkyl_wv_eqn_check_inv(gr, ctest_wv_geom, ctest_wv_dir, edge));
          edge[0] = 0.99 * mom_len;
          TEST_CHECK(!gkyl_wv_eqn_check_inv(gr, ctest_wv_geom, ctest_wv_dir, edge));
          edge[0] = NAN;
          TEST_CHECK(!gkyl_wv_eqn_check_inv(gr, ctest_wv_geom, ctest_wv_dir, edge));

          // Largest speed of each state through the face.
          double lam[4], amax[2];
          frame_speeds(sr, qll, &lam[0], &lam[1]);
          frame_speeds(sr, qrl, &lam[2], &lam[3]);
          amax[0] = fmax(fabs(lenr * lam[0] - shift), fabs(lenr * lam[1] - shift));
          amax[1] = fmax(fabs(lenr * lam[2] - shift), fabs(lenr * lam[3] - shift));
          worst_speed = fmax(
            worst_speed, fabs(gkyl_wv_eqn_max_speed(gr, ctest_wv_geom, ctest_wv_dir, ql) - amax[0])
          );
          worst_speed = fmax(
            worst_speed, fabs(gkyl_wv_eqn_max_speed(gr, ctest_wv_geom, ctest_wv_dir, qr) - amax[1])
          );

          double waves[12], s[3], amdq[4], apdq[4], fl[4], fr[4], fjump[4];
          face_waves(gr, lenr, shift, qll, qrl, 1.0, 1.0, waves, s);
          gkyl_wv_eqn_qfluct(
            gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, qll, qrl, 1.0, 1.0, waves, s,
            amdq, apdq
          );
          gr->flux_func(gr, ctest_wv_geom, ctest_wv_dir, qll, fl);
          gr->flux_func(gr, ctest_wv_geom, ctest_wv_dir, qrl, fr);
          double jump_speed =
            gkyl_wv_eqn_flux_jump(gr, ctest_wv_geom, ctest_wv_dir, qll, qrl, fjump);
          worst_speed = fmax(worst_speed, fabs(jump_speed - fmax(amax[0], amax[1])));
          if (gr_rps[r] == WV_GR_ULTRA_REL_EULER_RP_LAX) {
            worst_speed = fmax(worst_speed, fabs(s[0] + fmax(amax[0], amax[1])));
            worst_speed = fmax(worst_speed, fabs(s[1] - fmax(amax[0], amax[1])));
          }
          for (int i = 0; i < 4; ++i) {
            double wsum = 0.0, scale = 1.0 + fabs(qll[i]) + fabs(qrl[i]);
            for (int k = 0; k < gr->num_waves; ++k) {
              wsum += waves[4 * k + i];
            }
            worst_sum = fmax(worst_sum, fabs(wsum - (qrl[i] - qll[i])) / scale);
            worst_fluct = fmax(worst_fluct, fabs(amdq[i] + apdq[i] - (fr[i] - fl[i])) / scale);
            worst_fluct = fmax(worst_fluct, fabs(fjump[i] - (fr[i] - fl[i])) / scale);
          }

          // Masked lower cell, then masked upper cell: the masked side is a copy of the live one,
          // so there are no waves and no fluctuations, and the speeds are those of the live state.
          for (int m = 0; m < 2; ++m) {
            double phil = m == 0 ? -1.0 : 1.0, phir = -phil;
            face_waves(gr, lenr, shift, qll, qrl, phil, phir, waves, s);
            gkyl_wv_eqn_qfluct(
              gr, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, qll, qrl, phil, phir, waves,
              s, amdq, apdq
            );
            double smax = 0.0;
            for (int k = 0; k < gr->num_waves; ++k) {
              smax = fmax(smax, fabs(s[k]));
            }
            worst_masked =
              fmax(worst_masked, fabs(smax - amax[m == 0 ? 1 : 0]) / amax[m == 0 ? 1 : 0]);
            for (int i = 0; i < 4 * gr->num_waves; ++i) {
              TEST_CHECK(waves[i] == 0.0);
            }
            for (int i = 0; i < 4; ++i) {
              TEST_CHECK(amdq[i] == 0.0 && apdq[i] == 0.0);
            }
          }

          // Between two masked cells there are no waves.
          face_waves(gr, lenr, shift, qll, qrl, -1.0, -1.0, waves, s);
          for (int i = 0; i < 4 * gr->num_waves; ++i) {
            TEST_CHECK(waves[i] == 0.0);
          }
        }
      }
    }
    TEST_CHECK(worst_frame < 1.0e-13);
    TEST_MSG("gas_gamma %g solver %d: frame round trip %.3e", gas_gamma, r, worst_frame);
    TEST_CHECK(worst_speed < 1.0e-13);
    TEST_MSG("gas_gamma %g solver %d: speeds through the face %.3e", gas_gamma, r, worst_speed);
    TEST_CHECK(worst_sum < 1.0e-13);
    TEST_MSG("gas_gamma %g solver %d: sum of the waves %.3e", gas_gamma, r, worst_sum);
    TEST_CHECK(worst_fluct < 1.0e-12);
    TEST_MSG("gas_gamma %g solver %d: sum of the fluctuations %.3e", gas_gamma, r, worst_fluct);
    // HLL widens the Davis speeds by 1e-8 of the largest one.
    TEST_CHECK(worst_masked < 1.0e-6);
    TEST_MSG("gas_gamma %g solver %d: speed next to a masked cell %.3e", gas_gamma, r, worst_masked);
    gkyl_wv_eqn_release(gr);
  }
  gkyl_wv_eqn_release(sr);
  gkyl_gr_spacetime_release(spacetime);
}

void
test_kerr_faces(void)
{
  kerr_faces(4.0 / 3.0);
}

void
test_kerr_faces_stiff(void)
{
  kerr_faces(2.0);
}

// Primitive variables of the state built from them, at points of a Kerr spacetime.
void
test_prim_round_trip(void)
{
  srand(7);
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  double points[4][3] = {{2.5, 0.4, 0.3}, {-1.9, 1.6, -0.5}, {0.3, -2.2, 1.1}, {1.2, 1.1, 0.0}};
  for (int g = 0; g < NUM_GAS_GAMMA; ++g) {
    struct gkyl_wv_eqn *gr = new_gr(gas_gammas[g], WV_GR_ULTRA_REL_EULER_RP_HLLC);
    double worst_e = 0.0, worst_vel = 0.0;
    for (int pt = 0; pt < 4; ++pt) {
      struct gkyl_gr_metric_point mp;
      spacetime->metric_point_func(spacetime, 0.0, points[pt][0], points[pt][1], points[pt][2], &mp);
      for (int n = 0; n < 200; ++n) {
        double e, vel[3], q[4], prim[4];
        rand_prim(&mp, 0.8, &e, vel);
        gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &mp, e, vel, q);
        gkyl_wv_gr_ultra_rel_euler_prim_vars(gr, &mp, q, prim);
        worst_e = fmax(worst_e, fabs(prim[0] - e) / e);
        for (int i = 0; i < 3; ++i) {
          worst_vel = fmax(worst_vel, fabs(prim[1 + i] - vel[i]));
        }
      }
    }
    TEST_CHECK(worst_e < 1.0e-12);
    TEST_MSG("gas_gamma %g: energy density %.3e", gas_gammas[g], worst_e);
    TEST_CHECK(worst_vel < 1.0e-13);
    TEST_MSG("gas_gamma %g: velocity %.3e", gas_gammas[g], worst_vel);
    gkyl_wv_eqn_release(gr);
  }
  gkyl_gr_spacetime_release(spacetime);
}

// The source against the form with the stress-energy tensor of the spacetime,
// T^mu^nu = (e + p) u^mu u^nu + p g^mu^nu:
// s_j = alpha sqrt(gamma) T^mu^nu d_j g_mu_nu / 2 and
// s_E = alpha sqrt(gamma) [T^00 (beta^i beta^j K_ij - beta^i d_i alpha)
//       + T^0i (2 beta^j K_ij - d_i alpha) + T^ij K_ij].
static void
source(double gas_gamma)
{
  srand(3);
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *gr = new_gr(gas_gamma, WV_GR_ULTRA_REL_EULER_RP_HLLC);
  double points[3][3] = {{2.5, 0.4, 0.3}, {-1.9, 1.6, -0.5}, {0.3, -2.2, 1.1}};
  double worst_mom = 0.0, worst_energy = 0.0;
  for (int pt = 0; pt < 3; ++pt) {
    struct gkyl_gr_metric_point mp;
    spacetime->metric_point_func(spacetime, 0.0, points[pt][0], points[pt][1], points[pt][2], &mp);
    double inv[3][3], kij[3][3];
    double sqrt_det = sqrt(gkyl_gr_metric_point_inv(&mp, inv));
    gkyl_gr_metric_point_extrinsic_curvature(&mp, kij);
    double alpha = mp.lapse;
    for (int n = 0; n < 50; ++n) {
      double e, vel[3], q[4], rate[4];
      rand_prim(&mp, 0.8, &e, vel);
      gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &mp, e, vel, q);
      gr_euler_source_ultra_rel_rate(gas_gamma, &mp, q, rate);
      double vel_sq = 0.0;
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          vel_sq += mp.metric[i][j] * vel[i] * vel[j];
        }
      }
      double lorentz = 1.0 / sqrt(1.0 - vel_sq);
      double pr = (gas_gamma - 1.0) * e;

      // u^0 = W/alpha, u^i = W (v^i - beta^i/alpha).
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
          stress[m][l] = (e + pr) * four_vel[m] * four_vel[l] + pr * inv_g[m][l];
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
        worst_mom = fmax(worst_mom, fabs(rate[1 + j] - scale * ref) / (1.0 + fabs(scale * ref)));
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
      worst_energy = fmax(worst_energy, fabs(rate[0] - scale * ref) / (1.0 + fabs(scale * ref)));
    }
  }
  TEST_CHECK(worst_mom < 1.0e-12);
  TEST_MSG("gas_gamma %g: momentum source %.3e", gas_gamma, worst_mom);
  TEST_CHECK(worst_energy < 1.0e-12);
  TEST_MSG("gas_gamma %g: energy source %.3e", gas_gamma, worst_energy);
  gkyl_wv_eqn_release(gr);
  gkyl_gr_spacetime_release(spacetime);
}

void
test_source(void)
{
  source(4.0 / 3.0);
}

void
test_source_stiff(void)
{
  source(2.0);
}

// The source updater on a grid around a Kerr black hole: every cell outside the mask takes the
// Runge-Kutta step of the state sqrt(gamma) [E, S_i] in the metric of the slab (no derivatives
// along z) and stays in the invariant domain, also for a time-step far above the time scale of
// the source; masked cells are left as they are.
void
test_source_updater(void)
{
  srand(13);
  double gas_gamma = 4.0 / 3.0;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.3, 0.9, 2.5, 2.5, 0.0);
  struct gkyl_wv_eqn *gr = new_gr(gas_gamma, WV_GR_ULTRA_REL_EULER_RP_HLLC);

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, (double[]){0.0, 0.0}, (double[]){5.0, 5.0}, (int[]){16, 16});
  struct gkyl_range range, range_ext;
  gkyl_create_grid_ranges(&grid, (int[]){2, 2}, &range_ext, &range);
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 4, range_ext.volume);
  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, 4, range_ext.volume);
  struct gkyl_array *mask = gkyl_array_new(GKYL_DOUBLE, 1, range_ext.volume);
  gkyl_array_clear(fluid, 0.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range_ext, iter.idx);
    double xc[3] = {0.0, 0.0, 0.0};
    gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
    bool in_excision_region;
    spacetime->excision_region_func(spacetime, 0.0, xc[0], xc[1], xc[2], &in_excision_region);
    double *mask_c = gkyl_array_fetch(mask, loc);
    mask_c[0] = in_excision_region ? -1.0 : 1.0;
    if (!in_excision_region) {
      struct gkyl_gr_metric_point mp;
      double e, vel[3];
      spacetime->metric_point_func(spacetime, 0.0, xc[0], xc[1], xc[2], &mp);
      rand_prim(&mp, 0.95, &e, vel);
      gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &mp, e, vel, gkyl_array_fetch(fluid, loc));
    }
  }

  gkyl_gr_euler_source *source = gkyl_gr_euler_source_inew(&(struct gkyl_gr_euler_source_inp){
    .grid = &grid,
    .range = &range,
    .range_ext = &range_ext,
    .equation = gr,
    .spacetime = spacetime,
    .mask = mask,
  });

  double dts[2] = {0.01, 50.0};
  int num_masked = 0;
  for (int d = 0; d < 2; ++d) {
    gkyl_array_copy(ref, fluid);
    gkyl_gr_euler_source_advance(source, dts[d], fluid);
    gkyl_range_iter_init(&iter, &range);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&range_ext, iter.idx);
      const double *q = gkyl_array_cfetch(fluid, loc), *mask_c = gkyl_array_cfetch(mask, loc);
      double *q_ref = gkyl_array_fetch(ref, loc);
      if (mask_c[0] < 0.0) {
        num_masked += 1;
        for (int i = 0; i < 4; ++i) {
          TEST_CHECK(q[i] == 0.0);
        }
        continue;
      }
      double xc[3] = {0.0, 0.0, 0.0}, inv[3][3], con_mom[3];
      struct gkyl_gr_metric_point mp;
      gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
      spacetime->metric_point_func(spacetime, 0.0, xc[0], xc[1], xc[2], &mp);
      gkyl_gr_metric_point_slab(grid.ndim, &mp);
      gr_euler_source_ultra_rel_step(gas_gamma, &mp, dts[d], q_ref);
      for (int i = 0; i < 4; ++i) {
        TEST_CHECK(fabs(q[i] - q_ref[i]) <= 1.0e-12 * q_ref[0]);
      }
      gkyl_gr_metric_point_inv(&mp, inv);
      TEST_CHECK(q[0] > sqrt(gr_euler_source_con_mom(inv, q, con_mom)));
    }
  }
  TEST_CHECK(num_masked > 0);

  gkyl_gr_euler_source_release(source);
  gkyl_array_release(fluid);
  gkyl_array_release(ref);
  gkyl_array_release(mask);
  gkyl_wv_eqn_release(gr);
  gkyl_gr_spacetime_release(spacetime);
}

static double
minmod_limiter(double r, int type)
{
  return fmax(0.0, fmin(1.0, r));
}

// Joint limiter of the Lax pair: present for the Lax flux only; E and the momentum (as one
// vector) each take their own factor, on both waves.
void
test_lax_limiter(void)
{
  struct gkyl_wv_eqn *hllc = new_gr(4.0 / 3.0, WV_GR_ULTRA_REL_EULER_RP_HLLC);
  struct gkyl_wv_eqn *hll = new_gr(4.0 / 3.0, WV_GR_ULTRA_REL_EULER_RP_HLL);
  struct gkyl_wv_eqn *lax = new_gr(4.0 / 3.0, WV_GR_ULTRA_REL_EULER_RP_LAX);
  TEST_CHECK(hllc->joint_limiter_func == 0 && hll->joint_limiter_func == 0);
  TEST_CHECK(lax->joint_limiter_func != 0);

  // Waves of the face and of its two neighbours. First set: the waves of E of the lower face are
  // -0.5 times those of the face (factor 0); the waves of the momentum of the lower face are 0.5
  // times those of the face plus a part with no projection on them, those of the upper face
  // twice those of the face (factor 0.5). Second set: the two waves of E cancel (no jump of the
  // state), those of the lower face are 0.25 times them and those of the upper face equal them
  // (factor 0.25); the waves of the momentum of the upper face are opposite (factor 0).
  double waves[2][8] = {
    {0.4, 1.0, 2.0, 0.0, 0.6, 0.0, 1.0, 2.0}, {-0.7, 1.0, 2.0, 0.0, 0.7, 0.0, 1.0, 2.0}
  };
  double orth[8] = {0.0, 2.0, -1.0, 0.0, 0.0, 0.0, 2.0, -1.0};
  double fac_l[2][4] = {{-0.5, 0.5, 0.5, 0.5}, {0.25, 1.0, 1.0, 1.0}};
  double fac_r[2][4] = {{2.0, 2.0, 2.0, 2.0}, {1.0, -1.0, -1.0, -1.0}};
  double fac[2][4] = {{0.0, 0.5, 0.5, 0.5}, {0.25, 0.0, 0.0, 0.0}};
  for (int c = 0; c < 2; ++c) {
    double wavesl[8], wavesr[8], out[8];
    for (int w = 0; w < 2; ++w) {
      for (int i = 0; i < 4; ++i) {
        wavesl[4 * w + i] = fac_l[c][i] * waves[c][4 * w + i] + orth[4 * w + i];
        wavesr[4 * w + i] = fac_r[c][i] * waves[c][4 * w + i];
      }
    }
    lax->joint_limiter_func(lax, minmod_limiter, 0, wavesl, waves[c], wavesr, out);
    for (int w = 0; w < 2; ++w) {
      for (int i = 0; i < 4; ++i) {
        TEST_CHECK(fabs(out[4 * w + i] - fac[c][i] * waves[c][4 * w + i]) < 1.0e-15);
        TEST_MSG("set %d wave %d component %d", c, w, i);
      }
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
// gkyl_wv_gr_ultra_rel_euler_prim_vars, its flux in closed form is the flux in the frame of the face rotated back, its
// speeds are those of the frame through the face, and its source is that of the cell source.
void
test_numerical_flux(void)
{
  srand(17);
  double gas_gamma = 4.0 / 3.0;
  struct gkyl_gr_metric_point flat_mp = {
    .lapse = 1.0,
    .metric = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
  };
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *gr = new_gr(gas_gamma, gr_rps[r]);
    struct gkyl_wv_eqn *sr =
      gkyl_wv_sr_ultra_rel_euler_inew(&(struct gkyl_wv_sr_ultra_rel_euler_inp){
        .gas_gamma = gas_gamma,
        .rp_type = sr_rps[r],
      });
    double worst = 0.0;
    for (int n = 0; n < 200; ++n) {
      double ql[4], qr[4], fg[4], fs[4];
      double e, vel[3];
      rand_prim(&flat_mp, 0.8, &e, vel);
      gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &flat_mp, e, vel, ql);
      rand_prim(&flat_mp, 0.8, &e, vel);
      gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &flat_mp, e, vel, qr);
      double sg =
        gr_ultra_rel_euler_numerical_flux_func(gr_rps[r])(gas_gamma, ql, qr, 1.0, 0.0, fg);
      double ss = sr_ultra_rel_euler_numerical_flux_func(sr_rps[r])(gas_gamma, ql, qr, fs);
      worst = fmax(worst, fabs(sg - ss));
      for (int i = 0; i < 4; ++i) {
        worst = fmax(worst, fabs(fg[i] - fs[i]) / (1.0 + fabs(fs[i])));
      }
    }
    TEST_CHECK(worst < 1.0e-14);
    TEST_MSG("flat flux, solver %d: %g", r, worst);
    gkyl_wv_eqn_release(sr);
    gkyl_wv_eqn_release(gr);
  }

  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  double points[4][3] = {{2.5, 0.4, 0.3}, {-1.9, 1.6, -0.5}, {0.3, -2.2, 1.1}, {1.2, 1.1, 0.0}};
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *gr = new_gr(gas_gamma, gr_rps[r]);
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
          double ql[4], qr[4], qll[4], qrl[4], delta[4];
          double e, vel[3];
          rand_prim(&mp, 0.8, &e, vel);
          gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &mp, e, vel, ql);
          rand_prim(&mp, 0.8, &e, vel);
          gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &mp, e, vel, qr);
          gkyl_wv_eqn_rotate_to_local(gr, tau1, tau2, norm, ql, qll);
          gkyl_wv_eqn_rotate_to_local(gr, tau1, tau2, norm, qr, qrl);
          for (int i = 0; i < 4; ++i) {
            delta[i] = qrl[i] - qll[i];
          }

          // Flux of the left state plus the left-going fluctuation.
          double waves[3 * 4], s[3], amdq[4], apdq[4], fl[4], flux[4];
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
          gr_ultra_rel_euler_numerical_flux_func(gr_rps[r])(gas_gamma, qll, qrl, lenr, shift, flux);
          for (int i = 0; i < 4; ++i) {
            double scale = 1.0 + fabs(qll[i]) + fabs(qrl[i]);
            worst_fluct = fmax(worst_fluct, fabs(flux[i] - (fl[i] + amdq[i])) / scale);
          }

          // Equal states: the flux of the state through the face, and its largest speed.
          double speed = gr_ultra_rel_euler_numerical_flux_func(gr_rps[r])(
            gas_gamma, qll, qll, lenr, shift, flux
          );
          for (int i = 0; i < 4; ++i) {
            worst_same = fmax(worst_same, fabs(flux[i] - fl[i]) / (1.0 + fabs(qll[i])));
          }

          // Node functions.
          double prim[6], pv[4], fnode[4], fback[4], jac_dual[3] = {0.0};
          gr_ultra_rel_euler_node_prim(
            gas_gamma, node.frame.norm, node.frame.tau1, node.frame.tau2, ql, prim
          );
          gkyl_wv_gr_ultra_rel_euler_prim_vars(gr, &mp, ql, pv);
          for (int i = 0; i < 3; ++i) {
            worst_prim = fmax(worst_prim, fabs(prim[i] - pv[1 + i]));
          }
          worst_prim =
            fmax(worst_prim, fabs(prim[3] - (gas_gamma - 1.0) * sqrt_det * pv[0]) / ql[0]);
          jac_dual[dir] = 1.0;
          gr_ultra_rel_euler_node_flux(mp.lapse, mp.shift, 1.0, jac_dual, ql, prim, fnode);
          gkyl_wv_eqn_rotate_to_global(gr, tau1, tau2, norm, fl, fback);
          for (int i = 0; i < 4; ++i) {
            worst_node = fmax(worst_node, fabs(fnode[i] - fback[i]) / (1.0 + fabs(ql[i])));
          }
          double lm_frame, lp_frame;
          struct sr_ultra_rel_euler_prim pframe;
          sr_ultra_rel_euler_prim_vars(gas_gamma, qll, &pframe);
          sr_ultra_rel_euler_speeds(gas_gamma, &pframe, &lm_frame, &lp_frame);
          double lam = fmax(fabs(lenr * lm_frame - shift), fabs(lenr * lp_frame - shift));
          worst_speed = fmax(worst_speed, fabs(speed - lam));

          double rate[4], rate_mom[3];
          gr_euler_source_ultra_rel_rate(gas_gamma, &mp, ql, rate);
          double rate_energy = gr_euler_source_node_rate(
            &mp, node.frame.norm, node.frame.tau1, node.frame.tau2, &ql[1], ql[0], prim, rate_mom
          );
          double scale = 1.0 + fabs(ql[0]);
          worst_src = fmax(worst_src, fabs(rate_energy - rate[0]) / scale);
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
    TEST_CHECK(worst_prim < 1.0e-12);
    TEST_MSG("node primitive variables: %g", worst_prim);
    TEST_CHECK(worst_node < 1.0e-12);
    TEST_MSG("node flux: %g", worst_node);
    // The solvers with two acoustic speeds widen them by 1e-8 of the largest.
    TEST_CHECK(worst_speed < (gr_rps[r] == WV_GR_ULTRA_REL_EULER_RP_LAX ? 1.0e-12 : 1.0e-8));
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
// for the energy, with no flux of tangential momentum, and the speed is the largest of the solver
// taken to the frame of the face.
void
test_wall_flux(void)
{
  srand(23);
  double gas_gamma = 4.0 / 3.0;
  struct gkyl_gr_metric_point flat_mp = {
    .lapse = 1.0,
    .metric = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
  };
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *gr = new_gr(gas_gamma, gr_rps[r]);
    double worst_sym = 0.0, worst_rest = 0.0, worst_flux = 0.0, worst_speed = 0.0;
    bool is_zero = true;
    for (int n = 0; n < 400; ++n) {
      double e, vel_w[3], vel[3], qw[4], q[4], fw[4], flux[4];
      rand_prim(&flat_mp, 0.8, &e, vel_w);
      bool at_rest = n % 3 == 0;
      for (int i = 0; at_rest && i < 3; ++i) {
        vel_w[i] = 0.0;
      }
      int edge = n % 2 ? 1 : -1;
      double lenr = rand_in(0.1, 2.0), v = rand_in(-0.95, 0.95), shift = v * lenr;

      // In the rest frame of the wall.
      gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &flat_mp, e, vel_w, qw);
      double qm[4] = {qw[0], -qw[1], qw[2], qw[3]};
      const double *ql = edge < 0 ? qm : qw, *qr = edge < 0 ? qw : qm;
      double s_w = fmin(
        gr_ultra_rel_euler_numerical_flux_func(gr_rps[r])(gas_gamma, ql, qr, 1.0, 0.0, fw), 1.0
      );
      for (int i = 0; i < 4; ++i) {
        worst_sym = fmax(worst_sym, i == 1 ? 0.0 : fabs(fw[i]) / (qw[0] + fw[1]));
      }
      worst_rest = fmax(worst_rest, at_rest ? fabs(fw[1] / ((gas_gamma - 1.0) * e) - 1.0) : 0.0);

      // In the frame of the face.
      double den = 1.0 + v * vel_w[0];
      vel[0] = (vel_w[0] + v) / den;
      vel[1] = vel_w[1] * sqrt(1.0 - v * v) / den;
      vel[2] = vel_w[2] * sqrt(1.0 - v * v) / den;
      gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &flat_mp, e, vel, q);
      double s = gr_ultra_rel_euler_wall_numerical_flux(
        gr_ultra_rel_euler_numerical_flux_func(gr_rps[r]), gas_gamma, lenr, shift, edge, q, flux
      );
      is_zero = is_zero && flux[2] == 0.0 && flux[3] == 0.0;
      worst_flux = fmax(worst_flux, fabs(flux[1] / (lenr * fw[1]) - 1.0));
      worst_flux = fmax(worst_flux, fabs(flux[0] - shift * fw[1]) / (lenr * fw[1]));
      double lm = (-s_w + v) / (1.0 - s_w * v), lp = (s_w + v) / (1.0 + s_w * v);
      double s_ref = fmax(fabs(lenr * lm - shift), fabs(lenr * lp - shift));
      worst_speed = fmax(worst_speed, fabs(s / s_ref - 1.0));
    }
    TEST_CHECK(worst_sym < 1.0e-13);
    TEST_MSG("fluxes that vanish by symmetry, solver %d: %g", r, worst_sym);
    TEST_CHECK(worst_rest < 1.0e-12);
    TEST_MSG("pressure of a gas at rest, solver %d: %g", r, worst_rest);
    TEST_CHECK(is_zero);
    TEST_CHECK(worst_flux < 1.0e-12);
    TEST_MSG("flux of the wall, solver %d: %g", r, worst_flux);
    TEST_CHECK(worst_speed < 1.0e-12);
    TEST_MSG("speed of the wall, solver %d: %g", r, worst_speed);
    gkyl_wv_eqn_release(gr);
  }
}

// The image of a state in a wall. The image of the image is the state, a gas at rest with the wall is
// its own image, and the flux of the solver between a state and its image, through the face in
// which the wall moves at shift/lenr, is that of the wall: no tangential momentum, and energy at the
// rate shift/lenr of the normal momentum. Not for the Lax flux, which depends on the frame it is
// taken in. The outer speeds of HLLC and HLL are widened by 1e-8 of the largest speed, in either
// frame, which bounds the agreement of their fluxes.
void
test_wall_image(void)
{
  srand(29);
  double gas_gamma = 4.0 / 3.0;
  struct gkyl_gr_metric_point flat_mp = {
    .lapse = 1.0,
    .metric = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
  };
  struct gkyl_wv_eqn *gr = new_gr(gas_gamma, WV_GR_ULTRA_REL_EULER_RP_HLLC);
  double worst_twice = 0.0, worst_rest = 0.0, worst_flux[NUM_RP] = {0.0};
  for (int n = 0; n < 400; ++n) {
    double e, vel[3], q[4], q_image[4], q_twice[4];
    rand_prim(&flat_mp, 0.8, &e, vel);
    int edge = n % 2 ? 1 : -1;
    double lenr = rand_in(0.1, 2.0), v = rand_in(-0.8, 0.8), shift = v * lenr;
    gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &flat_mp, e, vel, q);
    gr_ultra_rel_euler_wall_image(gas_gamma, lenr, shift, q, q_image);
    gr_ultra_rel_euler_wall_image(gas_gamma, lenr, shift, q_image, q_twice);
    for (int i = 0; i < 4; ++i) {
      worst_twice = fmax(worst_twice, fabs(q_twice[i] - q[i]) / q_image[0]);
    }

    const double *ql = edge < 0 ? q_image : q, *qr = edge < 0 ? q : q_image;
    for (int r = 0; r < NUM_RP; ++r) {
      double flux[4], flux_wall[4];
      gr_ultra_rel_euler_numerical_flux_func(gr_rps[r])(gas_gamma, ql, qr, lenr, shift, flux);
      gr_ultra_rel_euler_wall_numerical_flux(
        gr_ultra_rel_euler_numerical_flux_func(gr_rps[r]), gas_gamma, lenr, shift, edge, q,
        flux_wall
      );
      for (int i = 0; i < 4; ++i) {
        worst_flux[r] = fmax(worst_flux[r], fabs(flux[i] - flux_wall[i]) / (lenr * q_image[0]));
      }
    }

    double vel_wall[3] = {v, 0.5 * vel[1] * sqrt(1.0 - v * v), 0.5 * vel[2] * sqrt(1.0 - v * v)};
    gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &flat_mp, e, vel_wall, q);
    gr_ultra_rel_euler_wall_image(gas_gamma, lenr, shift, q, q_image);
    for (int i = 0; i < 4; ++i) {
      worst_rest = fmax(worst_rest, fabs(q_image[i] - q[i]) / q[0]);
    }
  }
  TEST_CHECK(worst_twice < 1.0e-12);
  TEST_MSG("image of the image: %g", worst_twice);
  TEST_CHECK(worst_rest < 1.0e-12);
  TEST_MSG("gas at rest with the wall: %g", worst_rest);
  for (int r = 0; r < NUM_RP; ++r) {
    TEST_CHECK(gr_rps[r] == WV_GR_ULTRA_REL_EULER_RP_LAX || worst_flux[r] < 1.0e-7);
    TEST_MSG("flux between a state and its image, solver %d: %g", r, worst_flux[r]);
  }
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
  double gas_gamma = 4.0 / 3.0;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  double points[3][3] = {{2.5, 0.4, 0.3}, {-1.9, 1.6, -0.5}, {0.3, -2.2, 1.1}};
  int num_faces = 0;
  for (int r = 0; r < NUM_RP; ++r) {
    struct gkyl_wv_eqn *gr =
      gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){
        .gas_gamma = gas_gamma,
        .rp_type = gr_rps[r],
        .excision_bc = bc,
      });
    TEST_CHECK(gkyl_wv_gr_ultra_rel_euler_excision_bc(gr) == bc);
    double worst = 0.0, worst_masked = 0.0;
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
          double e, vel[3], q[4], q_other[4], q_live[4], q_masked[4], q_image[4], delta[4];
          rand_prim(&mp, 0.8, &e, vel);
          gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &mp, e, vel, q);
          rand_prim(&mp, 0.8, &e, vel);
          gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &mp, e, vel, q_other);
          gkyl_wv_eqn_rotate_to_local(gr, cg.tau1[dir], cg.tau2[dir], cg.norm[dir], q, q_live);
          gkyl_wv_eqn_rotate_to_local(
            gr, cg.tau1[dir], cg.tau2[dir], cg.norm[dir], q_other, q_masked
          );
          gr_ultra_rel_euler_wall_image(gas_gamma, lenr, shift, q_live, q_image);
          for (int i = 0; i < 4; ++i) {
            delta[i] = 0.0;
          }
          // The masked cell is the lower one, then the upper one.
          const double *q_side = bc == GKYL_WV_EXCISION_REFLECT ? q_image : q_masked;
          for (int m = 0; m < 2; ++m) {
            double phil = m == 0 ? -1.0 : 1.0, phir = -phil;
            const double *ql = m == 0 ? q_masked : q_live, *qr = m == 0 ? q_live : q_masked;
            const double *ql_ref = m == 0 ? q_side : q_live, *qr_ref = m == 0 ? q_live : q_side;
            double waves[12], s[3], amdq[4], apdq[4], waves_ref[12], s_ref[3], amdq_ref[4],
              apdq_ref[4];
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
            for (int i = 0; i < 4 * gr->num_waves; ++i) {
              diff = fmax(diff, fabs(waves[i] - waves_ref[i]));
              wave_size = fmax(wave_size, fabs(waves[i]));
            }
            for (int k = 0; k < gr->num_waves; ++k) {
              diff = fmax(diff, fabs(s[k] - s_ref[k]));
            }
            const double *fluct_live = m == 0 ? apdq : amdq, *fluct_masked = m == 0 ? amdq : apdq;
            const double *fluct_ref = m == 0 ? apdq_ref : amdq_ref;
            for (int i = 0; i < 4; ++i) {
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

// The device copy of the object (both adiabatic indices, every solver) gives the wave functions of
// the host object at the faces of a point of a Kerr spacetime.
void
test_dev(void)
{
  srand(7);
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  double xp[3] = {2.5, 0.4, 0.3};
  enum { NPAIRS = 20 };
  for (int g = 0; g < NUM_GAS_GAMMA; ++g) {
    for (int r = 0; r < NUM_RP; ++r) {
      struct gkyl_wv_eqn *gr =
        gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){
          .gas_gamma = gas_gammas[g],
          .rp_type = gr_rps[r],
          .use_gpu = true,
        });
      TEST_CHECK(gkyl_wv_eqn_is_cu_dev(gr));
      double worst = 0.0;
      for (int dir = 0; dir < 3; ++dir) {
        struct gkyl_gr_metric_point mp;
        struct gkyl_wave_cell_geom cg;
        face_geom(spacetime, xp, dir, &mp, &cg);
        double ql[4 * NPAIRS], qr[4 * NPAIRS];
        for (int p = 0; p < NPAIRS; ++p) {
          double e, vel[3];
          rand_prim(&mp, 0.8, &e, vel);
          gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &mp, e, vel, ql + 4 * p);
          rand_prim(&mp, 0.8, &e, vel);
          gkyl_wv_gr_ultra_rel_euler_cons_vars(gr, &mp, e, vel, qr + 4 * p);
        }
        worst = fmax(worst, wv_eqn_eval_dev_diff(gr, &cg, dir, NPAIRS, ql, qr));
      }
      TEST_CHECK(worst < 1.0e-12);
      TEST_MSG("gas_gamma %g solver %d: device difference %.3e", gas_gammas[g], r, worst);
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
  double gas_gamma = 4.0 / 3.0;
  struct gkyl_wv_eqn *eqn =
    gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){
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
    double pr = ctest_wv_rand_in(&seed, 0.3, 1.3);
    double vel[3], vel_sq = 0.0;
    for (int i = 0; i < 3; ++i) {
      vel[i] = ctest_wv_rand_in(&seed, -0.4, 0.4);
      vel_sq += vel[i] * vel[i];
    }
    double lorentz_sq = 1.0 / (1.0 - vel_sq), enth = pr / (gas_gamma - 1.0) + pr;
    double q[4] = {enth * lorentz_sq - pr, 0.0, 0.0, 0.0};
    for (int i = 0; i < 3; ++i) {
      q[1 + i] = enth * lorentz_sq * vel[i];
    }
    double vec[4];
    for (int i = 0; i < 4; ++i) {
      vec[i] = ctest_wv_rand_in(&seed, -1.0, 1.0);
    }
    TEST_CHECK(ctest_wv_char_parts_sum_diff(eqn, q, vec) < 1.0e-12);
    TEST_CHECK(ctest_wv_char_speeds_jac_diff(eqn, 0, lenr, shift, q, vec) < 1.0e-6);
    for (int p = 0; p < 4; ++p) {
      TEST_CHECK(ctest_wv_char_parts_eig_diff(eqn, 0, lenr, shift, q, vec, p) < 1.0e-6);
    }
  }
  gkyl_wv_eqn_release(eqn);
}

TEST_LIST = {
  {"flat", test_flat},
  {"kerr_faces", test_kerr_faces},
  {"kerr_faces_stiff", test_kerr_faces_stiff},
  {"prim_round_trip", test_prim_round_trip},
  {"source", test_source},
  {"source_stiff", test_source_stiff},
  {"source_updater", test_source_updater},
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

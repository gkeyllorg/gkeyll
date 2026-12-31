#include <acutest.h>
#include <math.h>

#include <gkyl_mhd_frame.h>
#include <gkyl_util.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_mhd_priv.h>
#include "ctest_wv_char_speeds.h"
#include "ctest_wv_face.h"

static void
cons_from_prim(double gas_gamma, const double *v, double *q)
{
  q[0] = v[0];
  q[1] = v[0] * v[1];
  q[2] = v[0] * v[2];
  q[3] = v[0] * v[3];
  q[4] = v[4] / (gas_gamma - 1) + 0.5 * v[0] * (v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) +
         0.5 * (v[5] * v[5] + v[6] * v[6] + v[7] * v[7]) + 0.5 * v[8] * v[8];
  for (int i = 5; i < 9; ++i) {
    q[i] = v[i];
  }
}

// Constructor: sizes, function pointers and accessors for every solver and divergence scheme.
static void
test_ctor(void)
{
  const enum gkyl_wv_mhd_rp rps[] = {WV_MHD_RP_ROE, WV_MHD_RP_HLLD, WV_MHD_RP_LAX, WV_MHD_RP_HLL};
  const int nwaves[] = {9, 7, 4, 4};
  const enum gkyl_wv_mhd_div_constraint divbs[] = {
    GKYL_MHD_DIVB_NONE, GKYL_MHD_DIVB_EIGHT_WAVES, GKYL_MHD_DIVB_GLM
  };
  for (int r = 0; r < 4; ++r) {
    for (int d = 0; d < 3; ++d) {
      struct gkyl_wv_eqn *eqn = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
        .gas_gamma = 5.0 / 3.0,
        .mu0 = 1.0,
        .rp_type = rps[r],
        .divergence_constraint = divbs[d],
        .glm_alpha = 0.3,
      });
      TEST_CHECK(eqn->type == GKYL_EQN_MHD);
      TEST_CHECK(eqn->num_equations == 9);
      TEST_CHECK(eqn->num_waves == nwaves[r]);
      TEST_CHECK(eqn->num_diag == 12);
      TEST_CHECK(eqn->waves_func && eqn->qfluct_func && eqn->flux_jump && eqn->check_inv_func);
      TEST_CHECK(eqn->max_speed_func && eqn->rotate_to_local_func && eqn->rotate_to_global_func);
      TEST_CHECK(eqn->wall_bc_func && eqn->no_slip_bc_func && eqn->cons_to_diag);
      TEST_CHECK(eqn->flux_func != 0);
      TEST_CHECK(!gkyl_wv_eqn_is_cu_dev(eqn));
      TEST_CHECK(gkyl_wv_mhd_gas_gamma(eqn) == 5.0 / 3.0);
      TEST_CHECK(gkyl_wv_mhd_rp_type(eqn) == rps[r]);
      TEST_CHECK(gkyl_wv_mhd_divergence_constraint(eqn) == divbs[d]);
      TEST_CHECK(gkyl_wv_mhd_glm_alpha(eqn) == 0.3);
      TEST_CHECK(gkyl_wv_mhd_glm_ch_is_adaptive(eqn) == (divbs[d] == GKYL_MHD_DIVB_GLM));
      gkyl_wv_mhd_set_glm_ch(eqn, 2.5);
      TEST_CHECK(gkyl_wv_mhd_glm_ch(eqn) == 2.5);
      gkyl_wv_eqn_release(eqn);
    }
  }

  // Defaults: Roe with GLM cleaning at the adaptive speed and the default damping.
  struct gkyl_wv_eqn *eqn =
    gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){.gas_gamma = 1.4, .mu0 = 1.0});
  TEST_CHECK(gkyl_wv_mhd_rp_type(eqn) == WV_MHD_RP_ROE);
  TEST_CHECK(gkyl_wv_mhd_divergence_constraint(eqn) == GKYL_MHD_DIVB_GLM);
  TEST_CHECK(gkyl_wv_mhd_glm_ch_is_adaptive(eqn));
  TEST_CHECK(gkyl_wv_mhd_glm_alpha(eqn) == GKYL_MHD_GLM_ALPHA_DEFAULT);
  gkyl_wv_eqn_release(eqn);
  eqn = gkyl_wv_mhd_new(1.4, 1.0, false);
  TEST_CHECK(gkyl_wv_mhd_divergence_constraint(eqn) == GKYL_MHD_DIVB_GLM);
  TEST_CHECK(gkyl_wv_mhd_glm_ch_is_adaptive(eqn));
  TEST_CHECK(gkyl_wv_mhd_glm_alpha(eqn) == GKYL_MHD_GLM_ALPHA_DEFAULT);
  gkyl_wv_eqn_release(eqn);
  // No damping on request, whatever glm_alpha.
  eqn = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
    .gas_gamma = 1.4,
    .mu0 = 1.0,
    .glm_alpha = 0.3,
    .glm_no_damping = true,
  });
  TEST_CHECK(gkyl_wv_mhd_glm_alpha(eqn) == 0.0);
  gkyl_wv_eqn_release(eqn);
}

// The waves and fluctuations of the object are those of gkyl_mhd_frame, the low-order flux is the
// local Lax flux of the full system in two waves (the contract of gkyl_wave_prop: the others are not
// written), and the returned speed is the largest MHD speed (not c_h).
static void
test_waves(void)
{
  double gas_gamma = 5.0 / 3.0, ch = 9.0;
  struct gkyl_wv_eqn *eqn = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
    .gas_gamma = gas_gamma,
    .mu0 = 1.0,
    .rp_type = WV_MHD_RP_ROE,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_ch = ch,
  });
  double vl[9] = {2.0, -0.4, 0.7, -1.1, 3.0, 0.9, -0.3, 1.5, 0.2};
  double vr[9] = {0.6, 1.3, -0.2, 0.4, 0.2, 1.4, 2.0, -0.7, -0.5};
  double ql[9], qr[9], delta[9];
  cons_from_prim(gas_gamma, vl, ql);
  cons_from_prim(gas_gamma, vr, qr);
  for (int i = 0; i < 9; ++i) {
    delta[i] = qr[i] - ql[i];
  }

  double waves[81], s[9], amdq[9], apdq[9];
  double waves_ref[81], s_ref[9], amdq_ref[9], apdq_ref[9];
  double smax = gkyl_wv_eqn_waves(
    eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, waves, s
  );
  gkyl_wv_eqn_qfluct(
    eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, waves, s, amdq,
    apdq
  );
  gkyl_mhd_frame_waves_func(WV_MHD_RP_ROE)(
    GKYL_MHD_DIVB_GLM, gas_gamma, ch, ql, qr, waves_ref, s_ref
  );
  gkyl_mhd_frame_qfluct_waves(9, waves_ref, s_ref, amdq_ref, apdq_ref);
  // Same code in another translation unit: equal up to the contraction of multiply-adds.
  for (int i = 0; i < 81; ++i) {
    TEST_CHECK(gkyl_compare_double(waves[i], waves_ref[i], 1e-13));
  }
  for (int i = 0; i < 9; ++i) {
    TEST_CHECK(gkyl_compare_double(s[i], s_ref[i], 1e-13));
    TEST_CHECK(gkyl_compare_double(amdq[i], amdq_ref[i], 1e-13));
    TEST_CHECK(gkyl_compare_double(apdq[i], apdq_ref[i], 1e-13));
  }
  double mhd_max =
    fmax(gkyl_mhd_frame_max_abs_speed(gas_gamma, ql), gkyl_mhd_frame_max_abs_speed(gas_gamma, qr));
  TEST_CHECK(gkyl_compare_double(smax, mhd_max, 1e-14));
  TEST_CHECK(s[0] == -ch && s[8] == ch);

  // Low-order flux: two waves at -+alpha, alpha the largest of the MHD speeds and c_h, that sum to
  // the jump of the state, with fluctuations -+alpha W_-+ that sum to the jump of the flux. The
  // entries beyond the two waves keep their values.
  for (int i = 0; i < 81; ++i) {
    waves[i] = 7.0;
  }
  for (int i = 0; i < 9; ++i) {
    s[i] = 7.0;
  }
  double smax_low = gkyl_wv_eqn_waves(
    eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_LOW_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, waves, s
  );
  gkyl_wv_eqn_qfluct(
    eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_LOW_ORDER_FLUX, ql, qr, 1.0, 1.0, waves, s, amdq, apdq
  );
  double alpha = fmax(mhd_max, ch);
  TEST_CHECK(gkyl_compare_double(smax_low, mhd_max, 1e-14));
  TEST_CHECK(s[0] == -alpha && s[1] == alpha);
  for (int i = 18; i < 81; ++i) {
    TEST_CHECK(waves[i] == 7.0);
  }
  for (int i = 2; i < 9; ++i) {
    TEST_CHECK(s[i] == 7.0);
  }
  double fl[9], fr[9];
  gkyl_mhd_frame_flux(gas_gamma, ch, ql, fl);
  gkyl_mhd_frame_flux(gas_gamma, ch, qr, fr);
  for (int i = 0; i < 9; ++i) {
    double df = fr[i] - fl[i], sc = fmax(1.0, fabs(fr[i]) + fabs(fl[i]));
    TEST_CHECK(fabs(waves[i] + waves[9 + i] - delta[i]) < 1e-14 * fmax(1.0, fabs(delta[i])));
    TEST_CHECK(fabs(amdq[i] + alpha * waves[i]) < 1e-13 * sc);
    TEST_CHECK(fabs(apdq[i] - alpha * waves[9 + i]) < 1e-13 * sc);
    TEST_CHECK(fabs(amdq[i] + apdq[i] - df) < 1e-13 * sc);
  }

  gkyl_wv_eqn_release(eqn);
}

// Units: the object with the permeability mu_0 = 4 and a state whose field and psi are twice those
// of a state of the object with mu_0 = 1 (the same field over sqrt(mu_0)) gives the same waves,
// fluctuations and flux jump with their field and psi components doubled, and the same speeds,
// admissibility and energies (the factors are powers of 2: bit for bit), for every solver,
// divergence scheme and both flux types. The weights of the scalar product of two waves undo the
// scaling.
static void
test_mu0(void)
{
  const enum gkyl_wv_mhd_rp rps[] = {WV_MHD_RP_ROE, WV_MHD_RP_HLLD, WV_MHD_RP_LAX, WV_MHD_RP_HLL};
  const enum gkyl_wv_mhd_div_constraint divbs[] = {
    GKYL_MHD_DIVB_NONE, GKYL_MHD_DIVB_EIGHT_WAVES, GKYL_MHD_DIVB_GLM
  };
  double gas_gamma = 5.0 / 3.0;
  double vl[9] = {2.0, -0.4, 0.7, -1.1, 3.0, 0.9, -0.3, 1.5, 0.2};
  double vr[9] = {0.6, 1.3, -0.2, 0.4, 0.2, 1.4, 2.0, -0.7, -0.5};
  double ql[9], qr[9], ql4[9], qr4[9], delta[9] = {0.0};
  cons_from_prim(gas_gamma, vl, ql);
  cons_from_prim(gas_gamma, vr, qr);
  gkyl_mhd_frame_scale_field(2.0, ql, ql4);
  gkyl_mhd_frame_scale_field(2.0, qr, qr4);

  for (int r = 0; r < 4; ++r) {
    for (int d = 0; d < 3; ++d) {
      struct gkyl_wv_eqn *eqns[2];
      for (int k = 0; k < 2; ++k) {
        eqns[k] = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
          .gas_gamma = gas_gamma,
          .mu0 = k == 0 ? 1.0 : 4.0,
          .rp_type = rps[r],
          .divergence_constraint = divbs[d],
          .glm_ch = 3.5,
        });
      }
      TEST_CHECK(gkyl_wv_mhd_mu0(eqns[0]) == 1.0 && gkyl_wv_mhd_mu0(eqns[1]) == 4.0);
      for (int f = 0; f < 2; ++f) {
        enum gkyl_wv_flux_type ft = f == 0 ? GKYL_WV_HIGH_ORDER_FLUX : GKYL_WV_LOW_ORDER_FLUX;
        int nw = f == 0 ? eqns[0]->num_waves : 2;
        double waves[81], s[9], amdq[9], apdq[9], waves4[81], s4[9], amdq4[9], apdq4[9];
        double smax = gkyl_wv_eqn_waves(
          eqns[0], ctest_wv_geom, ctest_wv_dir, ft, delta, ql, qr, 1.0, 1.0, waves, s
        );
        double smax4 = gkyl_wv_eqn_waves(
          eqns[1], ctest_wv_geom, ctest_wv_dir, ft, delta, ql4, qr4, 1.0, 1.0, waves4, s4
        );
        gkyl_wv_eqn_qfluct(
          eqns[0], ctest_wv_geom, ctest_wv_dir, ft, ql, qr, 1.0, 1.0, waves, s, amdq, apdq
        );
        gkyl_wv_eqn_qfluct(
          eqns[1], ctest_wv_geom, ctest_wv_dir, ft, ql4, qr4, 1.0, 1.0, waves4, s4, amdq4, apdq4
        );
        bool is_same = smax == smax4;
        for (int w = 0; w < nw; ++w) {
          is_same = is_same && s[w] == s4[w];
          for (int i = 0; i < 9; ++i) {
            is_same = is_same && waves4[9 * w + i] == (i < 5 ? 1.0 : 2.0) * waves[9 * w + i];
          }
        }
        for (int i = 0; i < 9; ++i) {
          is_same = is_same && amdq4[i] == (i < 5 ? 1.0 : 2.0) * amdq[i];
          is_same = is_same && apdq4[i] == (i < 5 ? 1.0 : 2.0) * apdq[i];
        }
        TEST_CHECK(is_same);
        TEST_MSG("solver %d, divergence scheme %d, flux type %d", r, d, f);
      }

      double fj[9], fj4[9];
      double sj = gkyl_wv_eqn_flux_jump(eqns[0], ctest_wv_geom, ctest_wv_dir, ql, qr, fj);
      double sj4 = gkyl_wv_eqn_flux_jump(eqns[1], ctest_wv_geom, ctest_wv_dir, ql4, qr4, fj4);
      TEST_CHECK(sj == sj4);
      for (int i = 0; i < 9; ++i) {
        TEST_CHECK(fj4[i] == (i < 5 ? 1.0 : 2.0) * fj[i]);
      }
      TEST_CHECK(
        gkyl_wv_eqn_max_speed(eqns[0], ctest_wv_geom, ctest_wv_dir, ql) ==
        gkyl_wv_eqn_max_speed(eqns[1], ctest_wv_geom, ctest_wv_dir, ql4)
      );
      // Admissible in both, and not without the energy of the field.
      TEST_CHECK(
        gkyl_wv_eqn_check_inv(eqns[0], ctest_wv_geom, ctest_wv_dir, ql) &&
        gkyl_wv_eqn_check_inv(eqns[1], ctest_wv_geom, ctest_wv_dir, ql4)
      );
      double qbad[9];
      for (int i = 0; i < 9; ++i) {
        qbad[i] = ql4[i];
      }
      qbad[4] = 0.5 * (ql[1] * ql[1] + ql[2] * ql[2] + ql[3] * ql[3]) / ql[0];
      TEST_CHECK(!gkyl_wv_eqn_check_inv(eqns[1], ctest_wv_geom, ctest_wv_dir, qbad));
      double diag[12], diag4[12];
      eqns[0]->cons_to_diag(eqns[0], ql, diag);
      eqns[1]->cons_to_diag(eqns[1], ql4, diag4);
      for (int i = 0; i < 12; ++i) {
        TEST_CHECK(diag4[i] == (i >= 5 && i < 9 ? 2.0 : 1.0) * diag[i]);
      }
      // Magnetic energy |B|^2/(2 mu_0).
      double b_sq = ql4[5] * ql4[5] + ql4[6] * ql4[6] + ql4[7] * ql4[7];
      TEST_CHECK(gkyl_compare_double(diag4[10], 0.5 * b_sq / 4.0, 1e-14));
      // Weights of the scalar product of two waves: 1, and 1/mu_0 for the field and psi, so that
      // the product of the scaled waves is that of the waves.
      double wgt[9], wgt4[9];
      eqns[0]->limiter_weights_func(eqns[0], wgt);
      eqns[1]->limiter_weights_func(eqns[1], wgt4);
      for (int i = 0; i < 9; ++i) {
        TEST_CHECK(wgt[i] == 1.0 && wgt4[i] == (i < 5 ? 1.0 : 0.25));
      }
      gkyl_wv_eqn_release(eqns[0]);
      gkyl_wv_eqn_release(eqns[1]);
    }
  }
}

// Invariant domain, walls, diagnostics and the speed bound.
static void
test_state_funcs(void)
{
  double gas_gamma = 1.4;
  struct gkyl_wv_eqn *eqn = gkyl_wv_mhd_new(gas_gamma, 1.0, false);
  double v[9] = {1.2, 0.3, -0.4, 0.5, 0.7, 0.8, -0.6, 0.2, 0.1}, q[9];
  cons_from_prim(gas_gamma, v, q);

  TEST_CHECK(gkyl_wv_eqn_check_inv(eqn, ctest_wv_geom, ctest_wv_dir, q));
  double qbad[9];
  for (int i = 0; i < 9; ++i) {
    qbad[i] = q[i];
  }
  qbad[4] = 0.5 * (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / q[0]; // magnetic energy missing
  TEST_CHECK(!gkyl_wv_eqn_check_inv(eqn, ctest_wv_geom, ctest_wv_dir, qbad));
  qbad[0] = NAN;
  TEST_CHECK(!gkyl_wv_eqn_check_inv(eqn, ctest_wv_geom, ctest_wv_dir, qbad));

  double ghost[9];
  eqn->wall_bc_func(eqn, ctest_wv_geom, ctest_wv_dir, 0.0, 9, q, ghost, 0);
  for (int i = 0; i < 9; ++i) {
    TEST_CHECK(ghost[i] == ((i == 1 || i == 5) ? -q[i] : q[i]));
  }
  eqn->no_slip_bc_func(eqn, ctest_wv_geom, ctest_wv_dir, 0.0, 9, q, ghost, 0);
  for (int i = 0; i < 9; ++i) {
    TEST_CHECK(ghost[i] == ((i >= 1 && i <= 3) || i == 5 ? -q[i] : q[i]));
  }

  double diag[12];
  eqn->cons_to_diag(eqn, q, diag);
  TEST_CHECK(gkyl_compare_double(diag[11], v[4] / (gas_gamma - 1), 1e-14));
  TEST_CHECK(gkyl_compare_double(diag[9] + diag[10] + diag[11] + 0.5 * q[8] * q[8], q[4], 1e-14));

  // The bound is at least |u_n| + c_f along any direction.
  double smax = gkyl_wv_eqn_max_speed(eqn, ctest_wv_geom, ctest_wv_dir, q);
  for (int k = 0; k < 20; ++k) {
    double th = 0.3 * k, ph = 0.7 * k;
    double norm[3] = {sin(th) * cos(ph), sin(th) * sin(ph), cos(th)};
    double tau1[3] = {cos(th) * cos(ph), cos(th) * sin(ph), -sin(th)};
    double tau2[3] = {
      norm[1] * tau1[2] - norm[2] * tau1[1], norm[2] * tau1[0] - norm[0] * tau1[2],
      norm[0] * tau1[1] - norm[1] * tau1[0]
    };
    double qloc[9];
    gkyl_wv_eqn_rotate_to_local(eqn, tau1, tau2, norm, q, qloc);
    TEST_CHECK(gkyl_mhd_frame_max_abs_speed(gas_gamma, qloc) <= smax * (1 + 1e-14));
  }
  gkyl_wv_eqn_release(eqn);
}

// The characteristic amplitudes of a jump at a state (mhd_cons_to_riem) are those of
// gkyl_mhd_frame_char_amp at the eigensystem of the state, and mhd_riem_to_cons is the inverse,
// for every divergence scheme. In the units of an object with mu_0 = 4 (the field and psi doubled)
// the amplitudes are the same.
static void
test_riem(void)
{
  const enum gkyl_wv_mhd_div_constraint divbs[] = {
    GKYL_MHD_DIVB_NONE, GKYL_MHD_DIVB_EIGHT_WAVES, GKYL_MHD_DIVB_GLM
  };
  double gas_gamma = 5.0 / 3.0;
  double vs[9] = {1.4, 0.6, -0.3, 0.2, 0.8, 0.7, -0.5, 1.1, 0.3};
  double vl[9] = {2.0, -0.4, 0.7, -1.1, 3.0, 0.9, -0.3, 1.5, 0.2};
  double vr[9] = {0.6, 1.3, -0.2, 0.4, 0.2, 1.4, 2.0, -0.7, -0.5};
  double qs[9], ql[9], qr[9], dq[9], qs4[9], dq4[9];
  cons_from_prim(gas_gamma, vs, qs);
  cons_from_prim(gas_gamma, vl, ql);
  cons_from_prim(gas_gamma, vr, qr);
  for (int i = 0; i < 9; ++i) {
    dq[i] = qr[i] - ql[i];
  }
  gkyl_mhd_frame_scale_field(2.0, qs, qs4);
  gkyl_mhd_frame_scale_field(2.0, dq, dq4);
  for (int d = 0; d < 3; ++d) {
    struct gkyl_wv_eqn *eqns[2];
    for (int k = 0; k < 2; ++k) {
      eqns[k] = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
        .gas_gamma = gas_gamma,
        .mu0 = k == 0 ? 1.0 : 4.0,
        .divergence_constraint = divbs[d],
      });
    }
    struct gkyl_mhd_frame_eig eig;
    gkyl_mhd_frame_eig_state(gas_gamma, qs, &eig);
    double amp[9], w[9], w4[9], back[9], back4[9];
    gkyl_mhd_frame_char_amp(divbs[d], &eig, dq, amp);
    mhd_cons_to_riem(eqns[0], qs, dq, w);
    mhd_riem_to_cons(eqns[0], qs, w, back);
    mhd_cons_to_riem(eqns[1], qs4, dq4, w4);
    mhd_riem_to_cons(eqns[1], qs4, w4, back4);
    for (int i = 0; i < 9; ++i) {
      TEST_CHECK(fabs(w[i] - amp[i]) < 1e-14 && w4[i] == w[i]);
      TEST_MSG(
        "scheme %d, amplitude %d: %.17g, header %.17g, mu_0 = 4 %.17g", d, i, w[i], amp[i], w4[i]
      );
      TEST_CHECK(fabs(back[i] - dq[i]) < 1e-14 && back4[i] == (i < 5 ? 1.0 : 2.0) * back[i]);
      TEST_MSG("scheme %d, component %d: %.17g, jump %.17g", d, i, back[i], dq[i]);
    }
    gkyl_wv_eqn_release(eqns[0]);
    gkyl_wv_eqn_release(eqns[1]);
  }
}

// The characteristic fields of the object are those of the flux at a fixed normal field, and it
// gives the product of the Jacobian of the whole flux with a vector (flux_jac_vec_func) in place
// of the parts of a vector (char_parts_func). Its projections on the fields (mhd_cons_to_riem,
// mhd_riem_to_cons) with their speeds (mhd_riem_speeds) are the eigen-decomposition of the
// Jacobian at a fixed normal field: the round trip of a vector, and the eigenvector relation of
// the seven waves of MHD against centred differences of the flux; the product of the Jacobian
// with a vector against the same differences, at random states.
static void
test_char_speeds(void)
{
  double gas_gamma = 5.0 / 3.0;
  const enum gkyl_wv_mhd_div_constraint divb[3] = {
    GKYL_MHD_DIVB_NONE, GKYL_MHD_DIVB_EIGHT_WAVES, GKYL_MHD_DIVB_GLM
  };
  unsigned seed = 1;
  for (int n = 0; n < 20; ++n) {
    struct gkyl_wv_eqn *eqn = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
      .gas_gamma = gas_gamma,
      .mu0 = 1.3,
      .divergence_constraint = divb[n % 3],
      .glm_ch = 2.0,
    });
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
    double q[9] = {
      rho,
      rho * vel[0],
      rho * vel[1],
      rho * vel[2],
      pr / (gas_gamma - 1.0) + 0.5 * rho * vel_sq + 0.5 * mag_sq / 1.3,
      mag[0],
      mag[1],
      mag[2],
      ctest_wv_rand_in(&seed, -0.1, 0.1)
    };
    double vec[9];
    for (int i = 0; i < 9; ++i) {
      vec[i] = ctest_wv_rand_in(&seed, -1.0, 1.0);
    }
    TEST_CHECK(eqn->char_parts_func == 0 && eqn->flux_jac_vec_func != 0);
    TEST_CHECK(ctest_wv_proj_round_trip(eqn, mhd_cons_to_riem, mhd_riem_to_cons, q, vec) < 1.0e-12);
    TEST_CHECK(ctest_wv_char_speeds_jac_diff(eqn, 0, 1.0, 0.0, q, vec) < 1.0e-6);
    TEST_CHECK(ctest_wv_face_flux_diff(eqn, 1.7, q, vec) < 1.0e-10);
    for (int p = 1; p < 8; ++p) {
      TEST_CHECK(
        ctest_wv_proj_eig_diff(eqn, mhd_riem_to_cons, mhd_riem_speeds, 0, 1.0, 0.0, q, p) < 1.0e-6
      );
    }
    gkyl_wv_eqn_release(eqn);
  }
}

// The product of the Jacobian of the flux with a vector is the change of the flux with the state,
// without the characteristic fields: at a state and for a vector without transverse velocity and
// field its transverse components are exactly zero, and without a field and a potential so are
// those of the field and of the potential, for every divergence scheme.
static void
test_flux_jac_vec_zeros(void)
{
  const enum gkyl_wv_mhd_div_constraint divb[3] = {
    GKYL_MHD_DIVB_NONE, GKYL_MHD_DIVB_EIGHT_WAVES, GKYL_MHD_DIVB_GLM
  };
  for (int d = 0; d < 3; ++d) {
    struct gkyl_wv_eqn *eqn = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
      .gas_gamma = 5.0 / 3.0,
      .mu0 = 1.3,
      .divergence_constraint = divb[d],
      .glm_ch = 2.0,
    });
    double out[9];

    double q_aligned[9] = {1.1, 0.33, 0.0, 0.0, 2.0, 0.4, 0.0, 0.0, 0.05};
    double vec_aligned[9] = {0.3, -0.7, 0.0, 0.0, 0.9, 0.2, 0.0, 0.0, -0.4};
    eqn->flux_jac_vec_func(eqn, ctest_wv_geom, ctest_wv_dir, q_aligned, vec_aligned, out);
    TEST_CHECK(out[2] == 0.0 && out[3] == 0.0 && out[6] == 0.0 && out[7] == 0.0);
    TEST_MSG("scheme %d: transverse components %g %g %g %g", d, out[2], out[3], out[6], out[7]);
    TEST_CHECK(out[1] != 0.0 && out[4] != 0.0);

    double q_gas[9] = {1.1, 0.33, -0.2, 0.1, 2.0, 0.0, 0.0, 0.0, 0.0};
    double vec_gas[9] = {0.3, -0.7, 0.5, 0.2, 0.9, 0.0, 0.0, 0.0, 0.0};
    eqn->flux_jac_vec_func(eqn, ctest_wv_geom, ctest_wv_dir, q_gas, vec_gas, out);
    TEST_CHECK(out[5] == 0.0 && out[6] == 0.0 && out[7] == 0.0 && out[8] == 0.0);
    TEST_MSG("scheme %d: field components %g %g %g %g", d, out[5], out[6], out[7], out[8]);
    TEST_CHECK(out[2] != 0.0 && out[3] != 0.0);

    gkyl_wv_eqn_release(eqn);
  }
}

TEST_LIST = {
  {"ctor", test_ctor},
  {"waves", test_waves},
  {"mu0", test_mu0},
  {"riem", test_riem},
  {"state_funcs", test_state_funcs},
  {"char_speeds", test_char_speeds},
  {"flux_jac_vec_zeros", test_flux_jac_vec_zeros},
  {NULL, NULL}
};

#include <acutest.h>
#include <math.h>

#include <gkyl_sr_mhd_frame.h>
#include <gkyl_util.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_sr_mhd.h>
#include <gkyl_wv_sr_mhd_priv.h>
#include "ctest_wv_char_speeds.h"
#include "ctest_wv_face.h"

// Constructor: sizes, function pointers and accessors for every solver and divergence scheme; the
// MHD family accessors serve the SR object.
static void
test_ctor(void)
{
  const enum gkyl_wv_sr_mhd_rp rps[] = {WV_SR_MHD_RP_HLLD, WV_SR_MHD_RP_HLL, WV_SR_MHD_RP_LAX};
  const int nwaves[] = {7, 4, 4};
  const enum gkyl_wv_mhd_div_constraint divbs[] = {GKYL_MHD_DIVB_GLM, GKYL_MHD_DIVB_NONE};
  for (int r = 0; r < 3; ++r) {
    for (int d = 0; d < 2; ++d) {
      struct gkyl_wv_eqn *eqn = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){
        .eos = WV_SR_EULER_EOS_IDEAL,
        .gas_gamma = 4.0 / 3.0,
        .rp_type = rps[r],
        .divergence_constraint = divbs[d],
        .glm_alpha = 0.3,
      });
      TEST_CHECK(eqn->type == GKYL_EQN_SR_MHD);
      TEST_CHECK(gkyl_wv_eqn_is_mhd(eqn));
      TEST_CHECK(eqn->num_equations == 9);
      TEST_CHECK(eqn->num_waves == nwaves[r]);
      TEST_CHECK(eqn->num_diag == 10);
      TEST_CHECK(eqn->waves_func && eqn->qfluct_func && eqn->flux_jump && eqn->check_inv_func);
      TEST_CHECK(eqn->max_speed_func && eqn->rotate_to_local_func && eqn->rotate_to_global_func);
      TEST_CHECK(eqn->wall_bc_func && eqn->no_slip_bc_func && eqn->cons_to_diag);
      TEST_CHECK(eqn->flux_func != 0);
      TEST_CHECK(!gkyl_wv_eqn_is_cu_dev(eqn));
      TEST_CHECK(gkyl_wv_sr_mhd_eos_type(eqn) == WV_SR_EULER_EOS_IDEAL);
      TEST_CHECK(gkyl_wv_sr_mhd_gas_gamma(eqn) == 4.0 / 3.0);
      TEST_CHECK(gkyl_wv_sr_mhd_rp_type(eqn) == rps[r]);
      TEST_CHECK(gkyl_wv_mhd_divergence_constraint(eqn) == divbs[d]);
      TEST_CHECK(gkyl_wv_mhd_glm_alpha(eqn) == 0.3);
      TEST_CHECK(gkyl_wv_mhd_glm_ch_is_adaptive(eqn) == (divbs[d] == GKYL_MHD_DIVB_GLM));
      gkyl_wv_mhd_set_glm_ch(eqn, 0.7);
      TEST_CHECK(gkyl_wv_mhd_glm_ch(eqn) == 0.7);
      gkyl_wv_eqn_release(eqn);
    }
  }
  // Defaults: HLLD with GLM cleaning at the adaptive speed.
  struct gkyl_wv_eqn *eqn =
    gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){.eos = WV_SR_EULER_EOS_RC});
  TEST_CHECK(gkyl_wv_sr_mhd_rp_type(eqn) == WV_SR_MHD_RP_HLLD);
  TEST_CHECK(gkyl_wv_sr_mhd_eos_type(eqn) == WV_SR_EULER_EOS_RC);
  gkyl_wv_eqn_release(eqn);
  eqn = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){.eos = WV_SR_EULER_EOS_SYNGE, .vdim = 2});
  TEST_CHECK(gkyl_wv_sr_mhd_eos_type(eqn) == WV_SR_EULER_EOS_SYNGE);
  TEST_CHECK(gkyl_wv_sr_mhd_vdim(eqn) == 2);
  TEST_CHECK(gkyl_wv_mhd_divergence_constraint(eqn) == GKYL_MHD_DIVB_GLM);
  TEST_CHECK(gkyl_wv_mhd_glm_ch_is_adaptive(eqn));
  gkyl_wv_eqn_release(eqn);
}

// The waves and fluctuations of the object are those of gkyl_sr_mhd_frame_waves_t, the low-order
// flux is the local Lax flux of the full system in two waves (the contract of gkyl_wave_prop: the
// others are not written), and the returned speed is the largest MHD speed (not c_h).
static void
test_waves(void)
{
  double ch = 0.95;
  struct gkyl_wv_eqn *eqn = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = 5.0 / 3.0,
    .rp_type = WV_SR_MHD_RP_HLLD,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_ch = ch,
  });
  struct sr_euler_eos eos = sr_euler_eos_init(WV_SR_EULER_EOS_IDEAL, 5.0 / 3.0, 3);
  double ul[3] = {0.4, -0.9, 0.2}, ur[3] = {-1.3, 0.1, 0.6};
  double Bl[3] = {0.9, -0.3, 1.5}, Br[3] = {1.4, 2.0, -0.7};
  double ql[9], qr[9], delta[9];
  gkyl_wv_sr_mhd_cons_vars(eqn, 2.0, 0.6, ul, Bl, 0.2, ql);
  gkyl_wv_sr_mhd_cons_vars(eqn, 0.6, 0.1, ur, Br, -0.5, qr);
  for (int i = 0; i < 9; ++i) {
    delta[i] = qr[i] - ql[i];
  }

  double waves[63], s[7], amdq[9], apdq[9];
  double waves_ref[63], s_ref[7], amdq_ref[9], apdq_ref[9];
  double smax = gkyl_wv_eqn_waves(
    eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, waves, s
  );
  gkyl_wv_eqn_qfluct(
    eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, waves, s, amdq,
    apdq
  );
  double smax_ref = gkyl_sr_mhd_frame_waves_func(WV_SR_MHD_RP_HLLD)(
    GKYL_MHD_DIVB_GLM, &eos, ch, ql, qr, waves_ref, s_ref
  );
  gkyl_sr_mhd_frame_qfluct_speeds(7, waves_ref, s_ref, amdq_ref, apdq_ref);
  // Same code in another translation unit: equal up to the contraction of multiply-adds (and their
  // amplification by the root finders).
  for (int i = 0; i < 63; ++i) {
    TEST_CHECK(fabs(waves[i] - waves_ref[i]) < 1e-11 * (1.0 + fabs(waves_ref[i])));
  }
  for (int i = 0; i < 7; ++i) {
    TEST_CHECK(fabs(s[i] - s_ref[i]) < 1e-11);
  }
  for (int i = 0; i < 9; ++i) {
    TEST_CHECK(fabs(amdq[i] - amdq_ref[i]) < 1e-11 * (1.0 + fabs(amdq_ref[i])));
    TEST_CHECK(fabs(apdq[i] - apdq_ref[i]) < 1e-11 * (1.0 + fabs(apdq_ref[i])));
  }
  TEST_CHECK(fabs(smax - smax_ref) < 1e-12);
  TEST_CHECK(smax < 1.0);
  TEST_CHECK(s[0] == -ch && s[6] == ch);

  // Low-order flux: two waves at -+alpha, alpha the largest of the fast speeds of the two states
  // and c_h, that sum to the jump of the state, with fluctuations -+alpha W_-+ that sum to the jump
  // of the flux. The entries beyond the two waves keep their values.
  for (int i = 0; i < 63; ++i) {
    waves[i] = 7.0;
  }
  for (int i = 0; i < 7; ++i) {
    s[i] = 7.0;
  }
  double smax_low = gkyl_wv_eqn_waves(
    eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_LOW_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, waves, s
  );
  gkyl_wv_eqn_qfluct(
    eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_LOW_ORDER_FLUX, ql, qr, 1.0, 1.0, waves, s, amdq, apdq
  );
  struct gkyl_sr_mhd_prim pl, pr;
  gkyl_sr_mhd_frame_prim(&eos, ql, &pl);
  gkyl_sr_mhd_frame_prim(&eos, qr, &pr);
  double lml, lpl, lmr, lpr;
  gkyl_sr_mhd_frame_fast_speeds(&pl, &lml, &lpl);
  gkyl_sr_mhd_frame_fast_speeds(&pr, &lmr, &lpr);
  double fast_max = fmax(fmax(fabs(lml), fabs(lpl)), fmax(fabs(lmr), fabs(lpr)));
  double alpha = fmax(fast_max, ch);
  // The fast speeds of another translation unit (the root finder amplifies the contraction of
  // multiply-adds).
  TEST_CHECK(fabs(smax_low - fast_max) < 1e-13);
  TEST_CHECK(fabs(s[0] + alpha) < 1e-13 && fabs(s[1] - alpha) < 1e-13);
  for (int i = 18; i < 63; ++i) {
    TEST_CHECK(waves[i] == 7.0);
  }
  for (int i = 2; i < 7; ++i) {
    TEST_CHECK(s[i] == 7.0);
  }
  double fj[9];
  gkyl_wv_eqn_flux_jump(eqn, ctest_wv_geom, ctest_wv_dir, ql, qr, fj);
  for (int i = 0; i < 9; ++i) {
    double sc = fmax(1.0, fabs(fj[i]) + fabs(delta[i]));
    TEST_CHECK(fabs(waves[i] + waves[9 + i] - delta[i]) < 1e-14 * fmax(1.0, fabs(delta[i])));
    TEST_CHECK(fabs(amdq[i] + alpha * waves[i]) < 1e-13 * sc);
    TEST_CHECK(fabs(apdq[i] - alpha * waves[9 + i]) < 1e-13 * sc);
    TEST_CHECK(fabs(amdq[i] + apdq[i] - fj[i]) < 1e-13 * fmax(1.0, fabs(fj[i])));
  }
  gkyl_wv_eqn_release(eqn);
}

// Primitive variables, invariant domain, walls, diagnostics and the speed bound.
static void
test_state_funcs(void)
{
  struct gkyl_wv_eqn *eqn =
    gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){.eos = WV_SR_EULER_EOS_SYNGE, .vdim = 3});
  double u[3] = {1.2, -0.4, 0.5}, B[3] = {0.8, -0.6, 0.2}, q[9], v[5];
  gkyl_wv_sr_mhd_cons_vars(eqn, 1.3, 0.25, u, B, 0.1, q);
  TEST_CHECK(gkyl_wv_sr_mhd_prim_vars(eqn, q, v));
  TEST_CHECK(gkyl_compare_double(v[0], 1.3, 1e-12));
  TEST_CHECK(gkyl_compare_double(v[1], 0.25, 1e-10));
  for (int i = 0; i < 3; ++i) {
    TEST_CHECK(gkyl_compare_double(v[2 + i], u[i], 1e-11));
  }
  TEST_CHECK(q[5] == B[0] && q[6] == B[1] && q[7] == B[2] && q[8] == 0.1);

  TEST_CHECK(gkyl_wv_eqn_check_inv(eqn, ctest_wv_geom, ctest_wv_dir, q));
  double qbad[9];
  for (int i = 0; i < 9; ++i) {
    qbad[i] = q[i];
  }
  qbad[4] = 0.1 * q[4];
  TEST_CHECK(!gkyl_wv_eqn_check_inv(eqn, ctest_wv_geom, ctest_wv_dir, qbad));
  TEST_CHECK(!gkyl_wv_sr_mhd_prim_vars(eqn, qbad, v));
  qbad[0] = NAN;
  TEST_CHECK(!gkyl_wv_eqn_check_inv(eqn, ctest_wv_geom, ctest_wv_dir, qbad));
  qbad[0] = -1.0;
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
  double diag[10];
  eqn->cons_to_diag(eqn, q, diag);
  for (int i = 0; i < 9; ++i) {
    TEST_CHECK(diag[i] == q[i]);
  }
  TEST_CHECK(gkyl_compare_double(diag[9], 0.5 * (B[0] * B[0] + B[1] * B[1] + B[2] * B[2]), 1e-15));

  // Rotations are inverse to each other, and the bound is at least the fast speeds along any
  // direction (and below the speed of light).
  struct sr_euler_eos eos = sr_euler_eos_init(WV_SR_EULER_EOS_SYNGE, 0.0, 3);
  double smax = gkyl_wv_eqn_max_speed(eqn, ctest_wv_geom, ctest_wv_dir, q);
  TEST_CHECK(smax < 1.0);
  for (int k = 0; k < 20; ++k) {
    double th = 0.3 * k, ph = 0.7 * k;
    double norm[3] = {sin(th) * cos(ph), sin(th) * sin(ph), cos(th)};
    double tau1[3] = {cos(th) * cos(ph), cos(th) * sin(ph), -sin(th)};
    double tau2[3] = {
      norm[1] * tau1[2] - norm[2] * tau1[1], norm[2] * tau1[0] - norm[0] * tau1[2],
      norm[0] * tau1[1] - norm[1] * tau1[0]
    };
    double qloc[9], qg[9];
    gkyl_wv_eqn_rotate_to_local(eqn, tau1, tau2, norm, q, qloc);
    gkyl_wv_eqn_rotate_to_global(eqn, tau1, tau2, norm, qloc, qg);
    for (int i = 0; i < 9; ++i) {
      TEST_CHECK(gkyl_compare_double(qg[i], q[i], 1e-14));
    }
    struct gkyl_sr_mhd_prim p;
    gkyl_sr_mhd_frame_prim(&eos, qloc, &p);
    double lm, lp;
    gkyl_sr_mhd_frame_fast_speeds(&p, &lm, &lp);
    TEST_CHECK(fmax(fabs(lm), fabs(lp)) <= smax * (1 + 1e-12));
  }
  gkyl_wv_eqn_release(eqn);
}

// The characteristic amplitudes of a jump at a state (sr_mhd_cons_to_riem) are those of
// gkyl_sr_mhd_frame_char_amp at the eigensystem of the primitive variables of the state, and
// sr_mhd_riem_to_cons is the inverse, for both divergence schemes.
static void
test_riem(void)
{
  const enum gkyl_wv_mhd_div_constraint divbs[] = {GKYL_MHD_DIVB_GLM, GKYL_MHD_DIVB_NONE};
  for (int d = 0; d < 2; ++d) {
    struct gkyl_wv_eqn *eqn = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){
      .eos = WV_SR_EULER_EOS_RC,
      .divergence_constraint = divbs[d],
    });
    double qs[9], ql[9], qr[9], dq[9], w[9], back[9], v[5];
    double us[3] = {0.6, -0.8, 0.3}, Bs[3] = {0.7, 0.5, -0.9};
    double ul[3] = {1.2, -0.4, 0.5}, Bl[3] = {0.8, -0.6, 0.2};
    double ur[3] = {-0.3, 0.2, 0.9}, Br[3] = {0.1, 0.4, 1.0};
    gkyl_wv_sr_mhd_cons_vars(eqn, 1.1, 0.4, us, Bs, 0.2, qs);
    gkyl_wv_sr_mhd_cons_vars(eqn, 1.3, 0.25, ul, Bl, 0.1, ql);
    gkyl_wv_sr_mhd_cons_vars(eqn, 0.7, 0.6, ur, Br, -0.3, qr);
    TEST_CHECK(gkyl_wv_sr_mhd_prim_vars(eqn, qs, v));
    for (int i = 0; i < 9; ++i) {
      dq[i] = qr[i] - ql[i];
    }
    struct sr_euler_eos eos = sr_euler_eos_init(WV_SR_EULER_EOS_RC, 0.0, 3);
    struct gkyl_sr_mhd_prim p;
    gkyl_sr_mhd_frame_prim(&eos, qs, &p);
    struct gkyl_sr_mhd_frame_eig eig;
    gkyl_sr_mhd_frame_eig_init(&eos, &p, &qs[5], &eig);
    double amp[9];
    gkyl_sr_mhd_frame_char_amp(divbs[d], &eig, dq, amp);
    sr_mhd_cons_to_riem(eqn, qs, dq, w);
    sr_mhd_riem_to_cons(eqn, qs, w, back);
    double amp_size = 0.0;
    for (int i = 0; i < 9; ++i) {
      amp_size = fmax(amp_size, fabs(amp[i]));
    }
    for (int i = 0; i < 9; ++i) {
      TEST_CHECK(fabs(w[i] - amp[i]) < 1e-11 * amp_size);
      TEST_MSG("scheme %d, amplitude %d: %.17g, header %.17g", d, i, w[i], amp[i]);
      TEST_CHECK(fabs(back[i] - dq[i]) < 1e-11);
      TEST_MSG("scheme %d, component %d: %.17g, jump %.17g", d, i, back[i], dq[i]);
    }
    gkyl_wv_eqn_release(eqn);
  }
}

// The characteristic fields of the object are those of the flux at a fixed normal field, and it
// gives the product of the Jacobian of the whole flux with a vector (flux_jac_vec_func) in place
// of the parts of a vector (char_parts_func). Its projections on the fields (sr_mhd_cons_to_riem,
// sr_mhd_riem_to_cons) with their speeds (sr_mhd_riem_speeds) are the eigen-decomposition of the
// Jacobian at a fixed normal field: the round trip of a vector, and the eigenvector relation of
// the seven waves of MHD against centred differences of the flux; the product of the Jacobian
// with a vector against the same differences, at random states.
static void
test_char_speeds(void)
{
  double gas_gamma = 5.0 / 3.0;
  unsigned seed = 1;
  for (int n = 0; n < 20; ++n) {
    // Without the correction of the divergence and with GLM.
    bool is_glm = n % 2 == 1;
    struct gkyl_wv_eqn *eqn = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = gas_gamma,
      .divergence_constraint = is_glm ? GKYL_MHD_DIVB_GLM : GKYL_MHD_DIVB_NONE,
      .glm_ch = 1.0,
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
    double vec[9];
    for (int i = 0; i < 9; ++i) {
      vec[i] = ctest_wv_rand_in(&seed, -1.0, 1.0);
    }
    TEST_CHECK(eqn->char_parts_func == 0 && eqn->flux_jac_vec_func != 0);
    TEST_CHECK(
      ctest_wv_proj_round_trip(eqn, sr_mhd_cons_to_riem, sr_mhd_riem_to_cons, q, vec) < 1.0e-12
    );
    TEST_CHECK(ctest_wv_char_speeds_jac_diff(eqn, 0, 1.0, 0.0, q, vec) < 1.0e-6);
    TEST_CHECK(ctest_wv_face_flux_diff(eqn, 1.7, q, vec) < 1.0e-10);
    for (int p = 1; p < 8; ++p) {
      TEST_CHECK(
        ctest_wv_proj_eig_diff(eqn, sr_mhd_riem_to_cons, sr_mhd_riem_speeds, 0, 1.0, 0.0, q, p) <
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
    struct gkyl_wv_eqn *eqn = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){
      .eos = eos[n % 3],
      .gas_gamma = 5.0 / 3.0,
      .vdim = 3,
      .divergence_constraint = n < 3 ? GKYL_MHD_DIVB_GLM : GKYL_MHD_DIVB_NONE,
      .glm_ch = 1.0,
    });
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
  {"waves", test_waves},
  {"state_funcs", test_state_funcs},
  {"riem", test_riem},
  {"char_speeds", test_char_speeds},
  {"flux_jac_vec_zeros", test_flux_jac_vec_zeros},
  {NULL, NULL}
};

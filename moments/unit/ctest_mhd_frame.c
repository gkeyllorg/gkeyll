#include <acutest.h>
#include <math.h>

#include <gkyl_mhd_frame.h>
#include <gkyl_util.h>

static const enum gkyl_wv_mhd_rp rp_types[] = {
  WV_MHD_RP_ROE, WV_MHD_RP_HLLD, WV_MHD_RP_HLL, WV_MHD_RP_LAX
};
#define NUM_RP_TYPES ((int)(sizeof(rp_types) / sizeof(rp_types[0])))

static const enum gkyl_wv_mhd_div_constraint divb_types[] = {
  GKYL_MHD_DIVB_NONE, GKYL_MHD_DIVB_GLM, GKYL_MHD_DIVB_EIGHT_WAVES
};
#define NUM_DIVB_TYPES ((int)(sizeof(divb_types) / sizeof(divb_types[0])))

// Primitive states [rho, u_n, u_1, u_2, p, B_n, B_1, B_2, psi]: Brio-Wu, Ryu-Jones 2a, a strong
// pair with a jump in B_n and psi, a pair with B_n = 0 and a pair with no tangential field.
static const double prim_pairs[][2][9] = {
  {{1.0, 0.0, 0.0, 0.0, 1.0, 0.75, 1.0, 0.0, 0.0}, {0.125, 0.0, 0.0, 0.0, 0.1, 0.75, -1.0, 0.0, 0.0}
  },
  {{1.08, 1.2, 0.01, 0.5, 0.95, 0.5641895835477563, 1.0155412503859613, 0.5641895835477563, 0.0},
   {1.0, 0.0, 0.0, 0.0, 1.0, 0.5641895835477563, 1.1283791670955126, 0.5641895835477563, 0.0}},
  {{2.0, -0.4, 0.7, -1.1, 3.0, 0.9, -0.3, 1.5, 0.2},
   {0.6, 1.3, -0.2, 0.4, 0.2, 1.4, 2.0, -0.7, -0.5}},
  {{1.0, 0.5, -0.2, 0.3, 0.8, 0.0, 1.0, 0.5, 0.0}, {0.4, -0.3, 0.6, 0.0, 0.3, 0.0, -0.7, 1.2, 0.0}},
  {{1.5, 0.2, 0.3, -0.4, 1.2, 0.8, 0.0, 0.0, 0.1}, {0.7, -0.6, 0.1, 0.2, 0.4, 1.1, 0.0, 0.0, -0.1}}
};
#define NUM_PAIRS ((int)(sizeof(prim_pairs) / sizeof(prim_pairs[0])))

static void
cons_from_prim(double gas_gamma, const double *v, double *q)
{
  q[0] = v[0];
  q[1] = v[0] * v[1];
  q[2] = v[0] * v[2];
  q[3] = v[0] * v[3];
  q[4] = v[4] / (gas_gamma - 1) + 0.5 * v[0] * (v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) +
         0.5 * (v[5] * v[5] + v[6] * v[6] + v[7] * v[7]) + 0.5 * v[8] * v[8];
  q[5] = v[5];
  q[6] = v[6];
  q[7] = v[7];
  q[8] = v[8];
}

static double
max_abs(int n, const double *a)
{
  double m = 0.0;
  for (int i = 0; i < n; ++i) {
    m = fmax(m, fabs(a[i]));
  }
  return m;
}

// The eigenvectors of the 7 MHD waves at a state are eigenvectors of the Jacobian of the flux
// (with B_n and psi fixed) with the speeds of gkyl_mhd_frame_mhd_speeds, and the amplitudes are
// the dual basis: the amplitudes of eigenvector k are the unit vector k. The Jacobian is
// differenced at fourth order.
static void
test_eigensystem(void)
{
  const double gammas[] = {5.0 / 3.0, 1.4, 2.0};
  for (int g = 0; g < 3; ++g) {
    for (int p = 0; p < NUM_PAIRS; ++p) {
      for (int side = 0; side < 2; ++side) {
        double gas_gamma = gammas[g], q[9];
        cons_from_prim(gas_gamma, prim_pairs[p][side], q);
        struct gkyl_mhd_frame_eig eig;
        gkyl_mhd_frame_eig_state(gas_gamma, q, &eig);
        double s[7];
        gkyl_mhd_frame_mhd_speeds(&eig, s);
        for (int k = 0; k < 7; ++k) {
          double r[9], amp[7];
          gkyl_mhd_frame_mhd_eigvec(&eig, k, r);
          gkyl_mhd_frame_mhd_amp(&eig, r, amp);
          for (int j = 0; j < 7; ++j) {
            TEST_CHECK(fabs(amp[j] - (j == k ? 1.0 : 0.0)) < 1e-13);
            TEST_MSG("gamma %d pair %d side %d: amp %d of r_%d = %.17g", g, p, side, j, k, amp[j]);
          }
          // Directional derivative of the flux along r by central differences.
          double eps = 1e-3 * fmax(1.0, max_abs(9, q)) / fmax(1.0, max_abs(9, r));
          double jr[9] = {0.0};
          const double c[2] = {8.0, -1.0};
          for (int o = 0; o < 2; ++o) {
            double qp[9], qm[9], fp[9], fm[9];
            for (int i = 0; i < 9; ++i) {
              qp[i] = q[i] + (o + 1) * eps * r[i];
              qm[i] = q[i] - (o + 1) * eps * r[i];
            }
            gkyl_mhd_frame_flux(gas_gamma, 0.0, qp, fp);
            gkyl_mhd_frame_flux(gas_gamma, 0.0, qm, fm);
            for (int i = 0; i < 9; ++i) {
              jr[i] += c[o] * (fp[i] - fm[i]) / (12.0 * eps);
            }
          }
          double scale = fmax(1.0, max_abs(9, jr));
          for (int i = 0; i < 9; ++i) {
            TEST_CHECK(fabs(jr[i] - s[k] * r[i]) < 1e-8 * scale);
            TEST_MSG(
              "gamma %d pair %d side %d wave %d comp %d: J r = %.12g, lambda r = %.12g", g, p, side,
              k, i, jr[i], s[k] * r[i]
            );
          }
        }
      }
    }
  }
}

// The amplitudes stay a basis where the eigensystem degenerates: B_t = 0 with a < c_a and a > c_a,
// the triple umbilic point (B_t = 0, a = c_a), B_n = 0 and B = 0.
static void
test_degenerate(void)
{
  double gas_gamma = 5.0 / 3.0;
  double a2 = 1.0, rho = 1.0, p = rho * a2 / gas_gamma;
  const double fields[][3] = {
    {2.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.7, -0.2}, {0.0, 0.0, 0.0}
  };
  for (int f = 0; f < 5; ++f) {
    double v[9] = {rho, 0.3, -0.1, 0.2, p, fields[f][0], fields[f][1], fields[f][2], 0.0};
    double q[9];
    cons_from_prim(gas_gamma, v, q);
    struct gkyl_mhd_frame_eig eig;
    gkyl_mhd_frame_eig_state(gas_gamma, q, &eig);
    for (int k = 0; k < 7; ++k) {
      double r[9], amp[7];
      gkyl_mhd_frame_mhd_eigvec(&eig, k, r);
      TEST_CHECK(max_abs(9, r) > 1e-3);
      gkyl_mhd_frame_mhd_amp(&eig, r, amp);
      for (int j = 0; j < 7; ++j) {
        TEST_CHECK(fabs(amp[j] - (j == k ? 1.0 : 0.0)) < 1e-12);
        TEST_MSG("field %d: amp %d of r_%d = %.17g", f, j, k, amp[j]);
      }
    }
  }
}

// gkyl_mhd_frame_char_recomp inverts gkyl_mhd_frame_char_amp for every divergence scheme.
static void
test_char_roundtrip(void)
{
  double gas_gamma = 5.0 / 3.0;
  for (int d = 0; d < NUM_DIVB_TYPES; ++d) {
    for (int p = 0; p < NUM_PAIRS; ++p) {
      double ql[9], qr[9], dq[9], amp[9], dq2[9];
      cons_from_prim(gas_gamma, prim_pairs[p][0], ql);
      cons_from_prim(gas_gamma, prim_pairs[p][1], qr);
      for (int i = 0; i < 9; ++i) {
        dq[i] = qr[i] - ql[i];
      }
      struct gkyl_mhd_frame_eig eig;
      gkyl_mhd_frame_eig_state(gas_gamma, ql, &eig);
      gkyl_mhd_frame_char_amp(divb_types[d], &eig, dq, amp);
      gkyl_mhd_frame_char_recomp(divb_types[d], &eig, amp, dq2);
      double scale = fmax(1.0, max_abs(9, dq));
      for (int i = 0; i < 9; ++i) {
        TEST_CHECK(fabs(dq2[i] - dq[i]) < 1e-13 * scale);
        TEST_MSG("divb %d pair %d comp %d: %.17g against %.17g", d, p, i, dq2[i], dq[i]);
      }
    }
  }
}

// Roe property of the linearization: between two states with the same B_n the speeds times the
// waves sum to the jump in the flux.
static void
test_roe_property(void)
{
  const double gammas[] = {5.0 / 3.0, 1.4, 2.0};
  for (int g = 0; g < 3; ++g) {
    for (int p = 0; p < NUM_PAIRS; ++p) {
      double gas_gamma = gammas[g], ql[9], qr[9], qls[9], qrs[9];
      cons_from_prim(gas_gamma, prim_pairs[p][0], ql);
      cons_from_prim(gas_gamma, prim_pairs[p][1], qr);
      gkyl_mhd_frame_div_states(GKYL_MHD_DIVB_NONE, ql, qr, qls, qrs);
      double waves[63], s[7], fl[9], fr[9];
      gkyl_mhd_frame_roe_waves(gas_gamma, qls, qrs, waves, s);
      gkyl_mhd_frame_flux(gas_gamma, 0.0, qls, fl);
      gkyl_mhd_frame_flux(gas_gamma, 0.0, qrs, fr);
      double df[9], dq[9];
      for (int i = 0; i < 9; ++i) {
        df[i] = dq[i] = 0.0;
        for (int k = 0; k < 7; ++k) {
          df[i] += s[k] * waves[9 * k + i];
          dq[i] += waves[9 * k + i];
        }
      }
      double fscale = fmax(1.0, max_abs(9, fr)), qscale = fmax(1.0, max_abs(9, qrs));
      for (int i = 0; i < 9; ++i) {
        TEST_CHECK(fabs(df[i] - (fr[i] - fl[i])) < 1e-13 * fscale);
        TEST_MSG("gamma %d pair %d comp %d: %.17g against %.17g", g, p, i, df[i], fr[i] - fl[i]);
        TEST_CHECK(fabs(dq[i] - (qrs[i] - qls[i])) < 1e-13 * qscale);
      }
    }
  }
}

// The fluctuations of every solver, the speeds times the waves, sum to the jump in the flux (GLM
// and no correction) or to the jump in the flux of the decoupled states plus the speed times the
// eighth wave (eight waves); the waves sum to the jump of the state (with GLM for rho, B_n and psi).
static void
test_conservation(void)
{
  double gas_gamma = 5.0 / 3.0, ch = 3.7;
  for (int r = 0; r < NUM_RP_TYPES; ++r) {
    for (int d = 0; d < NUM_DIVB_TYPES; ++d) {
      enum gkyl_wv_mhd_div_constraint divb = divb_types[d];
      int nw = gkyl_mhd_frame_num_waves(rp_types[r]);
      for (int p = 0; p < NUM_PAIRS; ++p) {
        double ql[9], qr[9];
        cons_from_prim(gas_gamma, prim_pairs[p][0], ql);
        cons_from_prim(gas_gamma, prim_pairs[p][1], qr);
        double waves[81], s[9], amdq[9], apdq[9];
        gkyl_mhd_frame_waves_func(rp_types[r])(divb, gas_gamma, ch, ql, qr, waves, s);
        gkyl_mhd_frame_qfluct_waves(nw, waves, s, amdq, apdq);

        double chf = divb == GKYL_MHD_DIVB_GLM ? ch : 0.0;
        double fl[9], fr[9], target[9];
        if (divb == GKYL_MHD_DIVB_EIGHT_WAVES) {
          double qls[9], qrs[9];
          gkyl_mhd_frame_div_states(divb, ql, qr, qls, qrs);
          gkyl_mhd_frame_flux(gas_gamma, 0.0, qls, fl);
          gkyl_mhd_frame_flux(gas_gamma, 0.0, qrs, fr);
          for (int i = 0; i < 9; ++i) {
            target[i] = fr[i] - fl[i] + s[nw - 1] * waves[9 * (nw - 1) + i];
          }
        } else {
          gkyl_mhd_frame_flux(gas_gamma, chf, ql, fl);
          gkyl_mhd_frame_flux(gas_gamma, chf, qr, fr);
          for (int i = 0; i < 9; ++i) {
            target[i] = fr[i] - fl[i];
          }
        }
        double fscale = fmax(1.0, max_abs(9, fr)), qscale = fmax(1.0, max_abs(9, qr));
        for (int i = 0; i < 9; ++i) {
          double wsum = 0.0;
          for (int w = 0; w < nw; ++w) {
            wsum += waves[9 * w + i];
          }
          // With GLM the divergence waves hold the jump of the flux over their speed: the jump
          // of the state for rho, B_n and psi.
          bool is_state_jump = divb != GKYL_MHD_DIVB_GLM || i == 0 || i == 5 || i == 8;
          TEST_CHECK(!is_state_jump || fabs(wsum - (qr[i] - ql[i])) < 1e-13 * qscale);
          TEST_MSG(
            "rp %d divb %d pair %d comp %d: wave sum %.17g against %.17g", r, d, p, i, wsum,
            qr[i] - ql[i]
          );
          TEST_CHECK(fabs(amdq[i] + apdq[i] - target[i]) < 1e-13 * fscale);
          TEST_MSG(
            "rp %d divb %d pair %d comp %d: fluct sum %.17g against %.17g", r, d, p, i,
            amdq[i] + apdq[i], target[i]
          );
        }
      }
    }
  }
}

// The numerical flux of two equal states is lenr F(q).
static void
test_consistency(void)
{
  double gas_gamma = 5.0 / 3.0, lenr = 0.7, ch = 2.5;
  const enum gkyl_wv_mhd_div_constraint divbs[] = {GKYL_MHD_DIVB_NONE, GKYL_MHD_DIVB_GLM};
  for (int r = 0; r < NUM_RP_TYPES; ++r) {
    for (int d = 0; d < 2; ++d) {
      for (int p = 0; p < NUM_PAIRS; ++p) {
        for (int side = 0; side < 2; ++side) {
          double q[9], f[9], fhat[9];
          cons_from_prim(gas_gamma, prim_pairs[p][side], q);
          double chf = divbs[d] == GKYL_MHD_DIVB_GLM ? ch : 0.0;
          gkyl_mhd_frame_flux(gas_gamma, chf, q, f);
          gkyl_mhd_frame_numerical_flux(
            gkyl_mhd_frame_waves_func(rp_types[r]), gkyl_mhd_frame_num_waves(rp_types[r]), divbs[d],
            gas_gamma, ch, lenr, q, q, fhat
          );
          double scale = max_abs(9, f);
          for (int m = 0; m < 9; ++m) {
            TEST_CHECK(fabs(fhat[m] - lenr * f[m]) <= 1e-14 * lenr * scale);
            TEST_MSG(
              "rp %d divb %d pair %d side %d comp %d: %.17g against %.17g", r, d, p, side, m,
              fhat[m], lenr * f[m]
            );
          }
        }
      }
    }
  }
}

// With GLM the fluxes of B_n and psi are those of the exact solution of the linear (B_n, psi)
// problem for every solver: ch psi* and ch B_n*.
static void
test_glm_flux(void)
{
  double gas_gamma = 5.0 / 3.0, ch = 4.0;
  for (int r = 0; r < NUM_RP_TYPES; ++r) {
    for (int p = 0; p < NUM_PAIRS; ++p) {
      double ql[9], qr[9], fhat[9];
      cons_from_prim(gas_gamma, prim_pairs[p][0], ql);
      cons_from_prim(gas_gamma, prim_pairs[p][1], qr);
      gkyl_mhd_frame_numerical_flux(
        gkyl_mhd_frame_waves_func(rp_types[r]), gkyl_mhd_frame_num_waves(rp_types[r]),
        GKYL_MHD_DIVB_GLM, gas_gamma, ch, 1.0, ql, qr, fhat
      );
      double bns = 0.5 * (ql[5] + qr[5]) - 0.5 * (qr[8] - ql[8]);
      double psis = 0.5 * (ql[8] + qr[8]) - 0.5 * (qr[5] - ql[5]);
      TEST_CHECK(gkyl_compare_double(fhat[5], ch * psis, 1e-14));
      TEST_CHECK(gkyl_compare_double(fhat[8], ch * bns, 1e-14));
    }
  }
}

// The energy holds psi^2/2 and its flux c_h psi B_n: a divergence error at rest (a jump in B_n
// only, in a cold gas) is cleaned without taking energy from the gas. The first-order update of
// the left cell changes the pressure by (gas_gamma - 1) lambda ch a^2 (1 - lambda ch) - O(lambda^2)
// kinetic energy, a = B_n* - B_n,l, for every solver; with the energy of Dedner et al. (2002) it
// would lose (gas_gamma - 1) lambda ch B_n a, which makes the pressure negative here.
static void
test_glm_energy(void)
{
  double gas_gamma = 5.0 / 3.0, ch = 2.0, lam = 0.25; // lambda = dt/dx, lambda ch = 0.5.
  const double vl[9] = {1.0, 0.0, 0.0, 0.0, 1.0e-4, 1.0, 0.5, 0.0, 0.0};
  double vr[9];
  for (int i = 0; i < 9; ++i) {
    vr[i] = vl[i];
  }
  vr[5] = 1.2; // Divergence error.
  for (int r = 0; r < NUM_RP_TYPES; ++r) {
    double ql[9], qr[9], fl[9], fhat[9], qn[9];
    cons_from_prim(gas_gamma, vl, ql);
    cons_from_prim(gas_gamma, vr, qr);
    gkyl_mhd_frame_flux(gas_gamma, ch, ql, fl);
    gkyl_mhd_frame_numerical_flux(
      gkyl_mhd_frame_waves_func(rp_types[r]), gkyl_mhd_frame_num_waves(rp_types[r]),
      GKYL_MHD_DIVB_GLM, gas_gamma, ch, 1.0, ql, qr, fhat
    );
    TEST_CHECK(gkyl_compare_double(fhat[0], 0.0, 1e-15));
    double bns = 0.5 * (ql[5] + qr[5]), psis = -0.5 * (qr[5] - ql[5]);
    TEST_CHECK(gkyl_compare_double(fhat[4], ch * psis * bns, 1e-14));
    TEST_MSG("rp %d: energy flux %.17g against %.17g", r, fhat[4], ch * psis * bns);
    for (int i = 0; i < 9; ++i) {
      qn[i] = ql[i] - lam * (fhat[i] - fl[i]);
    }
    double a = bns - ql[5], ke = 0.5 * (qn[1] * qn[1] + qn[2] * qn[2] + qn[3] * qn[3]) / qn[0];
    double dp = (gas_gamma - 1.0) * (lam * ch * a * a * (1.0 - lam * ch) - ke);
    double pn = gkyl_mhd_frame_pressure(gas_gamma, qn);
    TEST_CHECK(pn > vl[4]);
    TEST_CHECK(gkyl_compare_double(pn - vl[4], dp, 1e-12));
    TEST_MSG("rp %d: pressure %.17g, change %.17g against %.17g", r, pn, pn - vl[4], dp);
  }
}

// An isolated stationary contact (jump of the density only) is resolved exactly by Roe and HLLD:
// the numerical flux is the flux of either side.
static void
test_contact(void)
{
  double gas_gamma = 5.0 / 3.0;
  const enum gkyl_wv_mhd_rp exact[] = {WV_MHD_RP_ROE, WV_MHD_RP_HLLD};
  for (int r = 0; r < 2; ++r) {
    double vl[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.8, 0.6, -0.3, 0.0};
    double vr[9] = {0.2, 0.0, 0.0, 0.0, 1.0, 0.8, 0.6, -0.3, 0.0};
    double ql[9], qr[9], fl[9], fhat[9];
    cons_from_prim(gas_gamma, vl, ql);
    cons_from_prim(gas_gamma, vr, qr);
    gkyl_mhd_frame_flux(gas_gamma, 0.0, ql, fl);
    gkyl_mhd_frame_numerical_flux(
      gkyl_mhd_frame_waves_func(exact[r]), gkyl_mhd_frame_num_waves(exact[r]), GKYL_MHD_DIVB_NONE,
      gas_gamma, 0.0, 1.0, ql, qr, fhat
    );
    for (int m = 0; m < 9; ++m) {
      TEST_CHECK(fabs(fhat[m] - fl[m]) < 1e-14 * fmax(1.0, max_abs(9, fl)));
      TEST_MSG("rp %d comp %d: %.17g against %.17g", r, m, fhat[m], fl[m]);
    }
  }
}

// Supersonic flow to the right: the numerical flux is the flux of the left state.
static void
test_upwind(void)
{
  double gas_gamma = 5.0 / 3.0;
  double vl[9] = {1.0, 8.0, 0.3, -0.2, 1.0, 0.5, 0.4, 0.1, 0.0};
  double vr[9] = {0.8, 7.5, -0.1, 0.4, 0.7, 0.5, -0.2, 0.3, 0.0};
  double ql[9], qr[9], fl[9];
  cons_from_prim(gas_gamma, vl, ql);
  cons_from_prim(gas_gamma, vr, qr);
  gkyl_mhd_frame_flux(gas_gamma, 0.0, ql, fl);
  for (int r = 0; r < NUM_RP_TYPES; ++r) {
    if (rp_types[r] == WV_MHD_RP_LAX) {
      continue;
    }
    double fhat[9];
    gkyl_mhd_frame_numerical_flux(
      gkyl_mhd_frame_waves_func(rp_types[r]), gkyl_mhd_frame_num_waves(rp_types[r]),
      GKYL_MHD_DIVB_NONE, gas_gamma, 0.0, 1.0, ql, qr, fhat
    );
    for (int m = 0; m < 9; ++m) {
      TEST_CHECK(fabs(fhat[m] - fl[m]) < 1e-13 * fmax(1.0, max_abs(9, fl)));
      TEST_MSG("rp %d comp %d: %.17g against %.17g", r, m, fhat[m], fl[m]);
    }
  }
}

// Rotation to the frame and back is the identity, and the scalars are unchanged.
static void
test_rotation(void)
{
  double th = 0.4, ph = 1.1;
  double norm[3] = {sin(th) * cos(ph), sin(th) * sin(ph), cos(th)};
  double tau1[3] = {cos(th) * cos(ph), cos(th) * sin(ph), -sin(th)};
  double tau2[3] = {
    norm[1] * tau1[2] - norm[2] * tau1[1], norm[2] * tau1[0] - norm[0] * tau1[2],
    norm[0] * tau1[1] - norm[1] * tau1[0]
  };
  double q[9] = {1.3, 0.2, -0.5, 0.9, 4.0, 0.3, 1.2, -0.8, 0.05}, ql[9], qg[9];
  gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, q, ql);
  gkyl_mhd_frame_rot_to_global(tau1, tau2, norm, ql, qg);
  for (int i = 0; i < 9; ++i) {
    TEST_CHECK(gkyl_compare_double(qg[i], q[i], 1e-14));
  }
  TEST_CHECK(ql[0] == q[0] && ql[4] == q[4] && ql[8] == q[8]);
  TEST_CHECK(gkyl_compare_double(ql[1], q[1] * norm[0] + q[2] * norm[1] + q[3] * norm[2], 1e-14));
  TEST_CHECK(gkyl_compare_double(ql[5], q[5] * norm[0] + q[6] * norm[1] + q[7] * norm[2], 1e-14));
}

// The HLLD fan is ordered and its states admissible, the conditions of positivity of a
// Godunov-type scheme: a pair of a DG rotor (a dense, slow state next to a light one moving away
// from it, gas_gamma = 1.4) where the outer speeds of HLL put the inner states at pressure -0.5,
// and a pair along the field (where the fast and Alfven speeds agree) where they put a rotational
// wave outside the fast one. Where the fan is not admissible HLLD gives the waves of HLL (in the
// first and the last places, the others empty): a pair with strong transverse jumps.
static void
test_hlld_fallback(void)
{
  double gas_gamma = 1.4;
  const double pairs[2][2][9] = {
    {{4.2517, -0.63478, 0.14242, 0.0, 1.8622, 0.5699, -0.066782, 0.0, 0.0},
     {1.7983, -0.78393, 0.0087461, 0.0, 0.77075, 0.5699, -0.16649, 0.0, 0.0}},
    {{1.0021, -0.0026929, -0.0031787, 0.0, 3.5062, 1.4133, -0.0025645, 0.0, 0.0},
     {1.0282, -0.025872, -0.029002, 0.0, 3.5782, 1.4133, -0.025162, 0.0, 0.0}}
  };
  int nb = gkyl_mhd_frame_num_base_waves(WV_MHD_RP_HLLD);
  for (int p = 0; p < 2; ++p) {
    const double *ql = pairs[p][0], *qr = pairs[p][1];
    double wd[45], sd[5];
    TEST_CHECK(gkyl_mhd_frame_hlld_waves(gas_gamma, ql, qr, wd, sd));
    double st[9];
    for (int i = 0; i < 9; ++i) {
      st[i] = ql[i];
    }
    for (int k = 0; k < nb; ++k) {
      if (k > 0) {
        TEST_CHECK(sd[k - 1] <= sd[k]);
        TEST_MSG("pair %d: speeds %d and %d: %.17g > %.17g", p, k - 1, k, sd[k - 1], sd[k]);
      }
      for (int i = 0; i < 9; ++i) {
        st[i] += wd[9 * k + i];
      }
      TEST_CHECK(st[0] > 0.0 && gkyl_mhd_frame_pressure(gas_gamma, st) > 0.0);
      TEST_MSG(
        "pair %d state %d: rho %g p %g", p, k + 1, st[0], gkyl_mhd_frame_pressure(gas_gamma, st)
      );
    }
  }

  // Primitive states [rho, u_n, u_1, u_2, p, B_n, B_1, B_2, psi], gas_gamma = 5/3.
  const double vl[9] = {0.408, 0.306, -0.740, -0.166, 0.006, -2.347, -0.726, -1.953, 0.0};
  const double vr[9] = {1.550, 0.304, 2.550, -2.409, 6.273, -2.347, 2.964, 1.646, 0.0};
  double ql[9], qr[9], wd[45], sd[5];
  cons_from_prim(5.0 / 3.0, vl, ql);
  cons_from_prim(5.0 / 3.0, vr, qr);
  TEST_CHECK(!gkyl_mhd_frame_hlld_waves(5.0 / 3.0, ql, qr, wd, sd));
  double waves[81], s[9], wh[36], sh[4];
  double smax =
    gkyl_mhd_frame_waves_func(WV_MHD_RP_HLLD)(GKYL_MHD_DIVB_NONE, 5.0 / 3.0, 0.0, ql, qr, waves, s);
  double smax_hll =
    gkyl_mhd_frame_waves_func(WV_MHD_RP_HLL)(GKYL_MHD_DIVB_NONE, 5.0 / 3.0, 0.0, ql, qr, wh, sh);
  TEST_CHECK(smax == smax_hll);
  TEST_CHECK(s[1] == sh[1] && s[nb] == sh[2]);
  for (int i = 0; i < 9; ++i) {
    TEST_CHECK(waves[9 + i] == wh[9 + i]);
    TEST_CHECK(waves[9 * nb + i] == wh[18 + i]);
    for (int k = 2; k < nb; ++k) {
      TEST_CHECK(waves[9 * k + i] == 0.0);
    }
  }
}

// A reversal of the tangential field (its Roe average exactly zero): each Roe wave of two states
// with the field and the velocity in the x-y plane stays in the plane, and the waves still sum to
// the jump of the state.
static void
test_planar_reversal(void)
{
  double gas_gamma = 5.0 / 3.0;
  double ql[9] = {1.0, 0.2, -0.1, 0.0, 0.0, 0.75, -0.4, 0.0, 0.0};
  double qr[9] = {1.0, 0.3, 0.2, 0.0, 0.0, 0.75, 0.4, 0.0, 0.0};
  const double *sides[2] = {ql, qr};
  double *sides_w[2] = {ql, qr};
  for (int k = 0; k < 2; ++k) {
    const double *q = sides[k];
    sides_w[k][4] = 1.0 / (gas_gamma - 1.0) + 0.5 * (q[1] * q[1] + q[2] * q[2]) / q[0] +
                    0.5 * (q[5] * q[5] + q[6] * q[6]);
  }
  double waves[7 * 9], s[7];
  gkyl_mhd_frame_roe_waves(gas_gamma, ql, qr, waves, s);
  for (int k = 0; k < 7; ++k) {
    TEST_CHECK(waves[9 * k + 3] == 0.0);
    TEST_CHECK(waves[9 * k + 7] == 0.0);
  }
  for (int i = 0; i < 9; ++i) {
    double sum = 0.0;
    for (int k = 0; k < 7; ++k) {
      sum += waves[9 * k + i];
    }
    TEST_CHECK(gkyl_compare(sum, qr[i] - ql[i], 1e-13));
  }
}

TEST_LIST = {
  {"eigensystem", test_eigensystem},
  {"degenerate", test_degenerate},
  {"char_roundtrip", test_char_roundtrip},
  {"roe_property", test_roe_property},
  {"conservation", test_conservation},
  {"consistency", test_consistency},
  {"glm_flux", test_glm_flux},
  {"glm_energy", test_glm_energy},
  {"contact", test_contact},
  {"hlld_fallback", test_hlld_fallback},
  {"planar_reversal", test_planar_reversal},
  {"upwind", test_upwind},
  {"rotation", test_rotation},
  {NULL, NULL}
};

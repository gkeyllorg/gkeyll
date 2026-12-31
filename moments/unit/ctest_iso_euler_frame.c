#include <acutest.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#include <gkyl_iso_euler_frame.h>
#include <gkyl_util.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_iso_euler.h>
#include "ctest_wv_face.h"

static const enum gkyl_wv_iso_euler_rp rp_types[] = {WV_ISO_EULER_RP_LAX, WV_ISO_EULER_RP_ROE};
#define NUM_RP_TYPES ((int)(sizeof(rp_types) / sizeof(rp_types[0])))

// Primitive states [rho, u_n, u_1, u_2]: subsonic, sonic, supersonic and a strong jump.
static const double prim_pairs[][2][4] = {
  {{1.0, 0.3, -0.2, 0.1}, {0.125, -0.1, 0.25, 0.0}},
  {{1.0, 1.1, 0.4, -0.3}, {0.9, 1.3, -0.1, 0.2}},
  {{0.5, -2.0, 0.0, 0.5}, {1.5, 1.5, 0.3, 0.0}},
  {{10.0, 4.0, -0.3, 0.1}, {0.01, -3.0, 0.2, 0.0}}
};
#define NUM_PAIRS ((int)(sizeof(prim_pairs) / sizeof(prim_pairs[0])))

static void
cons_from_prim(const double *v, double *q)
{
  q[0] = v[0];
  q[1] = v[0] * v[1];
  q[2] = v[0] * v[2];
  q[3] = v[0] * v[3];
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

// The numerical flux of two equal states is lenr F(q).
static void
test_consistency(void)
{
  double vt = 0.8, lenr = 0.7;
  for (int r = 0; r < NUM_RP_TYPES; ++r) {
    for (int p = 0; p < NUM_PAIRS; ++p) {
      for (int side = 0; side < 2; ++side) {
        double q[4], f[4], fhat[4];
        cons_from_prim(prim_pairs[p][side], q);
        gkyl_iso_euler_frame_flux(vt, q, f);
        gkyl_iso_euler_frame_numerical_flux(
          gkyl_iso_euler_frame_waves_func(rp_types[r]), gkyl_iso_euler_frame_num_waves(rp_types[r]),
          vt, lenr, q, q, fhat
        );
        double scale = max_abs(4, f);
        for (int m = 0; m < 4; ++m) {
          TEST_CHECK(fabs(fhat[m] - lenr * f[m]) <= 1e-14 * lenr * scale);
          TEST_MSG(
            "rp %d, pair %d, side %d, component %d: %.17g against %.17g", r, p, side, m, fhat[m],
            lenr * f[m]
          );
        }
      }
    }
  }
}

// The fluctuations of both solvers add up to the jump of the flux, and the waves to the jump of
// the state.
static void
test_conservation(void)
{
  double vt = 1.3;
  for (int r = 0; r < NUM_RP_TYPES; ++r) {
    for (int p = 0; p < NUM_PAIRS; ++p) {
      double ql[4], qr[4], fl[4], fr[4], delta[4], waves[12], s[3], amdq[4], apdq[4];
      cons_from_prim(prim_pairs[p][0], ql);
      cons_from_prim(prim_pairs[p][1], qr);
      gkyl_iso_euler_frame_flux(vt, ql, fl);
      gkyl_iso_euler_frame_flux(vt, qr, fr);
      for (int m = 0; m < 4; ++m) {
        delta[m] = qr[m] - ql[m];
      }
      int num_waves = gkyl_iso_euler_frame_num_waves(rp_types[r]);
      gkyl_iso_euler_frame_waves_func(rp_types[r])(vt, delta, ql, qr, waves, s);
      gkyl_iso_euler_frame_qfluct(num_waves, waves, s, amdq, apdq);

      double fscale = fmax(max_abs(4, fl), max_abs(4, fr));
      double qscale = fmax(max_abs(4, ql), max_abs(4, qr));
      for (int m = 0; m < 4; ++m) {
        double wsum = 0.0;
        for (int w = 0; w < num_waves; ++w) {
          wsum += waves[4 * w + m];
        }
        TEST_CHECK(fabs(amdq[m] + apdq[m] - (fr[m] - fl[m])) <= 1e-13 * fscale);
        TEST_MSG(
          "rp %d, pair %d, component %d: %.17g against %.17g", r, p, m, amdq[m] + apdq[m],
          fr[m] - fl[m]
        );
        TEST_CHECK(fabs(wsum - delta[m]) <= 1e-13 * qscale);
      }
    }
  }
}

// When both states move faster than vt along the normal, the Roe solver returns lenr F(q_l) (to
// round-off).
static void
test_upwind(void)
{
  double vt = 1.0, lenr = 1.3;
  double vl[4] = {1.0, 3.0, 0.2, -0.4}, vr[4] = {0.7, 2.6, -0.1, 0.3};
  double ql[4], qr[4], fl[4], fhat[4];
  cons_from_prim(vl, ql);
  cons_from_prim(vr, qr);
  gkyl_iso_euler_frame_flux(vt, ql, fl);
  double smax = gkyl_iso_euler_frame_numerical_flux(
    gkyl_iso_euler_frame_waves_func(WV_ISO_EULER_RP_ROE),
    gkyl_iso_euler_frame_num_waves(WV_ISO_EULER_RP_ROE), vt, lenr, ql, qr, fhat
  );
  for (int m = 0; m < 4; ++m) {
    TEST_CHECK(fabs(fhat[m] - lenr * fl[m]) <= 1e-15 * lenr * max_abs(4, fl));
  }
  double delta[4], waves[12], s[3];
  for (int m = 0; m < 4; ++m) {
    delta[m] = qr[m] - ql[m];
  }
  gkyl_iso_euler_frame_roe_waves(vt, delta, ql, qr, waves, s);
  for (int w = 0; w < 3; ++w) {
    TEST_CHECK(s[w] > 0.0);
    TEST_CHECK(lenr * fabs(s[w]) <= smax);
  }
}

// The rotations to and from an orthonormal frame are inverse.
static void
test_rotation(void)
{
  double a = 0.37, b = -1.1;
  double norm[3] = {cos(a) * cos(b), sin(a) * cos(b), sin(b)};
  double tau1[3] = {-sin(a), cos(a), 0.0};
  double tau2[3] = {
    norm[1] * tau1[2] - norm[2] * tau1[1], norm[2] * tau1[0] - norm[0] * tau1[2],
    norm[0] * tau1[1] - norm[1] * tau1[0]
  };
  for (int p = 0; p < NUM_PAIRS; ++p) {
    double q[4], qloc[4], qback[4];
    cons_from_prim(prim_pairs[p][0], q);
    gkyl_iso_euler_frame_rot_to_local(tau1, tau2, norm, q, qloc);
    gkyl_iso_euler_frame_rot_to_global(tau1, tau2, norm, qloc, qback);
    double scale = max_abs(4, q);
    for (int m = 0; m < 4; ++m) {
      TEST_CHECK(fabs(qback[m] - q[m]) <= 1e-15 * scale);
    }
  }
}

// The finite-volume wave equation object computes the waves, speeds and fluctuations of the same
// solvers (to round-off: fast-math may contract the two compiled copies differently).
static void
test_wv_iso_euler(void)
{
  double vt = 0.9;
  for (int r = 0; r < NUM_RP_TYPES; ++r) {
    struct gkyl_wv_eqn *eqn =
      gkyl_wv_iso_euler_inew(&(struct gkyl_wv_iso_euler_inp){.vt = vt, .rp_type = rp_types[r]});
    TEST_CHECK(gkyl_wv_iso_euler_rp_type(eqn) == rp_types[r]);
    int num_waves = gkyl_iso_euler_frame_num_waves(rp_types[r]);
    TEST_CHECK(eqn->num_waves == num_waves);
    for (int p = 0; p < NUM_PAIRS; ++p) {
      double ql[4], qr[4], delta[4];
      cons_from_prim(prim_pairs[p][0], ql);
      cons_from_prim(prim_pairs[p][1], qr);
      for (int m = 0; m < 4; ++m) {
        delta[m] = qr[m] - ql[m];
      }
      double waves[12] = {0.0}, s[3] = {0.0}, amdq[4], apdq[4];
      double waves_wv[12] = {0.0}, s_wv[3] = {0.0}, amdq_wv[4], apdq_wv[4];
      double smax = gkyl_iso_euler_frame_waves_func(rp_types[r])(vt, delta, ql, qr, waves, s);
      gkyl_iso_euler_frame_qfluct(num_waves, waves, s, amdq, apdq);
      double smax_wv = gkyl_wv_eqn_waves(
        eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0,
        waves_wv, s_wv
      );
      gkyl_wv_eqn_qfluct(
        eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, waves_wv, s_wv,
        amdq_wv, apdq_wv
      );
      double qscale = fmax(max_abs(4, ql), max_abs(4, qr));
      double fscale = qscale * smax;
      TEST_CHECK(fabs(smax - smax_wv) <= 1e-15 * smax);
      for (int w = 0; w < num_waves; ++w) {
        TEST_CHECK(fabs(s[w] - s_wv[w]) <= 1e-15 * smax);
        for (int m = 0; m < 4; ++m) {
          TEST_CHECK(fabs(waves[4 * w + m] - waves_wv[4 * w + m]) <= 1e-14 * qscale);
        }
      }
      for (int m = 0; m < 4; ++m) {
        TEST_CHECK(fabs(amdq[m] - amdq_wv[m]) <= 1e-14 * fscale);
        TEST_CHECK(fabs(apdq[m] - apdq_wv[m]) <= 1e-14 * fscale);
      }
    }
    gkyl_wv_eqn_release(eqn);
  }
}

// The two halves of the kinetic flux splitting add up to the flux, at every flow speed.
static void
test_split_flux_sum(void)
{
  double vt = 0.9;
  for (int p = 0; p < NUM_PAIRS; ++p) {
    for (int side = 0; side < 2; ++side) {
      double q[4], f[4], fp[4], fm[4];
      cons_from_prim(prim_pairs[p][side], q);
      gkyl_iso_euler_frame_flux(vt, q, f);
      gkyl_iso_euler_frame_split_flux(vt, 1.0, q, fp);
      gkyl_iso_euler_frame_split_flux(vt, -1.0, q, fm);
      double scale = max_abs(4, f);
      for (int m = 0; m < 4; ++m) {
        TEST_CHECK(fabs(fp[m] + fm[m] - f[m]) <= 1e-14 * scale);
        TEST_MSG(
          "pair %d, side %d, component %d: %.17g against %.17g", p, side, m, fp[m] + fm[m], f[m]
        );
      }
    }
  }
}

// A gas at rest with a tangential drift: mass flux rho vt/sqrt(2 pi), normal momentum flux
// rho vt^2/2.
static void
test_split_flux_rest(void)
{
  double vt = 0.6, rho = 1.3, ut1 = 0.4, ut2 = -0.2;
  double v[4] = {rho, 0.0, ut1, ut2}, q[4], f[4];
  cons_from_prim(v, q);
  double mass_flux = rho * vt / sqrt(2.0 * M_PI);
  for (int sgn = -1; sgn <= 1; sgn += 2) {
    gkyl_iso_euler_frame_split_flux(vt, sgn, q, f);
    TEST_CHECK(gkyl_compare(f[0], sgn * mass_flux, 1e-14));
    TEST_CHECK(gkyl_compare(f[1], 0.5 * rho * vt * vt, 1e-14));
    TEST_CHECK(gkyl_compare(f[2], ut1 * sgn * mass_flux, 1e-14));
    TEST_CHECK(gkyl_compare(f[3], ut2 * sgn * mass_flux, 1e-14));
  }
}

// A flow along the normal at ten thermal speeds: the half along the normal is F(q) and the half
// against it vanishes.
static void
test_split_flux_supersonic(void)
{
  double vt = 0.6, un = 10.0 * sqrt(2.0) * vt;
  double v[4] = {0.8, un, 0.3, 0.1}, q[4], f[4], fe[4];
  cons_from_prim(v, q);
  gkyl_iso_euler_frame_split_flux(vt, 1.0, q, f);
  gkyl_iso_euler_frame_flux(vt, q, fe);
  for (int m = 0; m < 4; ++m) {
    TEST_CHECK(gkyl_compare(f[m], fe[m], 1e-12));
  }
  gkyl_iso_euler_frame_split_flux(vt, -1.0, q, f);
  for (int m = 0; m < 4; ++m) {
    TEST_CHECK(fabs(f[m]) < 1e-40);
  }
}

// The flux through a face on an edge of a domain. An open edge: the flux of the Riemann solver
// between the state and the exterior state, in the order of the side of the edge. A reflecting wall:
// no flux of mass, of tangential momentum, and the pressure for a gas at rest. An absorbing
// wall: the flux of the particles that move toward the wall, with the speed |u_n| + c.
static void
test_edge_flux(void)
{
  double vt = 0.8, lenr = 0.7;
  for (int r = 0; r < NUM_RP_TYPES; ++r) {
    for (int p = 0; p < NUM_PAIRS; ++p) {
      for (int side = 0; side < 2; ++side) {
        for (int edge = -1; edge <= 1; edge += 2) {
          double q[4], q_ext[4], flux[4], ref[4];
          cons_from_prim(prim_pairs[p][side], q);
          cons_from_prim(prim_pairs[p][1 - side], q_ext);

          double s = gkyl_iso_euler_frame_edge_numerical_flux(
            gkyl_iso_euler_frame_waves_func(rp_types[r]),
            gkyl_iso_euler_frame_num_waves(rp_types[r]), vt, lenr, edge, GKYL_FLUID_EDGE_OPEN, q,
            q_ext, flux
          );
          double s_ref = gkyl_iso_euler_frame_numerical_flux(
            gkyl_iso_euler_frame_waves_func(rp_types[r]),
            gkyl_iso_euler_frame_num_waves(rp_types[r]), vt, lenr, edge < 0 ? q_ext : q,
            edge < 0 ? q : q_ext, ref
          );
          TEST_CHECK(s == s_ref);
          for (int m = 0; m < 4; ++m) {
            TEST_CHECK(flux[m] == ref[m]);
          }

          // The exterior state of a wall is not used.
          for (int m = 0; m < 4; ++m) {
            q_ext[m] = NAN;
          }
          s = gkyl_iso_euler_frame_edge_numerical_flux(
            gkyl_iso_euler_frame_waves_func(rp_types[r]),
            gkyl_iso_euler_frame_num_waves(rp_types[r]), vt, lenr, edge, GKYL_FLUID_EDGE_REFLECT, q,
            q_ext, flux
          );
          TEST_CHECK(s > 0.0);
          for (int m = 0; m < 4; ++m) {
            TEST_CHECK(m == 1 || fabs(flux[m]) <= 1e-13 * s * max_abs(4, q));
            TEST_MSG("rp %d, pair %d, edge %d: component %d of the wall %g", r, p, edge, m, flux[m]);
          }
          double q_rest[4];
          double prim[4] = {prim_pairs[p][side][0], 0.0, 0.3, -0.2};
          cons_from_prim(prim, q_rest);
          gkyl_iso_euler_frame_edge_numerical_flux(
            gkyl_iso_euler_frame_waves_func(rp_types[r]),
            gkyl_iso_euler_frame_num_waves(rp_types[r]), vt, lenr, edge, GKYL_FLUID_EDGE_REFLECT,
            q_rest, q_ext, flux
          );
          TEST_CHECK(gkyl_compare(flux[1], lenr * vt * vt * q[0], 1e-13));

          s = gkyl_iso_euler_frame_edge_numerical_flux(
            gkyl_iso_euler_frame_waves_func(rp_types[r]),
            gkyl_iso_euler_frame_num_waves(rp_types[r]), vt, lenr, edge, GKYL_FLUID_EDGE_ABSORB, q,
            q_ext, flux
          );
          gkyl_iso_euler_frame_split_flux(vt, edge, q, ref);
          TEST_CHECK(edge * flux[0] > 0.0);
          TEST_CHECK(gkyl_compare(s, lenr * (fabs(q[1] / q[0]) + vt), 1e-14));
          for (int m = 0; m < 4; ++m) {
            TEST_CHECK(gkyl_compare(flux[m], lenr * ref[m], 1e-15));
          }
        }
      }
    }
  }
}

// Primitive states [rho, u_n, u_1, u_2] of the tests of the eigensystem: at rest, subsonic and
// oblique, sonic along the normal (at vt = 0.8), supersonic along and against the normal, an
// oblique fast flow, a fast flow across the normal, and a dilute fast gas.
static const double eig_prims[][4] = {{1.0, 0.0, 0.0, 0.0},     {1.3, 0.3, -0.2, 0.1},
                                      {1.0, 0.8, 0.4, -0.3},    {0.5, 2.5, 0.3, 0.5},
                                      {1.5, -3.0, -0.6, 0.2},   {2.0, 20.0, -15.0, 12.0},
                                      {0.8, 1.0e-3, 9.0, -4.0}, {1.0e-6, 300.0, -200.0, 500.0}};
#define NUM_EIG_PRIMS ((int)(sizeof(eig_prims) / sizeof(eig_prims[0])))

static const double eig_vts[] = {0.8, 1.3, 0.05};
#define NUM_EIG_VTS ((int)(sizeof(eig_vts) / sizeof(eig_vts[0])))

// Uniform deviate in [0, 1) from a 64-bit linear congruential generator.
static double
rnd(uint64_t *state)
{
  *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
  return (*state >> 11) * 0x1.0p-53;
}

// Units of the components of a jump at an eigensystem, [1, c, c, c] per unit of density with
// c = |u| + vt, and of its amplitudes, [1, 1, c, c]. Returns c/vt, the conditioning of the
// eigenvectors in these units: a sound amplitude is a difference of terms c/vt times the unit of
// density.
static double
eig_units(const struct gkyl_iso_euler_frame_eig *eig, double *q_unit, double *amp_unit)
{
  double c = sqrt(eig->u * eig->u + eig->v * eig->v + eig->w * eig->w) + eig->vt;
  q_unit[0] = 1.0;
  q_unit[1] = q_unit[2] = q_unit[3] = c;
  amp_unit[0] = amp_unit[1] = 1.0;
  amp_unit[2] = amp_unit[3] = c;
  return c * eig->rvt;
}

// gkyl_iso_euler_frame_char_recomp inverts gkyl_iso_euler_frame_char_amp, and the reverse, for the
// unit jumps and random jumps (unit amplitudes and random amplitudes) in the units of each state:
// to round-off times the conditioning c/vt of the eigenvectors.
static void
test_eig_roundtrip(void)
{
  uint64_t st = 31;
  for (int t = 0; t < NUM_EIG_VTS; ++t) {
    double vt = eig_vts[t];
    for (int p = 0; p < NUM_EIG_PRIMS; ++p) {
      double q[4], q_unit[4], amp_unit[4];
      cons_from_prim(eig_prims[p], q);
      struct gkyl_iso_euler_frame_eig eig;
      gkyl_iso_euler_frame_eig_state(vt, q, &eig);
      double cond = eig_units(&eig, q_unit, amp_unit);
      double worst_dq = 0.0, worst_amp = 0.0;
      for (int n = 0; n < 24; ++n) {
        double dq[4], amp[4], dq_back[4], amp_back[4];
        for (int i = 0; i < 4; ++i) {
          double coeff = n < 4 ? (i == n ? 1.0 : 0.0) : 2.0 * rnd(&st) - 1.0;
          dq[i] = coeff * q_unit[i];
        }
        gkyl_iso_euler_frame_char_amp(&eig, dq, amp);
        gkyl_iso_euler_frame_char_recomp(&eig, amp, dq_back);
        for (int i = 0; i < 4; ++i) {
          worst_dq = fmax(worst_dq, fabs(dq_back[i] - dq[i]) / q_unit[i]);
        }

        for (int i = 0; i < 4; ++i) {
          double coeff = n < 4 ? (i == n ? 1.0 : 0.0) : 2.0 * rnd(&st) - 1.0;
          amp[i] = coeff * amp_unit[i];
        }
        gkyl_iso_euler_frame_char_recomp(&eig, amp, dq);
        gkyl_iso_euler_frame_char_amp(&eig, dq, amp_back);
        for (int i = 0; i < 4; ++i) {
          worst_amp = fmax(worst_amp, fabs(amp_back[i] - amp[i]) / amp_unit[i]);
        }
      }
      TEST_CHECK(worst_dq <= 4.0 * DBL_EPSILON * cond && worst_amp <= 4.0 * DBL_EPSILON * cond);
      TEST_MSG(
        "vt %g, state %d: recomp(amp(dq)) - dq %.2e, amp(recomp(amp)) - amp %.2e (%.2f and %.2f "
        "of eps c/vt, c/vt = %.3g)",
        vt, p, worst_dq, worst_amp, worst_dq / (DBL_EPSILON * cond),
        worst_amp / (DBL_EPSILON * cond), cond
      );
    }
  }
}

// The jump of each unit amplitude is an eigenvector of the Jacobian of the flux, with the speed of
// gkyl_iso_euler_frame_char_speeds: the fourth-order centred difference of the flux along it, with
// steps of 1e-3 of the density in the units of the state, is the speed times the jump.
static void
test_eig_eigenvectors(void)
{
  for (int t = 0; t < NUM_EIG_VTS; ++t) {
    double vt = eig_vts[t];
    for (int p = 0; p < NUM_EIG_PRIMS; ++p) {
      double q[4], q_unit[4], amp_unit[4], s[4];
      cons_from_prim(eig_prims[p], q);
      struct gkyl_iso_euler_frame_eig eig;
      gkyl_iso_euler_frame_eig_state(vt, q, &eig);
      eig_units(&eig, q_unit, amp_unit);
      gkyl_iso_euler_frame_char_speeds(&eig, s);
      for (int k = 0; k < 4; ++k) {
        double amp[4] = {0.0}, r[4], jac_r[4] = {0.0};
        amp[k] = q[0] * amp_unit[k];
        gkyl_iso_euler_frame_char_recomp(&eig, amp, r);
        const double step = 1.0e-3, weights[2] = {8.0, -1.0};
        for (int o = 0; o < 2; ++o) {
          double q_plus[4], q_minus[4], f_plus[4], f_minus[4];
          for (int i = 0; i < 4; ++i) {
            q_plus[i] = q[i] + (o + 1) * step * r[i];
            q_minus[i] = q[i] - (o + 1) * step * r[i];
          }
          gkyl_iso_euler_frame_flux(vt, q_plus, f_plus);
          gkyl_iso_euler_frame_flux(vt, q_minus, f_minus);
          for (int i = 0; i < 4; ++i) {
            jac_r[i] += weights[o] * (f_plus[i] - f_minus[i]) / (12.0 * step);
          }
        }
        double worst = 0.0;
        for (int i = 0; i < 4; ++i) {
          worst = fmax(worst, fabs(jac_r[i] - s[k] * r[i]) / (q[0] * q_unit[1] * q_unit[i]));
        }
        TEST_CHECK(worst <= 1.0e-10);
        TEST_MSG(
          "vt %g, state %d, wave %d: |J r - s r| %.2e in the units of the flux", vt, p, k, worst
        );
      }
    }
  }
}

// The mirror image along the normal of a state and of a jump (the normal momentum and its jump
// change sign) exchanges the two sound waves: their speeds change sign and their amplitudes are
// exchanged, to the last bit. The speed of the shear waves changes sign, and their amplitudes (the
// two tangential momenta, which the mirror leaves as they are) do not change, to the last bit.
static void
test_eig_mirror(void)
{
  uint64_t st = 37;
  for (int t = 0; t < NUM_EIG_VTS; ++t) {
    double vt = eig_vts[t];
    for (int p = 0; p < NUM_EIG_PRIMS; ++p) {
      double q[4], q_unit[4], amp_unit[4], s[4], s_mirror[4];
      cons_from_prim(eig_prims[p], q);
      const double q_mirror[4] = {q[0], -q[1], q[2], q[3]};
      struct gkyl_iso_euler_frame_eig eig, eig_mirror;
      gkyl_iso_euler_frame_eig_state(vt, q, &eig);
      gkyl_iso_euler_frame_eig_state(vt, q_mirror, &eig_mirror);
      eig_units(&eig, q_unit, amp_unit);
      gkyl_iso_euler_frame_char_speeds(&eig, s);
      gkyl_iso_euler_frame_char_speeds(&eig_mirror, s_mirror);
      TEST_CHECK(s_mirror[0] == -s[1] && s_mirror[1] == -s[0]);
      TEST_CHECK(s_mirror[2] == -s[2] && s_mirror[3] == -s[3]);
      for (int n = 0; n < 24; ++n) {
        double dq[4], dq_mirror[4], amp[4], amp_mirror[4];
        for (int i = 0; i < 4; ++i) {
          double coeff = n < 4 ? (i == n ? 1.0 : 0.0) : 2.0 * rnd(&st) - 1.0;
          dq[i] = coeff * q_unit[i];
          dq_mirror[i] = i == 1 ? -dq[i] : dq[i];
        }
        gkyl_iso_euler_frame_char_amp(&eig, dq, amp);
        gkyl_iso_euler_frame_char_amp(&eig_mirror, dq_mirror, amp_mirror);
        TEST_CHECK(amp_mirror[0] == amp[1] && amp_mirror[1] == amp[0]);
        TEST_MSG(
          "vt %g, state %d, jump %d: sound amplitudes %.17g %.17g, of the mirror image %.17g %.17g",
          vt, p, n, amp[0], amp[1], amp_mirror[0], amp_mirror[1]
        );
        TEST_CHECK(amp_mirror[2] == amp[2] && amp_mirror[3] == amp[3]);
        TEST_MSG(
          "vt %g, state %d, jump %d: shear amplitudes %.17g %.17g, of the mirror image %.17g %.17g",
          vt, p, n, amp[2], amp[3], amp_mirror[2], amp_mirror[3]
        );
      }
    }
  }
}

// The Roe waves between every pair of the states of the eigensystem tests are the jumps of the
// amplitudes of each speed at the eigensystem of the Roe-averaged velocity (sqrt(rho) weights),
// in the units of that eigensystem times the size of the jump in them, to round-off times the
// conditioning c/vt of the eigenvectors.
static void
test_roe_eig(void)
{
  for (int t = 0; t < NUM_EIG_VTS; ++t) {
    double vt = eig_vts[t], worst_wave = 0.0, worst_speed = 0.0;
    for (int pl = 0; pl < NUM_EIG_PRIMS; ++pl) {
      for (int pr = 0; pr < NUM_EIG_PRIMS; ++pr) {
        double ql[4], qr[4], delta[4], waves[12], s[3];
        cons_from_prim(eig_prims[pl], ql);
        cons_from_prim(eig_prims[pr], qr);
        for (int i = 0; i < 4; ++i) {
          delta[i] = qr[i] - ql[i];
        }
        gkyl_iso_euler_frame_roe_waves(vt, delta, ql, qr, waves, s);

        // A state of unit density with the Roe-averaged velocity.
        double wl = sqrt(ql[0]), wr = sqrt(qr[0]), q_roe[4] = {1.0};
        for (int i = 1; i < 4; ++i) {
          q_roe[i] = (wl * eig_prims[pl][i] + wr * eig_prims[pr][i]) / (wl + wr);
        }
        struct gkyl_iso_euler_frame_eig eig;
        double amp[4], s_char[4], q_unit[4], amp_unit[4];
        gkyl_iso_euler_frame_eig_state(vt, q_roe, &eig);
        gkyl_iso_euler_frame_char_amp(&eig, delta, amp);
        gkyl_iso_euler_frame_char_speeds(&eig, s_char);
        const double amp_waves[3][4] = {
          {amp[0], 0.0, 0.0, 0.0}, {0.0, 0.0, amp[2], amp[3]}, {0.0, amp[1], 0.0, 0.0}
        };
        double cond = eig_units(&eig, q_unit, amp_unit), jump_size = 0.0;
        for (int i = 0; i < 4; ++i) {
          jump_size = fmax(jump_size, fabs(delta[i]) / q_unit[i]);
        }
        const int char_of_wave[3] = {0, 2, 1};
        for (int w = 0; w < 3; ++w) {
          double wave_ref[4];
          gkyl_iso_euler_frame_char_recomp(&eig, amp_waves[w], wave_ref);
          worst_speed =
            fmax(worst_speed, fabs(s[w] - s_char[char_of_wave[w]]) / (q_unit[1] * cond));
          for (int i = 0; i < 4; ++i) {
            double scale = fmax(jump_size * q_unit[i], DBL_MIN) * cond;
            worst_wave = fmax(worst_wave, fabs(waves[4 * w + i] - wave_ref[i]) / scale);
          }
        }
      }
    }
    TEST_CHECK(worst_wave <= 8.0 * DBL_EPSILON && worst_speed <= 8.0 * DBL_EPSILON);
    TEST_MSG(
      "vt %g: waves %.2f, speeds %.2f of eps c/vt in the units of the jump", vt,
      worst_wave / DBL_EPSILON, worst_speed / DBL_EPSILON
    );
  }
}

TEST_LIST = {
  {"consistency", test_consistency},
  {"conservation", test_conservation},
  {"upwind", test_upwind},
  {"rotation", test_rotation},
  {"wv_iso_euler", test_wv_iso_euler},
  {"split_flux_sum", test_split_flux_sum},
  {"split_flux_rest", test_split_flux_rest},
  {"split_flux_supersonic", test_split_flux_supersonic},
  {"edge_flux", test_edge_flux},
  {"eig_roundtrip", test_eig_roundtrip},
  {"eig_eigenvectors", test_eig_eigenvectors},
  {"eig_mirror", test_eig_mirror},
  {"roe_eig", test_roe_eig},
  {NULL, NULL}
};

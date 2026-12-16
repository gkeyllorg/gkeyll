#include <acutest.h>
#include <math.h>

#include <gkyl_euler_frame.h>
#include <gkyl_util.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_euler.h>

static const enum gkyl_wv_euler_rp rp_types[] = {
  WV_EULER_RP_ROE, WV_EULER_RP_HLLC, WV_EULER_RP_LAX, WV_EULER_RP_HLL
};
#define NUM_RP_TYPES ((int)(sizeof(rp_types) / sizeof(rp_types[0])))

// Primitive states [rho, u_n, u_1, u_2, p]: subsonic, sonic, supersonic, a strong rarefaction and
// a strong shock pair.
static const double prim_pairs[][2][5] = {
  {{1.0, 0.3, -0.2, 0.1, 1.0}, {0.125, -0.1, 0.25, 0.0, 0.1}},
  {{1.0, 1.1, 0.4, -0.3, 0.8}, {0.9, 1.3, -0.1, 0.2, 0.7}},
  {{0.5, -2.0, 0.0, 0.5, 0.2}, {1.5, 1.5, 0.3, 0.0, 0.4}},
  {{5.99924, 19.5975, -0.3, 0.1, 460.894}, {5.99242, -6.19633, 0.2, 0.0, 46.095}}
};
#define NUM_PAIRS ((int)(sizeof(prim_pairs) / sizeof(prim_pairs[0])))

static void
cons_from_prim(double gas_gamma, const double *v, double *q)
{
  q[0] = v[0];
  q[1] = v[0] * v[1];
  q[2] = v[0] * v[2];
  q[3] = v[0] * v[3];
  q[4] = v[4] / (gas_gamma - 1) + 0.5 * v[0] * (v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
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
  double gas_gamma = 1.4, lenr = 0.7;
  for (int r = 0; r < NUM_RP_TYPES; ++r) {
    for (int p = 0; p < NUM_PAIRS; ++p) {
      for (int side = 0; side < 2; ++side) {
        double q[5], f[5], fhat[5];
        cons_from_prim(gas_gamma, prim_pairs[p][side], q);
        gkyl_euler_frame_flux(gas_gamma, q, f);
        gkyl_euler_frame_numerical_flux(rp_types[r], gas_gamma, lenr, q, q, fhat);
        double scale = max_abs(5, f);
        for (int m = 0; m < 5; ++m) {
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

// The fluctuations of every solver add up to the jump of the flux, and the waves to the jump of
// the state.
static void
test_conservation(void)
{
  double gas_gamma = 5.0 / 3.0;
  for (int r = 0; r < NUM_RP_TYPES; ++r) {
    for (int p = 0; p < NUM_PAIRS; ++p) {
      double ql[5], qr[5], fl[5], fr[5], delta[5], waves[15], s[3], amdq[5], apdq[5];
      cons_from_prim(gas_gamma, prim_pairs[p][0], ql);
      cons_from_prim(gas_gamma, prim_pairs[p][1], qr);
      gkyl_euler_frame_flux(gas_gamma, ql, fl);
      gkyl_euler_frame_flux(gas_gamma, qr, fr);
      for (int m = 0; m < 5; ++m) {
        delta[m] = qr[m] - ql[m];
      }
      int num_waves = gkyl_euler_frame_num_waves(rp_types[r]);
      gkyl_euler_frame_waves(rp_types[r], gas_gamma, delta, ql, qr, waves, s);
      gkyl_euler_frame_qfluct(num_waves, waves, s, amdq, apdq);

      double fscale = fmax(max_abs(5, fl), max_abs(5, fr));
      double qscale = fmax(max_abs(5, ql), max_abs(5, qr));
      for (int m = 0; m < 5; ++m) {
        double wsum = 0.0;
        for (int w = 0; w < num_waves; ++w) {
          wsum += waves[5 * w + m];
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

// When both states move faster than sound along the normal, the upwind solvers (all but Lax)
// return lenr F(q_l) (to round-off), and the largest speed they return bounds every wave speed.
static void
test_upwind(void)
{
  double gas_gamma = 1.4, lenr = 1.3;
  double vl[5] = {1.0, 3.0, 0.2, -0.4, 1.0}, vr[5] = {0.7, 2.6, -0.1, 0.3, 0.6};
  double ql[5], qr[5], fl[5], fhat[5];
  cons_from_prim(gas_gamma, vl, ql);
  cons_from_prim(gas_gamma, vr, qr);
  gkyl_euler_frame_flux(gas_gamma, ql, fl);
  for (int r = 0; r < NUM_RP_TYPES; ++r) {
    if (rp_types[r] == WV_EULER_RP_LAX) {
      continue;
    }
    double smax = gkyl_euler_frame_numerical_flux(rp_types[r], gas_gamma, lenr, ql, qr, fhat);
    for (int m = 0; m < 5; ++m) {
      TEST_CHECK(fabs(fhat[m] - lenr * fl[m]) <= 1e-15 * lenr * max_abs(5, fl));
    }
    double delta[5], waves[15], s[3];
    for (int m = 0; m < 5; ++m) {
      delta[m] = qr[m] - ql[m];
    }
    gkyl_euler_frame_waves(rp_types[r], gas_gamma, delta, ql, qr, waves, s);
    for (int w = 0; w < gkyl_euler_frame_num_waves(rp_types[r]); ++w) {
      TEST_CHECK(s[w] > 0.0);
      TEST_CHECK(lenr * fabs(s[w]) <= smax);
    }
  }
}

// The rotations to and from an orthonormal frame are inverse, and the pressure does not depend on
// the frame.
static void
test_rotation(void)
{
  double gas_gamma = 1.4;
  double a = 0.37, b = -1.1;
  double norm[3] = {cos(a) * cos(b), sin(a) * cos(b), sin(b)};
  double tau1[3] = {-sin(a), cos(a), 0.0};
  double tau2[3] = {
    norm[1] * tau1[2] - norm[2] * tau1[1], norm[2] * tau1[0] - norm[0] * tau1[2],
    norm[0] * tau1[1] - norm[1] * tau1[0]
  };
  for (int p = 0; p < NUM_PAIRS; ++p) {
    double q[5], qloc[5], qback[5];
    cons_from_prim(gas_gamma, prim_pairs[p][0], q);
    gkyl_euler_frame_rot_to_local(tau1, tau2, norm, q, qloc);
    gkyl_euler_frame_rot_to_global(tau1, tau2, norm, qloc, qback);
    double scale = max_abs(5, q);
    for (int m = 0; m < 5; ++m) {
      TEST_CHECK(fabs(qback[m] - q[m]) <= 1e-15 * scale);
    }
    double pr = gkyl_euler_frame_pressure(gas_gamma, q);
    TEST_CHECK(
      fabs(gkyl_euler_frame_pressure(gas_gamma, qloc) - pr) <=
      1e-14 * gkyl_euler_frame_pressure(gas_gamma, q)
    );
  }
}

// The finite-volume wave equation object computes the waves, speeds and fluctuations of the same
// solvers (to round-off: fast-math may contract the two compiled copies differently).
static void
test_wv_euler(void)
{
  double gas_gamma = 1.4;
  for (int r = 0; r < NUM_RP_TYPES; ++r) {
    struct gkyl_wv_eqn *eqn = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
      .gas_gamma = gas_gamma,
      .rp_type = rp_types[r],
    });
    int num_waves = gkyl_euler_frame_num_waves(rp_types[r]);
    TEST_CHECK(eqn->num_waves == num_waves);
    for (int p = 0; p < NUM_PAIRS; ++p) {
      double ql[5], qr[5], delta[5];
      cons_from_prim(gas_gamma, prim_pairs[p][0], ql);
      cons_from_prim(gas_gamma, prim_pairs[p][1], qr);
      for (int m = 0; m < 5; ++m) {
        delta[m] = qr[m] - ql[m];
      }
      double waves[15] = {0.0}, s[3] = {0.0}, amdq[5], apdq[5];
      double waves_wv[15] = {0.0}, s_wv[3] = {0.0}, amdq_wv[5], apdq_wv[5];
      double smax = gkyl_euler_frame_waves(rp_types[r], gas_gamma, delta, ql, qr, waves, s);
      gkyl_euler_frame_qfluct(num_waves, waves, s, amdq, apdq);
      double smax_wv =
        gkyl_wv_eqn_waves(eqn, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, waves_wv, s_wv);
      gkyl_wv_eqn_qfluct(
        eqn, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, waves_wv, s_wv, amdq_wv, apdq_wv
      );
      double qscale = fmax(max_abs(5, ql), max_abs(5, qr));
      double fscale = qscale * smax;
      TEST_CHECK(fabs(smax - smax_wv) <= 1e-15 * smax);
      for (int w = 0; w < num_waves; ++w) {
        TEST_CHECK(fabs(s[w] - s_wv[w]) <= 1e-15 * smax);
        for (int m = 0; m < 5; ++m) {
          TEST_CHECK(fabs(waves[5 * w + m] - waves_wv[5 * w + m]) <= 1e-14 * qscale);
        }
      }
      for (int m = 0; m < 5; ++m) {
        TEST_CHECK(fabs(amdq[m] - amdq_wv[m]) <= 1e-14 * fscale);
        TEST_CHECK(fabs(apdq[m] - apdq_wv[m]) <= 1e-14 * fscale);
      }
    }
    gkyl_wv_eqn_release(eqn);
  }
}

// The two halves of the kinetic flux splitting add up to the flux, at every flow speed and
// adiabatic index.
static void
test_split_flux_sum(void)
{
  double gammas[3] = {5.0 / 3.0, 1.4, 3.0};
  for (int g = 0; g < 3; ++g) {
    for (int p = 0; p < NUM_PAIRS; ++p) {
      for (int side = 0; side < 2; ++side) {
        double q[5], f[5], fp[5], fm[5];
        cons_from_prim(gammas[g], prim_pairs[p][side], q);
        gkyl_euler_frame_flux(gammas[g], q, f);
        gkyl_euler_frame_split_flux(gammas[g], 1.0, q, fp);
        gkyl_euler_frame_split_flux(gammas[g], -1.0, q, fm);
        double scale = max_abs(5, f);
        for (int m = 0; m < 5; ++m) {
          TEST_CHECK(fabs(fp[m] + fm[m] - f[m]) <= 1e-14 * scale);
          TEST_MSG(
            "gamma %g, pair %d, side %d, component %d: %.17g against %.17g", gammas[g], p, side, m,
            fp[m] + fm[m], f[m]
          );
        }
      }
    }
  }
}

// A gas at rest with a tangential drift: mass flux rho vt/sqrt(2 pi), normal momentum flux p/2,
// energy flux (2 T + m ut^2/2) per particle (gas_gamma = 5/3).
static void
test_split_flux_rest(void)
{
  double gas_gamma = 5.0 / 3.0, rho = 1.3, p = 0.7, ut1 = 0.4, ut2 = -0.2;
  double v[5] = {rho, 0.0, ut1, ut2, p}, q[5], f[5];
  cons_from_prim(gas_gamma, v, q);
  double vt = sqrt(p / rho), mass_flux = rho * vt / sqrt(2.0 * M_PI);
  double energy_per_mass = 2.0 * vt * vt + 0.5 * (ut1 * ut1 + ut2 * ut2);
  for (int sgn = -1; sgn <= 1; sgn += 2) {
    gkyl_euler_frame_split_flux(gas_gamma, sgn, q, f);
    TEST_CHECK(gkyl_compare(f[0], sgn * mass_flux, 1e-14));
    TEST_CHECK(gkyl_compare(f[1], 0.5 * p, 1e-14));
    TEST_CHECK(gkyl_compare(f[2], ut1 * sgn * mass_flux, 1e-14));
    TEST_CHECK(gkyl_compare(f[3], ut2 * sgn * mass_flux, 1e-14));
    TEST_CHECK(gkyl_compare(f[4], sgn * mass_flux * energy_per_mass, 1e-14));
  }
}

// A flow along the normal at ten thermal speeds: the half along the normal is F(q) and the half
// against it vanishes, for gas_gamma = 5/3, 1.4 and 3; the reversed flow gives the mirror image.
static void
test_split_flux_supersonic(void)
{
  double gammas[3] = {5.0 / 3.0, 1.4, 3.0};
  for (int g = 0; g < 3; ++g) {
    double gas_gamma = gammas[g], rho = 0.8, p = 0.5;
    double vt = sqrt(p / rho), un = 10.0 * sqrt(2.0) * vt;
    double v[5] = {rho, un, 0.3, 0.1, p}, q[5], f[5], fe[5];
    cons_from_prim(gas_gamma, v, q);
    gkyl_euler_frame_split_flux(gas_gamma, 1.0, q, f);
    gkyl_euler_frame_flux(gas_gamma, q, fe);
    for (int m = 0; m < 5; ++m) {
      TEST_CHECK(gkyl_compare(f[m], fe[m], 1e-12));
    }
    double vm[5] = {rho, -un, 0.3, 0.1, p}, qm[5], fm[5];
    cons_from_prim(gas_gamma, vm, qm);
    gkyl_euler_frame_split_flux(gas_gamma, -1.0, qm, fm);
    TEST_CHECK(gkyl_compare(fm[0], -f[0], 1e-12));
    TEST_CHECK(gkyl_compare(fm[1], f[1], 1e-12));
    TEST_CHECK(gkyl_compare(fm[2], -f[2], 1e-12));
    TEST_CHECK(gkyl_compare(fm[4], -f[4], 1e-12));
    gkyl_euler_frame_split_flux(gas_gamma, 1.0, qm, f);
    for (int m = 0; m < 5; ++m) {
      TEST_CHECK(fabs(f[m]) < 1e-40);
    }
  }
}

// The mass flux of the particles that move along the normal is non-negative and grows with the
// flow along the normal, and so does their energy flux.
static void
test_split_flux_monotone(void)
{
  double gas_gamma = 5.0 / 3.0, prev = -1.0;
  for (int i = -60; i <= 60; ++i) {
    double v[5] = {1.0, 0.1 * i, 0.0, 0.0, 1.0}, q[5], f[5];
    cons_from_prim(gas_gamma, v, q);
    gkyl_euler_frame_split_flux(gas_gamma, 1.0, q, f);
    TEST_CHECK(f[0] >= 0.0);
    TEST_CHECK(f[0] >= prev);
    TEST_CHECK(f[4] >= 0.0);
    prev = f[0];
  }
}

// The largest characteristic speed along the normal is |u_n| + c, and it is the speed of the Lax
// flux of two states (the larger of theirs).
static void
test_max_abs_speed(void)
{
  double gas_gamma = 1.4;
  for (int k = 0; k < NUM_PAIRS; ++k) {
    double ql[5], qr[5];
    cons_from_prim(gas_gamma, prim_pairs[k][0], ql);
    cons_from_prim(gas_gamma, prim_pairs[k][1], qr);
    const double *v = prim_pairs[k][0];
    double expect = fabs(v[1]) + sqrt(gas_gamma * v[4] / v[0]);
    TEST_CHECK(gkyl_compare(gkyl_euler_frame_max_abs_speed(gas_gamma, ql), expect, 1e-14));

    double delta[5], waves[15], s[3];
    for (int i = 0; i < 5; ++i) {
      delta[i] = qr[i] - ql[i];
    }
    double smax = gkyl_euler_frame_waves(WV_EULER_RP_LAX, gas_gamma, delta, ql, qr, waves, s);
    TEST_CHECK(
      smax ==
      fmax(
        gkyl_euler_frame_max_abs_speed(gas_gamma, ql), gkyl_euler_frame_max_abs_speed(gas_gamma, qr)
      )
    );
  }
}

// The flux through a face on an edge of a domain. An open edge: the flux of the Riemann solver
// between the state and the exterior state, in the order of the side of the edge. A reflecting wall:
// no flux of mass, of tangential momentum and of energy, and the pressure for a gas at rest. An absorbing
// wall: the flux of the particles that move toward the wall, with the speed |u_n| + c.
static void
test_edge_flux(void)
{
  double gas_gamma = 1.4, lenr = 0.7;
  for (int r = 0; r < NUM_RP_TYPES; ++r) {
    for (int p = 0; p < NUM_PAIRS; ++p) {
      for (int side = 0; side < 2; ++side) {
        for (int edge = -1; edge <= 1; edge += 2) {
          double q[5], q_ext[5], flux[5], ref[5];
          cons_from_prim(gas_gamma, prim_pairs[p][side], q);
          cons_from_prim(gas_gamma, prim_pairs[p][1 - side], q_ext);

          double s = gkyl_euler_frame_edge_numerical_flux(
            rp_types[r], gas_gamma, lenr, edge, GKYL_FLUID_EDGE_OPEN, q, q_ext, flux
          );
          double s_ref = gkyl_euler_frame_numerical_flux(
            rp_types[r], gas_gamma, lenr, edge < 0 ? q_ext : q, edge < 0 ? q : q_ext, ref
          );
          TEST_CHECK(s == s_ref);
          for (int m = 0; m < 5; ++m) {
            TEST_CHECK(flux[m] == ref[m]);
          }

          // The exterior state of a wall is not used.
          for (int m = 0; m < 5; ++m) {
            q_ext[m] = NAN;
          }
          s = gkyl_euler_frame_edge_numerical_flux(
            rp_types[r], gas_gamma, lenr, edge, GKYL_FLUID_EDGE_REFLECT, q, q_ext, flux
          );
          TEST_CHECK(s > 0.0);
          for (int m = 0; m < 5; ++m) {
            TEST_CHECK(m == 1 || fabs(flux[m]) <= 1e-13 * s * max_abs(5, q));
            TEST_MSG("rp %d, pair %d, edge %d: component %d of the wall %g", r, p, edge, m, flux[m]);
          }
          double q_rest[5];
          double prim[5] = {prim_pairs[p][side][0], 0.0, 0.3, -0.2, prim_pairs[p][side][4]};
          cons_from_prim(gas_gamma, prim, q_rest);
          gkyl_euler_frame_edge_numerical_flux(
            rp_types[r], gas_gamma, lenr, edge, GKYL_FLUID_EDGE_REFLECT, q_rest, q_ext, flux
          );
          TEST_CHECK(gkyl_compare(flux[1], lenr * prim_pairs[p][side][4], 1e-13));

          s = gkyl_euler_frame_edge_numerical_flux(
            rp_types[r], gas_gamma, lenr, edge, GKYL_FLUID_EDGE_ABSORB, q, q_ext, flux
          );
          gkyl_euler_frame_split_flux(gas_gamma, edge, q, ref);
          TEST_CHECK(edge * flux[0] > 0.0);
          TEST_CHECK(gkyl_compare(
            s, lenr * (fabs(q[1] / q[0]) + sqrt(gas_gamma * prim_pairs[p][side][4] / q[0])), 1e-14
          ));
          for (int m = 0; m < 5; ++m) {
            TEST_CHECK(gkyl_compare(flux[m], lenr * ref[m], 1e-15));
          }
        }
      }
    }
  }
}

TEST_LIST = {
  {"consistency", test_consistency},
  {"conservation", test_conservation},
  {"upwind", test_upwind},
  {"rotation", test_rotation},
  {"wv_euler", test_wv_euler},
  {"split_flux_sum", test_split_flux_sum},
  {"split_flux_rest", test_split_flux_rest},
  {"split_flux_supersonic", test_split_flux_supersonic},
  {"split_flux_monotone", test_split_flux_monotone},
  {"max_abs_speed", test_max_abs_speed},
  {"edge_flux", test_edge_flux},
  {NULL, NULL}
};

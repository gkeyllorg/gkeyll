// Tests of the locally implicit fluid-Maxwell source update with special relativistic species
// (gkyl_dg_calc_fluid_em_coupling with sr_eqn; fluid_em_coupling_sr_node_solve; the ideal gas, RC
// and the Synge gas in one, two and three velocity dimensions; one to three species, relativistic
// or mixed with Newtonian ones):
//   * the species energy and eps0 |E|^2/2 exchange to round-off of the total energy, and the new
//     state lies on the isentrope of the old one, from omega_p dt and Omega dt of 1e-2 to 1e3: its
//     energy change is that of the isentrope at the new momentum, and phi(Theta) + ln W of the
//     state recovered from [D, S, tau] is unchanged to the accuracy with which the conserved state
//     holds Theta (round-off times W^2/Theta: a kick to W = 244 leaves 1e-6);
//   * with all species Newtonian the result is that of the Newtonian node solve, and a slow cold
//     relativistic pair follows the Newtonian solve to order v^2;
//   * a cold species at rest in crossed static fields with the gyration unresolved
//     (Omega dt = 1000) moves at the E x B drift in the mean and never exceeds the largest
//     momentum of the exact cycloid;
//   * the kernels (1x, 2x, 3x) return at every node the result of the node solve, keep D and B,
//     and conserve the energy node by node; the updater returns what the kernel does.
//   * the source step of the split (fluid_em_coupling_sr_node_split_step): forced equilibria (the
//     force of the transport step and the applied current in balance with the Lorentz forces and
//     the plasma current, each species at its own velocity, omega_p dt and Omega dt to 30) go from
//     X* offset by the step before to X* offset by the step after (isentropic kicks) for any
//     steps, E unchanged, with rep the change of the energy of the offsets; the kernels of the step
//     (1x, 2x, 3x) return at every node the node step times the Jacobian, and a projector of 0.
//   * the blend of the output (1x, 2x, 3x) on a mapped grid: D and the momentum blend linearly,
//     the blend of two states of a species without collisions is on their isentrope, and that of
//     any two states of the same D has a positive pressure.
#include <math.h>
#include <string.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_fluid_em_coupling.h>
#include <gkyl_fluid_em_coupling_sr_kernels.h>
#include <gkyl_fluid_em_coupling_step_kernels.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wv_sr_euler.h>

// Deterministic pseudo-random number in (-1, 1).
static double
node_rand(unsigned *seed)
{
  *seed = *seed * 1664525u + 1013904223u;
  return 2.0 * ((*seed >> 8) / 16777216.0) - 1.0;
}

// The equations of state: ideal gas, RC, and the Synge gas in one, two and three velocity
// dimensions.
#define SR_TEST_NUM_EOS 5
static struct sr_euler_eos
sr_test_eos(int i)
{
  if (i == 0) {
    return sr_euler_eos_init(WV_SR_EULER_EOS_IDEAL, 5.0 / 3.0, 3);
  }
  if (i == 1) {
    return sr_euler_eos_init(WV_SR_EULER_EOS_RC, 5.0 / 3.0, 3);
  }
  return sr_euler_eos_init(WV_SR_EULER_EOS_SYNGE, 5.0 / 3.0, i - 1);
}

// The node solve with relativistic species over non-stiff and stiff regimes: energy exchange with
// the field, isentropy of every relativistic species, and the all-Newtonian call.
static void
test_sr_node_solve(void)
{
  double freq_dt[4] = {1.0e-2, 1.0, 30.0, 1.0e3};
  double qbym[3] = {-1.0, 1.0, 0.25}, eps0 = 1.3, dt = 0.37;
  double zero[3] = {0.0, 0.0, 0.0}, accel[9] = {0.0};
  unsigned seed = 2027u;
  double max_energy = 0.0, max_isen = 0.0, max_entropy = 0.0, max_newt = 0.0;
  for (int ie = 0; ie < SR_TEST_NUM_EOS; ++ie) {
    struct sr_euler_eos eos = sr_test_eos(ie);
    for (int ns = 1; ns <= 3; ++ns) {
      for (int iw = 0; iw < 4; ++iw) {
        for (int ic = -1; ic < 4; ++ic) { // -1: B = 0
          for (int mixed = 0; mixed < 2; ++mixed) { // 1: the second species is Newtonian
            bool is_sr[3] = {true, !(mixed && ns > 1), true};
            struct sr_euler_eos sr_eos[3] = {eos, eos, eos};
            double B_mag = ic < 0 ? 0.0 : freq_dt[ic] / dt;
            double rho[3], energy[3], M[9], M_old[9], E[3], E_old[3], B[3], den[3];
            double th_old[3], w_old[3];
            for (int c = 0; c < 3; ++c) {
              E[c] = E_old[c] = 0.7 * node_rand(&seed);
              B[c] = B_mag * node_rand(&seed);
            }
            double etot = 0.5 * eps0 * (E[0] * E[0] + E[1] * E[1] + E[2] * E[2]);
            for (int s = 0; s < ns; ++s) {
              // omega_p dt of the cold species from its density
              double rho0 = pow(freq_dt[iw] / (dt * fabs(qbym[s])), 2) * eps0;
              double theta = pow(10.0, -3.0 + 2.5 * (1.0 + node_rand(&seed)));
              double u[3] = {1.5 * node_rand(&seed), 1.5 * node_rand(&seed), 1.5 * node_rand(&seed)};
              if (is_sr[s]) {
                double q[5];
                sr_euler_cons_vars(&eos, rho0, theta, u, q);
                rho[s] = q[0];
                energy[s] = q[4];
                for (int c = 0; c < 3; ++c) {
                  M[3 * s + c] = M_old[3 * s + c] = q[1 + c];
                }
                th_old[s] = theta;
                w_old[s] = sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                etot += energy[s];
              } else {
                rho[s] = rho0;
                energy[s] = 0.0;
                for (int c = 0; c < 3; ++c) {
                  M[3 * s + c] = M_old[3 * s + c] = rho0 * 0.3 * u[c];
                  etot += 0.5 * M[3 * s + c] * M[3 * s + c] / rho0;
                }
              }
            }
            fluid_em_coupling_sr_node_solve(
              ns, qbym, is_sr, sr_eos, eps0, false, dt, 1.0, 1.0, 0.5, rho, energy, accel, zero, B,
              zero, M, E, den
            );
            double de = 0.0;
            for (int c = 0; c < 3; ++c) {
              de += 0.5 * eps0 * (E[c] + E_old[c]) * (E[c] - E_old[c]);
            }
            for (int s = 0; s < ns; ++s) {
              de += den[s];
              if (is_sr[s]) {
                // the energy change against the isentrope of the old state at the new momentum
                struct fluid_em_coupling_sr_isen isen;
                struct fluid_em_coupling_sr_pt pt;
                double s2_old = 0.0, sig = 0.0;
                for (int c = 0; c < 3; ++c) {
                  s2_old += M_old[3 * s + c] * M_old[3 * s + c] / (rho[s] * rho[s]);
                  sig += 0.5 * M[3 * s + c] * M[3 * s + c] / (rho[s] * rho[s]);
                }
                fluid_em_coupling_sr_isen_init(&eos, s2_old, th_old[s], &isen);
                fluid_em_coupling_sr_invert(&eos, &isen, sig, 0.0, &pt);
                double den_isen = rho[s] * (fluid_em_coupling_sr_energy(&pt) - isen.en0);
                max_isen = fmax(max_isen, fabs(den[s] - den_isen) / (fabs(den_isen) + energy[s]));
                // the state recovered from [D, S, tau]: its entropy, to the accuracy with which
                // the conserved state holds Theta, round-off times W^2/Theta
                double q[5] = {rho[s], M[3 * s], M[3 * s + 1], M[3 * s + 2], energy[s] + den[s]};
                struct sr_euler_prim prim;
                sr_euler_prim_vars(&eos, q, &prim);
                double del = log(prim.theta / th_old[s]);
                double dphi =
                  sr_euler_eos_dphi(&eos, th_old[s], del, prim.theta, prim.theta - th_old[s]);
                double tol = 1.0e-9 + 64.0 * DBL_EPSILON * prim.w * prim.w / prim.theta;
                max_entropy = fmax(max_entropy, fabs(dphi + log(prim.w / w_old[s])) / tol);
              }
            }
            max_energy = fmax(max_energy, fabs(de) / etot);
          }
          // Every species Newtonian: the Newtonian node solve called with G = 1, the same
          // operations on the same numbers. The results are equal unless the compiler orders the
          // two inlined copies differently (fast-math), and then agree to round-off of the momenta
          // and of E.
          bool none[3] = {false, false, false};
          struct sr_euler_eos sr_eos[3] = {eos, eos, eos};
          double rho[3], energy[3] = {0.0}, M[9], M_ref[9], E[3], E_ref[3], B[3], den[3];
          double E_sq = 0.0;
          for (int c = 0; c < 3; ++c) {
            E[c] = E_ref[c] = 0.7 * node_rand(&seed);
            B[c] = (ic < 0 ? 0.0 : freq_dt[ic] / dt) * node_rand(&seed);
            E_sq += E[c] * E[c];
          }
          for (int s = 0; s < ns; ++s) {
            rho[s] = pow(freq_dt[iw] / (dt * fabs(qbym[s])), 2) * eps0;
            for (int c = 0; c < 3; ++c) {
              M[3 * s + c] = M_ref[3 * s + c] = rho[s] * node_rand(&seed);
            }
          }
          fluid_em_coupling_sr_node_solve(
            ns, qbym, none, sr_eos, eps0, false, dt, 1.0, 1.0, 0.5, rho, energy, accel, zero, B,
            zero, M, E, den
          );
          fluid_em_coupling_node_solve(
            ns, qbym, eps0, false, dt, 1.0, 1.0, 0.5, rho, accel, zero, B, zero, M_ref, E_ref
          );
          for (int c = 0; c < 3 * ns; ++c) {
            double scale = fabs(M_ref[c]) + rho[c / 3];
            max_newt = fmax(max_newt, fabs(M[c] - M_ref[c]) / scale);
          }
          // E in units of the old and the new field
          double E_scale = sqrt(E_sq);
          for (int c = 0; c < 3; ++c) {
            E_scale += fabs(E_ref[c]);
          }
          for (int c = 0; c < 3; ++c) {
            max_newt = fmax(max_newt, fabs(E[c] - E_ref[c]) / E_scale);
          }
        }
      }
    }
  }
  TEST_CHECK(max_energy < 1.0e-11);
  TEST_MSG("energy exchange error %.3e of the total energy", max_energy);
  TEST_CHECK(max_isen < 1.0e-12);
  TEST_MSG("energy change against the isentrope %.3e", max_isen);
  TEST_CHECK(max_entropy < 1.0);
  TEST_MSG("largest change of phi + ln W over its tolerance %.3e", max_entropy);
  TEST_CHECK(max_newt < 1.0e-13);
  TEST_MSG("all-Newtonian call against the Newtonian node solve %.3e", max_newt);
}

// A slow cold relativistic pair against the Newtonian node solve: the difference is of order v^2.
static void
test_sr_newtonian_limit(void)
{
  double qbym[2] = {-1.0, 0.5}, eps0 = 1.0, dt = 0.7, zero[3] = {0.0, 0.0, 0.0}, accel[6] = {0.0};
  double B[3] = {0.5, -1.0, 2.0};
  bool is_sr[2] = {true, true};
  double diff[2];
  for (int k = 0; k < 2; ++k) {
    double sc = k == 0 ? 1.0e-2 : 1.0e-3;
    struct sr_euler_eos eos = sr_test_eos(1), sr_eos[2] = {eos, eos};
    double u[2][3] = {{0.3 * sc, -0.2 * sc, 0.1 * sc}, {-0.1 * sc, 0.25 * sc, 0.05 * sc}};
    double theta[2] = {1.0e-3 * sc * sc, 2.0e-3 * sc * sc}, rho0[2] = {1.0, 2.0};
    double rho[2], energy[2], M[6], M_ref[6], den[2];
    double E[3] = {0.2 * sc, 0.1 * sc, -0.3 * sc}, E_ref[3] = {0.2 * sc, 0.1 * sc, -0.3 * sc};
    for (int s = 0; s < 2; ++s) {
      double q[5];
      sr_euler_cons_vars(&eos, rho0[s], theta[s], u[s], q);
      rho[s] = q[0];
      energy[s] = q[4];
      for (int c = 0; c < 3; ++c) {
        M[3 * s + c] = M_ref[3 * s + c] = q[1 + c];
      }
    }
    fluid_em_coupling_sr_node_solve(
      2, qbym, is_sr, sr_eos, eps0, false, dt, 1.0, 1.0, 0.5, rho, energy, accel, zero, B, zero, M,
      E, den
    );
    fluid_em_coupling_node_solve(
      2, qbym, eps0, false, dt, 1.0, 1.0, 0.5, rho, accel, zero, B, zero, M_ref, E_ref
    );
    diff[k] = 0.0;
    for (int c = 0; c < 6; ++c) {
      diff[k] = fmax(diff[k], fabs(M[c] - M_ref[c]) / sc);
    }
  }
  TEST_CHECK(diff[0] < 1.0e-3 && diff[1] < 1.0e-5);
  TEST_MSG("differences %.3e (v ~ 1e-2), %.3e (v ~ 1e-3)", diff[0], diff[1]);
  // second order in v: a factor of 100 between the two
  TEST_CHECK(diff[0] / diff[1] > 50.0 && diff[0] / diff[1] < 200.0);
  TEST_MSG("ratio %.3f", diff[0] / diff[1]);
}

// A cold species at rest in crossed static fields with E = 0.9 B and Omega dt = 1000: the mean of
// the time-centred velocity Sbar/(D G) is the E x B drift, and |u| stays below the largest value
// of the exact cycloid, 2 gamma_E^2 v_E.
static void
test_sr_exb_drift(void)
{
  struct sr_euler_eos eos = sr_test_eos(0);
  double qbym[1] = {1.0}, eps0 = 1.0, dt = 1000.0, zero[3] = {0.0, 0.0, 0.0}, accel[3] = {0.0};
  double v_E = 0.9, B[3] = {0.0, 0.0, 1.0};
  bool is_sr[1] = {true};
  double u0[3] = {0.0, 0.0, 0.0}, q[5];
  sr_euler_cons_vars(&eos, 1.0, 1.0e-6, u0, q);
  double rho[1] = {q[0]}, energy[1] = {q[4]}, M[3] = {q[1], q[2], q[3]};
  double mean_vx = 0.0, mean_vy = 0.0, max_u = 0.0;
  int num_steps = 200;
  for (int n = 0; n < num_steps; ++n) {
    double E[3] = {0.0, v_E, 0.0}, M_old[3] = {M[0], M[1], M[2]}, den[1];
    fluid_em_coupling_sr_node_solve(
      1, qbym, is_sr, &eos, eps0, true, dt, 1.0, 1.0, 0.5, rho, energy, accel, zero, B, zero, M, E,
      den
    );
    // G from the momentum equation along y: S_y^{n+1} - S_y^n = dt D (E_y - vbar_x B_z)
    double vbar_x = v_E - (M[1] - M_old[1]) / (dt * rho[0]);
    // and along x: S_x^{n+1} - S_x^n = dt D vbar_y B_z
    double vbar_y = (M[0] - M_old[0]) / (dt * rho[0]);
    mean_vx += vbar_x / num_steps;
    mean_vy += vbar_y / num_steps;
    energy[0] += den[0];
    double qn[5] = {rho[0], M[0], M[1], M[2], energy[0]};
    struct sr_euler_prim prim;
    sr_euler_prim_vars(&eos, qn, &prim);
    max_u =
      fmax(max_u, sqrt(prim.u[0] * prim.u[0] + prim.u[1] * prim.u[1] + prim.u[2] * prim.u[2]));
  }
  double u_cycloid = 2.0 * v_E / (1.0 - v_E * v_E);
  TEST_CHECK(fabs(mean_vx - v_E) < 1.0e-3 && fabs(mean_vy) < 1.0e-3);
  TEST_MSG("mean velocity (%.6f, %.3e), drift %.2f", mean_vx, mean_vy, v_E);
  TEST_CHECK(max_u < u_cycloid * (1.0 + 1.0e-6) && max_u > 0.99 * u_cycloid);
  TEST_MSG("largest |u| %.6f, cycloid %.6f", max_u, u_cycloid);
}

// The kernels with a relativistic pair and a Newtonian species: every node returns the result of
// the node solve, D and B are unchanged, and the energy is conserved node by node.
static void
test_sr_kernel(int cdim)
{
  typedef void (*kernel_t)(
    int num_species, const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES],
    const bool is_sr[GKYL_MAX_SPECIES], const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES],
    double epsilon0, bool is_field_static, double dt, const double *app_accel[GKYL_MAX_SPECIES],
    const double *ext_em, const double *app_current, const double *curl_current,
    const double *sigma, const double *jacob, const double *jacob_em,
    double *GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double *GKYL_RESTRICT em
  );
  typedef void (*transform_t)(const double *in, double *out);
  kernel_t kernels[3] = {
    fluid_em_coupling_sr_1x_ser_p1, fluid_em_coupling_sr_2x_ser_p1, fluid_em_coupling_sr_3x_ser_p1
  };
  transform_t to_nodal[3] = {
    fluid_em_coupling_1x_ser_p1_nodal, fluid_em_coupling_2x_ser_p1_nodal,
    fluid_em_coupling_3x_ser_p1_nodal
  };
  transform_t to_modal[3] = {
    fluid_em_coupling_1x_ser_p1_modal, fluid_em_coupling_2x_ser_p1_modal,
    fluid_em_coupling_3x_ser_p1_modal
  };
  int nn = 1 << cdim, ns = 3;
  struct sr_euler_eos eos = sr_test_eos(1);
  double qbym[GKYL_MAX_SPECIES] = {-1.0, 1.0, 0.05}, eps0 = 1.3, dt = 0.4;
  bool has_energy[GKYL_MAX_SPECIES] = {true, true, true}, is_sr[GKYL_MAX_SPECIES] = {true, true};
  struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES] = {eos, eos};
  unsigned seed = 77u + cdim;
  // node values, then their expansions
  double fq[3][5][8], emq[6][8], fl[3][40], em[64] = {0.0}, fl_old[3][40];
  double ext_em[48] = {0.0}, app_current[24] = {0.0}, curl_current[24] = {0.0},
         accel[3][24] = {{0.0}};
  for (int n = 0; n < nn; ++n) {
    for (int c = 0; c < 6; ++c) {
      emq[c][n] = (c < 3 ? 0.5 : 3.0) * node_rand(&seed);
    }
    for (int s = 0; s < ns; ++s) {
      double u[3] = {2.0 * node_rand(&seed), 2.0 * node_rand(&seed), 2.0 * node_rand(&seed)};
      double q[5];
      if (s < 2) {
        sr_euler_cons_vars(
          &eos, 1.0 + 0.5 * node_rand(&seed), 0.02 * (1.5 + node_rand(&seed)), u, q
        );
      } else {
        q[0] = 20.0 * (1.5 + node_rand(&seed));
        q[4] = 0.3;
        for (int c = 0; c < 3; ++c) {
          q[1 + c] = q[0] * 0.01 * u[c];
          q[4] += 0.5 * q[1 + c] * q[1 + c] / q[0];
        }
      }
      for (int c = 0; c < 5; ++c) {
        fq[s][c][n] = q[c];
      }
    }
  }
  for (int c = 0; c < 6; ++c) {
    to_modal[cdim - 1](emq[c], &em[c * nn]);
  }
  for (int s = 0; s < ns; ++s) {
    for (int c = 0; c < 5; ++c) {
      to_modal[cdim - 1](fq[s][c], &fl[s][c * nn]);
    }
    memcpy(fl_old[s], fl[s], sizeof(fl[s]));
  }
  double *fluid[GKYL_MAX_SPECIES] = {fl[0], fl[1], fl[2]};
  const double *app_accel[GKYL_MAX_SPECIES] = {accel[0], accel[1], accel[2]};
  kernels[cdim - 1](
    ns, qbym, has_energy, is_sr, sr_eos, eps0, false, dt, app_accel, ext_em, app_current,
    curl_current, NULL, NULL, NULL, fluid, em
  );
  double max_node = 0.0, max_energy = 0.0, max_fixed = 0.0;
  double newq[3][5][8], newem[6][8];
  for (int c = 0; c < 6; ++c) {
    to_nodal[cdim - 1](&em[c * nn], newem[c]);
  }
  for (int s = 0; s < ns; ++s) {
    for (int c = 0; c < 5; ++c) {
      to_nodal[cdim - 1](&fl[s][c * nn], newq[s][c]);
    }
  }
  for (int n = 0; n < nn; ++n) {
    double rho[3], energy[3], M[9], den[3], zero[3] = {0.0, 0.0, 0.0}, acc[9] = {0.0};
    double E[3] = {emq[0][n], emq[1][n], emq[2][n]}, B[3] = {emq[3][n], emq[4][n], emq[5][n]};
    double etot = 0.5 * eps0 * (E[0] * E[0] + E[1] * E[1] + E[2] * E[2]), de = 0.0;
    for (int s = 0; s < ns; ++s) {
      rho[s] = fq[s][0][n];
      energy[s] = fq[s][4][n];
      etot += fabs(energy[s]);
      for (int c = 0; c < 3; ++c) {
        M[3 * s + c] = fq[s][1 + c][n];
      }
    }
    fluid_em_coupling_sr_node_solve(
      ns, qbym, is_sr, sr_eos, eps0, false, dt, 1.0, 1.0, 0.5, rho, energy, acc, zero, B, zero, M,
      E, den
    );
    for (int c = 0; c < 3; ++c) {
      max_node = fmax(max_node, fabs(newem[c][n] - E[c]));
      max_fixed = fmax(max_fixed, fabs(newem[3 + c][n] - B[c]));
      de += 0.5 * eps0 * (newem[c][n] * newem[c][n] - emq[c][n] * emq[c][n]);
    }
    for (int s = 0; s < ns; ++s) {
      max_fixed = fmax(max_fixed, fabs(newq[s][0][n] - rho[s]) / rho[s]);
      max_node = fmax(max_node, fabs(newq[s][4][n] - (energy[s] + den[s])) / etot);
      de += newq[s][4][n] - energy[s];
      for (int c = 0; c < 3; ++c) {
        max_node =
          fmax(max_node, fabs(newq[s][1 + c][n] - M[3 * s + c]) / (fabs(M[3 * s + c]) + rho[s]));
      }
    }
    max_energy = fmax(max_energy, fabs(de) / etot);
  }
  TEST_CHECK(max_node < 1.0e-12);
  TEST_MSG("kernel against the node solve %.3e", max_node);
  TEST_CHECK(max_fixed < 1.0e-13);
  TEST_MSG("change of D and B %.3e", max_fixed);
  TEST_CHECK(max_energy < 1.0e-11);
  TEST_MSG("energy exchange of a node %.3e", max_energy);

  // The states of a mapped grid, the fluids and the field times the node values of a Jacobian
  // given to the kernel, give the result above times the Jacobian, with B unchanged.
  double jac[8], q[8], flj[3][40], emj[64] = {0.0}, newqj[8];
  for (int n = 0; n < nn; ++n) {
    jac[n] = 1.0 + 0.4 * node_rand(&seed);
  }
  for (int s = 0; s < ns; ++s) {
    for (int c = 0; c < 5; ++c) {
      to_nodal[cdim - 1](&fl_old[s][c * nn], q);
      for (int n = 0; n < nn; ++n) {
        q[n] *= jac[n];
      }
      to_modal[cdim - 1](q, &flj[s][c * nn]);
    }
  }
  for (int c = 0; c < 6; ++c) {
    for (int n = 0; n < nn; ++n) {
      q[n] = jac[n] * emq[c][n];
    }
    to_modal[cdim - 1](q, &emj[c * nn]);
  }
  double emj_in[64];
  memcpy(emj_in, emj, sizeof(emj));
  double *fluidj[GKYL_MAX_SPECIES] = {flj[0], flj[1], flj[2]};
  kernels[cdim - 1](
    ns, qbym, has_energy, is_sr, sr_eos, eps0, false, dt, app_accel, ext_em, app_current,
    curl_current, NULL, jac, jac, fluidj, emj
  );
  double max_jac = 0.0, max_b = 0.0;
  for (int s = 0; s < ns; ++s) {
    for (int c = 0; c < 5; ++c) {
      to_nodal[cdim - 1](&flj[s][c * nn], newqj);
      for (int n = 0; n < nn; ++n) {
        double ref = jac[n] * newq[s][c][n];
        max_jac = fmax(max_jac, fabs(newqj[n] - ref) / (fabs(ref) + jac[n] * newq[s][0][n]));
      }
    }
  }
  for (int c = 0; c < 3; ++c) {
    to_nodal[cdim - 1](&emj[c * nn], newqj);
    for (int n = 0; n < nn; ++n) {
      double ref = jac[n] * newem[c][n];
      max_jac = fmax(max_jac, fabs(newqj[n] - ref) / (fabs(ref) + jac[n]));
    }
  }
  for (int k = 3 * nn; k < 8 * nn; ++k) {
    max_b = fmax(max_b, fabs(emj[k] - emj_in[k]));
  }
  TEST_CHECK(max_jac < 1.0e-12);
  TEST_MSG("states with the Jacobian against the physical result times it %.3e", max_jac);
  TEST_CHECK(max_b == 0.0);
  TEST_MSG("change of B with the Jacobian %.3e", max_b);
}

void
test_sr_kernel_1x()
{
  test_sr_kernel(1);
}

void
test_sr_kernel_2x()
{
  test_sr_kernel(2);
}

void
test_sr_kernel_3x()
{
  test_sr_kernel(3);
}

// The array the updater of a test works with: a new reference to a host array, or a new copy
// of it on the device.
static struct gkyl_array *
sr_run_array(struct gkyl_array *arr, bool use_gpu)
{
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    struct gkyl_array *arr_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, arr->ncomp, arr->size);
    gkyl_array_copy(arr_dev, arr);
    return arr_dev;
  }
#endif
  return gkyl_array_acquire(arr);
}

// The updater with relativistic species: the equation objects select the relativistic kernel, and
// the cells hold what the kernel returns, exactly on the host and to round-off on the device
// (use_gpu: the updater, its arrays and the equation object are on the device). eos_idx is the
// equation of state of sr_test_eos: RC (1) has closed forms, the Synge gas in three velocity
// dimensions (4) reads its tables, on the device the copies the equation object holds there.
static void
test_sr_updater(bool use_gpu, int eos_idx)
{
  int cdim = 2, ns = 2, cells[2] = {5, 3}, ghost[2] = {1, 1};
  double lower[2] = {-1.0, -1.0}, upper[2] = {1.0, 1.0};
  struct gkyl_rect_grid grid;
  struct gkyl_basis basis;
  struct gkyl_range local, local_ext;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  int nn = basis.num_basis;
  long vol = local_ext.volume;
  struct gkyl_array *fluid[2], *ref[2], *accel[2];
  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * nn, vol);
  struct gkyl_array *em_ref = gkyl_array_new(GKYL_DOUBLE, 8 * nn, vol);
  struct gkyl_array *ext_em = gkyl_array_new(GKYL_DOUBLE, 6 * nn, vol);
  struct gkyl_array *app_current = gkyl_array_new(GKYL_DOUBLE, 3 * nn, vol);
  struct gkyl_array *curl_current = gkyl_array_new(GKYL_DOUBLE, 3 * nn, vol);
  gkyl_array_clear(em, 0.0);
  gkyl_array_clear(ext_em, 0.0);
  gkyl_array_clear(app_current, 0.0);
  gkyl_array_clear(curl_current, 0.0);
  for (int sp = 0; sp < ns; ++sp) {
    fluid[sp] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, vol);
    ref[sp] = gkyl_array_new(GKYL_DOUBLE, 5 * nn, vol);
    accel[sp] = gkyl_array_new(GKYL_DOUBLE, 3 * nn, vol);
    gkyl_array_clear(fluid[sp], 0.0);
    gkyl_array_clear(accel[sp], 0.0);
  }
  struct sr_euler_eos eos = sr_test_eos(eos_idx);
  struct gkyl_wv_eqn *sr_euler = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
    .eos = eos.type,
    .gas_gamma = 5.0 / 3.0,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = use_gpu,
  });
  double qbym[GKYL_MAX_SPECIES] = {-1.0, 1.0}, eps0 = 1.0, dt = 0.3;
  unsigned seed = 5u;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    double *em_c = gkyl_array_fetch(em, loc);
    for (int c = 0; c < 6; ++c) {
      double vq[4];
      for (int n = 0; n < nn; ++n) {
        vq[n] = (c < 3 ? 0.3 : 2.0) * node_rand(&seed);
      }
      fluid_em_coupling_2x_ser_p1_modal(vq, &em_c[c * nn]);
    }
    for (int sp = 0; sp < ns; ++sp) {
      double *fl = gkyl_array_fetch(fluid[sp], loc), fq[5][4];
      for (int n = 0; n < nn; ++n) {
        double u[3] = {node_rand(&seed), node_rand(&seed), node_rand(&seed)}, q[5];
        sr_euler_cons_vars(&eos, 1.0 + 0.3 * node_rand(&seed), 0.01, u, q);
        for (int c = 0; c < 5; ++c) {
          fq[c][n] = q[c];
        }
      }
      for (int c = 0; c < 5; ++c) {
        fluid_em_coupling_2x_ser_p1_modal(fq[c], &fl[c * nn]);
      }
    }
  }
  gkyl_array_copy(em_ref, em);
  for (int sp = 0; sp < ns; ++sp) {
    gkyl_array_copy(ref[sp], fluid[sp]);
  }
  const struct gkyl_wv_eqn *sr_eqn[2] = {sr_euler, sr_euler};
  // the arrays the updater works with: those above, or their copies on the device
  struct gkyl_array *aa[GKYL_MAX_SPECIES], *ff[GKYL_MAX_SPECIES];
  for (int sp = 0; sp < ns; ++sp) {
    aa[sp] = sr_run_array(accel[sp], use_gpu);
    ff[sp] = sr_run_array(fluid[sp], use_gpu);
  }
  struct gkyl_array *ext_em_run = sr_run_array(ext_em, use_gpu);
  struct gkyl_array *app_current_run = sr_run_array(app_current, use_gpu);
  struct gkyl_array *curl_current_run = sr_run_array(curl_current, use_gpu);
  struct gkyl_array *em_run = sr_run_array(em, use_gpu);
  const struct gkyl_array *aa_c[GKYL_MAX_SPECIES] = {aa[0], aa[1]};
  struct gkyl_dg_calc_fluid_em_coupling *up =
    gkyl_dg_calc_fluid_em_coupling_inew(&(struct gkyl_dg_calc_fluid_em_coupling_inp){
      .conf_basis = &basis,
      .conf_range = &local,
      .num_species = ns,
      .qbym = qbym,
      .sr_eqn = sr_eqn,
      .app_accel = aa_c,
      .ext_em = ext_em_run,
      .app_current = app_current_run,
      .curl_current = curl_current_run,
      .sigma = NULL,
      .epsilon0 = eps0,
      .is_field_static = false,
      .use_gpu = use_gpu,
    });
  gkyl_dg_calc_fluid_em_coupling_advance(up, dt, ff, em_run);
  gkyl_array_copy(em, em_run);
  for (int sp = 0; sp < ns; ++sp) {
    gkyl_array_copy(fluid[sp], ff[sp]);
    gkyl_array_release(aa[sp]);
    gkyl_array_release(ff[sp]);
  }
  gkyl_array_release(ext_em_run);
  gkyl_array_release(app_current_run);
  gkyl_array_release(curl_current_run);
  gkyl_array_release(em_run);

  bool has_energy[GKYL_MAX_SPECIES] = {true, true}, is_sr[GKYL_MAX_SPECIES] = {true, true};
  struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES] = {eos, eos};
  double max_diff = 0.0, max_change = 0.0, max_val = 0.0, zeros[24] = {0.0};
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    double *fl_ref[GKYL_MAX_SPECIES] = {
      gkyl_array_fetch(ref[0], loc), gkyl_array_fetch(ref[1], loc)
    };
    const double *app_accel[GKYL_MAX_SPECIES] = {zeros, zeros};
    double *em_c = gkyl_array_fetch(em_ref, loc);
    const double *em_new = gkyl_array_cfetch(em, loc);
    for (int k = 0; k < 3 * nn; ++k) {
      max_change = fmax(max_change, fabs(em_c[k] - em_new[k]));
    }
    fluid_em_coupling_sr_2x_ser_p1(
      ns, qbym, has_energy, is_sr, sr_eos, eps0, false, dt, app_accel, zeros, zeros, zeros, NULL,
      NULL, NULL, fl_ref, em_c
    );
    for (int k = 0; k < 6 * nn; ++k) {
      max_diff = fmax(max_diff, fabs(em_c[k] - em_new[k]));
      max_val = fmax(max_val, fabs(em_c[k]));
    }
    for (int sp = 0; sp < ns; ++sp) {
      const double *f_new = gkyl_array_cfetch(fluid[sp], loc);
      for (int k = 0; k < 5 * nn; ++k) {
        max_diff = fmax(max_diff, fabs(fl_ref[sp][k] - f_new[k]));
      }
    }
  }
  TEST_CHECK(max_change > 1.0e-3);
  TEST_MSG("the advance changed E by %.3e", max_change);
  TEST_CHECK(max_diff <= (use_gpu ? 1.0e-12 * max_val : 0.0));
  TEST_MSG("updater against the kernel %.3e (largest value %.3e)", max_diff, max_val);

  gkyl_dg_calc_fluid_em_coupling_release(up);
  gkyl_wv_eqn_release(sr_euler);
  gkyl_array_release(em);
  gkyl_array_release(em_ref);
  gkyl_array_release(ext_em);
  gkyl_array_release(app_current);
  gkyl_array_release(curl_current);
  for (int sp = 0; sp < ns; ++sp) {
    gkyl_array_release(fluid[sp]);
    gkyl_array_release(ref[sp]);
    gkyl_array_release(accel[sp]);
  }
}

static void
test_sr_updater_host(void)
{
  test_sr_updater(false, 1);
}

static void
test_sr_updater_synge_host(void)
{
  test_sr_updater(false, 4);
}

#ifdef GKYL_HAVE_CUDA
static void
test_sr_updater_device(void)
{
  test_sr_updater(true, 1);
}

static void
test_sr_updater_synge_device(void)
{
  test_sr_updater(true, 4);
}
#endif

// Forced equilibria of the source step of the split with relativistic species
// (fluid_em_coupling_sr_node_split_step; one to three species, relativistic or mixed with
// Newtonian ones, each at its own velocity): the force of the transport step and the applied
// current in balance with the Lorentz forces and the plasma current, at Omega dt to 1e3. The state
// offset by the transport step before, X* + (dt_old/2) F (at fixed D and entropy), goes to
// X* - (dt_new/2) F for any steps (dt_old = 0, the start), E unchanged, with rep the change of the
// energy of the offsets, to round-off times the largest W^2/Theta of the offset states (the
// precision with which [D, S, tau] holds them; the kicks move along the isentrope, which cools a
// cold gas further). The offset of a species is Omega dt/2 times its velocity: the velocities of
// the stiffest cases are 1e-2, for offsets of W up to 50 (offsets of W = 1e3 keep the
// equilibrium to 1e-8 and worse).
static void
test_sr_split_eq(void)
{
  unsigned seed = 5u;
  // the differences relative to 1e-12 + 1e-15 W^2/Theta
  double max_eq = 0.0, max_E = 0.0, max_rep = 0.0, max_amp = 0.0;
  for (int ie = 0; ie < 3; ++ie) {
    struct sr_euler_eos eos = sr_test_eos(ie);
    for (int ns = 1; ns <= 3; ++ns) {
      for (int mixed = 0; mixed < (ns > 1 ? 2 : 1); ++mixed) {
        for (int ir = 0; ir < 3; ++ir) {
          for (int k = 0; k < 6; ++k) {
            bool is_sr[3];
            struct sr_euler_eos sr_eos[3] = {eos, eos, eos};
            double qbym[3], rho[3], energy[3], M[9], v[3][3], eps0 = 1.0;
            double dt_new = 0.3 * (1.5 + node_rand(&seed));
            double dt_old = k == 0 ? 0.0 : (k == 1 ? dt_new : dt_new * pow(10.0, node_rand(&seed)));
            double dt = 0.5 * (dt_old + dt_new);
            // omega_p dt and Omega dt of 0.3 to 30
            double scale = (ir == 0 ? 0.3 : (ir == 1 ? 3.0 : 30.0)) / dt;
            for (int s = 0; s < ns; ++s) {
              is_sr[s] = !(mixed && s == ns - 1);
              qbym[s] = (s % 2 == 0 ? -1.0 : 0.7) * scale;
              const double us = ir == 2 ? 1.0e-2 : 1.0;
              double u[3] = {us * node_rand(&seed), us * node_rand(&seed), us * node_rand(&seed)};
              if (is_sr[s]) {
                double q[5], W = sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                double T = pow(10.0, -2.0 + 1.5 * (1.0 + node_rand(&seed)));
                sr_euler_cons_vars(&eos, (1.0 + 0.5 * node_rand(&seed)) / scale, T, u, q);
                rho[s] = q[0];
                energy[s] = q[4];
                for (int c = 0; c < 3; ++c) {
                  M[3 * s + c] = q[1 + c];
                  v[s][c] = u[c] / W;
                }
              } else {
                rho[s] = (1.0 + 0.5 * node_rand(&seed)) / scale;
                energy[s] = rho[s] * (0.3 + 0.5 * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]));
                for (int c = 0; c < 3; ++c) {
                  M[3 * s + c] = rho[s] * u[c];
                  v[s][c] = u[c];
                }
              }
            }
            double E[3], B[3], ext_E[3], J[3] = {0.0, 0.0, 0.0}, F[9], accel[9] = {0.0};
            for (int c = 0; c < 3; ++c) {
              E[c] = 0.3 * node_rand(&seed);
              B[c] = scale * node_rand(&seed);
              ext_E[c] = 0.2 * node_rand(&seed);
            }
            for (int s = 0; s < ns; ++s) {
              for (int c = 0; c < 3; ++c) {
                const int d = (c + 1) % 3, f = (c + 2) % 3;
                const double qn = qbym[s] * rho[s];
                F[3 * s + c] = -qn * (E[c] + ext_E[c] + v[s][d] * B[f] - v[s][f] * B[d]);
                J[c] -= qn * v[s][c];
              }
            }
            // the offset state, at fixed D and entropy
            double M_in[9], en_in[3], e_in[3], e_eq[3];
            memcpy(M_in, M, sizeof(M));
            for (int s = 0; s < ns; ++s) {
              double dM[3];
              for (int c = 0; c < 3; ++c) {
                dM[c] = 0.5 * dt_old * F[3 * s + c];
              }
              en_in[s] = energy[s];
              double de =
                fluid_em_coupling_sr_kick(&eos, is_sr[s], rho[s], &en_in[s], &M_in[3 * s], dM);
              e_eq[s] = energy[s];
              e_in[s] = energy[s] + de;
              if (!is_sr[s]) {
                en_in[s] = e_in[s];
              }
            }
            double M_out[9], E_out[3], den[3], rep;
            memcpy(M_out, M_in, sizeof(M_in));
            memcpy(E_out, E, sizeof(E));
            fluid_em_coupling_sr_node_split_step(
              ns, qbym, is_sr, sr_eos, eps0, false, dt_old, dt_new, 0.0, rho, en_in, accel, F,
              ext_E, B, J, M_out, E_out, den, &rep
            );
            double rep_want = 0.0, rep_scale = 0.0, amp = 0.0;
            for (int s = 0; s < ns; ++s) {
              // X* kicked by -(dt_new/2) F
              double want_M[3] = {M[3 * s], M[3 * s + 1], M[3 * s + 2]}, want_e = energy[s], dM[3];
              for (int c = 0; c < 3; ++c) {
                dM[c] = -0.5 * dt_new * F[3 * s + c];
                rep_want += (0.5 * dt_old * F[3 * s + c] - dM[c]) * v[s][c];
              }
              double de = fluid_em_coupling_sr_kick(&eos, is_sr[s], rho[s], &want_e, want_M, dM);
              rep_want += de + e_eq[s] - e_in[s];
              rep_scale += energy[s];
              // W^2/Theta of the offset states
              double amp_s = 0.0;
              for (int io = 0; is_sr[s] && io < 2; ++io) {
                const double *Mo = io == 0 ? &M_in[3 * s] : want_M;
                double q[5] = {rho[s], Mo[0], Mo[1], Mo[2], io == 0 ? en_in[s] : want_e}, u2 = 0.0;
                struct sr_euler_prim prim;
                sr_euler_prim_vars(&eos, q, &prim);
                for (int c = 0; c < 3; ++c) {
                  u2 += prim.u[c] * prim.u[c];
                }
                amp_s = fmax(amp_s, (1.0 + u2) / prim.theta);
              }
              amp = fmax(amp, amp_s);
              const double tol = 1.0e-12 + 1.0e-15 * amp_s;
              // the scales of the larger of X* and the offset state
              double mscale = rho[s] * (1.0 + fabs(v[s][0]) + fabs(v[s][1]) + fabs(v[s][2])) +
                              fabs(want_M[0]) + fabs(want_M[1]) + fabs(want_M[2]);
              double escale = fmax(energy[s], e_eq[s] + de);
              for (int c = 0; c < 3; ++c) {
                max_eq = fmax(max_eq, fabs(M_out[3 * s + c] - want_M[c]) / mscale / tol);
              }
              max_eq = fmax(max_eq, fabs(e_in[s] + den[s] - (e_eq[s] + de)) / escale / tol);
            }
            const double tol = 1.0e-12 + 1.0e-15 * amp;
            for (int c = 0; c < 3; ++c) {
              max_E = fmax(max_E, fabs(E_out[c] - E[c]) / (fabs(E[c]) + 0.3) / tol);
            }
            max_rep = fmax(max_rep, fabs(rep - rep_want) / rep_scale / tol);
            max_amp = fmax(max_amp, amp);
          }
        }
      }
    }
  }
  TEST_CHECK(max_amp > 1.0e6);
  TEST_MSG("largest W^2/Theta of the offset states %.3e", max_amp);
  TEST_CHECK(max_eq < 1.0);
  TEST_MSG("forced equilibria off by %.3e of 1e-12 + 1e-15 W^2/Theta", max_eq);
  TEST_CHECK(max_E < 1.0);
  TEST_MSG("change of E %.3e of 1e-12 + 1e-15 W^2/Theta", max_E);
  TEST_CHECK(max_rep < 1.0);
  TEST_MSG(
    "work of the kicks off the change of the energy of the offsets by %.3e of 1e-12 + 1e-15 "
    "W^2/Theta",
    max_rep
  );
}

// The source step of the split of the kernels with relativistic species
// (fluid_em_coupling_step_{1,2,3}x_ser_p1; two relativistic species and a Newtonian one) from a
// step before of 0, of the same and of another length, on a uniform and on a mapped grid (the
// Jacobians of the fluids and of the field different): every node returns the node step
// (fluid_em_coupling_sr_node_split_step) of the physical states times the Jacobian with the work
// of its kicks, D and B are unchanged, and the projector of the share written is 0.
static void
test_sr_step_kernel(int cdim)
{
  typedef void (*step_t)(
    int num_species, const double *mass, const double *cv, const double qbym[GKYL_MAX_SPECIES],
    const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
    const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static,
    double dt_old, double dt_new, bool is_sync, const double *app_accel[GKYL_MAX_SPECIES],
    const double *ext_em, const double *app_current, const double *curl_current,
    const double *sigma, const double *jacob, const double *jacob_em, int num_pairs,
    const int(*pair)[2], const double *const *coef, const double *const *fric,
    const double *const *force, const double *const *share_old, double *const *avg,
    double *const *proj, double *rep, double *wshare, double *GKYL_RESTRICT fluid[GKYL_MAX_SPECIES],
    double *GKYL_RESTRICT em
  );
  typedef void (*transform_t)(const double *in, double *out);
  step_t steps[3] = {
    fluid_em_coupling_step_1x_ser_p1, fluid_em_coupling_step_2x_ser_p1,
    fluid_em_coupling_step_3x_ser_p1
  };
  transform_t to_nodal[3] = {
    fluid_em_coupling_1x_ser_p1_nodal, fluid_em_coupling_2x_ser_p1_nodal,
    fluid_em_coupling_3x_ser_p1_nodal
  };
  transform_t to_modal[3] = {
    fluid_em_coupling_1x_ser_p1_modal, fluid_em_coupling_2x_ser_p1_modal,
    fluid_em_coupling_3x_ser_p1_modal
  };
  int nn = 1 << cdim, ns = 3;
  struct sr_euler_eos eos = sr_test_eos(1);
  double qbym[GKYL_MAX_SPECIES] = {-1.0, 1.0, 0.05}, eps0 = 1.3, h = 0.4;
  bool has_energy[GKYL_MAX_SPECIES] = {true, true, true}, is_sr[GKYL_MAX_SPECIES] = {true, true};
  struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES] = {eos, eos, eos};
  unsigned seed = 101u + cdim;
  double fq[3][5][8], emq[6][8], Fq[3][3][8], accq[3][3][8], curlq[3][8];
  double ext_em[48], app[24], sigma[8], jac[8], jac_em[8];
  for (int n = 0; n < nn; ++n) {
    for (int c = 0; c < 6; ++c) {
      emq[c][n] = (c < 3 ? 0.5 : 3.0) * node_rand(&seed);
      ext_em[6 * n + c] = 0.3 * node_rand(&seed);
    }
    for (int s = 0; s < ns; ++s) {
      double u[3] = {2.0 * node_rand(&seed), 2.0 * node_rand(&seed), 2.0 * node_rand(&seed)};
      double q[5];
      if (s < 2) {
        sr_euler_cons_vars(
          &eos, 1.0 + 0.5 * node_rand(&seed), 0.02 * (1.5 + node_rand(&seed)), u, q
        );
      } else {
        q[0] = 20.0 * (1.5 + node_rand(&seed));
        q[4] = 0.3;
        for (int c = 0; c < 3; ++c) {
          q[1 + c] = q[0] * 0.01 * u[c];
          q[4] += 0.5 * q[1 + c] * q[1 + c] / q[0];
        }
      }
      for (int c = 0; c < 5; ++c) {
        fq[s][c][n] = q[c];
      }
      for (int c = 0; c < 3; ++c) {
        Fq[s][c][n] = 0.5 * q[0] * node_rand(&seed);
        accq[s][c][n] = 0.2 * node_rand(&seed);
      }
    }
    for (int c = 0; c < 3; ++c) {
      app[3 * n + c] = 0.2 * node_rand(&seed);
      curlq[c][n] = 0.3 * node_rand(&seed);
    }
    sigma[n] = 0.5 + 0.3 * node_rand(&seed);
    jac[n] = 1.0 + 0.4 * node_rand(&seed);
    jac_em[n] = 1.0 + 0.4 * node_rand(&seed);
  }
  double acc[3][24];
  for (int s = 0; s < ns; ++s) {
    for (int c = 0; c < 3; ++c) {
      to_modal[cdim - 1](accq[s][c], &acc[s][c * nn]);
    }
  }
  const double *accels[GKYL_MAX_SPECIES] = {acc[0], acc[1], acc[2]};
  double max_node = 0.0, max_share = 0.0;
  bool fixed = true;
  const double dt_olds[3] = {0.0, h, 0.6 * h};
  for (int kind = 0; kind < 3; ++kind) {
    double dt_old = dt_olds[kind];
    for (int is_mapped = 0; is_mapped < 2; ++is_mapped) {
      const double *jk = is_mapped ? jac : NULL, *jek = is_mapped ? jac_em : NULL;
      double fl[3][40], em[48], curl[24], frc[3][24], q[8];
      for (int s = 0; s < ns; ++s) {
        for (int c = 0; c < 5; ++c) {
          for (int n = 0; n < nn; ++n) {
            q[n] = (jk ? jk[n] : 1.0) * fq[s][c][n];
          }
          to_modal[cdim - 1](q, &fl[s][c * nn]);
        }
        for (int c = 0; c < 3; ++c) {
          for (int n = 0; n < nn; ++n) {
            q[n] = (jk ? jk[n] : 1.0) * Fq[s][c][n];
          }
          to_modal[cdim - 1](q, &frc[s][c * nn]);
        }
      }
      for (int c = 0; c < 6; ++c) {
        for (int n = 0; n < nn; ++n) {
          q[n] = (jek ? jek[n] : 1.0) * emq[c][n];
        }
        to_modal[cdim - 1](q, &em[c * nn]);
      }
      for (int c = 0; c < 3; ++c) {
        for (int n = 0; n < nn; ++n) {
          q[n] = (jek ? jek[n] : 1.0) * curlq[c][n];
        }
        to_modal[cdim - 1](q, &curl[c * nn]);
      }
      double fl_in[3][40], em_in[48], prk[3][3 * 8], repk[8];
      memcpy(fl_in, fl, sizeof(fl));
      memcpy(em_in, em, sizeof(em));
      for (int s = 0; s < ns; ++s) {
        for (int i = 0; i < ns * nn; ++i) {
          prk[s][i] = 9.0;
        }
      }
      double *fluid[GKYL_MAX_SPECIES] = {fl[0], fl[1], fl[2]};
      double *projs[GKYL_MAX_SPECIES] = {prk[0], prk[1], prk[2]};
      const double *forces[GKYL_MAX_SPECIES] = {frc[0], frc[1], frc[2]};
      steps[cdim - 1](
        ns, NULL, NULL, qbym, has_energy, is_sr, sr_eos, eps0, false, dt_old, h, false, accels,
        ext_em, app, curl, sigma, jk, jek, 0, NULL, NULL, NULL, forces, NULL, NULL, projs, repk,
        NULL, fluid, em
      );
      for (int s = 0; s < ns; ++s) {
        for (int i = 0; i < nn; ++i) {
          fixed = fixed && fl[s][i] == fl_in[s][i];
        }
        for (int i = 0; i < ns * nn; ++i) {
          max_share = fmax(max_share, fabs(prk[s][i]));
        }
      }
      for (int i = 3 * nn; i < 6 * nn; ++i) {
        fixed = fixed && em[i] == em_in[i];
      }
      double newq[3][5][8], newE[3][8], newrep[8];
      for (int s = 0; s < ns; ++s) {
        for (int c = 0; c < 5; ++c) {
          to_nodal[cdim - 1](&fl[s][c * nn], newq[s][c]);
        }
      }
      for (int c = 0; c < 3; ++c) {
        to_nodal[cdim - 1](&em[c * nn], newE[c]);
      }
      to_nodal[cdim - 1](repk, newrep);
      for (int n = 0; n < nn; ++n) {
        const double j = jk ? jk[n] : 1.0, je = jek ? jek[n] : 1.0;
        double rho[3], energy[3], M[9], F[9], a[9], den[3], rep_n, etot = 0.0;
        double E[3], extE[3], B[3], J[3];
        for (int s = 0; s < ns; ++s) {
          rho[s] = fq[s][0][n];
          energy[s] = fq[s][4][n];
          etot += energy[s];
          for (int c = 0; c < 3; ++c) {
            M[3 * s + c] = fq[s][1 + c][n];
            F[3 * s + c] = Fq[s][c][n];
            a[3 * s + c] = accq[s][c][n];
          }
        }
        for (int c = 0; c < 3; ++c) {
          E[c] = emq[c][n];
          extE[c] = ext_em[6 * n + c];
          B[c] = emq[3 + c][n] + ext_em[6 * n + 3 + c];
          J[c] = curlq[c][n] + app[3 * n + c];
        }
        fluid_em_coupling_sr_node_split_step(
          ns, qbym, is_sr, sr_eos, eps0, false, dt_old, h, sigma[n] * 0.5 * (dt_old + h), rho,
          energy, a, F, extE, B, J, M, E, den, &rep_n
        );
        for (int c = 0; c < 3; ++c) {
          max_node = fmax(max_node, fabs(newE[c][n] / je - E[c]));
        }
        for (int s = 0; s < ns; ++s) {
          for (int c = 0; c < 3; ++c) {
            max_node = fmax(
              max_node, fabs(newq[s][1 + c][n] / j - M[3 * s + c]) / (fabs(M[3 * s + c]) + rho[s])
            );
          }
          max_node = fmax(max_node, fabs(newq[s][4][n] / j - (energy[s] + den[s])) / etot);
        }
        max_node = fmax(max_node, fabs(newrep[n] / j - rep_n) / etot);
      }
    }
  }
  TEST_CHECK(max_node < 1.0e-12);
  TEST_MSG("%dx: kernel against the node step %.3e", cdim, max_node);
  TEST_CHECK(fixed);
  TEST_MSG("%dx: D or B changed", cdim);
  TEST_CHECK(max_share == 0.0);
  TEST_MSG("%dx: projector written %.3e", cdim, max_share);
}

static void
test_sr_step_kernel_1x(void)
{
  test_sr_step_kernel(1);
}

static void
test_sr_step_kernel_2x(void)
{
  test_sr_step_kernel(2);
}

static void
test_sr_step_kernel_3x(void)
{
  test_sr_step_kernel(3);
}

// Conserved state (D, S (3), tau) of a relativistic fluid at rest density rho, spatial
// four-velocity u and Theta.
static void
sr_blend_test_state(
  const struct sr_euler_eos *eos, double rho, const double *u, double theta, double *q
)
{
  double w = sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]), hm1, dh;
  sr_euler_eos_hm1_dh(eos, theta, &hm1, &dh);
  q[0] = rho * w;
  for (int c = 0; c < 3; ++c) {
    q[1 + c] = rho * (1.0 + hm1) * w * u[c];
  }
  q[4] = rho * (1.0 + hm1) * w * w - rho * theta - rho * w;
}

// The blend of the output (fluid_em_coupling_blend_{1,2,3}x_ser_p1) of a relativistic species on
// a mapped grid, every equation of state, Lorentz factors up to 10 and Theta from 1e-3 to 10, at
// w = 1/2 and random weights in [0, 1]: D and the momentum blend linearly; between two states of
// a species without collisions (the second the first kicked at fixed D and entropy by up to ten
// times D) the blend is on their isentrope to round-off times W^2/Theta (the precision with which
// the conserved state holds Theta): that of the ideal gas keeps Theta/rho^(gamma - 1), and for
// every equation of state the energy is that of the first state kicked to the blended momentum;
// between any two states of the same D the blend has a positive pressure.
static void
test_sr_blend(void)
{
  typedef void (*blend_t)(
    int num_species, const int ncomp[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES],
    const bool is_sr[GKYL_MAX_SPECIES], const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES],
    const double *jacob, double w, const double *const *fluid_old, double *const *fluid,
    const double *em_old, double *em
  );
  typedef void (*transform_t)(const double *in, double *out);
  const blend_t blends[3] = {
    fluid_em_coupling_blend_1x_ser_p1, fluid_em_coupling_blend_2x_ser_p1,
    fluid_em_coupling_blend_3x_ser_p1
  };
  const transform_t to_nodal[3] = {
    fluid_em_coupling_1x_ser_p1_nodal, fluid_em_coupling_2x_ser_p1_nodal,
    fluid_em_coupling_3x_ser_p1_nodal
  };
  const transform_t to_modal[3] = {
    fluid_em_coupling_1x_ser_p1_modal, fluid_em_coupling_2x_ser_p1_modal,
    fluid_em_coupling_3x_ser_p1_modal
  };
  int ncomp[GKYL_MAX_SPECIES] = {5};
  bool has_energy[GKYL_MAX_SPECIES] = {true}, is_sr[GKYL_MAX_SPECIES] = {true};
  unsigned seed = 4243u;
  double err_lin = 0.0, err_adiabat = 0.0, err_isen[SR_TEST_NUM_EOS] = {0.0};
  int num_bad = 0, num_isen = 0;
  for (int it = 0; it < 3000; ++it) {
    const int cdim = 1 + it % 3, nn = 1 << cdim, e = (it / 3) % SR_TEST_NUM_EOS;
    const bool isentropic = (it / 15) % 2 == 0;
    const double w = it % 2 == 0 ? 0.5 : 0.5 + 0.5 * node_rand(&seed);
    struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES];
    sr_eos[0] = sr_test_eos(e);
    double jac[8], qo[5][8], qn[5][8], dS[3][8];
    for (int n = 0; n < nn; ++n) {
      jac[n] = 1.0 + 0.4 * node_rand(&seed);
      double rho = 1.0 + 0.5 * node_rand(&seed), u[3], a[5], b[5];
      double umag = pow(10.0, -2.0 + 3.0 * fabs(node_rand(&seed)));
      double theta = pow(10.0, -3.0 + 4.0 * fabs(node_rand(&seed)));
      for (int c = 0; c < 3; ++c) {
        u[c] = umag * node_rand(&seed) / sqrt(3.0);
      }
      sr_blend_test_state(&sr_eos[0], rho, u, theta, a);
      if (isentropic) {
        double S[3], tau = a[4];
        for (int c = 0; c < 3; ++c) {
          S[c] = a[1 + c];
          dS[c][n] = 10.0 * a[0] * node_rand(&seed) / sqrt(3.0);
        }
        fluid_em_coupling_sr_kick(
          &sr_eos[0], true, a[0], &tau, S, (double[3]){dS[0][n], dS[1][n], dS[2][n]}
        );
        b[0] = a[0];
        for (int c = 0; c < 3; ++c) {
          b[1 + c] = S[c];
        }
        b[4] = tau;
      } else {
        // another state of the same D
        double v[3], vmag = pow(10.0, -2.0 + 3.0 * fabs(node_rand(&seed))), v2 = 0.0;
        for (int c = 0; c < 3; ++c) {
          v[c] = vmag * node_rand(&seed) / sqrt(3.0);
          v2 += v[c] * v[c];
        }
        sr_blend_test_state(
          &sr_eos[0], a[0] / sqrt(1.0 + v2), v, pow(10.0, -3.0 + 4.0 * fabs(node_rand(&seed))), b
        );
      }
      for (int c = 0; c < 5; ++c) {
        qo[c][n] = a[c];
        qn[c][n] = b[c];
      }
    }
    double fo[5 * 8], fb[5 * 8];
    for (int c = 0; c < 5; ++c) {
      double xo[8], xn[8];
      for (int n = 0; n < nn; ++n) {
        xo[n] = jac[n] * qo[c][n];
        xn[n] = jac[n] * qn[c][n];
      }
      to_modal[cdim - 1](xo, &fo[c * nn]);
      to_modal[cdim - 1](xn, &fb[c * nn]);
    }
    const double *fo_p[GKYL_MAX_SPECIES] = {fo};
    double *fb_p[GKYL_MAX_SPECIES] = {fb};
    blends[cdim - 1](1, ncomp, has_energy, is_sr, sr_eos, jac, w, fo_p, fb_p, NULL, NULL);
    double qb[5][8];
    for (int c = 0; c < 5; ++c) {
      to_nodal[cdim - 1](&fb[c * nn], qb[c]);
      for (int n = 0; n < nn; ++n) {
        qb[c][n] /= jac[n];
      }
    }
    for (int n = 0; n < nn; ++n) {
      double smax = 0.0;
      for (int c = 0; c < 4; ++c) {
        smax = fmax(smax, fmax(fabs(qo[c][n]), fabs(qn[c][n])));
      }
      for (int c = 0; c < 4; ++c) {
        err_lin = fmax(err_lin, fabs(qb[c][n] - ((1.0 - w) * qo[c][n] + w * qn[c][n])) / smax);
      }
      const double q5[5] = {qb[0][n], qb[1][n], qb[2][n], qb[3][n], qb[4][n]};
      double s2 = q5[1] * q5[1] + q5[2] * q5[2] + q5[3] * q5[3];
      double tau_min = s2 / (sqrt(q5[0] * q5[0] + s2) + q5[0]);
      struct sr_euler_prim prim;
      sr_euler_prim_vars(&sr_eos[0], q5, &prim);
      bool good = q5[4] > tau_min && prim.theta > 0.0 && isfinite(prim.theta);
      num_bad += !good;
      if (isentropic && good) {
        // the energy of the first state kicked to the blended momentum
        double S[3] = {qo[1][n], qo[2][n], qo[3][n]}, tau = qo[4][n];
        double dSw[3] = {w * dS[0][n], w * dS[1][n], w * dS[2][n]};
        fluid_em_coupling_sr_kick(&sr_eos[0], true, qo[0][n], &tau, S, dSw);
        // the conserved state holds Theta to round-off times W^2/Theta (inputs that differ by
        // round-off, as these do through the transforms, move it by that much), the largest of
        // the two states and the blend
        double amp = 1.0 + prim.w * prim.w / prim.theta;
        for (int k = 0; k < 2; ++k) {
          const double(*q)[8] = k == 0 ? qo : qn;
          const double qk[5] = {q[0][n], q[1][n], q[2][n], q[3][n], q[4][n]};
          struct sr_euler_prim pk;
          sr_euler_prim_vars(&sr_eos[0], qk, &pk);
          amp = fmax(amp, 1.0 + pk.w * pk.w / pk.theta);
        }
        err_isen[e] = fmax(err_isen[e], fabs(q5[4] - tau) / (tau - tau_min) / amp);
        num_isen += 1;
        if (e == 0) {
          const double qa[5] = {qo[0][n], qo[1][n], qo[2][n], qo[3][n], qo[4][n]};
          struct sr_euler_prim pa;
          sr_euler_prim_vars(&sr_eos[0], qa, &pa);
          double gm1 = 5.0 / 3.0 - 1.0;
          double ratio = (prim.theta / pow(prim.rho, gm1)) / (pa.theta / pow(pa.rho, gm1));
          err_adiabat = fmax(err_adiabat, fabs(ratio - 1.0) / amp);
        }
      }
    }
  }
  TEST_CHECK(err_lin < 1.0e-13);
  TEST_MSG("D or the momentum off the linear blend by %.3e", err_lin);
  TEST_CHECK(num_bad == 0);
  TEST_MSG("%d blended states without a positive pressure", num_bad);
  TEST_CHECK(num_isen > 1000);
  // round-off times W^2/Theta: 2e-14 to 4e-14 for the ideal gas, RC and the Synge gas in two
  // velocity dimensions, 1.5e-13 for the Synge gas in one and three (its Bessel functions)
  for (int e = 0; e < SR_TEST_NUM_EOS; ++e) {
    TEST_CHECK(err_isen[e] < (e < 2 ? 1.0e-13 : 1.0e-12));
    TEST_MSG(
      "equation of state %d: energy off the isentrope by %.3e of the thermal energy times "
      "W^2/Theta",
      e, err_isen[e]
    );
  }
  TEST_CHECK(err_adiabat < 1.0e-14);
  TEST_MSG("ideal gas: Theta/rho^(gamma - 1) off by %.3e times W^2/Theta", err_adiabat);
}

TEST_LIST = {
  {"sr_node_solve", test_sr_node_solve},
  {"sr_newtonian_limit", test_sr_newtonian_limit},
  {"sr_exb_drift", test_sr_exb_drift},
  {"sr_kernel_1x", test_sr_kernel_1x},
  {"sr_kernel_2x", test_sr_kernel_2x},
  {"sr_kernel_3x", test_sr_kernel_3x},
  {"sr_split_eq", test_sr_split_eq},
  {"sr_step_kernel_1x", test_sr_step_kernel_1x},
  {"sr_step_kernel_2x", test_sr_step_kernel_2x},
  {"sr_step_kernel_3x", test_sr_step_kernel_3x},
  {"sr_blend", test_sr_blend},
  {"sr_updater", test_sr_updater_host},
  {"sr_updater_synge", test_sr_updater_synge_host},
#ifdef GKYL_HAVE_CUDA
  {"sr_updater_device", test_sr_updater_device},
  {"sr_updater_synge_device", test_sr_updater_synge_device},
#endif
  {NULL, NULL}
};

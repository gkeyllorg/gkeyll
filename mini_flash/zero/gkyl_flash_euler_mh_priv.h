#pragma once

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_flash_euler_mh.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wv_eqn.h>

#include <math.h>

// Number of Euler equations (= number of characteristic fields), with
// conserved variables Q = [rho, rho ux, rho uy, rho uz, E] and
// primitive variables V = [rho, ux, uy, uz, p].
#define FLASH_EULER_MH_NEQ 5
// Maximum number of waves returned by a wv_eqn Riemann solver.
#define FLASH_EULER_MH_MAX_WAVES 5

struct gkyl_flash_euler_mh {
  struct gkyl_rect_grid grid; // Finite-volume grid.
  struct gkyl_range local_ext; // Range the input/output and work arrays are defined on.
  const struct gkyl_wv_eqn *equation; // Euler equation object (acquired).
  double gas_gamma; // Adiabatic index.
  double cfl; // CFL number (< 1).
  bool entropy_fix; // Apply the Harten-Hyman entropy fix to the Roe solver.

  // Work arrays on local_ext.
  struct gkyl_array *face_states; // Traced primitive states at t^{n+1/2}:
  // [V_W (lower face), V_E (upper face)], 2*FLASH_EULER_MH_NEQ comps.
  struct gkyl_array *flux; // Godunov flux at each cell's lower face, FLASH_EULER_MH_NEQ comps.
};

// van Leer limiter applied to one characteristic slope. Returns the harmonic
// mean 2ab/(a+b) when a and b have the same sign, 0 otherwise. This is TVD.
static inline double
flash_euler_mh_limiter_van_leer(double a, double b)
{
  return a * b > 0.0 ? 2.0 * a * b / (a + b) : 0.0;
}

// Conserved to primitive variables.
static inline void
flash_euler_mh_cons_to_prim(
  double gas_gamma, const double q[FLASH_EULER_MH_NEQ], double v[FLASH_EULER_MH_NEQ]
)
{
  v[0] = q[0];
  v[1] = q[1] / q[0];
  v[2] = q[2] / q[0];
  v[3] = q[3] / q[0];
  v[4] = (gas_gamma - 1.0) * (q[4] - 0.5 * q[0] * (v[1] * v[1] + v[2] * v[2] + v[3] * v[3]));
}

// Primitive to conserved variables.
static inline void
flash_euler_mh_prim_to_cons(
  double gas_gamma, const double v[FLASH_EULER_MH_NEQ], double q[FLASH_EULER_MH_NEQ]
)
{
  q[0] = v[0];
  q[1] = v[0] * v[1];
  q[2] = v[0] * v[2];
  q[3] = v[0] * v[3];
  q[4] = v[4] / (gas_gamma - 1.0) + 0.5 * v[0] * (v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
}

// x-directed Euler flux of conserved state q.
static inline void
flash_euler_mh_flux(
  double gas_gamma, const double q[FLASH_EULER_MH_NEQ], double flux[FLASH_EULER_MH_NEQ]
)
{
  double v[FLASH_EULER_MH_NEQ];
  flash_euler_mh_cons_to_prim(gas_gamma, q, v);
  flux[0] = q[1];
  flux[1] = q[1] * v[1] + v[4];
  flux[2] = q[2] * v[1];
  flux[3] = q[3] * v[1];
  flux[4] = (q[4] + v[4]) * v[1];
}

// Eigensystem of the x-directed quasi-linear primitive Euler equations.
// Eigenvalues: lam = [u-c, u, u, u, u+c].
// lev[m]/rev[m] is m-th left/right eigenvector.
// Eigenvectors normalized so lev[m].rev[n] = delta_mn.
static inline void
flash_euler_mh_eigensystem(
  double gas_gamma, const double v[FLASH_EULER_MH_NEQ], double lam[FLASH_EULER_MH_NEQ],
  double lev[FLASH_EULER_MH_NEQ][FLASH_EULER_MH_NEQ],
  double rev[FLASH_EULER_MH_NEQ][FLASH_EULER_MH_NEQ]
)
{
  double rho = v[0], u = v[1];
  double c2 = gas_gamma * v[4] / rho, c = sqrt(c2);

  for (int m = 0; m < FLASH_EULER_MH_NEQ; ++m) {
    for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
      lev[m][k] = 0.0;
      rev[m][k] = 0.0;
    }
  }

  // Acoustic wave u-c.
  lam[0] = u - c;
  rev[0][0] = 1.0;
  rev[0][1] = -c / rho;
  rev[0][4] = c2;
  lev[0][1] = -0.5 * rho / c;
  lev[0][4] = 0.5 / c2;

  // Entropy wave u.
  lam[1] = u;
  rev[1][0] = 1.0;
  lev[1][0] = 1.0;
  lev[1][4] = -1.0 / c2;

  // Shear waves u (transverse velocities).
  lam[2] = u;
  rev[2][2] = 1.0;
  lev[2][2] = 1.0;
  lam[3] = u;
  rev[3][3] = 1.0;
  lev[3][3] = 1.0;

  // Acoustic wave u+c.
  lam[4] = u + c;
  rev[4][0] = 1.0;
  rev[4][1] = c / rho;
  rev[4][4] = c2;
  lev[4][1] = 0.5 * rho / c;
  lev[4][4] = 0.5 / c2;
}

// Characteristic tracing of cell-center primitive state v_c to its lower (W)
// and upper (E) faces at t^{n+1/2}, given neighbor states v_m (i-1) and
// v_p (i+1), with dtdx = dt/dx:
//   da_m   = vanLeer( l_m.(V_i - V_{i-1}), l_m.(V_{i+1} - V_i) )
//   V_E    = V_i + 1/2 sum_{lam_m > 0} ( 1 - dt/dx lam_m) da_m r_m
//   V_W    = V_i + 1/2 sum_{lam_m < 0} (-1 - dt/dx lam_m) da_m r_m
// If a traced state has non-positive density or pressure, that face falls
// back to V_i (first order).
static inline void
flash_euler_mh_char_trace(
  double gas_gamma, double dtdx, const double v_m[FLASH_EULER_MH_NEQ],
  const double v_c[FLASH_EULER_MH_NEQ], const double v_p[FLASH_EULER_MH_NEQ],
  double v_west[FLASH_EULER_MH_NEQ], double v_east[FLASH_EULER_MH_NEQ]
)
{
  double lam[FLASH_EULER_MH_NEQ], lev[FLASH_EULER_MH_NEQ][FLASH_EULER_MH_NEQ],
    rev[FLASH_EULER_MH_NEQ][FLASH_EULER_MH_NEQ];
  flash_euler_mh_eigensystem(gas_gamma, v_c, lam, lev, rev);

  for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
    v_west[k] = v_c[k];
    v_east[k] = v_c[k];
  }

  for (int m = 0; m < FLASH_EULER_MH_NEQ; ++m) {
    double a_lo = 0.0, a_up = 0.0;
    for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
      a_lo += lev[m][k] * (v_c[k] - v_m[k]);
      a_up += lev[m][k] * (v_p[k] - v_c[k]);
    }
    double da = flash_euler_mh_limiter_van_leer(a_lo, a_up);

    if (lam[m] > 0.0) {
      double fac = 0.5 * (1.0 - dtdx * lam[m]) * da;
      for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
        v_east[k] += fac * rev[m][k];
      }
    } else if (lam[m] < 0.0) {
      double fac = 0.5 * (-1.0 - dtdx * lam[m]) * da;
      for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
        v_west[k] += fac * rev[m][k];
      }
    }
  }

  if (!(v_west[0] > 0.0 && v_west[4] > 0.0)) {
    for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
      v_west[k] = v_c[k];
    }
  }
  if (!(v_east[0] > 0.0 && v_east[4] > 0.0)) {
    for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
      v_east[k] = v_c[k];
    }
  }
}

// x-velocity and sound speed of conserved state q. Returns false (u and c
// untouched) if the density or pressure is not positive.
static inline bool
flash_euler_mh_vel_sound_speed(
  double gas_gamma, const double q[FLASH_EULER_MH_NEQ], double *u, double *c
)
{
  double v[FLASH_EULER_MH_NEQ];
  flash_euler_mh_cons_to_prim(gas_gamma, q, v);
  if (!(v[0] > 0.0 && v[4] > 0.0)) {
    return false;
  }
  *u = v[1];
  *c = sqrt(gas_gamma * v[4] / v[0]);
  return true;
}

// Coefficient of an acoustic Roe wave with speed s in A^- dq, with the
// Harten-Hyman entropy fix: if the characteristic
// speeds on either side of the wave straddle zero (lam_l < 0 < lam_r, a
// transonic rarefaction), only the fraction beta = (lam_r - s)/(lam_r - lam_l)
// of the wave moves left, at speed lam_l. Otherwise min(s, 0).
static inline double
flash_euler_mh_entropy_fix_coeff(double lam_l, double lam_r, double s)
{
  if (lam_l < 0.0 && lam_r > 0.0) {
    return lam_l * (lam_r - s) / (lam_r - lam_l);
  }
  return fmin(s, 0.0);
}

// Left-going fluctuation A^- dq from the waves of Gkeyll's Euler Roe solver
// (wave_roe: [u-c, u (contact and shear lumped), u+c]) with the Harten-Hyman
// entropy fix on the two acoustic waves. The intermediate states are
// q1 = ql + W_0 and q2 = qr - W_2. If an intermediate state has non-positive
// density or pressure, the adjacent wave is left unmodified.
static inline void
flash_euler_mh_roe_entropy_fix_amdq(
  double gas_gamma, const double ql[FLASH_EULER_MH_NEQ], const double qr[FLASH_EULER_MH_NEQ],
  const double *waves, const double *speeds, double amdq[FLASH_EULER_MH_NEQ]
)
{
  const double *w0 = &waves[0], *w1 = &waves[FLASH_EULER_MH_NEQ],
               *w2 = &waves[2 * FLASH_EULER_MH_NEQ];
  double q1[FLASH_EULER_MH_NEQ], q2[FLASH_EULER_MH_NEQ];
  for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
    q1[k] = ql[k] + w0[k];
    q2[k] = qr[k] - w2[k];
  }

  double fac0 = fmin(speeds[0], 0.0), fac1 = fmin(speeds[1], 0.0), fac2 = fmin(speeds[2], 0.0);
  double ul, cl, u1, c1, u2, c2, ur, cr;
  if (flash_euler_mh_vel_sound_speed(gas_gamma, ql, &ul, &cl) &&
      flash_euler_mh_vel_sound_speed(gas_gamma, q1, &u1, &c1)) {
    fac0 = flash_euler_mh_entropy_fix_coeff(ul - cl, u1 - c1, speeds[0]);
  }
  if (flash_euler_mh_vel_sound_speed(gas_gamma, q2, &u2, &c2) &&
      flash_euler_mh_vel_sound_speed(gas_gamma, qr, &ur, &cr)) {
    fac2 = flash_euler_mh_entropy_fix_coeff(u2 + c2, ur + cr, speeds[2]);
  }

  for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
    amdq[k] = fac0 * w0[k] + fac1 * w1[k] + fac2 * w2[k];
  }
}

// Godunov flux at a face from traced primitive states vl (left) and vr (right),
// using the equation object's Riemann solver: F = F(q_l) + A^- dq. If
// entropy_fix is true, the equation's solver must be Roe, and A^- dq gets the
// Harten-Hyman entropy fix.
static inline void
flash_euler_mh_riemann_flux(
  const struct gkyl_wv_eqn *eqn, double gas_gamma, bool entropy_fix,
  const double vl[FLASH_EULER_MH_NEQ], const double vr[FLASH_EULER_MH_NEQ],
  double flux[FLASH_EULER_MH_NEQ]
)
{
  double ql[FLASH_EULER_MH_NEQ], qr[FLASH_EULER_MH_NEQ], delta[FLASH_EULER_MH_NEQ];
  flash_euler_mh_prim_to_cons(gas_gamma, vl, ql);
  flash_euler_mh_prim_to_cons(gas_gamma, vr, qr);
  for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
    delta[k] = qr[k] - ql[k];
  }

  // phi > 0 flags both states as outside any embedded boundary.
  double waves[FLASH_EULER_MH_MAX_WAVES * FLASH_EULER_MH_NEQ], speeds[FLASH_EULER_MH_MAX_WAVES];
  double amdq[FLASH_EULER_MH_NEQ], apdq[FLASH_EULER_MH_NEQ];
  eqn->waves_func(eqn, GKYL_WV_HIGH_ORDER_FLUX, delta, ql, qr, 1.0, 1.0, waves, speeds);
  if (entropy_fix) {
    flash_euler_mh_roe_entropy_fix_amdq(gas_gamma, ql, qr, waves, speeds, amdq);
  } else {
    eqn->qfluct_func(eqn, GKYL_WV_HIGH_ORDER_FLUX, ql, qr, 1.0, 1.0, waves, speeds, amdq, apdq);
  }

  flash_euler_mh_flux(gas_gamma, ql, flux);
  for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
    flux[k] += amdq[k];
  }
}

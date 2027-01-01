#pragma once

// Source terms of the ten-moment equations at a point. The state is [rho, rho u, P] with the
// second moment P_ij = p_ij + rho u_i u_j and the pressure tensor p. We store the six components
// of a symmetric tensor in the order (11, 12, 13, 22, 23, 33).

#include <math.h>

#include <gkyl_util.h>

/**
 * Compute the rotation R of the time-centered gyration of a momentum about w = qbym B. The
 * implicit-midpoint step (M_new - M_old)/dt = (M_new + M_old)/2 x w gives M_new = R M_old with
 * R = [(1 - h^2) I - dt [w x] + (dt^2/2) w w^T]/(1 + h^2) and h = |w| dt/2. R rotates by the
 * angle 2 atan(h) about -w.
 *
 * @param qbym Charge to mass ratio.
 * @param B Magnetic field.
 * @param dt Time step.
 * @param R Rotation matrix (output).
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_gyration_rotation(double qbym, const double *B, double dt, double R[3][3])
{
  double w[3] = {qbym * B[0], qbym * B[1], qbym * B[2]};
  double h2 = 0.25 * dt * dt * (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
  double c0 = (1.0 - h2) / (1.0 + h2), c1 = dt / (1.0 + h2), c2 = 0.5 * dt * dt / (1.0 + h2);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      R[i][j] = (i == j ? c0 : 0.0) + c2 * w[i] * w[j];
    }
  }
  // - dt [w x]/(1 + h^2), with [w x] v = w x v.
  R[0][1] += c1 * w[2];
  R[0][2] -= c1 * w[1];
  R[1][0] -= c1 * w[2];
  R[1][2] += c1 * w[0];
  R[2][0] += c1 * w[1];
  R[2][1] -= c1 * w[0];
}

/**
 * Apply the pressure-tensor source of one step at a point. The pressure tensor turns in the
 * magnetic field and relaxes to its isotropic part.
 *
 * The rotation is the congruence p -> R p R^T with the rotation R of
 * gkyl_ten_moment_frame_gyration_rotation, which the implicit fluid-field solve applies to the
 * momentum. The velocities of a fluid element change by R and a common shift for any electric
 * field, so R p R^T is the exact transformation of the thermal spread. It keeps p positive
 * definite and keeps its trace.
 *
 * The relaxation integrates dp/dt = -nu (p - pbar I) exactly with pbar = tr(p)/3 and the rate
 * nu = nu0 sqrt(pbar/rho) at the start of the step. The result pbar I + exp(-nu dt) (p - pbar I)
 * is a convex combination of positive definite tensors with the same trace. The rotation and the
 * relaxation commute.
 *
 * @param qbym Charge to mass ratio. A neutral fluid (0) has no rotation.
 * @param B Magnetic field.
 * @param nu0 Relaxation rate per thermal speed. A value of 0 gives no relaxation.
 * @param dt Time step.
 * @param rho Density, which must be positive.
 * @param p Pressure tensor (11, 12, 13, 22, 23, 33) at the start of the step. On output, the
 *   pressure tensor at the end of the step.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_pressure_turn_relax(
  double qbym, const double *B, double nu0, double dt, double rho, double *p
)
{
  double pm[3][3] = {{p[0], p[1], p[2]}, {p[1], p[3], p[4]}, {p[2], p[4], p[5]}};

  // R of the time-centered gyration.
  double R[3][3];
  gkyl_ten_moment_frame_gyration_rotation(qbym, B, dt, R);

  // R p R^T.
  double rp[3][3], pr[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      rp[i][j] = R[i][0] * pm[0][j] + R[i][1] * pm[1][j] + R[i][2] * pm[2][j];
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      pr[i][j] = rp[i][0] * R[j][0] + rp[i][1] * R[j][1] + rp[i][2] * R[j][2];
    }
  }

  // Relaxation to the isotropic part, at the rate of the start of the step.
  double pbar = (pm[0][0] + pm[1][1] + pm[2][2]) / 3.0;
  double fac = nu0 > 0.0 ? exp(-nu0 * sqrt(fmax(pbar, 0.0) / rho) * dt) : 1.0;
  double pbar_rot = (pr[0][0] + pr[1][1] + pr[2][2]) / 3.0;

  p[0] = pbar_rot + fac * (pr[0][0] - pbar_rot);
  p[1] = fac * pr[0][1];
  p[2] = fac * pr[0][2];
  p[3] = pbar_rot + fac * (pr[1][1] - pbar_rot);
  p[4] = fac * pr[1][2];
  p[5] = pbar_rot + fac * (pr[2][2] - pbar_rot);
}

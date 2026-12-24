#pragma once

// The ten-moment equations at a point and at a face, in the frame of the face (unit normal, first
// tangent, second tangent), shared by the finite-volume equation object (wv_ten_moment) and the DG
// updaters. The state is [rho, rho u, P] with P_ij = p_ij + rho u_i u_j the second moment and p the
// (thermal) pressure tensor, its six components in the order (11, 12, 13, 22, 23, 33):
//
//   [rho, rho u_n, rho u_1, rho u_2, P_nn, P_n1, P_n2, P_11, P_12, P_22],
//
// and the flux through the face is the flux along the normal. The functions are static inline and
// GKYL_CU_DH.
//
// The system has the characteristic speeds u_n -+ sqrt(p_nn/rho) (each twice), u_n -+
// sqrt(3 p_nn/rho) and u_n (four times). The characteristic decomposition and the Roe solver work in
// the primitive variables [rho, u, p], in which the left and right eigenvectors are simple; the
// jumps of the conserved variables go through phi'^-1 and the waves back through phi'
// (gkyl_ten_moment_frame_mul_phi_prime), phi the map from the primitive to the conserved variables
// at the average state. The admissible set is rho > 0 with p positive definite, a convex cone in
// the conserved variables; its margin gkyl_ten_moment_frame_pressure_min_eig, the smallest
// eigenvalue of p, is concave there.

#include <math.h>

#include <gkyl_util.h>
#include <gkyl_wv_ten_moment.h>

// Number of components of the state.
#define GKYL_TEN_MOMENT_FRAME_NUM_EQN 10
// Number of waves of the Roe solver (the repeated speeds share a wave).
#define GKYL_TEN_MOMENT_FRAME_NUM_ROE_WAVES 5

// Eigensystem of the flux Jacobian at a state, or at the Roe average of two states.
struct gkyl_ten_moment_frame_eig {
  double rho; // Density.
  double u[3]; // Velocity in the frame.
  double p[6]; // Pressure tensor in the frame (11, 12, 13, 22, 23, 33).
};

/**
 * Primitive variables [rho, u, p] of a state.
 *
 * @param q State.
 * @param v On output, the primitive variables.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_prim(const double *q, double *v)
{
  v[0] = q[0];
  v[1] = q[1] / q[0];
  v[2] = q[2] / q[0];
  v[3] = q[3] / q[0];
  v[4] = q[4] - (q[1] * q[1]) / q[0];
  v[5] = q[5] - (q[1] * q[2]) / q[0];
  v[6] = q[6] - (q[1] * q[3]) / q[0];
  v[7] = q[7] - (q[2] * q[2]) / q[0];
  v[8] = q[8] - (q[2] * q[3]) / q[0];
  v[9] = q[9] - (q[3] * q[3]) / q[0];
}

/**
 * Flux of a state along the normal of the frame.
 *
 * @param q State in the frame.
 * @param flux On output, the flux.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_flux(const double *q, double *flux)
{
  double v[10];
  gkyl_ten_moment_frame_prim(q, v);

  flux[0] = q[1]; // rho*u
  flux[1] = q[4]; // Pxx
  flux[2] = q[5]; // Pxy
  flux[3] = q[6]; // Pxz
  flux[4] = v[0] * v[1] * v[1] * v[1] + 3 * v[1] * v[4]; // rho u^3 + 3*u*Pxx
  flux[5] =
    v[0] * v[1] * v[1] * v[2] + 2 * v[1] * v[5] + v[2] * v[4]; // rho*u^2*v + 2*u*Pxy + v*Pxx
  flux[6] =
    v[0] * v[1] * v[1] * v[3] + 2 * v[1] * v[6] + v[3] * v[4]; // rho*u^2*w + 2*u*Pxz + w*Pxx
  flux[7] =
    v[0] * v[1] * v[2] * v[2] + 2 * v[2] * v[5] + v[1] * v[7]; // rho*u*v^2 + 2*v*Pxy + u*Pyy
  flux[8] = v[0] * v[1] * v[2] * v[3] + v[1] * v[8] + v[2] * v[6] +
            v[3] * v[5]; // rho*u*v*w + u*Pyz + v*Pxz + w*Pxy
  flux[9] =
    v[0] * v[1] * v[3] * v[3] + 2 * v[3] * v[6] + v[1] * v[9]; // rho*u*w^2 + 2*w*Pxz + u*Pzz
}

/**
 * Flux of a state along a direction n of space (not necessarily a unit vector), n_i F^i with F^i
 * the flux along the axis i (that of gkyl_ten_moment_frame_flux in a frame whose normal is the
 * axis): n_i rho u_i, n_i P_ij and n_i Q_ijk, with Q_ijk = rho u_i u_j u_k + u_i p_jk + u_j p_ik +
 * u_k p_ij the third moment of the closure (no heat flux).
 *
 * @param n Direction.
 * @param q State.
 * @param flux On output, the flux.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_dir_flux(const double *n, const double *q, double *flux)
{
  double v[10];
  gkyl_ten_moment_frame_prim(q, v);
  const double *u = &v[1];
  // Components (0-based) of the symmetric tensors in the state of the axes i, j (0-based).
  const int tidx[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};
  double un = n[0] * u[0] + n[1] * u[1] + n[2] * u[2];
  // n_i p_ij.
  double pn[3];
  for (int j = 0; j < 3; ++j) {
    pn[j] = n[0] * v[tidx[0][j]] + n[1] * v[tidx[1][j]] + n[2] * v[tidx[2][j]];
  }

  flux[0] = n[0] * q[1] + n[1] * q[2] + n[2] * q[3];
  for (int j = 0; j < 3; ++j) {
    flux[1 + j] = n[0] * q[tidx[0][j]] + n[1] * q[tidx[1][j]] + n[2] * q[tidx[2][j]];
  }
  for (int j = 0; j < 3; ++j) {
    for (int k = j; k < 3; ++k) {
      flux[tidx[j][k]] = q[0] * un * u[j] * u[k] + un * v[tidx[j][k]] + u[j] * pn[k] + u[k] * pn[j];
    }
  }
}

/**
 * Largest absolute characteristic speed along the normal of the frame, |u_n| + sqrt(3 p_nn/rho).
 *
 * @param q State in the frame.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_ten_moment_frame_max_abs_speed(const double *q)
{
  double u = q[1] / q[0];
  double p11 = q[4] - q[0] * u * u;
  return fabs(u) + sqrt(3.0 * p11 / q[0]);
}

/**
 * Rotate a state to the frame of a face: the momentum is a vector and P a symmetric tensor.
 *
 * @param tau1 First tangent.
 * @param tau2 Second tangent.
 * @param norm Normal.
 * @param qglobal State in the global frame.
 * @param qlocal On output, the state in the frame of the face.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_rot_to_local(
  const double *tau1, const double *tau2, const double *norm, const double *GKYL_RESTRICT qglobal,
  double *GKYL_RESTRICT qlocal
)
{
  // Mass density is a scalar
  qlocal[0] = qglobal[0];
  // Rotate momentum to local coordinates
  qlocal[1] = qglobal[1] * norm[0] + qglobal[2] * norm[1] + qglobal[3] * norm[2];
  qlocal[2] = qglobal[1] * tau1[0] + qglobal[2] * tau1[1] + qglobal[3] * tau1[2];
  qlocal[3] = qglobal[1] * tau2[0] + qglobal[2] * tau2[1] + qglobal[3] * tau2[2];

  // temp arrays to store rotated column vectors
  double r1[3], r2[3], r3[3];
  r1[0] = qglobal[4] * norm[0] + qglobal[5] * norm[1] + qglobal[6] * norm[2];
  r1[1] = qglobal[4] * tau1[0] + qglobal[5] * tau1[1] + qglobal[6] * tau1[2];
  r1[2] = qglobal[4] * tau2[0] + qglobal[5] * tau2[1] + qglobal[6] * tau2[2];

  r2[0] = qglobal[5] * norm[0] + qglobal[7] * norm[1] + qglobal[8] * norm[2];
  r2[1] = qglobal[5] * tau1[0] + qglobal[7] * tau1[1] + qglobal[8] * tau1[2];
  r2[2] = qglobal[5] * tau2[0] + qglobal[7] * tau2[1] + qglobal[8] * tau2[2];

  r3[0] = qglobal[6] * norm[0] + qglobal[8] * norm[1] + qglobal[9] * norm[2];
  r3[1] = qglobal[6] * tau1[0] + qglobal[8] * tau1[1] + qglobal[9] * tau1[2];
  r3[2] = qglobal[6] * tau2[0] + qglobal[8] * tau2[1] + qglobal[9] * tau2[2];

  // temp arrays to store rotated row vectors
  double v1[3], v2[3], v3[3];
  v1[0] = r1[0] * norm[0] + r2[0] * norm[1] + r3[0] * norm[2];
  v1[1] = r1[0] * tau1[0] + r2[0] * tau1[1] + r3[0] * tau1[2];
  v1[2] = r1[0] * tau2[0] + r2[0] * tau2[1] + r3[0] * tau2[2];

  v2[0] = r1[1] * norm[0] + r2[1] * norm[1] + r3[1] * norm[2];
  v2[1] = r1[1] * tau1[0] + r2[1] * tau1[1] + r3[1] * tau1[2];
  v2[2] = r1[1] * tau2[0] + r2[1] * tau2[1] + r3[1] * tau2[2];

  v3[0] = r1[2] * norm[0] + r2[2] * norm[1] + r3[2] * norm[2];
  v3[1] = r1[2] * tau1[0] + r2[2] * tau1[1] + r3[2] * tau1[2];
  v3[2] = r1[2] * tau2[0] + r2[2] * tau2[1] + r3[2] * tau2[2];

  qlocal[4] = v1[0];
  qlocal[5] = v1[1];
  qlocal[6] = v1[2];
  qlocal[7] = v2[1];
  qlocal[8] = v2[2];
  qlocal[9] = v3[2];
}

/**
 * Rotate a state from the frame of a face back to the global frame.
 *
 * @param tau1 First tangent.
 * @param tau2 Second tangent.
 * @param norm Normal.
 * @param qlocal State in the frame of the face.
 * @param qglobal On output, the state in the global frame.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_rot_to_global(
  const double *tau1, const double *tau2, const double *norm, const double *GKYL_RESTRICT qlocal,
  double *GKYL_RESTRICT qglobal
)
{
  // Mass density is a scalar
  qglobal[0] = qlocal[0];
  // Rotate momentum back to global coordinates
  qglobal[1] = qlocal[1] * norm[0] + qlocal[2] * tau1[0] + qlocal[3] * tau2[0];
  qglobal[2] = qlocal[1] * norm[1] + qlocal[2] * tau1[1] + qlocal[3] * tau2[1];
  qglobal[3] = qlocal[1] * norm[2] + qlocal[2] * tau1[2] + qlocal[3] * tau2[2];

  // temp arrays to store rotated column vectors
  double r1[3], r2[3], r3[3];
  r1[0] = qlocal[4] * norm[0] + qlocal[5] * tau1[0] + qlocal[6] * tau2[0];
  r1[1] = qlocal[4] * norm[1] + qlocal[5] * tau1[1] + qlocal[6] * tau2[1];
  r1[2] = qlocal[4] * norm[2] + qlocal[5] * tau1[2] + qlocal[6] * tau2[2];

  r2[0] = qlocal[5] * norm[0] + qlocal[7] * tau1[0] + qlocal[8] * tau2[0];
  r2[1] = qlocal[5] * norm[1] + qlocal[7] * tau1[1] + qlocal[8] * tau2[1];
  r2[2] = qlocal[5] * norm[2] + qlocal[7] * tau1[2] + qlocal[8] * tau2[2];

  r3[0] = qlocal[6] * norm[0] + qlocal[8] * tau1[0] + qlocal[9] * tau2[0];
  r3[1] = qlocal[6] * norm[1] + qlocal[8] * tau1[1] + qlocal[9] * tau2[1];
  r3[2] = qlocal[6] * norm[2] + qlocal[8] * tau1[2] + qlocal[9] * tau2[2];

  // temp arrays to store rotated row vectors
  double v1[3], v2[3], v3[3];
  v1[0] = r1[0] * norm[0] + r2[0] * tau1[0] + r3[0] * tau2[0];
  v1[1] = r1[0] * norm[1] + r2[0] * tau1[1] + r3[0] * tau2[1];
  v1[2] = r1[0] * norm[2] + r2[0] * tau1[2] + r3[0] * tau2[2];

  v2[0] = r1[1] * norm[0] + r2[1] * tau1[0] + r3[1] * tau2[0];
  v2[1] = r1[1] * norm[1] + r2[1] * tau1[1] + r3[1] * tau2[1];
  v2[2] = r1[1] * norm[2] + r2[1] * tau1[2] + r3[1] * tau2[2];

  v3[0] = r1[2] * norm[0] + r2[2] * tau1[0] + r3[2] * tau2[0];
  v3[1] = r1[2] * norm[1] + r2[2] * tau1[1] + r3[2] * tau2[1];
  v3[2] = r1[2] * norm[2] + r2[2] * tau1[2] + r3[2] * tau2[2];

  // Rotate pressure tensor back to local coordinates
  qglobal[4] = v1[0];
  qglobal[5] = v1[1];
  qglobal[6] = v1[2];
  qglobal[7] = v2[1];
  qglobal[8] = v2[2];
  qglobal[9] = v3[2];
}

/**
 * Eigensystem at the Roe average of two states in the frame: the density sqrt(rho_l rho_r), the
 * sqrt(rho)-weighted velocity and the pressure tensor of the Roe linearization of the ten-moment
 * equations (the sqrt(rho)-weighted average with the weights crossed, plus
 * rho_l rho_r/(sqrt(rho_l) + sqrt(rho_r))^2 (u_r - u_l)_i (u_r - u_l)_j / 3).
 *
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param eig On output, the eigensystem.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_eig_roe(
  const double *ql, const double *qr, struct gkyl_ten_moment_frame_eig *eig
)
{
  double vl[10], vr[10];
  gkyl_ten_moment_frame_prim(ql, vl);
  gkyl_ten_moment_frame_prim(qr, vr);

  // compute Roe averages
  double sqrl = sqrt(vl[0]), sqrr = sqrt(vr[0]);
  double sqr1 = 1 / (sqrl + sqrr);

  double p0 = sqrl * sqrr;
  double p2s1 = (p0 * sqr1) * (p0 * sqr1);

  eig->rho = p0;
  eig->u[0] = (sqrl * vl[1] + sqrr * vr[1]) * sqr1;
  eig->u[1] = (sqrl * vl[2] + sqrr * vr[2]) * sqr1;
  eig->u[2] = (sqrl * vl[3] + sqrr * vr[3]) * sqr1;
  eig->p[0] =
    (sqrr * vl[4] + sqrl * vr[4]) * sqr1 + 1.0 / 3.0 * p2s1 * (vr[1] - vl[1]) * (vr[1] - vl[1]);
  eig->p[1] =
    (sqrr * vl[5] + sqrl * vr[5]) * sqr1 + 1.0 / 3.0 * p2s1 * (vr[1] - vl[1]) * (vr[2] - vl[2]);
  eig->p[2] =
    (sqrr * vl[6] + sqrl * vr[6]) * sqr1 + 1.0 / 3.0 * p2s1 * (vr[1] - vl[1]) * (vr[3] - vl[3]);
  eig->p[3] =
    (sqrr * vl[7] + sqrl * vr[7]) * sqr1 + 1.0 / 3.0 * p2s1 * (vr[2] - vl[2]) * (vr[2] - vl[2]);
  eig->p[4] =
    (sqrr * vl[8] + sqrl * vr[8]) * sqr1 + 1.0 / 3.0 * p2s1 * (vr[2] - vl[2]) * (vr[3] - vl[3]);
  eig->p[5] =
    (sqrr * vl[9] + sqrl * vr[9]) * sqr1 + 1.0 / 3.0 * p2s1 * (vr[3] - vl[3]) * (vr[3] - vl[3]);
}

/**
 * Eigensystem at a state in the frame.
 *
 * @param q State in the frame (rho > 0).
 * @param eig On output, the eigensystem.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_eig_state(const double *q, struct gkyl_ten_moment_frame_eig *eig)
{
  double v[10];
  gkyl_ten_moment_frame_prim(q, v);
  eig->rho = v[0];
  for (int i = 0; i < 3; ++i) {
    eig->u[i] = v[1 + i];
  }
  for (int i = 0; i < 6; ++i) {
    eig->p[i] = v[4 + i];
  }
}

/**
 * Multiply a vector of the primitive variables by phi', the Jacobian of the conserved variables
 * with respect to [rho, u/sqrt-free scaling, p] at the average state: w[1..3] are velocity jumps
 * times rho (the form of the eigenvectors of the Roe solver).
 *
 * @param p0 Density of the average state.
 * @param u1 First velocity component of the average state.
 * @param u2 Second velocity component of the average state.
 * @param u3 Third velocity component of the average state.
 * @param w Vector of the primitive variables.
 * @param out On output, phi' w.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_mul_phi_prime(
  double p0, double u1, double u2, double u3, const double w[10], double out[10]
)
{
  out[0] = w[0];
  out[1] = w[0] * u1 + w[1] * p0;
  out[2] = w[0] * u2 + w[2] * p0;
  out[3] = w[0] * u3 + w[3] * p0;
  out[4] = w[0] * (u1 * u1) + 2 * w[1] * p0 * u1 + w[4];
  out[5] = w[0] * u1 * u2 + w[1] * p0 * u2 + w[2] * p0 * u1 + w[5];
  out[6] = w[0] * u1 * u3 + w[1] * p0 * u3 + w[3] * p0 * u1 + w[6];
  out[7] = w[0] * (u2 * u2) + 2 * w[2] * p0 * u2 + w[7];
  out[8] = w[0] * u2 * u3 + w[2] * p0 * u3 + w[3] * p0 * u2 + w[8];
  out[9] = w[0] * (u3 * u3) + 2 * w[3] * p0 * u3 + w[9];
}

/**
 * Amplitudes of the ten characteristic fields of a jump of the conserved variables at an
 * eigensystem: the left eigenvectors applied to phi'^-1 delta. The fields are those of the speeds
 * of gkyl_ten_moment_frame_char_speeds, in the same order.
 *
 * @param eig Eigensystem (p_nn > 0).
 * @param delta Jump of the conserved variables in the frame.
 * @param amp On output, the amplitudes.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_char_amp(
  const struct gkyl_ten_moment_frame_eig *eig, const double *delta, double *amp
)
{
  double p0 = eig->rho, u1 = eig->u[0], u2 = eig->u[1], u3 = eig->u[2];
  double p11 = eig->p[0], p12 = eig->p[1], p13 = eig->p[2], p22 = eig->p[3], p23 = eig->p[4],
         p33 = eig->p[5];

  double phiDelta[10];

  // pre-multiply jump (delta) by phiPrime inverse: we do this as
  // jumps are in conserved variables, while left eigenvectors used
  // below are computed from primitive variables
  phiDelta[0] = delta[0];
  phiDelta[1] = delta[1] / p0 - (1.0 * delta[0] * u1) / p0;
  phiDelta[2] = delta[2] / p0 - (1.0 * delta[0] * u2) / p0;
  phiDelta[3] = delta[3] / p0 - (1.0 * delta[0] * u3) / p0;
  phiDelta[4] = delta[0] * (u1 * u1) - 2.0 * delta[1] * u1 + delta[4];
  phiDelta[5] = delta[0] * u1 * u2 - 1.0 * delta[1] * u2 - 1.0 * delta[2] * u1 + delta[5];
  phiDelta[6] = delta[0] * u1 * u3 - 1.0 * delta[1] * u3 - 1.0 * delta[3] * u1 + delta[6];
  phiDelta[7] = delta[0] * (u2 * u2) - 2.0 * delta[2] * u2 + delta[7];
  phiDelta[8] = delta[0] * u2 * u3 - 1.0 * delta[2] * u3 - 1.0 * delta[3] * u2 + delta[8];
  phiDelta[9] = delta[0] * (u3 * u3) - 2.0 * delta[3] * u3 + delta[9];

  // predefine some constants
  double p11sq = (p11) * (p11), p12sq = (p12) * (p12), p13sq = (p13) * (p13),
         p11th = sqrt(p11 * p11 * p11);
  double sqp0 = sqrt(p0), sqp11 = sqrt(p11);

  // project jumps on left eigenvectors [Gen from Maxima]
  amp[0] = (0.5 * phiDelta[1] * sqp0 * sqp11 * p12) / p11sq - (0.5 * phiDelta[4] * p12) / p11sq -
           (0.5 * phiDelta[2] * sqp0) / sqp11 + (0.5 * phiDelta[5]) / p11;
  amp[1] = (0.5 * phiDelta[1] * sqp0 * p13) / p11th - (0.5 * phiDelta[4] * p13) / p11sq -
           (0.5 * phiDelta[3] * sqp0) / sqp11 + (0.5 * phiDelta[6]) / p11;
  amp[2] = (-(0.5 * phiDelta[1] * sqp0 * sqp11 * p12) / p11sq) - (0.5 * phiDelta[4] * p12) / p11sq +
           (0.5 * phiDelta[2] * sqp0) / sqp11 + (0.5 * phiDelta[5]) / p11;
  amp[3] = (-(0.5 * phiDelta[1] * sqp0 * p13) / p11th) - (0.5 * phiDelta[4] * p13) / p11sq +
           (0.5 * phiDelta[3] * sqp0) / sqp11 + (0.5 * phiDelta[6]) / p11;
  amp[4] = (0.16666666666666666667 * phiDelta[4]) / p11sq -
           (0.2886751345948129 * phiDelta[1] * sqp0) / p11th;
  amp[5] = (0.2886751345948129 * phiDelta[1] * sqp0) / p11th +
           (0.16666666666666666667 * phiDelta[4]) / p11sq;
  amp[6] = phiDelta[0] - (0.3333333333333333333 * phiDelta[4] * p0) / p11;
  amp[7] = (-(0.3333333333333333333 * phiDelta[4] * p11 * p22) / p11sq) +
           (1.333333333333333333 * phiDelta[4] * p12sq) / p11sq - (2.0 * phiDelta[5] * p12) / p11 +
           phiDelta[7];
  amp[8] = (-(0.3333333333333333333 * phiDelta[4] * p11 * p23) / p11sq) +
           (1.333333333333333333 * phiDelta[4] * p12 * p13) / p11sq -
           (1.0 * phiDelta[5] * p13) / p11 - (1.0 * phiDelta[6] * p12) / p11 + phiDelta[8];
  amp[9] = (-(0.3333333333333333333 * phiDelta[4] * p11 * p33) / p11sq) +
           (1.333333333333333333 * phiDelta[4] * p13sq) / p11sq - (2.0 * phiDelta[6] * p13) / p11 +
           phiDelta[9];
}

/**
 * Speeds of the ten characteristic fields at an eigensystem: u_n - c1 (twice), u_n + c1 (twice),
 * u_n - c2, u_n + c2 and u_n (four times), c1 = sqrt(p_nn/rho) and c2 = sqrt(3 p_nn/rho).
 *
 * @param eig Eigensystem.
 * @param s On output, the speeds.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_char_speeds(const struct gkyl_ten_moment_frame_eig *eig, double *s)
{
  double u = eig->u[0], c1 = sqrt(eig->p[0] / eig->rho), c2 = sqrt(3 * eig->p[0] / eig->rho);
  s[0] = s[1] = u - c1;
  s[2] = s[3] = u + c1;
  s[4] = u - c2;
  s[5] = u + c2;
  s[6] = s[7] = s[8] = s[9] = u;
}

/**
 * The parts of the five Roe waves, in the primitive variables, of the amplitudes of the ten
 * characteristic fields: the waves of the pairs of repeated speeds and of the four contact fields
 * add their amplitudes.
 *
 * @param eig Eigensystem.
 * @param amp Amplitudes of the ten fields.
 * @param wv On output, five vectors of the primitive variables (10 values each).
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_prim_waves(
  const struct gkyl_ten_moment_frame_eig *eig, const double *amp, double wv[5][10]
)
{
  double p0 = eig->rho;
  double p11 = eig->p[0], p12 = eig->p[1], p13 = eig->p[2], p22 = eig->p[3], p23 = eig->p[4],
         p33 = eig->p[5];
  double p11sq = (p11) * (p11), p12sq = (p12) * (p12), p13sq = (p13) * (p13),
         p11th = sqrt(p11 * p11 * p11);
  double sqp0 = sqrt(p0), sqp11 = sqrt(p11);

  // Wave 1: (ev 1 and 2 are repeated)
  wv[0][0] = 0.0;
  wv[0][1] = 0.0;
  wv[0][2] = -(1.0 * amp[0] * sqp11) / sqp0;
  wv[0][3] = -(1.0 * amp[1] * sqp11) / sqp0;
  wv[0][4] = 0.0;
  wv[0][5] = amp[0] * p11;
  wv[0][6] = amp[1] * p11;
  wv[0][7] = 2.0 * amp[0] * p12;
  wv[0][8] = amp[0] * p13 + amp[1] * p12;
  wv[0][9] = 2.0 * amp[1] * p13;

  // Wave 2: (ev 3 and 4 are repeated)
  wv[1][0] = 0.0;
  wv[1][1] = 0.0;
  wv[1][2] = (amp[2] * sqp11) / sqp0;
  wv[1][3] = (amp[3] * sqp11) / sqp0;
  wv[1][4] = 0.0;
  wv[1][5] = amp[2] * p11;
  wv[1][6] = amp[3] * p11;
  wv[1][7] = 2.0 * amp[2] * p12;
  wv[1][8] = amp[2] * p13 + amp[3] * p12;
  wv[1][9] = 2.0 * amp[3] * p13;

  // Wave 3 (ev 5)
  wv[2][0] = amp[4] * p0 * p11;
  wv[2][1] = -(1.732050807568877 * amp[4] * p11th) / sqp0;
  wv[2][2] = -(1.732050807568877 * amp[4] * sqp11 * p12) / sqp0;
  wv[2][3] = -(1.732050807568877 * amp[4] * sqp11 * p13) / sqp0;
  wv[2][4] = 3.0 * amp[4] * p11sq;
  wv[2][5] = 3.0 * amp[4] * p11 * p12;
  wv[2][6] = 3.0 * amp[4] * p11 * p13;
  wv[2][7] = amp[4] * p11 * p22 + 2.0 * amp[4] * p12sq;
  wv[2][8] = amp[4] * p11 * p23 + 2.0 * amp[4] * p12 * p13;
  wv[2][9] = amp[4] * p11 * p33 + 2.0 * amp[4] * p13sq;

  // Wave 4 (ev 6)
  wv[3][0] = amp[5] * p0 * p11;
  wv[3][1] = (1.732050807568877 * amp[5] * p11th) / sqp0;
  wv[3][2] = (1.732050807568877 * amp[5] * sqp11 * p12) / sqp0;
  wv[3][3] = (1.732050807568877 * amp[5] * sqp11 * p13) / sqp0;
  wv[3][4] = 3.0 * amp[5] * p11sq;
  wv[3][5] = 3.0 * amp[5] * p11 * p12;
  wv[3][6] = 3.0 * amp[5] * p11 * p13;
  wv[3][7] = amp[5] * p11 * p22 + 2.0 * amp[5] * p12sq;
  wv[3][8] = amp[5] * p11 * p23 + 2.0 * amp[5] * p12 * p13;
  wv[3][9] = amp[5] * p11 * p33 + 2.0 * amp[5] * p13sq;

  // Wave 5: (ev 7, 8, 9, 10 are repeated)
  wv[4][0] = amp[6];
  wv[4][1] = 0.0;
  wv[4][2] = 0.0;
  wv[4][3] = 0.0;
  wv[4][4] = 0.0;
  wv[4][5] = 0.0;
  wv[4][6] = 0.0;
  wv[4][7] = amp[7];
  wv[4][8] = amp[8];
  wv[4][9] = amp[9];
}

/**
 * Jump of the conserved variables of the amplitudes of the ten characteristic fields at an
 * eigensystem: the inverse of gkyl_ten_moment_frame_char_amp.
 *
 * @param eig Eigensystem.
 * @param amp Amplitudes of the ten fields.
 * @param delta On output, the jump in the frame.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_char_recomp(
  const struct gkyl_ten_moment_frame_eig *eig, const double *amp, double *delta
)
{
  double wv[5][10], w[10];
  gkyl_ten_moment_frame_prim_waves(eig, amp, wv);
  for (int i = 0; i < 10; ++i) {
    w[i] = wv[0][i] + wv[1][i] + wv[2][i] + wv[3][i] + wv[4][i];
  }
  gkyl_ten_moment_frame_mul_phi_prime(eig->rho, eig->u[0], eig->u[1], eig->u[2], w, delta);
}

/**
 * Roe waves and speeds of the jump delta = qr - ql: the five waves of the distinct speeds of the
 * eigensystem at the Roe average (repeated speeds share a wave).
 *
 * @param delta Jump qr - ql.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the waves (10 values each).
 * @param s On output, their speeds.
 * @return Largest absolute speed of the average state, |u_n| + sqrt(3 p_nn/rho).
 */
GKYL_CU_DH static inline double
gkyl_ten_moment_frame_roe_waves(
  const double *delta, const double *ql, const double *qr, double *waves, double *s
)
{
  struct gkyl_ten_moment_frame_eig eig;
  gkyl_ten_moment_frame_eig_roe(ql, qr, &eig);
  double p0 = eig.rho, u1 = eig.u[0], p11 = eig.p[0];

  double amp[10], wv[5][10];
  gkyl_ten_moment_frame_char_amp(&eig, delta, amp);
  gkyl_ten_moment_frame_prim_waves(&eig, amp, wv);

  s[0] = u1 - sqrt(p11 / p0);
  s[1] = u1 + sqrt(p11 / p0);
  s[2] = u1 - sqrt(3 * p11 / p0);
  s[3] = u1 + sqrt(3 * p11 / p0);
  s[4] = u1;
  for (int k = 0; k < 5; ++k) {
    gkyl_ten_moment_frame_mul_phi_prime(p0, eig.u[0], eig.u[1], eig.u[2], wv[k], &waves[10 * k]);
  }

  return fabs(u1) + sqrt(3 * p11 / p0);
}

/**
 * Waves and speeds of the local Lax-Friedrichs flux: two waves of speeds -+a, a the largest of the
 * absolute speeds of the two states, with the jumps (delta -+ (F(qr) - F(ql))/a)/2.
 *
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the waves (10 values each).
 * @param s On output, their speeds.
 * @return a.
 */
GKYL_CU_DH static inline double
gkyl_ten_moment_frame_lax_waves(const double *ql, const double *qr, double *waves, double *s)
{
  double sl = gkyl_ten_moment_frame_max_abs_speed(ql);
  double sr = gkyl_ten_moment_frame_max_abs_speed(qr);
  double amax = fmax(sl, sr);

  double fl[10], fr[10];
  gkyl_ten_moment_frame_flux(ql, fl);
  gkyl_ten_moment_frame_flux(qr, fr);

  double *w0 = &waves[0], *w1 = &waves[10];
  for (int i = 0; i < 10; ++i) {
    w0[i] = 0.5 * ((qr[i] - ql[i]) - (fr[i] - fl[i]) / amax);
    w1[i] = 0.5 * ((qr[i] - ql[i]) + (fr[i] - fl[i]) / amax);
  }

  s[0] = -amax;
  s[1] = amax;

  return s[1];
}

/**
 * Number of waves of a Riemann solver.
 *
 * @param rp_type Riemann solver.
 * @return Number of waves.
 */
GKYL_CU_DH static inline int
gkyl_ten_moment_frame_num_waves(enum gkyl_wv_ten_moment_rp rp_type)
{
  return rp_type == WV_TEN_MOMENT_RP_LAX ? 2 : GKYL_TEN_MOMENT_FRAME_NUM_ROE_WAVES;
}

// Waves and speeds of a Riemann solver between two states in the frame, the type of the functions
// gkyl_ten_moment_frame_waves_<solver>: the two states, and on output the waves
// (gkyl_ten_moment_frame_num_waves of them, 10 values each) and their speeds. Returns the largest
// absolute speed.
typedef double (*gkyl_ten_moment_frame_waves_t)(
  const double *ql, const double *qr, double *waves, double *s
);

GKYL_CU_DH static inline double
gkyl_ten_moment_frame_waves_roe(const double *ql, const double *qr, double *waves, double *s)
{
  double delta[10];
  for (int i = 0; i < 10; ++i) {
    delta[i] = qr[i] - ql[i];
  }
  return gkyl_ten_moment_frame_roe_waves(delta, ql, qr, waves, s);
}

GKYL_CU_DH static inline double
gkyl_ten_moment_frame_waves_lax(const double *ql, const double *qr, double *waves, double *s)
{
  return gkyl_ten_moment_frame_lax_waves(ql, qr, waves, s);
}

/**
 * Waves function of a Riemann solver (gkyl_ten_moment_frame_waves_<solver>).
 *
 * @param rp_type Riemann solver.
 * @return Its waves function.
 */
GKYL_CU_DH static inline gkyl_ten_moment_frame_waves_t
gkyl_ten_moment_frame_waves_func(enum gkyl_wv_ten_moment_rp rp_type)
{
  return rp_type == WV_TEN_MOMENT_RP_LAX ? gkyl_ten_moment_frame_waves_lax :
                                           gkyl_ten_moment_frame_waves_roe;
}

/**
 * Fluctuations of waves: the waves times the negative (amdq) or positive (apdq) parts of their
 * speeds.
 *
 * @param num_waves Number of waves.
 * @param waves Waves (10 values each).
 * @param s Speeds.
 * @param amdq On output, the left-going fluctuation.
 * @param apdq On output, the right-going fluctuation.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_qfluct(
  int num_waves, const double *waves, const double *s, double *amdq, double *apdq
)
{
  for (int i = 0; i < 10; ++i) {
    amdq[i] = 0.0;
    apdq[i] = 0.0;
  }
  for (int k = 0; k < num_waves; ++k) {
    double sm = fmin(0.0, s[k]), sp = fmax(0.0, s[k]);
    for (int i = 0; i < 10; ++i) {
      amdq[i] += sm * waves[10 * k + i];
      apdq[i] += sp * waves[10 * k + i];
    }
  }
}

/**
 * Numerical flux through a face of two states in its frame, lenr (F(q_l) + amdq) (the Roe solver
 * is a Roe linearization: its fluctuations add up to the jump in the flux), with the wave speeds
 * scaled by lenr (the ratio of the face length to the cell spacing, or the area of the face of a
 * mapped grid).
 *
 * @param waves_func Waves function of the Riemann solver.
 * @param num_waves Number of waves of the Riemann solver.
 * @param lenr Scale of the flux and of the wave speeds.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param flux On output, the flux in the frame.
 * @return Largest absolute speed times lenr: the largest of the speeds of the solver and of the
 *   two states (the speed of the Roe average alone can be below those of the states at a strong
 *   jump).
 */
GKYL_CU_DH static inline double
gkyl_ten_moment_frame_numerical_flux(
  gkyl_ten_moment_frame_waves_t waves_func, int num_waves, double lenr, const double *ql,
  const double *qr, double *flux
)
{
  double waves[10 * GKYL_TEN_MOMENT_FRAME_NUM_ROE_WAVES], s[GKYL_TEN_MOMENT_FRAME_NUM_ROE_WAVES];
  double amdq[10], apdq[10];
  double smax = waves_func(ql, qr, waves, s);
  gkyl_ten_moment_frame_qfluct(num_waves, waves, s, amdq, apdq);
  gkyl_ten_moment_frame_flux(ql, flux);
  for (int i = 0; i < 10; ++i) {
    flux[i] = lenr * (flux[i] + amdq[i]);
  }
  smax = fmax(
    smax, fmax(gkyl_ten_moment_frame_max_abs_speed(ql), gkyl_ten_moment_frame_max_abs_speed(qr))
  );
  return lenr * smax;
}

/**
 * Numerical flux through a face on an edge of a domain, from the state next to the edge: through a
 * copy edge the flux of the Riemann solver between the state and an exterior state, at a
 * reflecting wall that between the state and its mirror image (the normal momentum and the normal
 * off-diagonal components of the second moment, P_n1 and P_n2, reversed, as the reflecting wall of
 * the finite-volume solver).
 *
 * @param waves_func Waves function of the Riemann solver.
 * @param num_waves Number of waves of the Riemann solver.
 * @param lenr Scale of the flux and of the speeds.
 * @param edge_sign -1: the state is right of the face (the exterior left of it); +1: the state is
 *   left of the face.
 * @param is_wall 1: reflecting wall (q_ext is not used); 0: copy edge.
 * @param q State in the frame.
 * @param q_ext Exterior state of a copy edge in the frame.
 * @param flux On output, the flux in the frame.
 * @return Largest absolute speed times lenr.
 */
GKYL_CU_DH static inline double
gkyl_ten_moment_frame_edge_numerical_flux(
  gkyl_ten_moment_frame_waves_t waves_func, int num_waves, double lenr, int edge_sign, int is_wall,
  const double *q, const double *q_ext, double *flux
)
{
  const double q_mirror[10] = {q[0], -q[1], q[2], q[3], q[4], -q[5], -q[6], q[7], q[8], q[9]};
  const double *q_out = is_wall ? q_mirror : q_ext;
  const double *ql = edge_sign < 0 ? q_out : q;
  const double *qr = edge_sign < 0 ? q : q_out;
  return gkyl_ten_moment_frame_numerical_flux(waves_func, num_waves, lenr, ql, qr, flux);
}

/**
 * Smallest eigenvalue of a symmetric 3x3 matrix (11, 12, 13, 22, 23, 33), by the trigonometric
 * solution of its characteristic polynomial about the mean of the eigenvalues (accurate to
 * round-off of the matrix, also for a nearly isotropic matrix).
 *
 * @param a Matrix.
 * @return Smallest eigenvalue.
 */
GKYL_CU_DH static inline double
gkyl_ten_moment_frame_sym_min_eig(const double *a)
{
  double m = (a[0] + a[3] + a[5]) / 3.0;
  double b11 = a[0] - m, b22 = a[3] - m, b33 = a[5] - m;
  double off = a[1] * a[1] + a[2] * a[2] + a[4] * a[4];
  double p2 = (b11 * b11 + b22 * b22 + b33 * b33 + 2.0 * off) / 6.0;
  if (!(p2 > 0.0)) {
    return m;
  }
  double pp = sqrt(p2);
  // det(B)/2 with B = (a - m I)/pp, whose eigenvalues are 2 cos(phi + 2 pi k/3).
  double det = b11 * (b22 * b33 - a[4] * a[4]) - a[1] * (a[1] * b33 - a[4] * a[2]) +
               a[2] * (a[1] * a[4] - b22 * a[2]);
  double r = 0.5 * det / (pp * pp * pp);
  r = fmin(fmax(r, -1.0), 1.0);
  double phi = acos(r) / 3.0;
  // The smallest of the three roots: phi + 2 pi/3.
  return m + 2.0 * pp * cos(phi + 2.0943951023931954923);
}

/**
 * Smallest eigenvalue of the pressure tensor of a state, the margin of its admissible set: concave
 * in the state where rho > 0 (p = P - (rho u)(rho u)^T/rho is matrix-concave and the smallest
 * eigenvalue is concave and nondecreasing), positive homogeneous of degree 1.
 *
 * @param q State (rho > 0).
 * @return Smallest eigenvalue of p.
 */
GKYL_CU_DH static inline double
gkyl_ten_moment_frame_pressure_min_eig(const double *q)
{
  double v[10];
  gkyl_ten_moment_frame_prim(q, v);
  return gkyl_ten_moment_frame_sym_min_eig(&v[4]);
}

/**
 * The rotation R of the velocities over one step of the time-centered gyration about w = qbym B,
 * R = [(1 - h^2) I - dt [w x] + (dt^2/2) w w^T]/(1 + h^2), h = |w| dt/2, without division by |w|
 * (the identity at w = 0); see gkyl_ten_moment_frame_pressure_turn_relax.
 *
 * @param qbym Charge to mass ratio.
 * @param B Magnetic field.
 * @param dt Time step.
 * @param R Rotation (out).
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
 * Pressure-tensor source of one step at a point, in place on the pressure tensor p: p turns with
 * the thermal velocities in the magnetic field and relaxes to its isotropic part.
 *
 * The rotation is the congruence p -> R p R^T by the rotation R of the time-centered gyration of
 * the momentum about w = qbym B, M_new = R M_old for the implicit-midpoint step
 * (M_new - M_old)/dt = (M_new + M_old)/2 x w (the gyration of the implicit fluid-field source
 * solve): R = [(1 - h^2) I - dt [w x] + (dt^2/2) w w^T]/(1 + h^2), h = |w| dt/2, the rotation by
 * 2 atan(h) about -w. It is the exact transformation of the thermal spread of the particles under
 * that velocity map (the velocities of a fluid element change by the same R and a common shift,
 * whatever the electric field), and it keeps p positive definite and its trace.
 *
 * The relaxation integrates dp/dt = -nu (p - pbar I) exactly at its rate at the start of the step,
 * nu = k0 sqrt(pbar/rho), pbar = tr(p)/3: p -> pbar I + exp(-nu dt) (p - pbar I), a convex
 * combination of positive definite tensors with the same trace (the exponential integrating factor
 * of the finite-volume source). The two operations commute.
 *
 * rho and p can carry a common positive factor J (the Jacobian of a grid): the result does too.
 *
 * @param qbym Charge to mass ratio (0 for a neutral fluid: no rotation).
 * @param B Magnetic field.
 * @param k0 Closure parameter: the rate of relaxation per thermal speed (0: none).
 * @param dt Time step.
 * @param rho Density (> 0).
 * @param p Pressure tensor (11, 12, 13, 22, 23, 33): at the start of the step in, at the end out.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_pressure_turn_relax(
  double qbym, const double *B, double k0, double dt, double rho, double *p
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
  double fac = k0 > 0.0 ? exp(-k0 * sqrt(fmax(pbar, 0.0) / rho) * dt) : 1.0;
  double pbar_rot = (pr[0][0] + pr[1][1] + pr[2][2]) / 3.0;

  p[0] = pbar_rot + fac * (pr[0][0] - pbar_rot);
  p[1] = fac * pr[0][1];
  p[2] = fac * pr[0][2];
  p[3] = pbar_rot + fac * (pr[1][1] - pbar_rot);
  p[4] = fac * pr[1][2];
  p[5] = pbar_rot + fac * (pr[2][2] - pbar_rot);
}

/**
 * Relaxation of a blend of the pressure tensors before and after a step T of
 * gkyl_ten_moment_frame_pressure_turn_relax: the blend (1 - w) p_old + w p_new of weight w
 * interpolates the rotation of the step, and it integrates the relaxation exactly over w dt when
 * the traceless part D_new of p_new is replaced by fac^(w - 1) D_new - (1 - w)(1 - fac^w) D_old / w
 * (in place on p_new; fac = exp(-k0 sqrt(pbar/rho) dt) the relaxation factor of T, pbar = tr(p_old)/3
 * its rate at the start of the step). The traceless part of the blend is then fac^w ((1 - w) D_old
 * + w R D_old R^T), which a linear blend of fac R D_old R^T misses by w (1 - w) (nu dt)^2/2 for a
 * slow relaxation, and of which it keeps (1 - w) D_old for a stiff one; its trace is that of the
 * linear blend. Without relaxation (k0 = 0) p_new is unchanged. Where fac underflows to 0 the blend
 * has no traceless part.
 *
 * @param k0 Closure parameter: the rate of relaxation per thermal speed (0: none).
 * @param dt Time step of T.
 * @param w Weight of the state after the step (> 0).
 * @param rho Density (> 0).
 * @param p_old Pressure tensor (11, 12, 13, 22, 23, 33) before the step.
 * @param p_new Pressure tensor after the step in, the one to blend out.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_pressure_blend_relax(
  double k0, double dt, double w, double rho, const double *p_old, double *p_new
)
{
  if (!(k0 > 0.0)) {
    return;
  }
  const bool is_diag[6] = {true, false, false, true, false, true};
  double pbar_old = (p_old[0] + p_old[3] + p_old[5]) / 3.0;
  double pbar_new = (p_new[0] + p_new[3] + p_new[5]) / 3.0;
  double fac = exp(-k0 * sqrt(fmax(pbar_old, 0.0) / rho) * dt);
  double fac_w = pow(fac, w), fac_wm1 = fac > 0.0 ? fac_w / fac : 0.0;
  for (int k = 0; k < 6; ++k) {
    double d_old = p_old[k] - (is_diag[k] ? pbar_old : 0.0);
    double d_new = p_new[k] - (is_diag[k] ? pbar_new : 0.0);
    p_new[k] =
      (is_diag[k] ? pbar_new : 0.0) + fac_wm1 * d_new - (1.0 - w) * (1.0 - fac_w) * d_old / w;
  }
}

/**
 * Inverse of the time-centered blend of a pressure-tensor step: the pressure tensor p_s at the
 * start of a step T of gkyl_ten_moment_frame_pressure_turn_relax whose blend of weight 1/2 with the
 * pressure tensor after the step (gkyl_ten_moment_frame_pressure_blend_relax: the average of the
 * rotation, with the relaxation over dt/2) is p (in place on p). This is the start of a staggered
 * operator split that writes that blend as its time-centered state, so that the first one is p.
 *
 * T keeps the trace, so p_s has the trace of p. On the traceless part D the blend is linear,
 * fac^(1/2) (D_s + R D_s R^T)/2 at the relaxation factor fac of p, and the 6 x 6 system
 * fac^(1/2) (D_s + R D_s R^T)/2 = D is solved by Gaussian elimination with partial pivoting. It is
 * singular for a rotation of the pressure tensor by pi (|w| dt = 2), and near it, or for a stiff
 * relaxation (which p_s inverts by fac^(-1/2)), a large anisotropy of p_s can lose positive
 * definiteness. Where p is positive definite and p_s is not, p moves only to p + theta (p_s - p),
 * theta = lam/(2 (lam - lam_s)) with lam and lam_s the smallest eigenvalues of p and p_s (concave,
 * so the smallest eigenvalue there is at least lam/2); where the system is singular p is kept.
 *
 * @param qbym Charge to mass ratio (0 for a neutral fluid: no rotation).
 * @param B Magnetic field.
 * @param k0 Closure parameter: the rate of relaxation per thermal speed (0: none).
 * @param dt Time step.
 * @param rho Density (> 0).
 * @param p Pressure tensor (11, 12, 13, 22, 23, 33): the average in, the start of the step out.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_pressure_turn_relax_start(
  double qbym, const double *B, double k0, double dt, double rho, double *p
)
{
  const int ij[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  const bool is_diag[6] = {true, false, false, true, false, true};
  double R[3][3];
  gkyl_ten_moment_frame_gyration_rotation(qbym, B, dt, R);
  double pbar = (p[0] + p[3] + p[5]) / 3.0;
  double fac = k0 > 0.0 ? exp(-k0 * sqrt(fmax(pbar, 0.0) / rho) * dt) : 1.0;

  // The system [L | D]: column k of L fac^(1/2) times the average of the unit symmetric tensor E_k
  // and of R E_k R^T, (R E_k R^T)_ab = R_ai R_bj + R_aj R_bi (i != j), (i, j) = ij[k].
  double sfac = sqrt(fac);
  double sys[6][7];
  for (int k = 0; k < 6; ++k) {
    int i = ij[k][0], j = ij[k][1];
    for (int l = 0; l < 6; ++l) {
      int a = ij[l][0], b = ij[l][1];
      double rer = R[a][i] * R[b][j] + (i != j ? R[a][j] * R[b][i] : 0.0);
      sys[l][k] = 0.5 * sfac * ((l == k ? 1.0 : 0.0) + rer);
    }
    sys[k][6] = p[k] - (is_diag[k] ? pbar : 0.0);
  }
  for (int c = 0; c < 6; ++c) {
    int piv = c;
    for (int r = c + 1; r < 6; ++r) {
      if (fabs(sys[r][c]) > fabs(sys[piv][c])) {
        piv = r;
      }
    }
    for (int m = c; m < 7; ++m) {
      double tmp = sys[c][m];
      sys[c][m] = sys[piv][m];
      sys[piv][m] = tmp;
    }
    for (int r = c + 1; r < 6; ++r) {
      double f = sys[r][c] / sys[c][c];
      for (int m = c; m < 7; ++m) {
        sys[r][m] -= f * sys[c][m];
      }
    }
  }
  double dstart[6];
  for (int c = 5; c >= 0; --c) {
    double s = sys[c][6];
    for (int m = c + 1; m < 6; ++m) {
      s -= sys[c][m] * dstart[m];
    }
    dstart[c] = s / sys[c][c];
  }

  // The change of p, traceless to round-off: its trace is removed.
  double dp[6];
  for (int k = 0; k < 6; ++k) {
    dp[k] = dstart[k] - (p[k] - (is_diag[k] ? pbar : 0.0));
  }
  double dtr = (dp[0] + dp[3] + dp[5]) / 3.0;
  dp[0] -= dtr;
  dp[3] -= dtr;
  dp[5] -= dtr;

  double ps[6];
  for (int k = 0; k < 6; ++k) {
    ps[k] = p[k] + dp[k];
  }
  double lam = gkyl_ten_moment_frame_sym_min_eig(p), lam_s = gkyl_ten_moment_frame_sym_min_eig(ps);
  double theta = 1.0;
  if (!isfinite(lam_s)) {
    theta = 0.0;
  } else if (lam > 0.0 && !(lam_s > 0.0)) {
    theta = 0.5 * lam / (lam - lam_s);
  }
  if (theta > 0.0) {
    for (int k = 0; k < 6; ++k) {
      p[k] += theta * dp[k];
    }
  }
}

/**
 * Pressure-tensor source of one step at a point on the second moment P = p + m m^T/rho, between the
 * momentum at the start and at the end of a step that changes it by a force (rho and the magnetic
 * field unchanged): gkyl_ten_moment_frame_pressure_turn_relax on p, and P takes the new momentum.
 * tr(P)/2 changes by the change of |m|^2/(2 rho), the work of the force. A common positive factor
 * of rho, m and P carries through.
 *
 * @param qbym Charge to mass ratio.
 * @param B Magnetic field.
 * @param k0 Closure parameter.
 * @param dt Time step.
 * @param rho Density (> 0).
 * @param m_old Momentum at the start of the step.
 * @param m_new Momentum at the end of the step.
 * @param P Second moment (11, 12, 13, 22, 23, 33): at the start of the step in, at the end out.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_pressure_source(
  double qbym, const double *B, double k0, double dt, double rho, const double *m_old,
  const double *m_new, double *P
)
{
  int ij[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  double p[6];
  for (int k = 0; k < 6; ++k) {
    p[k] = P[k] - m_old[ij[k][0]] * m_old[ij[k][1]] / rho;
  }
  gkyl_ten_moment_frame_pressure_turn_relax(qbym, B, k0, dt, rho, p);
  for (int k = 0; k < 6; ++k) {
    P[k] = p[k] + m_new[ij[k][0]] * m_new[ij[k][1]] / rho;
  }
}

/**
 * Start of a pressure-tensor step at a point on the second moment P = p + m m^T/rho: the momentum
 * goes from m_old (that of the time-centered state) to m_new (that of the start of the step), and
 * p is the start of the step whose time-centered blend is p
 * (gkyl_ten_moment_frame_pressure_turn_relax_start).
 *
 * @param qbym Charge to mass ratio.
 * @param B Magnetic field.
 * @param k0 Closure parameter.
 * @param dt Time step.
 * @param rho Density (> 0).
 * @param m_old Momentum of the time-centered state.
 * @param m_new Momentum of the start of the step.
 * @param P Second moment (11, 12, 13, 22, 23, 33): of the time-centered state in, of the start of
 *   the step out.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_pressure_start(
  double qbym, const double *B, double k0, double dt, double rho, const double *m_old,
  const double *m_new, double *P
)
{
  int ij[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  double p[6];
  for (int k = 0; k < 6; ++k) {
    p[k] = P[k] - m_old[ij[k][0]] * m_old[ij[k][1]] / rho;
  }
  gkyl_ten_moment_frame_pressure_turn_relax_start(qbym, B, k0, dt, rho, p);
  for (int k = 0; k < 6; ++k) {
    P[k] = p[k] + m_new[ij[k][0]] * m_new[ij[k][1]] / rho;
  }
}

/**
 * Relaxation of a blend of the states before and after a pressure-tensor step on the second
 * moments P = p + m m^T/rho (gkyl_ten_moment_frame_pressure_blend_relax on the pressure tensors):
 * P_new takes the pressure tensor to blend with weight w, at its momentum.
 *
 * @param k0 Closure parameter.
 * @param dt Time step of the step.
 * @param w Weight of the state after the step (> 0).
 * @param rho Density (> 0).
 * @param m_old Momentum before the step.
 * @param P_old Second moment (11, 12, 13, 22, 23, 33) before the step.
 * @param m_new Momentum after the step.
 * @param P_new Second moment after the step in, the one to blend out.
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_frame_pressure_blend(
  double k0, double dt, double w, double rho, const double *m_old, const double *P_old,
  const double *m_new, double *P_new
)
{
  int ij[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  double p_old[6], p_new[6];
  for (int k = 0; k < 6; ++k) {
    p_old[k] = P_old[k] - m_old[ij[k][0]] * m_old[ij[k][1]] / rho;
    p_new[k] = P_new[k] - m_new[ij[k][0]] * m_new[ij[k][1]] / rho;
  }
  gkyl_ten_moment_frame_pressure_blend_relax(k0, dt, w, rho, p_old, p_new);
  for (int k = 0; k < 6; ++k) {
    P_new[k] = p_new[k] + m_new[ij[k][0]] * m_new[ij[k][1]] / rho;
  }
}

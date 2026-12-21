#pragma once

#include <math.h>

#include <gkyl_gr_metric_point.h>
#include <gkyl_util.h>

// Riemann solver of the flux through a face. GKYL_MAXWELL_FRAME_RP_DEFAULT stands for the default
// of the model that computes the flux, which the model resolves before any flux is computed.
enum gkyl_maxwell_frame_rp {
  GKYL_MAXWELL_FRAME_RP_DEFAULT = 0, // Default of the model.
  GKYL_MAXWELL_FRAME_RP_ROE, // Roe flux (the flux of the exact solution of the Riemann problem).
  GKYL_MAXWELL_FRAME_RP_LAX // Lax flux with the largest wave speed of the face.
};

// Maxwell's equations at one face, in the frame of the face (struct gkyl_gr_face_frame): in a
// curved spacetime (Komissarov 2004), and in flat space in any coordinates (lapse 1, zero shift
// and the metric of the coordinates). With the speed of light equal to 1 the state is
// [D^x, D^y, D^z, B^x, B^y, B^z, phi, psi] times sqrt(gamma): contravariant components and the
// two correction potentials. In the frame its components are
// [D^(n), D^(1), D^(2), B^(n), B^(1), B^(2), phi, psi], and the flux through the face is
//
//   D^(n): c_phi phi                             B^(n): c_psi psi
//   D^(1): a B^(2) - b_n D^(1) + b_1 D^(n)       B^(1): -a D^(2) - b_n B^(1) + b_1 B^(n)
//   D^(2): -a B^(1) - b_n D^(2) + b_2 D^(n)      B^(2): a D^(1) - b_n B^(2) + b_2 B^(n)
//   phi:   c_phi D^(n)                           psi:   c_psi B^(n)
//
// with a = lenr and (b_n, b_1, b_2) = shift of the frame. The a terms are the flux of flat space
// in the frame, -b_n is the motion of the face along its normal, and b_1, b_2 are its motion
// along the face (the flux of a moving face sees E + w x B). The correction potentials
// are advected without lapse or shift: c_phi and c_psi are the correction speeds times
// lenr/lapse.
//
// With a speed of light c the state is [E^x, E^y, E^z, B^x, B^y, B^z, phi, psi] times
// sqrt(gamma), and the flux of the state q is F(q) = c S^-1 G(S q), with G the flux above and
// S = diag(1, 1, 1, c, c, c, c, 1): S q holds c B and c phi, in the units of E. In Cartesian
// coordinates F is the flux of
//
//   d_t E - c^2 curl B + chi c^2 grad phi = 0,    d_t phi + chi div E = 0,
//   d_t B + curl E + gamma grad psi = 0,          d_t psi + gamma c^2 div B = 0,
//
// with chi and gamma the correction speeds in units of c (gkyl_maxwell_flux).

/**
 * Components of a state in the frame of a face, from the reciprocal triple of the frame
 * (gkyl_gr_metric_point_recip_triple): the contravariant vectors are contracted with it.
 *
 * @param conorm Reciprocal of the unit normal of the frame.
 * @param cotau1 Reciprocal of the first tangent of the frame.
 * @param cotau2 Reciprocal of the second tangent of the frame.
 * @param qglobal State.
 * @param qlocal On output, the state in the frame.
 */
GKYL_CU_DH static inline void
gkyl_maxwell_frame_rot_to_local_recip(
  const double *conorm, const double *cotau1, const double *cotau2,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  for (int v = 0; v < 6; v += 3) {
    const double *vec = &qglobal[v];
    qlocal[v] = vec[0] * conorm[0] + vec[1] * conorm[1] + vec[2] * conorm[2];
    qlocal[v + 1] = vec[0] * cotau1[0] + vec[1] * cotau1[1] + vec[2] * cotau1[2];
    qlocal[v + 2] = vec[0] * cotau2[0] + vec[1] * cotau2[1] + vec[2] * cotau2[2];
  }
  qlocal[6] = qglobal[6];
  qlocal[7] = qglobal[7];
}

/**
 * Components of a state in the frame of a face: the contravariant vectors are contracted with the
 * reciprocal triple of the frame.
 *
 * @param tau1 First tangent of the frame.
 * @param tau2 Second tangent of the frame.
 * @param norm Unit normal of the frame.
 * @param qglobal State.
 * @param qlocal On output, the state in the frame.
 */
GKYL_CU_DH static inline void
gkyl_maxwell_frame_rot_to_local(
  const double *tau1, const double *tau2, const double *norm, const double *GKYL_RESTRICT qglobal,
  double *GKYL_RESTRICT qlocal
)
{
  double conorm[3], cotau1[3], cotau2[3];
  gkyl_gr_metric_point_recip_triple(norm, tau1, tau2, conorm, cotau1, cotau2);
  for (int v = 0; v < 6; v += 3) {
    const double *vec = &qglobal[v];
    qlocal[v] = vec[0] * conorm[0] + vec[1] * conorm[1] + vec[2] * conorm[2];
    qlocal[v + 1] = vec[0] * cotau1[0] + vec[1] * cotau1[1] + vec[2] * cotau1[2];
    qlocal[v + 2] = vec[0] * cotau2[0] + vec[1] * cotau2[1] + vec[2] * cotau2[2];
  }
  qlocal[6] = qglobal[6];
  qlocal[7] = qglobal[7];
}

/**
 * State (or flux) from its components in the frame of a face.
 *
 * @param tau1 First tangent of the frame.
 * @param tau2 Second tangent of the frame.
 * @param norm Unit normal of the frame.
 * @param qlocal State in the frame.
 * @param qglobal On output, the state.
 */
GKYL_CU_DH static inline void
gkyl_maxwell_frame_rot_to_global(
  const double *tau1, const double *tau2, const double *norm, const double *GKYL_RESTRICT qlocal,
  double *GKYL_RESTRICT qglobal
)
{
  for (int v = 0; v < 6; v += 3) {
    for (int i = 0; i < 3; ++i) {
      qglobal[v + i] = qlocal[v] * norm[i] + qlocal[v + 1] * tau1[i] + qlocal[v + 2] * tau2[i];
    }
  }
  qglobal[6] = qlocal[6];
  qglobal[7] = qlocal[7];
}

// Face of the Maxwell solve, prepared once from its frame (struct gkyl_gr_face_frame): the frame,
// its reciprocal triple, which takes the contravariant vectors of a state to the frame, and the
// speeds of the correction potentials through the face.
struct gkyl_maxwell_frame_face {
  double norm[3]; // Unit normal of the frame.
  double tau1[3]; // First tangent of the frame.
  double tau2[3]; // Second tangent of the frame.
  double conorm[3]; // Reciprocal of the unit normal.
  double cotau1[3]; // Reciprocal of the first tangent.
  double cotau2[3]; // Reciprocal of the second tangent.
  double lenr; // lenr of the frame.
  double shift[3]; // Shift of the frame.
  double c_phi; // Speed of the electric correction potential through the face.
  double c_psi; // Speed of the magnetic correction potential through the face.
};

/**
 * Prepare a face for the Maxwell solve from its frame. The correction potentials move through the
 * face at their speeds times the area of the face and sqrt(gamma^ij n_i n_j), without the lapse
 * that lenr holds, with n_i the covector of the face of unit Euclidean length: the reciprocal of
 * the unit normal is n_i/sqrt(gamma^ij n_i n_j), so the speeds are divided by its Euclidean length.
 *
 * @param e_fact Speed of the electric correction potential (in units of the speed of light).
 * @param b_fact Speed of the magnetic correction potential (in units of the speed of light).
 * @param area Area of the face (that lenr and shift carry; 1 for a face of a grid without a map).
 * @param norm Unit normal of the frame.
 * @param tau1 First tangent of the frame.
 * @param tau2 Second tangent of the frame.
 * @param lenr lenr of the frame.
 * @param shift Shift of the frame (3 components).
 * @param face On output, the prepared face.
 */
GKYL_CU_DH static inline void
gkyl_maxwell_frame_face_init(
  double e_fact, double b_fact, double area, const double *norm, const double *tau1,
  const double *tau2, double lenr, const double *shift, struct gkyl_maxwell_frame_face *face
)
{
  for (int i = 0; i < 3; ++i) {
    face->norm[i] = norm[i];
    face->tau1[i] = tau1[i];
    face->tau2[i] = tau2[i];
    face->shift[i] = shift[i];
  }
  gkyl_gr_metric_point_recip_triple(norm, tau1, tau2, face->conorm, face->cotau1, face->cotau2);
  const double *cn = face->conorm;
  double inv_len = sqrt(cn[0] * cn[0] + cn[1] * cn[1] + cn[2] * cn[2]);
  face->lenr = lenr;
  face->c_phi = e_fact * area / inv_len;
  face->c_psi = b_fact * area / inv_len;
}

/**
 * Flux of a state through the face, in the frame.
 *
 * @param lenr lenr of the frame.
 * @param shift Shift of the frame (3 components).
 * @param c_phi Speed of the electric correction potential through the face.
 * @param c_psi Speed of the magnetic correction potential through the face.
 * @param q State in the frame.
 * @param flux On output, the flux in the frame.
 */
GKYL_CU_DH static inline void
gkyl_maxwell_frame_flux(
  double lenr, const double *shift, double c_phi, double c_psi, const double *q, double *flux
)
{
  flux[0] = c_phi * q[6];
  flux[1] = lenr * q[5] - shift[0] * q[1] + shift[1] * q[0];
  flux[2] = -lenr * q[4] - shift[0] * q[2] + shift[2] * q[0];
  flux[3] = c_psi * q[7];
  flux[4] = -lenr * q[2] - shift[0] * q[4] + shift[1] * q[3];
  flux[5] = lenr * q[1] - shift[0] * q[5] + shift[2] * q[3];
  flux[6] = c_phi * q[0];
  flux[7] = c_psi * q[3];
}

/**
 * Largest absolute wave speed through the face.
 *
 * @param lenr lenr of the frame.
 * @param shift Shift of the frame (3 components).
 * @param c_phi Speed of the electric correction potential through the face.
 * @param c_psi Speed of the magnetic correction potential through the face.
 * @return Largest absolute wave speed.
 */
GKYL_CU_DH static inline double
gkyl_maxwell_frame_max_speed(double lenr, const double *shift, double c_phi, double c_psi)
{
  return fmax(fmax(fabs(c_phi), fabs(c_psi)), lenr + fabs(shift[0]));
}

/**
 * Flux of a state through the face, in the frame, with the speed of light c:
 * F(q) = c S^-1 G(S q), with G the flux of gkyl_maxwell_frame_flux (see above). With lenr = 1 and
 * zero shift it is the flux of gkyl_maxwell_flux.
 *
 * @param c Speed of light.
 * @param lenr lenr of the frame.
 * @param shift Shift of the frame (3 components).
 * @param c_phi Speed of the electric correction potential through the face (in units of c).
 * @param c_psi Speed of the magnetic correction potential through the face (in units of c).
 * @param q State in the frame.
 * @param flux On output, the flux in the frame.
 */
GKYL_CU_DH static inline void
gkyl_maxwell_frame_flux_c(
  double c, double lenr, const double *shift, double c_phi, double c_psi, const double *q,
  double *flux
)
{
  double c2 = c * c;
  double cb_n = c * shift[0], cb_1 = c * shift[1], cb_2 = c * shift[2];
  flux[0] = c_phi * (c2 * q[6]);
  flux[1] = lenr * (c2 * q[5]) - cb_n * q[1] + cb_1 * q[0];
  flux[2] = -lenr * (c2 * q[4]) - cb_n * q[2] + cb_2 * q[0];
  flux[3] = c_psi * q[7];
  flux[4] = -lenr * q[2] - cb_n * q[4] + cb_1 * q[3];
  flux[5] = lenr * q[1] - cb_n * q[5] + cb_2 * q[3];
  flux[6] = c_phi * q[0];
  flux[7] = c_psi * (c2 * q[3]);
}

/**
 * Lax flux through the face, in the frame: the mean of the two fluxes minus half the largest
 * absolute wave speed times the jump.
 *
 * @param lenr lenr of the frame.
 * @param shift Shift of the frame (3 components).
 * @param c_phi Speed of the electric correction potential through the face.
 * @param c_psi Speed of the magnetic correction potential through the face.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param flux On output, the flux in the frame.
 * @return Largest absolute wave speed.
 */
GKYL_CU_DH static inline double
gkyl_maxwell_frame_lax_flux(
  double lenr, const double *shift, double c_phi, double c_psi, const double *ql, const double *qr,
  double *flux
)
{
  double fl[8], fr[8];
  gkyl_maxwell_frame_flux(lenr, shift, c_phi, c_psi, ql, fl);
  gkyl_maxwell_frame_flux(lenr, shift, c_phi, c_psi, qr, fr);
  double smax = gkyl_maxwell_frame_max_speed(lenr, shift, c_phi, c_psi);
  for (int i = 0; i < 8; ++i) {
    flux[i] = 0.5 * (fl[i] + fr[i]) - 0.5 * smax * (qr[i] - ql[i]);
  }
  return smax;
}

// Characteristics of the flux in the frame. With the speed of light c (the state of
// gkyl_maxwell_frame_flux_c; c = 1 for the scaled state S q), the jump dq of a state in the frame
// splits into eight characteristic amplitudes, normalized as the Roe waves of the finite-volume
// Maxwell equation object:
//
//   a0, a1 = (B^(n) -+ psi/c)/2      speeds -+ c c_psi
//   a2, a3 = (D^(n) -+ c phi)/2      speeds -+ c c_phi
//   a4, a5 = (D^(1) -+ c B^(2))/2    speeds c (-+ lenr - b_n)
//   a6, a7 = (D^(2) -+ c B^(1))/2    speeds c (+- lenr - b_n)
//
// In the frame the eigenvectors depend on c alone; lenr, the shift and the correction speeds set
// the speeds. This is the eigensystem of the flux without the transverse shift (b_1, b_2), which
// also drives the tangential characteristics with the normal jumps (gkyl_maxwell_frame_roe_flux).

/**
 * Characteristic amplitudes of a jump in the frame (see above).
 *
 * @param c Speed of light.
 * @param dq Jump of the state in the frame.
 * @param amp On output, the eight amplitudes.
 */
GKYL_CU_DH static inline void
gkyl_maxwell_frame_char_amp(double c, const double *dq, double *amp)
{
  double rc = 1.0 / c;
  amp[0] = 0.5 * (dq[3] - rc * dq[7]);
  amp[1] = 0.5 * (dq[3] + rc * dq[7]);
  amp[2] = 0.5 * (dq[0] - c * dq[6]);
  amp[3] = 0.5 * (dq[0] + c * dq[6]);
  amp[4] = 0.5 * (dq[1] - c * dq[5]);
  amp[5] = 0.5 * (dq[1] + c * dq[5]);
  amp[6] = 0.5 * (dq[2] - c * dq[4]);
  amp[7] = 0.5 * (dq[2] + c * dq[4]);
}

/**
 * Jump in the frame from its characteristic amplitudes: the inverse of
 * gkyl_maxwell_frame_char_amp.
 *
 * @param c Speed of light.
 * @param amp The eight amplitudes.
 * @param dq On output, the jump of the state in the frame.
 */
GKYL_CU_DH static inline void
gkyl_maxwell_frame_char_recomp(double c, const double *amp, double *dq)
{
  double rc = 1.0 / c;
  dq[0] = amp[2] + amp[3];
  dq[1] = amp[4] + amp[5];
  dq[2] = amp[6] + amp[7];
  dq[3] = amp[0] + amp[1];
  dq[4] = (amp[7] - amp[6]) * rc;
  dq[5] = (amp[5] - amp[4]) * rc;
  dq[6] = (amp[3] - amp[2]) * rc;
  dq[7] = (amp[1] - amp[0]) * c;
}

/**
 * The six waves of a jump in the frame for wave propagation: the characteristics of the
 * amplitudes a0 to a3 (see above), and the tangential characteristics grouped by speed, a4 with
 * a7 (speed c (-lenr - b_n)) and a5 with a6 (speed c (lenr - b_n)). The waves sum to the jump.
 *
 * @param c Speed of light.
 * @param dq Jump of the state in the frame.
 * @param waves On output, the six waves (8 components each).
 */
GKYL_CU_DH static inline void
gkyl_maxwell_frame_waves(double c, const double *dq, double *waves)
{
  double amp[8];
  gkyl_maxwell_frame_char_amp(c, dq, amp);
  double rc = 1.0 / c;
  for (int i = 0; i < 48; ++i) {
    waves[i] = 0.0;
  }
  double *w0 = &waves[0], *w1 = &waves[8], *w2 = &waves[16], *w3 = &waves[24], *w4 = &waves[32],
         *w5 = &waves[40];
  w0[3] = amp[0];
  w0[7] = -c * amp[0];
  w1[3] = amp[1];
  w1[7] = c * amp[1];
  w2[0] = amp[2];
  w2[6] = -rc * amp[2];
  w3[0] = amp[3];
  w3[6] = rc * amp[3];
  w4[1] = amp[4];
  w4[2] = amp[7];
  w4[4] = rc * amp[7];
  w4[5] = -rc * amp[4];
  w5[1] = amp[5];
  w5[2] = amp[6];
  w5[4] = -rc * amp[6];
  w5[5] = rc * amp[5];
}

/**
 * The two Lax waves of a face for wave propagation: the jump split between the speeds -smax and
 * smax with the jump of the flux, (dq -+ df/smax)/2.
 *
 * @param ql Left state.
 * @param qr Right state.
 * @param fl Flux of the left state.
 * @param fr Flux of the right state.
 * @param smax Largest absolute wave speed.
 * @param waves On output, the two waves (8 components each).
 */
GKYL_CU_DH static inline void
gkyl_maxwell_frame_lax_waves(
  const double *ql, const double *qr, const double *fl, const double *fr, double smax, double *waves
)
{
  for (int i = 0; i < 8; ++i) {
    waves[i] = 0.5 * ((qr[i] - ql[i]) - (fr[i] - fl[i]) / smax);
    waves[8 + i] = 0.5 * ((qr[i] - ql[i]) + (fr[i] - fl[i]) / smax);
  }
}

// (|mu| - |nu|)/(mu - nu), the divided difference of the absolute value: the sign of the two
// speeds when they agree in sign.
GKYL_CU_DH static inline double
maxwell_frame_abs_diff(double mu, double nu)
{
  double amu = fabs(mu), anu = fabs(nu);
  double same = mu * nu >= 0.0;
  double sum = mu + nu;
  double sgn = (sum > 0.0) - (sum < 0.0);
  double den = same ? 1.0 : mu - nu;
  return same ? sgn : (amu - anu) / den;
}

/**
 * Roe flux through the face, in the frame: (F(ql) + F(qr))/2 - tau |A| (qr - ql)/2 with A the
 * matrix of the flux above. The flux is linear, so with tau = 1 this is the flux of the exact
 * solution of the Riemann problem; tau = 0 gives the central flux.
 *
 * The normal components and their correction potentials form two closed pairs with speeds
 * -+c_phi and -+c_psi, on which |A| is c_phi and c_psi. The tangential components form four
 * characteristics, D^(1) +- B^(2) and D^(2) -+ B^(1), with speeds -b_n +- a. A jump of a normal
 * component moving at nu drives the tangential characteristic of speed mu through b_1 and b_2
 * with the weight (|mu| - |nu|)/(mu - nu).
 *
 * @param lenr lenr of the frame.
 * @param shift Shift of the frame (3 components).
 * @param c_phi Speed of the electric correction potential through the face.
 * @param c_psi Speed of the magnetic correction potential through the face.
 * @param tau Fraction of the dissipation |A| (qr - ql)/2 in the flux.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param flux On output, the flux in the frame.
 * @return Largest absolute wave speed.
 */
GKYL_CU_DH static inline double
gkyl_maxwell_frame_roe_flux(
  double lenr, const double *shift, double c_phi, double c_psi, double tau, const double *ql,
  const double *qr, double *flux
)
{
  double fl[8], fr[8], dq[8], diss[8];
  gkyl_maxwell_frame_flux(lenr, shift, c_phi, c_psi, ql, fl);
  gkyl_maxwell_frame_flux(lenr, shift, c_phi, c_psi, qr, fr);
  for (int i = 0; i < 8; ++i) {
    dq[i] = qr[i] - ql[i];
  }
  double amp[8];
  gkyl_maxwell_frame_char_amp(1.0, dq, amp);

  // Tangential characteristics, a4, a5 = D^(1) -+ B^(2) and a6, a7 = D^(2) -+ B^(1), with speeds
  // mu_p = a - b_n (a5, a6) and mu_m = -a - b_n (a4, a7).
  double mu_p = lenr - shift[0], mu_m = -lenr - shift[0];
  // Weights of the normal-D jump (characteristics a2, a3, speeds -+c_phi) and the normal-B jump (a0,
  // a1, speeds -+c_psi) on the tangential characteristics of speed mu_p and mu_m.
  double kd_p =
    maxwell_frame_abs_diff(mu_p, c_phi) * amp[3] + maxwell_frame_abs_diff(mu_p, -c_phi) * amp[2];
  double kd_m =
    maxwell_frame_abs_diff(mu_m, c_phi) * amp[3] + maxwell_frame_abs_diff(mu_m, -c_phi) * amp[2];
  double kb_p =
    maxwell_frame_abs_diff(mu_p, c_psi) * amp[1] + maxwell_frame_abs_diff(mu_p, -c_psi) * amp[0];
  double kb_m =
    maxwell_frame_abs_diff(mu_m, c_psi) * amp[1] + maxwell_frame_abs_diff(mu_m, -c_psi) * amp[0];
  // |A| on the tangential characteristics: |mu| times their amplitudes, and the forcing of (b_1,
  // b_2) times the normal-D jump in the D rows and times the normal-B jump in the B rows (a5, a4
  // get b_1 D +- b_2 B and a6, a7 get b_2 D -+ b_1 B).
  double abs_amp[8] = {0.0};
  abs_amp[4] = fabs(mu_m) * amp[4];
  abs_amp[5] = fabs(mu_p) * amp[5];
  abs_amp[6] = fabs(mu_p) * amp[6];
  abs_amp[7] = fabs(mu_m) * amp[7];
  abs_amp[4] += 0.5 * (shift[1] * kd_m - shift[2] * kb_m);
  abs_amp[5] += 0.5 * (shift[1] * kd_p + shift[2] * kb_p);
  abs_amp[6] += 0.5 * (shift[2] * kd_p - shift[1] * kb_p);
  abs_amp[7] += 0.5 * (shift[2] * kd_m + shift[1] * kb_m);
  gkyl_maxwell_frame_char_recomp(1.0, abs_amp, diss);

  // The normal pairs have the speeds -+c_phi and -+c_psi, on which |A| is c_phi and c_psi.
  diss[0] = fabs(c_phi) * dq[0];
  diss[6] = fabs(c_phi) * dq[6];
  diss[3] = fabs(c_psi) * dq[3];
  diss[7] = fabs(c_psi) * dq[7];

  for (int i = 0; i < 8; ++i) {
    flux[i] = 0.5 * (fl[i] + fr[i]) - 0.5 * tau * diss[i];
  }
  return gkyl_maxwell_frame_max_speed(lenr, shift, c_phi, c_psi);
}

// Flux through the face, in the frame, of a Riemann solver, the type of the functions
// gkyl_maxwell_frame_numerical_flux_<solver>: the fraction tau of the dissipation in the Roe flux
// (unused by the Lax flux), lenr and the shift (3 components) of the frame, the speeds of the
// electric and magnetic correction potentials through the face, the two states in the frame, and
// on output the flux in the frame. Returns the largest absolute wave speed.
typedef double (*gkyl_maxwell_frame_numerical_flux_t)(
  double tau, double lenr, const double *shift, double c_phi, double c_psi, const double *ql,
  const double *qr, double *flux
);

GKYL_CU_DH static inline double
gkyl_maxwell_frame_numerical_flux_roe(
  double tau, double lenr, const double *shift, double c_phi, double c_psi, const double *ql,
  const double *qr, double *flux
)
{
  return gkyl_maxwell_frame_roe_flux(lenr, shift, c_phi, c_psi, tau, ql, qr, flux);
}

GKYL_CU_DH static inline double
gkyl_maxwell_frame_numerical_flux_lax(
  double tau, double lenr, const double *shift, double c_phi, double c_psi, const double *ql,
  const double *qr, double *flux
)
{
  return gkyl_maxwell_frame_lax_flux(lenr, shift, c_phi, c_psi, ql, qr, flux);
}

/**
 * Numerical flux function of a Riemann solver (gkyl_maxwell_frame_numerical_flux_<solver>).
 *
 * @param rp_type Riemann solver (GKYL_MAXWELL_FRAME_RP_ROE or GKYL_MAXWELL_FRAME_RP_LAX).
 * @return Its numerical flux function.
 */
GKYL_CU_DH static inline gkyl_maxwell_frame_numerical_flux_t
gkyl_maxwell_frame_numerical_flux_func(enum gkyl_maxwell_frame_rp rp_type)
{
  return rp_type == GKYL_MAXWELL_FRAME_RP_LAX ? gkyl_maxwell_frame_numerical_flux_lax :
                                                gkyl_maxwell_frame_numerical_flux_roe;
}

/**
 * Flux through a face of two states in coordinates, along the coordinate direction of the face,
 * with the speed of light c, F(q) = c S^-1 G(S q) (see above): the scaled states S q go to the
 * frame of the face, the Riemann solver gives the flux G there (gkyl_maxwell_frame_numerical_flux_t),
 * and the flux goes back to the coordinates, where c S^-1 multiplies it.
 *
 * @param numerical_flux Numerical flux function of the Riemann solver.
 * @param tau Fraction of the dissipation in the Roe flux (unused by the Lax flux).
 * @param c Speed of light.
 * @param face Prepared face (gkyl_maxwell_frame_face_init).
 * @param ql Left state.
 * @param qr Right state.
 * @param flux On output, the flux.
 * @return Largest absolute coordinate wave speed through the face.
 */
GKYL_CU_DH static inline double
gkyl_maxwell_frame_face_flux(
  gkyl_maxwell_frame_numerical_flux_t numerical_flux, double tau, double c,
  const struct gkyl_maxwell_frame_face *face, const double *GKYL_RESTRICT ql,
  const double *GKYL_RESTRICT qr, double *GKYL_RESTRICT flux
)
{
  const double s[8] = {1.0, 1.0, 1.0, c, c, c, c, 1.0};
  const double c_s_inv[8] = {c, c, c, 1.0, 1.0, 1.0, 1.0, c};
  double ql_s[8], qr_s[8];
  for (int i = 0; i < 8; ++i) {
    ql_s[i] = s[i] * ql[i];
    qr_s[i] = s[i] * qr[i];
  }
  double ql_local[8], qr_local[8], flux_local[8], flux_s[8];
  gkyl_maxwell_frame_rot_to_local_recip(face->conorm, face->cotau1, face->cotau2, ql_s, ql_local);
  gkyl_maxwell_frame_rot_to_local_recip(face->conorm, face->cotau1, face->cotau2, qr_s, qr_local);
  double smax = numerical_flux(
    tau, face->lenr, face->shift, face->c_phi, face->c_psi, ql_local, qr_local, flux_local
  );
  gkyl_maxwell_frame_rot_to_global(face->tau1, face->tau2, face->norm, flux_local, flux_s);
  for (int i = 0; i < 8; ++i) {
    flux[i] = c_s_inv[i] * flux_s[i];
  }
  return c * smax;
}

/**
 * Flux through a face of a wall, between a state on one side of the face and its reflection on
 * the other, as gkyl_maxwell_frame_face_flux computes it: in the frame of the face the reflection
 * has the components of the state times sign ([D^(n), D^(1), D^(2), B^(n), B^(1), B^(2), phi,
 * psi]). A perfect electrical conductor has the signs (1, -1, -1, -1, 1, 1, -1, 1) and a symmetry
 * plane (-1, 1, 1, 1, -1, -1, -1, 1).
 *
 * @param numerical_flux Numerical flux function of the Riemann solver.
 * @param tau Fraction of the dissipation in the Roe flux (unused by the Lax flux).
 * @param c Speed of light.
 * @param face Prepared face (gkyl_maxwell_frame_face_init).
 * @param sign Signs of the components of the reflection in the frame.
 * @param edge_sign -1: the state is right of the face (the reflection left of it); +1: the state
 *   is left of the face.
 * @param q State.
 * @param flux On output, the flux.
 * @return Largest absolute coordinate wave speed through the face.
 */
GKYL_CU_DH static inline double
gkyl_maxwell_frame_face_wall_flux(
  gkyl_maxwell_frame_numerical_flux_t numerical_flux, double tau, double c,
  const struct gkyl_maxwell_frame_face *face, const double *sign, int edge_sign,
  const double *GKYL_RESTRICT q, double *GKYL_RESTRICT flux
)
{
  const double s[8] = {1.0, 1.0, 1.0, c, c, c, c, 1.0};
  const double c_s_inv[8] = {c, c, c, 1.0, 1.0, 1.0, 1.0, c};
  double q_s[8];
  for (int i = 0; i < 8; ++i) {
    q_s[i] = s[i] * q[i];
  }
  double q_local[8], q_refl[8], flux_local[8], flux_s[8];
  gkyl_maxwell_frame_rot_to_local_recip(face->conorm, face->cotau1, face->cotau2, q_s, q_local);
  for (int i = 0; i < 8; ++i) {
    q_refl[i] = sign[i] * q_local[i];
  }
  const double *ql = edge_sign < 0 ? q_refl : q_local;
  const double *qr = edge_sign < 0 ? q_local : q_refl;
  double smax =
    numerical_flux(tau, face->lenr, face->shift, face->c_phi, face->c_psi, ql, qr, flux_local);
  gkyl_maxwell_frame_rot_to_global(face->tau1, face->tau2, face->norm, flux_local, flux_s);
  for (int i = 0; i < 8; ++i) {
    flux[i] = c_s_inv[i] * flux_s[i];
  }
  return c * smax;
}

/**
 * Fluxes of a state along the three coordinate directions at a point, with the speed of light c:
 * F^d(q) = c S^-1 G^d(S q) (see above), with G^d the flux along direction d at the metric of the
 * point, in the components of the coordinates,
 *
 *   D^j: eps_djk H_k + e_fact gamma^dj phi       B^j: -eps_djk E_k + b_fact gamma^dj psi
 *   phi: e_fact D^d                              psi: b_fact B^d
 *
 * (eps_djk the Levi-Civita symbol), with the covariant fields of the state (D, B times
 * sqrt(gamma))
 *
 *   E_i = alpha gamma_ij D^j / sqrt(gamma) + eps_ijk beta^j B^k,
 *   H_i = alpha gamma_ij B^j / sqrt(gamma) - eps_ijk beta^j D^k.
 *
 * Through a face of direction d with equal states on its two sides, the flux of
 * gkyl_maxwell_frame_face_flux is F^d.
 *
 * @param c Speed of light.
 * @param e_fact Speed of the electric correction potential (in units of the speed of light).
 * @param b_fact Speed of the magnetic correction potential (in units of the speed of light).
 * @param metric Metric at the point.
 * @param q State.
 * @param flux On output, flux[d] the flux along direction d.
 */
GKYL_CU_DH static inline void
gkyl_maxwell_node_flux(
  double c, double e_fact, double b_fact, const struct gkyl_gr_node_metric *metric,
  const double *GKYL_RESTRICT q, double flux[3][8]
)
{
  const double *g = metric->metric, *gi = metric->metric_inv, *beta = metric->shift;
  // Rows of gamma_ij and gamma^ij from their components xx, xy, xz, yy, yz, zz.
  const double gm[3][3] = {{g[0], g[1], g[2]}, {g[1], g[3], g[4]}, {g[2], g[4], g[5]}};
  const double gmi[3][3] = {{gi[0], gi[1], gi[2]}, {gi[1], gi[3], gi[4]}, {gi[2], gi[4], gi[5]}};
  double alpha_r = metric->lapse / metric->sqrt_det;
  // The scaled state S q.
  const double d[3] = {q[0], q[1], q[2]};
  const double b[3] = {c * q[3], c * q[4], c * q[5]};
  double phi = c * q[6], psi = q[7];

  double e_cov[3], h_cov[3];
  for (int i = 0; i < 3; ++i) {
    int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
    e_cov[i] = alpha_r * (gm[i][0] * d[0] + gm[i][1] * d[1] + gm[i][2] * d[2]) +
               (beta[i1] * b[i2] - beta[i2] * b[i1]);
    h_cov[i] = alpha_r * (gm[i][0] * b[0] + gm[i][1] * b[1] + gm[i][2] * b[2]) -
               (beta[i1] * d[i2] - beta[i2] * d[i1]);
  }
  for (int k = 0; k < 3; ++k) {
    int k1 = (k + 1) % 3, k2 = (k + 2) % 3;
    double curl_h[3], curl_e[3];
    curl_h[k] = 0.0;
    curl_h[k1] = h_cov[k2];
    curl_h[k2] = -h_cov[k1];
    curl_e[k] = 0.0;
    curl_e[k1] = -e_cov[k2];
    curl_e[k2] = e_cov[k1];
    for (int j = 0; j < 3; ++j) {
      flux[k][j] = c * (curl_h[j] + e_fact * gmi[k][j] * phi);
      flux[k][3 + j] = curl_e[j] + b_fact * gmi[k][j] * psi;
    }
    flux[k][6] = e_fact * d[k];
    flux[k][7] = c * (b_fact * b[k]);
  }
}

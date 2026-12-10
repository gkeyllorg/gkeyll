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

/**
 * 1/sqrt(gamma^ij n_i n_j) of a face, from its frame: n_i is the covector of the face of unit
 * Euclidean length, and the reciprocal of the unit normal is n_i/sqrt(gamma^ij n_i n_j). The
 * correction potentials move through the face at their speeds over this factor.
 *
 * @param tau1 First tangent of the frame.
 * @param tau2 Second tangent of the frame.
 * @param norm Unit normal of the frame.
 * @return 1/sqrt(gamma^ij n_i n_j).
 */
GKYL_CU_DH static inline double
gkyl_maxwell_frame_inv_normal_len(const double *tau1, const double *tau2, const double *norm)
{
  double conorm[3], cotau1[3], cotau2[3];
  gkyl_gr_metric_point_recip_triple(norm, tau1, tau2, conorm, cotau1, cotau2);
  return sqrt(conorm[0] * conorm[0] + conorm[1] * conorm[1] + conorm[2] * conorm[2]);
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

  // Normal pairs.
  diss[0] = fabs(c_phi) * dq[0];
  diss[6] = fabs(c_phi) * dq[6];
  diss[3] = fabs(c_psi) * dq[3];
  diss[7] = fabs(c_psi) * dq[7];

  // Tangential characteristics: wp, wm = D^(1) +- B^(2) and vp, vm = D^(2) -+ B^(1), speeds
  // mu_p = a - b_n and mu_m = -a - b_n.
  double mu_p = lenr - shift[0], mu_m = -lenr - shift[0];
  double wp = fabs(mu_p) * (dq[1] + dq[5]), wm = fabs(mu_m) * (dq[1] - dq[5]);
  double vp = fabs(mu_p) * (dq[2] - dq[4]), vm = fabs(mu_m) * (dq[2] + dq[4]);

  // Normal jumps in their own characteristics, D^(n) +- phi and B^(n) +- psi (speeds +-c), each
  // carrying half its amplitude in the normal component.
  double dn_p = 0.5 * (dq[0] + dq[6]), dn_m = 0.5 * (dq[0] - dq[6]);
  double bn_p = 0.5 * (dq[3] + dq[7]), bn_m = 0.5 * (dq[3] - dq[7]);
  // Weights of the normal-D jump (speeds +-c_phi) and the normal-B jump (speeds +-c_psi) on the
  // tangential characteristics of speed mu_p and mu_m.
  double kd_p =
    maxwell_frame_abs_diff(mu_p, c_phi) * dn_p + maxwell_frame_abs_diff(mu_p, -c_phi) * dn_m;
  double kd_m =
    maxwell_frame_abs_diff(mu_m, c_phi) * dn_p + maxwell_frame_abs_diff(mu_m, -c_phi) * dn_m;
  double kb_p =
    maxwell_frame_abs_diff(mu_p, c_psi) * bn_p + maxwell_frame_abs_diff(mu_p, -c_psi) * bn_m;
  double kb_m =
    maxwell_frame_abs_diff(mu_m, c_psi) * bn_p + maxwell_frame_abs_diff(mu_m, -c_psi) * bn_m;
  // The forcing is (b_1, b_2) times the normal-D jump in the D rows and times the normal-B jump
  // in the B rows: in characteristics, wp, wm get b_1 D +- b_2 B and vp, vm get b_2 D -+ b_1 B.
  wp += shift[1] * kd_p + shift[2] * kb_p;
  wm += shift[1] * kd_m - shift[2] * kb_m;
  vp += shift[2] * kd_p - shift[1] * kb_p;
  vm += shift[2] * kd_m + shift[1] * kb_m;

  diss[1] = 0.5 * (wp + wm);
  diss[5] = 0.5 * (wp - wm);
  diss[2] = 0.5 * (vp + vm);
  diss[4] = 0.5 * (vm - vp);

  for (int i = 0; i < 8; ++i) {
    flux[i] = 0.5 * (fl[i] + fr[i]) - 0.5 * tau * diss[i];
  }
  return gkyl_maxwell_frame_max_speed(lenr, shift, c_phi, c_psi);
}

/**
 * Flux through the face, in the frame, of a Riemann solver: the Lax flux
 * (gkyl_maxwell_frame_lax_flux) or the Roe flux (gkyl_maxwell_frame_roe_flux).
 *
 * @param rp_type Riemann solver (GKYL_MAXWELL_FRAME_RP_ROE or GKYL_MAXWELL_FRAME_RP_LAX).
 * @param tau Fraction of the dissipation in the Roe flux (unused by the Lax flux).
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
gkyl_maxwell_frame_numerical_flux(
  enum gkyl_maxwell_frame_rp rp_type, double tau, double lenr, const double *shift, double c_phi,
  double c_psi, const double *ql, const double *qr, double *flux
)
{
  return rp_type == GKYL_MAXWELL_FRAME_RP_LAX ?
           gkyl_maxwell_frame_lax_flux(lenr, shift, c_phi, c_psi, ql, qr, flux) :
           gkyl_maxwell_frame_roe_flux(lenr, shift, c_phi, c_psi, tau, ql, qr, flux);
}

/**
 * Flux through a face of two states in coordinates, along the coordinate direction of the face,
 * with the speed of light c, F(q) = c S^-1 G(S q) (see above): the scaled states S q go to the
 * frame of the face, the Riemann solver gives the flux G there (gkyl_maxwell_frame_numerical_flux,
 * with the correction speeds over the factor of gkyl_maxwell_frame_inv_normal_len), and the flux
 * goes back to the coordinates, where c S^-1 multiplies it.
 *
 * @param rp_type Riemann solver (GKYL_MAXWELL_FRAME_RP_ROE or GKYL_MAXWELL_FRAME_RP_LAX).
 * @param tau Fraction of the dissipation in the Roe flux (unused by the Lax flux).
 * @param c Speed of light.
 * @param e_fact Speed of the electric correction potential (in units of the speed of light).
 * @param b_fact Speed of the magnetic correction potential (in units of the speed of light).
 * @param frame Frame of the face.
 * @param ql Left state.
 * @param qr Right state.
 * @param flux On output, the flux.
 * @return Largest absolute coordinate wave speed through the face.
 */
GKYL_CU_DH static inline double
gkyl_maxwell_frame_face_flux(
  enum gkyl_maxwell_frame_rp rp_type, double tau, double c, double e_fact, double b_fact,
  const struct gkyl_gr_face_frame *frame, const double *GKYL_RESTRICT ql,
  const double *GKYL_RESTRICT qr, double *GKYL_RESTRICT flux
)
{
  const double s[8] = {1.0, 1.0, 1.0, c, c, c, c, 1.0};
  const double c_s_inv[8] = {c, c, c, 1.0, 1.0, 1.0, 1.0, c};
  double conorm[3], cotau1[3], cotau2[3];
  gkyl_gr_metric_point_recip_triple(frame->norm, frame->tau1, frame->tau2, conorm, cotau1, cotau2);
  double inv_len = sqrt(conorm[0] * conorm[0] + conorm[1] * conorm[1] + conorm[2] * conorm[2]);
  double c_phi = e_fact / inv_len, c_psi = b_fact / inv_len;
  double ql_s[8], qr_s[8];
  for (int i = 0; i < 8; ++i) {
    ql_s[i] = s[i] * ql[i];
    qr_s[i] = s[i] * qr[i];
  }
  double ql_local[8], qr_local[8], flux_local[8], flux_s[8];
  gkyl_maxwell_frame_rot_to_local_recip(conorm, cotau1, cotau2, ql_s, ql_local);
  gkyl_maxwell_frame_rot_to_local_recip(conorm, cotau1, cotau2, qr_s, qr_local);
  double smax = gkyl_maxwell_frame_numerical_flux(
    rp_type, tau, frame->lenr, frame->shift, c_phi, c_psi, ql_local, qr_local, flux_local
  );
  gkyl_maxwell_frame_rot_to_global(frame->tau1, frame->tau2, frame->norm, flux_local, flux_s);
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

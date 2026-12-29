#pragma once

// Checks of the characteristic speeds of an equation object (char_speeds_func) with its
// cons_to_riem and riem_to_cons, for the unit tests of the equation objects: the three are the
// eigen-decomposition of the Jacobian of the flux through a face, lenr A - shift (the flux of
// flux_jump, in the frame of the face set for the equations that take one), or of the part of it
// at a fixed normal field for the equations that give the whole product with flux_jac_vec_func.

#include <math.h>

#include <gkyl_wv_eqn.h>

// Jump of the flux between two states in the local frame (0: flux_jump of the equation object).
typedef void (*ctest_wv_flux_jump_t)(const double *ql, const double *qr, double *flux_jump);

// Uniform random number in [lo, up] from a linear congruential generator with the state seed.
static inline double
ctest_wv_rand_in(unsigned *seed, double lo, double up)
{
  *seed = 1664525u * (*seed) + 1013904223u;
  return lo + (up - lo) * ((*seed) >> 8) / 16777216.0;
}

static inline double
ctest_wv_norm(int n, const double *v)
{
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    sum += v[i] * v[i];
  }
  return sqrt(sum);
}

// Centred difference of the flux at the state q along the vector vec, [F(q + e vec) - F(q - e
// vec)]/(2 e) with e the ratio of the norms of q and vec times 1e-6.
static inline void
ctest_wv_flux_diff(
  const struct gkyl_wv_eqn *eqn, ctest_wv_flux_jump_t flux_jump, const double *q, const double *vec,
  double *out
)
{
  int meqn = eqn->num_equations;
  double qm[meqn], qp[meqn];
  double step = 1.0e-6 * ctest_wv_norm(meqn, q) / ctest_wv_norm(meqn, vec);
  for (int i = 0; i < meqn; ++i) {
    qm[i] = q[i] - step * vec[i];
    qp[i] = q[i] + step * vec[i];
  }
  if (flux_jump) {
    flux_jump(qm, qp, out);
  } else {
    eqn->flux_jump(eqn, qm, qp, out);
  }
  for (int i = 0; i < meqn; ++i) {
    out[i] /= 2.0 * step;
  }
}

/**
 * Difference between riem_to_cons(cons_to_riem(vec)) and vec at the state q, relative to the norm
 * of vec.
 *
 * @param eqn Equation object.
 * @param q State in the local frame.
 * @param vec Vector in the local frame.
 * @return Relative difference.
 */
static inline double
ctest_wv_char_speeds_round_trip(const struct gkyl_wv_eqn *eqn, const double *q, const double *vec)
{
  int meqn = eqn->num_equations;
  double amp[meqn], back[meqn];
  eqn->cons_to_riem(eqn, q, vec, amp);
  eqn->riem_to_cons(eqn, q, amp, back);
  for (int i = 0; i < meqn; ++i) {
    back[i] -= vec[i];
  }
  return ctest_wv_norm(meqn, back) / ctest_wv_norm(meqn, vec);
}

/**
 * Difference between the product of the Jacobian of the flux with a vector (flux_jac_vec_func of
 * the equation or, without one, gkyl_wv_eqn_char_jac_vec) and the centred difference of the flux,
 * relative to the norm of the latter.
 *
 * @param eqn Equation object.
 * @param flux_jump Jump of the flux (0: that of the equation object).
 * @param lenr lenr of the face (1 for an equation that takes no face).
 * @param shift Shift through the face (0 for an equation that takes no face).
 * @param q State in the local frame.
 * @param vec Vector in the local frame.
 * @return Relative difference.
 */
static inline double
ctest_wv_char_speeds_jac_diff(
  const struct gkyl_wv_eqn *eqn, ctest_wv_flux_jump_t flux_jump, double lenr, double shift,
  const double *q, const double *vec
)
{
  int meqn = eqn->num_equations;
  double jac[meqn], diff[meqn];
  wv_flux_jac_vec_t flux_jac_vec = eqn->flux_jac_vec_func ? eqn->flux_jac_vec_func :
                                                            gkyl_wv_eqn_char_jac_vec;
  flux_jac_vec(eqn, q, vec, jac);
  for (int i = 0; i < meqn; ++i) {
    jac[i] = lenr * jac[i] - shift * vec[i];
  }
  ctest_wv_flux_diff(eqn, flux_jump, q, vec, diff);
  double norm = ctest_wv_norm(meqn, diff);
  for (int i = 0; i < meqn; ++i) {
    diff[i] -= jac[i];
  }
  return ctest_wv_norm(meqn, diff) / norm;
}

/**
 * Residual of the eigenvector relation of the characteristic field p at the state q, |J r_p -
 * sigma_p r_p| with r_p = riem_to_cons(e_p), sigma_p = lenr s_p - shift and J r_p from the centred
 * difference of the flux, relative to the norm of r_p times the largest |sigma|.
 *
 * @param eqn Equation object.
 * @param flux_jump Jump of the flux (0: that of the equation object).
 * @param lenr lenr of the face (1 for an equation that takes no face).
 * @param shift Shift through the face (0 for an equation that takes no face).
 * @param q State in the local frame.
 * @param p Characteristic field.
 * @return Relative residual.
 */
static inline double
ctest_wv_char_speeds_eig_diff(
  const struct gkyl_wv_eqn *eqn, ctest_wv_flux_jump_t flux_jump, double lenr, double shift,
  const double *q, int p
)
{
  int meqn = eqn->num_equations;
  double amp[meqn], speeds[meqn], eigvec[meqn], diff[meqn];
  for (int i = 0; i < meqn; ++i) {
    amp[i] = i == p ? 1.0 : 0.0;
  }
  eqn->riem_to_cons(eqn, q, amp, eigvec);
  eqn->char_speeds_func(eqn, q, speeds);
  double speed_max = 0.0;
  for (int i = 0; i < meqn; ++i) {
    speed_max = fmax(speed_max, fabs(lenr * speeds[i] - shift));
  }
  ctest_wv_flux_diff(eqn, flux_jump, q, eigvec, diff);
  for (int i = 0; i < meqn; ++i) {
    diff[i] -= (lenr * speeds[p] - shift) * eigvec[i];
  }
  return ctest_wv_norm(meqn, diff) / (ctest_wv_norm(meqn, eigvec) * speed_max);
}

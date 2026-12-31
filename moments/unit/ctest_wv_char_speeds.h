#pragma once

// Checks of the characteristic fields of an equation object, for the unit tests of the equation
// objects. The parts of a vector in the characteristic fields of a state with their speeds
// (char_parts_func) are the eigen-decomposition of the Jacobian of the flux through a face, lenr A
// - shift (the flux of flux_jump, in the frame of the face set for the equations that take one).
// An equation that gives the product with the whole Jacobian instead (flux_jac_vec_func) has the
// characteristic fields of a part of its flux (that of MHD at a fixed normal field). The MHD
// objects keep the projections on these fields and their speeds in their private headers, and the
// checks of them take the three functions.

#include <math.h>

#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
#include "ctest_wv_face.h"

// Jump of the flux between two states in the local frame (0: flux_jump of the equation object).
typedef void (*ctest_wv_flux_jump_t)(const double *ql, const double *qr, double *flux_jump);

// Projection of a vector on the characteristic fields of a state (its characteristic amplitudes),
// or its inverse.
typedef void (*ctest_wv_proj_t)(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *in, double *out
);

// Speeds of the characteristic fields of a state in the local frame.
typedef void (*ctest_wv_speeds_t)(
  const struct gkyl_wv_eqn *eqn, const double *qlocal, double *speeds
);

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
    eqn->flux_jump(eqn, ctest_wv_geom, ctest_wv_dir, qm, qp, out);
  }
  for (int i = 0; i < meqn; ++i) {
    out[i] /= 2.0 * step;
  }
}

/**
 * Residual of the eigenvector relation of a vector at the state q, |J r - sigma r| with sigma =
 * lenr speed - shift and J r from the centred difference of the flux, relative to the norm of r
 * times the largest |lenr s - shift| over the speeds s of the state.
 *
 * @param eqn Equation object.
 * @param flux_jump Jump of the flux (0: that of the equation object).
 * @param lenr lenr of the face (1 for an equation that takes no face).
 * @param shift Shift through the face (0 for an equation that takes no face).
 * @param q State in the local frame.
 * @param eigvec Vector r in the local frame.
 * @param speed Speed of the characteristic field of the vector.
 * @param speeds Speeds of the characteristic fields of the state.
 * @return Relative residual.
 */
static inline double
ctest_wv_eig_vec_diff(
  const struct gkyl_wv_eqn *eqn, ctest_wv_flux_jump_t flux_jump, double lenr, double shift,
  const double *q, const double *eigvec, double speed, const double *speeds
)
{
  int meqn = eqn->num_equations;
  double diff[meqn];
  double speed_max = 0.0;
  for (int i = 0; i < meqn; ++i) {
    speed_max = fmax(speed_max, fabs(lenr * speeds[i] - shift));
  }
  ctest_wv_flux_diff(eqn, flux_jump, q, eigvec, diff);
  for (int i = 0; i < meqn; ++i) {
    diff[i] -= (lenr * speed - shift) * eigvec[i];
  }
  return ctest_wv_norm(meqn, diff) / (ctest_wv_norm(meqn, eigvec) * speed_max);
}

/**
 * Sum of the parts of a vector in the characteristic fields of the state q (char_parts_func).
 *
 * @param eqn Equation object.
 * @param q State in the local frame.
 * @param vec Vector in the local frame.
 * @param sum On output, the sum of the parts.
 */
static inline void
ctest_wv_char_parts_sum(
  const struct gkyl_wv_eqn *eqn, const double *q, const double *vec, double *sum
)
{
  int meqn = eqn->num_equations;
  double parts[meqn * meqn], speeds[meqn];
  eqn->char_parts_func(eqn, ctest_wv_geom, ctest_wv_dir, q, vec, parts, speeds);
  for (int i = 0; i < meqn; ++i) {
    sum[i] = 0.0;
  }
  for (int p = 0; p < meqn; ++p) {
    for (int i = 0; i < meqn; ++i) {
      sum[i] += parts[p * meqn + i];
    }
  }
}

/**
 * Difference between the sum of the parts of a vector in the characteristic fields of the state q
 * (char_parts_func) and the vector, relative to the norm of the vector.
 *
 * @param eqn Equation object.
 * @param q State in the local frame.
 * @param vec Vector in the local frame.
 * @return Relative difference.
 */
static inline double
ctest_wv_char_parts_sum_diff(const struct gkyl_wv_eqn *eqn, const double *q, const double *vec)
{
  int meqn = eqn->num_equations;
  double sum[meqn];
  ctest_wv_char_parts_sum(eqn, q, vec, sum);
  for (int i = 0; i < meqn; ++i) {
    sum[i] -= vec[i];
  }
  return ctest_wv_norm(meqn, sum) / ctest_wv_norm(meqn, vec);
}

/**
 * Difference between the flux function of an equation of flat space (flux_func) and its jump of
 * the flux in the frame (flux_jump): the fluxes through a face of the states q + 1e-3 vec and q,
 * minus lenr of the face times the jump of the flux between them, relative to the norm of the
 * latter.
 *
 * @param eqn Equation object.
 * @param lenr lenr of the face.
 * @param q State in the local frame.
 * @param vec Vector in the local frame.
 * @return Relative difference.
 */
static inline double
ctest_wv_face_flux_diff(
  const struct gkyl_wv_eqn *eqn, double lenr, const double *q, const double *vec
)
{
  int meqn = eqn->num_equations;
  struct gkyl_wave_cell_geom cg = {.kappa = 1.0, .lenr = {lenr}};
  double qr[meqn], fl[meqn], fr[meqn], jump[meqn], diff[meqn];
  for (int i = 0; i < meqn; ++i) {
    qr[i] = q[i] + 1.0e-3 * vec[i];
  }
  eqn->flux_func(eqn, &cg, 0, q, fl);
  eqn->flux_func(eqn, &cg, 0, qr, fr);
  eqn->flux_jump(eqn, ctest_wv_geom, ctest_wv_dir, q, qr, jump);
  for (int i = 0; i < meqn; ++i) {
    jump[i] *= lenr;
    diff[i] = fr[i] - fl[i] - jump[i];
  }
  return ctest_wv_norm(meqn, diff) / ctest_wv_norm(meqn, jump);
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
  flux_jac_vec(eqn, ctest_wv_geom, ctest_wv_dir, q, vec, jac);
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
 * Residual of the eigenvector relation of the part p of a vector in the characteristic fields of
 * the state q (char_parts_func), |J r_p - sigma_p r_p| with r_p the part, sigma_p = lenr s_p -
 * shift and J r_p from the centred difference of the flux, relative to the norm of r_p times the
 * largest |sigma|. A part below 1e-8 of the norm of the vector has no direction to check: its
 * residual is 0.
 *
 * @param eqn Equation object.
 * @param flux_jump Jump of the flux (0: that of the equation object).
 * @param lenr lenr of the face (1 for an equation that takes no face).
 * @param shift Shift through the face (0 for an equation that takes no face).
 * @param q State in the local frame.
 * @param vec Vector in the local frame.
 * @param p Characteristic field.
 * @return Relative residual.
 */
static inline double
ctest_wv_char_parts_eig_diff(
  const struct gkyl_wv_eqn *eqn, ctest_wv_flux_jump_t flux_jump, double lenr, double shift,
  const double *q, const double *vec, int p
)
{
  int meqn = eqn->num_equations;
  double parts[meqn * meqn], speeds[meqn];
  eqn->char_parts_func(eqn, ctest_wv_geom, ctest_wv_dir, q, vec, parts, speeds);
  const double *part = &parts[p * meqn];
  if (ctest_wv_norm(meqn, part) < 1.0e-8 * ctest_wv_norm(meqn, vec)) {
    return 0.0;
  }
  return ctest_wv_eig_vec_diff(eqn, flux_jump, lenr, shift, q, part, speeds[p], speeds);
}

/**
 * Difference between riem_to_cons(cons_to_riem(vec)) and vec at the state q, relative to the norm
 * of vec, for the projections of an equation with flux_jac_vec_func.
 *
 * @param eqn Equation object.
 * @param cons_to_riem Characteristic amplitudes of a vector at a state.
 * @param riem_to_cons Vector from its characteristic amplitudes at a state.
 * @param q State in the local frame.
 * @param vec Vector in the local frame.
 * @return Relative difference.
 */
static inline double
ctest_wv_proj_round_trip(
  const struct gkyl_wv_eqn *eqn, ctest_wv_proj_t cons_to_riem, ctest_wv_proj_t riem_to_cons,
  const double *q, const double *vec
)
{
  int meqn = eqn->num_equations;
  double amp[meqn], back[meqn];
  cons_to_riem(eqn, q, vec, amp);
  riem_to_cons(eqn, q, amp, back);
  for (int i = 0; i < meqn; ++i) {
    back[i] -= vec[i];
  }
  return ctest_wv_norm(meqn, back) / ctest_wv_norm(meqn, vec);
}

/**
 * Residual of the eigenvector relation of the characteristic field p at the state q, for the
 * projections of an equation with flux_jac_vec_func: |J r_p - sigma_p r_p| with r_p =
 * riem_to_cons(e_p), sigma_p = lenr s_p - shift and J r_p from the centred difference of the flux,
 * relative to the norm of r_p times the largest |sigma|.
 *
 * @param eqn Equation object.
 * @param riem_to_cons Vector from its characteristic amplitudes at a state.
 * @param riem_speeds Speeds of the characteristic fields of a state.
 * @param flux_jump Jump of the flux (0: that of the equation object).
 * @param lenr lenr of the face (1 for an equation that takes no face).
 * @param shift Shift through the face (0 for an equation that takes no face).
 * @param q State in the local frame.
 * @param p Characteristic field.
 * @return Relative residual.
 */
static inline double
ctest_wv_proj_eig_diff(
  const struct gkyl_wv_eqn *eqn, ctest_wv_proj_t riem_to_cons, ctest_wv_speeds_t riem_speeds,
  ctest_wv_flux_jump_t flux_jump, double lenr, double shift, const double *q, int p
)
{
  int meqn = eqn->num_equations;
  double amp[meqn], speeds[meqn], eigvec[meqn];
  for (int i = 0; i < meqn; ++i) {
    amp[i] = i == p ? 1.0 : 0.0;
  }
  riem_to_cons(eqn, q, amp, eigvec);
  riem_speeds(eqn, q, speeds);
  return ctest_wv_eig_vec_diff(eqn, flux_jump, lenr, shift, q, eigvec, speeds[p], speeds);
}

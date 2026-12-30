#pragma once

// Evaluation of the wave functions of a wave equation object on pairs of states at a face, the
// same on the host and on the device: the unit tests of the device copies of the objects compare
// the results of the host object with those of its device copy (cu_wv_eqn_eval).

#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Values per pair of states (at most 5 equations, 3 waves and 6 diagnostics).
#define WV_EQN_EVAL_NOUT 160

/**
 * Evaluate the wave functions of an object on a pair of states at a face: those of the face
 * geometry (if the object has it), the rotations to the frame of the face and back, the waves and
 * fluctuations of the high- and low-order fluxes, the flux jump, the flux (if the object has it),
 * the invariant domain, the largest speed, the wall and no-slip images, the parts of the jump in
 * the characteristic fields of the left state with their speeds (if the object has them), the
 * diagnostics and the source. Unused values of the output are zero.
 *
 * @param eqn Wave equation object, where the caller runs.
 * @param geom Geometry of the cell of the face.
 * @param dir Direction of the face.
 * @param ql Left state, in the coordinate basis.
 * @param qr Right state, in the coordinate basis.
 * @param out On output, WV_EQN_EVAL_NOUT values.
 */
GKYL_CU_DH static inline void
wv_eqn_eval_pair(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *ql,
  const double *qr, double *out
)
{
  int meqn = eqn->num_equations, mwaves = eqn->num_waves;
  for (int i = 0; i < WV_EQN_EVAL_NOUT; ++i) {
    out[i] = 0.0;
  }
  if (eqn->set_face_geom_func) {
    eqn->set_face_geom_func(eqn, geom, dir);
  }
  const double *norm = geom->norm[dir], *tau1 = geom->tau1[dir], *tau2 = geom->tau2[dir];
  double qll[8], qrl[8], delta[8];
  gkyl_wv_eqn_rotate_to_local(eqn, tau1, tau2, norm, ql, qll);
  gkyl_wv_eqn_rotate_to_local(eqn, tau1, tau2, norm, qr, qrl);
  for (int i = 0; i < meqn; ++i) {
    delta[i] = qrl[i] - qll[i];
  }

  double *o = out;
  for (int i = 0; i < meqn; ++i) {
    o[i] = qll[i];
  }
  o += meqn;
  gkyl_wv_eqn_rotate_to_global(eqn, tau1, tau2, norm, qll, o);
  o += meqn;
  enum gkyl_wv_flux_type types[2] = {GKYL_WV_HIGH_ORDER_FLUX, GKYL_WV_LOW_ORDER_FLUX};
  for (int t = 0; t < 2; ++t) {
    double *waves = o, *s = waves + meqn * mwaves;
    s[mwaves] = gkyl_wv_eqn_waves(eqn, types[t], delta, qll, qrl, 1.0, 1.0, waves, s);
    o = s + mwaves + 1;
    gkyl_wv_eqn_qfluct(eqn, types[t], qll, qrl, 1.0, 1.0, waves, s, o, o + meqn);
    o += 2 * meqn;
  }
  o[meqn] = gkyl_wv_eqn_flux_jump(eqn, qll, qrl, o);
  o += meqn + 1;
  if (eqn->flux_func) {
    eqn->flux_func(eqn, 0, 0, qll, o);
  }
  o += meqn;
  *o++ = gkyl_wv_eqn_check_inv(eqn, ql) ? 1.0 : 0.0;
  *o++ = gkyl_wv_eqn_max_speed(eqn, ql);
  eqn->wall_bc_func(eqn, 0.0, meqn, qll, o, 0);
  o += meqn;
  eqn->no_slip_bc_func(eqn, 0.0, meqn, qll, o, 0);
  o += meqn;
  if (eqn->char_parts_func) {
    eqn->char_parts_func(eqn, qll, delta, o, o + meqn * meqn);
  }
  o += meqn * (meqn + 1);
  eqn->cons_to_diag(eqn, ql, o);
  o += eqn->num_diag;
  gkyl_wv_eqn_source(eqn, ql, o);
}

/**
 * Evaluate wv_eqn_eval_pair with the device copy of an object, in one device thread.
 *
 * @param eqn_dev Device copy of the object.
 * @param meqn Number of equations of the object.
 * @param geom Geometry of the cell of the face (host memory).
 * @param dir Direction of the face.
 * @param npairs Number of pairs of states.
 * @param ql Left states, meqn values each (host memory).
 * @param qr Right states, meqn values each (host memory).
 * @param out On output, WV_EQN_EVAL_NOUT values per pair (host memory).
 */
void cu_wv_eqn_eval(
  const struct gkyl_wv_eqn *eqn_dev, int meqn, const struct gkyl_wave_cell_geom *geom, int dir,
  int npairs, const double *ql, const double *qr, double *out
);

/**
 * Largest difference between the evaluations (wv_eqn_eval_pair) of an object on the host and of
 * its device copy, relative to 1 + |host value|.
 *
 * @param eqn Object on the host, with its device copy.
 * @param geom Geometry of the cell of the face.
 * @param dir Direction of the face.
 * @param npairs Number of pairs of states.
 * @param ql Left states, in the coordinate basis.
 * @param qr Right states, in the coordinate basis.
 * @return Largest relative difference.
 */
static inline double
wv_eqn_eval_dev_diff(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, int npairs,
  const double *ql, const double *qr
)
{
  int meqn = eqn->num_equations;
  double *out_ho = (double *)gkyl_malloc(sizeof(double) * WV_EQN_EVAL_NOUT * npairs);
  double *out_dev = (double *)gkyl_malloc(sizeof(double) * WV_EQN_EVAL_NOUT * npairs);
  for (int p = 0; p < npairs; ++p) {
    wv_eqn_eval_pair(eqn, geom, dir, ql + p * meqn, qr + p * meqn, out_ho + p * WV_EQN_EVAL_NOUT);
  }
  cu_wv_eqn_eval(eqn->on_dev, meqn, geom, dir, npairs, ql, qr, out_dev);
  double worst = 0.0;
  for (int i = 0; i < WV_EQN_EVAL_NOUT * npairs; ++i) {
    double diff = fabs(out_dev[i] - out_ho[i]) / (1.0 + fabs(out_ho[i]));
    worst = diff > worst || isnan(diff) ? diff : worst;
  }
  gkyl_free(out_ho);
  gkyl_free(out_dev);
  return worst;
}

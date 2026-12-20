#pragma once

// Private header of wv_gr_mhd: the equation object of general relativistic ideal MHD
// (gkyl_wv_gr_mhd.h) over the solvers of SR MHD in the orthonormal frame of each face
// (gkyl_sr_mhd_frame.h), and the frame of a point that the object and the geometric source share.
// The functions are static and GKYL_CU_DH so that the object has a device copy.

#include <math.h>

#include <gkyl_gr_metric_point.h>
#include <gkyl_sr_mhd_frame.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_gr_mhd.h>
#include <gkyl_wv_sr_mhd_priv.h>

// Orthonormal frame at a point: the legs e_a^i (contravariant), their reciprocal covectors e^a_i
// (e^a_i e_b^i = delta^a_b) and sqrt(gamma), the reciprocal of the determinant of the legs.
struct gr_mhd_frame {
  double e[3][3]; // e[a][i] = e_a^i.
  double co[3][3]; // co[a][i] = e^a_i.
  double sqrt_det; // sqrt(gamma).
};

/**
 * Frame of three legs orthonormal in the spatial metric (the triple of a face).
 *
 * @param norm First leg.
 * @param tau1 Second leg.
 * @param tau2 Third leg.
 * @param frame On output, the frame.
 */
GKYL_CU_DH static inline void
gr_mhd_frame_from_triple(
  const double *norm, const double *tau1, const double *tau2, struct gr_mhd_frame *frame
)
{
  for (int i = 0; i < 3; ++i) {
    frame->e[0][i] = norm[i];
    frame->e[1][i] = tau1[i];
    frame->e[2][i] = tau2[i];
  }
  gkyl_gr_metric_point_recip_triple(norm, tau1, tau2, frame->co[0], frame->co[1], frame->co[2]);
  double det = norm[0] * (tau1[1] * tau2[2] - tau1[2] * tau2[1]) +
               norm[1] * (tau1[2] * tau2[0] - tau1[0] * tau2[2]) +
               norm[2] * (tau1[0] * tau2[1] - tau1[1] * tau2[0]);
  frame->sqrt_det = 1.0 / fabs(det);
}

/**
 * Frame of the metric at a point: the legs of gkyl_gr_metric_point_triad.
 *
 * @param mp Metric at the point.
 * @param frame On output, the frame.
 */
GKYL_CU_DH static inline void
gr_mhd_frame_from_metric(const struct gkyl_gr_metric_point *mp, struct gr_mhd_frame *frame)
{
  double triad[3][3], triad_inv[3][3];
  gkyl_gr_metric_point_triad(3, mp, triad, triad_inv);
  for (int a = 0; a < 3; ++a) {
    for (int i = 0; i < 3; ++i) {
      frame->e[a][i] = triad_inv[a][i];
      frame->co[a][i] = triad[i][a];
    }
  }
  frame->sqrt_det = fabs(triad[0][0] * triad[1][1] * triad[2][2]);
}

/**
 * Frame components of a state: S_(a) = e_a^i S_i, B^(a) = e^a_i B^i; the scalars are unchanged.
 *
 * @param frame Frame.
 * @param qglobal State in the coordinate basis.
 * @param qlocal On output, the state in the frame.
 */
GKYL_CU_DH static inline void
gr_mhd_to_frame(
  const struct gr_mhd_frame *frame, const double *GKYL_RESTRICT qglobal,
  double *GKYL_RESTRICT qlocal
)
{
  qlocal[0] = qglobal[0];
  qlocal[4] = qglobal[4];
  qlocal[8] = qglobal[8];
  for (int a = 0; a < 3; ++a) {
    double s = 0.0, b = 0.0;
    for (int i = 0; i < 3; ++i) {
      s += frame->e[a][i] * qglobal[1 + i];
      b += frame->co[a][i] * qglobal[5 + i];
    }
    qlocal[1 + a] = s;
    qlocal[5 + a] = b;
  }
}

/**
 * Coordinate components of a state from its frame components (inverse of gr_mhd_to_frame).
 *
 * @param frame Frame.
 * @param qlocal State in the frame.
 * @param qglobal On output, the state in the coordinate basis.
 */
GKYL_CU_DH static inline void
gr_mhd_from_frame(
  const struct gr_mhd_frame *frame, const double *GKYL_RESTRICT qlocal,
  double *GKYL_RESTRICT qglobal
)
{
  qglobal[0] = qlocal[0];
  qglobal[4] = qlocal[4];
  qglobal[8] = qlocal[8];
  for (int i = 0; i < 3; ++i) {
    double s = 0.0, b = 0.0;
    for (int a = 0; a < 3; ++a) {
      s += frame->co[a][i] * qlocal[1 + a];
      b += frame->e[a][i] * qlocal[5 + a];
    }
    qglobal[1 + i] = s;
    qglobal[5 + i] = b;
  }
}

struct wv_gr_mhd {
  // Base: the SR MHD object (its equation object and divergence scheme first, struct
  // wv_mhd_base), whose equation of state and solver this object uses.
  struct wv_sr_mhd sr;

  // Face of the next calls of the wave functions, set by gr_mhd_set_face_geom. It is state of the
  // object, on the host and in the device copy alike: device code that sets the face of the
  // device copy must not share it between threads.
  struct gkyl_sr_mhd_face face;
  struct gr_mhd_frame frame; // Triple of the face, its reciprocal and sqrt(gamma) there.
};

/**
 * Free the GR MHD equation object (and, of one on the device, its device copy and tables).
 *
 * @param ref Reference counter of the equation object.
 */
void gkyl_wv_gr_mhd_free(const struct gkyl_ref_count *ref);

GKYL_CU_DH static inline void
gr_mhd_set_face_geom(const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir)
{
  struct wv_gr_mhd *gr = container_of((struct gkyl_wv_eqn *)eqn, struct wv_gr_mhd, sr.eqn);
  gr->face.lenr = geom->lenr[dir];
  gr->face.shift = geom->shift[dir][0];
  gr_mhd_frame_from_triple(geom->norm[dir], geom->tau1[dir], geom->tau2[dir], &gr->frame);
}

// Waves of the solver through the current face (high order), or the two waves of the local Lax flux
// of the full system (low order: gkyl_wave_prop takes two waves, and the others are not written),
// from the states divided by sqrt(gamma) of the face, scaled back. A masked (excised) side is an
// outflow boundary: no waves (the face carries the flux of the live state, gkyl_wave_prop). The
// largest MHD speed in the frame is returned.
GKYL_CU_DH static double
gr_mhd_waves(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  const struct wv_sr_mhd *sr = &gr->sr;
  bool is_low = type == GKYL_WV_LOW_ORDER_FLUX;
  int nw = is_low ? 2 : eqn->num_waves;
  for (int i = 0; i < 9 * nw; ++i) {
    waves[i] = 0.0;
  }
  for (int i = 0; i < nw; ++i) {
    s[i] = 0.0;
  }
  if (phil < 0.0 || phir < 0.0) {
    return 0.0;
  }
  double sq = gr->frame.sqrt_det, rsq = 1.0 / sq, qlp[9], qrp[9], amdq[9], apdq[9];
  for (int i = 0; i < 9; ++i) {
    qlp[i] = ql[i] * rsq;
    qrp[i] = qr[i] * rsq;
  }
  double smax =
    is_low ?
      gkyl_sr_mhd_frame_lax_full(
        sr->glm.divb, &sr->eos, sr->glm.ch, &gr->face, qlp, qrp, waves, s, amdq, apdq
      ) :
      gkyl_sr_mhd_frame_riemann(
        sr->rp_type, sr->glm.divb, &sr->eos, sr->glm.ch, &gr->face, qlp, qrp, waves, s, amdq, apdq
      );
  for (int i = 0; i < 9 * nw; ++i) {
    waves[i] *= sq;
  }
  return smax;
}

// Fluctuations through the current face: recomputed from the states (see sr_mhd_qfluct); none
// next to a masked cell.
GKYL_CU_DH static void
gr_mhd_qfluct(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double phil, double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  const struct wv_sr_mhd *sr = &gr->sr;
  for (int i = 0; i < 9; ++i) {
    amdq[i] = apdq[i] = 0.0;
  }
  if (phil < 0.0 || phir < 0.0) {
    return;
  }
  double sq = gr->frame.sqrt_det, rsq = 1.0 / sq, qlp[9], qrp[9], w[9 * 9], sp[9];
  for (int i = 0; i < 9; ++i) {
    qlp[i] = ql[i] * rsq;
    qrp[i] = qr[i] * rsq;
  }
  if (type == GKYL_WV_LOW_ORDER_FLUX) {
    gkyl_sr_mhd_frame_lax_full(
      sr->glm.divb, &sr->eos, sr->glm.ch, &gr->face, qlp, qrp, w, sp, amdq, apdq
    );
  } else {
    gkyl_sr_mhd_frame_riemann(
      sr->rp_type, sr->glm.divb, &sr->eos, sr->glm.ch, &gr->face, qlp, qrp, w, sp, amdq, apdq
    );
  }
  for (int i = 0; i < 9; ++i) {
    amdq[i] *= sq;
    apdq[i] *= sq;
  }
}

// Flux of a state in the frame of the current face through the face (gkyl_sr_mhd_frame_face_flux
// of the state divided by sqrt(gamma), scaled back). An empty state has no flux.
GKYL_CU_DH static inline void
gr_mhd_flux(const struct gkyl_wv_eqn *eqn, const double *qlocal, double *flux)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  for (int i = 0; i < 9; ++i) {
    flux[i] = 0.0;
  }
  if (!(qlocal[0] > 0.0)) {
    return;
  }
  double sq = gr->frame.sqrt_det, rsq = 1.0 / sq, qp[9];
  for (int i = 0; i < 9; ++i) {
    qp[i] = qlocal[i] * rsq;
  }
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(&gr->sr.eos, qp, &p);
  gkyl_sr_mhd_frame_face_flux(&gr->face, sr_mhd_flux_ch(&gr->sr), qp, &p, flux);
  for (int i = 0; i < 9; ++i) {
    flux[i] *= sq;
  }
}

// Largest speed through the current face of a state in its frame (divided by sqrt(gamma)): the
// fast speeds and, with GLM, those of the divergence waves, -+lenr c_h - shift.
GKYL_CU_DH static inline double
gr_mhd_face_speed(const struct wv_gr_mhd *gr, const double *qp)
{
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(&gr->sr.eos, qp, &p);
  double lm, lp, lenr = gr->face.lenr, sg = gr->face.shift;
  gkyl_sr_mhd_frame_fast_speeds(&p, &lm, &lp);
  double amax = fmax(fabs(lenr * lm - sg), fabs(lenr * lp - sg));
  return fmax(amax, lenr * sr_mhd_flux_ch(&gr->sr) + fabs(sg));
}

GKYL_CU_DH static double
gr_mhd_flux_jump(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *flux_jump
)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  double fl[9], fr[9];
  gr_mhd_flux(eqn, ql, fl);
  gr_mhd_flux(eqn, qr, fr);
  for (int i = 0; i < 9; ++i) {
    flux_jump[i] = fr[i] - fl[i];
  }
  double rsq = 1.0 / gr->frame.sqrt_det, amax = 0.0;
  const double *sides[2] = {ql, qr};
  for (int k = 0; k < 2; ++k) {
    if (sides[k][0] > 0.0) {
      double qp[9];
      for (int i = 0; i < 9; ++i) {
        qp[i] = sides[k][i] * rsq;
      }
      amax = fmax(amax, gr_mhd_face_speed(gr, qp));
    }
  }
  return amax;
}

// Invariant domain: D > 0 and a recovery without correction, in the frame of the current face.
GKYL_CU_DH static bool
gr_mhd_check_inv(const struct gkyl_wv_eqn *eqn, const double *q)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  double ql[9];
  gr_mhd_to_frame(&gr->frame, q, ql);
  double rsq = 1.0 / gr->frame.sqrt_det;
  for (int i = 0; i < 9; ++i) {
    ql[i] *= rsq;
  }
  if (!(ql[0] > 0.0)) {
    return false;
  }
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(&gr->sr.eos, ql, &p);
  return !p.corrected;
}

// Largest speed of a state through the current face.
GKYL_CU_DH static double
gr_mhd_max_speed(const struct gkyl_wv_eqn *eqn, const double *q)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  if (!(q[0] > 0.0)) {
    return 0.0;
  }
  double ql[9];
  gr_mhd_to_frame(&gr->frame, q, ql);
  double rsq = 1.0 / gr->frame.sqrt_det;
  for (int i = 0; i < 9; ++i) {
    ql[i] *= rsq;
  }
  return gr_mhd_face_speed(gr, ql);
}

// The momentum (index down) goes to the frame with the triple, the field (index up) with its
// reciprocal.
GKYL_CU_DH static inline void
gr_mhd_rot_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  struct gr_mhd_frame frame;
  gr_mhd_frame_from_triple(norm, tau1, tau2, &frame);
  gr_mhd_to_frame(&frame, qglobal, qlocal);
}

GKYL_CU_DH static inline void
gr_mhd_rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  struct gr_mhd_frame frame;
  gr_mhd_frame_from_triple(norm, tau1, tau2, &frame);
  gr_mhd_from_frame(&frame, qlocal, qglobal);
}

/**
 * Set the wave functions of a GR MHD object where the caller runs: the host functions on the
 * host, the device functions on the device (in the device copy).
 *
 * @param gr GR MHD equation object.
 */
GKYL_CU_DH static inline void
wv_gr_mhd_set_funcs(struct wv_gr_mhd *gr)
{
  struct gkyl_wv_eqn *eqn = &gr->sr.eqn;
  eqn->waves_func = gr_mhd_waves;
  eqn->qfluct_func = gr_mhd_qfluct;
  eqn->ffluct_func = 0;
  eqn->flux_jump = gr_mhd_flux_jump;
  eqn->check_inv_func = gr_mhd_check_inv;
  eqn->max_speed_func = gr_mhd_max_speed;
  eqn->rotate_to_local_func = gr_mhd_rot_to_local;
  eqn->rotate_to_global_func = gr_mhd_rot_to_global;
  // Walls at rest with the Eulerian observers in the frame of the face (the app requires no shift
  // through a wall).
  eqn->wall_bc_func = sr_mhd_wall;
  eqn->no_slip_bc_func = sr_mhd_no_slip;
  eqn->cons_to_riem = sr_mhd_cons_to_riem;
  eqn->riem_to_cons = sr_mhd_riem_to_cons;
  eqn->cons_to_diag = gkyl_default_cons_to_diag;
  eqn->source_func = sr_mhd_source;
  eqn->set_face_geom_func = gr_mhd_set_face_geom;
  eqn->flux_func = gr_mhd_flux;
  eqn->lax_limiter_func = 0;
}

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

// Type of the wave functions through a face of gkyl_sr_mhd_frame.h, one per Riemann solver.
typedef double (*gr_mhd_face_waves_t)(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch,
  const struct gkyl_sr_mhd_face *face, const double *ql, const double *qr, double *waves, double *s
);

// Type of the fluctuations of the two waves of the divergence scheme, one per scheme: they are
// added to the fluctuations of the MHD waves. The states are the two sides of the face in its
// frame, divided by sqrt(gamma); the waves and the fluctuations are not.
typedef void (*gr_mhd_div_fluct_t)(
  const struct gkyl_wv_eqn *eqn, const double *qlp, const double *qrp, const double *waves,
  const double *sf, double *amdq, double *apdq
);

struct wv_gr_mhd {
  // Base: the SR MHD object (its equation object and divergence scheme first, struct
  // wv_mhd_base), whose equation of state and solver this object uses.
  struct wv_sr_mhd sr;
  enum gkyl_wv_gr_mhd_rp rp_type; // Riemann solver (that of the base is its SR MHD solver).
  enum gkyl_wv_excision_bc excision_bc; // Boundary condition of the surface of the masked cells.
  // Wave function of rp_type through a face (gkyl_sr_mhd_frame.h) and the fluctuations of the two
  // waves of the divergence scheme, set with the wave functions (wv_gr_mhd_set_funcs).
  gr_mhd_face_waves_t face_waves_func;
  gr_mhd_div_fluct_t div_fluct_func;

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

/**
 * Mirror image of a state in a perfectly conducting wall at rest in the coordinates of the
 * spacetime, the exterior state of the wall. The wall moves at v = shift/lenr along the normal in
 * the frame of the face (below the speed of light: the face is outside of every horizon). In the
 * rest frame of the wall the image has the opposite normal four-velocity and normal field and the
 * same density, pressure, transverse field and psi (the reflection of space combined with B -> -B,
 * psi -> -psi, a symmetry of the equations): the state goes to that frame and back with the field of
 * ideal MHD, E = -v x B (B_n does not change under the boost along the normal). Without a shift this
 * is the reflection of S_n and B_n of the state (sr_mhd_wall), for a state densitized by any factor.
 * An empty state is its own image.
 *
 * @param eos Equation of state.
 * @param lenr lenr of the face, above |shift|.
 * @param shift Shift through the face.
 * @param sq Factor of the state (sqrt(gamma) of the face).
 * @param q State in the frame of the face, times sq.
 * @param q_image On output, its image in the frame of the face, times sq.
 */
GKYL_CU_DH static inline void
gr_mhd_wall_image(
  const struct sr_euler_eos *eos, double lenr, double shift, double sq, const double *q,
  double *q_image
)
{
  for (int i = 0; i < 9; ++i) {
    q_image[i] = q[i];
  }
  if (shift == 0.0) {
    q_image[1] = -q[1];
    q_image[5] = -q[5];
    return;
  }
  if (!(q[0] > 0.0)) {
    return;
  }
  double rsq = 1.0 / sq, qp[9];
  for (int i = 0; i < 9; ++i) {
    qp[i] = q[i] * rsq;
  }
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(eos, qp, &p);
  double v = shift / lenr, g = 1.0 / sqrt((1.0 - v) * (1.0 + v));
  const double *B = &qp[5];
  // The field and the four-velocity in the rest frame of the wall, mirrored there.
  double ez = -(p.v[0] * B[1] - p.v[1] * B[0]), ey = -(p.v[2] * B[0] - p.v[0] * B[2]);
  double bw[3] = {-B[0], g * (B[1] + v * ez), g * (B[2] - v * ey)};
  double uw[3] = {-g * (p.u[0] - v * p.w), p.u[1], p.u[2]};
  // Back in the frame of the face.
  double ww = sqrt(1.0 + uw[0] * uw[0] + uw[1] * uw[1] + uw[2] * uw[2]);
  double vw[3] = {uw[0] / ww, uw[1] / ww, uw[2] / ww};
  double ewz = -(vw[0] * bw[1] - vw[1] * bw[0]), ewy = -(vw[2] * bw[0] - vw[0] * bw[2]);
  double bi[3] = {bw[0], g * (bw[1] - v * ewz), g * (bw[2] + v * ewy)};
  double ui[3] = {g * (uw[0] + v * ww), uw[1], uw[2]};
  struct gkyl_sr_mhd_prim pi;
  gkyl_sr_mhd_prim_init(eos, p.rho, p.theta, ui, bi, &pi);
  gkyl_sr_mhd_frame_cons(&pi, bi, qp[8], q_image);
  for (int i = 0; i < 9; ++i) {
    q_image[i] *= sq;
  }
}

/**
 * The two sides of the current face in its frame, divided by sqrt(gamma) of the face. A masked
 * (excised) side (phi < 0) is the image of the live side in a wall at rest in the coordinates of
 * the spacetime (gr_mhd_wall_image).
 *
 * @param gr GR MHD equation object.
 * @param ql Left state in the frame of the face.
 * @param qr Right state in the frame of the face.
 * @param phil Mask of the left cell.
 * @param phir Mask of the right cell.
 * @param qlp On output, the left side.
 * @param qrp On output, the right side.
 */
GKYL_CU_DH static inline void
gr_mhd_sides(
  const struct wv_gr_mhd *gr, const double *ql, const double *qr, double phil, double phir,
  double *qlp, double *qrp
)
{
  double sq = gr->frame.sqrt_det, rsq = 1.0 / sq;
  if (phil < 0.0 || phir < 0.0) {
    double q_image[9];
    const double *q_live = phil < 0.0 ? qr : ql;
    gr_mhd_wall_image(&gr->sr.eos, gr->face.lenr, gr->face.shift, sq, q_live, q_image);
    for (int i = 0; i < 9; ++i) {
      qlp[i] = (phil < 0.0 ? q_image[i] : ql[i]) * rsq;
      qrp[i] = (phir < 0.0 ? q_image[i] : qr[i]) * rsq;
    }
  } else {
    for (int i = 0; i < 9; ++i) {
      qlp[i] = ql[i] * rsq;
      qrp[i] = qr[i] * rsq;
    }
  }
}

/**
 * Waves and speeds through the current face between two states in its frame: those of the solver
 * of the object (high order) or of the local Lax flux of the full system (low order: gkyl_wave_prop
 * takes two waves, and the others are not written), from the states divided by sqrt(gamma) of the
 * face, scaled back. A masked (excised) side (phi < 0) is, with is_wall, the image of the live side
 * in a wall at rest in the coordinates of the spacetime, and the solver acts between the two;
 * without it, an outflow boundary: no waves (the face carries the flux of the live state,
 * gkyl_wave_prop).
 *
 * @param eqn GR MHD equation object.
 * @param type Flux type.
 * @param ql Left state in the frame of the face.
 * @param qr Right state in the frame of the face.
 * @param phil Mask of the left cell.
 * @param phir Mask of the right cell.
 * @param is_wall Whether a masked side is the image of the live side in a wall.
 * @param waves On output, the waves.
 * @param s On output, their speeds in the frame.
 * @return Largest MHD speed in the frame.
 */
GKYL_CU_DH static inline double
gr_mhd_wave_side(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double phil, double phir, bool is_wall, double *waves, double *s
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
  bool masked = phil < 0.0 || phir < 0.0;
  if ((phil < 0.0 && phir < 0.0) || (masked && !is_wall)) {
    return 0.0;
  }
  double sq = gr->frame.sqrt_det, qlp[9], qrp[9];
  gr_mhd_sides(gr, ql, qr, phil, phir, qlp, qrp);
  double smax =
    is_low ?
      gkyl_sr_mhd_frame_lax_full(sr->glm.divb, &sr->eos, sr->glm.ch, &gr->face, qlp, qrp, waves, s) :
      gr->face_waves_func(sr->glm.divb, &sr->eos, sr->glm.ch, &gr->face, qlp, qrp, waves, s);
  for (int i = 0; i < 9 * nw; ++i) {
    waves[i] *= sq;
  }
  return smax;
}

// Fluctuations of the two divergence waves with GLM: the jumps of the flux through the face
// between each side and its decoupled state (gkyl_sr_mhd_frame_sides_div_fluct), scaled by
// sqrt(gamma).
GKYL_CU_DH static void
gr_mhd_div_fluct_glm(
  const struct gkyl_wv_eqn *eqn, const double *qlp, const double *qrp, const double *waves,
  const double *sf, double *amdq, double *apdq
)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  const struct wv_sr_mhd *sr = &gr->sr;
  struct gkyl_sr_mhd_riemann_sides sd;
  gkyl_sr_mhd_frame_riemann_sides(GKYL_MHD_DIVB_GLM, &sr->eos, sr->glm.ch, qlp, qrp, &sd);
  double am[9], ap[9], sq = gr->frame.sqrt_det;
  for (int i = 0; i < 9; ++i) {
    am[i] = ap[i] = 0.0;
  }
  gkyl_sr_mhd_frame_sides_div_fluct(&sd, &gr->face, qlp, qrp, am, ap);
  for (int i = 0; i < 9; ++i) {
    amdq[i] += sq * am[i];
    apdq[i] += sq * ap[i];
  }
}

// Fluctuations of the two divergence waves without GLM: their speed through the face times the
// waves (jumps of the state, at rest in the frame).
GKYL_CU_DH static void
gr_mhd_div_fluct_none(
  const struct gkyl_wv_eqn *eqn, const double *qlp, const double *qrp, const double *waves,
  const double *sf, double *amdq, double *apdq
)
{
  int last = eqn->num_waves - 1;
  double sml = fmin(sf[0], 0.0), spl = fmax(sf[0], 0.0);
  double smr = fmin(sf[last], 0.0), spr = fmax(sf[last], 0.0);
  for (int i = 0; i < 9; ++i) {
    amdq[i] += sml * waves[i] + smr * waves[9 * last + i];
    apdq[i] += spl * waves[i] + spr * waves[9 * last + i];
  }
}

/**
 * Fluctuations of the waves of gr_mhd_wave_side from the waves and their speeds through the face:
 * the speeds times the waves of the first-order flux and of the MHD waves of the solver, and the
 * fluctuations of the two divergence waves of the scheme of the object. A masked cell takes no
 * fluctuation.
 *
 * @param eqn GR MHD equation object.
 * @param type Flux type.
 * @param ql Left state in the frame of the face.
 * @param qr Right state in the frame of the face.
 * @param phil Mask of the left cell.
 * @param phir Mask of the right cell.
 * @param is_wall Whether a masked side is the image of the live side in a wall.
 * @param waves Waves of gr_mhd_wave_side.
 * @param sf Their speeds through the face.
 * @param amdq On output, the left-going fluctuation.
 * @param apdq On output, the right-going fluctuation.
 */
GKYL_CU_DH static inline void
gr_mhd_qfluct_side(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double phil, double phir, bool is_wall, const double *waves, const double *sf, double *amdq,
  double *apdq
)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  for (int i = 0; i < 9; ++i) {
    amdq[i] = apdq[i] = 0.0;
  }
  bool masked = phil < 0.0 || phir < 0.0;
  if ((phil < 0.0 && phir < 0.0) || (masked && !is_wall)) {
    return;
  }
  if (type == GKYL_WV_LOW_ORDER_FLUX) {
    gkyl_sr_mhd_frame_qfluct_speeds(2, waves, sf, amdq, apdq);
  } else {
    double qlp[9], qrp[9];
    gr_mhd_sides(gr, ql, qr, phil, phir, qlp, qrp);
    gkyl_sr_mhd_frame_qfluct_speeds(eqn->num_waves - 2, &waves[9], &sf[1], amdq, apdq);
    gr->div_fluct_func(eqn, qlp, qrp, waves, sf, amdq, apdq);
  }
  double keep_l = phil < 0.0 ? 0.0 : 1.0, keep_r = phir < 0.0 ? 0.0 : 1.0;
  for (int i = 0; i < 9; ++i) {
    amdq[i] *= keep_l;
    apdq[i] *= keep_r;
  }
}

// Waves of an object whose excision surface is an outflow boundary.
GKYL_CU_DH static double
gr_mhd_waves(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  return gr_mhd_wave_side(eqn, type, ql, qr, phil, phir, false, waves, s);
}

// Waves of an object whose excision surface is a wall.
GKYL_CU_DH static double
gr_mhd_waves_excision_wall(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  return gr_mhd_wave_side(eqn, type, ql, qr, phil, phir, true, waves, s);
}

// Waves of an object whose masked cells hold a state: the face of a masked and a live cell is that
// of two live cells, and a face between two masked cells has nothing.
GKYL_CU_DH static double
gr_mhd_waves_excision_held(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  double phi = phil < 0.0 && phir < 0.0 ? -1.0 : 1.0;
  return gr_mhd_wave_side(eqn, type, ql, qr, phi, phi, false, waves, s);
}

// Fluctuations of an object whose excision surface is an outflow boundary.
GKYL_CU_DH static void
gr_mhd_qfluct(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double phil, double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  gr_mhd_qfluct_side(eqn, type, ql, qr, phil, phir, false, waves, s, amdq, apdq);
}

// Fluctuations of an object whose excision surface is a wall.
GKYL_CU_DH static void
gr_mhd_qfluct_excision_wall(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double phil, double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  gr_mhd_qfluct_side(eqn, type, ql, qr, phil, phir, true, waves, s, amdq, apdq);
}

// Fluctuations of an object whose masked cells hold a state; a masked cell takes none.
GKYL_CU_DH static void
gr_mhd_qfluct_excision_held(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double phil, double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  double phi = phil < 0.0 && phir < 0.0 ? -1.0 : 1.0;
  gr_mhd_qfluct_side(eqn, type, ql, qr, phi, phi, false, waves, s, amdq, apdq);
  double keep_l = phil < 0.0 ? 0.0 : 1.0, keep_r = phir < 0.0 ? 0.0 : 1.0;
  for (int i = 0; i < 9; ++i) {
    amdq[i] *= keep_l;
    apdq[i] *= keep_r;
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

// Joint limiter of the waves of the Lax flux (its pair and the two divergence waves): D and tau
// are scalars, the momentum is a vector, and the field with psi is one variable, so that a
// divergence wave, a jump of B_n and psi along one characteristic of the GLM system, keeps its
// direction when it is limited.
GKYL_CU_DH static inline void
gr_mhd_lax_limiter(
  const struct gkyl_wv_eqn *eqn, wv_limiter_func_t limiter, int type, const double *wavesl,
  const double *waves, const double *wavesr, double *waves_out
)
{
  const int var_start[5] = {0, 1, 4, 5, 9};
  gkyl_wv_eqn_lax_limit_vars(
    4, var_start, eqn->num_waves, limiter, type, wavesl, waves, wavesr, waves_out
  );
}

// Perfectly conducting reflecting wall at rest in the coordinates of the spacetime, on the face of
// the last call of gr_mhd_set_face_geom: the image of the state in the wall, in the frame of the
// face.
GKYL_CU_DH static void
gr_mhd_wall(
  const struct gkyl_wv_eqn *eqn, double t, int nc, const double *skin, double *GKYL_RESTRICT ghost,
  void *ctx
)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  gr_mhd_wall_image(&gr->sr.eos, gr->face.lenr, gr->face.shift, gr->frame.sqrt_det, skin, ghost);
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
  enum gkyl_wv_excision_bc excision_bc = gr->excision_bc;
  switch (gr->rp_type) {
    case WV_GR_MHD_RP_HLLD:
      gr->face_waves_func = gkyl_sr_mhd_frame_face_waves_hlld;
      break;

    case WV_GR_MHD_RP_HLL:
      gr->face_waves_func = gkyl_sr_mhd_frame_face_waves_hll;
      break;

    case WV_GR_MHD_RP_LAX:
      gr->face_waves_func = gkyl_sr_mhd_frame_face_waves_lax;
      break;

    case WV_GR_MHD_RP_ROE:
      gr->face_waves_func = gkyl_sr_mhd_frame_face_waves_roe;
      break;
  }
  gr->div_fluct_func = gr->sr.glm.divb == GKYL_MHD_DIVB_GLM ? gr_mhd_div_fluct_glm :
                                                              gr_mhd_div_fluct_none;
  eqn->waves_func = excision_bc == GKYL_WV_EXCISION_REFLECT    ? gr_mhd_waves_excision_wall :
                    excision_bc == GKYL_WV_EXCISION_FIXED_FUNC ? gr_mhd_waves_excision_held :
                                                                 gr_mhd_waves;
  eqn->qfluct_func = excision_bc == GKYL_WV_EXCISION_REFLECT    ? gr_mhd_qfluct_excision_wall :
                     excision_bc == GKYL_WV_EXCISION_FIXED_FUNC ? gr_mhd_qfluct_excision_held :
                                                                  gr_mhd_qfluct;
  eqn->ffluct_func = 0;
  eqn->flux_jump = gr_mhd_flux_jump;
  eqn->check_inv_func = gr_mhd_check_inv;
  eqn->max_speed_func = gr_mhd_max_speed;
  eqn->rotate_to_local_func = gr_mhd_rot_to_local;
  eqn->rotate_to_global_func = gr_mhd_rot_to_global;
  eqn->wall_bc_func = gr_mhd_wall;
  // A no-slip wall at rest with the Eulerian observers: that of a metric without a shift (the app
  // requires one at a no-slip edge).
  eqn->no_slip_bc_func = sr_mhd_no_slip;
  eqn->cons_to_riem = sr_mhd_cons_to_riem;
  eqn->riem_to_cons = sr_mhd_riem_to_cons;
  eqn->cons_to_diag = gkyl_default_cons_to_diag;
  eqn->source_func = sr_mhd_source;
  eqn->source_step_func = sr_mhd_source_step;
  eqn->set_face_geom_func = gr_mhd_set_face_geom;
  eqn->flux_func = gr_mhd_flux;
  // The waves of the Lax flux are limited jointly; those of the other solvers one by one.
  eqn->lax_limiter_func = gr->rp_type == WV_GR_MHD_RP_LAX ? gr_mhd_lax_limiter : 0;
  eqn->limiter_weights_func = 0;
}

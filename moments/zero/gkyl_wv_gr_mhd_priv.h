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

// Face of the functions of the object, from its geometry record (gr_mhd_face_from_geom).
struct gr_mhd_face {
  struct gkyl_sr_mhd_face face; // lenr of the face and the shift through it.
  struct gr_mhd_frame frame; // Triple of the face, its reciprocal and sqrt(gamma) there.
};

/**
 * Face of the functions of the object from the geometry record that holds it.
 *
 * @param geom Geometry record that holds the face.
 * @param dir Direction of the face.
 * @param fc On output, the face.
 */
GKYL_CU_DH static inline void
gr_mhd_face_from_geom(const struct gkyl_wave_cell_geom *geom, int dir, struct gr_mhd_face *fc)
{
  fc->face.lenr = geom->lenr[dir];
  fc->face.shift = geom->shift[dir][0];
  gr_mhd_frame_from_triple(geom->norm[dir], geom->tau1[dir], geom->tau2[dir], &fc->frame);
}

// Type of the fluctuations of the two waves of the divergence scheme, one per scheme: they are
// added to the fluctuations of the MHD waves. The states are the two sides of the face in its
// frame, divided by sqrt(gamma); the waves and the fluctuations are not.
typedef void (*gr_mhd_div_fluct_t)(
  const struct gkyl_wv_eqn *eqn, const struct gr_mhd_face *fc, const double *qlp, const double *qrp,
  const double *waves, const double *sf, double *amdq, double *apdq
);

struct wv_gr_mhd {
  // Base: the SR MHD object (its equation object and divergence scheme first, struct
  // wv_mhd_base), whose equation of state and solver this object uses.
  struct wv_sr_mhd sr;
  enum gkyl_wv_gr_mhd_rp rp_type; // Riemann solver (that of the base is its SR MHD solver).
  enum gkyl_wv_excision_bc excision_bc; // Boundary condition of the surface of the masked cells.
  // Wave function of rp_type through a face (gkyl_sr_mhd_frame.h) and the fluctuations of the two
  // waves of the divergence scheme, set with the wave functions (wv_gr_mhd_set_funcs).
  gkyl_sr_mhd_frame_face_waves_t face_waves_func;
  gr_mhd_div_fluct_t div_fluct_func;
};

/**
 * Free the GR MHD equation object (and, of one on the device, its device copy and tables).
 *
 * @param ref Reference counter of the equation object.
 */
void gkyl_wv_gr_mhd_free(const struct gkyl_ref_count *ref);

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
 * The two sides of a face in its frame, divided by sqrt(gamma) of the face. A masked
 * (excised) side (phi < 0) is the image of the live side in a wall at rest in the coordinates of
 * the spacetime (gr_mhd_wall_image).
 *
 * @param gr GR MHD equation object.
 * @param fc Face.
 * @param ql Left state in the frame of the face.
 * @param qr Right state in the frame of the face.
 * @param phil Mask of the left cell.
 * @param phir Mask of the right cell.
 * @param qlp On output, the left side.
 * @param qrp On output, the right side.
 */
GKYL_CU_DH static inline void
gr_mhd_sides(
  const struct wv_gr_mhd *gr, const struct gr_mhd_face *fc, const double *ql, const double *qr,
  double phil, double phir, double *qlp, double *qrp
)
{
  double sq = fc->frame.sqrt_det, rsq = 1.0 / sq;
  if (phil < 0.0 || phir < 0.0) {
    double q_image[9];
    const double *q_live = phil < 0.0 ? qr : ql;
    gr_mhd_wall_image(&gr->sr.eos, fc->face.lenr, fc->face.shift, sq, q_live, q_image);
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
 * Waves and speeds through a face between two states in its frame: those of the solver
 * of the object (high order) or of the local Lax flux of the full system (low order: gkyl_wave_prop
 * takes two waves, and the others are not written), from the states divided by sqrt(gamma) of the
 * face, scaled back. A masked (excised) side (phi < 0) is, with is_wall, the image of the live side
 * in a wall at rest in the coordinates of the spacetime, and the solver acts between the two;
 * without it, an outflow boundary: no waves (the face carries the flux of the live state,
 * gkyl_wave_prop).
 *
 * @param eqn GR MHD equation object.
 * @param geom Geometry record that holds the face.
 * @param dir Direction of the face.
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
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double phil, double phir,
  bool is_wall, double *waves, double *s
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
  struct gr_mhd_face fc;
  gr_mhd_face_from_geom(geom, dir, &fc);
  double sq = fc.frame.sqrt_det, qlp[9], qrp[9];
  gr_mhd_sides(gr, &fc, ql, qr, phil, phir, qlp, qrp);
  double smax =
    is_low ?
      gkyl_sr_mhd_frame_lax_full(sr->glm.divb, &sr->eos, sr->glm.ch, &fc.face, qlp, qrp, waves, s) :
      gr->face_waves_func(sr->glm.divb, &sr->eos, sr->glm.ch, &fc.face, qlp, qrp, waves, s);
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
  const struct gkyl_wv_eqn *eqn, const struct gr_mhd_face *fc, const double *qlp, const double *qrp,
  const double *waves, const double *sf, double *amdq, double *apdq
)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  const struct wv_sr_mhd *sr = &gr->sr;
  struct gkyl_sr_mhd_riemann_sides sd;
  gkyl_sr_mhd_frame_riemann_sides(GKYL_MHD_DIVB_GLM, &sr->eos, sr->glm.ch, qlp, qrp, &sd);
  double am[9], ap[9], sq = fc->frame.sqrt_det;
  for (int i = 0; i < 9; ++i) {
    am[i] = ap[i] = 0.0;
  }
  gkyl_sr_mhd_frame_sides_div_fluct(&sd, &fc->face, qlp, qrp, am, ap);
  for (int i = 0; i < 9; ++i) {
    amdq[i] += sq * am[i];
    apdq[i] += sq * ap[i];
  }
}

// Fluctuations of the two divergence waves without GLM: their speed through the face times the
// waves (jumps of the state, at rest in the frame).
GKYL_CU_DH static void
gr_mhd_div_fluct_none(
  const struct gkyl_wv_eqn *eqn, const struct gr_mhd_face *fc, const double *qlp, const double *qrp,
  const double *waves, const double *sf, double *amdq, double *apdq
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
 * @param geom Geometry record that holds the face.
 * @param dir Direction of the face.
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
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double phil, double phir,
  bool is_wall, const double *waves, const double *sf, double *amdq, double *apdq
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
    struct gr_mhd_face fc;
    gr_mhd_face_from_geom(geom, dir, &fc);
    double qlp[9], qrp[9];
    gr_mhd_sides(gr, &fc, ql, qr, phil, phir, qlp, qrp);
    gkyl_sr_mhd_frame_qfluct_speeds(eqn->num_waves - 2, &waves[9], &sf[1], amdq, apdq);
    gr->div_fluct_func(eqn, &fc, qlp, qrp, waves, sf, amdq, apdq);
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
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr, double phil,
  double phir, double *waves, double *s
)
{
  return gr_mhd_wave_side(eqn, geom, dir, type, ql, qr, phil, phir, false, waves, s);
}

// Waves of an object whose excision surface is a wall.
GKYL_CU_DH static double
gr_mhd_waves_excision_wall(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr, double phil,
  double phir, double *waves, double *s
)
{
  return gr_mhd_wave_side(eqn, geom, dir, type, ql, qr, phil, phir, true, waves, s);
}

// Waves of an object whose masked cells hold a state: the face of a masked and a live cell is that
// of two live cells, and a face between two masked cells has nothing.
GKYL_CU_DH static double
gr_mhd_waves_excision_held(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr, double phil,
  double phir, double *waves, double *s
)
{
  double phi = phil < 0.0 && phir < 0.0 ? -1.0 : 1.0;
  return gr_mhd_wave_side(eqn, geom, dir, type, ql, qr, phi, phi, false, waves, s);
}

// Fluctuations of an object whose excision surface is an outflow boundary.
GKYL_CU_DH static void
gr_mhd_qfluct(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double phil, double phir,
  const double *waves, const double *s, double *amdq, double *apdq
)
{
  gr_mhd_qfluct_side(eqn, geom, dir, type, ql, qr, phil, phir, false, waves, s, amdq, apdq);
}

// Fluctuations of an object whose excision surface is a wall.
GKYL_CU_DH static void
gr_mhd_qfluct_excision_wall(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double phil, double phir,
  const double *waves, const double *s, double *amdq, double *apdq
)
{
  gr_mhd_qfluct_side(eqn, geom, dir, type, ql, qr, phil, phir, true, waves, s, amdq, apdq);
}

// Fluctuations of an object whose masked cells hold a state; a masked cell takes none.
GKYL_CU_DH static void
gr_mhd_qfluct_excision_held(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double phil, double phir,
  const double *waves, const double *s, double *amdq, double *apdq
)
{
  double phi = phil < 0.0 && phir < 0.0 ? -1.0 : 1.0;
  gr_mhd_qfluct_side(eqn, geom, dir, type, ql, qr, phi, phi, false, waves, s, amdq, apdq);
  double keep_l = phil < 0.0 ? 0.0 : 1.0, keep_r = phir < 0.0 ? 0.0 : 1.0;
  for (int i = 0; i < 9; ++i) {
    amdq[i] *= keep_l;
    apdq[i] *= keep_r;
  }
}

// Flux of a state in the frame of the face through the face (wv_flux_t;
// gkyl_sr_mhd_frame_face_flux of the state divided by sqrt(gamma), scaled back). An empty state
// has no flux.
GKYL_CU_DH static inline void
gr_mhd_flux(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qlocal, double *flux
)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  for (int i = 0; i < 9; ++i) {
    flux[i] = 0.0;
  }
  if (!(qlocal[0] > 0.0)) {
    return;
  }
  struct gr_mhd_face fc;
  gr_mhd_face_from_geom(geom, dir, &fc);
  double sq = fc.frame.sqrt_det, rsq = 1.0 / sq, qp[9];
  for (int i = 0; i < 9; ++i) {
    qp[i] = qlocal[i] * rsq;
  }
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(&gr->sr.eos, qp, &p);
  gkyl_sr_mhd_frame_face_flux(&fc.face, sr_mhd_flux_ch(&gr->sr), qp, &p, flux);
  for (int i = 0; i < 9; ++i) {
    flux[i] *= sq;
  }
}

// Characteristic amplitudes of a vector at a state, both in the frame of the face. The
// flux of a state is sqrt(gamma) times the flat flux of the state divided by sqrt(gamma)
// (gr_mhd_flux), whose Jacobian is the flat one at that state: the amplitudes are those of the flat
// object there.
GKYL_CU_DH static inline void
gr_mhd_cons_to_riem(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qstate, const double *qin, double *wout
)
{
  struct gr_mhd_face fc;
  gr_mhd_face_from_geom(geom, dir, &fc);
  double rsq = 1.0 / fc.frame.sqrt_det, qp[9];
  for (int i = 0; i < 9; ++i) {
    qp[i] = qstate[i] * rsq;
  }
  sr_mhd_cons_to_riem(eqn, qp, qin, wout);
}

// Vector from its characteristic amplitudes at a state (inverse of gr_mhd_cons_to_riem).
GKYL_CU_DH static inline void
gr_mhd_riem_to_cons(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qstate, const double *win, double *qout
)
{
  struct gr_mhd_face fc;
  gr_mhd_face_from_geom(geom, dir, &fc);
  double rsq = 1.0 / fc.frame.sqrt_det, qp[9];
  for (int i = 0; i < 9; ++i) {
    qp[i] = qstate[i] * rsq;
  }
  sr_mhd_riem_to_cons(eqn, qp, win, qout);
}

// Product of the Jacobian of the flux in the frame of the face with a vector
// (sr_mhd_flux_jac_vec), at the state without its factor sqrt(gamma).
GKYL_CU_DH static inline void
gr_mhd_flux_jac_vec(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qlocal, const double *vlocal, double *out
)
{
  struct gr_mhd_face fc;
  gr_mhd_face_from_geom(geom, dir, &fc);
  double rsq = 1.0 / fc.frame.sqrt_det, qp[9];
  for (int i = 0; i < 9; ++i) {
    qp[i] = qlocal[i] * rsq;
  }
  sr_mhd_flux_jac_vec(eqn, geom, dir, qp, vlocal, out);
}

// Speeds of the characteristic fields of a state in the frame of the face, in the order of the
// amplitudes of gr_mhd_cons_to_riem (the solver maps them with s -> lenr s - shift).
GKYL_CU_DH static inline void
gr_mhd_riem_speeds(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qlocal, double *speeds
)
{
  struct gr_mhd_face fc;
  gr_mhd_face_from_geom(geom, dir, &fc);
  double rsq = 1.0 / fc.frame.sqrt_det, qp[9];
  for (int i = 0; i < 9; ++i) {
    qp[i] = qlocal[i] * rsq;
  }
  sr_mhd_riem_speeds(eqn, qp, speeds);
}

// Largest speed through a face of a state in its frame (divided by sqrt(gamma)): the fast speeds
// and, with GLM, those of the divergence waves, -+lenr c_h - shift.
GKYL_CU_DH static inline double
gr_mhd_face_speed(const struct wv_gr_mhd *gr, const struct gr_mhd_face *fc, const double *qp)
{
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(&gr->sr.eos, qp, &p);
  double lm, lp, lenr = fc->face.lenr, sg = fc->face.shift;
  gkyl_sr_mhd_frame_fast_speeds(&p, &lm, &lp);
  double amax = fmax(fabs(lenr * lm - sg), fabs(lenr * lp - sg));
  return fmax(amax, lenr * sr_mhd_flux_ch(&gr->sr) + fabs(sg));
}

GKYL_CU_DH static double
gr_mhd_flux_jump(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *ql,
  const double *qr, double *flux_jump
)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  double fl[9], fr[9];
  gr_mhd_flux(eqn, geom, dir, ql, fl);
  gr_mhd_flux(eqn, geom, dir, qr, fr);
  for (int i = 0; i < 9; ++i) {
    flux_jump[i] = fr[i] - fl[i];
  }
  struct gr_mhd_face fc;
  gr_mhd_face_from_geom(geom, dir, &fc);
  double rsq = 1.0 / fc.frame.sqrt_det, amax = 0.0;
  const double *sides[2] = {ql, qr};
  for (int k = 0; k < 2; ++k) {
    if (sides[k][0] > 0.0) {
      double qp[9];
      for (int i = 0; i < 9; ++i) {
        qp[i] = sides[k][i] * rsq;
      }
      amax = fmax(amax, gr_mhd_face_speed(gr, &fc, qp));
    }
  }
  return amax;
}

// Invariant domain: D > 0 and a recovery without correction, in the frame of the face.
GKYL_CU_DH static bool
gr_mhd_check_inv(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  struct gr_mhd_face fc;
  gr_mhd_face_from_geom(geom, dir, &fc);
  double ql[9];
  gr_mhd_to_frame(&fc.frame, q, ql);
  double rsq = 1.0 / fc.frame.sqrt_det;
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

// Largest speed of a state through the face.
GKYL_CU_DH static double
gr_mhd_max_speed(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  if (!(q[0] > 0.0)) {
    return 0.0;
  }
  struct gr_mhd_face fc;
  gr_mhd_face_from_geom(geom, dir, &fc);
  double ql[9];
  gr_mhd_to_frame(&fc.frame, q, ql);
  double rsq = 1.0 / fc.frame.sqrt_det;
  for (int i = 0; i < 9; ++i) {
    ql[i] *= rsq;
  }
  return gr_mhd_face_speed(gr, &fc, ql);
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
  gkyl_wv_eqn_joint_limit_vars(
    4, var_start, eqn->num_waves, limiter, type, wavesl, waves, wavesr, waves_out
  );
}

// Perfectly conducting reflecting wall at rest in the coordinates of the spacetime: the image of
// the state in the wall, in the frame of the face.
GKYL_CU_DH static void
gr_mhd_wall(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, double t, int nc,
  const double *skin, double *GKYL_RESTRICT ghost, void *ctx
)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  struct gr_mhd_face fc;
  gr_mhd_face_from_geom(geom, dir, &fc);
  gr_mhd_wall_image(&gr->sr.eos, fc.face.lenr, fc.face.shift, fc.frame.sqrt_det, skin, ghost);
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
  eqn->cons_to_diag = gkyl_default_cons_to_diag;
  eqn->source_func = sr_mhd_source;
  eqn->source_step_func = sr_mhd_source_step;
  eqn->flux_func = gr_mhd_flux;
  // The waves of the Lax flux are limited jointly; those of the other solvers one by one.
  eqn->joint_limiter_func = gr->rp_type == WV_GR_MHD_RP_LAX ? gr_mhd_lax_limiter : 0;
  eqn->limiter_weights_func = 0;
  eqn->flux_jac_vec_func = gr_mhd_flux_jac_vec;
  eqn->sweep_corr_func = 0;
  eqn->char_parts_func = 0;
}

// Functions of the DG solver of GR MHD (vlasov/zero/gkyl_dg_gr_mhd.h) at the nodes of its cells and
// faces. A state there is [D, S_i, tau, B^i, psi] in the coordinate basis of the spacetime without
// its density factor (the node value of the evolved state J q times rjac, the reciprocal of the
// projection of J at the node, J the Jacobian of the map of the grid times sqrt(gamma)), as the
// state of the finite-volume solver over sqrt(gamma). The frames of the nodes are orthonormal in
// the spatial metric (struct gkyl_gr_face_frame); the lenr and the shift of the frame of a face
// node carry the area element of the face and sqrt(gamma).

/**
 * Primitive variables of a state at a point from its components in an orthonormal frame at the
 * point, for solvers that work at nodes (the layout of gr_euler_node_prim): the velocity seen by
 * the Eulerian observer with its index up in the coordinate basis, the pressure of the gas (times
 * the density factor of the state), the sound speed squared and 1/W^2. With the state they give the
 * fluxes and the stress without another recovery (gr_mhd_node_field_init).
 *
 * @param eos Equation of state.
 * @param norm First leg of the orthonormal frame, index up.
 * @param tau1 Second leg.
 * @param tau2 Third leg.
 * @param rjac Reciprocal of the density factor of the state.
 * @param q State J [D, S_i, tau, B^i, psi] in the coordinate basis.
 * @param prim On output, [v^x, v^y, v^z, J p, cs^2, 1/W^2].
 */
GKYL_CU_DH static inline void
gr_mhd_node_prim(
  const struct sr_euler_eos *eos, const double *norm, const double *tau1, const double *tau2,
  double rjac, const double *q, double *prim
)
{
  struct gr_mhd_frame frame;
  gr_mhd_frame_from_triple(norm, tau1, tau2, &frame);
  double u[9], ulocal[9];
  for (int i = 0; i < 9; ++i) {
    u[i] = rjac * q[i];
  }
  gr_mhd_to_frame(&frame, u, ulocal);
  struct gkyl_sr_mhd_prim pv;
  gkyl_sr_mhd_frame_prim(eos, ulocal, &pv);
  double winv = 1.0 / pv.w;
  for (int i = 0; i < 3; ++i) {
    prim[i] = pv.v[0] * norm[i] + pv.v[1] * tau1[i] + pv.v[2] * tau2[i];
  }
  prim[3] = pv.rho * pv.theta / rjac;
  prim[4] = pv.cs2;
  prim[5] = winv * winv;
}

// Terms of the magnetic field at a node that the fluxes along the directions of the grid and the
// source share, in the coordinate basis and without the density factor of the state.
struct gr_mhd_node_field {
  double inv[3][3]; // Inverse metric gamma^ij.
  double B[3], B_cov[3]; // B^i and B_i.
  double v_cov[3]; // v_i.
  double vb; // v_i B^i (b^0 = W v_i B^i).
  double winv2; // 1/W^2.
  double pstar; // Total pressure p + b^2/2.
};

/**
 * Terms of the magnetic field at a node.
 *
 * @param mp Metric at the node.
 * @param norm First leg of an orthonormal frame at the node, index up.
 * @param tau1 Second leg.
 * @param tau2 Third leg.
 * @param rjac Reciprocal of the density factor of the state.
 * @param q State J [D, S_i, tau, B^i, psi].
 * @param prim Primitive variables of the node (gr_mhd_node_prim).
 * @param fld On output, the terms.
 */
GKYL_CU_DH static inline void
gr_mhd_node_field_init(
  const struct gkyl_gr_metric_point *mp, const double *norm, const double *tau1, const double *tau2,
  double rjac, const double *q, const double *prim, struct gr_mhd_node_field *fld
)
{
  for (int i = 0; i < 3; ++i) {
    fld->B[i] = rjac * q[5 + i];
    for (int j = 0; j < 3; ++j) {
      fld->inv[i][j] = norm[i] * norm[j] + tau1[i] * tau1[j] + tau2[i] * tau2[j];
    }
  }
  double vb = 0.0, bb = 0.0;
  for (int i = 0; i < 3; ++i) {
    fld->B_cov[i] = 0.0;
    fld->v_cov[i] = 0.0;
    for (int j = 0; j < 3; ++j) {
      fld->B_cov[i] += mp->metric[i][j] * fld->B[j];
      fld->v_cov[i] += mp->metric[i][j] * prim[j];
    }
    vb += fld->B_cov[i] * prim[i];
    bb += fld->B_cov[i] * fld->B[i];
  }
  fld->vb = vb;
  fld->winv2 = prim[5];
  // b^2 = B^2/W^2 + (v.B)^2.
  fld->pstar = rjac * prim[3] + 0.5 * (bb * prim[5] + vb * vb);
}

/**
 * Flux of a state along a direction of a grid at a volume node, in the coordinates of the
 * spacetime: jac_dual_j (alpha F^j - beta^j q) with jac_dual = J e^d_j the row of the dual vectors
 * of the map of direction d times J (gkyl_dg_map_vol.jac_dual), from the node primitive variables
 * (as gr_euler_node_flux). With v_n, B_n and beta_n the contractions of v^j, B^j and beta^j with
 * the covector,
 *   D v_n, S_i v_n + p* n_i - b_i B_n/W, tau v_n + p* v_n - (v.B) B_n, v_n B^i - v^i B_n +
 *   c_h psi n^i, c_h B_n,
 * with p* = p + b^2/2 and b_i/W = B_i/W^2 + (v.B) v_i. The flux of the field is that of
 * gkyl_wv_gr_mhd.h, without the term beta^i B^j.
 *
 * @param ch Speed of the GLM correction (0 without GLM).
 * @param lapse Lapse at the node.
 * @param shift Shift at the node.
 * @param rjac Reciprocal of the density factor of the state.
 * @param jac_dual J e^d_j at the node.
 * @param q State J [D, S_i, tau, B^i, psi].
 * @param prim Primitive variables of the node (gr_mhd_node_prim).
 * @param fld Terms of the magnetic field at the node (gr_mhd_node_field_init).
 * @param flux On output, the flux, carrying J.
 */
GKYL_CU_DH static inline void
gr_mhd_node_flux(
  double ch, double lapse, const double *shift, double rjac, const double *jac_dual,
  const double *q, const double *prim, const struct gr_mhd_node_field *fld, double *flux
)
{
  double vel = 0.0, shift_n = 0.0, bn = 0.0;
  for (int i = 0; i < 3; ++i) {
    vel += jac_dual[i] * prim[i];
    shift_n += jac_dual[i] * shift[i];
    bn += jac_dual[i] * fld->B[i];
  }
  double adv = rjac * (lapse * vel - shift_n);
  double lapse_p = lapse * fld->pstar, lapse_bn = lapse * bn;
  double lapse_psi = lapse * ch * rjac * q[8];
  flux[0] = q[0] * adv;
  flux[4] = q[4] * adv + lapse_p * vel - fld->vb * lapse_bn;
  flux[8] = ch * lapse_bn - rjac * shift_n * q[8];
  for (int i = 0; i < 3; ++i) {
    double n_up =
      fld->inv[i][0] * jac_dual[0] + fld->inv[i][1] * jac_dual[1] + fld->inv[i][2] * jac_dual[2];
    double b_winv = fld->B_cov[i] * fld->winv2 + fld->vb * fld->v_cov[i];
    flux[1 + i] = q[1 + i] * adv + lapse_p * jac_dual[i] - b_winv * lapse_bn;
    flux[5 + i] = q[5 + i] * adv - prim[i] * lapse_bn + lapse_psi * n_up;
  }
}

/**
 * Numerical flux function of a Riemann solver in the frame of a face: that of the same solver of
 * SR MHD (gkyl_sr_mhd_frame_numerical_flux_<solver>).
 *
 * @param rp_type Riemann solver.
 * @return Its numerical flux function.
 */
GKYL_CU_DH static inline gkyl_sr_mhd_frame_numerical_flux_t
gr_mhd_numerical_flux_func(enum gkyl_wv_gr_mhd_rp rp_type)
{
  switch (rp_type) {
    case WV_GR_MHD_RP_HLL:
      return gkyl_sr_mhd_frame_numerical_flux_hll;
    case WV_GR_MHD_RP_LAX:
      return gkyl_sr_mhd_frame_numerical_flux_lax;
    default:
      return gkyl_sr_mhd_frame_numerical_flux_hlld;
  }
}

/**
 * Numerical flux through a face at one of its nodes between two states in the coordinate basis: the
 * states go to the frame of the node (the momentum with its legs, the field with their
 * reciprocals), the Riemann solver of SR MHD acts there with the lenr and the shift of the frame
 * (gkyl_sr_mhd_frame_numerical_flux_t), and the flux returns to the coordinate basis.
 *
 * @param numerical_flux Numerical flux function of the Riemann solver.
 * @param divb Divergence scheme (GLM or none).
 * @param eos Equation of state.
 * @param ch Speed of the GLM correction.
 * @param ff Frame of the face node.
 * @param ql Left state.
 * @param qr Right state.
 * @param flux On output, the numerical flux (coordinate basis).
 * @return Largest absolute speed through the face, |lenr s - shift|.
 */
GKYL_CU_DH static inline double
gr_mhd_node_face_flux(
  gkyl_sr_mhd_frame_numerical_flux_t numerical_flux, enum gkyl_wv_mhd_div_constraint divb,
  const struct sr_euler_eos *eos, double ch, const struct gkyl_gr_face_frame *ff, const double *ql,
  const double *qr, double *flux
)
{
  struct gr_mhd_frame frame;
  gr_mhd_frame_from_triple(ff->norm, ff->tau1, ff->tau2, &frame);
  double qll[9], qrl[9], fl[9];
  gr_mhd_to_frame(&frame, ql, qll);
  gr_mhd_to_frame(&frame, qr, qrl);
  struct gkyl_sr_mhd_face face = {.lenr = ff->lenr, .shift = ff->shift[0]};
  double smax = numerical_flux(divb, eos, ch, &face, qll, qrl, fl);
  gr_mhd_from_frame(&frame, fl, flux);
  return smax;
}

/**
 * Numerical flux through a face on a perfectly conducting wall at rest in the coordinates of the
 * spacetime, for solvers that form the exterior state of the wall themselves. The wall moves at
 * v = shift/lenr along the normal in the frame of the face (below the speed of light: the face is
 * outside of every horizon). With GLM the state first takes the normal field of the state and its
 * image (-B_n, psi) decoupled by the GLM correction, B_n* = 0, at fixed primitive variables
 * (gkyl_sr_mhd_frame_div_states), as on the interior faces. The MHD part is solved in the rest
 * frame of the wall, without the divergence scheme, between the state and its mirror image there
 * (the normal four-velocity and the normal field reversed, as gr_mhd_wall_image): by symmetry
 * nothing crosses the wall but the normal momentum, at the rate p_w of the solver (the normal
 * velocity and the normal field vanish on the wall, and with them the fluxes of D, tau, the
 * tangential momentum and the field). Back in the frame of the face and through the face at rest
 * in the coordinates, the flux lenr f - shift q is lenr p_w for the normal momentum, shift p_w for
 * tau and zero for D, the tangential momentum and the tangential field (as
 * gr_euler_wall_numerical_flux). With GLM, B_n and psi take the upwind flux of the linear system
 * of the face, f = lenr c_h (psi, B_n) - shift (B_n, psi) with speeds -+lenr c_h - shift, between
 * the state and its image (-B_n, psi).
 *
 * @param numerical_flux Numerical flux function of the Riemann solver.
 * @param divb Divergence scheme (GLM or none).
 * @param eos Equation of state.
 * @param ch Speed of the GLM correction.
 * @param lenr lenr of the face, above |shift|.
 * @param shift Shift through the face.
 * @param edge_sign -1: the state is right of the face (its image left of it); +1: the state is left
 *   of the face.
 * @param q State in the frame of the face.
 * @param flux On output, the numerical flux in the frame.
 * @return Largest absolute speed through the face, |lenr s - shift| (the speeds of the solver in
 *   the rest frame of the wall seen in the frame of the face, and those of the GLM waves).
 */
GKYL_CU_DH static inline double
gr_mhd_wall_numerical_flux(
  gkyl_sr_mhd_frame_numerical_flux_t numerical_flux, enum gkyl_wv_mhd_div_constraint divb,
  const struct sr_euler_eos *eos, double ch, double lenr, double shift, int edge_sign,
  const double *q, double *flux
)
{
  // The state in the rest frame of the wall (B_n does not change under the boost along the
  // normal) and its mirror image, with GLM on the decoupled normal field B_n* = 0.
  struct gkyl_sr_mhd_prim p, pw;
  gkyl_sr_mhd_frame_prim(eos, q, &p);
  double v = shift / lenr, winv2 = (1.0 - v) * (1.0 + v), g = 1.0 / sqrt(winv2);
  const double B[3] = {divb == GKYL_MHD_DIVB_GLM ? 0.0 : q[5], q[6], q[7]};
  double ez = -(p.v[0] * B[1] - p.v[1] * B[0]), ey = -(p.v[2] * B[0] - p.v[0] * B[2]);
  double bw[3] = {B[0], g * (B[1] + v * ez), g * (B[2] - v * ey)};
  double uw[3] = {g * (p.u[0] - v * p.w), p.u[1], p.u[2]};
  gkyl_sr_mhd_prim_init(eos, p.rho, p.theta, uw, bw, &pw);
  double qw[9], qm[9], fw[9];
  gkyl_sr_mhd_frame_cons(&pw, bw, 0.0, qw);
  for (int i = 0; i < 9; ++i) {
    qm[i] = qw[i];
  }
  qm[1] = -qw[1];
  qm[5] = -qw[5];
  const double *qa = edge_sign < 0 ? qm : qw;
  const double *qb = edge_sign < 0 ? qw : qm;
  struct gkyl_sr_mhd_face flat = gkyl_sr_mhd_frame_face_flat();
  double s = fmin(numerical_flux(GKYL_MHD_DIVB_NONE, eos, 0.0, &flat, qa, qb, fw), 1.0);
  for (int i = 0; i < 9; ++i) {
    flux[i] = 0.0;
  }
  flux[1] = lenr * fw[1];
  flux[4] = shift * fw[1];
  double smax = lenr * s * winv2 / (1.0 - s * fabs(v));
  if (divb == GKYL_MHD_DIVB_GLM) {
    // u = (B_n, psi) on the two sides; the jump u_r - u_l = a_m (1, -1) + a_p (1, 1).
    double bn = edge_sign < 0 ? -q[5] : q[5];
    double ul[2] = {bn, q[8]}, ur[2] = {-bn, q[8]};
    double lm = -lenr * ch - shift, lp = lenr * ch - shift;
    double d0 = ur[0] - ul[0], d1 = ur[1] - ul[1];
    double am = 0.5 * (d0 - d1), ap = 0.5 * (d0 + d1);
    flux[5] = lenr * ch * ul[1] - shift * ul[0] + fmin(lm, 0.0) * am + fmin(lp, 0.0) * ap;
    flux[8] = lenr * ch * ul[0] - shift * ul[1] - fmin(lm, 0.0) * am + fmin(lp, 0.0) * ap;
    smax = fmax(smax, lenr * ch + fabs(shift));
  }
  return smax;
}

/**
 * Numerical flux through a face of an edge of the domain at one of its nodes, in the coordinate
 * basis: that of a wall (gr_mhd_wall_numerical_flux) or that of the Riemann solver between the
 * state and an exterior state, each taken to the frame of the node with its own legs.
 *
 * @param numerical_flux Numerical flux function of the Riemann solver.
 * @param divb Divergence scheme (GLM or none).
 * @param eos Equation of state.
 * @param ch Speed of the GLM correction.
 * @param ff Frame of the face node.
 * @param ff_ext Legs along which the exterior state is taken (norm, tau1, tau2 are read).
 * @param edge_sign -1: the state is right of the face (the exterior state left of it); +1: the
 *   state is left of the face.
 * @param is_wall 1: the edge is a wall (q_ext is not used); 0: it is open to the exterior state.
 * @param q State (coordinate basis).
 * @param q_ext Exterior state (coordinate basis).
 * @param flux On output, the numerical flux (coordinate basis).
 * @return Largest absolute speed through the face.
 */
GKYL_CU_DH static inline double
gr_mhd_node_edge_flux(
  gkyl_sr_mhd_frame_numerical_flux_t numerical_flux, enum gkyl_wv_mhd_div_constraint divb,
  const struct sr_euler_eos *eos, double ch, const struct gkyl_gr_face_frame *ff,
  const struct gkyl_gr_face_frame *ff_ext, int edge_sign, int is_wall, const double *q,
  const double *q_ext, double *flux
)
{
  struct gr_mhd_frame frame;
  gr_mhd_frame_from_triple(ff->norm, ff->tau1, ff->tau2, &frame);
  double ql[9], fl[9], smax;
  gr_mhd_to_frame(&frame, q, ql);
  if (is_wall) {
    smax = gr_mhd_wall_numerical_flux(
      numerical_flux, divb, eos, ch, ff->lenr, ff->shift[0], edge_sign, ql, fl
    );
  } else {
    struct gr_mhd_frame frame_ext;
    gr_mhd_frame_from_triple(ff_ext->norm, ff_ext->tau1, ff_ext->tau2, &frame_ext);
    double qel[9];
    gr_mhd_to_frame(&frame_ext, q_ext, qel);
    struct gkyl_sr_mhd_face face = {.lenr = ff->lenr, .shift = ff->shift[0]};
    const double *qa = edge_sign < 0 ? qel : ql;
    const double *qb = edge_sign < 0 ? ql : qel;
    smax = numerical_flux(divb, eos, ch, &face, qa, qb, fl);
  }
  gr_mhd_from_frame(&frame, fl, flux);
  return smax;
}

/**
 * Rest-frame density, velocity seen by the Eulerian observer and pressure of a state at a volume
 * node, for output: the recovery in the frame of the node, without the factor sqrt(gamma) of the
 * state.
 *
 * @param eos Equation of state.
 * @param node Geometry of the node (the legs of its frame are read).
 * @param q State sqrt(gamma) [D, S_i, tau, B^i, psi] (coordinate basis).
 * @param v On output, [rho, v^x, v^y, v^z, p] (velocity with its index up, coordinate basis).
 */
GKYL_CU_DH static inline void
gr_mhd_node_prim_out(
  const struct sr_euler_eos *eos, const struct gkyl_gr_node_geom *node, const double *q, double *v
)
{
  struct gr_mhd_frame frame;
  gr_mhd_frame_from_triple(node->frame.norm, node->frame.tau1, node->frame.tau2, &frame);
  double ql[9], rsq = 1.0 / frame.sqrt_det;
  gr_mhd_to_frame(&frame, q, ql);
  for (int i = 0; i < 9; ++i) {
    ql[i] *= rsq;
  }
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(eos, ql, &p);
  v[0] = p.rho;
  for (int i = 0; i < 3; ++i) {
    v[1 + i] = p.v[0] * frame.e[0][i] + p.v[1] * frame.e[1][i] + p.v[2] * frame.e[2][i];
  }
  v[4] = p.rho * p.theta;
}

/**
 * Bound of the largest characteristic speed of a state at a volume node in any direction, in the
 * frame of the Eulerian observer (gkyl_sr_mhd_frame_speed_bound): the speed c_h of an adaptive GLM
 * correction.
 *
 * @param eos Equation of state.
 * @param ff Frame of the node (norm, tau1, tau2 are read).
 * @param q State (coordinate basis, without its density factor).
 * @return The bound.
 */
GKYL_CU_DH static inline double
gr_mhd_node_speed_bound(
  const struct sr_euler_eos *eos, const struct gkyl_gr_face_frame *ff, const double *q
)
{
  struct gr_mhd_frame frame;
  gr_mhd_frame_from_triple(ff->norm, ff->tau1, ff->tau2, &frame);
  double ql[9];
  gr_mhd_to_frame(&frame, q, ql);
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(eos, ql, &p);
  return gkyl_sr_mhd_frame_speed_bound(&p);
}

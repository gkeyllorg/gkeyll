#pragma once

// Private header of wv_gr_ultra_rel_euler: the object and the functions of the general
// relativistic Euler equations of an ultra-relativistic gas that take the geometry as arguments,
// for the state sqrt(gamma) [E, S_x, S_y, S_z] (gkyl_wv_gr_ultra_rel_euler.h), and the wave
// functions of the object. The functions are static and GKYL_CU_DH so that other solvers can
// include them and the object has a device copy.

#include <float.h>
#include <math.h>

#include <gkyl_gr_metric_point.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>
#include <gkyl_wv_sr_ultra_rel_euler_priv.h>

// Riemann problem of a face: its two sides in the frame of the face, with their primitive
// variables, fluxes and characteristic speeds (sr_ultra_rel_euler_riemann_sides).
struct gr_ultra_rel_euler_riemann {
  double gas_gamma; // Adiabatic index.
  const double *ql, *qr; // The two sides.
  struct sr_ultra_rel_euler_prim pl, pr; // Their primitive variables.
  double fl[4], fr[4]; // Their fluxes in the frame.
  double lam[4]; // Their characteristic speeds in the frame.
};

// Type of the waves and speeds (in the frame) of a Riemann solver for the Riemann problem of a
// face with its lenr and shift, in num_waves places.
typedef void (*gr_ultra_rel_euler_face_waves_t)(
  const struct gr_ultra_rel_euler_riemann *rp, double lenr, double shift_n, int num_waves,
  double *waves, double *s
);

struct wv_gr_ultra_rel_euler {
  // Flat object: its base is the base of this object, and the special relativistic functions
  // called with that base find their adiabatic index in it.
  struct wv_sr_ultra_rel_euler sr;
  enum gkyl_wv_gr_ultra_rel_euler_rp rp_type; // Riemann solver.
  // Waves of rp_type (set with the wave functions).
  gr_ultra_rel_euler_face_waves_t face_waves_func;

  // Geometry of the face of the next calls of the wave functions, set by
  // gr_ultra_rel_euler_set_face_geom. It is state of the object, on the host and in the device
  // copy alike: device code that sets the face of the device copy must not share it between
  // threads.
  double lenr; // lenr of the face.
  double shift_n; // Shift through the face.
  double norm[3], tau1[3], tau2[3]; // Orthonormal triple of the face.

  enum gkyl_wv_excision_bc excision_bc; // Boundary condition of the surface of the masked cells.
};

// The momentum has its index down: its frame components are its contractions with the triple
// (the special relativistic function), and it is rebuilt with the reciprocal triple.
GKYL_CU_DH static inline void
gr_ultra_rel_euler_frame_rot_to_local(
  const double *tau1, const double *tau2, const double *norm, const double *GKYL_RESTRICT qglobal,
  double *GKYL_RESTRICT qlocal
)
{
  sr_ultra_rel_euler_frame_rot_to_local(tau1, tau2, norm, qglobal, qlocal);
}

GKYL_CU_DH static inline void
gr_ultra_rel_euler_frame_rot_to_global(
  const double *tau1, const double *tau2, const double *norm, const double *GKYL_RESTRICT qlocal,
  double *GKYL_RESTRICT qglobal
)
{
  double conorm[3], cotau1[3], cotau2[3];
  gkyl_gr_metric_point_recip_triple(norm, tau1, tau2, conorm, cotau1, cotau2);
  qglobal[0] = qlocal[0];
  for (int i = 0; i < 3; ++i) {
    qglobal[1 + i] = qlocal[1] * conorm[i] + qlocal[2] * cotau1[i] + qlocal[3] * cotau2[i];
  }
}

// Rotations of the wave equation object.
GKYL_CU_DH static inline void
gr_ultra_rel_euler_rot_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  gr_ultra_rel_euler_frame_rot_to_local(tau1, tau2, norm, qglobal, qlocal);
}

GKYL_CU_DH static inline void
gr_ultra_rel_euler_rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  gr_ultra_rel_euler_frame_rot_to_global(tau1, tau2, norm, qlocal, qglobal);
}

/**
 * Lax waves in the curved coordinates: the flux through the face is lenr f - shift q and the two
 * waves move at -+ the largest |lenr lambda - shift|. The speeds are returned in the frame,
 * (-+amax + shift)/lenr, so that the map lenr s - shift gives -+amax.
 *
 * @param ql Left state in the frame of the face.
 * @param qr Right state in the frame of the face.
 * @param fl Flux of ql in the frame.
 * @param fr Flux of qr in the frame.
 * @param lam Characteristic speeds of the two states in the frame (see
 *   sr_ultra_rel_euler_riemann_sides).
 * @param lenr lenr of the face.
 * @param shift_n Shift through the face.
 * @param waves On output, 2 waves.
 * @param s On output, 2 speeds in the frame.
 */
GKYL_CU_DH static inline void
gr_ultra_rel_euler_lax_waves(
  const double *ql, const double *qr, const double *fl, const double *fr, const double *lam,
  double lenr, double shift_n, double *waves, double *s
)
{
  double amax = DBL_MIN;
  for (int k = 0; k < 4; ++k) {
    amax = fmax(amax, fabs(lenr * lam[k] - shift_n));
  }
  for (int i = 0; i < 4; ++i) {
    double dq = qr[i] - ql[i];
    double df = lenr * (fr[i] - fl[i]) - shift_n * dq;
    waves[i] = 0.5 * (dq - df / amax);
    waves[4 + i] = 0.5 * (dq + df / amax);
  }
  s[0] = (-amax + shift_n) / lenr;
  s[1] = (amax + shift_n) / lenr;
}

/**
 * Numerical flux through a face in the coordinates of the spacetime from the waves and speeds (in
 * the frame of the face) of a Riemann solver: lenr f(q_l) - shift q_l +
 * sum_k min(lenr s_k - shift, 0) W_k.
 *
 * @param nwaves Number of waves.
 * @param waves Waves in the frame (4 components each).
 * @param s Their speeds in the frame.
 * @param ql Left state in the frame of the face.
 * @param fl Its flux in the frame.
 * @param lenr lenr of the face, lapse times the length of the covector of the face.
 * @param shift_n Shift through the face.
 * @param flux On output, the numerical flux in the frame.
 * @return Largest absolute wave speed through the face, |lenr s_k - shift|.
 */
GKYL_CU_DH static inline double
gr_ultra_rel_euler_waves_flux(
  int nwaves, const double *waves, const double *s, const double *ql, const double *fl, double lenr,
  double shift_n, double *flux
)
{
  double amdq[4];
  double smax = 0.0;
  for (int i = 0; i < 4; ++i) {
    amdq[i] = 0.0;
  }
  for (int k = 0; k < nwaves; ++k) {
    double sc = lenr * s[k] - shift_n;
    double sm = fmin(0.0, sc);
    smax = fmax(smax, fabs(sc));
    for (int i = 0; i < 4; ++i) {
      amdq[i] += sm * waves[4 * k + i];
    }
  }
  for (int i = 0; i < 4; ++i) {
    flux[i] = lenr * fl[i] - shift_n * ql[i] + amdq[i];
  }
  return smax;
}

// Numerical flux through a face of a Riemann solver between two states in the orthonormal frame of
// the face (x along the normal), in the coordinates of the spacetime, the type of the functions
// gr_ultra_rel_euler_numerical_flux_<solver>: the adiabatic index, the two states in the frame of the face, lenr of
// the face (lapse times the length of its covector), the shift through the face, and on output
// the numerical flux in the frame (gr_ultra_rel_euler_waves_flux), with the waves and speeds of the solver in
// the frame (HLLC or HLL), or of the Lax flux in the curved coordinates. Returns the largest
// absolute wave speed through the face, |lenr s_k - shift|. The primitive variables of each state
// are recovered once. With lenr = 1 and shift = 0 the HLLC and HLL fluxes are those of
// sr_ultra_rel_euler_numerical_flux_t.
typedef double (*gr_ultra_rel_euler_numerical_flux_t)(
  double gas_gamma, const double *ql, const double *qr, double lenr, double shift_n, double *flux
);

GKYL_CU_DH static inline double
gr_ultra_rel_euler_numerical_flux_hllc(
  double gas_gamma, const double *ql, const double *qr, double lenr, double shift_n, double *flux
)
{
  struct sr_ultra_rel_euler_prim pl, pr;
  double fl[4], fr[4], lam[4], waves[12], s[3];
  sr_ultra_rel_euler_riemann_sides(gas_gamma, ql, qr, &pl, &pr, fl, fr, lam);
  sr_ultra_rel_euler_hllc_waves(ql, qr, &pl, &pr, fl, fr, lam, waves, s);
  return gr_ultra_rel_euler_waves_flux(3, waves, s, ql, fl, lenr, shift_n, flux);
}

GKYL_CU_DH static inline double
gr_ultra_rel_euler_numerical_flux_hll(
  double gas_gamma, const double *ql, const double *qr, double lenr, double shift_n, double *flux
)
{
  struct sr_ultra_rel_euler_prim pl, pr;
  double fl[4], fr[4], lam[4], waves[12], s[3];
  sr_ultra_rel_euler_riemann_sides(gas_gamma, ql, qr, &pl, &pr, fl, fr, lam);
  sr_ultra_rel_euler_hll_waves(ql, qr, fl, fr, lam, waves, s);
  return gr_ultra_rel_euler_waves_flux(2, waves, s, ql, fl, lenr, shift_n, flux);
}

GKYL_CU_DH static inline double
gr_ultra_rel_euler_numerical_flux_lax(
  double gas_gamma, const double *ql, const double *qr, double lenr, double shift_n, double *flux
)
{
  struct sr_ultra_rel_euler_prim pl, pr;
  double fl[4], fr[4], lam[4], waves[12], s[3];
  sr_ultra_rel_euler_riemann_sides(gas_gamma, ql, qr, &pl, &pr, fl, fr, lam);
  gr_ultra_rel_euler_lax_waves(ql, qr, fl, fr, lam, lenr, shift_n, waves, s);
  return gr_ultra_rel_euler_waves_flux(2, waves, s, ql, fl, lenr, shift_n, flux);
}

/**
 * Numerical flux function of a Riemann solver (gr_ultra_rel_euler_numerical_flux_<solver>).
 *
 * @param rp_type Riemann solver.
 * @return Its numerical flux function.
 */
GKYL_CU_DH static inline gr_ultra_rel_euler_numerical_flux_t
gr_ultra_rel_euler_numerical_flux_func(enum gkyl_wv_gr_ultra_rel_euler_rp rp_type)
{
  switch (rp_type) {
    case WV_GR_ULTRA_REL_EULER_RP_HLL:
      return gr_ultra_rel_euler_numerical_flux_hll;
    case WV_GR_ULTRA_REL_EULER_RP_LAX:
      return gr_ultra_rel_euler_numerical_flux_lax;
    default:
      return gr_ultra_rel_euler_numerical_flux_hllc;
  }
}

/**
 * Mirror image of a state in a wall at rest in the coordinates of the spacetime, the exterior state
 * of the wall for solvers that hold it in ghost cells. The wall moves at v = shift_n/lenr along the
 * normal in the frame of the face (below the speed of light: the face is outside of every horizon).
 * In the rest frame of the wall the image has the opposite normal velocity and the same pressure.
 * Back in the frame of the face E + p = (e + p) W^2 is multiplied by a^2, the tangential momentum by
 * a, and the normal momentum is (E + p) a (2 v - (1 + v^2) v_n)/(1 - v^2), with
 * a = (1 + v^2 - 2 v v_n)/(1 - v^2). An empty state is its own image.
 *
 * @param gas_gamma Adiabatic index.
 * @param lenr lenr of the face, above |shift_n|.
 * @param shift_n Shift through the face.
 * @param q State in the frame of the face.
 * @param q_image On output, its image in the frame of the face.
 */
GKYL_CU_DH static inline void
gr_ultra_rel_euler_wall_image(
  double gas_gamma, double lenr, double shift_n, const double *q, double *q_image
)
{
  for (int i = 0; i < 4; ++i) {
    q_image[i] = q[i];
  }
  if (q[0] > 0.0) {
    struct sr_ultra_rel_euler_prim pv;
    sr_ultra_rel_euler_prim_vars(gas_gamma, q, &pv);
    double v = shift_n / lenr, winv2 = (1.0 - v) * (1.0 + v);
    double a = (1.0 + v * v - 2.0 * v * pv.v[0]) / winv2, enth = q[0] + pv.p;
    q_image[0] = enth * a * a - pv.p;
    q_image[1] = enth * a * (2.0 * v - (1.0 + v * v) * pv.v[0]) / winv2;
    q_image[2] = a * q[2];
    q_image[3] = a * q[3];
  }
}

/**
 * Numerical flux through a face on a wall at rest in the coordinates of the spacetime. The wall
 * moves at v = shift_n/lenr along the normal in the frame of the face (below the speed of light:
 * the face is outside of every horizon). The Riemann problem is solved in the rest frame of the
 * wall, between the state and its mirror image there: by symmetry nothing crosses the wall but
 * the momentum along its normal, at the rate p_w of the solver. Back in the frame of the face and
 * through the face at rest in the coordinates, the flux lenr f - shift q is lenr p_w for the
 * normal momentum, shift_n p_w for the energy and zero for the tangential momentum.
 *
 * @param numerical_flux Numerical flux function of the Riemann solver.
 * @param gas_gamma Adiabatic index.
 * @param lenr lenr of the face, above |shift_n|.
 * @param shift_n Shift through the face.
 * @param edge_sign -1: the state is right of the face (its mirror image left of it); +1: the state
 *   is left of the face.
 * @param q State in the frame of the face.
 * @param flux On output, the numerical flux in the frame.
 * @return Largest absolute wave speed through the face, |lenr s_k - shift| (the speeds s_k of the
 *   solver in the rest frame of the wall, at most that of light, seen in the frame of the face).
 */
GKYL_CU_DH static inline double
gr_ultra_rel_euler_wall_numerical_flux(
  gr_ultra_rel_euler_numerical_flux_t numerical_flux, double gas_gamma, double lenr, double shift_n,
  int edge_sign, const double *q, double *flux
)
{
  // The state in the rest frame of the wall and its mirror image. The boost multiplies
  // E + p = (e + p) W^2 by a^2 and the tangential momentum (E + p) v_t by a, with
  // a = (1 - v v_n)/sqrt(1 - v^2).
  struct sr_ultra_rel_euler_prim pv;
  sr_ultra_rel_euler_prim_vars(gas_gamma, q, &pv);
  double v = shift_n / lenr, winv2 = (1.0 - v) * (1.0 + v);
  double a = (1.0 - v * pv.v[0]) / sqrt(winv2), enth = q[0] + pv.p;
  const double qw[4] = {
    enth * a * a - pv.p, enth * a * (pv.v[0] - v) / sqrt(winv2), a * q[2], a * q[3]
  };
  const double qm[4] = {qw[0], -qw[1], qw[2], qw[3]};
  const double *ql = edge_sign < 0 ? qm : qw;
  const double *qr = edge_sign < 0 ? qw : qm;
  double fw[4];
  double s = fmin(numerical_flux(gas_gamma, ql, qr, 1.0, 0.0, fw), 1.0);

  flux[0] = shift_n * fw[1];
  flux[1] = lenr * fw[1];
  flux[2] = 0.0;
  flux[3] = 0.0;
  return lenr * s * winv2 / (1.0 - s * fabs(v));
}

/**
 * Numerical flux through a face on an edge of a domain: that of a wall
 * (gr_ultra_rel_euler_wall_numerical_flux) or that between the state and an exterior state
 * (gr_ultra_rel_euler_numerical_flux_t).
 *
 * @param numerical_flux Numerical flux function of the Riemann solver.
 * @param gas_gamma Adiabatic index.
 * @param lenr lenr of the face.
 * @param shift_n Shift through the face.
 * @param edge_sign -1: the state is right of the face (the exterior state left of it); +1: the
 *   state is left of the face.
 * @param is_wall 1: the edge is a wall (q_ext is not used); 0: it is open to the exterior state.
 * @param q State in the frame of the face.
 * @param q_ext Exterior state in the frame of the face.
 * @param flux On output, the numerical flux in the frame.
 * @return Largest absolute wave speed through the face, |lenr s_k - shift|.
 */
GKYL_CU_DH static inline double
gr_ultra_rel_euler_edge_numerical_flux(
  gr_ultra_rel_euler_numerical_flux_t numerical_flux, double gas_gamma, double lenr, double shift_n,
  int edge_sign, int is_wall, const double *q, const double *q_ext, double *flux
)
{
  if (is_wall) {
    return gr_ultra_rel_euler_wall_numerical_flux(
      numerical_flux, gas_gamma, lenr, shift_n, edge_sign, q, flux
    );
  }
  const double *ql = edge_sign < 0 ? q_ext : q;
  const double *qr = edge_sign < 0 ? q : q_ext;
  return numerical_flux(gas_gamma, ql, qr, lenr, shift_n, flux);
}

/**
 * Primitive variables of a state at a point from its components in an orthonormal frame at the
 * point, for solvers that work at nodes: the velocity seen by the Eulerian observer with its
 * index up in the coordinate basis, the pressure (times sqrt(gamma), as the state), the sound
 * speed squared and 1/W^2.
 *
 * @param gas_gamma Adiabatic index.
 * @param norm First leg of the frame (contravariant components).
 * @param tau1 Second leg of the frame.
 * @param tau2 Third leg of the frame.
 * @param q State sqrt(gamma) [E, S_i], admissible in the metric of the point.
 * @param prim On output, [v^x, v^y, v^z, sqrt(gamma) p, cs^2, 1/W^2].
 */
GKYL_CU_DH static inline void
gr_ultra_rel_euler_node_prim(
  double gas_gamma, const double *norm, const double *tau1, const double *tau2, const double *q,
  double *prim
)
{
  double qlocal[4];
  struct sr_ultra_rel_euler_prim pv;
  gr_ultra_rel_euler_frame_rot_to_local(tau1, tau2, norm, q, qlocal);
  sr_ultra_rel_euler_prim_vars(gas_gamma, qlocal, &pv);
  for (int i = 0; i < 3; ++i) {
    prim[i] = pv.v[0] * norm[i] + pv.v[1] * tau1[i] + pv.v[2] * tau2[i];
  }
  prim[3] = pv.p;
  prim[4] = gas_gamma - 1.0;
  prim[5] = pv.w2inv;
}

/**
 * Flux of a state along a direction a of a grid at a point, in the coordinates of the spacetime:
 * rjac sum_i jac_dual[i] (lapse f^i - shift^i q), with jac_dual[i] = J e^a_i (J the Jacobian of
 * the map of the grid times sqrt(gamma), e^a the dual vector of direction a) and rjac the
 * reciprocal of the projection of J at the point. f^i is homogeneous of degree one in the state,
 * so that a state densitized by 1/rjac gives the flux of the state densitized by J.
 *
 * @param lapse Lapse at the point.
 * @param shift Shift at the point.
 * @param rjac Reciprocal of the projection of J at the point.
 * @param jac_dual J e^a_i at the point.
 * @param q State.
 * @param prim Its primitive variables (see gr_ultra_rel_euler_node_prim).
 * @param flux On output, the flux.
 */
GKYL_CU_DH static inline void
gr_ultra_rel_euler_node_flux(
  double lapse, const double *shift, double rjac, const double *jac_dual, const double *q,
  const double *prim, double *flux
)
{
  double adv = 0.0, vel = 0.0;
  for (int i = 0; i < 3; ++i) {
    adv += jac_dual[i] * (lapse * prim[i] - shift[i]);
    vel += jac_dual[i] * prim[i];
  }
  adv *= rjac;
  double lapse_p = rjac * lapse * prim[3];
  flux[0] = q[0] * adv + lapse_p * vel;
  for (int i = 0; i < 3; ++i) {
    flux[1 + i] = q[1 + i] * adv + lapse_p * jac_dual[i];
  }
}

/**
 * Rest-frame energy density and velocity seen by the Eulerian observer of a state at a node, for
 * output: the recovery in the frame of the node, without the factor sqrt(gamma) of the state.
 *
 * @param gas_gamma Adiabatic index.
 * @param node Geometry of the node.
 * @param q State sqrt(gamma) [E, S_i], admissible in the metric of the node.
 * @param v On output, [e, v^x, v^y, v^z] (velocity with its index up, coordinate basis).
 */
GKYL_CU_DH static inline void
gr_ultra_rel_euler_node_prim_out(
  double gas_gamma, const struct gkyl_gr_node_geom *node, const double *q, double *v
)
{
  const struct gkyl_gr_face_frame *frame = &node->frame;
  double qlocal[4], inv[3][3];
  struct sr_ultra_rel_euler_prim pv;
  gr_ultra_rel_euler_frame_rot_to_local(frame->tau1, frame->tau2, frame->norm, q, qlocal);
  sr_ultra_rel_euler_prim_vars(gas_gamma, qlocal, &pv);
  v[0] = pv.e / sqrt(gkyl_gr_metric_point_inv(&node->metric, inv));
  for (int i = 0; i < 3; ++i) {
    v[1 + i] = pv.v[0] * frame->norm[i] + pv.v[1] * frame->tau1[i] + pv.v[2] * frame->tau2[i];
  }
}

GKYL_CU_DH static inline void
gr_ultra_rel_euler_set_face_geom(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir
)
{
  // The object is handed the face by the solver that owns it; the face is its only state.
  struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of((struct gkyl_wv_eqn *)eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  gr_ultra_rel_euler->lenr = geom->lenr[dir];
  gr_ultra_rel_euler->shift_n = geom->shift[dir][0];
  for (int i = 0; i < 3; ++i) {
    gr_ultra_rel_euler->norm[i] = geom->norm[dir][i];
    gr_ultra_rel_euler->tau1[i] = geom->tau1[dir][i];
    gr_ultra_rel_euler->tau2[i] = geom->tau2[dir][i];
  }
}

// Waves of the Lax flux in the curved coordinates (gr_ultra_rel_euler_lax_waves); a third wave
// carries nothing.
GKYL_CU_DH static void
gr_ultra_rel_euler_face_waves_lax(
  const struct gr_ultra_rel_euler_riemann *rp, double lenr, double shift_n, int num_waves,
  double *waves, double *s
)
{
  gr_ultra_rel_euler_lax_waves(rp->ql, rp->qr, rp->fl, rp->fr, rp->lam, lenr, shift_n, waves, s);
  for (int k = 2; k < num_waves; ++k) {
    s[k] = s[1];
  }
}

// The two outer waves of HLL in the frame, put in the first and last places.
GKYL_CU_DH static void
gr_ultra_rel_euler_face_waves_hll(
  const struct gr_ultra_rel_euler_riemann *rp, double lenr, double shift_n, int num_waves,
  double *waves, double *s
)
{
  double w2[8], s2[2];
  sr_ultra_rel_euler_hll_waves(rp->ql, rp->qr, rp->fl, rp->fr, rp->lam, w2, s2);
  for (int i = 0; i < 4; ++i) {
    waves[i] = w2[i];
    waves[4 * (num_waves - 1) + i] = w2[4 + i];
  }
  s[0] = s2[0];
  s[num_waves - 1] = s2[1];
  for (int k = 1; k < num_waves - 1; ++k) {
    s[k] = 0.5 * (s2[0] + s2[1]);
  }
}

// The three waves of HLLC in the frame.
GKYL_CU_DH static void
gr_ultra_rel_euler_face_waves_hllc(
  const struct gr_ultra_rel_euler_riemann *rp, double lenr, double shift_n, int num_waves,
  double *waves, double *s
)
{
  sr_ultra_rel_euler_hllc_waves(rp->ql, rp->qr, &rp->pl, &rp->pr, rp->fl, rp->fr, rp->lam, waves, s);
}

// Waves and speeds of the face between ql and qr in the frame of the face: those of the solver of
// the object (high order) or of the Lax flux (low order). A masked (excised) side (phi < 0) is,
// with is_wall, the image of the live side in a wall at rest in the coordinates of the spacetime
// (gr_ultra_rel_euler_wall_image), and the Riemann solver of the object acts between the two;
// without it, a copy of the live side, an outflow boundary: the face carries the flux of the live
// state and no waves.
GKYL_CU_DH static inline double
gr_ultra_rel_euler_wave_side(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  const double phil, const double phir, bool is_wall, double *waves, double *s
)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  int num_waves = eqn->num_waves;
  for (int i = 0; i < 4 * num_waves; ++i) {
    waves[i] = 0.0;
  }
  for (int k = 0; k < num_waves; ++k) {
    s[k] = 0.0;
  }
  if (phil < 0.0 && phir < 0.0) {
    return 0.0;
  }

  double lenr = gr_ultra_rel_euler->lenr, shift_n = gr_ultra_rel_euler->shift_n;
  bool masked = phil < 0.0 || phir < 0.0, is_copy = masked && !is_wall;
  const double *q_live = phil < 0.0 ? qr : ql;
  double q_image[4];
  const double *q_masked = q_live;
  if (masked && is_wall) {
    gr_ultra_rel_euler_wall_image(gr_ultra_rel_euler->sr.gas_gamma, lenr, shift_n, q_live, q_image);
    q_masked = q_image;
  }
  struct gr_ultra_rel_euler_riemann rp;
  rp.gas_gamma = gr_ultra_rel_euler->sr.gas_gamma;
  rp.ql = phil < 0.0 ? q_masked : ql;
  rp.qr = phir < 0.0 ? q_masked : qr;
  sr_ultra_rel_euler_riemann_sides(rp.gas_gamma, rp.ql, rp.qr, &rp.pl, &rp.pr, rp.fl, rp.fr, rp.lam);
  if (is_copy) {
    // Both sides take the one evaluation of the live state, so the jumps are exactly zero.
    rp.pr = rp.pl;
    for (int i = 0; i < 4; ++i) {
      rp.fr[i] = rp.fl[i];
    }
    rp.lam[2] = rp.lam[0];
    rp.lam[3] = rp.lam[1];
  }
  const double *lam = rp.lam;
  double lam_max = fmax(fmax(fabs(lam[0]), fabs(lam[1])), fmax(fabs(lam[2]), fabs(lam[3])));

  if (type == GKYL_WV_LOW_ORDER_FLUX) {
    gr_ultra_rel_euler_face_waves_lax(&rp, lenr, shift_n, num_waves, waves, s);
  } else if (is_copy) {
    // Next to a copy the two states are equal, and HLL waves are then exactly zero (HLLC's are
    // round-off).
    gr_ultra_rel_euler_face_waves_hll(&rp, lenr, shift_n, num_waves, waves, s);
  } else {
    gr_ultra_rel_euler->face_waves_func(&rp, lenr, shift_n, num_waves, waves, s);
  }
  return lam_max;
}

// Wave function of an object whose excision surface is an outflow boundary.
GKYL_CU_DH static inline double
gr_ultra_rel_euler_wave(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, const double phil, const double phir, double *waves, double *s
)
{
  return gr_ultra_rel_euler_wave_side(eqn, type, ql, qr, phil, phir, false, waves, s);
}

// Wave function of an object whose excision surface is a wall.
GKYL_CU_DH static inline double
gr_ultra_rel_euler_wave_excision_wall(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, const double phil, const double phir, double *waves, double *s
)
{
  return gr_ultra_rel_euler_wave_side(eqn, type, ql, qr, phil, phir, true, waves, s);
}

// Wave function of an object whose masked cells hold a state: the face of two live cells, and
// nothing between two masked cells.
GKYL_CU_DH static inline double
gr_ultra_rel_euler_wave_excision_held(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, const double phil, const double phir, double *waves, double *s
)
{
  double phi = phil < 0.0 && phir < 0.0 ? -1.0 : 1.0;
  return gr_ultra_rel_euler_wave_side(eqn, type, ql, qr, phi, phi, false, waves, s);
}

// Fluctuations from the waves and their speeds through the face (none next to a copy of the live
// side); a masked cell takes none.
GKYL_CU_DH static inline void
gr_ultra_rel_euler_qfluct(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  const double phil, const double phir, const double *waves, const double *s, double *amdq,
  double *apdq
)
{
  sr_ultra_rel_euler_qfluct_waves(eqn->num_waves, waves, s, amdq, apdq);
  if (phil < 0.0) {
    for (int i = 0; i < eqn->num_equations; ++i) {
      amdq[i] = 0.0;
    }
  }
  if (phir < 0.0) {
    for (int i = 0; i < eqn->num_equations; ++i) {
      apdq[i] = 0.0;
    }
  }
}

// Flux of a state in the frame of the face through the face, lenr f - shift q. An empty state
// has no flux.
GKYL_CU_DH static inline void
gr_ultra_rel_euler_flux(const struct gkyl_wv_eqn *eqn, const double *qlocal, double *flux)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  for (int i = 0; i < 4; ++i) {
    flux[i] = 0.0;
  }
  if (qlocal[0] > 0.0) {
    struct sr_ultra_rel_euler_prim prim;
    double fsr[4];
    sr_ultra_rel_euler_prim_vars(gr_ultra_rel_euler->sr.gas_gamma, qlocal, &prim);
    sr_ultra_rel_euler_flux(qlocal, &prim, fsr);
    for (int i = 0; i < 4; ++i) {
      flux[i] = gr_ultra_rel_euler->lenr * fsr[i] - gr_ultra_rel_euler->shift_n * qlocal[i];
    }
  }
}

// Flux of a state through the face the equation was given last (wv_flux_t).
GKYL_CU_DH static inline void
gr_ultra_rel_euler_face_flux(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qlocal, double *flux
)
{
  gr_ultra_rel_euler_flux(eqn, qlocal, flux);
}

// Largest speed of a state in the frame of the current face through the face,
// |lenr lambda - shift|. An empty state has none.
GKYL_CU_DH static inline double
gr_ultra_rel_euler_frame_max_speed(
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler, const double *qlocal
)
{
  if (!(qlocal[0] > 0.0)) {
    return 0.0;
  }
  struct sr_ultra_rel_euler_prim prim;
  double lm, lp;
  sr_ultra_rel_euler_prim_vars(gr_ultra_rel_euler->sr.gas_gamma, qlocal, &prim);
  sr_ultra_rel_euler_speeds(gr_ultra_rel_euler->sr.gas_gamma, &prim, &lm, &lp);
  return fmax(
    fabs(gr_ultra_rel_euler->lenr * lm - gr_ultra_rel_euler->shift_n),
    fabs(gr_ultra_rel_euler->lenr * lp - gr_ultra_rel_euler->shift_n)
  );
}

GKYL_CU_DH static inline double
gr_ultra_rel_euler_flux_jump(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *flux_jump
)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  double fl[4], fr[4];
  gr_ultra_rel_euler_flux(eqn, ql, fl);
  gr_ultra_rel_euler_flux(eqn, qr, fr);
  for (int i = 0; i < 4; ++i) {
    flux_jump[i] = fr[i] - fl[i];
  }
  return fmax(
    gr_ultra_rel_euler_frame_max_speed(gr_ultra_rel_euler, ql),
    gr_ultra_rel_euler_frame_max_speed(gr_ultra_rel_euler, qr)
  );
}

// Frame components of a state in the coordinate basis, with the triple of the current face.
GKYL_CU_DH static inline void
gr_ultra_rel_euler_to_frame(
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler, const double *q, double *qlocal
)
{
  gr_ultra_rel_euler_frame_rot_to_local(
    gr_ultra_rel_euler->tau1, gr_ultra_rel_euler->tau2, gr_ultra_rel_euler->norm, q, qlocal
  );
}

// Invariant domain: E above the length of the momentum, measured in the orthonormal triple of
// the current face.
GKYL_CU_DH static inline bool
gr_ultra_rel_euler_check_inv(const struct gkyl_wv_eqn *eqn, const double *q)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  double qlocal[4];
  gr_ultra_rel_euler_to_frame(gr_ultra_rel_euler, q, qlocal);
  return sr_ultra_rel_euler_q(qlocal) > 0.0;
}

// Largest speed of a state through the current face, |lenr lambda - shift|.
GKYL_CU_DH static inline double
gr_ultra_rel_euler_max_speed(const struct gkyl_wv_eqn *eqn, const double *q)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  double qlocal[4];
  gr_ultra_rel_euler_to_frame(gr_ultra_rel_euler, q, qlocal);
  return gr_ultra_rel_euler_frame_max_speed(gr_ultra_rel_euler, qlocal);
}

// Joint limiter of the Lax pair: E is a scalar, the momentum is one vector.
GKYL_CU_DH static inline void
gr_ultra_rel_euler_lax_limiter(
  const struct gkyl_wv_eqn *eqn, wv_limiter_func_t limiter, int type, const double *wavesl,
  const double *waves, const double *wavesr, double *waves_out
)
{
  const int var_start[3] = {0, 1, 4};
  gkyl_wv_eqn_joint_limit_vars(
    2, var_start, eqn->num_waves, limiter, type, wavesl, waves, wavesr, waves_out
  );
}

// Reflecting wall at rest in the coordinates of the spacetime, on the face of the last call of
// gr_ultra_rel_euler_set_face_geom: the image of the state in the wall, in the frame of the face.
GKYL_CU_DH static inline void
gr_ultra_rel_euler_wall(
  const struct gkyl_wv_eqn *eqn, double t, int nc, const double *skin, double *GKYL_RESTRICT ghost,
  void *ctx
)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  gr_ultra_rel_euler_wall_image(
    gr_ultra_rel_euler->sr.gas_gamma, gr_ultra_rel_euler->lenr, gr_ultra_rel_euler->shift_n, skin,
    ghost
  );
}

/**
 * Set the wave functions of an ultra-relativistic GR Euler object where the caller runs: the
 * host functions on the host, the device functions on the device (in the device copy).
 *
 * @param eqn Base of the ultra-relativistic GR Euler object.
 * @param rp_type Riemann solver.
 * @param excision_bc Boundary condition of the surface of the masked (excised) cells.
 */
GKYL_CU_DH static inline void
gr_ultra_rel_euler_set_funcs(
  struct gkyl_wv_eqn *eqn, enum gkyl_wv_gr_ultra_rel_euler_rp rp_type,
  enum gkyl_wv_excision_bc excision_bc
)
{
  struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  switch (rp_type) {
    case WV_GR_ULTRA_REL_EULER_RP_HLLC:
      gr_ultra_rel_euler->face_waves_func = gr_ultra_rel_euler_face_waves_hllc;
      break;

    case WV_GR_ULTRA_REL_EULER_RP_HLL:
      gr_ultra_rel_euler->face_waves_func = gr_ultra_rel_euler_face_waves_hll;
      break;

    case WV_GR_ULTRA_REL_EULER_RP_LAX:
      gr_ultra_rel_euler->face_waves_func = gr_ultra_rel_euler_face_waves_lax;
      break;
  }
  eqn->waves_func =
    excision_bc == GKYL_WV_EXCISION_REFLECT    ? gr_ultra_rel_euler_wave_excision_wall :
    excision_bc == GKYL_WV_EXCISION_FIXED_FUNC ? gr_ultra_rel_euler_wave_excision_held :
                                                 gr_ultra_rel_euler_wave;
  eqn->qfluct_func = gr_ultra_rel_euler_qfluct;
  eqn->ffluct_func = 0;
  eqn->flux_jump = gr_ultra_rel_euler_flux_jump;

  eqn->check_inv_func = gr_ultra_rel_euler_check_inv;
  eqn->max_speed_func = gr_ultra_rel_euler_max_speed;
  eqn->rotate_to_local_func = gr_ultra_rel_euler_rot_to_local;
  eqn->rotate_to_global_func = gr_ultra_rel_euler_rot_to_global;

  eqn->wall_bc_func = gr_ultra_rel_euler_wall;
  // A no-slip wall at rest with the Eulerian observers: that of a metric without a shift.
  eqn->no_slip_bc_func = sr_ultra_rel_euler_no_slip;

  eqn->cons_to_diag = gkyl_default_cons_to_diag;
  eqn->source_func = gkyl_default_source_func;
  eqn->source_step_func = 0;

  eqn->set_face_geom_func = gr_ultra_rel_euler_set_face_geom;
  eqn->flux_func = gr_ultra_rel_euler_face_flux;
  // The waves of the Lax flux are limited jointly; those of HLLC and HLL one by one.
  eqn->joint_limiter_func =
    rp_type == WV_GR_ULTRA_REL_EULER_RP_LAX ? gr_ultra_rel_euler_lax_limiter : 0;
  eqn->limiter_weights_func = 0;
  eqn->flux_jac_vec_func = 0;
  eqn->sweep_corr_func = 0;
  eqn->char_parts_func = sr_ultra_rel_euler_char_parts;
  eqn->has_char_waves = rp_type == WV_GR_ULTRA_REL_EULER_RP_HLLC;
}

/**
 * Device copy of an ultra-relativistic GR Euler object built on the host, with the device wave
 * functions.
 *
 * @param gr_ultra_rel_euler Ultra-relativistic GR Euler object on the host.
 * @return Base of the device copy.
 */
struct gkyl_wv_eqn *gkyl_wv_gr_ultra_rel_euler_cu_dev_new(
  struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler
);

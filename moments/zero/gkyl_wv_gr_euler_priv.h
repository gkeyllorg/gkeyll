#pragma once

// Private header of wv_gr_euler: the object and the functions of the general relativistic Euler
// equations that take the geometry as arguments, for the state sqrt(gamma) [D, S_x, S_y, S_z, tau]
// (gkyl_wv_gr_euler.h). The functions are static so that other solvers can include them.

#include <float.h>
#include <math.h>

#include <gkyl_gr_metric_point.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_sr_euler_priv.h>

struct wv_gr_euler {
  // Flat object: its base is the base of this object, and the special relativistic functions
  // called with that base find their equation of state in it.
  struct wv_sr_euler sr;
  enum gkyl_wv_gr_euler_rp rp_type; // Riemann solver.

  // Geometry of the face of the next calls of the wave functions, set by gr_euler_set_face_geom.
  double lenr; // lenr of the face.
  double shift_n; // Shift through the face.
  double norm[3], tau1[3], tau2[3]; // Orthonormal triple of the face.
};

// The momentum has its index down: its frame components are its contractions with the triple
// (the special relativistic function), and it is rebuilt with the reciprocal triple.
GKYL_CU_DH static inline void
gr_euler_frame_rot_to_local(
  const double *tau1, const double *tau2, const double *norm, const double *GKYL_RESTRICT qglobal,
  double *GKYL_RESTRICT qlocal
)
{
  sr_euler_frame_rot_to_local(tau1, tau2, norm, qglobal, qlocal);
}

GKYL_CU_DH static inline void
gr_euler_frame_rot_to_global(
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
  qglobal[4] = qlocal[4];
}

// Rotations of the wave equation object.
GKYL_CU_DH static inline void
gr_euler_rot_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  gr_euler_frame_rot_to_local(tau1, tau2, norm, qglobal, qlocal);
}

GKYL_CU_DH static inline void
gr_euler_rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  gr_euler_frame_rot_to_global(tau1, tau2, norm, qlocal, qglobal);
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
 * @param lam Characteristic speeds of the two states in the frame (see sr_euler_riemann_sides).
 * @param lenr lenr of the face.
 * @param shift_n Shift through the face.
 * @param waves On output, 2 waves.
 * @param s On output, 2 speeds in the frame.
 */
GKYL_CU_DH static inline void
gr_euler_lax_waves(
  const double *ql, const double *qr, const double *fl, const double *fr, const double *lam,
  double lenr, double shift_n, double *waves, double *s
)
{
  double amax = DBL_MIN;
  for (int k = 0; k < 4; ++k) {
    amax = fmax(amax, fabs(lenr * lam[k] - shift_n));
  }
  for (int i = 0; i < 5; ++i) {
    double dq = qr[i] - ql[i];
    double df = lenr * (fr[i] - fl[i]) - shift_n * dq;
    waves[i] = 0.5 * (dq - df / amax);
    waves[5 + i] = 0.5 * (dq + df / amax);
  }
  s[0] = (-amax + shift_n) / lenr;
  s[1] = (amax + shift_n) / lenr;
}

/**
 * Numerical flux through a face of a Riemann solver between two states in the
 * orthonormal frame of the face (x along the normal), in the coordinates of the spacetime:
 * lenr f(q_l) - shift q_l + sum_k min(lenr s_k - shift, 0) W_k, with the waves W_k and speeds s_k
 * of the solver in the frame (HLLC or HLL), or of the Lax flux in the curved coordinates. The
 * primitive variables of each state are recovered once. With lenr = 1 and shift = 0 the HLLC and
 * HLL fluxes are those of sr_euler_numerical_flux.
 *
 * @param rp_type Riemann solver.
 * @param eos Equation of state.
 * @param ql Left state in the frame of the face.
 * @param qr Right state in the frame of the face.
 * @param lenr lenr of the face, lapse times the length of the covector of the face.
 * @param shift_n Shift through the face.
 * @param flux On output, the numerical flux in the frame.
 * @return Largest absolute wave speed through the face, |lenr s_k - shift|.
 */
GKYL_CU_DH static inline double
gr_euler_numerical_flux(
  enum gkyl_wv_gr_euler_rp rp_type, const struct sr_euler_eos *eos, const double *ql,
  const double *qr, double lenr, double shift_n, double *flux
)
{
  struct sr_euler_prim pl, pr;
  double fl[5], fr[5], lam[4], waves[15], s[3], amdq[5];
  sr_euler_riemann_sides(eos, ql, qr, &pl, &pr, fl, fr, lam);
  int nwaves = 2;
  switch (rp_type) {
    case WV_GR_EULER_RP_HLLC:
      sr_euler_hllc_waves(ql, qr, &pl, &pr, fl, fr, lam, waves, s);
      nwaves = 3;
      break;
    case WV_GR_EULER_RP_HLL:
      sr_euler_hll_waves(ql, qr, fl, fr, lam, waves, s);
      break;
    case WV_GR_EULER_RP_LAX:
      gr_euler_lax_waves(ql, qr, fl, fr, lam, lenr, shift_n, waves, s);
      break;
  }
  double smax = 0.0;
  for (int i = 0; i < 5; ++i) {
    amdq[i] = 0.0;
  }
  for (int k = 0; k < nwaves; ++k) {
    double sc = lenr * s[k] - shift_n;
    double sm = fmin(0.0, sc);
    smax = fmax(smax, fabs(sc));
    for (int i = 0; i < 5; ++i) {
      amdq[i] += sm * waves[5 * k + i];
    }
  }
  for (int i = 0; i < 5; ++i) {
    flux[i] = lenr * fl[i] - shift_n * ql[i] + amdq[i];
  }
  return smax;
}

/**
 * Mirror image of a state in a wall at rest in the coordinates of the spacetime, the exterior state
 * of the wall for solvers that hold it in ghost cells. The wall moves at v = shift_n/lenr along the
 * normal in the frame of the face (below the speed of light: the face is outside of every horizon).
 * In the rest frame of the wall the image has the opposite normal four-velocity and the same density
 * and pressure. Back in the frame of the face its normal four-velocity is
 * (2 v W - (1 + v^2) u_n)/(1 - v^2); the tangential one is the same in both frames. An empty state
 * is its own image.
 *
 * @param eos Equation of state.
 * @param lenr lenr of the face, above |shift_n|.
 * @param shift_n Shift through the face.
 * @param q State in the frame of the face.
 * @param q_image On output, its image in the frame of the face.
 */
GKYL_CU_DH static inline void
gr_euler_wall_image(
  const struct sr_euler_eos *eos, double lenr, double shift_n, const double *q, double *q_image
)
{
  for (int i = 0; i < 5; ++i) {
    q_image[i] = q[i];
  }
  if (q[0] > 0.0) {
    struct sr_euler_prim pv;
    sr_euler_prim_vars(eos, q, &pv);
    double v = shift_n / lenr, winv2 = (1.0 - v) * (1.0 + v);
    const double u[3] = {(2.0 * v * pv.w - (1.0 + v * v) * pv.u[0]) / winv2, pv.u[1], pv.u[2]};
    sr_euler_cons_vars(eos, pv.rho, pv.theta, u, q_image);
  }
}

/**
 * Numerical flux through a face on a wall at rest in the coordinates of the spacetime. The wall
 * moves at v = shift_n/lenr along the normal in the frame of the face (below the speed of light:
 * the face is outside of every horizon). The Riemann problem is solved in the rest frame of the
 * wall, between the state and its mirror image there: by symmetry nothing crosses the wall but
 * the momentum along its normal, at the rate p_w of the solver. Back in the frame of the face and
 * through the face at rest in the coordinates, the flux lenr f - shift q is lenr p_w for the
 * normal momentum, shift_n p_w for tau and zero for D and the tangential momentum.
 *
 * @param rp_type Riemann solver.
 * @param eos Equation of state.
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
gr_euler_wall_numerical_flux(
  enum gkyl_wv_gr_euler_rp rp_type, const struct sr_euler_eos *eos, double lenr, double shift_n,
  int edge_sign, const double *q, double *flux
)
{
  // The state in the rest frame of the wall and its mirror image.
  struct sr_euler_prim pv;
  sr_euler_prim_vars(eos, q, &pv);
  double v = shift_n / lenr, winv2 = (1.0 - v) * (1.0 + v);
  const double u[3] = {(pv.u[0] - v * pv.w) / sqrt(winv2), pv.u[1], pv.u[2]};
  double qw[5], fw[5];
  sr_euler_cons_vars(eos, pv.rho, pv.theta, u, qw);
  const double qm[5] = {qw[0], -qw[1], qw[2], qw[3], qw[4]};
  const double *ql = edge_sign < 0 ? qm : qw;
  const double *qr = edge_sign < 0 ? qw : qm;
  double s = fmin(gr_euler_numerical_flux(rp_type, eos, ql, qr, 1.0, 0.0, fw), 1.0);

  flux[0] = 0.0;
  flux[1] = lenr * fw[1];
  flux[2] = 0.0;
  flux[3] = 0.0;
  flux[4] = shift_n * fw[1];
  return lenr * s * winv2 / (1.0 - s * fabs(v));
}

/**
 * Numerical flux through a face on an edge of a domain: that of a wall
 * (gr_euler_wall_numerical_flux) or that between the state and an exterior state
 * (gr_euler_numerical_flux).
 *
 * @param rp_type Riemann solver.
 * @param eos Equation of state.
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
gr_euler_edge_numerical_flux(
  enum gkyl_wv_gr_euler_rp rp_type, const struct sr_euler_eos *eos, double lenr, double shift_n,
  int edge_sign, int is_wall, const double *q, const double *q_ext, double *flux
)
{
  if (is_wall) {
    return gr_euler_wall_numerical_flux(rp_type, eos, lenr, shift_n, edge_sign, q, flux);
  }
  const double *ql = edge_sign < 0 ? q_ext : q;
  const double *qr = edge_sign < 0 ? q : q_ext;
  return gr_euler_numerical_flux(rp_type, eos, ql, qr, lenr, shift_n, flux);
}

/**
 * Primitive variables of a state at a point from its components in an orthonormal frame at the
 * point, for solvers that work at nodes: the velocity seen by the Eulerian observer with its
 * index up in the coordinate basis, the pressure (times sqrt(gamma), as the state), the sound
 * speed squared and 1/W^2.
 *
 * @param eos Equation of state.
 * @param norm First leg of the frame (contravariant components).
 * @param tau1 Second leg of the frame.
 * @param tau2 Third leg of the frame.
 * @param q State sqrt(gamma) [D, S_i, tau], admissible in the metric of the point.
 * @param prim On output, [v^x, v^y, v^z, sqrt(gamma) p, cs^2, 1/W^2].
 */
GKYL_CU_DH static inline void
gr_euler_node_prim(
  const struct sr_euler_eos *eos, const double *norm, const double *tau1, const double *tau2,
  const double *q, double *prim
)
{
  double qlocal[5];
  struct sr_euler_prim pv;
  gr_euler_frame_rot_to_local(tau1, tau2, norm, q, qlocal);
  sr_euler_prim_vars(eos, qlocal, &pv);
  double winv = 1.0 / pv.w;
  double vn = pv.u[0] * winv, vt1 = pv.u[1] * winv, vt2 = pv.u[2] * winv;
  for (int i = 0; i < 3; ++i) {
    prim[i] = vn * norm[i] + vt1 * tau1[i] + vt2 * tau2[i];
  }
  prim[3] = pv.rho * pv.theta;
  prim[4] = pv.cs2;
  prim[5] = winv * winv;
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
 * @param prim Its primitive variables (see gr_euler_node_prim).
 * @param flux On output, the flux.
 */
GKYL_CU_DH static inline void
gr_euler_node_flux(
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
  flux[0] = q[0] * adv;
  for (int i = 0; i < 3; ++i) {
    flux[1 + i] = q[1 + i] * adv + lapse_p * jac_dual[i];
  }
  flux[4] = q[4] * adv + lapse_p * vel;
}

/**
 * Rest-frame density, velocity seen by the Eulerian observer and pressure of a state at a node,
 * for output: the recovery in the frame of the node, without the factor sqrt(gamma) of the
 * state.
 *
 * @param eos Equation of state.
 * @param node Geometry of the node.
 * @param q State sqrt(gamma) [D, S_i, tau], admissible in the metric of the node.
 * @param v On output, [rho, v^x, v^y, v^z, p] (velocity with its index up, coordinate basis).
 */
GKYL_CU_DH static inline void
gr_euler_node_prim_out(
  const struct sr_euler_eos *eos, const struct gkyl_gr_node_geom *node, const double *q, double *v
)
{
  const struct gkyl_gr_face_frame *frame = &node->frame;
  double qlocal[5], inv[3][3];
  struct sr_euler_prim pv;
  gr_euler_frame_rot_to_local(frame->tau1, frame->tau2, frame->norm, q, qlocal);
  sr_euler_prim_vars(eos, qlocal, &pv);
  double sqrt_det_inv = 1.0 / sqrt(gkyl_gr_metric_point_inv(&node->metric, inv));
  double winv = 1.0 / pv.w;
  double vn = pv.u[0] * winv, vt1 = pv.u[1] * winv, vt2 = pv.u[2] * winv;
  v[0] = pv.rho * sqrt_det_inv;
  for (int i = 0; i < 3; ++i) {
    v[1 + i] = vn * frame->norm[i] + vt1 * frame->tau1[i] + vt2 * frame->tau2[i];
  }
  v[4] = pv.rho * pv.theta * sqrt_det_inv;
}

#pragma once

#include <gkyl_gr_metric_point.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_sr_euler.h>
#include <gkyl_wv_sr_mhd.h>

// General relativistic ideal MHD (c = 1) on a fixed spacetime in 3+1 form (the Valencia
// formulation, Anton et al., ApJ 637, 296 (2006)). The state is
// sqrt(gamma) [D, S_x, S_y, S_z, tau, B^x, B^y, B^z, psi]: D = rho W, S_i the momentum density
// (index down, coordinate basis), tau = E - D the energy density less D, B^i the magnetic field
// (index up), all seen by the Eulerian observer, whose orthonormal frame has the state of SR MHD
// (gkyl_wv_sr_mhd.h), psi the correction potential of the GLM divergence cleaning and gamma the
// determinant of the spatial metric.
//
// Riemann problems are solved by the SR MHD solvers in the orthonormal frame of each face
// (gkyl_sr_mhd_frame.h; HLLD by default, as HLLC for GR Euler), with the state divided by
// sqrt(gamma) of the face (that of its triple):
// the flux of a state through a face is lenr F - shift q of its frame components, F the flux of SR
// MHD, and a wave of speed s in the frame crosses the face at lenr s - shift (lenr = alpha times
// the length of the covector of the face, shift = beta through the face; struct gkyl_sr_mhd_face).
// These are the fluxes of Valencia for D, S_i and tau; for the field they are those of
//   d_t (sqrt(gamma) B^i) + d_j [sqrt(gamma) ((alpha v^j - beta^j) B^i - alpha v^i B^j
//     + alpha c_h gamma^ij psi)] = -sqrt(gamma) B^j d_j beta^i + ...,
// the induction equation of Valencia without the term -beta^i d_j (sqrt(gamma) B^j), zero without
// divergence (with it, the divergence waves would be the roots of lambda^2 + shift lambda -
// (lenr c_h)^2, one of which moves outward inside a horizon), and for psi those of
//   d_t (sqrt(gamma) psi) + d_i [sqrt(gamma) (alpha c_h B^i - beta^i psi)] = ... - damping,
// the GLM equations (d_t - beta^i d_i) psi = -alpha c_h D_i B^i, d_t B^i + ... = -alpha c_h D^i psi
// with c_h measured by the Eulerian observer: the divergence waves move at -+c_h in the frame of
// the face, inside the light cone, inward inside a horizon. The terms these fluxes leave out (the
// geometric source of the momentum and of the energy, from the stress of the gas and of the field,
// and those of the field and of psi) are applied by gkyl_gr_mhd_source (see
// gkyl_gr_mhd_source_priv.h); the damping of psi by the source of the object (gkyl_wv_eqn_src). As
// in SR MHD, use cfl_frac <= 0.7 with GLM in 2D and 3D, <= 0.5 where the field dominates
// (gkyl_wv_mhd.h), and glm_alpha = 0 where beta is low (gkyl_wv_sr_mhd.h).
//
// A wall at rest in the coordinates of the spacetime (a reflecting edge of the domain, and with
// GKYL_WV_EXCISION_REFLECT the surface of an excision region) is a perfectly conducting wall: in
// its rest frame, which moves at shift/lenr along the normal in the frame of the face, the
// exterior state is the image of the interior one with the opposite normal four-velocity and
// normal field (gr_mhd_wall_image).

// Riemann solver.
enum gkyl_wv_gr_mhd_rp {
  WV_GR_MHD_RP_HLLD = 0, // HLLD in the locally flat frame of the face (default).
  WV_GR_MHD_RP_HLL, // HLL in the locally flat frame of the face.
  WV_GR_MHD_RP_LAX, // Local Lax-Friedrichs with the largest speed in the curved coordinates.
  WV_GR_MHD_RP_ROE // Roe-type in the locally flat frame of the face.
};

// Input of the GR MHD equation object.
struct gkyl_wv_gr_mhd_inp {
  enum gkyl_wv_sr_euler_eos eos; // Equation of state.
  double gas_gamma; // Adiabatic index (WV_SR_EULER_EOS_IDEAL only).
  int vdim; // Velocity dimensions of the gas (WV_SR_EULER_EOS_SYNGE only).
  enum gkyl_wv_gr_mhd_rp rp_type; // Riemann solver.
  // Divergence scheme: GKYL_MHD_DIVB_GLM (default) or GKYL_MHD_DIVB_NONE.
  enum gkyl_wv_mhd_div_constraint divergence_constraint;
  // GLM: speed of the correction in the frame of the Eulerian observer, c_h <= 1. If zero, the app
  // sets it each step to the largest characteristic speed of the domain in that frame.
  double glm_ch;
  // GLM: damping of psi, alpha of Mignone & Tzeferacos (2010), and whether psi is not damped
  // (see gkyl_wv_sr_mhd.h).
  double glm_alpha;
  bool glm_no_damping;
  // Boundary condition of the surface of an excision region, the faces between a masked (excised)
  // and a live cell: the masked side is a copy of the live side, an outflow boundary
  // (GKYL_WV_EXCISION_COPY, the default); its image in a perfectly conducting reflecting wall at
  // rest in the coordinates of the spacetime (GKYL_WV_EXCISION_REFLECT); or the state the masked
  // cell holds (GKYL_WV_EXCISION_FIXED_FUNC).
  enum gkyl_wv_excision_bc excision_bc;
  bool use_gpu; // Whether the object lives on the device.
};

/**
 * Create a new GR MHD equation object.
 *
 * @param inp Input parameters.
 * @return Pointer to the GR MHD equation object.
 */
struct gkyl_wv_eqn *gkyl_wv_gr_mhd_inew(const struct gkyl_wv_gr_mhd_inp *inp);

/**
 * Create a new GR MHD equation object on the device.
 *
 * @param inp Input parameters.
 * @return Pointer to the GR MHD equation object (host copy; on_dev is the device copy).
 */
struct gkyl_wv_eqn *gkyl_wv_gr_mhd_cu_dev_inew(const struct gkyl_wv_gr_mhd_inp *inp);

/**
 * Riemann solver of the object.
 *
 * @param eqn GR MHD equation object.
 * @return Riemann solver.
 */
enum gkyl_wv_gr_mhd_rp gkyl_wv_gr_mhd_rp_type(const struct gkyl_wv_eqn *eqn);

/**
 * Boundary condition of the surface of an excision region for the object.
 *
 * @param eqn GR MHD equation object.
 * @return Boundary condition of the faces between a masked (excised) and a live cell.
 */
enum gkyl_wv_excision_bc gkyl_wv_gr_mhd_excision_bc(const struct gkyl_wv_eqn *eqn);

/**
 * Conserved state from the rest-frame density, the pressure, the velocity and the magnetic field
 * seen by the Eulerian observer.
 *
 * @param eqn GR MHD equation object.
 * @param mp Metric at the point.
 * @param rho Rest-frame mass density.
 * @param pr Pressure.
 * @param vel Velocity v^i (index up, coordinate basis), gamma_ij v^i v^j < 1.
 * @param mag Magnetic field B^i (index up, coordinate basis).
 * @param psi Correction potential (not densitized).
 * @param q On output, sqrt(gamma) [D, S_i, tau, B^i, psi].
 */
void gkyl_wv_gr_mhd_cons_vars(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_gr_metric_point *mp, double rho, double pr,
  const double vel[3], const double mag[3], double psi, double q[9]
);

/**
 * Rest-frame density, pressure, velocity and magnetic field of a conserved state, seen by the
 * Eulerian observer.
 *
 * @param eqn GR MHD equation object.
 * @param mp Metric at the point.
 * @param q sqrt(gamma) [D, S_i, tau, B^i, psi].
 * @param v On output, [rho, p, v^x, v^y, v^z, B^x, B^y, B^z, psi] (vectors with their index up,
 *   coordinate basis; psi not densitized).
 * @return Whether q is admissible (the recovery needed no correction).
 */
bool gkyl_wv_gr_mhd_prim_vars(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_gr_metric_point *mp, const double q[9],
  double v[9]
);

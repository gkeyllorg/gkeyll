#pragma once

#include <gkyl_gr_metric_point.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_sr_euler.h>

// General relativistic Euler equations (c = 1) on a fixed spacetime in 3+1 form. The state is
// sqrt(gamma) [D, S_x, S_y, S_z, tau]: D = rho W is the mass density seen by the Eulerian
// observer, S_i = rho h W^2 v_i the momentum density (index down, coordinate basis) and
// tau = rho h W^2 - p - D the energy density less D; v^i is the velocity seen by the Eulerian
// observer, W = (1 - gamma_ij v^i v^j)^(-1/2) and gamma the determinant of the spatial metric.
// Riemann problems are solved by the special relativistic solvers in the orthonormal frame of
// the face; the lapse and the shift enter through the speed of the face, lambda -> lenr lambda -
// shift. The geometric source terms are applied by gkyl_gr_euler_source.

// Riemann solver.
enum gkyl_wv_gr_euler_rp {
  WV_GR_EULER_RP_HLLC = 0, // HLLC in the locally flat frame of the face (default).
  WV_GR_EULER_RP_HLL, // HLL in the locally flat frame of the face.
  WV_GR_EULER_RP_LAX // Local Lax-Friedrichs with the largest speed in the curved coordinates.
};

// Input of the GR Euler equation object.
struct gkyl_wv_gr_euler_inp {
  enum gkyl_wv_sr_euler_eos eos; // Equation of state.
  double gas_gamma; // Adiabatic index (WV_SR_EULER_EOS_IDEAL only).
  int vdim; // Velocity dimensions of the gas (WV_SR_EULER_EOS_SYNGE only).
  enum gkyl_wv_gr_euler_rp rp_type; // Riemann solver.
  // Boundary condition of the surface of an excision region, the faces between a masked (excised)
  // and a live cell: the masked side is a copy of the live side, an outflow boundary
  // (GKYL_WV_EXCISION_COPY, the default); its image in a reflecting wall at rest in the
  // coordinates of the spacetime (GKYL_WV_EXCISION_REFLECT); or the state the masked cell holds
  // (GKYL_WV_EXCISION_FIXED_FUNC).
  enum gkyl_wv_excision_bc excision_bc;
  bool use_gpu; // Whether the object also has a device copy (on_dev).
};

/**
 * Create a new GR Euler equation object.
 *
 * @param inp Input parameters.
 * @return Pointer to the GR Euler equation object.
 */
struct gkyl_wv_eqn *gkyl_wv_gr_euler_inew(const struct gkyl_wv_gr_euler_inp *inp);

/**
 * Riemann solver of the object.
 *
 * @param eqn GR Euler equation object.
 * @return Riemann solver.
 */
enum gkyl_wv_gr_euler_rp gkyl_wv_gr_euler_rp_type(const struct gkyl_wv_eqn *eqn);

/**
 * Boundary condition of the surface of an excision region for the object.
 *
 * @param eqn GR Euler equation object.
 * @return Boundary condition of the faces between a masked (excised) and a live cell.
 */
enum gkyl_wv_excision_bc gkyl_wv_gr_euler_excision_bc(const struct gkyl_wv_eqn *eqn);

/**
 * Conserved state from the rest-frame density, the pressure and the velocity seen by the
 * Eulerian observer.
 *
 * @param eqn GR Euler equation object.
 * @param mp Metric at the point.
 * @param rho Rest-frame mass density.
 * @param pr Pressure.
 * @param vel Velocity v^i (index up, coordinate basis), gamma_ij v^i v^j < 1.
 * @param q On output, sqrt(gamma) [D, S_i, tau].
 */
void gkyl_wv_gr_euler_cons_vars(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_gr_metric_point *mp, double rho, double pr,
  const double vel[3], double q[5]
);

/**
 * Rest-frame density, velocity seen by the Eulerian observer and pressure of a conserved state.
 *
 * @param eqn GR Euler equation object.
 * @param mp Metric at the point.
 * @param q sqrt(gamma) [D, S_i, tau], in the invariant domain.
 * @param v On output, [rho, v^x, v^y, v^z, p] (velocity with its index up, coordinate basis).
 */
void gkyl_wv_gr_euler_prim_vars(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_gr_metric_point *mp, const double q[5],
  double v[5]
);

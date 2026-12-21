#pragma once

#include <gkyl_gr_metric_point.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>

// General relativistic Euler equations (c = 1) of an ultra-relativistic gas, p = (gas_gamma - 1) e,
// on a fixed spacetime in 3+1 form. The state is sqrt(gamma) [E, S_x, S_y, S_z]:
// E = (e + p) W^2 - p is the energy density seen by the Eulerian observer and
// S_i = (e + p) W^2 v_i the momentum density (index down, coordinate basis); e is the rest-frame
// energy density, v^i the velocity seen by the Eulerian observer,
// W = (1 - gamma_ij v^i v^j)^(-1/2) and gamma the determinant of the spatial metric. Riemann
// problems are solved by the special relativistic solvers in the orthonormal frame of the face;
// the lapse and the shift enter through the speed of the face, lambda -> lenr lambda - shift. The
// geometric source terms are applied by gkyl_gr_euler_source.

// Riemann solver.
enum gkyl_wv_gr_ultra_rel_euler_rp {
  WV_GR_ULTRA_REL_EULER_RP_HLLC = 0, // HLLC in the locally flat frame of the face (default).
  WV_GR_ULTRA_REL_EULER_RP_HLL, // HLL in the locally flat frame of the face.
  WV_GR_ULTRA_REL_EULER_RP_ROE, // Roe in the locally flat frame of the face.
  WV_GR_ULTRA_REL_EULER_RP_LAX // Local Lax-Friedrichs with the largest speed in the curved coordinates.
};

// Input of the ultra-relativistic GR Euler equation object.
struct gkyl_wv_gr_ultra_rel_euler_inp {
  double gas_gamma; // Adiabatic index, 1 < gas_gamma <= 2.
  enum gkyl_wv_gr_ultra_rel_euler_rp rp_type; // Riemann solver.
  // Boundary condition of the surface of an excision region, the faces between a masked (excised)
  // and a live cell: the masked side is a copy of the live side, an outflow boundary
  // (GKYL_WV_EXCISION_COPY, the default); its image in a reflecting wall at rest in the
  // coordinates of the spacetime (GKYL_WV_EXCISION_REFLECT); or the state the masked cell holds
  // (GKYL_WV_EXCISION_FIXED_FUNC).
  enum gkyl_wv_excision_bc excision_bc;
  bool use_gpu; // Whether the object also has a device copy (on_dev).
};

/**
 * Create a new ultra-relativistic GR Euler equation object.
 *
 * @param inp Input parameters.
 * @return Pointer to the ultra-relativistic GR Euler equation object.
 */
struct gkyl_wv_eqn *gkyl_wv_gr_ultra_rel_euler_inew(const struct gkyl_wv_gr_ultra_rel_euler_inp *inp
);

/**
 * Riemann solver of the object.
 *
 * @param eqn Ultra-relativistic GR Euler equation object.
 * @return Riemann solver.
 */
enum gkyl_wv_gr_ultra_rel_euler_rp gkyl_wv_gr_ultra_rel_euler_rp_type(const struct gkyl_wv_eqn *eqn
);

/**
 * Boundary condition of the surface of an excision region for the object.
 *
 * @param eqn Ultra-relativistic GR Euler equation object.
 * @return Boundary condition of the faces between a masked (excised) and a live cell.
 */
enum gkyl_wv_excision_bc gkyl_wv_gr_ultra_rel_euler_excision_bc(const struct gkyl_wv_eqn *eqn);

/**
 * Conserved state from the rest-frame energy density and the velocity seen by the Eulerian
 * observer.
 *
 * @param eqn Ultra-relativistic GR Euler equation object.
 * @param mp Metric at the point.
 * @param e Rest-frame energy density.
 * @param vel Velocity v^i (index up, coordinate basis), gamma_ij v^i v^j < 1.
 * @param q On output, sqrt(gamma) [E, S_i].
 */
void gkyl_wv_gr_ultra_rel_euler_cons_vars(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_gr_metric_point *mp, double e,
  const double vel[3], double q[4]
);

/**
 * Rest-frame energy density and velocity seen by the Eulerian observer of a conserved state.
 *
 * @param eqn Ultra-relativistic GR Euler equation object.
 * @param mp Metric at the point.
 * @param q sqrt(gamma) [E, S_i], in the invariant domain.
 * @param v On output, [e, v^x, v^y, v^z] (velocity with its index up, coordinate basis).
 */
void gkyl_wv_gr_ultra_rel_euler_prim_vars(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_gr_metric_point *mp, const double q[4],
  double v[4]
);

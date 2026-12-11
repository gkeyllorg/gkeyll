#pragma once

#include <gkyl_wv_eqn.h>

// Special relativistic Euler equations (c = 1) of an ultra-relativistic gas in the state
// [E, S_x, S_y, S_z]: E = (e + p) W^2 - p is the energy density and S = (e + p) W^2 v the momentum
// density. e is the rest-frame energy density, v the velocity and W the Lorentz factor. The
// equation of state is p = (gas_gamma - 1) e; the gas has no rest-mass density, and its sound
// speed is sqrt(gas_gamma - 1).

// Riemann solver.
enum gkyl_wv_sr_ultra_rel_euler_rp {
  WV_SR_ULTRA_REL_EULER_RP_HLLC = 0, // Mignone & Bodo (2005) HLLC (default).
  WV_SR_ULTRA_REL_EULER_RP_HLL, // HLL with the Davis wave speeds.
  WV_SR_ULTRA_REL_EULER_RP_ROE, // Roe, linearised in sqrt(E + p) (1, v).
  WV_SR_ULTRA_REL_EULER_RP_LAX // Local Lax-Friedrichs.
};

// Input of the ultra-relativistic SR Euler equation object.
struct gkyl_wv_sr_ultra_rel_euler_inp {
  double gas_gamma; // Adiabatic index, 1 < gas_gamma <= 2.
  enum gkyl_wv_sr_ultra_rel_euler_rp rp_type; // Riemann solver.
  bool use_gpu; // Whether the object lives on the device.
};

/**
 * Create a new ultra-relativistic SR Euler equation object.
 *
 * @param inp Input parameters.
 * @return Pointer to the ultra-relativistic SR Euler equation object.
 */
struct gkyl_wv_eqn *gkyl_wv_sr_ultra_rel_euler_inew(const struct gkyl_wv_sr_ultra_rel_euler_inp *inp
);

/**
 * Create a new ultra-relativistic SR Euler equation object that lives on NV-GPU.
 *
 * @param inp Input parameters (checked by gkyl_wv_sr_ultra_rel_euler_inew, which calls this).
 * @return Pointer to the ultra-relativistic SR Euler equation object.
 */
struct gkyl_wv_eqn *gkyl_wv_sr_ultra_rel_euler_cu_dev_inew(
  const struct gkyl_wv_sr_ultra_rel_euler_inp *inp
);

/**
 * Get the adiabatic index.
 *
 * @param eqn Ultra-relativistic SR Euler equation object.
 * @return Adiabatic index.
 */
double gkyl_wv_sr_ultra_rel_euler_gas_gamma(const struct gkyl_wv_eqn *eqn);

/**
 * Get the Riemann solver.
 *
 * @param eqn Ultra-relativistic SR Euler equation object.
 * @return Riemann solver.
 */
enum gkyl_wv_sr_ultra_rel_euler_rp gkyl_wv_sr_ultra_rel_euler_rp_type(const struct gkyl_wv_eqn *eqn
);

/**
 * Conserved state from primitive variables with the adiabatic index of the object (for initial
 * conditions).
 *
 * @param eqn Ultra-relativistic SR Euler equation object.
 * @param e Rest-frame energy density.
 * @param vel Velocity (3 components), |vel| < 1.
 * @param q On output, the conserved state [E, S_x, S_y, S_z].
 */
void gkyl_wv_sr_ultra_rel_euler_cons_vars(
  const struct gkyl_wv_eqn *eqn, double e, const double vel[3], double q[4]
);

/**
 * Primitive variables from a conserved state (for diagnostics).
 *
 * @param eqn Ultra-relativistic SR Euler equation object.
 * @param q Conserved state [E, S_x, S_y, S_z] with E > |S|.
 * @param v On output, [e, v_x, v_y, v_z].
 */
void gkyl_wv_sr_ultra_rel_euler_prim_vars(
  const struct gkyl_wv_eqn *eqn, const double q[4], double v[4]
);

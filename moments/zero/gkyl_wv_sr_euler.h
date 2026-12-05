#pragma once

#include <gkyl_wv_eqn.h>

// Special relativistic Euler equations (c = 1) in the state [D, S_x, S_y, S_z, tau]: D = rho W is
// the lab-frame mass density, S = rho h W^2 v the momentum density and tau = E - D the energy
// density less the rest mass. rho is the rest-frame mass density, h the specific enthalpy, v the
// velocity and W the Lorentz factor. The equation of state is p = rho Theta with h a function of
// Theta.

// Equation of state.
enum gkyl_wv_sr_euler_eos {
  WV_SR_EULER_EOS_IDEAL = 0, // h = 1 + gas_gamma/(gas_gamma - 1) Theta, 1 < gas_gamma <= 2.
  WV_SR_EULER_EOS_RC, // Ryu, Chattopadhyay & Choi (2006): a fit to the Synge gas with vdim 3.
  WV_SR_EULER_EOS_SYNGE // Exact Maxwell-Juttner (Synge) gas with vdim = 1, 2 or 3.
};

// Riemann solver.
enum gkyl_wv_sr_euler_rp {
  WV_SR_EULER_RP_HLLC = 0, // Mignone & Bodo (2005) HLLC (default).
  WV_SR_EULER_RP_HLL, // HLL with the Davis wave speeds.
  WV_SR_EULER_RP_LAX // Local Lax-Friedrichs.
};

// Input of the SR Euler equation object.
struct gkyl_wv_sr_euler_inp {
  enum gkyl_wv_sr_euler_eos eos; // Equation of state.
  double gas_gamma; // Adiabatic index (WV_SR_EULER_EOS_IDEAL only).
  int vdim; // Velocity dimensions of the gas (WV_SR_EULER_EOS_SYNGE only).
  enum gkyl_wv_sr_euler_rp rp_type; // Riemann solver.
  bool use_gpu; // Whether the object lives on the device.
};

/**
 * Create a new SR Euler equation object.
 *
 * @param inp Input parameters.
 * @return Pointer to the SR Euler equation object.
 */
struct gkyl_wv_eqn *gkyl_wv_sr_euler_inew(const struct gkyl_wv_sr_euler_inp *inp);

/**
 * Create a new SR Euler equation object that lives on NV-GPU. The Synge tables of its equation of
 * state are copied to device memory.
 *
 * @param inp Input parameters (checked by gkyl_wv_sr_euler_inew, which calls this).
 * @return Pointer to the SR Euler equation object.
 */
struct gkyl_wv_eqn *gkyl_wv_sr_euler_cu_dev_inew(const struct gkyl_wv_sr_euler_inp *inp);

/**
 * Get the equation of state.
 *
 * @param eqn SR Euler equation object.
 * @return Equation of state.
 */
enum gkyl_wv_sr_euler_eos gkyl_wv_sr_euler_eos_type(const struct gkyl_wv_eqn *eqn);

/**
 * Get the adiabatic index (meaningful for WV_SR_EULER_EOS_IDEAL only).
 *
 * @param eqn SR Euler equation object.
 * @return Adiabatic index.
 */
double gkyl_wv_sr_euler_gas_gamma(const struct gkyl_wv_eqn *eqn);

/**
 * Get the number of velocity dimensions of the gas (meaningful for WV_SR_EULER_EOS_SYNGE only).
 *
 * @param eqn SR Euler equation object.
 * @return Velocity dimensions.
 */
int gkyl_wv_sr_euler_vdim(const struct gkyl_wv_eqn *eqn);

/**
 * Get the Riemann solver.
 *
 * @param eqn SR Euler equation object.
 * @return Riemann solver.
 */
enum gkyl_wv_sr_euler_rp gkyl_wv_sr_euler_rp_type(const struct gkyl_wv_eqn *eqn);

/**
 * Conserved state from primitive variables with the equation of state of the object (for
 * initial conditions).
 *
 * @param eqn SR Euler equation object.
 * @param rho Rest-frame mass density.
 * @param theta Theta = p/rho.
 * @param u Spatial four-velocity W v (3 components).
 * @param q On output, the conserved state [D, S_x, S_y, S_z, tau].
 */
void gkyl_wv_sr_euler_cons_vars(
  const struct gkyl_wv_eqn *eqn, double rho, double theta, const double u[3], double q[5]
);

/**
 * Primitive variables from a conserved state (for diagnostics).
 *
 * @param eqn SR Euler equation object.
 * @param q Conserved state [D, S_x, S_y, S_z, tau] with D > 0.
 * @param v On output, [rho, Theta, u_x, u_y, u_z] (u the spatial four-velocity).
 */
void gkyl_wv_sr_euler_prim_vars(const struct gkyl_wv_eqn *eqn, const double q[5], double v[5]);

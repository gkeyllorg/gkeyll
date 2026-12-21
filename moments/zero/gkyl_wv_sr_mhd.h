#pragma once

#include <gkyl_wv_eqn.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_sr_euler.h>

// Special relativistic ideal MHD (c = 1) in the state [D, S_x, S_y, S_z, tau, B_x, B_y, B_z, psi]:
// D = rho W is the lab-frame mass density, S = (rho h W^2 + |B|^2) v - (B.v) B the momentum
// density, tau = E - D the energy density less the rest mass, with
// E = rho h W^2 - p + |B|^2 (1 + |v|^2)/2 - (B.v)^2/2, B the lab-frame magnetic field in units with
// mu_0 = 1 (magnetic pressure |B|^2/2: the object takes no permeability, unlike that of Newtonian
// MHD, gkyl_wv_mhd.h) and psi the correction potential of the GLM divergence cleaning in the units
// of B (zero without cleaning). rho is the rest-frame mass density, h the specific enthalpy, v the
// velocity and W the Lorentz factor. The equation of state is one of those of SR Euler
// (gkyl_wv_sr_euler.h). The primitive recovery, the characteristic decomposition and the Riemann
// solvers are those of gkyl_sr_mhd_frame.h. The divergence scheme is GLM (the default) or none;
// with dimensional splitting in 2D and 3D use cfl_frac <= 0.7, and <= 0.5 where the field dominates
// (see gkyl_wv_mhd.h).
//
// The energy equation is that of Dedner et al. (2002): unlike Newtonian MHD, tau does not hold
// psi^2/2 (gkyl_sr_mhd_frame.h), so the cleaning exchanges energy with the gas. Where beta is low
// and the magnetization high this can make the state inadmissible: in the cylindrical blast wave
// (Komissarov 1999) the evacuated cavity fails with any damping of psi (alpha > 0) and is clean
// without (alpha = 0) or without cleaning. Admissibility of multidimensional SR MHD is tied to the
// discrete divergence of B (Wu & Tang, Math. Models Methods Appl. Sci. 27, 1871 (2017)); use
// glm_alpha = 0 in such problems.

// Riemann solver.
enum gkyl_wv_sr_mhd_rp {
  WV_SR_MHD_RP_HLLD = 0, // Mignone, Ugliano & Bodo (2009) HLLD, 5 waves (default).
  WV_SR_MHD_RP_HLL, // HLL with the fast speeds of the two states (Davis).
  WV_SR_MHD_RP_LAX, // Local Lax-Friedrichs.
  WV_SR_MHD_RP_ROE // Roe-type: 7 characteristic waves at the average state, exactly conservative.
};

// Input of the SR MHD equation object.
struct gkyl_wv_sr_mhd_inp {
  enum gkyl_wv_sr_euler_eos eos; // Equation of state.
  double gas_gamma; // Adiabatic index (WV_SR_EULER_EOS_IDEAL only).
  int vdim; // Velocity dimensions of the gas (WV_SR_EULER_EOS_SYNGE only).
  enum gkyl_wv_sr_mhd_rp rp_type; // Riemann solver.
  // Divergence scheme: GKYL_MHD_DIVB_GLM (default) or GKYL_MHD_DIVB_NONE.
  enum gkyl_wv_mhd_div_constraint divergence_constraint;
  // GLM: speed of the correction, c_h <= 1. If zero, the app sets it each step to the largest
  // characteristic speed of the domain (gkyl_wv_mhd_set_glm_ch).
  double glm_ch;
  // GLM: damping of psi, alpha of Mignone & Tzeferacos (2010): psi decays by
  // exp(-alpha c_h dt/dx_min) each step (0 to 1). If zero, GKYL_MHD_GLM_ALPHA_DEFAULT.
  double glm_alpha;
  // GLM: no damping of psi (the hyperbolic correction of Dedner et al. 2002; glm_alpha is not
  // used).
  bool glm_no_damping;
  bool use_gpu; // Whether the object lives on the device.
};

/**
 * Create a new SR MHD equation object.
 *
 * @param inp Input parameters.
 * @return Pointer to the SR MHD equation object.
 */
struct gkyl_wv_eqn *gkyl_wv_sr_mhd_inew(const struct gkyl_wv_sr_mhd_inp *inp);

/**
 * Create a new SR MHD equation object that lives on NV-GPU. The Synge tables of its equation of
 * state are copied to device memory.
 *
 * @param inp Input parameters (checked by gkyl_wv_sr_mhd_inew, which calls this).
 * @return Pointer to the SR MHD equation object.
 */
struct gkyl_wv_eqn *gkyl_wv_sr_mhd_cu_dev_inew(const struct gkyl_wv_sr_mhd_inp *inp);

/**
 * Get the equation of state.
 *
 * @param eqn SR MHD equation object.
 * @return Equation of state.
 */
enum gkyl_wv_sr_euler_eos gkyl_wv_sr_mhd_eos_type(const struct gkyl_wv_eqn *eqn);

/**
 * Get the adiabatic index (meaningful for WV_SR_EULER_EOS_IDEAL only).
 *
 * @param eqn SR MHD equation object.
 * @return Adiabatic index.
 */
double gkyl_wv_sr_mhd_gas_gamma(const struct gkyl_wv_eqn *eqn);

/**
 * Get the number of velocity dimensions of the gas (meaningful for WV_SR_EULER_EOS_SYNGE only).
 *
 * @param eqn SR MHD equation object.
 * @return Velocity dimensions.
 */
int gkyl_wv_sr_mhd_vdim(const struct gkyl_wv_eqn *eqn);

/**
 * Get the Riemann solver.
 *
 * @param eqn SR MHD equation object.
 * @return Riemann solver.
 */
enum gkyl_wv_sr_mhd_rp gkyl_wv_sr_mhd_rp_type(const struct gkyl_wv_eqn *eqn);

/**
 * Conserved state from primitive variables with the equation of state of the object (for
 * initial conditions).
 *
 * @param eqn SR MHD equation object.
 * @param rho Rest-frame mass density.
 * @param theta Theta = p/rho.
 * @param u Spatial four-velocity W v (3 components).
 * @param B Lab-frame magnetic field (3 components).
 * @param psi Correction potential.
 * @param q On output, the conserved state (9 components).
 */
void gkyl_wv_sr_mhd_cons_vars(
  const struct gkyl_wv_eqn *eqn, double rho, double theta, const double u[3], const double B[3],
  double psi, double q[9]
);

/**
 * Primitive variables from a conserved state (for diagnostics).
 *
 * @param eqn SR MHD equation object.
 * @param q Conserved state (9 components) with D > 0.
 * @param v On output, [rho, Theta, u_x, u_y, u_z] (u the spatial four-velocity).
 * @return True if the state is admissible (no correction in the recovery).
 */
bool gkyl_wv_sr_mhd_prim_vars(const struct gkyl_wv_eqn *eqn, const double q[9], double v[5]);

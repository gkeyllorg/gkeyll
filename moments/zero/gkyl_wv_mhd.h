#pragma once

#include <gkyl_wv_eqn.h>

// Ideal MHD in the state [rho, rho u_x, rho u_y, rho u_z, E, B_x, B_y, B_z, psi], in SI units
// with the permeability of free space mu_0 of the input (the convention of the Maxwell field of
// the multi-fluid equations): E = p/(gas_gamma - 1) + rho |u|^2/2 + |B|^2/(2 mu_0) +
// psi^2/(2 mu_0), and psi the correction potential of the GLM divergence cleaning in the units of
// B (zero with the other divergence schemes; the energy of psi keeps the cleaning from taking
// energy from the gas, see gkyl_mhd_frame.h). The Riemann solvers, the divergence schemes and the
// characteristic decomposition are those of gkyl_mhd_frame.h, which work on the state with B and
// psi over sqrt(mu_0): a change of mu_0 with the field rescaled to the same B / sqrt(mu_0) is the
// same problem, and gives the same solution but for the wave limiter of gkyl_wave_prop, whose dot
// products of whole waves weigh the field components by the units of B.

// Riemann solver.
enum gkyl_wv_mhd_rp {
  WV_MHD_RP_ROE = 0, // Roe (Cargo & Gallice 1997), 7 characteristic waves (default).
  WV_MHD_RP_HLLD, // HLLD of Miyoshi & Kusano (2005).
  WV_MHD_RP_LAX, // Local Lax-Friedrichs.
  WV_MHD_RP_HLL // HLL with the Einfeldt wave speeds.
};

// Treatment of the divergence of B.
//
// With dimensional splitting (wave propagation in 2D and 3D) the time step matters: each 1D
// update is stable up to a CFL number of 1, but the product of the updates along the directions
// is linearly unstable for moving states above a CFL number of about 0.7 with GLM (von Neumann
// analysis of the split first-order scheme with c_h the largest speed: the threshold of the worst
// states is ~0.72 for SR MHD and ~0.78 for Newtonian MHD; c_h below the largest speed does not
// lift it), and at any CFL number without a divergence scheme. The palindrome of sweeps of the
// moment app (x, y, y, x) has the same threshold as the sequence x, y, x, y (to 0.02 for the worst
// Newtonian states). Use cfl_frac <= 0.7 with GLM in 2D and 3D, and <= 0.5 in magnetically
// dominated relativistic flow: the blast wave of moments/creg/rt_sr_mhd_cyl_blast.c reverses B_x in
// places at 0.7 and not at 0.6. The divergence error is lowest between 0.35 and 0.5. The eight-wave
// scheme (Newtonian only) is stable up to 1: its Powell source makes the system symmetrizable for
// all directions at once, which the conservative GLM system is not.
enum gkyl_wv_mhd_div_constraint {
  GKYL_MHD_DIVB_GLM = 0, // Mixed GLM cleaning of Dedner et al. (2002) (default).
  GKYL_MHD_DIVB_EIGHT_WAVES, // Powell (1994): B_n advected by an eighth wave (non-conservative).
  GKYL_MHD_DIVB_NONE // None: B_n has no flux and is averaged in the Riemann problem.
};

// Default damping of psi of the GLM cleaning (Newtonian, SR and GR MHD).
#define GKYL_MHD_GLM_ALPHA_DEFAULT 0.4

// Input of the MHD equation object.
struct gkyl_wv_mhd_inp {
  double gas_gamma; // Adiabatic index.
  double mu0; // Permeability of free space (required: 1 for a field in units of sqrt(mu_0)).
  enum gkyl_wv_mhd_rp rp_type; // Riemann solver.
  enum gkyl_wv_mhd_div_constraint divergence_constraint; // Divergence scheme.
  // GLM: speed of the correction, c_h. If zero, the app sets it each step to the largest MHD
  // speed of the domain (gkyl_wv_mhd_set_glm_ch).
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
 * Create a new MHD equation object.
 *
 * @param inp Input parameters.
 * @return Pointer to the MHD equation object.
 */
struct gkyl_wv_eqn *gkyl_wv_mhd_inew(const struct gkyl_wv_mhd_inp *inp);

/**
 * Create a new MHD equation object with the Roe solver and GLM cleaning with the adaptive
 * correction speed and the default damping.
 *
 * @param gas_gamma Adiabatic index.
 * @param mu0 Permeability of free space.
 * @param use_gpu Whether the object lives on the device.
 * @return Pointer to the MHD equation object.
 */
struct gkyl_wv_eqn *gkyl_wv_mhd_new(double gas_gamma, double mu0, bool use_gpu);

/**
 * Create a new MHD equation object that lives on NV-GPU.
 *
 * @param inp Input parameters.
 * @return Pointer to the MHD equation object.
 */
struct gkyl_wv_eqn *gkyl_wv_mhd_cu_dev_inew(const struct gkyl_wv_mhd_inp *inp);

/**
 * Get the adiabatic index.
 *
 * @param eqn MHD equation object.
 * @return Adiabatic index.
 */
double gkyl_wv_mhd_gas_gamma(const struct gkyl_wv_eqn *eqn);

/**
 * Get the permeability of free space.
 *
 * @param eqn MHD equation object.
 * @return Permeability of free space.
 */
double gkyl_wv_mhd_mu0(const struct gkyl_wv_eqn *eqn);

/**
 * Get the Riemann solver.
 *
 * @param eqn MHD equation object.
 * @return Riemann solver.
 */
enum gkyl_wv_mhd_rp gkyl_wv_mhd_rp_type(const struct gkyl_wv_eqn *eqn);

/**
 * Whether an equation object is one of the MHD equation objects (Newtonian, SR or GR), whose
 * divergence scheme the functions below get and set.
 *
 * @param eqn Equation object.
 * @return True for an MHD equation object.
 */
bool gkyl_wv_eqn_is_mhd(const struct gkyl_wv_eqn *eqn);

/**
 * Get the divergence scheme.
 *
 * @param eqn MHD equation object (Newtonian, SR or GR).
 * @return Divergence scheme.
 */
enum gkyl_wv_mhd_div_constraint gkyl_wv_mhd_divergence_constraint(const struct gkyl_wv_eqn *eqn);

/**
 * Get the speed of the GLM correction.
 *
 * @param eqn MHD equation object (Newtonian, SR or GR).
 * @return c_h.
 */
double gkyl_wv_mhd_glm_ch(const struct gkyl_wv_eqn *eqn);

/**
 * Whether the speed of the GLM correction is set by the app each step (glm_ch = 0 in the input).
 *
 * @param eqn MHD equation object (Newtonian, SR or GR).
 * @return True if c_h follows the largest MHD speed of the domain.
 */
bool gkyl_wv_mhd_glm_ch_is_adaptive(const struct gkyl_wv_eqn *eqn);

/**
 * Get the damping parameter of the GLM correction.
 *
 * @param eqn MHD equation object (Newtonian, SR or GR).
 * @return alpha.
 */
double gkyl_wv_mhd_glm_alpha(const struct gkyl_wv_eqn *eqn);

/**
 * Set the speed of the GLM correction, on the host and (for an object on the device) on the device.
 *
 * @param eqn MHD equation object (Newtonian, SR or GR).
 * @param glm_ch c_h.
 */
void gkyl_wv_mhd_set_glm_ch(struct gkyl_wv_eqn *eqn, double glm_ch);

/**
 * Set the length of the damping of the correction potential of GLM, the smallest cell spacing of
 * the solver, on the host and (for an object on the device) on the device: the source of the
 * equation object damps psi at the rate alpha c_h / dx_damp (no damping before it is set).
 *
 * @param eqn MHD equation object (Newtonian, SR or GR).
 * @param dx_damp Smallest cell spacing.
 */
void gkyl_wv_mhd_set_glm_dx_damp(struct gkyl_wv_eqn *eqn, double dx_damp);

#pragma once

#include <gkyl_wv_eqn.h>
#include <gkyl_gr_spacetime.h>

// Type of Riemann-solver to use:
enum gkyl_wv_vacuum_einstein_conformal_rp {
  WV_VACUUM_EINSTEIN_CONFORMAL_RP_HLL = 0, // Default (HLL fluxes).
  WV_VACUUM_EINSTEIN_CONFORMAL_RP_LAX
};

// Input context, packaged as a struct.
struct gkyl_wv_vacuum_einstein_conformal_inp {
  double excision_threshold; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution; // Spacetime evolution system.

  enum gkyl_wv_vacuum_einstein_conformal_rp rp_type; // Type of Riemann-solver to use.
  bool use_gpu; // Whether the wave equation object is on the host (false) or the device (true).
};

/**
* Create a new vacuum Einstein equations object using the conformal Bona-Masso formalism.
*
* @param excision_threshold Excision threshold (lapse).
* @param spacetime_slicing Spacetime slicing condition.
* @param spacetime_evolution Spacetime evolution system.
* @param use_gpu Whether the wave equation object is on the host (false) or the device (true).
* @return Pointer to the vacuum Einstein equations object using the conformal Bona-Masso formalism.
*/
struct gkyl_wv_eqn *gkyl_wv_vacuum_einstein_conformal_new(
  double excision_threshold, enum gkyl_spacetime_slicing spacetime_slicing,
  enum gkyl_spacetime_evolution spacetime_evolution, bool use_gpu
);

/**
* Create a new vacuum Einstein equations object using the conformal Bona-Masso formalism, from an input context struct.
*
* @param inp Input context struct.
* @return Pointer to the vacuum Einstein equations object using the conformal Bona-Masso formalism.
*/
struct gkyl_wv_eqn *gkyl_wv_vacuum_einstein_conformal_inew(
  const struct gkyl_wv_vacuum_einstein_conformal_inp *inp
);

/**
* Get excision threshold.
*
* @param eqn Vacuum Einstein equations object using the conformal Bona-Masso formalism.
* @return Excision threshold (lapse).
*/
double gkyl_wv_vacuum_einstein_conformal_excision_threshold(const struct gkyl_wv_eqn *eqn);

/**
* Get spacetime slicing condition.
*
* @param eqn Vacuum Einstein equations object using the conformal Bona-Masso formalism.
* @return Spacetime slicing condition.
*/
enum gkyl_spacetime_slicing gkyl_wv_vacuum_einstein_conformal_spacetime_slicing(
  const struct gkyl_wv_eqn *eqn
);

/**
* Get spacetime evolution system.
*
* @param eqn Vacuum Einstein equations object using the conformal Bona-Masso formalism.
* @return Spacetime evolution system.
*/
enum gkyl_spacetime_evolution gkyl_wv_vacuum_einstein_conformal_spacetime_evolution(
  const struct gkyl_wv_eqn *eqn
);

/**
 * SSP-RK3 step of the source of a state over dt. An excised state is left as it is; a live state
 * takes the three stages whatever its lapse (the excision threshold does not enter them), each
 * evolved state checked for a positive lapse, a positive-definite metric (W positive too) and finite components;
 * the completed state is then excised (the zero state) if its lapse is below the excision
 * threshold.
 *
 * @param eqn Base equation object.
 * @param dt Time step.
 * @param q State, updated in place.
 * @return True on success; false, with q unchanged, if an evolved state is invalid.
 */
bool gkyl_wv_vacuum_einstein_conformal_source_step_checked(
  const struct gkyl_wv_eqn *eqn, double dt, double *q
);

/**
 * State of the equation object (77 components) from a spacetime object at a point, whether or not
 * the point lies in the spacetime's excision region, where
 * gkyl_wv_vacuum_einstein_conformal_state_from_spacetime gives the zero state.
 *
 * @param spacetime Spacetime object.
 * @param t Time.
 * @param xp Point (x, y, z).
 * @param q On output, the state.
 */
void gkyl_wv_vacuum_einstein_conformal_data_from_spacetime(
  const struct gkyl_gr_spacetime *spacetime, double t, const double xp[3], double *q
);

/**
* State of the vacuum Einstein equations using the conformal Bona-Masso formalism at a point of a
* spacetime: the conformal spatial metric psi^-4 gamma, with psi = det(gamma)^(1/12), half its
* derivatives and the auxiliary vector of these; the lapse, the extrinsic curvature in York's sign
* convention, the derivatives of the logarithm of the lapse, the shift and half the derivatives of
* the shift; the factor W = psi^-2 of the BSSN formalism with its first and second derivatives.
* The derivatives are the differences of the spacetime object (steps 1e-8, and 1e-4 for the second
* derivatives of W). The state is zero inside the excision region of the spacetime.
*
* @param spacetime Spacetime.
* @param t Time.
* @param xp Coordinates of the point (x, y, z).
* @param q On output, the state (77 components).
*/
void gkyl_wv_vacuum_einstein_conformal_state_from_spacetime(
  const struct gkyl_gr_spacetime *spacetime, double t, const double xp[3], double *q
);

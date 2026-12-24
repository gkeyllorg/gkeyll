#pragma once

#include <gkyl_wv_eqn.h>
#include <gkyl_gr_spacetime.h>

// Type of Riemann-solver to use:
enum gkyl_wv_vacuum_einstein_rp {
  WV_VACUUM_EINSTEIN_RP_HLL = 0, // Default (HLL fluxes).
  WV_VACUUM_EINSTEIN_RP_LAX,
  WV_VACUUM_EINSTEIN_RP_ROE // Characteristic decomposition (gkyl_vacuum_einstein_frame_roe_waves).
};

// Input context, packaged as a struct.
struct gkyl_wv_vacuum_einstein_inp {
  double excision_threshold; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution; // Spacetime evolution system.
  // Shift condition: held (default), or the integrated Gamma-driver
  // d_t beta^i = mu G^i - eta beta^i + beta^r d_r beta^i, G^i the contracted Christoffel symbol of
  // the spatial metric and mu = c f(alpha) alpha^2, f the slicing function, so that the shift speed
  // is sqrt(c) times the gauge speed.
  enum gkyl_spacetime_shift_condition shift_condition;
  double shift_driver_c; // Square c of the ratio of the shift speed to the gauge speed.
  double shift_driver_eta; // Damping rate eta of the Gamma-driver.

  enum gkyl_wv_vacuum_einstein_rp rp_type; // Type of Riemann-solver to use.
  bool use_gpu; // Whether the wave equation object is on the host (false) or the device (true).
};

/**
* Create a new vacuum Einstein equations object using the Bona-Masso formalism.
*
* @param excision_threshold Excision threshold (lapse).
* @param spacetime_slicing Spacetime slicing condition.
* @param spacetime_evolution Spacetime evolution system.
* @param use_gpu Whether the wave equation object is on the host (false) or the device (true).
* @return Pointer to the vacuum Einstein equations object using the Bona-Masso formalism.
*/
struct gkyl_wv_eqn *gkyl_wv_vacuum_einstein_new(
  double excision_threshold, enum gkyl_spacetime_slicing spacetime_slicing,
  enum gkyl_spacetime_evolution spacetime_evolution, bool use_gpu
);

/**
* Create a new vacuum Einstein equations object using the Bona-Masso formalism, from an input context struct.
*
* @param inp Input context struct.
* @return Pointer to the vacuum Einstein equations object using the Bona-Masso formalism.
*/
struct gkyl_wv_eqn *gkyl_wv_vacuum_einstein_inew(const struct gkyl_wv_vacuum_einstein_inp *inp);

/**
* Get excision threshold.
*
* @param eqn Vacuum Einstein equations object using the Bona-Masso formalism.
* @return Excision threshold (lapse).
*/
double gkyl_wv_vacuum_einstein_excision_threshold(const struct gkyl_wv_eqn *eqn);

/**
* Get spacetime slicing condition.
*
* @param eqn Vacuum Einstein equations object using the Bona-Masso formalism.
* @return Spacetime slicing condition.
*/
enum gkyl_spacetime_slicing gkyl_wv_vacuum_einstein_spacetime_slicing(const struct gkyl_wv_eqn *eqn
);

/**
* Get spacetime evolution system.
*
* @param eqn Vacuum Einstein equations object using the Bona-Masso formalism.
* @return Spacetime evolution system.
*/
enum gkyl_spacetime_evolution gkyl_wv_vacuum_einstein_spacetime_evolution(
  const struct gkyl_wv_eqn *eqn
);

/**
 * Whether the system of an Einstein equation object has a complete set of characteristic fields
 * in closed form (harmonic or 1+log slicing and, under the Gamma-driver, 0 < shift_driver_c < 1).
 *
 * @param eqn Base equation object.
 * @return True if the characteristic decomposition applies.
 */
bool gkyl_wv_vacuum_einstein_has_char_decomp(const struct gkyl_wv_eqn *eqn);

/**
 * Ghost state of a characteristic edge: the skin state plus, in the characteristic decomposition
 * at the skin state in the frame of the face, the departure of qout from the skin state for the
 * fields that leave the domain through the face and that of qin for the fields that enter it; the
 * fields of speed 0 keep their skin values. The skin state if it is excised. The object must have
 * a complete set of characteristic fields (gkyl_wv_vacuum_einstein_has_char_decomp).
 *
 * @param eqn Base equation object.
 * @param tau1 First tangent vector of the face.
 * @param tau2 Second tangent vector of the face.
 * @param norm Normal vector of the face.
 * @param outward Sign of the normal speeds that leave the domain: 1 at an upper edge, -1 at a lower
 *   edge.
 * @param qskin Skin state.
 * @param qout State whose departure from the skin state the outgoing fields take.
 * @param qin State whose departure from the skin state the incoming fields take.
 * @param qghost On output, the ghost state.
 */
void gkyl_wv_vacuum_einstein_characteristic_ghost(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  double outward, const double *qskin, const double *qout, const double *qin, double *qghost
);

/**
* State of the vacuum Einstein equations using the Bona-Masso formalism at a point of a spacetime:
* the spatial metric, the lapse, the extrinsic curvature in York's sign convention, half the
* derivatives of the spatial metric, the derivatives of the logarithm of the lapse, the auxiliary
* vector, the shift and half the derivatives of the shift, with the derivatives by the differences
* of the spacetime object (steps 1e-8). The state is zero inside the excision region of the
* spacetime.
*
* @param spacetime Spacetime.
* @param t Time.
* @param xp Coordinates of the point (x, y, z).
* @param q On output, the state (64 components).
*/
void gkyl_wv_vacuum_einstein_state_from_spacetime(
  const struct gkyl_gr_spacetime *spacetime, double t, const double xp[3], double *q
);

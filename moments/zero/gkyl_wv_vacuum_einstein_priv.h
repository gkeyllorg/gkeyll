#pragma once

// Private header, not for direct use in user-facing code.

#include <math.h>
#include <gkyl_array.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_eqn_type.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

struct wv_vacuum_einstein {
  struct gkyl_wv_eqn eqn; // Base equation object.

  double excision_threshold; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution; // Spacetime evolution system.
  enum gkyl_spacetime_shift_condition shift_condition; // Shift condition.
  double shift_driver_c; // Square of the ratio of the shift speed to the gauge speed.
  double shift_driver_eta; // Damping rate of the shift in the Gamma-driver.
};

/**
* Coefficient mu = c f(alpha) alpha^2 of the contracted Christoffel symbol in the Gamma-driver, f
* the slicing function (0 geodesic, 1 harmonic, 2 / alpha 1+log), so that the shift speed
* sqrt(mu gamma^nn) is sqrt(c) times the gauge speed alpha sqrt(f gamma^nn).
*
* @param shift_driver_c Square of the ratio of the shift speed to the gauge speed.
* @param spacetime_slicing Spacetime slicing condition.
* @param lapse Lapse function.
* @return Coefficient mu of the Gamma-driver.
*/
GKYL_CU_DH static inline double
gkyl_vacuum_einstein_gamma_driver_mu(
  double shift_driver_c, enum gkyl_spacetime_slicing spacetime_slicing, double lapse
)
{
  double slicing_func_lapse_sq = 0.0;
  if (spacetime_slicing == GKYL_GEODESIC_SLICING) {
    slicing_func_lapse_sq = 0.0;
  } else if (spacetime_slicing == GKYL_HARMONIC_SLICING) {
    slicing_func_lapse_sq = lapse * lapse;
  } else if (spacetime_slicing == GKYL_1PLUSLOG_SLICING) {
    slicing_func_lapse_sq = 2.0 * lapse;
  }

  return shift_driver_c * slicing_func_lapse_sq;
}

/**
* Is the state excised? A cell is excised where its lapse is below the excision threshold, and,
* whatever the threshold, where it holds the zero state (lapse zero) that the initial data and the
* source step leave in the cells they excise.
*
* @param excision_threshold Excision threshold (lapse).
* @param q Conserved variable vector.
* @return Whether the state is excised.
*/
GKYL_CU_DH static inline bool
gkyl_vacuum_einstein_is_excised(double excision_threshold, const double q[64])
{
  return (q[9] < excision_threshold) || (q[9] == 0.0);
}

/**
* Compute flux vector. Assumes rotation to local coordinate system.
*
* @param excision_threshold Excision threshold (lapse).
* @param spacetime_slicing Spacetime slicing condition.
* @param spacetime_evolution Spacetime evolution system.
* @param shift_condition Shift condition.
* @param shift_driver_c Square of the ratio of the shift speed to the gauge speed.
* @param shift_driver_eta Damping rate of the shift in the Gamma-driver.
* @param q Conserved variable vector.
* @param flux Flux vector in direction 'dir' (output).
*/
GKYL_CU_D void gkyl_vacuum_einstein_flux(
  double excision_threshold, enum gkyl_spacetime_slicing spacetime_slicing,
  enum gkyl_spacetime_evolution spacetime_evolution,
  enum gkyl_spacetime_shift_condition shift_condition, double shift_driver_c,
  double shift_driver_eta, const double q[64], double flux[64]
);

/**
* Compute the rate of the shift under the integrated Gamma-driver without its advection:
* mu G^i - eta beta^i, with G^i = gamma^il (gamma^jk D_ljk - 2 V_l) the contracted Christoffel
* symbol of the spatial metric written with the auxiliary vector and mu = c f(alpha) alpha^2
* (gkyl_vacuum_einstein_gamma_driver_mu).
*
* @param shift_driver_c Square of the ratio of the shift speed to the gauge speed.
* @param shift_driver_eta Damping rate of the shift.
* @param spacetime_slicing Spacetime slicing condition.
* @param q Conserved variable vector.
* @param inv_spatial_metric Inverse spatial metric tensor of q.
* @param rate Rate of the shift without its advection (output).
*/
GKYL_CU_D void gkyl_vacuum_einstein_gamma_driver_rate(
  double shift_driver_c, double shift_driver_eta, enum gkyl_spacetime_slicing spacetime_slicing,
  const double q[64], const double inv_spatial_metric[3][3], double rate[3]
);

/**
* Compute inverse spatial metric tensor (in contravariant component form) given the conserved variables.
*
* @param q Conserved variable vector.
* @param inv_spatial_metric Inverse spatial metric tensor (output).
*/
GKYL_CU_D void gkyl_vacuum_einstein_inv_spatial_metric(
  const double q[64], double inv_spatial_metric[3][3]
);

/**
* Compute the maximum absolute wave speed along the first num_dirs coordinate directions: 3 for
* the cell, 1 for a face whose state is in the face frame (normal first).
*
* @param excision_threshold Excision threshold (lapse).
* @param spacetime_slicing Spacetime slicing condition.
* @param shift_condition Shift condition.
* @param shift_driver_c Square of the ratio of the shift speed to the gauge speed.
* @param q Conserved variable vector.
* @param num_dirs Number of coordinate directions, from the first.
* @return Maximum absolute wave speed for a given q.
*/
GKYL_CU_D static inline double gkyl_vacuum_einstein_max_abs_speed(
  double excision_threshold, enum gkyl_spacetime_slicing spacetime_slicing,
  enum gkyl_spacetime_shift_condition shift_condition, double shift_driver_c, const double q[64],
  int num_dirs
);

/**
* Compute Riemann variables given the conserved variables.
*
* @param eqn Base equation object.
* @param qstate Current state vector.
* @param qin Conserved variable vector (input).
* @param wout Riemann variable vector (output).
*/
GKYL_CU_D static inline void cons_to_riem(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *qin, double *wout
);

/**
* Compute conserved variables given the Riemann variables.
*
* @param eqn Base equation object.
* @param qstate Current state vector.
* @param win Riemann variable vector (input).
* @param qout Conserved variable vector (output).
*/
GKYL_CU_D static inline void riem_to_cons(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *win, double *qout
);

/**
* Boundary condition function for applying wall boundary conditions for the vacuum Einstein equations using the Bona-Masso formalism.
*
* @param eqn Base equation object.
* @param t Current simulation time.
* @param nc Number of boundary cells to which to apply wall boundary conditions.
* @param skin Skin cells in boundary region (from which values are copied).
* @param ghost Ghost cells in boundary region (to which values are copied).
* @param ctx Context to pass to the function.
*/
GKYL_CU_D static void vacuum_einstein_wall(
  const struct gkyl_wv_eqn *eqn, double t, int nc, const double *skin, double *GKYL_RESTRICT ghost,
  void *ctx
);

/**
* Rotate state vector from global to local coordinate frame.
*
* @param eqn Base equation object.
* @param tau1 First tangent vector of the coordinate frame.
* @param tau2 Second tangent vector of the coordinate frame.
* @param norm Normal vector of the coordinate frame.
* @param qglobal State vector in global coordinate frame (input).
* @param qlocal State vector in local coordinate frame (output).
*/
GKYL_CU_D static inline void rot_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
);

/**
* Rotate state vector from local to global coordinate frame.
*
* @param eqn Base equation object.
* @param tau1 First tangent vector of the coordinate frame.
* @param tau2 Second tangent vector of the coordinate frame.
* @param norm Normal vector of the coordinate frame.
* @param qlocal State vector in local coordinate frame (input).
* @param qglobal State vector in global coordinate frame (output).
*/
GKYL_CU_D static inline void rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
);

/**
* Compute waves and speeds using Lax fluxes.
*
* @param eqn Base equation object.
* @param delta Jump across interface to split.
* @param ql Conserved variables on the left of the interface.
* @param qr Conserved variables on the right of the interface.
* @param waves Waves (output).
* @param s Wave speeds (output).
* @return Maximum wave speed.
*/
GKYL_CU_D static double wave_lax(
  const struct gkyl_wv_eqn *eqn, const double *delta, const double *ql, const double *qr,
  double *waves, double *s
);

/**
* Compute fluctuations using Lax fluxes.
*
* @param eqn Base equation object.
* @param ql Conserved variable vector on the left of the interface.
* @param qr Conserved variable vector on the right of the interface.
* @param waves Waves (input).
* @param s Wave speeds (input).
* @param amdq Left-moving fluctuations (output).
* @param apdq Right-moving fluctuations (output).
*/
GKYL_CU_D static void qfluct_lax(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, const double *waves,
  const double *s, double *amdq, double *apdq
);

/**
* Compute waves and speeds using Lax fluxes (with potential fallback).
*
* @param eqn Base equation object.
* @param type Type of Riemann-solver flux to use.
* @param delta Jump across interface to split.
* @param ql Conserved variables on the left of the interface.
* @param qr Conserved variables on the right of the interface.
* @param phil Embedded boundary function on the left of the interface.
* @param phir Embedded boundary function on the right of the interface.
* @param waves Waves (output).
* @param s Wave speeds (output).
* @return Maximum wave speed.
*/
GKYL_CU_D static double wave_lax_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, const double phil, const double phir, double *waves, double *s
);

/**
* Compute fluctuations using Lax fluxes (with potential fallback),
*
* @param eqn Base equation object.
* @param type Type of Riemann-solver flux to use.
* @param ql Conserved variable vector on the left of the interface.
* @param qr Conserved variable vector on the right of the interface.
* @param phil Embedded boundary function on the left of the interface.
* @param phir Embedded boundary function on the right of the interface.
* @param waves Waves (input).
* @param s Wave speeds (input).
* @param amdq Left-moving fluctuations (output).
* @param apdq Right-moving fluctuations (output).
*/
GKYL_CU_D static void qfluct_lax_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  const double phil, const double phir, const double *waves, const double *s, double *amdq,
  double *apdq
);

/**
* Compute waves and speeds using HLL fluxes.
*
* @param eqn Base equation object.
* @param delta Jump across interface to split.
* @param ql Conserved variables on the left of the interface.
* @param qr Conserved variables on the right of the interface.
* @param waves Waves (output).
* @param s Wave speeds (output).
* @return Maximum wave speed.
*/
GKYL_CU_D static double wave_hll(
  const struct gkyl_wv_eqn *eqn, const double *delta, const double *ql, const double *qr,
  double *waves, double *s
);

/**
* Compute fluctuations using HLL fluxes.
*
* @param eqn Base equation object.
* @param ql Conserved variable vector on the left of the interface.
* @param qr Conserved variable vector on the right of the interface.
* @param waves Waves (input).
* @param s Wave speeds (input).
* @param amdq Left-moving fluctuations (output).
* @param apdq Right-moving fluctuations (output).
*/
GKYL_CU_D static void qfluct_hll(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, const double *waves,
  const double *s, double *amdq, double *apdq
);

/**
* Compute waves and speeds using HLL fluxes (with potential fallback).
*
* @param eqn Base equation object.
* @param type Type of Riemann-solver flux to use.
* @param delta Jump across interface to split.
* @param ql Conserved variables on the left of the interface.
* @param qr Conserved variables on the right of the interface.
* @param phil Embedded boundary function on the left of the interface.
* @param phir Embedded boundary function on the right of the interface.
* @param waves Waves (output).
* @param s Wave speeds (output).
* @return Maximum wave speed.
*/
GKYL_CU_D static double wave_hll_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, const double phil, const double phir, double *waves, double *s
);

/**
* Compute fluctuations using HLL fluxes (with potential fallback),
*
* @param eqn Base equation object.
* @param type Type of Riemann-solver flux to use.
* @param ql Conserved variable vector on the left of the interface.
* @param qr Conserved variable vector on the right of the interface.
* @param phil Embedded boundary function on the left of the interface.
* @param phir Embedded boundary function on the right of the interface.
* @param waves Waves (input).
* @param s Wave speeds (input).
* @param amdq Left-moving fluctuations (output).
* @param apdq Right-moving fluctuations (output).
*/
GKYL_CU_D static void qfluct_hll_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  const double phil, const double phir, const double *waves, const double *s, double *amdq,
  double *apdq
);

/**
* Compute jump in flux given two conserved variable states.
*
* @param eqn Base equation object.
* @param ql Conserved variable vector on the left of the interface (input).
* @param qr Conserved variable vector on the right of the interface (input).
* @param flux_jump Jump in flux vector (output).
* @return Maximum wave speeds for states ql and qr.
*/
GKYL_CU_D static double flux_jump(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *flux_jump
);

/**
* Determine whether invariant domain of the vacuum Einstein equations using the Bona-Masso formalism is satisfied.
*
* @param eqn Base equation object.
* @param q Conserved variable vector.
* @return Whether the invariant domain is satisfied.
*/
GKYL_CU_D static bool check_inv(const struct gkyl_wv_eqn *eqn, const double *q);

/**
* Compute maximum wave speed from a conserved variable vector.
*
* @param eqn Base equation object.
* @param q Conserved variable vector.
* @return Maximum absolute wave speed.
*/
GKYL_CU_D static double max_speed(const struct gkyl_wv_eqn *eqn, const double *q);

/**
* Convert conserved variables to diagnostic variables.
*
* @param eqn Base equation object.
* @param qin Conserved variable vector (input).
* @param diag Diagnostic variable vector (output).
*/
GKYL_CU_D static inline void vacuum_einstein_cons_to_diag(
  const struct gkyl_wv_eqn *eqn, const double *qin, double *diag
);

/**
* Compute forcing/source term vector from conserved variables.
*
* @param eqn Base equation object.
* @param qin Conserved variable vector (input).
* @param sout Forcing/source term vector (output).
*/
GKYL_CU_DH static inline void vacuum_einstein_source(
  const struct gkyl_wv_eqn *eqn, const double *qin, double *sout
);

/**
* Advance a state over a time step by the source alone: the three stages of the strong-stability
* preserving Runge-Kutta method of third order, each an Euler step of the source. A stage leaves a
* cell whose lapse is below the excision threshold as it is, and empties (sets to zero) a cell
* whose lapse it takes below the threshold.
*
* @param eqn Base equation object.
* @param dt Time step.
* @param q Conserved variable vector; updated in place.
*/
static void vacuum_einstein_source_step(const struct gkyl_wv_eqn *eqn, double dt, double *q);

/**
* Free vacuum Einstein equations object using the Bona-Masso formalism.
*
* @param ref Reference counter for vacuum Einstein equations object using the Bona-Masso formalism.
*/
void gkyl_vacuum_einstein_free(const struct gkyl_ref_count *ref);
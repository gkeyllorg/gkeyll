#pragma once

// Private header, not for direct use in user-facing code.

#include <math.h>
#include <gkyl_array.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_eqn_type.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_vacuum_einstein_frame.h>

struct wv_vacuum_einstein {
  struct gkyl_wv_eqn eqn; // Base equation object.

  struct gkyl_vacuum_einstein_frame_par par; // Parameters of the system.
};

/**
* Boundary condition function for applying wall boundary conditions for the vacuum Einstein equations using the Bona-Masso formalism.
*
* @param eqn Base equation object.
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
* @param t Current simulation time.
* @param nc Number of boundary cells to which to apply wall boundary conditions.
* @param skin Skin cells in boundary region (from which values are copied).
* @param ghost Ghost cells in boundary region (to which values are copied).
* @param ctx Context to pass to the function.
*/
GKYL_CU_D static void vacuum_einstein_wall(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, double t, int nc,
  const double *skin, double *GKYL_RESTRICT ghost, void *ctx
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
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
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
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr,
  const double phil, const double phir, double *waves, double *s
);

/**
* Compute fluctuations using Lax fluxes (with potential fallback),
*
* @param eqn Base equation object.
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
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
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, const double phil,
  const double phir, const double *waves, const double *s, double *amdq, double *apdq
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
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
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
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr,
  const double phil, const double phir, double *waves, double *s
);

/**
* Compute fluctuations using HLL fluxes (with potential fallback),
*
* @param eqn Base equation object.
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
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
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, const double phil,
  const double phir, const double *waves, const double *s, double *amdq, double *apdq
);

/**
* Compute waves and speeds using the Roe flux (gkyl_vacuum_einstein_frame_roe_waves), or the Lax
* flux for the low-order flux.
*
* @param eqn Base equation object.
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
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
GKYL_CU_D static double wave_roe_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr,
  const double phil, const double phir, double *waves, double *s
);

/**
* Compute fluctuations using the Roe flux, or the Lax flux for the low-order flux.
*
* @param eqn Base equation object.
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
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
GKYL_CU_D static void qfluct_roe_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, const double phil,
  const double phir, const double *waves, const double *s, double *amdq, double *apdq
);

/**
* Compute jump in flux given two conserved variable states.
*
* @param eqn Base equation object.
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
* @param ql Conserved variable vector on the left of the interface (input).
* @param qr Conserved variable vector on the right of the interface (input).
* @param flux_jump Jump in flux vector (output).
* @return Maximum wave speeds for states ql and qr.
*/
GKYL_CU_D static double flux_jump(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *ql,
  const double *qr, double *flux_jump
);

/**
* Determine whether invariant domain of the vacuum Einstein equations using the Bona-Masso formalism is satisfied.
*
* @param eqn Base equation object.
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
* @param q Conserved variable vector.
* @return Whether the invariant domain is satisfied.
*/
GKYL_CU_D static bool check_inv(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
);

/**
* Compute maximum wave speed from a conserved variable vector.
*
* @param eqn Base equation object.
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
* @param q Conserved variable vector.
* @return Maximum absolute wave speed.
*/
GKYL_CU_D static double max_speed(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
);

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
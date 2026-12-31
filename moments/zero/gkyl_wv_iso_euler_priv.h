#pragma once

// ** Partially formally-verified solvers for the isothermal Euler equations **
// ** Lax-Friedrichs Solver: **
// ** Proof of hyperbolicity preservation (rho and mom_x components): ../proofs/finite_volume/proof_isothermal_euler_mom_x_lax_hyperbolicity.rkt **
// ** Proof of hyperbolicity preservation (mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_lax_hyperbolicity.rkt **
// ** Proof of strict hyperbolicity preservation (rho and mom_x components): ../proofs/finite_volume/proof_isothermal_euler_mom_x_lax_strict_hyperbolicity.rkt **
// ** Proof of strict hyperbolicity preservation (mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_lax_strict_hyperbolicity.rkt **
// ** Proof of CFL stability (rho and mom_x components): ../proofs/finite_volume/proof_isothermal_euler_mom_x_lax_cfl_stability.rkt **
// ** Proof of CFL stability (mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_lax_cfl_stability.rkt **
// ** Proof of local Lipschitz continuity of discrete flux function (rho and mom_x components): NOT PROVEN **
// ** Proof of local Lipschitz continuity of discrete flux function (mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_lax_local_lipschitz.rkt **
// ** Roe Solver: **
// ** Proof of hyperbolicity preservation (rho and mom_x components): NOT PROVEN **
// ** Proof of hyperbolicity preservation (mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_roe_hyperbolicity.rkt **
// ** Proof of strict hyperbolicity preservation (rho and mom_x components): NOT PROVEN **
// ** Proof of strict hyperbolicity preservation (mom_y and mom_z components): NOT PROVEN **
// ** Proof of flux conservation (jump continuity, rho and mom_x components): NOT PROVEN **
// ** Proof of flux conservation (jump continuity, mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_roe_flux_conservation.rkt **

// Private header, not for direct use in user-facing code.

#include <math.h>
#include <gkyl_array.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_eqn_type.h>
#include <gkyl_iso_euler_frame.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

struct wv_iso_euler {
  struct gkyl_wv_eqn eqn; // Base equation object.
  double vt; // Thermal velocity.
  enum gkyl_wv_iso_euler_rp rp_type; // Type of Riemann-solver.
};

/**
* Compute Riemann variables given the conserved variables: the characteristic amplitudes of
* gkyl_iso_euler_frame_char_amp at the eigensystem of the state, in the frame of a face (x along
* the normal).
*
* @param eqn Base equation object.
* @param qstate Current state vector.
* @param qin Conserved variable vector (input).
* @param wout Riemann variable vector (output).
*/
GKYL_CU_DH static inline void
iso_euler_cons_to_riem(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *qin, double *wout
)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  struct gkyl_iso_euler_frame_eig eig;
  gkyl_iso_euler_frame_eig_state(iso_euler->vt, qstate, &eig);
  gkyl_iso_euler_frame_char_amp(&eig, qin, wout);
}

/**
* Compute conserved variables given the Riemann variables.
*
* @param eqn Base equation object.
* @param qstate Current state vector.
* @param win Riemann variable vector (input).
* @param qout Conserved variable vector (output).
*/
GKYL_CU_DH static inline void
iso_euler_riem_to_cons(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *win, double *qout
)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  struct gkyl_iso_euler_frame_eig eig;
  gkyl_iso_euler_frame_eig_state(iso_euler->vt, qstate, &eig);
  gkyl_iso_euler_frame_char_recomp(&eig, win, qout);
}

/**
* Compute the speeds of the characteristic fields of a state in the frame of a face, in the order
* of the Riemann variables.
*
* @param eqn Base equation object.
* @param qlocal State in the frame of the face.
* @param speeds On output, the speeds.
*/
GKYL_CU_DH static inline void
iso_euler_riem_speeds(const struct gkyl_wv_eqn *eqn, const double *qlocal, double *speeds)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  struct gkyl_iso_euler_frame_eig eig;
  gkyl_iso_euler_frame_eig_state(iso_euler->vt, qlocal, &eig);
  gkyl_iso_euler_frame_char_speeds(&eig, speeds);
}

// Parts of a vector in the characteristic fields of a state and the speeds of the fields
// (wv_char_parts_t).
GKYL_CU_DH static inline void
iso_euler_char_parts(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qstate, const double *vlocal, double *parts, double *speeds
)
{
  enum { meqn = 4 };
  double amp[meqn], unit[meqn];
  iso_euler_cons_to_riem(eqn, qstate, vlocal, amp);
  for (int p = 0; p < meqn; ++p) {
    for (int m = 0; m < meqn; ++m) {
      unit[m] = 0.0;
    }
    unit[p] = amp[p];
    iso_euler_riem_to_cons(eqn, qstate, unit, &parts[p * meqn]);
  }
  iso_euler_riem_speeds(eqn, qstate, speeds);
}

/**
* Boundary condition function for applying wall boundary conditions for the isothermal Euler equations.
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
GKYL_CU_DH static inline void
iso_euler_wall(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, double t, int nc,
  const double *skin, double *GKYL_RESTRICT ghost, void *ctx
)
{
  // Copy density.
  ghost[0] = skin[0];

  // Zero normal for the momentum.
  ghost[1] = -skin[1];
  ghost[2] = skin[2];
  ghost[3] = skin[3];
}

/**
* Boundary condition function for applying no-slip boundary conditions for the isothermal Euler equations.
*
* @param eqn Base equation object.
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
* @param t Current simulation time.
* @param nc Number of boundary cells to which to apply no-slip boundary conditions.
* @param skin Skin cells in boundary region (from which values are copied).
* @param ghost Ghost cells in boundary region (to which values are copied).
* @param ctx Context to pass to the function.
*/
GKYL_CU_DH static inline void
iso_euler_no_slip(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, double t, int nc,
  const double *skin, double *GKYL_RESTRICT ghost, void *ctx
)
{
  // Copy density.
  ghost[0] = skin[0];

  // Zero normal and tangent for the momentum.
  ghost[1] = -skin[1];
  ghost[2] = -skin[2];
  ghost[3] = -skin[3];
}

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
GKYL_CU_DH static inline void
iso_euler_rot_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  gkyl_iso_euler_frame_rot_to_local(tau1, tau2, norm, qglobal, qlocal);
}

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
GKYL_CU_DH static inline void
iso_euler_rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  gkyl_iso_euler_frame_rot_to_global(tau1, tau2, norm, qlocal, qglobal);
}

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
* @param waves Waves (output).
* @param s Wave speeds (output).
* @return Maximum wave speed.
*/
GKYL_CU_DH static inline double
iso_euler_wave_lax_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr,
  const double phil, const double phir, double *waves, double *s
)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  return gkyl_iso_euler_frame_lax_waves(iso_euler->vt, ql, qr, waves, s);
}

/**
* Compute fluctuations using Lax fluxes (with potential fallback),
*
* @param eqn Base equation object.
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
* @param type Type of Riemann-solver flux to use.
* @param ql Conserved variable vector on the left of the interface.
* @param qr Conserved variable vector on the right of the interface.
* @param waves Waves (input).
* @param s Wave speeds (input).
* @param amdq Left-moving fluctuations (output).
* @param apdq Right-moving fluctuations (output).
*/
GKYL_CU_DH static inline void
iso_euler_qfluct_lax_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, const double phil,
  const double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  gkyl_iso_euler_frame_qfluct(2, waves, s, amdq, apdq);
}

/**
* Compute waves and speeds using Roe fluxes (with potential fallback).
*
* @param eqn Base equation object.
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
* @param type Type of Riemann-solver flux to use.
* @param delta Jump across interface to split.
* @param ql Conserved variables on the left of the interface.
* @param qr Conserved variables on the right of the interface.
* @param waves Waves (output).
* @param s Wave speeds (output).
* @return Maximum wave speed.
*/
GKYL_CU_DH static inline double
iso_euler_wave_roe_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr,
  const double phil, const double phir, double *waves, double *s
)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  if (type == GKYL_WV_HIGH_ORDER_FLUX) {
    return gkyl_iso_euler_frame_roe_waves(iso_euler->vt, delta, ql, qr, waves, s);
  } else {
    return gkyl_iso_euler_frame_lax_waves(iso_euler->vt, ql, qr, waves, s);
  }

  return 0.0; // Unreachable code.
}

/**
* Compute fluctuations using Roe fluxes (with potential fallback),
*
* @param eqn Base equation object.
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
* @param type Type of Riemann-solver flux to use.
* @param ql Conserved variable vector on the left of the interface.
* @param qr Conserved variable vector on the right of the interface.
* @param waves Waves (input).
* @param s Wave speeds (input).
* @param amdq Left-moving fluctuations (output).
* @param apdq Right-moving fluctuations (output).
*/
GKYL_CU_DH static inline void
iso_euler_qfluct_roe_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, const double phil,
  const double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  if (type == GKYL_WV_HIGH_ORDER_FLUX) {
    gkyl_iso_euler_frame_qfluct(3, waves, s, amdq, apdq);
  } else {
    gkyl_iso_euler_frame_qfluct(2, waves, s, amdq, apdq);
  }
}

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
GKYL_CU_DH static inline double
iso_euler_flux_jump(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *ql,
  const double *qr, double *flux_jump
)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  double vt = iso_euler->vt; // Thermal velocity.

  double fr[4], fl[4];
  gkyl_iso_euler_frame_flux(vt, ql, fl);
  gkyl_iso_euler_frame_flux(vt, qr, fr);

  for (int i = 0; i < 4; i++) {
    flux_jump[i] = fr[i] - fl[i];
  }

  double amaxl = gkyl_iso_euler_frame_max_abs_speed(vt, ql);
  double amaxr = gkyl_iso_euler_frame_max_abs_speed(vt, qr);

  return fmax(amaxl, amaxr);
}

// Flux of a state through a face of the grid (wv_flux_t): the flux in the frame of the face times
// the area of the face per unit area in the computational coordinates.
GKYL_CU_DH static inline void
iso_euler_face_flux(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qlocal, double *flux
)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  gkyl_iso_euler_frame_flux(iso_euler->vt, qlocal, flux);
  for (int i = 0; i < 4; ++i) {
    flux[i] *= geom->lenr[dir];
  }
}

/**
* Determine whether invariant domain of the isothermal Euler equations is satisfied.
*
* @param eqn Base equation object.
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
* @param q Conserved variable vector.
* @return Whether the invariant domain is satisfied.
*/
GKYL_CU_DH static inline bool
iso_euler_check_inv(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  return q[0] > 0.0; // Density must be positive.
}

/**
* Compute maximum wave speed from a conserved variable vector.
*
* @param eqn Base equation object.
* @param geom Geometry record that holds the face.
* @param dir Direction of the face.
* @param q Conserved variable vector.
* @return Maximum absolute wave speed.
*/
GKYL_CU_DH static inline double
iso_euler_max_speed(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  double vt = iso_euler->vt; // Thermal velocity.

  return gkyl_iso_euler_frame_max_abs_speed(vt, q);
}

/**
* Convert conserved variables to diagnostic variables.
*
* @param eqn Base equation object.
* @param qin Conserved variable vector (input).
* @param diag Diagnostic variable vector (output).
*/
GKYL_CU_DH static inline void
iso_euler_cons_to_diag(const struct gkyl_wv_eqn *eqn, const double *qin, double *diag)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  double vt = iso_euler->vt;

  // Density and momentum as they are, the flow kinetic energy and the isothermal free energy
  // v_t^2 rho ln rho (conserved with the kinetic energy in smooth flows).
  for (int i = 0; i < 4; i++) {
    diag[i] = qin[i];
  }
  diag[4] = 0.5 * (qin[1] * qin[1] + qin[2] * qin[2] + qin[3] * qin[3]) / qin[0];
  diag[5] = vt * vt * qin[0] * log(qin[0]);
}

/**
* Compute forcing/source term vector from conserved variable vector.
*
* @param eqn Base equation object.
* @param qin Conserved variable vector (input).
* @param sout Forcing/source term vector (output).
*/
GKYL_CU_DH static inline void
iso_euler_source(const struct gkyl_wv_eqn *eqn, const double *qin, double *sout)
{
  for (int i = 0; i < 4; i++) {
    sout[i] = 0.0;
  }
}

/**
 * Set the wave functions of an isothermal Euler object where the caller runs: the host functions
 * on the host, the device functions on the device (in the device copy).
 *
 * @param eqn Base of the isothermal Euler object.
 * @param rp_type Riemann solver.
 */
GKYL_CU_DH static inline void
iso_euler_set_funcs(struct gkyl_wv_eqn *eqn, enum gkyl_wv_iso_euler_rp rp_type)
{
  if (rp_type == WV_ISO_EULER_RP_LAX) {
    eqn->waves_func = iso_euler_wave_lax_l;
    eqn->qfluct_func = iso_euler_qfluct_lax_l;
  } else {
    eqn->waves_func = iso_euler_wave_roe_l;
    eqn->qfluct_func = iso_euler_qfluct_roe_l;
  }
  eqn->ffluct_func = 0;

  eqn->flux_jump = iso_euler_flux_jump;
  eqn->check_inv_func = iso_euler_check_inv;
  eqn->max_speed_func = iso_euler_max_speed;
  eqn->rotate_to_local_func = iso_euler_rot_to_local;
  eqn->rotate_to_global_func = iso_euler_rot_to_global;

  eqn->wall_bc_func = iso_euler_wall;
  eqn->no_slip_bc_func = iso_euler_no_slip;

  eqn->cons_to_diag = iso_euler_cons_to_diag;

  eqn->source_func = iso_euler_source;
  eqn->source_step_func = 0;

  eqn->flux_func = iso_euler_face_flux;
  eqn->joint_limiter_func = 0;
  eqn->limiter_weights_func = 0;
  eqn->flux_jac_vec_func = 0;
  eqn->sweep_corr_func = 0;
  eqn->char_parts_func = iso_euler_char_parts;
}

/**
 * Device copy of an isothermal Euler object built on the host, with the device wave functions.
 *
 * @param iso_euler Isothermal Euler object on the host.
 * @return Base of the device copy.
 */
struct gkyl_wv_eqn *gkyl_wv_iso_euler_cu_dev_new(struct wv_iso_euler *iso_euler);

/**
* Free isothermal Euler equations object.
*
* @param ref Reference counter for isothermal Euler equations.
*/
void gkyl_iso_euler_free(const struct gkyl_ref_count *ref);

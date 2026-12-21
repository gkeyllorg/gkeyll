#pragma once

// Private header of wv_mhd: the equation object of ideal MHD (gkyl_wv_mhd.h) over the local-frame
// solvers of gkyl_mhd_frame.h, which take the state with its field and psi over sqrt(mu_0)
// (mhd_frame_units) and whose waves, fluctuations and fluxes return times sqrt(mu_0).

#include <math.h>

#include <gkyl_mhd_frame.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_mhd.h>

// Divergence scheme and GLM parameters, shared by the MHD equation objects (Newtonian and SR).
// Each of them starts with the base object and these parameters (the layout of struct
// wv_mhd_base), so that the gkyl_wv_mhd_glm_* accessors and the damping updater serve all of them.
struct wv_mhd_glm {
  enum gkyl_wv_mhd_div_constraint divb; // Divergence scheme.
  double ch; // Speed of the GLM correction.
  double alpha; // Damping of psi.
  bool ch_adaptive; // Whether the app sets ch each step.
};

struct wv_mhd_base {
  struct gkyl_wv_eqn eqn; // Base object.
  struct wv_mhd_glm glm; // Divergence scheme.
};

struct wv_mhd {
  struct gkyl_wv_eqn eqn; // Base object.
  struct wv_mhd_glm glm; // Divergence scheme (at the place of struct wv_mhd_base).
  double gas_gamma; // Adiabatic index.
  double mu0; // Permeability of free space.
  double sqrt_mu0, rsqrt_mu0; // Its square root and the reciprocal of the root.
  enum gkyl_wv_mhd_rp rp_type; // Riemann solver.
};

/**
 * Divergence scheme and GLM parameters from the input of an MHD equation object.
 *
 * @param divb Divergence scheme.
 * @param glm_ch Speed of the GLM correction (0: set by the app each step).
 * @param glm_alpha Damping of psi.
 * @return The parameters.
 */
static inline struct wv_mhd_glm
wv_mhd_glm_init(enum gkyl_wv_mhd_div_constraint divb, double glm_ch, double glm_alpha)
{
  return (struct wv_mhd_glm){
    .divb = divb,
    .ch = glm_ch,
    .alpha = glm_alpha,
    .ch_adaptive = divb == GKYL_MHD_DIVB_GLM && glm_ch == 0.0,
  };
}

/**
 * Free the MHD equation object.
 *
 * @param ref Reference counter of the equation object.
 */
void gkyl_wv_mhd_free(const struct gkyl_ref_count *ref);

/**
 * Fill an MHD equation object from its input, but for its function pointers and its device copy
 * (shared by the host and the device constructors; exits on an invalid input).
 *
 * @param inp Input parameters.
 * @param mhd MHD equation object.
 */
void wv_mhd_init(const struct gkyl_wv_mhd_inp *inp, struct wv_mhd *mhd);

/**
 * State in the units of gkyl_mhd_frame.h: the field and psi over sqrt(mu_0).
 *
 * @param mhd MHD equation object.
 * @param q State.
 * @param q_frame On output, the state in the units of the frame header.
 */
GKYL_CU_DH static inline void
mhd_frame_units(const struct wv_mhd *mhd, const double *q, double *q_frame)
{
  gkyl_mhd_frame_scale_field(mhd->rsqrt_mu0, q, q_frame);
}

/**
 * Speed of the GLM correction in the fluxes (0 without GLM).
 *
 * @param mhd MHD equation object.
 * @return c_h or 0.
 */
GKYL_CU_DH static inline double
mhd_flux_ch(const struct wv_mhd *mhd)
{
  return mhd->glm.divb == GKYL_MHD_DIVB_GLM ? mhd->glm.ch : 0.0;
}

// Waves of the solver of the object (high order), or the two waves of the local Lax flux of the
// full system (low order: gkyl_wave_prop takes two waves, and the others are not written). The
// largest MHD speed is returned (not the GLM speed, which enters the time step through the wave
// speeds), so that the largest speed of a step can set c_h of the next.
GKYL_CU_DH static double
mhd_waves(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  double ql_frame[9], qr_frame[9], smax;
  mhd_frame_units(mhd, ql, ql_frame);
  mhd_frame_units(mhd, qr, qr_frame);
  int num_waves = eqn->num_waves;
  if (type == GKYL_WV_LOW_ORDER_FLUX) {
    double amdq[9], apdq[9];
    num_waves = 2;
    smax = gkyl_mhd_frame_lax_full(
      mhd->gas_gamma, mhd_flux_ch(mhd), ql_frame, qr_frame, waves, s, amdq, apdq
    );
  } else {
    gkyl_mhd_frame_waves(
      mhd->rp_type, mhd->glm.divb, mhd->gas_gamma, mhd->glm.ch, ql_frame, qr_frame, waves, s
    );
    smax = fmax(
      gkyl_mhd_frame_max_abs_speed(mhd->gas_gamma, ql_frame),
      gkyl_mhd_frame_max_abs_speed(mhd->gas_gamma, qr_frame)
    );
  }
  for (int mw = 0; mw < num_waves; ++mw) {
    gkyl_mhd_frame_scale_field(mhd->sqrt_mu0, &waves[9 * mw], &waves[9 * mw]);
  }
  return smax;
}

GKYL_CU_DH static void
mhd_qfluct(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double phil, double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  double ql_frame[9], qr_frame[9];
  mhd_frame_units(mhd, ql, ql_frame);
  mhd_frame_units(mhd, qr, qr_frame);
  if (type == GKYL_WV_LOW_ORDER_FLUX) {
    double w[18], sp[2];
    gkyl_mhd_frame_lax_full(mhd->gas_gamma, mhd_flux_ch(mhd), ql_frame, qr_frame, w, sp, amdq, apdq);
  } else {
    double waves_frame[9 * 9];
    for (int mw = 0; mw < eqn->num_waves; ++mw) {
      mhd_frame_units(mhd, &waves[9 * mw], &waves_frame[9 * mw]);
    }
    gkyl_mhd_frame_qfluct(
      mhd->rp_type, mhd->glm.divb, mhd->gas_gamma, mhd->glm.ch, ql_frame, qr_frame, waves_frame, s,
      amdq, apdq
    );
  }
  gkyl_mhd_frame_scale_field(mhd->sqrt_mu0, amdq, amdq);
  gkyl_mhd_frame_scale_field(mhd->sqrt_mu0, apdq, apdq);
}

GKYL_CU_DH static double
mhd_flux_jump(const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *flux_jump)
{
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  double ql_frame[9], qr_frame[9], fl[9], fr[9];
  mhd_frame_units(mhd, ql, ql_frame);
  mhd_frame_units(mhd, qr, qr_frame);
  gkyl_mhd_frame_flux(mhd->gas_gamma, mhd_flux_ch(mhd), ql_frame, fl);
  gkyl_mhd_frame_flux(mhd->gas_gamma, mhd_flux_ch(mhd), qr_frame, fr);
  for (int m = 0; m < 9; ++m) {
    flux_jump[m] = fr[m] - fl[m];
  }
  gkyl_mhd_frame_scale_field(mhd->sqrt_mu0, flux_jump, flux_jump);
  return fmax(
    gkyl_mhd_frame_max_abs_speed(mhd->gas_gamma, ql_frame),
    gkyl_mhd_frame_max_abs_speed(mhd->gas_gamma, qr_frame)
  );
}

GKYL_CU_DH static bool
mhd_check_inv(const struct gkyl_wv_eqn *eqn, const double *q)
{
  // The comparisons are written so that a NaN fails the check.
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  if (!(q[0] > 0.0)) {
    return false;
  }
  double q_frame[9];
  mhd_frame_units(mhd, q, q_frame);
  return gkyl_mhd_frame_pressure(mhd->gas_gamma, q_frame) > 0.0;
}

// Bound of the largest speed in any direction: |u| + sqrt(a^2 + |B|^2/(mu_0 rho)) (the fast speed
// is at most the magnetosonic speed), and c_h with GLM.
GKYL_CU_DH static double
mhd_max_speed(const struct gkyl_wv_eqn *eqn, const double *q_si)
{
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  double q[9];
  mhd_frame_units(mhd, q_si, q);
  double rho = q[0];
  double u2 = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / (rho * rho);
  double b2 = (q[5] * q[5] + q[6] * q[6] + q[7] * q[7]) / rho;
  double a2 = mhd->gas_gamma * gkyl_mhd_frame_pressure(mhd->gas_gamma, q) / rho;
  return fmax(sqrt(u2) + sqrt(a2 + b2), mhd_flux_ch(mhd));
}

GKYL_CU_DH static inline void
mhd_rot_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, qglobal, qlocal);
}

GKYL_CU_DH static inline void
mhd_rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  gkyl_mhd_frame_rot_to_global(tau1, tau2, norm, qlocal, qglobal);
}

// Riemann variables are the conserved variables (the characteristic decomposition depends on a
// direction: gkyl_mhd_frame_char_amp).
GKYL_CU_DH static inline void
mhd_cons_to_riem(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *qin, double *wout
)
{
  for (int i = 0; i < 9; ++i) {
    wout[i] = qin[i];
  }
}

GKYL_CU_DH static inline void
mhd_riem_to_cons(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *win, double *qout
)
{
  for (int i = 0; i < 9; ++i) {
    qout[i] = win[i];
  }
}

// Perfectly conducting reflecting wall, in the frame of the wall: the normal momentum and the
// normal field change sign (B_n = 0 and psi* = psi on the wall).
GKYL_CU_DH static void
mhd_wall(
  const struct gkyl_wv_eqn *eqn, double t, int nc, const double *skin, double *GKYL_RESTRICT ghost,
  void *ctx
)
{
  for (int i = 0; i < 9; ++i) {
    ghost[i] = skin[i];
  }
  ghost[1] = -skin[1];
  ghost[5] = -skin[5];
}

// Perfectly conducting no-slip wall: the momentum and the normal field change sign.
GKYL_CU_DH static void
mhd_no_slip(
  const struct gkyl_wv_eqn *eqn, double t, int nc, const double *skin, double *GKYL_RESTRICT ghost,
  void *ctx
)
{
  for (int i = 0; i < 9; ++i) {
    ghost[i] = skin[i];
  }
  ghost[1] = -skin[1];
  ghost[2] = -skin[2];
  ghost[3] = -skin[3];
  ghost[5] = -skin[5];
}

// Diagnostics: the state, then the kinetic, magnetic and internal energies (the energy of psi is
// the rest of E).
GKYL_CU_DH static inline void
mhd_cons_to_diag(const struct gkyl_wv_eqn *eqn, const double *qin, double *diag)
{
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  for (int i = 0; i < 9; ++i) {
    diag[i] = qin[i];
  }
  double q[9];
  mhd_frame_units(mhd, qin, q);
  double ke = 0.5 * (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / q[0];
  double me = 0.5 * (q[5] * q[5] + q[6] * q[6] + q[7] * q[7]);
  diag[9] = ke;
  diag[10] = me;
  diag[11] = q[4] - ke - me - 0.5 * q[8] * q[8];
}

GKYL_CU_DH static inline void
mhd_source(const struct gkyl_wv_eqn *eqn, const double *qin, double *sout)
{
  for (int i = 0; i < 9; ++i) {
    sout[i] = 0.0;
  }
}

/**
 * Set the function pointers of an MHD equation object (on the host, or on the device from a
 * kernel).
 *
 * @param mhd MHD equation object.
 */
GKYL_CU_DH static inline void
wv_mhd_set_funcs(struct wv_mhd *mhd)
{
  mhd->eqn.waves_func = mhd_waves;
  mhd->eqn.qfluct_func = mhd_qfluct;
  mhd->eqn.ffluct_func = 0; // q-waves only: the waves do not depend on the split type
  mhd->eqn.flux_jump = mhd_flux_jump;
  mhd->eqn.check_inv_func = mhd_check_inv;
  mhd->eqn.max_speed_func = mhd_max_speed;
  mhd->eqn.rotate_to_local_func = mhd_rot_to_local;
  mhd->eqn.rotate_to_global_func = mhd_rot_to_global;
  mhd->eqn.cons_to_riem = mhd_cons_to_riem;
  mhd->eqn.riem_to_cons = mhd_riem_to_cons;
  mhd->eqn.wall_bc_func = mhd_wall;
  mhd->eqn.no_slip_bc_func = mhd_no_slip;
  mhd->eqn.cons_to_diag = mhd_cons_to_diag;
  mhd->eqn.source_func = mhd_source;
  mhd->eqn.set_face_geom_func = 0;
  mhd->eqn.flux_func = 0;
  mhd->eqn.lax_limiter_func = 0;
}

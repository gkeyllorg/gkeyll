#pragma once

// Private header of wv_mhd: the equation object of ideal MHD (gkyl_wv_mhd.h) over the local-frame
// solvers of gkyl_mhd_frame.h, which take the state with its field and psi over sqrt(mu_0)
// (mhd_frame_units) and whose waves, fluctuations and fluxes return times sqrt(mu_0).

#include <float.h>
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
  // Length of the damping of psi, the smallest cell spacing of the solver (set by the solver;
  // DBL_MAX before, no damping): psi decays at the rate alpha ch / dx_damp.
  double dx_damp;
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
 * @param glm_alpha Damping of psi (0: the default).
 * @param glm_no_damping Whether psi is not damped.
 * @return The parameters.
 */
static inline struct wv_mhd_glm
wv_mhd_glm_init(
  enum gkyl_wv_mhd_div_constraint divb, double glm_ch, double glm_alpha, bool glm_no_damping
)
{
  double alpha = glm_alpha > 0.0 ? glm_alpha : GKYL_MHD_GLM_ALPHA_DEFAULT;
  return (struct wv_mhd_glm){
    .divb = divb,
    .ch = glm_ch,
    .alpha = glm_no_damping ? 0.0 : alpha,
    .dx_damp = DBL_MAX,
    .ch_adaptive = divb == GKYL_MHD_DIVB_GLM && glm_ch == 0.0,
  };
}

/**
 * Damping rate of psi (Mignone & Tzeferacos 2010, eq. 27): alpha c_h / dx_damp with GLM, 0
 * otherwise.
 *
 * @param glm Divergence scheme and GLM parameters.
 * @return The rate.
 */
GKYL_CU_DH static inline double
wv_mhd_glm_damp_rate(const struct wv_mhd_glm *glm)
{
  double ch = glm->divb == GKYL_MHD_DIVB_GLM ? glm->ch : 0.0;
  return glm->alpha * ch / glm->dx_damp;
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

/**
 * Waves of a Riemann solver (high order), or the two waves of the local Lax flux of the full
 * system (low order: gkyl_wave_prop takes two waves, and the others are not written), in the
 * units of the object. The largest MHD speed is returned (not the GLM speed, which enters the
 * time step through the wave speeds), so that the largest speed of a step can set c_h of the next.
 *
 * @param eqn MHD equation object.
 * @param frame_waves Wave function of the Riemann solver (a constant of each caller).
 * @param num_waves Its number of waves, with the two of the divergence scheme.
 * @param type Flux type.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the waves.
 * @param s On output, their speeds.
 * @return Largest MHD speed.
 */
GKYL_CU_DH static inline double
mhd_wave_solver(
  const struct gkyl_wv_eqn *eqn, gkyl_mhd_frame_waves_t frame_waves, int num_waves,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double *waves, double *s
)
{
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  double ql_frame[9], qr_frame[9], smax;
  mhd_frame_units(mhd, ql, ql_frame);
  mhd_frame_units(mhd, qr, qr_frame);
  if (type == GKYL_WV_LOW_ORDER_FLUX) {
    num_waves = 2;
    smax = gkyl_mhd_frame_lax_full(mhd->gas_gamma, mhd_flux_ch(mhd), ql_frame, qr_frame, waves, s);
  } else {
    frame_waves(mhd->glm.divb, mhd->gas_gamma, mhd->glm.ch, ql_frame, qr_frame, waves, s);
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

// Waves and speeds of the Riemann solvers of gkyl_mhd_frame.h. The first-order flux takes the Lax
// waves of the full system.

GKYL_CU_DH static double
mhd_wave_roe_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  return mhd_wave_solver(eqn, gkyl_mhd_frame_waves_roe, 9, type, ql, qr, waves, s);
}

GKYL_CU_DH static double
mhd_wave_hlld_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  return mhd_wave_solver(eqn, gkyl_mhd_frame_waves_hlld, 7, type, ql, qr, waves, s);
}

GKYL_CU_DH static double
mhd_wave_hll_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  return mhd_wave_solver(eqn, gkyl_mhd_frame_waves_hll, 4, type, ql, qr, waves, s);
}

GKYL_CU_DH static double
mhd_wave_lax_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  return mhd_wave_solver(eqn, gkyl_mhd_frame_waves_lax, 4, type, ql, qr, waves, s);
}

// Fluctuations from the waves and their speeds (those of every solver, and the two waves of the
// first-order flux).
GKYL_CU_DH static void
mhd_qfluct_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double phil, double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  int num_waves = type == GKYL_WV_LOW_ORDER_FLUX ? 2 : eqn->num_waves;
  gkyl_mhd_frame_qfluct_waves(num_waves, waves, s, amdq, apdq);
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

// Characteristic amplitudes of a vector at a state, both in the frame of a face (x along the
// normal): those of gkyl_mhd_frame_char_amp at the eigensystem of qstate, in the units of
// gkyl_mhd_frame.h.
GKYL_CU_DH static inline void
mhd_cons_to_riem(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *qin, double *wout
)
{
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  double qs[9], dq[9];
  mhd_frame_units(mhd, qstate, qs);
  mhd_frame_units(mhd, qin, dq);
  struct gkyl_mhd_frame_eig eig;
  gkyl_mhd_frame_eig_state(mhd->gas_gamma, qs, &eig);
  gkyl_mhd_frame_char_amp(mhd->glm.divb, &eig, dq, wout);
}

// Vector from its characteristic amplitudes at a state (inverse of mhd_cons_to_riem).
GKYL_CU_DH static inline void
mhd_riem_to_cons(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *win, double *qout
)
{
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  double qs[9];
  mhd_frame_units(mhd, qstate, qs);
  struct gkyl_mhd_frame_eig eig;
  gkyl_mhd_frame_eig_state(mhd->gas_gamma, qs, &eig);
  gkyl_mhd_frame_char_recomp(mhd->glm.divb, &eig, win, qout);
  gkyl_mhd_frame_scale_field(mhd->sqrt_mu0, qout, qout);
}

// Product of the Jacobian of the flux in the frame of a face with a vector. The Riemann variables
// are the characteristic fields of the flux at a fixed normal field: the wave of the normal field
// (at rest, moving with the gas in the eight-wave scheme, or one of the pair of the GLM
// correction) carries the change of B_n at fixed pressure without the change of the flux of the
// other variables it makes. The product is that of the characteristic fields plus that change:
// with dB_n the normal field of the vector, -dB_n [0, B_n, B_1, B_2, v B_1 + w B_2, 0, v, w, 0],
// and for the eight-wave scheme, whose wave moves with the gas, -dB_n [0, B, u.B, u, 0] (the
// source of Powell).
GKYL_CU_DH static inline void
mhd_flux_jac_vec(
  const struct gkyl_wv_eqn *eqn, const double *qlocal, const double *vlocal, double *out
)
{
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  double qs[9], vs[9], amp[9], speeds[9];
  mhd_frame_units(mhd, qlocal, qs);
  mhd_frame_units(mhd, vlocal, vs);
  struct gkyl_mhd_frame_eig eig;
  gkyl_mhd_frame_eig_state(mhd->gas_gamma, qs, &eig);
  gkyl_mhd_frame_char_amp(mhd->glm.divb, &eig, vs, amp);
  gkyl_mhd_frame_char_speeds(mhd->glm.divb, mhd->glm.ch, &eig, speeds);
  for (int p = 0; p < 9; ++p) {
    amp[p] *= speeds[p];
  }
  gkyl_mhd_frame_char_recomp(mhd->glm.divb, &eig, amp, out);

  double rho = qs[0], un = qs[1] / rho, u1 = qs[2] / rho, u2 = qs[3] / rho;
  double bn = qs[5], b1 = qs[6], b2 = qs[7], dbn = vs[5];
  double is_eight_waves = mhd->glm.divb == GKYL_MHD_DIVB_EIGHT_WAVES ? 1.0 : 0.0;
  out[1] -= dbn * bn;
  out[2] -= dbn * b1;
  out[3] -= dbn * b2;
  out[4] -= dbn * (u1 * b1 + u2 * b2 + is_eight_waves * un * bn);
  out[5] -= dbn * is_eight_waves * un;
  out[6] -= dbn * u1;
  out[7] -= dbn * u2;
  gkyl_mhd_frame_scale_field(mhd->sqrt_mu0, out, out);
}

// Speeds of the characteristic fields of a state in the frame of a face, in the order of the
// amplitudes of mhd_cons_to_riem.
GKYL_CU_DH static inline void
mhd_riem_speeds(const struct gkyl_wv_eqn *eqn, const double *qlocal, double *speeds)
{
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  double qs[9];
  mhd_frame_units(mhd, qlocal, qs);
  struct gkyl_mhd_frame_eig eig;
  gkyl_mhd_frame_eig_state(mhd->gas_gamma, qs, &eig);
  gkyl_mhd_frame_char_speeds(mhd->glm.divb, mhd->glm.ch, &eig, speeds);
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

// Source: the damping of psi of GLM (the mixed correction of Dedner et al. 2002), in the units of
// gkyl_mhd_frame.h, in which the energy holds psi^2/2 and loses what the damping removes.
GKYL_CU_DH static inline void
mhd_source(const struct gkyl_wv_eqn *eqn, const double *qin, double *sout)
{
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  for (int i = 0; i < 9; ++i) {
    sout[i] = 0.0;
  }
  double psi_rate;
  gkyl_mhd_frame_glm_source(
    wv_mhd_glm_damp_rate(&mhd->glm), mhd->rsqrt_mu0 * qin[8], &psi_rate, &sout[4]
  );
  sout[8] = mhd->sqrt_mu0 * psi_rate;
}

// Step of the source: psi decays by exp(-rate dt), and the energy loses what psi loses.
GKYL_CU_DH static inline void
mhd_source_step(const struct gkyl_wv_eqn *eqn, double dt, double *q)
{
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  double decay = exp(-wv_mhd_glm_damp_rate(&mhd->glm) * dt);
  double psi = mhd->rsqrt_mu0 * q[8];
  gkyl_mhd_frame_glm_damp(decay, &psi, &q[4]);
  q[8] = mhd->sqrt_mu0 * psi;
}

// Weights of the scalar product of two waves: 1 for the fluid components and 1/mu_0 for the field
// and psi, the product of the waves in the units of gkyl_mhd_frame.h.
GKYL_CU_DH static inline void
mhd_limiter_weights(const struct gkyl_wv_eqn *eqn, double *weights)
{
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  double rmu0 = mhd->rsqrt_mu0 * mhd->rsqrt_mu0;
  for (int i = 0; i < 5; ++i) {
    weights[i] = 1.0;
  }
  for (int i = 5; i < 9; ++i) {
    weights[i] = rmu0;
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
  switch (mhd->rp_type) {
    case WV_MHD_RP_ROE:
      mhd->eqn.waves_func = mhd_wave_roe_l;
      break;

    case WV_MHD_RP_HLLD:
      mhd->eqn.waves_func = mhd_wave_hlld_l;
      break;

    case WV_MHD_RP_HLL:
      mhd->eqn.waves_func = mhd_wave_hll_l;
      break;

    case WV_MHD_RP_LAX:
      mhd->eqn.waves_func = mhd_wave_lax_l;
      break;
  }
  mhd->eqn.qfluct_func = mhd_qfluct_l;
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
  mhd->eqn.source_step_func = mhd_source_step;
  mhd->eqn.set_face_geom_func = 0;
  mhd->eqn.flux_func = 0;
  mhd->eqn.joint_limiter_func = 0;
  mhd->eqn.limiter_weights_func = mhd_limiter_weights;
  mhd->eqn.char_speeds_func = mhd_riem_speeds;
  mhd->eqn.flux_jac_vec_func = mhd_flux_jac_vec;
  mhd->eqn.has_char_waves = mhd->rp_type == WV_MHD_RP_ROE;
}

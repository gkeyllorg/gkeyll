#pragma once

// Private header of wv_sr_mhd: the equation object of special relativistic ideal MHD
// (gkyl_wv_sr_mhd.h) over the local-frame solvers of gkyl_sr_mhd_frame.h.

#include <math.h>

#include <gkyl_sr_mhd_frame.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_mhd_priv.h>
#include <gkyl_wv_sr_mhd.h>

struct wv_sr_mhd {
  struct gkyl_wv_eqn eqn; // Base object.
  struct wv_mhd_glm glm; // Divergence scheme (at the place of struct wv_mhd_base).
  // Equation of state, with its tables where this object lives (host or device).
  struct sr_euler_eos eos;
  enum gkyl_wv_sr_mhd_rp rp_type; // Riemann solver.
  struct sr_euler_eos eos_dev; // Equation of state of the device copy (eos itself on the host).
  double *synge_tables_dev; // Device memory of the Synge tables of the device copy (or NULL).
};

/**
 * Free the SR MHD equation object (and, of one on the device, its device copy and tables).
 *
 * @param ref Reference counter of the equation object.
 */
void gkyl_wv_sr_mhd_free(const struct gkyl_ref_count *ref);

/**
 * Speed of the GLM correction in the fluxes (0 without GLM).
 *
 * @param sr SR MHD equation object.
 * @return c_h or 0.
 */
GKYL_CU_DH static inline double
sr_mhd_flux_ch(const struct wv_sr_mhd *sr)
{
  return sr->glm.divb == GKYL_MHD_DIVB_GLM ? sr->glm.ch : 0.0;
}

/**
 * Waves and speeds of a Riemann solver (high order), or of the local Lax flux of the full system
 * (low order: gkyl_wave_prop takes two waves, and the others are not written). Every wave obeys
 * the jump conditions with its speed (gkyl_sr_mhd_frame_waves_t).
 *
 * @param eqn SR MHD equation object.
 * @param frame_waves Wave function of the Riemann solver (a constant of each caller).
 * @param type Flux type.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the waves.
 * @param s On output, their speeds.
 * @return Largest MHD speed (not c_h, which enters the time step through the wave speeds).
 */
GKYL_CU_DH static inline double
sr_mhd_wave_solver(
  const struct gkyl_wv_eqn *eqn, gkyl_sr_mhd_frame_waves_t frame_waves, enum gkyl_wv_flux_type type,
  const double *ql, const double *qr, double *waves, double *s
)
{
  const struct wv_sr_mhd *sr = container_of(eqn, struct wv_sr_mhd, eqn);
  if (type == GKYL_WV_LOW_ORDER_FLUX) {
    struct gkyl_sr_mhd_face face = gkyl_sr_mhd_frame_face_flat();
    return gkyl_sr_mhd_frame_lax_full(sr->glm.divb, &sr->eos, sr->glm.ch, &face, ql, qr, waves, s);
  }
  return frame_waves(sr->glm.divb, &sr->eos, sr->glm.ch, ql, qr, waves, s);
}

// Waves and speeds of the Riemann solvers of gkyl_sr_mhd_frame.h. The first-order flux takes the
// Lax waves of the full system.

GKYL_CU_DH static double
sr_mhd_wave_hlld_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  return sr_mhd_wave_solver(eqn, gkyl_sr_mhd_frame_waves_hlld, type, ql, qr, waves, s);
}

GKYL_CU_DH static double
sr_mhd_wave_hll_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  return sr_mhd_wave_solver(eqn, gkyl_sr_mhd_frame_waves_hll, type, ql, qr, waves, s);
}

GKYL_CU_DH static double
sr_mhd_wave_lax_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  return sr_mhd_wave_solver(eqn, gkyl_sr_mhd_frame_waves_lax, type, ql, qr, waves, s);
}

// Fluctuations from the waves and their speeds (those of every solver, and the two waves of the
// first-order flux).
GKYL_CU_DH static void
sr_mhd_qfluct_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double phil, double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  int num_waves = type == GKYL_WV_LOW_ORDER_FLUX ? 2 : eqn->num_waves;
  gkyl_sr_mhd_frame_qfluct_speeds(num_waves, waves, s, amdq, apdq);
}

GKYL_CU_DH static double
sr_mhd_flux_jump(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *flux_jump
)
{
  const struct wv_sr_mhd *sr = container_of(eqn, struct wv_sr_mhd, eqn);
  struct gkyl_sr_mhd_prim pl, pr;
  gkyl_sr_mhd_frame_prim(&sr->eos, ql, &pl);
  gkyl_sr_mhd_frame_prim(&sr->eos, qr, &pr);
  double fl[9], fr[9];
  gkyl_sr_mhd_frame_flux(sr_mhd_flux_ch(sr), ql, &pl, fl);
  gkyl_sr_mhd_frame_flux(sr_mhd_flux_ch(sr), qr, &pr, fr);
  for (int m = 0; m < 9; ++m) {
    flux_jump[m] = fr[m] - fl[m];
  }
  return fmax(gkyl_sr_mhd_frame_speed_bound(&pl), gkyl_sr_mhd_frame_speed_bound(&pr));
}

// Admissible: D > 0 and a recovery without correction (a NaN fails).
GKYL_CU_DH static bool
sr_mhd_check_inv(const struct gkyl_wv_eqn *eqn, const double *q)
{
  const struct wv_sr_mhd *sr = container_of(eqn, struct wv_sr_mhd, eqn);
  if (!(q[0] > 0.0)) {
    return false;
  }
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(&sr->eos, q, &p);
  return !p.corrected;
}

// Bound of the largest speed in any direction (gkyl_sr_mhd_frame_speed_bound), and c_h with GLM.
GKYL_CU_DH static double
sr_mhd_max_speed(const struct gkyl_wv_eqn *eqn, const double *q)
{
  const struct wv_sr_mhd *sr = container_of(eqn, struct wv_sr_mhd, eqn);
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(&sr->eos, q, &p);
  return fmax(gkyl_sr_mhd_frame_speed_bound(&p), sr_mhd_flux_ch(sr));
}

GKYL_CU_DH static inline void
sr_mhd_rot_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, qglobal, qlocal);
}

GKYL_CU_DH static inline void
sr_mhd_rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  gkyl_mhd_frame_rot_to_global(tau1, tau2, norm, qlocal, qglobal);
}

// Characteristic amplitudes of a vector at a state, both in the frame of a face (x along the
// normal): those of gkyl_sr_mhd_frame_char_amp at the eigensystem of the primitive variables of
// qstate.
GKYL_CU_DH static inline void
sr_mhd_cons_to_riem(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *qin, double *wout
)
{
  const struct wv_sr_mhd *sr = container_of(eqn, struct wv_sr_mhd, eqn);
  struct gkyl_sr_mhd_prim pc;
  gkyl_sr_mhd_frame_prim(&sr->eos, qstate, &pc);
  struct gkyl_sr_mhd_frame_eig eig;
  gkyl_sr_mhd_frame_eig_init(&sr->eos, &pc, &qstate[5], &eig);
  gkyl_sr_mhd_frame_char_amp(sr->glm.divb, &eig, qin, wout);
}

// Vector from its characteristic amplitudes at a state (inverse of sr_mhd_cons_to_riem).
GKYL_CU_DH static inline void
sr_mhd_riem_to_cons(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *win, double *qout
)
{
  const struct wv_sr_mhd *sr = container_of(eqn, struct wv_sr_mhd, eqn);
  struct gkyl_sr_mhd_prim pc;
  gkyl_sr_mhd_frame_prim(&sr->eos, qstate, &pc);
  struct gkyl_sr_mhd_frame_eig eig;
  gkyl_sr_mhd_frame_eig_init(&sr->eos, &pc, &qstate[5], &eig);
  gkyl_sr_mhd_frame_char_recomp(sr->glm.divb, &eig, win, qout);
}

// Product of the Jacobian of the flux in the frame of a face with a vector. The Riemann variables
// are the characteristic fields of the flux at a fixed normal field: the waves of the normal field
// carry the change of the state with B_n at fixed primitive variables, d(D, S, tau)/dB_n, at rest
// or (GLM) at -+c_h with the potential, without the change of the flux of the other variables it
// makes. The product is that of the characteristic fields plus dB_n dF/dB_n at fixed primitive
// variables (without the row of the potential) and, with GLM, -c_h dpsi d(D, S, tau)/dB_n. With
// b^mu of the state, b^0 = W v.B and b_i = B_i/W + b^0 v_i, the total pressure p + b^2/2 changes
// by B_n/W^2 + (v.B) v_n.
GKYL_CU_DH static inline void
sr_mhd_flux_jac_vec(
  const struct gkyl_wv_eqn *eqn, const double *qlocal, const double *vlocal, double *out
)
{
  const struct wv_sr_mhd *sr = container_of(eqn, struct wv_sr_mhd, eqn);
  struct gkyl_sr_mhd_prim pc;
  gkyl_sr_mhd_frame_prim(&sr->eos, qlocal, &pc);
  struct gkyl_sr_mhd_frame_eig eig;
  gkyl_sr_mhd_frame_eig_init(&sr->eos, &pc, &qlocal[5], &eig);
  double amp[9], speeds[9];
  gkyl_sr_mhd_frame_char_amp(sr->glm.divb, &eig, vlocal, amp);
  gkyl_sr_mhd_frame_char_speeds(sr->glm.divb, sr->glm.ch, &eig, speeds);
  for (int p = 0; p < 9; ++p) {
    amp[p] *= speeds[p];
  }
  gkyl_sr_mhd_frame_char_recomp(sr->glm.divb, &eig, amp, out);

  double winv = 1.0 / pc.w, vn = pc.v[0], vel_mag = pc.b0 * winv, bn_w = qlocal[5] * winv;
  double db0 = pc.w * vn;
  double dbvec[3] = {winv + db0 * pc.v[0], db0 * pc.v[1], db0 * pc.v[2]};
  double dptot = qlocal[5] * winv * winv + vel_mag * vn;
  double dbn = vlocal[5], dpsi_ch = sr_mhd_flux_ch(sr) * vlocal[8];
  out[0] += dbn * eig.dbn[0] * vn - dpsi_ch * eig.dbn[0];
  out[1] +=
    dbn * (eig.dbn[1] * vn + dptot - dbvec[0] * bn_w - pc.b[0] * winv) - dpsi_ch * eig.dbn[1];
  out[2] += dbn * (eig.dbn[2] * vn - dbvec[1] * bn_w - pc.b[1] * winv) - dpsi_ch * eig.dbn[2];
  out[3] += dbn * (eig.dbn[3] * vn - dbvec[2] * bn_w - pc.b[2] * winv) - dpsi_ch * eig.dbn[3];
  out[4] += dbn * ((eig.dbn[4] + dptot) * vn - db0 * bn_w - pc.b0 * winv) - dpsi_ch * eig.dbn[4];
  out[6] -= dbn * pc.v[1];
  out[7] -= dbn * pc.v[2];
}

// Speeds of the characteristic fields of a state in the frame of a face, in the order of the
// amplitudes of sr_mhd_cons_to_riem.
GKYL_CU_DH static inline void
sr_mhd_riem_speeds(const struct gkyl_wv_eqn *eqn, const double *qlocal, double *speeds)
{
  const struct wv_sr_mhd *sr = container_of(eqn, struct wv_sr_mhd, eqn);
  struct gkyl_sr_mhd_prim pc;
  gkyl_sr_mhd_frame_prim(&sr->eos, qlocal, &pc);
  struct gkyl_sr_mhd_frame_eig eig;
  gkyl_sr_mhd_frame_eig_init(&sr->eos, &pc, &qlocal[5], &eig);
  gkyl_sr_mhd_frame_char_speeds(sr->glm.divb, sr->glm.ch, &eig, speeds);
}

// Perfectly conducting reflecting wall, in the frame of the wall: the normal momentum and the
// normal field change sign.
GKYL_CU_DH static void
sr_mhd_wall(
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
sr_mhd_no_slip(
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

// Diagnostics: the state, then the magnetic energy density of the lab frame, |B|^2/2.
GKYL_CU_DH static inline void
sr_mhd_cons_to_diag(const struct gkyl_wv_eqn *eqn, const double *qin, double *diag)
{
  for (int i = 0; i < 9; ++i) {
    diag[i] = qin[i];
  }
  diag[9] = 0.5 * (qin[5] * qin[5] + qin[6] * qin[6] + qin[7] * qin[7]);
}

// Source: the damping of psi of GLM (the mixed correction of Dedner et al. 2002); tau does not
// hold the energy of psi. Also that of GR MHD, for the densitized potential sqrt(gamma) psi.
GKYL_CU_DH static inline void
sr_mhd_source(const struct gkyl_wv_eqn *eqn, const double *qin, double *sout)
{
  const struct wv_mhd_base *mhd = container_of(eqn, struct wv_mhd_base, eqn);
  for (int i = 0; i < 9; ++i) {
    sout[i] = 0.0;
  }
  sout[8] = gkyl_sr_mhd_frame_glm_source(wv_mhd_glm_damp_rate(&mhd->glm), qin[8]);
}

// Step of the source: psi decays by exp(-rate dt).
GKYL_CU_DH static inline void
sr_mhd_source_step(const struct gkyl_wv_eqn *eqn, double dt, double *q)
{
  const struct wv_mhd_base *mhd = container_of(eqn, struct wv_mhd_base, eqn);
  gkyl_sr_mhd_frame_glm_damp(exp(-wv_mhd_glm_damp_rate(&mhd->glm) * dt), &q[8]);
}

/**
 * Set the function pointers of an SR MHD equation object (on the host, or on the device from a
 * kernel).
 *
 * @param sr SR MHD equation object.
 */
GKYL_CU_DH static inline void
wv_sr_mhd_set_funcs(struct wv_sr_mhd *sr)
{
  switch (sr->rp_type) {
    case WV_SR_MHD_RP_HLLD:
      sr->eqn.waves_func = sr_mhd_wave_hlld_l;
      break;

    case WV_SR_MHD_RP_HLL:
      sr->eqn.waves_func = sr_mhd_wave_hll_l;
      break;

    case WV_SR_MHD_RP_LAX:
      sr->eqn.waves_func = sr_mhd_wave_lax_l;
      break;
  }
  sr->eqn.qfluct_func = sr_mhd_qfluct_l;
  sr->eqn.ffluct_func = 0; // q-waves only
  sr->eqn.flux_jump = sr_mhd_flux_jump;
  sr->eqn.check_inv_func = sr_mhd_check_inv;
  sr->eqn.max_speed_func = sr_mhd_max_speed;
  sr->eqn.rotate_to_local_func = sr_mhd_rot_to_local;
  sr->eqn.rotate_to_global_func = sr_mhd_rot_to_global;
  sr->eqn.cons_to_riem = sr_mhd_cons_to_riem;
  sr->eqn.riem_to_cons = sr_mhd_riem_to_cons;
  sr->eqn.wall_bc_func = sr_mhd_wall;
  sr->eqn.no_slip_bc_func = sr_mhd_no_slip;
  sr->eqn.cons_to_diag = sr_mhd_cons_to_diag;
  sr->eqn.source_func = sr_mhd_source;
  sr->eqn.source_step_func = sr_mhd_source_step;
  sr->eqn.set_face_geom_func = 0;
  sr->eqn.flux_func = 0;
  sr->eqn.joint_limiter_func = 0;
  sr->eqn.limiter_weights_func = 0;
  sr->eqn.char_speeds_func = sr_mhd_riem_speeds;
  sr->eqn.flux_jac_vec_func = sr_mhd_flux_jac_vec;
  sr->eqn.has_char_waves = false;
}

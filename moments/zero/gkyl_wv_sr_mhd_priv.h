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

// Type of the Riemann solvers of gkyl_sr_mhd_frame.h, one function per solver.
typedef double (*sr_mhd_frame_riemann_t)(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch,
  const struct gkyl_sr_mhd_face *face, const double *ql, const double *qr, double *waves, double *s,
  double *amdq, double *apdq
);

/**
 * Waves, speeds and fluctuations of a Riemann solver (high order), or of the local Lax flux of the
 * full system (low order: gkyl_wave_prop takes two waves, and the others are not written), on a
 * face with lenr = 1 and no shift (Cartesian grids). The fluctuations are not those of the waves
 * (the Roe fluctuations and those of the divergence waves), so the wave functions and the
 * fluctuation functions of the object both solve the Riemann problem.
 *
 * @param eqn SR MHD equation object.
 * @param frame_riemann Riemann solver (a constant of each caller).
 * @param type Flux type.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the waves.
 * @param s On output, their speeds.
 * @param amdq On output, the left-going fluctuation.
 * @param apdq On output, the right-going fluctuation.
 * @return Largest MHD speed (not c_h, which enters the time step through the wave speeds).
 */
GKYL_CU_DH static inline double
sr_mhd_riemann_solver(
  const struct gkyl_wv_eqn *eqn, sr_mhd_frame_riemann_t frame_riemann, enum gkyl_wv_flux_type type,
  const double *ql, const double *qr, double *waves, double *s, double *amdq, double *apdq
)
{
  const struct wv_sr_mhd *sr = container_of(eqn, struct wv_sr_mhd, eqn);
  struct gkyl_sr_mhd_face face = gkyl_sr_mhd_frame_face_flat();
  if (type == GKYL_WV_LOW_ORDER_FLUX) {
    return gkyl_sr_mhd_frame_lax_full(
      sr->glm.divb, &sr->eos, sr->glm.ch, &face, ql, qr, waves, s, amdq, apdq
    );
  }
  return frame_riemann(sr->glm.divb, &sr->eos, sr->glm.ch, &face, ql, qr, waves, s, amdq, apdq);
}

// Waves, speeds and fluctuations of the Riemann solvers of gkyl_sr_mhd_frame.h. The first-order
// flux takes the Lax waves of the full system.

GKYL_CU_DH static double
sr_mhd_wave_roe_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  double amdq[9], apdq[9];
  return sr_mhd_riemann_solver(
    eqn, gkyl_sr_mhd_frame_riemann_roe, type, ql, qr, waves, s, amdq, apdq
  );
}

GKYL_CU_DH static void
sr_mhd_qfluct_roe_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double phil, double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  double w[9 * 9], sp[9];
  sr_mhd_riemann_solver(eqn, gkyl_sr_mhd_frame_riemann_roe, type, ql, qr, w, sp, amdq, apdq);
}

GKYL_CU_DH static double
sr_mhd_wave_hlld_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  double amdq[9], apdq[9];
  return sr_mhd_riemann_solver(
    eqn, gkyl_sr_mhd_frame_riemann_hlld, type, ql, qr, waves, s, amdq, apdq
  );
}

GKYL_CU_DH static void
sr_mhd_qfluct_hlld_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double phil, double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  double w[9 * 9], sp[9];
  sr_mhd_riemann_solver(eqn, gkyl_sr_mhd_frame_riemann_hlld, type, ql, qr, w, sp, amdq, apdq);
}

GKYL_CU_DH static double
sr_mhd_wave_hll_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  double amdq[9], apdq[9];
  return sr_mhd_riemann_solver(
    eqn, gkyl_sr_mhd_frame_riemann_hll, type, ql, qr, waves, s, amdq, apdq
  );
}

GKYL_CU_DH static void
sr_mhd_qfluct_hll_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double phil, double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  double w[9 * 9], sp[9];
  sr_mhd_riemann_solver(eqn, gkyl_sr_mhd_frame_riemann_hll, type, ql, qr, w, sp, amdq, apdq);
}

GKYL_CU_DH static double
sr_mhd_wave_lax_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, double phil, double phir, double *waves, double *s
)
{
  double amdq[9], apdq[9];
  return sr_mhd_riemann_solver(
    eqn, gkyl_sr_mhd_frame_riemann_lax, type, ql, qr, waves, s, amdq, apdq
  );
}

GKYL_CU_DH static void
sr_mhd_qfluct_lax_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  double phil, double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  double w[9 * 9], sp[9];
  sr_mhd_riemann_solver(eqn, gkyl_sr_mhd_frame_riemann_lax, type, ql, qr, w, sp, amdq, apdq);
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

// Riemann variables are the conserved variables (the characteristic decomposition depends on a
// direction: gkyl_sr_mhd_frame_char_amp).
GKYL_CU_DH static inline void
sr_mhd_cons_to_riem(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *qin, double *wout
)
{
  for (int i = 0; i < 9; ++i) {
    wout[i] = qin[i];
  }
}

GKYL_CU_DH static inline void
sr_mhd_riem_to_cons(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *win, double *qout
)
{
  for (int i = 0; i < 9; ++i) {
    qout[i] = win[i];
  }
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

GKYL_CU_DH static inline void
sr_mhd_source(const struct gkyl_wv_eqn *eqn, const double *qin, double *sout)
{
  for (int i = 0; i < 9; ++i) {
    sout[i] = 0.0;
  }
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
    case WV_SR_MHD_RP_ROE:
      sr->eqn.waves_func = sr_mhd_wave_roe_l;
      sr->eqn.qfluct_func = sr_mhd_qfluct_roe_l;
      break;

    case WV_SR_MHD_RP_HLLD:
      sr->eqn.waves_func = sr_mhd_wave_hlld_l;
      sr->eqn.qfluct_func = sr_mhd_qfluct_hlld_l;
      break;

    case WV_SR_MHD_RP_HLL:
      sr->eqn.waves_func = sr_mhd_wave_hll_l;
      sr->eqn.qfluct_func = sr_mhd_qfluct_hll_l;
      break;

    case WV_SR_MHD_RP_LAX:
      sr->eqn.waves_func = sr_mhd_wave_lax_l;
      sr->eqn.qfluct_func = sr_mhd_qfluct_lax_l;
      break;
  }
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
  sr->eqn.set_face_geom_func = 0;
  sr->eqn.flux_func = 0;
  sr->eqn.lax_limiter_func = 0;
}

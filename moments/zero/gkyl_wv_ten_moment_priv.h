#pragma once

// Private header, not for direct use in user code. The physics of the system (fluxes, rotations,
// Riemann solvers) is that of gkyl_ten_moment_frame.h.

#include <float.h>
#include <math.h>
#include <gkyl_array.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_embed_geo.h>
#include <gkyl_eqn_type.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_ten_moment_frame.h>

#include <gkyl_kann_net.h>
#include <gkyl_knutils.h>

struct wv_ten_moment {
  struct gkyl_wv_eqn eqn; // Base object.
  double k0; // Closure parameter.
  enum gkyl_wv_ten_moment_rp rp_type; // Riemann solver.
  bool use_grad_closure; // Should we use gradient-based closure?
  bool use_nn_closure; // Should we use neural network-based closure?
  int poly_order; // Polynomial order of learned DG coefficients.
  struct gkyl_kann_net *ann; // Neural network architecture.
};

/**
 * Free Ten moment eqn object.
 *
 * @param ref Reference counter for Ten moment eqn
 */
void gkyl_ten_moment_free(const struct gkyl_ref_count *ref);

// Characteristic amplitudes of a vector at a state, both in the frame of a face (x along the
// normal): those of gkyl_ten_moment_frame_char_amp at the eigensystem of qstate.
GKYL_CU_DH static inline void
cons_to_riem(const struct gkyl_wv_eqn *eqn, const double *qstate, const double *qin, double *wout)
{
  struct gkyl_ten_moment_frame_eig eig;
  gkyl_ten_moment_frame_eig_state(qstate, &eig);
  gkyl_ten_moment_frame_char_amp(&eig, qin, wout);
}

// Vector from its characteristic amplitudes at a state (inverse of cons_to_riem).
GKYL_CU_DH static inline void
riem_to_cons(const struct gkyl_wv_eqn *eqn, const double *qstate, const double *win, double *qout)
{
  struct gkyl_ten_moment_frame_eig eig;
  gkyl_ten_moment_frame_eig_state(qstate, &eig);
  gkyl_ten_moment_frame_char_recomp(&eig, win, qout);
}

// Speeds of the characteristic fields of a state in the frame of a face, in the order of the
// amplitudes of cons_to_riem.
GKYL_CU_DH static inline void
riem_speeds(const struct gkyl_wv_eqn *eqn, const double *qlocal, double *speeds)
{
  struct gkyl_ten_moment_frame_eig eig;
  gkyl_ten_moment_frame_eig_state(qlocal, &eig);
  gkyl_ten_moment_frame_char_speeds(&eig, speeds);
}

// Parts of a vector in the characteristic fields of a state and the speeds of the fields
// (wv_char_parts_t).
GKYL_CU_DH static inline void
ten_moment_char_parts(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qstate, const double *vlocal, double *parts, double *speeds
)
{
  enum { meqn = 10 };
  double amp[meqn], unit[meqn];
  cons_to_riem(eqn, qstate, vlocal, amp);
  for (int p = 0; p < meqn; ++p) {
    for (int m = 0; m < meqn; ++m) {
      unit[m] = 0.0;
    }
    unit[p] = amp[p];
    riem_to_cons(eqn, qstate, unit, &parts[p * meqn]);
  }
  riem_speeds(eqn, qstate, speeds);
}

// Jump of the flux in the frame of a face between two states (wv_flux_jump_t). Returns the
// largest absolute speed of the two states.
GKYL_CU_DH static inline double
ten_moment_flux_jump(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *ql,
  const double *qr, double *flux_jump
)
{
  double fl[10], fr[10];
  gkyl_ten_moment_frame_flux(ql, fl);
  gkyl_ten_moment_frame_flux(qr, fr);
  for (int i = 0; i < 10; ++i) {
    flux_jump[i] = fr[i] - fl[i];
  }
  return fmax(gkyl_ten_moment_frame_max_abs_speed(ql), gkyl_ten_moment_frame_max_abs_speed(qr));
}

// Flux of a state through a face of the grid (wv_flux_t): the flux in the frame of the face times
// the area of the face per unit area in the computational coordinates.
GKYL_CU_DH static inline void
ten_moment_face_flux(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qlocal, double *flux
)
{
  gkyl_ten_moment_frame_flux(qlocal, flux);
  for (int i = 0; i < 10; ++i) {
    flux[i] *= geom->lenr[dir];
  }
}

/**
 * Computes the primitive variables given the conserved variables.
 * 
 * @param q Conserved variables
 * @param out Primitive variables
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_primitive(const double q[10], double out[10])
{
  gkyl_ten_moment_frame_prim(q, out);
}

/**
 * Computes the diagonal components of the pressure tensor
 * 
 * @param q Conserved variables
 * @param out [Pxx, Pyy, Pzz]
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_diag_pressure(const double q[10], double out[3])
{
  out[0] = q[4] - (q[1] * q[1]) / q[0]; // pxx
  out[1] = q[7] - (q[2] * q[2]) / q[0]; // pyy
  out[2] = q[9] - (q[3] * q[3]) / q[0]; // pzz
}

/**
 * Compute maximum absolute speed.
 * 
 * @param dir Direction 
 * @param q Conserved variables
 * @return Maximum absolute speed for given q
 */
GKYL_CU_DH static inline double
gkyl_ten_moment_max_abs_speed(const double q[10])
{
  return gkyl_ten_moment_frame_max_abs_speed(q);
}

/**
 * Compute flux in direction 'dir'.
 * 
 * @param dir Direction to compute flux
 * @param Conserved variables
 * @param flux On output, the flux in direction 'dir'
 */
GKYL_CU_DH static inline void
gkyl_ten_moment_flux(const double q[10], double flux[10])
{
  gkyl_ten_moment_frame_flux(q, flux);
}

// Ten moment perfectly reflecting wall
GKYL_CU_DH static void
ten_moment_wall(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, double t, int nc,
  const double *skin, double *GKYL_RESTRICT ghost, void *ctx
)
{
  // copy density and Pxx, Pyy, and Pzz
  ghost[0] = skin[0];
  ghost[4] = skin[4];
  ghost[7] = skin[7];
  ghost[9] = skin[9];

  // zero-normal for momentum
  ghost[1] = -skin[1];
  ghost[2] = skin[2];
  ghost[3] = skin[3];

  // zero-tangent for off-diagonal components of pressure tensor
  ghost[8] = skin[8];
  ghost[6] = -skin[6];
  ghost[5] = -skin[5];
}

GKYL_CU_DH static inline void
rot_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  gkyl_ten_moment_frame_rot_to_local(tau1, tau2, norm, qglobal, qlocal);
}

GKYL_CU_DH static inline void
rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  gkyl_ten_moment_frame_rot_to_global(tau1, tau2, norm, qlocal, qglobal);
}

// Waves and speeds using Roe averaging
GKYL_CU_DH static double
wave_roe(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *delta, const double *ql, const double *qr, double *waves, double *s
)
{
  return gkyl_ten_moment_frame_roe_waves(delta, ql, qr, waves, s);
}

GKYL_CU_DH static void
qfluct_roe(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *ql,
  const double *qr, const double *waves, const double *s, double *amdq, double *apdq
)
{
  gkyl_ten_moment_frame_qfluct(GKYL_TEN_MOMENT_FRAME_NUM_ROE_WAVES, waves, s, amdq, apdq);
}

GKYL_CU_DH static void
wave_embed_absorb(const double *q, double *qphi, double *delta, void *ctx)
{
  qphi[0] = DBL_EPSILON; // vacuum at rest, whose flux is zero
  qphi[1] = 0.0;
  qphi[2] = 0.0;
  qphi[3] = 0.0;
  qphi[4] = 0.0;
  qphi[5] = 0.0;
  qphi[6] = 0.0;
  qphi[7] = 0.0;
  qphi[8] = 0.0;
  qphi[9] = 0.0;
}

GKYL_CU_DH static void
wave_embed_reflect(const double *q, double *qphi, double *delta, void *ctx)
{
  qphi[0] = q[0];
  qphi[1] = -q[1];
  qphi[2] = q[2];
  qphi[3] = q[3];
  qphi[4] = q[4];
  qphi[5] = -q[5];
  qphi[6] = -q[6];
  qphi[7] = q[7];
  qphi[8] = q[8];
  qphi[9] = q[9];
}

GKYL_CU_DH static double
wave_embedded(
  const struct gkyl_wv_eqn *eqn, const double *delta, const double *ql, const double *qr,
  const double phil, const double phir, double *waves, double *s
)
{
  double deltaphi[10] = {0.0};
  double qphi[10] = {0.0};

  double amax = 0.0;

  double fl[10], fr[10] = {0.0};
  if ((phil < 0.0) && (phir > 0.0)) {
    double sr = gkyl_ten_moment_max_abs_speed(qr);
    amax = sr;

    eqn->embed_geo->embed_func(qr, qphi, deltaphi, eqn->embed_geo->ctx);

    gkyl_ten_moment_flux(qphi, fl);
    gkyl_ten_moment_flux(qr, fr);

    double *w0 = &waves[0], *w1 = &waves[10];
    for (int i = 0; i < 10; ++i) {
      w0[i] = 0.5 * ((qr[i] - qphi[i]) - (fr[i] - fl[i]) / amax);
      w1[i] = 0.5 * ((qr[i] - qphi[i]) + (fr[i] - fl[i]) / amax);
    }
  }

  if ((phir < 0.0) && (phil > 0.0)) {
    double sl = gkyl_ten_moment_max_abs_speed(ql);
    amax = sl;

    eqn->embed_geo->embed_func(ql, qphi, deltaphi, eqn->embed_geo->ctx);

    gkyl_ten_moment_flux(ql, fl);
    gkyl_ten_moment_flux(qphi, fr);

    double *w0 = &waves[0], *w1 = &waves[10];
    for (int i = 0; i < 10; ++i) {
      w0[i] = 0.5 * ((qphi[i] - ql[i]) - (fr[i] - fl[i]) / amax);
      w1[i] = 0.5 * ((qphi[i] - ql[i]) + (fr[i] - fl[i]) / amax);
    }
  }

  s[0] = -amax;
  s[1] = amax;

  return s[1];
}

// Waves and speeds using Lax fluxes
GKYL_CU_DH static double
wave_lax(
  const struct gkyl_wv_eqn *eqn, const double *delta, const double *ql, const double *qr,
  double *waves, double *s
)
{
  return gkyl_ten_moment_frame_lax_waves(ql, qr, waves, s);
}

GKYL_CU_DH static void
qfluct_lax(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, const double *waves,
  const double *s, double *amdq, double *apdq
)
{
  gkyl_ten_moment_frame_qfluct(2, waves, s, amdq, apdq);
}

GKYL_CU_DH static double
wave(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr,
  const double phil, const double phir, double *waves, double *s
)
{
  // clear waves and wave speeds
  const struct wv_ten_moment *ten_moment = container_of(eqn, struct wv_ten_moment, eqn);
  bool is_roe = type == GKYL_WV_HIGH_ORDER_FLUX && ten_moment->rp_type == WV_TEN_MOMENT_RP_ROE;
  int mwaves = is_roe ? eqn->num_waves : 2;
  int meqn = eqn->num_equations;
  for (int i = 0; i < mwaves; ++i) {
    double *w = &waves[i * meqn];
    for (int j = 0; j < meqn; ++j) {
      w[j] = 0.0;
    }
    s[i] = 0.0;
  }
  if ((phil < 0.0) || (phir < 0.0)) {
    return wave_embedded(eqn, delta, ql, qr, phil, phir, waves, s);
  } else {
    if (is_roe) {
      return wave_roe(eqn, geom, dir, delta, ql, qr, waves, s);
    } else {
      return wave_lax(eqn, delta, ql, qr, waves, s);
    }
  }

  return 0.0; // can't happen
}

GKYL_CU_DH static void
qfluct(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, const double phil,
  const double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  const struct wv_ten_moment *ten_moment = container_of(eqn, struct wv_ten_moment, eqn);
  bool is_roe = type == GKYL_WV_HIGH_ORDER_FLUX && ten_moment->rp_type == WV_TEN_MOMENT_RP_ROE;
  if (is_roe && (phil > 0.0) && (phir > 0.0)) {
    return qfluct_roe(eqn, geom, dir, ql, qr, waves, s, amdq, apdq);
  } else {
    return qfluct_lax(eqn, ql, qr, waves, s, amdq, apdq);
  }
}

GKYL_CU_DH static bool
check_inv(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  // The comparisons are written so that a NaN fails the check.
  if (!(q[0] >= 0.0)) {
    return false;
  }

  double P[3];
  gkyl_ten_moment_diag_pressure(q, P);
  if (!(P[0] >= 0.0) || !(P[1] >= 0.0) || !(P[2] >= 0.0)) {
    return false;
  }

  return true;
}

GKYL_CU_DH static double
max_speed(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  return gkyl_ten_moment_max_abs_speed(q);
}

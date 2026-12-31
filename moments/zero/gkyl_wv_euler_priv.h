#pragma once

// Private header, not for direct use in user code

#include <float.h>
#include <math.h>
#include <gkyl_array.h>
#include <gkyl_euler_frame.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_embed_geo.h>
#include <gkyl_eqn_type.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

struct wv_euler {
  struct gkyl_wv_eqn eqn; // base object
  double gas_gamma; // gas adiabatic constant
  enum gkyl_wv_euler_rp rp_type; // type of Riemann problem solver
};

/**
 * Free Euler eqn object.
 *
 * @param ref Reference counter for Euler eqn
 */
void gkyl_euler_free(const struct gkyl_ref_count *ref);

/**
 * Compute primitive variables given conserved variables.
 *
 * @param gas_gamma Gas adiabatic constant
 * @param q Conserved variables
 * @param v Primitive variables (output)
 */
GKYL_CU_DH static inline void
gkyl_euler_prim_vars(double gas_gamma, const double q[5], double v[5])
{
  v[0] = q[0];
  v[1] = q[1] / q[0];
  v[2] = q[2] / q[0];
  v[3] = q[3] / q[0];
  v[4] = gkyl_euler_frame_pressure(gas_gamma, q);
}

/**
 * Compute maximum absolute speed.
 * 
 * @param gas_gamma Gas adiabatic constant
 * @param q Conserved variables
 * @return Maximum absolute speed for given q
 */
GKYL_CU_DH static inline double
gkyl_euler_max_abs_speed(double gas_gamma, const double q[5])
{
  double v[5] = {0.0};
  gkyl_euler_prim_vars(gas_gamma, q, v);
  double u2 = sqrt(v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
  double pr = v[4];
  return fabs(u2) + sqrt(gas_gamma * pr / q[0]);
}

// Parts of a vector in the characteristic fields of a state and the speeds of the fields
// (wv_char_parts_t), from one evaluation of the eigensystem.
GKYL_CU_DH static inline void
euler_char_parts(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qstate, const double *vlocal, double *parts, double *speeds
)
{
  const struct wv_euler *euler = container_of(eqn, struct wv_euler, eqn);
  struct gkyl_euler_frame_eig eig;
  gkyl_euler_frame_eig_state(euler->gas_gamma, qstate, &eig);
  double amp[5], unit[5];
  gkyl_euler_frame_char_amp(&eig, vlocal, amp);
  for (int p = 0; p < 5; ++p) {
    for (int m = 0; m < 5; ++m) {
      unit[m] = 0.0;
    }
    unit[p] = amp[p];
    gkyl_euler_frame_char_recomp(&eig, unit, &parts[p * 5]);
  }
  gkyl_euler_frame_char_speeds(&eig, speeds);
}

// Euler perfectly reflecting wall
GKYL_CU_DH static void
euler_wall(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, double t, int nc,
  const double *skin, double *GKYL_RESTRICT ghost, void *ctx
)
{
  // copy density and pressure
  ghost[0] = skin[0];
  ghost[4] = skin[4];

  // zero-normal for momentum
  ghost[1] = -skin[1];
  ghost[2] = skin[2];
  ghost[3] = skin[3];
}

// Euler no-slip wall
GKYL_CU_DH static void
euler_no_slip(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, double t, int nc,
  const double *skin, double *GKYL_RESTRICT ghost, void *ctx
)
{
  // copy density and pressure
  ghost[0] = skin[0];
  ghost[4] = skin[4];

  // zero-normal for momentum
  ghost[1] = -skin[1];
  ghost[2] = -skin[2];
  ghost[3] = -skin[3];
}

// Flux of a state through a face of the grid (wv_flux_t): the flux in the frame of the face times
// the area of the face per unit area in the computational coordinates.
GKYL_CU_DH static inline void
euler_face_flux(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qlocal, double *flux
)
{
  const struct wv_euler *euler = container_of(eqn, struct wv_euler, eqn);
  gkyl_euler_frame_flux(euler->gas_gamma, qlocal, flux);
  for (int i = 0; i < 5; ++i) {
    flux[i] *= geom->lenr[dir];
  }
}

GKYL_CU_DH static inline void
euler_rot_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  gkyl_euler_frame_rot_to_local(tau1, tau2, norm, qglobal, qlocal);
}

GKYL_CU_DH static inline void
euler_rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  gkyl_euler_frame_rot_to_global(tau1, tau2, norm, qlocal, qglobal);
}

GKYL_CU_DH static void
euler_embed_absorb(const double *q, double *qphi, double *delta, void *ctx)
{
  qphi[0] = DBL_EPSILON; // vacuum at rest, whose flux is zero
  qphi[1] = 0.0;
  qphi[2] = 0.0;
  qphi[3] = 0.0;
  qphi[4] = 0.0;
}

GKYL_CU_DH static void
euler_embed_reflect(const double *q, double *qphi, double *delta, void *ctx)
{
  qphi[0] = q[0];
  qphi[1] = -q[1];
  qphi[2] = q[2];
  qphi[3] = q[3];
  qphi[4] = q[4];
}

GKYL_CU_DH static double
euler_wave_embedded(
  const struct gkyl_wv_eqn *eqn, const double *delta, const double *ql, const double *qr,
  const double phil, const double phir, double *waves, double *s
)
{
  const struct wv_euler *euler = container_of(eqn, struct wv_euler, eqn);
  double gas_gamma = euler->gas_gamma;

  double qphi[5] = {0.0};
  double deltaphi[5] = {0.0};

  // no waves between two masked cells
  double amax = 0.0;
  for (int i = 0; i < 10; ++i) {
    waves[i] = 0.0;
  }

  double fl[5], fr[5] = {0.0};
  if ((phil < 0.0) && (phir > 0.0)) {
    double rhor = qr[0];
    double ur = qr[1] / qr[0];
    double pr = gkyl_euler_frame_pressure(gas_gamma, qr);
    double sr = fabs(ur) + sqrt(gas_gamma * pr / rhor);
    amax = sr;

    eqn->embed_geo->embed_func(qr, qphi, deltaphi, eqn->embed_geo->ctx);

    gkyl_euler_frame_flux(gas_gamma, qphi, fl);
    gkyl_euler_frame_flux(gas_gamma, qr, fr);

    double *w0 = &waves[0], *w1 = &waves[5];
    for (int i = 0; i < 5; ++i) {
      w0[i] = 0.5 * ((qr[i] - qphi[i]) - (fr[i] - fl[i]) / amax);
      w1[i] = 0.5 * ((qr[i] - qphi[i]) + (fr[i] - fl[i]) / amax);
    }
  }

  if ((phir < 0.0) && (phil > 0.0)) {
    double rhol = ql[0];
    double ul = ql[1] / ql[0];
    double pl = gkyl_euler_frame_pressure(gas_gamma, ql);
    double sl = fabs(ul) + sqrt(gas_gamma * pl / rhol);
    amax = sl;

    eqn->embed_geo->embed_func(ql, qphi, deltaphi, eqn->embed_geo->ctx);

    gkyl_euler_frame_flux(gas_gamma, ql, fl);
    gkyl_euler_frame_flux(gas_gamma, qphi, fr);

    double *w0 = &waves[0], *w1 = &waves[5];
    for (int i = 0; i < 5; ++i) {
      w0[i] = 0.5 * ((qphi[i] - ql[i]) - (fr[i] - fl[i]) / amax);
      w1[i] = 0.5 * ((qphi[i] - ql[i]) + (fr[i] - fl[i]) / amax);
    }
  }

  s[0] = -amax;
  s[1] = amax;

  return s[1];
}

// Waves, speeds and fluctuations of the Riemann solvers of gkyl_euler_frame.h. The first-order
// flux takes the Lax waves, and a face cut by an embedded surface (Lax, Roe and HLLC) the waves of
// euler_wave_embedded.
GKYL_CU_DH static double
euler_wave_lax_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr, double phil,
  double phir, double *waves, double *s
)
{
  if ((phil < 0.0) || (phir < 0.0)) {
    return euler_wave_embedded(eqn, delta, ql, qr, phil, phir, waves, s);
  } else {
    const struct wv_euler *euler = container_of(eqn, struct wv_euler, eqn);
    return gkyl_euler_frame_lax_waves(euler->gas_gamma, ql, qr, waves, s);
  }
}

GKYL_CU_DH static void
euler_qfluct_lax_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double phil, double phir,
  const double *waves, const double *s, double *amdq, double *apdq
)
{
  gkyl_euler_frame_qfluct(2, waves, s, amdq, apdq);
}

GKYL_CU_DH static double
euler_wave_roe_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr, double phil,
  double phir, double *waves, double *s
)
{
  const struct wv_euler *euler = container_of(eqn, struct wv_euler, eqn);

  // clear waves and wave speeds
  int mwaves = (type == GKYL_WV_HIGH_ORDER_FLUX) ? eqn->num_waves : 2;
  int meqn = eqn->num_equations;
  for (int i = 0; i < mwaves; ++i) {
    double *w = &waves[i * meqn];
    for (int j = 0; j < meqn; ++j) {
      w[j] = 0.0;
    }
    s[i] = 0.0;
  }
  // Check if inside an embedded surface
  if ((phil < 0.0) || (phir < 0.0)) {
    return euler_wave_embedded(eqn, delta, ql, qr, phil, phir, waves, s);
  } else {
    if (type == GKYL_WV_HIGH_ORDER_FLUX) {
      return gkyl_euler_frame_roe_waves(euler->gas_gamma, delta, ql, qr, waves, s);
    } else {
      return gkyl_euler_frame_lax_waves(euler->gas_gamma, ql, qr, waves, s);
    }
  }

  return 0.0; // can't happen
}

GKYL_CU_DH static void
euler_qfluct_roe_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double phil, double phir,
  const double *waves, const double *s, double *amdq, double *apdq
)
{
  if (type == GKYL_WV_HIGH_ORDER_FLUX && (phil > 0.0) && (phir > 0.0)) {
    gkyl_euler_frame_qfluct(3, waves, s, amdq, apdq);
  } else {
    gkyl_euler_frame_qfluct(2, waves, s, amdq, apdq);
  }
}

GKYL_CU_DH static double
euler_wave_hll_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr, double phil,
  double phir, double *waves, double *s
)
{
  const struct wv_euler *euler = container_of(eqn, struct wv_euler, eqn);
  if (type == GKYL_WV_HIGH_ORDER_FLUX) {
    return gkyl_euler_frame_hll_waves(euler->gas_gamma, ql, qr, waves, s);
  } else { // FIXME perhaps not needed
    return gkyl_euler_frame_lax_waves(euler->gas_gamma, ql, qr, waves, s);
  }

  return 0.0; // can't happen
}

GKYL_CU_DH static void
euler_qfluct_hll_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double phil, double phir,
  const double *waves, const double *s, double *amdq, double *apdq
)
{
  gkyl_euler_frame_qfluct(2, waves, s, amdq, apdq);
}

GKYL_CU_DH static double
euler_wave_hllc_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr,
  const double phil, const double phir, double *waves, double *s
)
{
  const struct wv_euler *euler = container_of(eqn, struct wv_euler, eqn);

  // clear waves and wave speeds
  for (int i = 0; i < 3; ++i) { // mwaves
    double *w = &waves[5 * i];
    for (int j = 0; j < 5; ++j) { // meqn
      w[j] = 0.0;
    }
    s[i] = 0.0;
  }
  if ((phil < 0.0) || (phir < 0.0)) {
    return euler_wave_embedded(eqn, delta, ql, qr, phil, phir, waves, s);
  } else {
    if (type == GKYL_WV_HIGH_ORDER_FLUX) {
      return gkyl_euler_frame_hllc_waves(euler->gas_gamma, ql, qr, waves, s);
    } else {
      return gkyl_euler_frame_lax_waves(euler->gas_gamma, ql, qr, waves, s);
    }
  }
  return 0.0; // can't happen
}

GKYL_CU_DH static void
euler_qfluct_hllc_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, const double phil,
  const double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  if (type == GKYL_WV_HIGH_ORDER_FLUX && (phil > 0.0) && (phir > 0.0)) {
    gkyl_euler_frame_qfluct(3, waves, s, amdq, apdq);
  } else {
    gkyl_euler_frame_qfluct(2, waves, s, amdq, apdq);
  }
}

GKYL_CU_DH static double
euler_flux_jump(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *ql,
  const double *qr, double *flux_jump
)
{
  const struct wv_euler *euler = container_of(eqn, struct wv_euler, eqn);

  double fr[5], fl[5];
  gkyl_euler_frame_flux(euler->gas_gamma, ql, fl);
  gkyl_euler_frame_flux(euler->gas_gamma, qr, fr);

  for (int m = 0; m < 5; ++m) {
    flux_jump[m] = fr[m] - fl[m];
  }

  double amaxl = gkyl_euler_max_abs_speed(euler->gas_gamma, ql);
  double amaxr = gkyl_euler_max_abs_speed(euler->gas_gamma, qr);

  return fmax(amaxl, amaxr);
}

GKYL_CU_DH static bool
euler_check_inv(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  // The comparisons are written so that a NaN fails the check.
  const struct wv_euler *euler = container_of(eqn, struct wv_euler, eqn);

  if (!(q[0] >= 0.0)) {
    return false;
  }

  double pr = gkyl_euler_frame_pressure(euler->gas_gamma, q);
  if (!(pr >= 0.0)) {
    return false;
  }

  return true;
}

GKYL_CU_DH static double
euler_max_speed(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  const struct wv_euler *euler = container_of(eqn, struct wv_euler, eqn);
  return gkyl_euler_max_abs_speed(euler->gas_gamma, q);
}

GKYL_CU_DH static inline void
euler_cons_to_diag(const struct gkyl_wv_eqn *eqn, const double *qin, double *diag)
{
  // density and moment as copied as-is
  for (int i = 0; i < 4; ++i) {
    diag[i] = qin[i];
  }
  double ke = 0.5 * (qin[1] * qin[1] + qin[2] * qin[2] + qin[3] * qin[3]) / qin[0];
  diag[4] = ke;
  diag[5] = qin[4] - ke;
}

GKYL_CU_DH static inline void
euler_source(const struct gkyl_wv_eqn *eqn, const double *qin, double *sout)
{
  for (int i = 0; i < 5; i++) {
    sout[i] = 0.0;
  }
}

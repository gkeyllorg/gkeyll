#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_vacuum_einstein.h>
#include <gkyl_wv_vacuum_einstein_priv.h>

static inline void
cons_to_riem(const struct gkyl_wv_eqn *eqn, const double *qstate, const double *qin, double *wout)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);

  if (gkyl_vacuum_einstein_frame_is_excised(vacuum_einstein->par.excision_threshold, qstate)) {
    for (int i = 0; i < eqn->num_equations; i++) {
      wout[i] = qin[i];
    }
  } else {
    struct gkyl_vacuum_einstein_frame_eig eig;
    gkyl_vacuum_einstein_frame_eig_state(&vacuum_einstein->par, qstate, &eig);
    gkyl_vacuum_einstein_frame_char_amp(&eig, qin, wout);
  }
}

static inline void
riem_to_cons(const struct gkyl_wv_eqn *eqn, const double *qstate, const double *win, double *qout)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);

  if (gkyl_vacuum_einstein_frame_is_excised(vacuum_einstein->par.excision_threshold, qstate)) {
    for (int i = 0; i < eqn->num_equations; i++) {
      qout[i] = win[i];
    }
  } else {
    struct gkyl_vacuum_einstein_frame_eig eig;
    gkyl_vacuum_einstein_frame_eig_state(&vacuum_einstein->par, qstate, &eig);
    gkyl_vacuum_einstein_frame_char_recomp(&eig, win, qout);
  }
}

// Speeds of the characteristic fields of a state in the frame of a face, in the order of the
// amplitudes of cons_to_riem (none in an excised state).
static inline void
riem_speeds(const struct gkyl_wv_eqn *eqn, const double *qlocal, double *speeds)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);

  if (gkyl_vacuum_einstein_frame_is_excised(vacuum_einstein->par.excision_threshold, qlocal)) {
    for (int i = 0; i < eqn->num_equations; i++) {
      speeds[i] = 0.0;
    }
  } else {
    struct gkyl_vacuum_einstein_frame_eig eig;
    gkyl_vacuum_einstein_frame_eig_state(&vacuum_einstein->par, qlocal, &eig);
    gkyl_vacuum_einstein_frame_char_speeds(&eig, speeds);
  }
}

// Product of the Jacobian of the flux in the frame of a face with a vector (wv_flux_jac_vec_t):
// the sum over the characteristic fields of a state of the speed of each times the part of the
// vector in it. The fields are those of the system at a fixed metric, lapse and shift: the product
// holds the change of the flux with K, D, A, V (and B and Theta), and the advection of the metric,
// the lapse and the shift.
static void
flux_jac_vec(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qlocal, const double *vlocal, double *out
)
{
  int meqn = eqn->num_equations;
  double amp[meqn], speeds[meqn];
  cons_to_riem(eqn, qlocal, vlocal, amp);
  riem_speeds(eqn, qlocal, speeds);
  for (int m = 0; m < meqn; ++m) {
    amp[m] *= speeds[m];
  }
  riem_to_cons(eqn, qlocal, amp, out);
}

// Flux of a state through a face, per unit area of the face in the computational coordinates
// (wv_flux_t). The metric, the lapse and, under the Gamma-driver, the shift are advected along the
// shift by the fluctuations of the faces and have no flux.
static void
face_flux(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qlocal, double *flux
)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);
  gkyl_vacuum_einstein_frame_flux(&vacuum_einstein->par, qlocal, flux);
  for (int m = 0; m < eqn->num_equations; ++m) {
    flux[m] *= geom->lenr[dir];
  }
}

// Ghost state of a wall (wv_bc_func_t): the mirror image of the skin state across the face, in the
// frame of the face (the normal first). A component of a tensor changes sign with an odd number of
// normal indices; the lapse and Theta are scalars.
static void
vacuum_einstein_wall(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, double t, int nc,
  const double *skin, double *GKYL_RESTRICT ghost, void *ctx
)
{
  double sign[3] = {-1.0, 1.0, 1.0};
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      double sign_ij = sign[i] * sign[j];
      ghost[(3 * i) + j] = sign_ij * skin[(3 * i) + j];
      ghost[10 + (3 * i) + j] = sign_ij * skin[10 + (3 * i) + j];
      ghost[55 + (3 * i) + j] = sign_ij * skin[55 + (3 * i) + j];
      for (int k = 0; k < 3; k++) {
        ghost[19 + (9 * k) + (3 * i) + j] = sign[k] * sign_ij * skin[19 + (9 * k) + (3 * i) + j];
      }
    }
    ghost[46 + i] = sign[i] * skin[46 + i];
    ghost[49 + i] = sign[i] * skin[49 + i];
    ghost[52 + i] = sign[i] * skin[52 + i];
  }
  ghost[9] = skin[9];
  for (int m = 64; m < nc; m++) {
    ghost[m] = skin[m];
  }
}

static inline void
rot_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  gkyl_vacuum_einstein_frame_rot_to_local(eqn->num_equations, tau1, tau2, norm, qglobal, qlocal);
}

static inline void
rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  gkyl_vacuum_einstein_frame_rot_to_global(eqn->num_equations, tau1, tau2, norm, qlocal, qglobal);
}

static double
wave_lax(
  const struct gkyl_wv_eqn *eqn, const double *delta, const double *ql, const double *qr,
  double *waves, double *s
)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);

  return gkyl_vacuum_einstein_frame_lax_waves(&vacuum_einstein->par, ql, qr, waves, s);
}

static void
qfluct_lax(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, const double *waves,
  const double *s, double *amdq, double *apdq
)
{
  gkyl_vacuum_einstein_frame_qfluct(eqn->num_equations, waves, s, amdq, apdq);
}

static double
wave_lax_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr,
  const double phil, const double phir, double *waves, double *s
)
{
  return wave_lax(eqn, delta, ql, qr, waves, s);
}

static void
qfluct_lax_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, const double phil,
  const double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  return qfluct_lax(eqn, ql, qr, waves, s, amdq, apdq);
}

static double
wave_hll(
  const struct gkyl_wv_eqn *eqn, const double *delta, const double *ql, const double *qr,
  double *waves, double *s
)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);

  return gkyl_vacuum_einstein_frame_hll_waves(&vacuum_einstein->par, ql, qr, waves, s);
}

static void
qfluct_hll(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, const double *waves,
  const double *s, double *amdq, double *apdq
)
{
  gkyl_vacuum_einstein_frame_qfluct(eqn->num_equations, waves, s, amdq, apdq);
}

static double
wave_hll_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr,
  const double phil, const double phir, double *waves, double *s
)
{
  if (type == GKYL_WV_HIGH_ORDER_FLUX) {
    return wave_hll(eqn, delta, ql, qr, waves, s);
  } else {
    return wave_lax(eqn, delta, ql, qr, waves, s);
  }

  return 0.0; // Unreachable code.
}

static void
qfluct_hll_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, const double phil,
  const double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  if (type == GKYL_WV_HIGH_ORDER_FLUX) {
    return qfluct_hll(eqn, ql, qr, waves, s, amdq, apdq);
  } else {
    return qfluct_lax(eqn, ql, qr, waves, s, amdq, apdq);
  }
}

static double
wave_roe_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr,
  const double phil, const double phir, double *waves, double *s
)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);

  if (type == GKYL_WV_HIGH_ORDER_FLUX) {
    return gkyl_vacuum_einstein_frame_roe_waves(&vacuum_einstein->par, ql, qr, waves, s);
  } else {
    return gkyl_vacuum_einstein_frame_lax_waves(&vacuum_einstein->par, ql, qr, waves, s);
  }
}

static void
qfluct_roe_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, const double phil,
  const double phir, const double *waves, const double *s, double *amdq, double *apdq
)
{
  if (type == GKYL_WV_HIGH_ORDER_FLUX) {
    gkyl_vacuum_einstein_frame_roe_qfluct(eqn->num_equations, waves, s, amdq, apdq);
  } else {
    gkyl_vacuum_einstein_frame_qfluct(eqn->num_equations, waves, s, amdq, apdq);
  }
}

// Joint limiter of the waves of the Roe flux: each of gamma_ij, alpha, K_ij, D_kij, A_k, V_i,
// beta^i, B_k^i and, under the Z4 evolution, Theta takes one factor for all the waves (a tensor as
// one variable, so that the factor does not depend on the frame).
static void
roe_limiter(
  const struct gkyl_wv_eqn *eqn, wv_limiter_func_t limiter, int type, const double *wavesl,
  const double *waves, const double *wavesr, double *waves_out
)
{
  const int var_start[10] = {0, 9, 10, 19, 46, 49, 52, 55, 64, 65};
  int num_vars = eqn->num_equations == 65 ? 9 : 8;
  gkyl_wv_eqn_joint_limit_vars(
    num_vars, var_start, eqn->num_waves, limiter, type, wavesl, waves, wavesr, waves_out
  );
}

// Correction of a cell after a sweep along a grid direction (wv_sweep_corr_t), for the variables
// b advected along the shift by the fluctuations of the faces: the metric and the lapse, and the
// shift under the Gamma-driver. With x the computational coordinate of the sweep, kappa the volume
// factor of the cell and sigma = beta . a the shift through a face of area vector a = lenr norm,
// the sweep advances kappa b_t = sigma b_x, and the second moment of its waves gives the term (1 /
// kappa) (sigma^2 / kappa b_x)_x of second order in the time step. Under the held shift, where
// sigma does not change in time, b_tt = (sigma / kappa) (sigma / kappa b_x)_x: the difference is
// -dt^2 / 2 (sigma / kappa^2) sigma_x b_x, with sigma_x from the area vectors of the two faces of
// the cell and the shift at each, beta -+ B_k^i e^k (e the extent of the cell, half of it to each
// face). Under the Gamma-driver the shift is advected along itself, the change of sigma in time
// takes the part of sigma_x of the shift, and the difference holds the part of the area vectors
// alone (zero on a grid of parallel faces): shift_var is 1 for the held shift and 0 for the
// Gamma-driver, and num_shift the number of components of the shift that are advected. b_x dx is 2
// D_kij e^k for the metric, alpha A_k e^k for the lapse and 2 B_k^i e^k for the shift, from the
// state before the sweep. An excised cell takes none.
static inline void
sweep_corr_shift(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom_lo,
  const struct gkyl_wave_cell_geom *geom_up, int dir, const double *extent, double dtdx,
  double shift_var, int num_shift, const double *qin, double *qout
)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);
  if (gkyl_vacuum_einstein_frame_is_excised(vacuum_einstein->par.excision_threshold, qin)) {
    return;
  }
  double sigma_lo = 0.0, sigma_up = 0.0;
  for (int i = 0; i < 3; i++) {
    double shift_half = 0.0;
    for (int k = 0; k < 3; k++) {
      shift_half += extent[k] * qin[55 + (3 * k) + i];
    }
    sigma_lo += geom_lo->lenr[dir] * geom_lo->norm[dir][i] * (qin[52 + i] - shift_var * shift_half);
    sigma_up += geom_up->lenr[dir] * geom_up->norm[dir][i] * (qin[52 + i] + shift_var * shift_half);
  }
  double dtdx_cell = dtdx / geom_lo->kappa;
  double fact = 0.25 * dtdx_cell * dtdx_cell * (sigma_lo + sigma_up) * (sigma_up - sigma_lo);
  for (int c = 0; c < 9; c++) {
    double slope = 0.0;
    for (int k = 0; k < 3; k++) {
      slope += 2.0 * extent[k] * qin[19 + (9 * k) + c];
    }
    qout[c] -= fact * slope;
  }
  double lapse_slope = 0.0;
  for (int k = 0; k < 3; k++) {
    lapse_slope += extent[k] * qin[9] * qin[46 + k];
  }
  qout[9] -= fact * lapse_slope;
  for (int i = 0; i < num_shift; i++) {
    double slope = 0.0;
    for (int k = 0; k < 3; k++) {
      slope += 2.0 * extent[k] * qin[55 + (3 * k) + i];
    }
    qout[52 + i] -= fact * slope;
  }
}

static void
sweep_corr_held_shift(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom_lo,
  const struct gkyl_wave_cell_geom *geom_up, int dir, const double *extent, double dtdx,
  const double *qin, double *qout
)
{
  sweep_corr_shift(eqn, geom_lo, geom_up, dir, extent, dtdx, 1.0, 0, qin, qout);
}

static void
sweep_corr_gamma_driver(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom_lo,
  const struct gkyl_wave_cell_geom *geom_up, int dir, const double *extent, double dtdx,
  const double *qin, double *qout
)
{
  sweep_corr_shift(eqn, geom_lo, geom_up, dir, extent, dtdx, 0.0, 3, qin, qout);
}

static double
flux_jump(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *ql,
  const double *qr, double *flux_jump
)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);

  return gkyl_vacuum_einstein_frame_flux_jump(&vacuum_einstein->par, ql, qr, flux_jump);
}

static bool
check_inv(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  // The comparisons are written so that a NaN fails the check.
  if (!(q[9] >= 0.0)) {
    return false;
  } else {
    return true;
  }
}

static double
max_speed(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);

  return gkyl_vacuum_einstein_frame_max_abs_speed(&vacuum_einstein->par, q, 3);
}

static inline void
vacuum_einstein_cons_to_diag(const struct gkyl_wv_eqn *eqn, const double *qin, double *diag)
{
  diag[0] = qin[9];
}

// Source of a state without the excision decision: zero for a state without a positive lapse (the
// zero state), the source of the equations otherwise.
static inline void
vacuum_einstein_source_unexcised(const struct gkyl_wv_eqn *eqn, const double *qin, double *sout)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);
  enum gkyl_spacetime_slicing spacetime_slicing = vacuum_einstein->par.spacetime_slicing;
  enum gkyl_spacetime_evolution spacetime_evolution = vacuum_einstein->par.spacetime_evolution;
  enum gkyl_spacetime_shift_condition shift_condition = vacuum_einstein->par.shift_condition;
  double shift_driver_c = vacuum_einstein->par.shift_driver_c;
  double shift_driver_eta = vacuum_einstein->par.shift_driver_eta;

  double spatial_metric[3][3];
  spatial_metric[0][0] = qin[0];
  spatial_metric[0][1] = qin[1];
  spatial_metric[0][2] = qin[2];
  spatial_metric[1][0] = qin[3];
  spatial_metric[1][1] = qin[4];
  spatial_metric[1][2] = qin[5];
  spatial_metric[2][0] = qin[6];
  spatial_metric[2][1] = qin[7];
  spatial_metric[2][2] = qin[8];

  double lapse = qin[9];

  double extrinsic_curvature[3][3];
  extrinsic_curvature[0][0] = qin[10];
  extrinsic_curvature[0][1] = qin[11];
  extrinsic_curvature[0][2] = qin[12];
  extrinsic_curvature[1][0] = qin[13];
  extrinsic_curvature[1][1] = qin[14];
  extrinsic_curvature[1][2] = qin[15];
  extrinsic_curvature[2][0] = qin[16];
  extrinsic_curvature[2][1] = qin[17];
  extrinsic_curvature[2][2] = qin[18];

  double spatial_metric_der[3][3][3];
  spatial_metric_der[0][0][0] = qin[19];
  spatial_metric_der[0][0][1] = qin[20];
  spatial_metric_der[0][0][2] = qin[21];
  spatial_metric_der[0][1][0] = qin[22];
  spatial_metric_der[0][1][1] = qin[23];
  spatial_metric_der[0][1][2] = qin[24];
  spatial_metric_der[0][2][0] = qin[25];
  spatial_metric_der[0][2][1] = qin[26];
  spatial_metric_der[0][2][2] = qin[27];

  spatial_metric_der[1][0][0] = qin[28];
  spatial_metric_der[1][0][1] = qin[29];
  spatial_metric_der[1][0][2] = qin[30];
  spatial_metric_der[1][1][0] = qin[31];
  spatial_metric_der[1][1][1] = qin[32];
  spatial_metric_der[1][1][2] = qin[33];
  spatial_metric_der[1][2][0] = qin[34];
  spatial_metric_der[1][2][1] = qin[35];
  spatial_metric_der[1][2][2] = qin[36];

  spatial_metric_der[2][0][0] = qin[37];
  spatial_metric_der[2][0][1] = qin[38];
  spatial_metric_der[2][0][2] = qin[39];
  spatial_metric_der[2][1][0] = qin[40];
  spatial_metric_der[2][1][1] = qin[41];
  spatial_metric_der[2][1][2] = qin[42];
  spatial_metric_der[2][2][0] = qin[43];
  spatial_metric_der[2][2][1] = qin[44];
  spatial_metric_der[2][2][2] = qin[45];

  double lapse_der[3];
  lapse_der[0] = qin[46];
  lapse_der[1] = qin[47];
  lapse_der[2] = qin[48];

  double aux_vect[3];
  aux_vect[0] = qin[49];
  aux_vect[1] = qin[50];
  aux_vect[2] = qin[51];

  double shift_vect[3];
  shift_vect[0] = qin[52];
  shift_vect[1] = qin[53];
  shift_vect[2] = qin[54];

  double shift_vect_der[3][3];
  shift_vect_der[0][0] = qin[55];
  shift_vect_der[0][1] = qin[56];
  shift_vect_der[0][2] = qin[57];
  shift_vect_der[1][0] = qin[58];
  shift_vect_der[1][1] = qin[59];
  shift_vect_der[1][2] = qin[60];
  shift_vect_der[2][0] = qin[61];
  shift_vect_der[2][1] = qin[62];
  shift_vect_der[2][2] = qin[63];

  if (qin[9] > 0.0) {
    double inv_spatial_metric[3][3];

    gkyl_vacuum_einstein_frame_inv_spatial_metric(qin, inv_spatial_metric);

    double evolution_func = 0.0;
    if (spacetime_evolution == GKYL_RICCI_EVOLUTION) {
      evolution_func = 0.0;
    } else if (spacetime_evolution == GKYL_EINSTEIN_EVOLUTION) {
      evolution_func = 1.0;
    }

    double extrinsic_curvature_trace = 0.0;
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        extrinsic_curvature_trace += inv_spatial_metric[i][j] * extrinsic_curvature[i][j];
      }
    }

    double extrinsic_curvature_mixed[3][3];
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        extrinsic_curvature_mixed[i][j] = 0.0;

        for (int l = 0; l < 3; l++) {
          extrinsic_curvature_mixed[i][j] += inv_spatial_metric[l][j] * extrinsic_curvature[i][l];
        }
      }
    }

    double extrinsic_curvature_raised[3][3];
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        extrinsic_curvature_raised[i][j] = 0.0;

        for (int l = 0; l < 3; l++) {
          for (int m = 0; m < 3; m++) {
            extrinsic_curvature_raised[i][j] +=
              inv_spatial_metric[i][l] * inv_spatial_metric[m][j] * extrinsic_curvature[l][m];
          }
        }
      }
    }

    double shift_vect_der_lowered[3][3];
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        shift_vect_der_lowered[i][j] = 0.0;

        for (int k = 0; k < 3; k++) {
          shift_vect_der_lowered[i][j] += spatial_metric[k][j] * shift_vect_der[i][k];
        }
      }
    }

    double shift_vect_der_switched[3][3];
    for (int i = 0; i < 3; i++) {
      for (int k = 0; k < 3; k++) {
        shift_vect_der_switched[i][k] = 0.0;

        for (int l = 0; l < 3; l++) {
          for (int m = 0; m < 3; m++) {
            shift_vect_der_switched[i][k] +=
              inv_spatial_metric[i][l] * spatial_metric[m][k] * shift_vect_der[l][m];
          }
        }
      }
    }

    double shift_vect_der_trace = 0.0;
    for (int i = 0; i < 3; i++) {
      shift_vect_der_trace += shift_vect_der[i][i];
    }

    double symmetrized_shift[3][3];
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        symmetrized_shift[i][j] =
          (1.0 / lapse) * (shift_vect_der_lowered[i][j] + shift_vect_der_lowered[j][i]);
      }
    }

    // The trace in the slicing condition: tr K, or tr K - 2 Theta under the Z4 evolution.
    double slicing_trace = extrinsic_curvature_trace;
    if (spacetime_evolution == GKYL_Z4_EVOLUTION) {
      slicing_trace = extrinsic_curvature_trace - 2.0 * qin[64];
    }

    double slicing_func = 0.0;
    if (spacetime_slicing == GKYL_GEODESIC_SLICING) {
      slicing_func = 0.0;
    } else if (spacetime_slicing == GKYL_HARMONIC_SLICING) {
      slicing_func = slicing_trace;
    } else if (spacetime_slicing == GKYL_1PLUSLOG_SLICING) {
      slicing_func = 2.0 * slicing_trace / lapse;
    }

    double spatial_metric_der_raised1[3][3][3];
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        for (int k = 0; k < 3; k++) {
          spatial_metric_der_raised1[k][i][j] = 0.0;

          for (int l = 0; l < 3; l++) {
            spatial_metric_der_raised1[k][i][j] +=
              inv_spatial_metric[k][l] * spatial_metric_der[l][i][j];
          }
        }
      }
    }

    double spatial_metric_der_raised3[3][3][3];
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        for (int k = 0; k < 3; k++) {
          spatial_metric_der_raised3[i][j][k] = 0.0;

          for (int l = 0; l < 3; l++) {
            spatial_metric_der_raised3[i][j][k] +=
              inv_spatial_metric[l][k] * spatial_metric_der[i][j][l];
          }
        }
      }
    }

    double spatial_metric_der_lowered1[3][3][3];
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        for (int k = 0; k < 3; k++) {
          spatial_metric_der_lowered1[i][j][k] = 0.0;

          for (int l = 0; l < 3; l++) {
            for (int m = 0; m < 3; m++) {
              spatial_metric_der_lowered1[i][j][k] +=
                inv_spatial_metric[j][l] * inv_spatial_metric[m][k] * spatial_metric_der[i][l][m];
            }
          }
        }
      }
    }

    double spatial_metric_der_lowered3[3][3][3];
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        for (int k = 0; k < 3; k++) {
          spatial_metric_der_lowered3[i][j][k] = 0.0;

          for (int l = 0; l < 3; l++) {
            for (int m = 0; m < 3; m++) {
              spatial_metric_der_lowered3[i][j][k] +=
                inv_spatial_metric[i][l] * inv_spatial_metric[m][j] * spatial_metric_der[l][m][k];
            }
          }
        }
      }
    }

    double aux_vect_raised[3];
    for (int k = 0; k < 3; k++) {
      aux_vect_raised[k] = 0.0;

      for (int l = 0; l < 3; l++) {
        aux_vect_raised[k] += inv_spatial_metric[k][l] * aux_vect[l];
      }
    }

    double spatial_christoffel[3][3][3];
    for (int i = 0; i < 3; i++) {
      for (int k = 0; k < 3; k++) {
        for (int l = 0; l < 3; l++) {
          spatial_christoffel[i][k][l] = 0.0;

          for (int m = 0; m < 3; m++) {
            spatial_christoffel[i][k][l] += inv_spatial_metric[i][m] * spatial_metric_der[l][m][k];
            spatial_christoffel[i][k][l] += inv_spatial_metric[i][m] * spatial_metric_der[k][m][l];
            spatial_christoffel[i][k][l] -= inv_spatial_metric[i][m] * spatial_metric_der[m][k][l];
          }
        }
      }
    }

    double spatial_metric_source[3][3];
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        spatial_metric_source[i][j] =
          -2.0 * lapse * (extrinsic_curvature[i][j] - symmetrized_shift[i][j]);
      }
    }

    // The advection of the metric and of the lapse along the shift, beta^r d_r, is in the waves
    // (gkyl_vacuum_einstein_frame_face_fluxes), not in the sources.
    double lapse_source = -(lapse * lapse) * slicing_func;

    // Sources of D_kij and A_k from the shift advection in the transport form:
    // X_r d_k beta^r - X_k d_r beta^r = 2 B_k^r X_r - 2 B_r^r X_k.
    double spatial_metric_der_source[3][3][3];
    for (int k = 0; k < 3; k++) {
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          spatial_metric_der_source[k][i][j] = 0.0;

          for (int r = 0; r < 3; r++) {
            spatial_metric_der_source[k][i][j] +=
              2.0 * shift_vect_der[k][r] * spatial_metric_der[r][i][j];
            spatial_metric_der_source[k][i][j] -=
              2.0 * shift_vect_der[r][r] * spatial_metric_der[k][i][j];
          }
        }
      }
    }

    double lapse_der_source[3];
    for (int k = 0; k < 3; k++) {
      lapse_der_source[k] = 0.0;

      for (int r = 0; r < 3; r++) {
        lapse_der_source[k] += 2.0 * shift_vect_der[k][r] * lapse_der[r];
        lapse_der_source[k] -= 2.0 * shift_vect_der[r][r] * lapse_der[k];
      }
    }

    double extrinsic_curvature_source[3][3];
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        extrinsic_curvature_source[i][j] = 0.0;

        for (int r = 0; r < 3; r++) {
          extrinsic_curvature_source[i][j] +=
            2.0 * extrinsic_curvature[i][r] * shift_vect_der[j][r];
          extrinsic_curvature_source[i][j] +=
            2.0 * extrinsic_curvature[j][r] * shift_vect_der[i][r];
          extrinsic_curvature_source[i][j] -=
            2.0 * extrinsic_curvature[i][j] * shift_vect_der[r][r];
        }

        for (int k = 0; k < 3; k++) {
          extrinsic_curvature_source[i][j] -=
            2.0 * lapse * extrinsic_curvature_mixed[i][k] * extrinsic_curvature[k][j];
          for (int r = 0; r < 3; r++) {
            extrinsic_curvature_source[i][j] -=
              lapse * spatial_christoffel[k][r][i] * spatial_christoffel[r][k][j];

            extrinsic_curvature_source[i][j] += 2.0 * lapse * spatial_metric_der_raised3[i][k][r] *
                                                spatial_metric_der_raised3[r][j][k];
            extrinsic_curvature_source[i][j] += 2.0 * lapse * spatial_metric_der_raised3[j][k][r] *
                                                spatial_metric_der_raised3[r][i][k];
            extrinsic_curvature_source[i][j] +=
              lapse * spatial_christoffel[k][k][r] * spatial_christoffel[r][i][j];

            extrinsic_curvature_source[i][j] -=
              lapse * (2.0 * spatial_metric_der_raised3[k][r][k]) *
              (spatial_metric_der_raised3[i][j][r] + spatial_metric_der_raised3[j][i][r]);
          }

          extrinsic_curvature_source[i][j] -=
            0.5 * lapse * lapse_der[i] * spatial_metric_der_raised3[j][k][k];
          extrinsic_curvature_source[i][j] -=
            0.5 * lapse * lapse_der[j] * spatial_metric_der_raised3[i][k][k];

          extrinsic_curvature_source[i][j] -=
            lapse * evolution_func * aux_vect_raised[k] * spatial_metric_der[k][i][j];
        }

        extrinsic_curvature_source[i][j] +=
          lapse * extrinsic_curvature_trace * extrinsic_curvature[i][j];
        extrinsic_curvature_source[i][j] +=
          lapse * (lapse_der[i] * aux_vect[j] + lapse_der[j] * aux_vect[i]);
        for (int r = 0; r < 3; r++) {
          extrinsic_curvature_source[i][j] +=
            lapse * lapse_der[r] *
            (spatial_metric_der_raised3[i][j][r] + spatial_metric_der_raised3[j][i][r]);
        }

        for (int k = 0; k < 3; k++) {
          for (int r = 0; r < 3; r++) {
            for (int s = 0; s < 3; s++) {
              extrinsic_curvature_source[i][j] -=
                (0.25 * evolution_func * lapse * spatial_metric[i][j]) *
                spatial_metric_der_lowered1[k][r][s] * spatial_christoffel[k][r][s];
              extrinsic_curvature_source[i][j] +=
                (0.25 * evolution_func * lapse * spatial_metric[i][j]) *
                spatial_metric_der_raised3[k][r][r] * spatial_metric_der_lowered3[k][s][s];
            }
          }

          extrinsic_curvature_source[i][j] -=
            (0.5 * evolution_func * lapse * spatial_metric[i][j]) * aux_vect_raised[k] *
            lapse_der[k];
        }

        for (int r = 0; r < 3; r++) {
          for (int s = 0; s < 3; s++) {
            extrinsic_curvature_source[i][j] +=
              (0.25 * evolution_func * lapse * spatial_metric[i][j]) *
              extrinsic_curvature_raised[r][s] * extrinsic_curvature[r][s];
          }
        }

        extrinsic_curvature_source[i][j] -= (0.25 * evolution_func * lapse * spatial_metric[i][j]) *
                                            (extrinsic_curvature_trace * extrinsic_curvature_trace);
      }
    }

    double aux_vect_source[3];
    for (int i = 0; i < 3; i++) {
      aux_vect_source[i] = 0.0;

      for (int r = 0; r < 3; r++) {
        aux_vect_source[i] += lapse * lapse_der[r] * extrinsic_curvature_mixed[i][r];

        if (i == r) {
          aux_vect_source[i] -= lapse * lapse_der[r] * extrinsic_curvature_trace;
        }

        for (int s = 0; s < 3; s++) {
          aux_vect_source[i] +=
            lapse * extrinsic_curvature_mixed[s][r] * spatial_metric_der_raised3[i][r][s];
          aux_vect_source[i] -=
            2.0 * lapse * extrinsic_curvature_mixed[s][r] * spatial_metric_der_raised3[r][i][s];

          aux_vect_source[i] -=
            lapse * extrinsic_curvature_mixed[i][r] * spatial_metric_der_raised3[r][s][s];
          aux_vect_source[i] +=
            2.0 * lapse * extrinsic_curvature_mixed[i][r] * spatial_metric_der_raised3[s][r][s];
        }

        aux_vect_source[i] += 2.0 * shift_vect_der[i][r] * aux_vect[r];

        if (i == r) {
          aux_vect_source[i] -= 2.0 * shift_vect_der_trace * aux_vect[r];
        }

        for (int s = 0; s < 3; s++) {
          aux_vect_source[i] +=
            2.0 * spatial_metric_der_raised3[r][i][s] * shift_vect_der_switched[r][s];

          if (i == s) {
            for (int j = 0; j < 3; j++) {
              aux_vect_source[i] -=
                2.0 * spatial_metric_der_raised1[j][j][r] * shift_vect_der_switched[r][s];
            }
          }
        }
      }
    }

    sout[0] = spatial_metric_source[0][0];
    sout[1] = spatial_metric_source[0][1];
    sout[2] = spatial_metric_source[0][2];
    sout[3] = spatial_metric_source[1][0];
    sout[4] = spatial_metric_source[1][1];
    sout[5] = spatial_metric_source[1][2];
    sout[6] = spatial_metric_source[2][0];
    sout[7] = spatial_metric_source[2][1];
    sout[8] = spatial_metric_source[2][2];

    sout[9] = lapse_source;

    sout[10] = extrinsic_curvature_source[0][0];
    sout[11] = extrinsic_curvature_source[0][1];
    sout[12] = extrinsic_curvature_source[0][2];
    sout[13] = extrinsic_curvature_source[1][0];
    sout[14] = extrinsic_curvature_source[1][1];
    sout[15] = extrinsic_curvature_source[1][2];
    sout[16] = extrinsic_curvature_source[2][0];
    sout[17] = extrinsic_curvature_source[2][1];
    sout[18] = extrinsic_curvature_source[2][2];

    for (int k = 0; k < 3; k++) {
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          sout[19 + (9 * k) + (3 * i) + j] = spatial_metric_der_source[k][i][j];
        }
      }
    }

    sout[46] = lapse_der_source[0];
    sout[47] = lapse_der_source[1];
    sout[48] = lapse_der_source[2];

    sout[49] = aux_vect_source[0];
    sout[50] = aux_vect_source[1];
    sout[51] = aux_vect_source[2];

    for (int i = 52; i < 64; i++) {
      sout[i] = 0.0;
    }

    if (shift_condition == GKYL_GAMMA_DRIVER_SHIFT) {
      // Sources of beta^i and B_k^i under the Gamma-driver: the rate of the shift without its
      // advection beta^r d_r beta^i, which is in the waves, and, from the shift advection of B in
      // the transport form, 2 B_k^r B_r^i - 2 B_r^r B_k^i.
      double rate[3];
      gkyl_vacuum_einstein_frame_gamma_driver_rate(
        shift_driver_c, shift_driver_eta, spacetime_slicing, qin, inv_spatial_metric, rate
      );

      for (int i = 0; i < 3; i++) {
        sout[52 + i] = rate[i];
      }

      for (int k = 0; k < 3; k++) {
        for (int i = 0; i < 3; i++) {
          double shift_vect_der_source = -2.0 * shift_vect_der_trace * shift_vect_der[k][i];

          for (int r = 0; r < 3; r++) {
            shift_vect_der_source += 2.0 * shift_vect_der[k][r] * shift_vect_der[r][i];
          }

          sout[55 + (3 * k) + i] = shift_vect_der_source;
        }
      }
    }

    if (spacetime_evolution == GKYL_Z4_EVOLUTION) {
      // Z4 (Bona et al. 2003, damping of Gundlach et al. 2005), with Z_i = D_ir^r - D^r_ri - V_i:
      // in K_ij, -2 alpha Gamma^k_ij Z_k - 2 alpha Theta K_ij - kappa_1 (1 + kappa_2) alpha Theta
      // gamma_ij; in V_i, 2 alpha Theta A_i + 2 alpha K_li Z^l + kappa_1 alpha Z_i; and the source
      // of Theta, (alpha / 2) (R + 2 nabla_k Z^k + (tr K - 2 Theta) tr K - K_ij K^ij
      // - 2 Z^k A_k) - kappa_1 (2 + kappa_2) alpha Theta + beta^k d_k Theta less the divergence of
      // its flux, with R = -2 d_k V(D)^k + D_k^rt Gamma^k_rt - D_kr^r D^kt_t. With
      // z4_kappa1_over_lapse, kappa_1 / alpha takes the place of kappa_1.
      double theta = qin[64];
      double kappa2 = vacuum_einstein->par.z4_kappa2;
      double damp_rate =
        vacuum_einstein->par.z4_kappa1 * (vacuum_einstein->par.z4_kappa1_over_lapse ? 1.0 : lapse);

      double z4_vect[3], z4_vect_raised[3];
      for (int i = 0; i < 3; i++) {
        z4_vect[i] = -aux_vect[i];
        for (int r = 0; r < 3; r++) {
          for (int s = 0; s < 3; s++) {
            z4_vect[i] += inv_spatial_metric[r][s] *
                          (spatial_metric_der[i][r][s] - spatial_metric_der[s][r][i]);
          }
        }
      }
      for (int k = 0; k < 3; k++) {
        z4_vect_raised[k] = 0.0;
        for (int l = 0; l < 3; l++) {
          z4_vect_raised[k] += inv_spatial_metric[k][l] * z4_vect[l];
        }
      }

      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          double z4_source = -2.0 * lapse * theta * extrinsic_curvature[i][j] -
                             (damp_rate * (1.0 + kappa2) * theta * spatial_metric[i][j]);
          for (int k = 0; k < 3; k++) {
            z4_source -= 2.0 * lapse * spatial_christoffel[k][i][j] * z4_vect[k];
          }
          sout[10 + (3 * i) + j] += z4_source;
        }
      }

      for (int i = 0; i < 3; i++) {
        double z4_source = (2.0 * lapse * theta * lapse_der[i]) + (damp_rate * z4_vect[i]);
        for (int l = 0; l < 3; l++) {
          z4_source += 2.0 * lapse * extrinsic_curvature[l][i] * z4_vect_raised[l];
        }
        sout[49 + i] += z4_source;
      }

      double ricci_lower = 0.0;
      for (int k = 0; k < 3; k++) {
        for (int r = 0; r < 3; r++) {
          for (int t = 0; t < 3; t++) {
            double der_raised = 0.0;
            for (int l = 0; l < 3; l++) {
              for (int m = 0; m < 3; m++) {
                der_raised +=
                  inv_spatial_metric[r][l] * inv_spatial_metric[m][t] * spatial_metric_der[k][l][m];
              }
            }
            ricci_lower += der_raised * spatial_christoffel[k][r][t];
          }
        }
      }
      for (int k = 0; k < 3; k++) {
        double der_trace = 0.0, der_trace_raised = 0.0;
        for (int r = 0; r < 3; r++) {
          for (int l = 0; l < 3; l++) {
            der_trace += inv_spatial_metric[l][r] * spatial_metric_der[k][r][l];
            for (int m = 0; m < 3; m++) {
              der_trace_raised +=
                inv_spatial_metric[k][l] * inv_spatial_metric[m][r] * spatial_metric_der[l][m][r];
            }
          }
        }
        ricci_lower -= der_trace * der_trace_raised;
      }

      double extrinsic_curvature_sq = 0.0;
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          extrinsic_curvature_sq += extrinsic_curvature[i][j] * extrinsic_curvature_raised[i][j];
        }
      }

      double theta_source =
        (0.5 * lapse * ricci_lower) +
        (0.5 * lapse *
         (((extrinsic_curvature_trace - 2.0 * theta) * extrinsic_curvature_trace) -
          extrinsic_curvature_sq)) -
        (2.0 * shift_vect_der_trace * theta) - (damp_rate * (2.0 + kappa2) * theta);
      for (int k = 0; k < 3; k++) {
        theta_source += lapse * lapse_der[k] * aux_vect_raised[k];
        theta_source -= lapse * z4_vect_raised[k] * lapse_der[k];
        for (int l = 0; l < 3; l++) {
          theta_source += lapse * spatial_christoffel[k][k][l] * z4_vect_raised[l];
        }
      }
      sout[64] = theta_source;
    }
  } else {
    for (int i = 0; i < eqn->num_equations; i++) {
      sout[i] = 0.0;
    }
  }
}

// Source of a state: zero for an excised state, the source of the equations otherwise.
static inline void
vacuum_einstein_source(const struct gkyl_wv_eqn *eqn, const double *qin, double *sout)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);

  if (gkyl_vacuum_einstein_frame_is_excised(vacuum_einstein->par.excision_threshold, qin)) {
    for (int i = 0; i < eqn->num_equations; i++) {
      sout[i] = 0.0;
    }
  } else {
    vacuum_einstein_source_unexcised(eqn, qin, sout);
  }
}

// Whether a state can be evolved: a positive lapse, a positive-definite spatial metric (its
// symmetric part) and every component finite. The comparisons fail for a NaN.
static inline bool
vacuum_einstein_state_valid(int meqn, const double *q)
{
  for (int i = 0; i < meqn; i++) {
    if (!(fabs(q[i]) < 1.0e300)) {
      return false;
    }
  }
  double g01 = 0.5 * (q[1] + q[3]), g02 = 0.5 * (q[2] + q[6]), g12 = 0.5 * (q[5] + q[7]);
  double minor1 = q[0];
  double minor2 = (q[0] * q[4]) - (g01 * g01);
  double det = (q[0] * ((q[4] * q[8]) - (g12 * g12))) - (g01 * ((g01 * q[8]) - (g12 * g02))) +
               (g02 * ((g01 * g12) - (q[4] * g02)));

  return (q[9] > 0.0) && (minor1 > 0.0) && (minor2 > 0.0) && (det > 0.0);
}

// SSP-RK3 step of the source over dt (Shu-Osher form). An excised state is left as it is. A live
// state takes the three stages with the source of the equations whatever its lapse (the excision
// decision does not enter them), each evolved state checked (vacuum_einstein_state_valid); the
// completed state is then excised (the zero state) if its lapse is below the excision threshold.
// Returns false, with q unchanged, if an evolved state is invalid.
static bool
vacuum_einstein_source_rk3(const struct gkyl_wv_eqn *eqn, double dt, double *q)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);
  double excision_threshold = vacuum_einstein->par.excision_threshold;
  int meqn = eqn->num_equations;

  if (gkyl_vacuum_einstein_frame_is_excised(excision_threshold, q)) {
    return true;
  }

  double q_old[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN], q_stage1[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN],
    q_stage2[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN], q_new[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN],
    sout[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN];
  for (int i = 0; i < meqn; i++) {
    q_old[i] = q[i];
  }

  vacuum_einstein_source_unexcised(eqn, q_old, sout);
  for (int i = 0; i < meqn; i++) {
    q_stage1[i] = q_old[i] + (dt * sout[i]);
  }
  if (!vacuum_einstein_state_valid(meqn, q_stage1)) {
    return false;
  }

  vacuum_einstein_source_unexcised(eqn, q_stage1, sout);
  for (int i = 0; i < meqn; i++) {
    q_new[i] = q_stage1[i] + (dt * sout[i]);
    q_stage2[i] = (0.75 * q_old[i]) + (0.25 * q_new[i]);
  }
  if (!vacuum_einstein_state_valid(meqn, q_stage2)) {
    return false;
  }

  vacuum_einstein_source_unexcised(eqn, q_stage2, sout);
  for (int i = 0; i < meqn; i++) {
    q_new[i] = q_stage2[i] + (dt * sout[i]);
    q_new[i] = ((1.0 / 3.0) * q_old[i]) + ((2.0 / 3.0) * q_new[i]);
  }
  if (!vacuum_einstein_state_valid(meqn, q_new)) {
    return false;
  }

  // The excision decision on the completed state.
  bool is_excised = gkyl_vacuum_einstein_frame_is_excised(excision_threshold, q_new);
  for (int i = 0; i < meqn; i++) {
    q[i] = is_excised ? 0.0 : q_new[i];
  }

  return true;
}

static void
vacuum_einstein_source_step(const struct gkyl_wv_eqn *eqn, double dt, double *q)
{
  vacuum_einstein_source_rk3(eqn, dt, q);
}

bool
gkyl_wv_vacuum_einstein_source_step_checked(const struct gkyl_wv_eqn *eqn, double dt, double *q)
{
  return vacuum_einstein_source_rk3(eqn, dt, q);
}

void
gkyl_vacuum_einstein_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_wv_eqn *base = container_of(ref, struct gkyl_wv_eqn, ref_count);

  if (gkyl_wv_eqn_is_cu_dev(base)) {
    // Free inner on_dev object.
    struct wv_vacuum_einstein *vacuum_einstein =
      container_of(base->on_dev, struct wv_vacuum_einstein, eqn);
    gkyl_cu_free(vacuum_einstein);
  }

  struct wv_vacuum_einstein *vacuum_einstein = container_of(base, struct wv_vacuum_einstein, eqn);
  gkyl_free(vacuum_einstein);
}

struct gkyl_wv_eqn *
gkyl_wv_vacuum_einstein_new(
  double excision_threshold, enum gkyl_spacetime_slicing spacetime_slicing,
  enum gkyl_spacetime_evolution spacetime_evolution, bool use_gpu
)
{
  return gkyl_wv_vacuum_einstein_inew(&(struct gkyl_wv_vacuum_einstein_inp){
    .excision_threshold = excision_threshold,
    .spacetime_slicing = spacetime_slicing,
    .spacetime_evolution = spacetime_evolution,
    .rp_type = WV_VACUUM_EINSTEIN_RP_HLL,
    .use_gpu = use_gpu,
  });
}

struct gkyl_wv_eqn *
gkyl_wv_vacuum_einstein_inew(const struct gkyl_wv_vacuum_einstein_inp *inp)
{
  struct wv_vacuum_einstein *vacuum_einstein = gkyl_malloc(sizeof(struct wv_vacuum_einstein));

  vacuum_einstein->eqn.type = GKYL_EQN_VACUUM_EINSTEIN;
  vacuum_einstein->eqn.num_diag = 1;

  vacuum_einstein->par.excision_threshold = inp->excision_threshold;
  vacuum_einstein->par.spacetime_slicing = inp->spacetime_slicing;
  vacuum_einstein->par.spacetime_evolution = inp->spacetime_evolution;
  vacuum_einstein->par.shift_condition = inp->shift_condition;
  vacuum_einstein->par.shift_driver_c = inp->shift_driver_c;
  vacuum_einstein->par.shift_driver_eta = inp->shift_driver_eta;
  vacuum_einstein->par.z4_kappa1 = inp->z4_kappa1;
  vacuum_einstein->par.z4_kappa2 = inp->z4_kappa2;
  vacuum_einstein->par.z4_kappa1_over_lapse = inp->z4_kappa1_over_lapse;
  vacuum_einstein->eqn.num_equations =
    gkyl_vacuum_einstein_frame_num_equations(&vacuum_einstein->par);

  if (inp->rp_type == WV_VACUUM_EINSTEIN_RP_LAX) {
    vacuum_einstein->eqn.num_waves = 2;
    vacuum_einstein->eqn.waves_func = wave_lax_l;
    vacuum_einstein->eqn.qfluct_func = qfluct_lax_l;
  } else if (inp->rp_type == WV_VACUUM_EINSTEIN_RP_HLL) {
    vacuum_einstein->eqn.num_waves = 2;
    vacuum_einstein->eqn.waves_func = wave_hll_l;
    vacuum_einstein->eqn.qfluct_func = qfluct_hll_l;
  } else if (inp->rp_type == WV_VACUUM_EINSTEIN_RP_ROE) {
    vacuum_einstein->eqn.num_waves = 12;
    vacuum_einstein->eqn.waves_func = wave_roe_l;
    vacuum_einstein->eqn.qfluct_func = qfluct_roe_l;
  }

  bool has_char_decomp = gkyl_vacuum_einstein_frame_has_char_decomp(&vacuum_einstein->par);
  if (inp->rp_type == WV_VACUUM_EINSTEIN_RP_ROE && !has_char_decomp) {
    gkyl_exit("gkyl_wv_vacuum_einstein_inew: the Roe solver takes harmonic or 1+log slicing and, "
              "with the Gamma-driver, 0 < shift_driver_c < 1.");
  }

  vacuum_einstein->eqn.flux_jump = flux_jump;
  vacuum_einstein->eqn.check_inv_func = check_inv;
  vacuum_einstein->eqn.max_speed_func = max_speed;
  vacuum_einstein->eqn.rotate_to_local_func = rot_to_local;
  vacuum_einstein->eqn.rotate_to_global_func = rot_to_global;

  vacuum_einstein->eqn.wall_bc_func = vacuum_einstein_wall;

  vacuum_einstein->eqn.cons_to_diag = vacuum_einstein_cons_to_diag;

  vacuum_einstein->eqn.source_func = vacuum_einstein_source;
  vacuum_einstein->eqn.source_step_func = vacuum_einstein_source_step;

  vacuum_einstein->eqn.embed_geo = NULL;

  vacuum_einstein->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(vacuum_einstein->eqn.flags);
  vacuum_einstein->eqn.flux_func = face_flux;
  // The waves are limited one by one, or those of the Roe flux jointly (use_joint_limiter).
  vacuum_einstein->eqn.joint_limiter_func =
    inp->rp_type == WV_VACUUM_EINSTEIN_RP_ROE && inp->use_joint_limiter ? roe_limiter : 0;
  vacuum_einstein->eqn.limiter_weights_func = 0;
  vacuum_einstein->eqn.flux_jac_vec_func = has_char_decomp ? flux_jac_vec : 0;
  vacuum_einstein->eqn.sweep_corr_func =
    inp->shift_condition == GKYL_HELD_SHIFT ? sweep_corr_held_shift : sweep_corr_gamma_driver;
  vacuum_einstein->eqn.char_parts_func = 0;
  vacuum_einstein->eqn.ref_count = gkyl_ref_count_init(gkyl_vacuum_einstein_free);
  vacuum_einstein->eqn.on_dev =
    &vacuum_einstein->eqn; // On the CPU, the equation object points to itself.

  return &vacuum_einstein->eqn;
}

double
gkyl_wv_vacuum_einstein_excision_threshold(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);
  double excision_threshold = vacuum_einstein->par.excision_threshold;

  return excision_threshold;
}

enum gkyl_spacetime_slicing
gkyl_wv_vacuum_einstein_spacetime_slicing(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);
  enum gkyl_spacetime_slicing spacetime_slicing = vacuum_einstein->par.spacetime_slicing;

  return spacetime_slicing;
}

enum gkyl_spacetime_evolution
gkyl_wv_vacuum_einstein_spacetime_evolution(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);
  enum gkyl_spacetime_evolution spacetime_evolution = vacuum_einstein->par.spacetime_evolution;

  return spacetime_evolution;
}

bool
gkyl_wv_vacuum_einstein_has_char_decomp(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);

  return gkyl_vacuum_einstein_frame_has_char_decomp(&vacuum_einstein->par);
}

void
gkyl_wv_vacuum_einstein_characteristic_ghost(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  double outward, const double *qskin, const double *qout, const double *qin, double *qghost
)
{
  const struct wv_vacuum_einstein *vacuum_einstein =
    container_of(eqn, struct wv_vacuum_einstein, eqn);

  int meqn = eqn->num_equations;
  double qskin_local[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN],
    qout_local[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN], qin_local[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN],
    qghost_local[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN];
  gkyl_vacuum_einstein_frame_rot_to_local(meqn, tau1, tau2, norm, qskin, qskin_local);
  gkyl_vacuum_einstein_frame_rot_to_local(meqn, tau1, tau2, norm, qout, qout_local);
  gkyl_vacuum_einstein_frame_rot_to_local(meqn, tau1, tau2, norm, qin, qin_local);
  gkyl_vacuum_einstein_frame_characteristic_ghost(
    &vacuum_einstein->par, outward, qskin_local, qout_local, qin_local, qghost_local
  );
  gkyl_vacuum_einstein_frame_rot_to_global(meqn, tau1, tau2, norm, qghost_local, qghost);
}

void
gkyl_wv_vacuum_einstein_data_from_spacetime(
  const struct gkyl_gr_spacetime *spacetime, double t, const double xp[3], double *q
)
{
  double x = xp[0], y = xp[1], z = xp[2];

  double spatial_det, lapse;

  double shift[3], lapse_der[3];
  double spatial_metric[3][3], inv_spatial_metric[3][3], extrinsic_curvature[3][3], shift_der[3][3];
  double spatial_metric_der[3][3][3];

  // Pointers to the tensors, as the spacetime object takes them.
  double *shift_ptr = shift;
  double *lapse_der_ptr = lapse_der;
  double *spatial_metric_rows[3], *inv_spatial_metric_rows[3], *extrinsic_curvature_rows[3],
    *shift_der_rows[3];
  double *spatial_metric_der_rows[3][3], **spatial_metric_der_planes[3];
  for (int i = 0; i < 3; i++) {
    spatial_metric_rows[i] = spatial_metric[i];
    inv_spatial_metric_rows[i] = inv_spatial_metric[i];
    extrinsic_curvature_rows[i] = extrinsic_curvature[i];
    shift_der_rows[i] = shift_der[i];
    spatial_metric_der_planes[i] = spatial_metric_der_rows[i];
    for (int j = 0; j < 3; j++) {
      spatial_metric_der_rows[i][j] = spatial_metric_der[i][j];
    }
  }
  double **spatial_metric_ptr = spatial_metric_rows;
  double **inv_spatial_metric_ptr = inv_spatial_metric_rows;
  double **extrinsic_curvature_ptr = extrinsic_curvature_rows;
  double **shift_der_ptr = shift_der_rows;
  double ***spatial_metric_der_ptr = spatial_metric_der_planes;

  spacetime->spatial_metric_det_func(spacetime, t, x, y, z, &spatial_det);
  spacetime->lapse_function_func(spacetime, t, x, y, z, &lapse);
  spacetime->shift_vector_func(spacetime, t, x, y, z, &shift_ptr);

  spacetime->spatial_metric_tensor_func(spacetime, t, x, y, z, &spatial_metric_ptr);
  spacetime->spatial_inv_metric_tensor_func(spacetime, t, x, y, z, &inv_spatial_metric_ptr);
  spacetime->extrinsic_curvature_tensor_func(
    spacetime, t, x, y, z, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0),
    &extrinsic_curvature_ptr
  );
  // The spacetime object gives minus the extrinsic curvature of York's convention,
  // d_t gamma_ij = -2 alpha K_ij + (L_beta gamma)_ij, in which the Einstein equations are written.
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      extrinsic_curvature[i][j] = -extrinsic_curvature[i][j];
    }
  }

  spacetime->lapse_function_der_func(
    spacetime, t, x, y, z, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0), &lapse_der_ptr
  );
  spacetime->shift_vector_der_func(
    spacetime, t, x, y, z, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0), &shift_der_ptr
  );
  spacetime->spatial_metric_tensor_der_func(
    spacetime, t, x, y, z, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0),
    &spatial_metric_der_ptr
  );

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 3; k++) {
        spatial_metric_der[i][j][k] = 0.5 * spatial_metric_der[i][j][k];
      }

      shift_der[i][j] = 0.5 * shift_der[i][j];
    }
  }

  for (int i = 0; i < 3; i++) {
    lapse_der[i] = lapse_der[i] / lapse;
  }

  double spatial_metric_der_raised1[3][3][3];
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 3; k++) {
        spatial_metric_der_raised1[k][i][j] = 0.0;

        for (int l = 0; l < 3; l++) {
          spatial_metric_der_raised1[k][i][j] +=
            inv_spatial_metric[k][l] * spatial_metric_der[l][i][j];
        }
      }
    }
  }

  double spatial_metric_der_raised3[3][3][3];
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 3; k++) {
        spatial_metric_der_raised3[i][j][k] = 0.0;

        for (int l = 0; l < 3; l++) {
          spatial_metric_der_raised3[i][j][k] +=
            inv_spatial_metric[l][k] * spatial_metric_der[i][j][l];
        }
      }
    }
  }

  double aux_vect[3];
  for (int i = 0; i < 3; i++) {
    aux_vect[i] = 0.0;

    for (int s = 0; s < 3; s++) {
      aux_vect[i] += spatial_metric_der_raised3[i][s][s];
      aux_vect[i] -= spatial_metric_der_raised1[s][s][i];
    }
  }

  // Set spatial metric tensor.
  q[0] = spatial_metric[0][0];
  q[1] = spatial_metric[0][1];
  q[2] = spatial_metric[0][2];
  q[3] = spatial_metric[1][0];
  q[4] = spatial_metric[1][1];
  q[5] = spatial_metric[1][2];
  q[6] = spatial_metric[2][0];
  q[7] = spatial_metric[2][1];
  q[8] = spatial_metric[2][2];

  // Set lapse gauge variable.
  q[9] = lapse;

  // Set extrinsic curvature tensor.
  q[10] = extrinsic_curvature[0][0];
  q[11] = extrinsic_curvature[0][1];
  q[12] = extrinsic_curvature[0][2];
  q[13] = extrinsic_curvature[1][0];
  q[14] = extrinsic_curvature[1][1];
  q[15] = extrinsic_curvature[1][2];
  q[16] = extrinsic_curvature[2][0];
  q[17] = extrinsic_curvature[2][1];
  q[18] = extrinsic_curvature[2][2];

  // Set spatial metric tensor derivatives.
  q[19] = spatial_metric_der[0][0][0];
  q[20] = spatial_metric_der[0][0][1];
  q[21] = spatial_metric_der[0][0][2];
  q[22] = spatial_metric_der[0][1][0];
  q[23] = spatial_metric_der[0][1][1];
  q[24] = spatial_metric_der[0][1][2];
  q[25] = spatial_metric_der[0][2][0];
  q[26] = spatial_metric_der[0][2][1];
  q[27] = spatial_metric_der[0][2][2];

  q[28] = spatial_metric_der[1][0][0];
  q[29] = spatial_metric_der[1][0][1];
  q[30] = spatial_metric_der[1][0][2];
  q[31] = spatial_metric_der[1][1][0];
  q[32] = spatial_metric_der[1][1][1];
  q[33] = spatial_metric_der[1][1][2];
  q[34] = spatial_metric_der[1][2][0];
  q[35] = spatial_metric_der[1][2][1];
  q[36] = spatial_metric_der[1][2][2];

  q[37] = spatial_metric_der[2][0][0];
  q[38] = spatial_metric_der[2][0][1];
  q[39] = spatial_metric_der[2][0][2];
  q[40] = spatial_metric_der[2][1][0];
  q[41] = spatial_metric_der[2][1][1];
  q[42] = spatial_metric_der[2][1][2];
  q[43] = spatial_metric_der[2][2][0];
  q[44] = spatial_metric_der[2][2][1];
  q[45] = spatial_metric_der[2][2][2];

  // Set lapse function derivatives.
  q[46] = lapse_der[0];
  q[47] = lapse_der[1];
  q[48] = lapse_der[2];

  // Set auxiliary vector.
  q[49] = aux_vect[0];
  q[50] = aux_vect[1];
  q[51] = aux_vect[2];

  // Set shift gauge variables.
  q[52] = shift[0];
  q[53] = shift[1];
  q[54] = shift[2];

  // Set shift vector derivatives.
  q[55] = shift_der[0][0];
  q[56] = shift_der[0][1];
  q[57] = shift_der[0][2];
  q[58] = shift_der[1][0];
  q[59] = shift_der[1][1];
  q[60] = shift_der[1][2];
  q[61] = shift_der[2][0];
  q[62] = shift_der[2][1];
  q[63] = shift_der[2][2];
}

void
gkyl_wv_vacuum_einstein_state_from_spacetime(
  const struct gkyl_gr_spacetime *spacetime, double t, const double xp[3], double *q
)
{
  // An excised point holds the zero state.
  bool in_excision_region = false;
  spacetime->excision_region_func(spacetime, t, xp[0], xp[1], xp[2], &in_excision_region);
  if (in_excision_region) {
    for (int i = 0; i < 64; i++) {
      q[i] = 0.0;
    }
  } else {
    gkyl_wv_vacuum_einstein_data_from_spacetime(spacetime, t, xp, q);
  }
}

#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>
#include <gkyl_wv_gr_ultra_rel_euler_priv.h>

static void
gr_ultra_rel_euler_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_wv_eqn *base = container_of(ref, struct gkyl_wv_eqn, ref_count);
  struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(base, struct wv_gr_ultra_rel_euler, sr.eqn);
  gkyl_free(gr_ultra_rel_euler);
}

static void
gr_ultra_rel_euler_set_face_geom(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir
)
{
  // The object is handed the face by the solver that owns it; the face is its only state.
  struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of((struct gkyl_wv_eqn *)eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  gr_ultra_rel_euler->lenr = geom->lenr[dir];
  gr_ultra_rel_euler->shift_n = geom->shift[dir][0];
  for (int i = 0; i < 3; ++i) {
    gr_ultra_rel_euler->norm[i] = geom->norm[dir][i];
    gr_ultra_rel_euler->tau1[i] = geom->tau1[dir][i];
    gr_ultra_rel_euler->tau2[i] = geom->tau2[dir][i];
  }
}

static double
gr_ultra_rel_euler_wave(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, const double phil, const double phir, double *waves, double *s
)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  int num_waves = eqn->num_waves;
  for (int i = 0; i < 4 * num_waves; ++i) {
    waves[i] = 0.0;
  }
  for (int k = 0; k < num_waves; ++k) {
    s[k] = 0.0;
  }
  if (phil < 0.0 && phir < 0.0) {
    return 0.0;
  }

  // A masked (excised) side is a copy of the other side, an outflow boundary: the face carries
  // the flux of the live state and no waves.
  const double *ql_eff = phil < 0.0 ? qr : ql, *qr_eff = phir < 0.0 ? ql : qr;
  struct sr_ultra_rel_euler_prim pl, pr;
  double fl[4], fr[4], lam[4];
  sr_ultra_rel_euler_riemann_sides(
    gr_ultra_rel_euler->sr.gas_gamma, ql_eff, qr_eff, &pl, &pr, fl, fr, lam
  );
  bool masked = phil < 0.0 || phir < 0.0;
  if (masked) {
    // Both sides take the one evaluation of the live state, so the jumps are exactly zero.
    pr = pl;
    for (int i = 0; i < 4; ++i) {
      fr[i] = fl[i];
    }
    lam[2] = lam[0];
    lam[3] = lam[1];
  }
  double lam_max = fmax(fmax(fabs(lam[0]), fabs(lam[1])), fmax(fabs(lam[2]), fabs(lam[3])));

  if (type == GKYL_WV_LOW_ORDER_FLUX ||
      gr_ultra_rel_euler->rp_type == WV_GR_ULTRA_REL_EULER_RP_LAX) {
    gr_ultra_rel_euler_lax_waves(
      ql_eff, qr_eff, fl, fr, lam, gr_ultra_rel_euler->lenr, gr_ultra_rel_euler->shift_n, waves, s
    );
    // A third wave carries nothing.
    for (int k = 2; k < num_waves; ++k) {
      s[k] = s[1];
    }
  } else if (gr_ultra_rel_euler->rp_type == WV_GR_ULTRA_REL_EULER_RP_HLL || masked) {
    // Next to a masked cell the two states are equal, and HLL waves are then exactly zero (HLLC's
    // are round-off). The two outer waves of HLL, put in the first and last places.
    double w2[8], s2[2];
    sr_ultra_rel_euler_hll_waves(ql_eff, qr_eff, fl, fr, lam, w2, s2);
    for (int i = 0; i < 4; ++i) {
      waves[i] = w2[i];
      waves[4 * (num_waves - 1) + i] = w2[4 + i];
    }
    s[0] = s2[0];
    s[num_waves - 1] = s2[1];
    for (int k = 1; k < num_waves - 1; ++k) {
      s[k] = 0.5 * (s2[0] + s2[1]);
    }
  } else if (gr_ultra_rel_euler->rp_type == WV_GR_ULTRA_REL_EULER_RP_HLLC) {
    sr_ultra_rel_euler_hllc_waves(ql_eff, qr_eff, &pl, &pr, fl, fr, lam, waves, s);
  } else {
    sr_ultra_rel_euler_roe_waves(
      gr_ultra_rel_euler->sr.gas_gamma, ql_eff, qr_eff, &pl, &pr, waves, s
    );
  }
  return lam_max;
}

// Fluctuations from the waves and their speeds through the face (none next to a masked cell).
static void
gr_ultra_rel_euler_qfluct(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  const double phil, const double phir, const double *waves, const double *s, double *amdq,
  double *apdq
)
{
  sr_ultra_rel_euler_qfluct_waves(eqn->num_waves, waves, s, amdq, apdq);
}

// Flux of a state in the frame of the face through the face, lenr f - shift q. An empty state
// has no flux.
static void
gr_ultra_rel_euler_flux(const struct gkyl_wv_eqn *eqn, const double *qlocal, double *flux)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  for (int i = 0; i < 4; ++i) {
    flux[i] = 0.0;
  }
  if (qlocal[0] > 0.0) {
    struct sr_ultra_rel_euler_prim prim;
    double fsr[4];
    sr_ultra_rel_euler_prim_vars(gr_ultra_rel_euler->sr.gas_gamma, qlocal, &prim);
    sr_ultra_rel_euler_flux(qlocal, &prim, fsr);
    for (int i = 0; i < 4; ++i) {
      flux[i] = gr_ultra_rel_euler->lenr * fsr[i] - gr_ultra_rel_euler->shift_n * qlocal[i];
    }
  }
}

// Largest speed of a state in the frame of the current face through the face,
// |lenr lambda - shift|. An empty state has none.
static double
gr_ultra_rel_euler_frame_max_speed(
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler, const double *qlocal
)
{
  if (!(qlocal[0] > 0.0)) {
    return 0.0;
  }
  struct sr_ultra_rel_euler_prim prim;
  double lm, lp;
  sr_ultra_rel_euler_prim_vars(gr_ultra_rel_euler->sr.gas_gamma, qlocal, &prim);
  sr_ultra_rel_euler_speeds(gr_ultra_rel_euler->sr.gas_gamma, &prim, &lm, &lp);
  return fmax(
    fabs(gr_ultra_rel_euler->lenr * lm - gr_ultra_rel_euler->shift_n),
    fabs(gr_ultra_rel_euler->lenr * lp - gr_ultra_rel_euler->shift_n)
  );
}

static double
gr_ultra_rel_euler_flux_jump(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *flux_jump
)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  double fl[4], fr[4];
  gr_ultra_rel_euler_flux(eqn, ql, fl);
  gr_ultra_rel_euler_flux(eqn, qr, fr);
  for (int i = 0; i < 4; ++i) {
    flux_jump[i] = fr[i] - fl[i];
  }
  return fmax(
    gr_ultra_rel_euler_frame_max_speed(gr_ultra_rel_euler, ql),
    gr_ultra_rel_euler_frame_max_speed(gr_ultra_rel_euler, qr)
  );
}

// Frame components of a state in the coordinate basis, with the triple of the current face.
static void
gr_ultra_rel_euler_to_frame(
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler, const double *q, double *qlocal
)
{
  gr_ultra_rel_euler_frame_rot_to_local(
    gr_ultra_rel_euler->tau1, gr_ultra_rel_euler->tau2, gr_ultra_rel_euler->norm, q, qlocal
  );
}

// Invariant domain: E above the length of the momentum, measured in the orthonormal triple of
// the current face.
static bool
gr_ultra_rel_euler_check_inv(const struct gkyl_wv_eqn *eqn, const double *q)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  double qlocal[4];
  gr_ultra_rel_euler_to_frame(gr_ultra_rel_euler, q, qlocal);
  return sr_ultra_rel_euler_q(qlocal) > 0.0;
}

// Largest speed of a state through the current face, |lenr lambda - shift|.
static double
gr_ultra_rel_euler_max_speed(const struct gkyl_wv_eqn *eqn, const double *q)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  double qlocal[4];
  gr_ultra_rel_euler_to_frame(gr_ultra_rel_euler, q, qlocal);
  return gr_ultra_rel_euler_frame_max_speed(gr_ultra_rel_euler, qlocal);
}

// Joint limiter of the Lax pair: E is a scalar, the momentum is one vector.
static void
gr_ultra_rel_euler_lax_limiter(
  const struct gkyl_wv_eqn *eqn, wv_limiter_func_t limiter, int type, const double *jumpl,
  const double *jump, const double *jumpr, double *waves
)
{
  static const int var_start[3] = {0, 1, 4};
  gkyl_wv_eqn_lax_limit_vars(2, var_start, limiter, type, jumpl, jump, jumpr, waves);
}

// Reflecting wall at rest in the coordinates of the spacetime, on the face of the last call of
// gr_ultra_rel_euler_set_face_geom: the image of the state in the wall, in the frame of the face.
static void
gr_ultra_rel_euler_wall(
  const struct gkyl_wv_eqn *eqn, double t, int nc, const double *skin, double *GKYL_RESTRICT ghost,
  void *ctx
)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  gr_ultra_rel_euler_wall_image(
    gr_ultra_rel_euler->sr.gas_gamma, gr_ultra_rel_euler->lenr, gr_ultra_rel_euler->shift_n, skin,
    ghost
  );
}

struct gkyl_wv_eqn *
gkyl_wv_gr_ultra_rel_euler_inew(const struct gkyl_wv_gr_ultra_rel_euler_inp *inp)
{
  // The face of the next calls is state of the object: host only.
  assert(!inp->use_gpu);
  if (!(inp->gas_gamma > 1.0 && inp->gas_gamma <= 2.0)) {
    gkyl_exit("gkyl_wv_gr_ultra_rel_euler_inew: the equation of state needs 1 < gas_gamma <= 2.");
  }
  struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    gkyl_malloc(sizeof(struct wv_gr_ultra_rel_euler));

  gr_ultra_rel_euler->sr.gas_gamma = inp->gas_gamma;
  gr_ultra_rel_euler->sr.rp_type = WV_SR_ULTRA_REL_EULER_RP_HLLC;
  gr_ultra_rel_euler->rp_type = inp->rp_type;

  // Flat frame until a face is set.
  gr_ultra_rel_euler->lenr = 1.0;
  gr_ultra_rel_euler->shift_n = 0.0;
  for (int i = 0; i < 3; ++i) {
    gr_ultra_rel_euler->norm[i] = i == 0 ? 1.0 : 0.0;
    gr_ultra_rel_euler->tau1[i] = i == 1 ? 1.0 : 0.0;
    gr_ultra_rel_euler->tau2[i] = i == 2 ? 1.0 : 0.0;
  }

  struct gkyl_wv_eqn *eqn = &gr_ultra_rel_euler->sr.eqn;
  eqn->type = GKYL_EQN_GR_ULTRA_REL_EULER;
  eqn->num_equations = 4;
  // HLLC and Roe have a middle (shear) wave.
  bool has_shear_wave = inp->rp_type == WV_GR_ULTRA_REL_EULER_RP_HLLC ||
                        inp->rp_type == WV_GR_ULTRA_REL_EULER_RP_ROE;
  eqn->num_waves = has_shear_wave ? 3 : 2;
  eqn->num_diag = 4;

  eqn->waves_func = gr_ultra_rel_euler_wave;
  eqn->qfluct_func = gr_ultra_rel_euler_qfluct;
  eqn->ffluct_func = 0;
  eqn->flux_jump = gr_ultra_rel_euler_flux_jump;

  eqn->check_inv_func = gr_ultra_rel_euler_check_inv;
  eqn->max_speed_func = gr_ultra_rel_euler_max_speed;
  eqn->rotate_to_local_func = gr_ultra_rel_euler_rot_to_local;
  eqn->rotate_to_global_func = gr_ultra_rel_euler_rot_to_global;

  eqn->wall_bc_func = gr_ultra_rel_euler_wall;
  // A no-slip wall at rest with the Eulerian observers: that of a metric without a shift.
  eqn->no_slip_bc_func = sr_ultra_rel_euler_no_slip;

  eqn->cons_to_riem = sr_ultra_rel_euler_cons_to_riem;
  eqn->riem_to_cons = sr_ultra_rel_euler_riem_to_cons;
  eqn->cons_to_diag = gkyl_default_cons_to_diag;
  eqn->source_func = gkyl_default_source_func;

  eqn->set_face_geom_func = gr_ultra_rel_euler_set_face_geom;
  eqn->flux_func = gr_ultra_rel_euler_flux;
  // The waves of the Lax flux are limited jointly; those of HLLC, HLL and Roe one by one.
  eqn->lax_limiter_func =
    inp->rp_type == WV_GR_ULTRA_REL_EULER_RP_LAX ? gr_ultra_rel_euler_lax_limiter : 0;

  eqn->embed_geo = 0;

  eqn->flags = 0;
  GKYL_CLEAR_CU_ALLOC(eqn->flags);
  eqn->ref_count = gkyl_ref_count_init(gr_ultra_rel_euler_free);
  eqn->on_dev = eqn;

  return eqn;
}

enum gkyl_wv_gr_ultra_rel_euler_rp
gkyl_wv_gr_ultra_rel_euler_rp_type(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  return gr_ultra_rel_euler->rp_type;
}

// Square root of the determinant of the spatial metric.
static double
gr_ultra_rel_euler_sqrt_det(const struct gkyl_gr_metric_point *mp)
{
  const double(*g)[3] = mp->metric;
  return sqrt(
    g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1]) -
    g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0]) +
    g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0])
  );
}

void
gkyl_wv_gr_ultra_rel_euler_cons_vars(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_gr_metric_point *mp, double e,
  const double vel[3], double q[4]
)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  double gas_gamma = gr_ultra_rel_euler->sr.gas_gamma;
  double cov_vel[3], vel_sq = 0.0;
  for (int i = 0; i < 3; ++i) {
    cov_vel[i] = 0.0;
    for (int j = 0; j < 3; ++j) {
      cov_vel[i] += mp->metric[i][j] * vel[j];
    }
    vel_sq += cov_vel[i] * vel[i];
  }
  // E = e (1 + (gas_gamma - 1) v^2) W^2 and S_i = gas_gamma e W^2 v_i.
  double sqrt_det = gr_ultra_rel_euler_sqrt_det(mp);
  double ew2 = e / (1.0 - vel_sq), hw2 = gas_gamma * ew2;
  q[0] = sqrt_det * ew2 * (1.0 + (gas_gamma - 1.0) * vel_sq);
  for (int i = 0; i < 3; ++i) {
    q[1 + i] = sqrt_det * hw2 * cov_vel[i];
  }
}

void
gkyl_wv_gr_ultra_rel_euler_prim_vars(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_gr_metric_point *mp, const double q[4],
  double v[4]
)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  double inv[3][3], con_mom[3], mom_sq = 0.0;
  gkyl_gr_metric_point_inv(mp, inv);
  for (int i = 0; i < 3; ++i) {
    con_mom[i] = 0.0;
    for (int j = 0; j < 3; ++j) {
      con_mom[i] += inv[i][j] * q[1 + j];
    }
    mom_sq += con_mom[i] * q[1 + i];
  }
  // The recovery depends on the momentum through its length only.
  double qflat[4] = {q[0], sqrt(mom_sq), 0.0, 0.0};
  struct sr_ultra_rel_euler_prim prim;
  sr_ultra_rel_euler_prim_vars(gr_ultra_rel_euler->sr.gas_gamma, qflat, &prim);
  v[0] = prim.e / gr_ultra_rel_euler_sqrt_det(mp);
  for (int i = 0; i < 3; ++i) {
    // v^i = S^i / ((e + p) W^2), and (e + p) W^2 = E + p.
    v[1 + i] = con_mom[i] / (q[0] + prim.p);
  }
}

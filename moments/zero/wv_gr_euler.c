#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_sr_euler_priv.h>

struct wv_gr_euler {
  // Flat object: its base is the base of this object, and the special relativistic functions
  // called with that base find their equation of state in it.
  struct wv_sr_euler sr;
  enum gkyl_wv_gr_euler_rp rp_type; // Riemann solver.

  // Geometry of the face of the next calls, set by gr_euler_set_face_geom.
  double lenr; // lenr of the face.
  double shift_n; // Shift through the face.
  double norm[3], tau1[3], tau2[3]; // Orthonormal triple of the face.
};

static void
gr_euler_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_wv_eqn *base = container_of(ref, struct gkyl_wv_eqn, ref_count);
  struct wv_gr_euler *gr_euler = container_of(base, struct wv_gr_euler, sr.eqn);
  gkyl_free(gr_euler);
}

static void
gr_euler_set_face_geom(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir
)
{
  // The object is handed the face by the solver that owns it; the face is its only state.
  struct wv_gr_euler *gr_euler =
    container_of((struct gkyl_wv_eqn *)eqn, struct wv_gr_euler, sr.eqn);
  gr_euler->lenr = geom->lenr[dir];
  gr_euler->shift_n = geom->shift[dir][0];
  for (int i = 0; i < 3; ++i) {
    gr_euler->norm[i] = geom->norm[dir][i];
    gr_euler->tau1[i] = geom->tau1[dir][i];
    gr_euler->tau2[i] = geom->tau2[dir][i];
  }
}

// The momentum has its index down: its frame components are its contractions with the triple
// (the special relativistic function), and it is rebuilt with the reciprocal triple.
static void
gr_euler_rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  double conorm[3], cotau1[3], cotau2[3];
  gkyl_gr_metric_point_recip_triple(norm, tau1, tau2, conorm, cotau1, cotau2);
  qglobal[0] = qlocal[0];
  for (int i = 0; i < 3; ++i) {
    qglobal[1 + i] = qlocal[1] * conorm[i] + qlocal[2] * cotau1[i] + qlocal[3] * cotau2[i];
  }
  qglobal[4] = qlocal[4];
}

// States, fluxes and characteristic speeds of the two sides of a face in its frame. A masked
// (excised) side is empty: no state, no flux, and the speeds of the other side.
static void
gr_euler_sides(
  const struct wv_gr_euler *gr_euler, const double *ql, const double *qr, double phil, double phir,
  const double **ql_eff, const double **qr_eff, struct sr_euler_prim *pl, struct sr_euler_prim *pr,
  double *fl, double *fr, double *lam
)
{
  static const double empty[5] = {0.0};
  bool has_l = !(phil < 0.0), has_r = !(phir < 0.0);
  *ql_eff = has_l ? ql : empty;
  *qr_eff = has_r ? qr : empty;
  for (int i = 0; i < 5; ++i) {
    fl[i] = 0.0;
    fr[i] = 0.0;
  }
  for (int i = 0; i < 4; ++i) {
    lam[i] = 0.0;
  }
  if (has_l) {
    sr_euler_prim_vars(&gr_euler->sr.eos, ql, pl);
    sr_euler_flux(ql, pl, fl);
    sr_euler_speeds(pl, &lam[0], &lam[1]);
  }
  if (has_r) {
    sr_euler_prim_vars(&gr_euler->sr.eos, qr, pr);
    sr_euler_flux(qr, pr, fr);
    sr_euler_speeds(pr, &lam[2], &lam[3]);
  }
  if (!has_l) {
    lam[0] = lam[2];
    lam[1] = lam[3];
  }
  if (!has_r) {
    lam[2] = lam[0];
    lam[3] = lam[1];
  }
}

// Lax waves in the curved coordinates: the flux through the face is lenr f - shift q and the
// two waves move at -+ the largest |lenr lambda - shift|. The speeds are returned in the frame,
// (-+amax + shift)/lenr, as the solver maps every speed by lenr s - shift.
static void
gr_euler_lax_waves(
  const struct wv_gr_euler *gr_euler, const double *ql, const double *qr, const double *fl,
  const double *fr, const double *lam, double *waves, double *s
)
{
  double lenr = gr_euler->lenr, shift_n = gr_euler->shift_n;
  double amax = DBL_MIN;
  for (int k = 0; k < 4; ++k) {
    amax = fmax(amax, fabs(lenr * lam[k] - shift_n));
  }
  for (int i = 0; i < 5; ++i) {
    double dq = qr[i] - ql[i];
    double df = lenr * (fr[i] - fl[i]) - shift_n * dq;
    waves[i] = 0.5 * (dq - df / amax);
    waves[5 + i] = 0.5 * (dq + df / amax);
  }
  s[0] = (-amax + shift_n) / lenr;
  s[1] = (amax + shift_n) / lenr;
}

static double
gr_euler_wave(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, const double phil, const double phir, double *waves, double *s
)
{
  const struct wv_gr_euler *gr_euler = container_of(eqn, struct wv_gr_euler, sr.eqn);
  int num_waves = eqn->num_waves;
  for (int i = 0; i < 5 * num_waves; ++i) {
    waves[i] = 0.0;
  }
  for (int k = 0; k < num_waves; ++k) {
    s[k] = 0.0;
  }
  if (phil < 0.0 && phir < 0.0) {
    return 0.0;
  }

  const double *ql_eff, *qr_eff;
  struct sr_euler_prim pl, pr;
  double fl[5], fr[5], lam[4];
  gr_euler_sides(gr_euler, ql, qr, phil, phir, &ql_eff, &qr_eff, &pl, &pr, fl, fr, lam);
  double lam_max = fmax(fmax(fabs(lam[0]), fabs(lam[1])), fmax(fabs(lam[2]), fabs(lam[3])));

  bool masked = phil < 0.0 || phir < 0.0;
  if (type == GKYL_WV_LOW_ORDER_FLUX || gr_euler->rp_type == WV_GR_EULER_RP_LAX) {
    gr_euler_lax_waves(gr_euler, ql_eff, qr_eff, fl, fr, lam, waves, s);
    // A third wave carries nothing.
    for (int k = 2; k < num_waves; ++k) {
      s[k] = s[1];
    }
  } else if (gr_euler->rp_type == WV_GR_EULER_RP_HLL || masked) {
    // Next to an empty side there is no contact to resolve: the two outer waves of HLL, put in
    // the first and last places.
    double w2[10], s2[2];
    sr_euler_hll_waves(ql_eff, qr_eff, fl, fr, lam, w2, s2);
    for (int i = 0; i < 5; ++i) {
      waves[i] = w2[i];
      waves[5 * (num_waves - 1) + i] = w2[5 + i];
    }
    s[0] = s2[0];
    s[num_waves - 1] = s2[1];
    for (int k = 1; k < num_waves - 1; ++k) {
      s[k] = 0.5 * (s2[0] + s2[1]);
    }
  } else {
    sr_euler_hllc_waves(ql_eff, qr_eff, &pl, &pr, fl, fr, lam, waves, s);
  }
  return lam_max;
}

// Fluctuations from the waves and their speeds through the face. A masked cell takes none.
static void
gr_euler_qfluct(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  const double phil, const double phir, const double *waves, const double *s, double *amdq,
  double *apdq
)
{
  sr_euler_qfluct_waves(eqn->num_waves, waves, s, amdq, apdq);
  double keep_l = phil < 0.0 ? 0.0 : 1.0, keep_r = phir < 0.0 ? 0.0 : 1.0;
  for (int i = 0; i < 5; ++i) {
    amdq[i] *= keep_l;
    apdq[i] *= keep_r;
  }
}

// Flux of a state in the frame of the face through the face, lenr f - shift q. An empty state
// has no flux.
static void
gr_euler_flux(const struct gkyl_wv_eqn *eqn, const double *qlocal, double *flux)
{
  const struct wv_gr_euler *gr_euler = container_of(eqn, struct wv_gr_euler, sr.eqn);
  for (int i = 0; i < 5; ++i) {
    flux[i] = 0.0;
  }
  if (qlocal[0] > 0.0) {
    struct sr_euler_prim prim;
    double fsr[5];
    sr_euler_prim_vars(&gr_euler->sr.eos, qlocal, &prim);
    sr_euler_flux(qlocal, &prim, fsr);
    for (int i = 0; i < 5; ++i) {
      flux[i] = gr_euler->lenr * fsr[i] - gr_euler->shift_n * qlocal[i];
    }
  }
}

static double
gr_euler_flux_jump(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *flux_jump
)
{
  const struct wv_gr_euler *gr_euler = container_of(eqn, struct wv_gr_euler, sr.eqn);
  double fl[5], fr[5], amax = 0.0;
  gr_euler_flux(eqn, ql, fl);
  gr_euler_flux(eqn, qr, fr);
  for (int i = 0; i < 5; ++i) {
    flux_jump[i] = fr[i] - fl[i];
  }
  // Largest speed of the two states through the face (an empty state has none).
  const double *sides[2] = {ql, qr};
  for (int k = 0; k < 2; ++k) {
    if (sides[k][0] > 0.0) {
      struct sr_euler_prim prim;
      double lm, lp;
      sr_euler_prim_vars(&gr_euler->sr.eos, sides[k], &prim);
      sr_euler_speeds(&prim, &lm, &lp);
      amax = fmax(amax, fabs(gr_euler->lenr * lm - gr_euler->shift_n));
      amax = fmax(amax, fabs(gr_euler->lenr * lp - gr_euler->shift_n));
    }
  }
  return amax;
}

// Frame components of a state in the coordinate basis, with the triple of the current face.
static void
gr_euler_to_frame(const struct wv_gr_euler *gr_euler, const double *q, double *qlocal)
{
  sr_euler_rot_to_local(
    &gr_euler->sr.eqn, gr_euler->tau1, gr_euler->tau2, gr_euler->norm, q, qlocal
  );
}

// Invariant domain: D > 0 and tau above the cold limit, with the momentum measured in the
// orthonormal triple of the current face.
static bool
gr_euler_check_inv(const struct gkyl_wv_eqn *eqn, const double *q)
{
  const struct wv_gr_euler *gr_euler = container_of(eqn, struct wv_gr_euler, sr.eqn);
  double qlocal[5];
  gr_euler_to_frame(gr_euler, q, qlocal);
  return qlocal[0] > 0.0 && sr_euler_q(qlocal) > 0.0;
}

// Largest speed of a state through the current face, |lenr lambda - shift|.
static double
gr_euler_max_speed(const struct gkyl_wv_eqn *eqn, const double *q)
{
  const struct wv_gr_euler *gr_euler = container_of(eqn, struct wv_gr_euler, sr.eqn);
  if (!(q[0] > 0.0)) {
    return 0.0;
  }
  double qlocal[5], lm, lp;
  struct sr_euler_prim prim;
  gr_euler_to_frame(gr_euler, q, qlocal);
  sr_euler_prim_vars(&gr_euler->sr.eos, qlocal, &prim);
  sr_euler_speeds(&prim, &lm, &lp);
  return fmax(
    fabs(gr_euler->lenr * lm - gr_euler->shift_n), fabs(gr_euler->lenr * lp - gr_euler->shift_n)
  );
}

// Joint limiter of the Lax pair: D and tau are scalars, the momentum is one vector.
static void
gr_euler_lax_limiter(
  const struct gkyl_wv_eqn *eqn, wv_limiter_func_t limiter, int type, const double *jumpl,
  const double *jump, const double *jumpr, double *waves
)
{
  static const int var_start[4] = {0, 1, 4, 5};
  gkyl_wv_eqn_lax_limit_vars(3, var_start, limiter, type, jumpl, jump, jumpr, waves);
}

struct gkyl_wv_eqn *
gkyl_wv_gr_euler_inew(const struct gkyl_wv_gr_euler_inp *inp)
{
  // The face of the next calls is state of the object: host only.
  assert(!inp->use_gpu);
  if (inp->eos == WV_SR_EULER_EOS_IDEAL && !(inp->gas_gamma > 1.0 && inp->gas_gamma <= 2.0)) {
    gkyl_exit("gkyl_wv_gr_euler_inew: the ideal equation of state needs 1 < gas_gamma <= 2.");
  }
  if (inp->eos == WV_SR_EULER_EOS_SYNGE && !(inp->vdim >= 1 && inp->vdim <= 3)) {
    gkyl_exit("gkyl_wv_gr_euler_inew: the Synge equation of state needs vdim = 1, 2 or 3.");
  }
  struct wv_gr_euler *gr_euler = gkyl_malloc(sizeof(struct wv_gr_euler));

  gr_euler->sr.eos = sr_euler_eos_init(inp->eos, inp->gas_gamma, inp->vdim);
  gr_euler->sr.eos_dev = gr_euler->sr.eos;
  gr_euler->sr.synge_tables_dev = 0;
  gr_euler->sr.rp_type = WV_SR_EULER_RP_HLLC;
  gr_euler->rp_type = inp->rp_type;

  // Flat frame until a face is set.
  gr_euler->lenr = 1.0;
  gr_euler->shift_n = 0.0;
  for (int i = 0; i < 3; ++i) {
    gr_euler->norm[i] = i == 0 ? 1.0 : 0.0;
    gr_euler->tau1[i] = i == 1 ? 1.0 : 0.0;
    gr_euler->tau2[i] = i == 2 ? 1.0 : 0.0;
  }

  struct gkyl_wv_eqn *eqn = &gr_euler->sr.eqn;
  eqn->type = GKYL_EQN_GR_EULER;
  eqn->num_equations = 5;
  eqn->num_waves = inp->rp_type == WV_GR_EULER_RP_HLLC ? 3 : 2;
  eqn->num_diag = 5;

  eqn->waves_func = gr_euler_wave;
  eqn->qfluct_func = gr_euler_qfluct;
  eqn->ffluct_func = 0;
  eqn->flux_jump = gr_euler_flux_jump;

  eqn->check_inv_func = gr_euler_check_inv;
  eqn->max_speed_func = gr_euler_max_speed;
  eqn->rotate_to_local_func = sr_euler_rot_to_local;
  eqn->rotate_to_global_func = gr_euler_rot_to_global;

  eqn->wall_bc_func = sr_euler_wall;
  eqn->no_slip_bc_func = sr_euler_no_slip;

  eqn->cons_to_riem = sr_euler_cons_to_riem;
  eqn->riem_to_cons = sr_euler_riem_to_cons;
  eqn->cons_to_diag = gkyl_default_cons_to_diag;
  eqn->source_func = gkyl_default_source_func;

  eqn->set_face_geom_func = gr_euler_set_face_geom;
  eqn->flux_func = gr_euler_flux;
  // The waves of the Lax flux are limited jointly; those of HLL and HLLC one by one.
  eqn->lax_limiter_func = inp->rp_type == WV_GR_EULER_RP_LAX ? gr_euler_lax_limiter : 0;

  eqn->embed_geo = 0;

  eqn->flags = 0;
  GKYL_CLEAR_CU_ALLOC(eqn->flags);
  eqn->ref_count = gkyl_ref_count_init(gr_euler_free);
  eqn->on_dev = eqn;

  return eqn;
}

enum gkyl_wv_gr_euler_rp
gkyl_wv_gr_euler_rp_type(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_gr_euler *gr_euler = container_of(eqn, struct wv_gr_euler, sr.eqn);
  return gr_euler->rp_type;
}

// Square root of the determinant of the spatial metric.
static double
gr_euler_sqrt_det(const struct gkyl_gr_metric_point *mp)
{
  const double(*g)[3] = mp->metric;
  return sqrt(
    g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1]) -
    g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0]) +
    g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0])
  );
}

void
gkyl_wv_gr_euler_cons_vars(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_gr_metric_point *mp, double rho, double pr,
  const double vel[3], double q[5]
)
{
  const struct wv_gr_euler *gr_euler = container_of(eqn, struct wv_gr_euler, sr.eqn);
  double cov_vel[3], vel_sq = 0.0;
  for (int i = 0; i < 3; ++i) {
    cov_vel[i] = 0.0;
    for (int j = 0; j < 3; ++j) {
      cov_vel[i] += mp->metric[i][j] * vel[j];
    }
    vel_sq += cov_vel[i] * vel[i];
  }
  double lorentz = 1.0 / sqrt(1.0 - vel_sq);
  double hm1, dh;
  sr_euler_eos_hm1_dh(&gr_euler->sr.eos, pr / rho, &hm1, &dh);
  double sqrt_det = gr_euler_sqrt_det(mp);
  double dens = rho * lorentz;
  double rhw2 = rho * (1.0 + hm1) * lorentz * lorentz;
  q[0] = sqrt_det * dens;
  for (int i = 0; i < 3; ++i) {
    q[1 + i] = sqrt_det * rhw2 * cov_vel[i];
  }
  // tau = rho h W^2 - p - rho W, with the rest mass removed term by term:
  // rho W (W - 1) + rho (h - 1) W^2 - p, and W - 1 = W^2 v^2/(W + 1).
  q[4] = sqrt_det *
         (dens * lorentz * lorentz * vel_sq / (lorentz + 1.0) + rho * hm1 * lorentz * lorentz - pr);
}

void
gkyl_wv_gr_euler_prim_vars(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_gr_metric_point *mp, const double q[5],
  double v[5]
)
{
  const struct wv_gr_euler *gr_euler = container_of(eqn, struct wv_gr_euler, sr.eqn);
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
  double qflat[5] = {q[0], sqrt(mom_sq), 0.0, 0.0, q[4]};
  struct sr_euler_prim prim;
  sr_euler_prim_vars(&gr_euler->sr.eos, qflat, &prim);
  double sqrt_det = gr_euler_sqrt_det(mp);
  double pr = prim.rho * prim.theta;
  v[0] = prim.rho / sqrt_det;
  for (int i = 0; i < 3; ++i) {
    // v^i = S^i / (rho h W^2), and rho h W^2 = tau + D + p.
    v[1 + i] = con_mom[i] / (q[4] + q[0] + pr);
  }
  v[4] = pr / sqrt_det;
}

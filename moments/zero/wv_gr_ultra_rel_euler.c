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
  if (gkyl_wv_eqn_is_cu_dev(base)) {
    gkyl_cu_free(container_of(base->on_dev, struct wv_gr_ultra_rel_euler, sr.eqn));
  }
  gkyl_free(gr_ultra_rel_euler);
}

struct gkyl_wv_eqn *
gkyl_wv_gr_ultra_rel_euler_inew(const struct gkyl_wv_gr_ultra_rel_euler_inp *inp)
{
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

  assert(inp->excision_bc != GKYL_WV_EXCISION_ABSORB);
  gr_ultra_rel_euler->excision_bc = inp->excision_bc;
  gr_ultra_rel_euler_set_funcs(eqn, inp->rp_type, inp->excision_bc);

  eqn->embed_geo = 0;

  eqn->flags = 0;
  GKYL_CLEAR_CU_ALLOC(eqn->flags);
  eqn->ref_count = gkyl_ref_count_init(gr_ultra_rel_euler_free);
  eqn->on_dev = eqn; // The host object points to itself.
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    eqn->on_dev = gkyl_wv_gr_ultra_rel_euler_cu_dev_new(gr_ultra_rel_euler);
  }
#endif

  return eqn;
}

enum gkyl_wv_gr_ultra_rel_euler_rp
gkyl_wv_gr_ultra_rel_euler_rp_type(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  return gr_ultra_rel_euler->rp_type;
}

enum gkyl_wv_excision_bc
gkyl_wv_gr_ultra_rel_euler_excision_bc(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler =
    container_of(eqn, struct wv_gr_ultra_rel_euler, sr.eqn);
  return gr_ultra_rel_euler->excision_bc;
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

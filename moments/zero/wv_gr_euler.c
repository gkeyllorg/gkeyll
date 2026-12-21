#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_gr_euler_priv.h>

static void
gr_euler_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_wv_eqn *base = container_of(ref, struct gkyl_wv_eqn, ref_count);
  struct wv_gr_euler *gr_euler = container_of(base, struct wv_gr_euler, sr.eqn);
  if (gkyl_wv_eqn_is_cu_dev(base)) {
    // Free the device copy and its tables.
    gkyl_cu_free(container_of(base->on_dev, struct wv_gr_euler, sr.eqn));
    gkyl_cu_free(gr_euler->sr.synge_tables_dev);
  }
  gkyl_free(gr_euler);
}

struct gkyl_wv_eqn *
gkyl_wv_gr_euler_inew(const struct gkyl_wv_gr_euler_inp *inp)
{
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

  assert(inp->excision_bc != GKYL_WV_EXCISION_ABSORB);
  gr_euler->excision_bc = inp->excision_bc;
  gr_euler_set_funcs(eqn, inp->rp_type, inp->excision_bc);

  eqn->embed_geo = 0;

  eqn->flags = 0;
  GKYL_CLEAR_CU_ALLOC(eqn->flags);
  eqn->ref_count = gkyl_ref_count_init(gr_euler_free);
  eqn->on_dev = eqn; // The host object points to itself.
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    eqn->on_dev = gkyl_wv_gr_euler_cu_dev_new(gr_euler);
  }
#endif

  return eqn;
}

enum gkyl_wv_gr_euler_rp
gkyl_wv_gr_euler_rp_type(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_gr_euler *gr_euler = container_of(eqn, struct wv_gr_euler, sr.eqn);
  return gr_euler->rp_type;
}

enum gkyl_wv_excision_bc
gkyl_wv_gr_euler_excision_bc(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_gr_euler *gr_euler = container_of(eqn, struct wv_gr_euler, sr.eqn);
  return gr_euler->excision_bc;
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

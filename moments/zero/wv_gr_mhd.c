#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_gr_mhd.h>
#include <gkyl_wv_gr_mhd_priv.h>

void
gkyl_wv_gr_mhd_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_wv_eqn *base = container_of(ref, struct gkyl_wv_eqn, ref_count);
  struct wv_gr_mhd *gr = container_of(base, struct wv_gr_mhd, sr.eqn);
  if (gkyl_wv_eqn_is_cu_dev(base)) {
    gkyl_cu_free(container_of(base->on_dev, struct wv_gr_mhd, sr.eqn));
    gkyl_cu_free(gr->sr.synge_tables_dev);
  }
  gkyl_free(gr);
}

/**
 * SR MHD solver of a GR MHD solver: the same solver in the frame of the face (the SR MHD Lax flux
 * takes the largest speed through the face, in the curved coordinates).
 *
 * @param rp_type GR MHD solver.
 * @return SR MHD solver.
 */
static enum gkyl_wv_sr_mhd_rp
gr_mhd_sr_rp(enum gkyl_wv_gr_mhd_rp rp_type)
{
  switch (rp_type) {
    case WV_GR_MHD_RP_HLL:
      return WV_SR_MHD_RP_HLL;
    case WV_GR_MHD_RP_LAX:
      return WV_SR_MHD_RP_LAX;
    case WV_GR_MHD_RP_ROE:
      return WV_SR_MHD_RP_ROE;
    case WV_GR_MHD_RP_HLLD:
    default:
      return WV_SR_MHD_RP_HLLD;
  }
}

/**
 * Input of the SR MHD object of a GR MHD input.
 *
 * @param inp GR MHD input.
 * @return SR MHD input.
 */
static struct gkyl_wv_sr_mhd_inp
gr_mhd_sr_inp(const struct gkyl_wv_gr_mhd_inp *inp)
{
  return (struct gkyl_wv_sr_mhd_inp){
    .eos = inp->eos,
    .gas_gamma = inp->gas_gamma,
    .vdim = inp->vdim,
    .rp_type = gr_mhd_sr_rp(inp->rp_type),
    .divergence_constraint = inp->divergence_constraint,
    .glm_ch = inp->glm_ch,
    .glm_alpha = inp->glm_alpha,
    .glm_no_damping = inp->glm_no_damping,
    .use_gpu = inp->use_gpu,
  };
}

/**
 * Check the input of the GR MHD equation object (exits on an invalid input).
 *
 * @param inp Input parameters.
 */
static void
gr_mhd_check_inp(const struct gkyl_wv_gr_mhd_inp *inp)
{
  if (!(inp->rp_type == WV_GR_MHD_RP_HLLD || inp->rp_type == WV_GR_MHD_RP_HLL ||
        inp->rp_type == WV_GR_MHD_RP_LAX || inp->rp_type == WV_GR_MHD_RP_ROE)) {
    gkyl_exit("gkyl_wv_gr_mhd_inew: unknown Riemann solver.");
  }
  if (inp->eos == WV_SR_EULER_EOS_IDEAL && !(inp->gas_gamma > 1.0 && inp->gas_gamma <= 2.0)) {
    gkyl_exit("gkyl_wv_gr_mhd_inew: the ideal equation of state needs 1 < gas_gamma <= 2.");
  }
  if (inp->eos == WV_SR_EULER_EOS_SYNGE && !(inp->vdim >= 1 && inp->vdim <= 3)) {
    gkyl_exit("gkyl_wv_gr_mhd_inew: the Synge equation of state needs vdim = 1, 2 or 3.");
  }
  if (inp->divergence_constraint == GKYL_MHD_DIVB_EIGHT_WAVES) {
    gkyl_exit("gkyl_wv_gr_mhd_inew: GR MHD supports GLM cleaning or no divergence scheme.");
  }
  if (!(inp->glm_ch >= 0.0 && inp->glm_ch <= 1.0 && inp->glm_alpha >= 0.0)) {
    gkyl_exit("gkyl_wv_gr_mhd_inew: GLM needs 0 <= glm_ch <= 1 and glm_alpha >= 0.");
  }
}

void wv_sr_mhd_init(const struct gkyl_wv_sr_mhd_inp *inp, struct wv_sr_mhd *sr);

/**
 * Fill a GR MHD equation object from its input (shared with the device constructor).
 *
 * @param inp Input parameters.
 * @param gr GR MHD equation object.
 */
void
wv_gr_mhd_init(const struct gkyl_wv_gr_mhd_inp *inp, struct wv_gr_mhd *gr)
{
  struct gkyl_wv_sr_mhd_inp sr_inp = gr_mhd_sr_inp(inp);
  wv_sr_mhd_init(&sr_inp, &gr->sr);
  gr->sr.eqn.type = GKYL_EQN_GR_MHD;
  gr->sr.eqn.num_diag = 9;
  gr->rp_type = inp->rp_type;
  assert(inp->excision_bc != GKYL_WV_EXCISION_ABSORB);
  gr->excision_bc = inp->excision_bc;

  // Until the solver sets a face: the flat face of the coordinate basis.
  gr->face = gkyl_sr_mhd_frame_face_flat();
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
  gr_mhd_frame_from_triple(ex, ey, ez, &gr->frame);
}

struct gkyl_wv_eqn *
gkyl_wv_gr_mhd_inew(const struct gkyl_wv_gr_mhd_inp *inp)
{
  gr_mhd_check_inp(inp);
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_wv_gr_mhd_cu_dev_inew(inp);
  }
#endif
  struct wv_gr_mhd *gr = gkyl_malloc(sizeof(struct wv_gr_mhd));
  wv_gr_mhd_init(inp, gr);
  wv_gr_mhd_set_funcs(gr);
  GKYL_CLEAR_CU_ALLOC(gr->sr.eqn.flags);
  gr->sr.eqn.ref_count = gkyl_ref_count_init(gkyl_wv_gr_mhd_free);
  gr->sr.eqn.on_dev = &gr->sr.eqn; // CPU object points to itself.
  return &gr->sr.eqn;
}

enum gkyl_wv_gr_mhd_rp
gkyl_wv_gr_mhd_rp_type(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  return gr->rp_type;
}

enum gkyl_wv_excision_bc
gkyl_wv_gr_mhd_excision_bc(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  return gr->excision_bc;
}

void
gkyl_wv_gr_mhd_cons_vars(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_gr_metric_point *mp, double rho, double pr,
  const double vel[3], const double mag[3], double psi, double q[9]
)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  struct gr_mhd_frame frame;
  gr_mhd_frame_from_metric(mp, &frame);

  // Frame components of the vectors (index up): v^(a) = e^a_i v^i.
  double v[3], B[3], v2 = 0.0;
  for (int a = 0; a < 3; ++a) {
    v[a] = B[a] = 0.0;
    for (int i = 0; i < 3; ++i) {
      v[a] += frame.co[a][i] * vel[i];
      B[a] += frame.co[a][i] * mag[i];
    }
    v2 += v[a] * v[a];
  }
  double w = 1.0 / sqrt(1.0 - v2), u[3] = {w * v[0], w * v[1], w * v[2]};
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_prim_init(&gr->sr.eos, rho, pr / rho, u, B, &p);
  double ql[9];
  gkyl_sr_mhd_frame_cons(&p, B, psi, ql);
  gr_mhd_from_frame(&frame, ql, q);
  for (int i = 0; i < 9; ++i) {
    q[i] *= frame.sqrt_det;
  }
}

bool
gkyl_wv_gr_mhd_prim_vars(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_gr_metric_point *mp, const double q[9],
  double v[9]
)
{
  const struct wv_gr_mhd *gr = container_of(eqn, struct wv_gr_mhd, sr.eqn);
  struct gr_mhd_frame frame;
  gr_mhd_frame_from_metric(mp, &frame);
  double ql[9], rsq = 1.0 / frame.sqrt_det;
  gr_mhd_to_frame(&frame, q, ql);
  for (int i = 0; i < 9; ++i) {
    ql[i] *= rsq;
  }
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(&gr->sr.eos, ql, &p);
  v[0] = p.rho;
  v[1] = p.rho * p.theta;
  for (int i = 0; i < 3; ++i) {
    double vi = 0.0;
    for (int a = 0; a < 3; ++a) {
      vi += frame.e[a][i] * p.v[a];
    }
    v[2 + i] = vi;
    v[5 + i] = q[5 + i] * rsq;
  }
  v[8] = q[8] * rsq;
  return !p.corrected;
}

#ifndef GKYL_HAVE_CUDA
struct gkyl_wv_eqn *
gkyl_wv_gr_mhd_cu_dev_inew(const struct gkyl_wv_gr_mhd_inp *inp)
{
  assert(false);
  return 0;
}
#endif

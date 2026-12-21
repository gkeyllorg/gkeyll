#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_sr_mhd.h>
#include <gkyl_wv_sr_mhd_priv.h>

void
gkyl_wv_sr_mhd_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_wv_eqn *base = container_of(ref, struct gkyl_wv_eqn, ref_count);
  struct wv_sr_mhd *sr = container_of(base, struct wv_sr_mhd, eqn);
  if (gkyl_wv_eqn_is_cu_dev(base)) {
    gkyl_cu_free(container_of(base->on_dev, struct wv_sr_mhd, eqn));
    gkyl_cu_free(sr->synge_tables_dev);
  }
  gkyl_free(sr);
}

/**
 * Check the input of the SR MHD equation object (exits on an invalid input).
 *
 * @param inp Input parameters.
 */
static void
sr_mhd_check_inp(const struct gkyl_wv_sr_mhd_inp *inp)
{
  if (inp->eos == WV_SR_EULER_EOS_IDEAL && !(inp->gas_gamma > 1.0 && inp->gas_gamma <= 2.0)) {
    gkyl_exit("gkyl_wv_sr_mhd_inew: the ideal equation of state needs 1 < gas_gamma <= 2.");
  }
  if (inp->eos == WV_SR_EULER_EOS_SYNGE && !(inp->vdim >= 1 && inp->vdim <= 3)) {
    gkyl_exit("gkyl_wv_sr_mhd_inew: the Synge equation of state needs vdim = 1, 2 or 3.");
  }
  if (inp->divergence_constraint == GKYL_MHD_DIVB_EIGHT_WAVES) {
    gkyl_exit("gkyl_wv_sr_mhd_inew: SR MHD supports GLM cleaning or no divergence scheme.");
  }
  if (!(inp->glm_ch >= 0.0 && inp->glm_ch <= 1.0 && inp->glm_alpha >= 0.0)) {
    gkyl_exit("gkyl_wv_sr_mhd_inew: GLM needs 0 <= glm_ch <= 1 and glm_alpha >= 0.");
  }
}

/**
 * Fill an SR MHD equation object from its input (shared with the device constructor).
 *
 * @param inp Input parameters.
 * @param sr SR MHD equation object.
 */
void
wv_sr_mhd_init(const struct gkyl_wv_sr_mhd_inp *inp, struct wv_sr_mhd *sr)
{
  sr->eqn.type = GKYL_EQN_SR_MHD;
  sr->eqn.num_equations = GKYL_SR_MHD_FRAME_NUM_EQN;
  sr->eqn.num_waves = gkyl_sr_mhd_frame_num_waves(inp->rp_type);
  sr->eqn.num_diag = 10;
  sr->eqn.embed_geo = 0;

  sr->glm =
    wv_mhd_glm_init(inp->divergence_constraint, inp->glm_ch, inp->glm_alpha, inp->glm_no_damping);
  sr->eos = sr_euler_eos_init(inp->eos, inp->gas_gamma, inp->vdim);
  sr->eos_dev = sr->eos;
  sr->synge_tables_dev = 0;
  sr->rp_type = inp->rp_type;
  sr->eqn.flags = 0;
}

struct gkyl_wv_eqn *
gkyl_wv_sr_mhd_inew(const struct gkyl_wv_sr_mhd_inp *inp)
{
  sr_mhd_check_inp(inp);
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_wv_sr_mhd_cu_dev_inew(inp);
  }
#endif
  struct wv_sr_mhd *sr = gkyl_malloc(sizeof(struct wv_sr_mhd));
  wv_sr_mhd_init(inp, sr);
  wv_sr_mhd_set_funcs(sr);
  GKYL_CLEAR_CU_ALLOC(sr->eqn.flags);
  sr->eqn.ref_count = gkyl_ref_count_init(gkyl_wv_sr_mhd_free);
  sr->eqn.on_dev = &sr->eqn; // CPU object points to itself.
  return &sr->eqn;
}

enum gkyl_wv_sr_euler_eos
gkyl_wv_sr_mhd_eos_type(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_sr_mhd *sr = container_of(eqn, struct wv_sr_mhd, eqn);
  return sr->eos.type;
}

double
gkyl_wv_sr_mhd_gas_gamma(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_sr_mhd *sr = container_of(eqn, struct wv_sr_mhd, eqn);
  return sr->eos.gas_gamma;
}

int
gkyl_wv_sr_mhd_vdim(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_sr_mhd *sr = container_of(eqn, struct wv_sr_mhd, eqn);
  return sr->eos.vdim;
}

enum gkyl_wv_sr_mhd_rp
gkyl_wv_sr_mhd_rp_type(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_sr_mhd *sr = container_of(eqn, struct wv_sr_mhd, eqn);
  return sr->rp_type;
}

void
gkyl_wv_sr_mhd_cons_vars(
  const struct gkyl_wv_eqn *eqn, double rho, double theta, const double u[3], const double B[3],
  double psi, double q[9]
)
{
  const struct wv_sr_mhd *sr = container_of(eqn, struct wv_sr_mhd, eqn);
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_prim_init(&sr->eos, rho, theta, u, B, &p);
  gkyl_sr_mhd_frame_cons(&p, B, psi, q);
}

bool
gkyl_wv_sr_mhd_prim_vars(const struct gkyl_wv_eqn *eqn, const double q[9], double v[5])
{
  const struct wv_sr_mhd *sr = container_of(eqn, struct wv_sr_mhd, eqn);
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(&sr->eos, q, &p);
  v[0] = p.rho;
  v[1] = p.theta;
  v[2] = p.u[0];
  v[3] = p.u[1];
  v[4] = p.u[2];
  return !p.corrected;
}

#ifndef GKYL_HAVE_CUDA
struct gkyl_wv_eqn *
gkyl_wv_sr_mhd_cu_dev_inew(const struct gkyl_wv_sr_mhd_inp *inp)
{
  assert(false);
  return 0;
}
#endif

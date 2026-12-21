#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_mhd_priv.h>

void
gkyl_wv_mhd_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_wv_eqn *base = container_of(ref, struct gkyl_wv_eqn, ref_count);

  if (gkyl_wv_eqn_is_cu_dev(base)) {
    struct wv_mhd *mhd_dev = container_of(base->on_dev, struct wv_mhd, eqn);
    gkyl_cu_free(mhd_dev);
  }

  struct wv_mhd *mhd = container_of(base, struct wv_mhd, eqn);
  gkyl_free(mhd);
}

/**
 * Fill the host part of an MHD equation object from its input (shared with the device
 * constructor).
 *
 * @param inp Input parameters.
 * @param mhd MHD equation object.
 */
static void
mhd_init(const struct gkyl_wv_mhd_inp *inp, struct wv_mhd *mhd)
{
  assert(inp->gas_gamma > 1.0);
  assert(inp->glm_ch >= 0.0 && inp->glm_alpha >= 0.0);

  mhd->eqn.type = GKYL_EQN_MHD;
  mhd->eqn.num_equations = GKYL_MHD_FRAME_NUM_EQN;
  mhd->eqn.num_waves = gkyl_mhd_frame_num_waves(inp->rp_type);
  mhd->eqn.num_diag = 12;
  mhd->eqn.embed_geo = 0;

  mhd->gas_gamma = inp->gas_gamma;
  mhd->rp_type = inp->rp_type;
  mhd->glm = wv_mhd_glm_init(inp->divergence_constraint, inp->glm_ch, inp->glm_alpha);

  mhd->eqn.flags = 0;
  mhd->eqn.ref_count = gkyl_ref_count_init(gkyl_wv_mhd_free);
}

struct gkyl_wv_eqn *
gkyl_wv_mhd_inew(const struct gkyl_wv_mhd_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_wv_mhd_cu_dev_inew(inp);
  }
#endif
  struct wv_mhd *mhd = gkyl_malloc(sizeof(struct wv_mhd));
  mhd_init(inp, mhd);
  wv_mhd_set_funcs(mhd);
  GKYL_CLEAR_CU_ALLOC(mhd->eqn.flags);
  mhd->eqn.on_dev = &mhd->eqn; // CPU eqn obj points to itself
  return &mhd->eqn;
}

struct gkyl_wv_eqn *
gkyl_wv_mhd_new(double gas_gamma, bool use_gpu)
{
  return gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
    .gas_gamma = gas_gamma,
    .rp_type = WV_MHD_RP_ROE,
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_alpha = 0.4,
    .use_gpu = use_gpu,
  });
}

#ifndef GKYL_HAVE_CUDA
struct gkyl_wv_eqn *
gkyl_wv_mhd_cu_dev_inew(const struct gkyl_wv_mhd_inp *inp)
{
  assert(false);
  return 0;
}
#endif

double
gkyl_wv_mhd_gas_gamma(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  return mhd->gas_gamma;
}

enum gkyl_wv_mhd_rp
gkyl_wv_mhd_rp_type(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_mhd *mhd = container_of(eqn, struct wv_mhd, eqn);
  return mhd->rp_type;
}

bool
gkyl_wv_eqn_is_mhd(const struct gkyl_wv_eqn *eqn)
{
  return eqn->type == GKYL_EQN_MHD || eqn->type == GKYL_EQN_SR_MHD || eqn->type == GKYL_EQN_GR_MHD;
}

// The divergence scheme of any MHD equation object (struct wv_mhd_base).
static const struct wv_mhd_glm *
mhd_glm(const struct gkyl_wv_eqn *eqn)
{
  assert(gkyl_wv_eqn_is_mhd(eqn));
  return &container_of(eqn, struct wv_mhd_base, eqn)->glm;
}

enum gkyl_wv_mhd_div_constraint
gkyl_wv_mhd_divergence_constraint(const struct gkyl_wv_eqn *eqn)
{
  return mhd_glm(eqn)->divb;
}

double
gkyl_wv_mhd_glm_ch(const struct gkyl_wv_eqn *eqn)
{
  return mhd_glm(eqn)->ch;
}

bool
gkyl_wv_mhd_glm_ch_is_adaptive(const struct gkyl_wv_eqn *eqn)
{
  return mhd_glm(eqn)->ch_adaptive;
}

double
gkyl_wv_mhd_glm_alpha(const struct gkyl_wv_eqn *eqn)
{
  return mhd_glm(eqn)->alpha;
}

void
gkyl_wv_mhd_set_glm_ch(struct gkyl_wv_eqn *eqn, double glm_ch)
{
  assert(gkyl_wv_eqn_is_mhd(eqn));
  struct wv_mhd_base *mhd = container_of(eqn, struct wv_mhd_base, eqn);
  mhd->glm.ch = glm_ch;
  if (gkyl_wv_eqn_is_cu_dev(eqn)) {
    struct wv_mhd_base *mhd_dev = container_of(eqn->on_dev, struct wv_mhd_base, eqn);
    gkyl_cu_memcpy(&mhd_dev->glm.ch, &glm_ch, sizeof(double), GKYL_CU_MEMCPY_H2D);
  }
}

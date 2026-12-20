/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_mhd_priv.h>
}

#include <cassert>

// Set the device function pointers of the MHD equation object from a kernel (avoids
// cudaMemcpyFromSymbol).
__global__ static void
wv_mhd_set_cu_dev_ptrs(struct wv_mhd *mhd)
{
  wv_mhd_set_funcs(mhd);
}

struct gkyl_wv_eqn *
gkyl_wv_mhd_cu_dev_inew(const struct gkyl_wv_mhd_inp *inp)
{
  assert(inp->gas_gamma > 1.0);
  assert(inp->glm_ch >= 0.0 && inp->glm_alpha >= 0.0);

  struct wv_mhd *mhd = (struct wv_mhd *)gkyl_malloc(sizeof(struct wv_mhd));

  mhd->eqn.type = GKYL_EQN_MHD;
  mhd->eqn.num_equations = GKYL_MHD_FRAME_NUM_EQN;
  mhd->eqn.num_waves = gkyl_mhd_frame_num_waves(inp->rp_type);
  mhd->eqn.num_diag = 12;
  mhd->eqn.embed_geo = 0;

  mhd->gas_gamma = inp->gas_gamma;
  mhd->rp_type = inp->rp_type;
  mhd->glm = wv_mhd_glm_init(inp->divergence_constraint, inp->glm_ch, inp->glm_alpha);

  // The host copy holds host function pointers (for host-side diagnostics).
  wv_mhd_set_funcs(mhd);

  mhd->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(mhd->eqn.flags);
  mhd->eqn.ref_count = gkyl_ref_count_init(gkyl_wv_mhd_free);

  struct wv_mhd *mhd_cu = (struct wv_mhd *)gkyl_cu_malloc(sizeof(struct wv_mhd));
  gkyl_cu_memcpy(mhd_cu, mhd, sizeof(struct wv_mhd), GKYL_CU_MEMCPY_H2D);
  wv_mhd_set_cu_dev_ptrs<<<1, 1>>>(mhd_cu);

  mhd->eqn.on_dev = &mhd_cu->eqn;
  return &mhd->eqn;
}

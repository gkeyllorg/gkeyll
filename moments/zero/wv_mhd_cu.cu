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
  struct wv_mhd *mhd = (struct wv_mhd *)gkyl_malloc(sizeof(struct wv_mhd));
  wv_mhd_init(inp, mhd);

  // The host copy holds host function pointers (for host-side diagnostics).
  wv_mhd_set_funcs(mhd);
  GKYL_SET_CU_ALLOC(mhd->eqn.flags);

  struct wv_mhd *mhd_cu = (struct wv_mhd *)gkyl_cu_malloc(sizeof(struct wv_mhd));
  gkyl_cu_memcpy(mhd_cu, mhd, sizeof(struct wv_mhd), GKYL_CU_MEMCPY_H2D);
  wv_mhd_set_cu_dev_ptrs<<<1, 1>>>(mhd_cu);

  mhd->eqn.on_dev = &mhd_cu->eqn;
  return &mhd->eqn;
}

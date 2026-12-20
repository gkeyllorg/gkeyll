/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_sr_mhd.h>
#include <gkyl_wv_sr_mhd_priv.h>

void wv_sr_mhd_init(const struct gkyl_wv_sr_mhd_inp *inp, struct wv_sr_mhd *sr);
}

// Set the device function pointers of the SR MHD equation object from a kernel.
__global__ static void
wv_sr_mhd_set_cu_dev_ptrs(struct wv_sr_mhd *sr)
{
  wv_sr_mhd_set_funcs(sr);
}

struct gkyl_wv_eqn *
gkyl_wv_sr_mhd_cu_dev_inew(const struct gkyl_wv_sr_mhd_inp *inp)
{
  struct wv_sr_mhd *sr = (struct wv_sr_mhd *)gkyl_malloc(sizeof(struct wv_sr_mhd));
  wv_sr_mhd_init(inp, sr);
  sr->synge_tables_dev = gkyl_wv_sr_euler_eos_dev_new(&sr->eos, &sr->eos_dev);

  // The host copy holds host function pointers (for host-side diagnostics).
  wv_sr_mhd_set_funcs(sr);
  GKYL_SET_CU_ALLOC(sr->eqn.flags);
  sr->eqn.ref_count = gkyl_ref_count_init(gkyl_wv_sr_mhd_free);

  struct wv_sr_mhd sr_dev = *sr;
  sr_dev.eos = sr->eos_dev;
  struct wv_sr_mhd *sr_cu = (struct wv_sr_mhd *)gkyl_cu_malloc(sizeof(struct wv_sr_mhd));
  gkyl_cu_memcpy(sr_cu, &sr_dev, sizeof(struct wv_sr_mhd), GKYL_CU_MEMCPY_H2D);
  wv_sr_mhd_set_cu_dev_ptrs<<<1, 1>>>(sr_cu);

  sr->eqn.on_dev = &sr_cu->eqn;
  return &sr->eqn;
}

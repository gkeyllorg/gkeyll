/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_gr_mhd.h>
#include <gkyl_wv_gr_mhd_priv.h>

void wv_gr_mhd_init(const struct gkyl_wv_gr_mhd_inp *inp, struct wv_gr_mhd *gr);
}

// Set the device function pointers of the GR MHD equation object from a kernel.
__global__ static void
wv_gr_mhd_set_cu_dev_ptrs(struct wv_gr_mhd *gr)
{
  wv_gr_mhd_set_funcs(gr);
}

struct gkyl_wv_eqn *
gkyl_wv_gr_mhd_cu_dev_inew(const struct gkyl_wv_gr_mhd_inp *inp)
{
  struct wv_gr_mhd *gr = (struct wv_gr_mhd *)gkyl_malloc(sizeof(struct wv_gr_mhd));
  wv_gr_mhd_init(inp, gr);
  gr->sr.synge_tables_dev = gkyl_wv_sr_euler_eos_dev_new(&gr->sr.eos, &gr->sr.eos_dev);

  // The host copy holds host function pointers (for host-side diagnostics).
  wv_gr_mhd_set_funcs(gr);
  GKYL_SET_CU_ALLOC(gr->sr.eqn.flags);
  gr->sr.eqn.ref_count = gkyl_ref_count_init(gkyl_wv_gr_mhd_free);

  struct wv_gr_mhd gr_dev = *gr;
  gr_dev.sr.eos = gr->sr.eos_dev;
  struct wv_gr_mhd *gr_cu = (struct wv_gr_mhd *)gkyl_cu_malloc(sizeof(struct wv_gr_mhd));
  gkyl_cu_memcpy(gr_cu, &gr_dev, sizeof(struct wv_gr_mhd), GKYL_CU_MEMCPY_H2D);
  wv_gr_mhd_set_cu_dev_ptrs<<<1, 1>>>(gr_cu);

  gr->sr.eqn.on_dev = &gr_cu->sr.eqn;
  return &gr->sr.eqn;
}

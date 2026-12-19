/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_gr_euler_priv.h>
}

// Set the device wave functions of the device copy (taking their addresses on the device avoids
// cudaMemcpyFromSymbol).
__global__ static void
wv_gr_euler_set_cu_dev_ptrs(struct wv_gr_euler *gr_euler, enum gkyl_wv_gr_euler_rp rp_type)
{
  gr_euler_set_funcs(&gr_euler->sr.eqn, rp_type, gr_euler->excision_is_wall);
}

struct gkyl_wv_eqn *
gkyl_wv_gr_euler_cu_dev_new(struct wv_gr_euler *gr_euler)
{
  gr_euler->sr.synge_tables_dev =
    gkyl_wv_sr_euler_eos_dev_new(&gr_euler->sr.eos, &gr_euler->sr.eos_dev);
  GKYL_SET_CU_ALLOC(gr_euler->sr.eqn.flags);

  // The device copy has the equation of state whose tables are in device memory.
  struct wv_gr_euler gr_euler_dev = *gr_euler;
  gr_euler_dev.sr.eos = gr_euler->sr.eos_dev;
  struct wv_gr_euler *gr_euler_cu = (struct wv_gr_euler *)gkyl_cu_malloc(sizeof(*gr_euler_cu));
  gkyl_cu_memcpy(gr_euler_cu, &gr_euler_dev, sizeof(gr_euler_dev), GKYL_CU_MEMCPY_H2D);
  wv_gr_euler_set_cu_dev_ptrs<<<1, 1>>>(gr_euler_cu, gr_euler->rp_type);
  return &gr_euler_cu->sr.eqn;
}

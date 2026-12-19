/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>
#include <gkyl_wv_gr_ultra_rel_euler_priv.h>
}

// Set the device wave functions of the device copy (taking their addresses on the device avoids
// cudaMemcpyFromSymbol).
__global__ static void
wv_gr_ultra_rel_euler_set_cu_dev_ptrs(
  struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler, enum gkyl_wv_gr_ultra_rel_euler_rp rp_type
)
{
  gr_ultra_rel_euler_set_funcs(
    &gr_ultra_rel_euler->sr.eqn, rp_type, gr_ultra_rel_euler->excision_is_wall
  );
}

struct gkyl_wv_eqn *
gkyl_wv_gr_ultra_rel_euler_cu_dev_new(struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler)
{
  GKYL_SET_CU_ALLOC(gr_ultra_rel_euler->sr.eqn.flags);
  struct wv_gr_ultra_rel_euler *gr_ultra_rel_euler_cu =
    (struct wv_gr_ultra_rel_euler *)gkyl_cu_malloc(sizeof(*gr_ultra_rel_euler_cu));
  gkyl_cu_memcpy(
    gr_ultra_rel_euler_cu, gr_ultra_rel_euler, sizeof(*gr_ultra_rel_euler), GKYL_CU_MEMCPY_H2D
  );
  wv_gr_ultra_rel_euler_set_cu_dev_ptrs<<<1, 1>>>(
    gr_ultra_rel_euler_cu, gr_ultra_rel_euler->rp_type
  );
  return &gr_ultra_rel_euler_cu->sr.eqn;
}

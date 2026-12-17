/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_iso_euler.h>
#include <gkyl_wv_iso_euler_priv.h>
}

// Set the device wave functions of the device copy (taking their addresses on the device avoids
// cudaMemcpyFromSymbol).
__global__ static void
wv_iso_euler_set_cu_dev_ptrs(struct wv_iso_euler *iso_euler, enum gkyl_wv_iso_euler_rp rp_type)
{
  iso_euler_set_funcs(&iso_euler->eqn, rp_type);
}

struct gkyl_wv_eqn *
gkyl_wv_iso_euler_cu_dev_new(struct wv_iso_euler *iso_euler)
{
  GKYL_SET_CU_ALLOC(iso_euler->eqn.flags);
  struct wv_iso_euler *iso_euler_cu = (struct wv_iso_euler *)gkyl_cu_malloc(sizeof(*iso_euler_cu));
  gkyl_cu_memcpy(iso_euler_cu, iso_euler, sizeof(*iso_euler), GKYL_CU_MEMCPY_H2D);
  wv_iso_euler_set_cu_dev_ptrs<<<1, 1>>>(iso_euler_cu, iso_euler->rp_type);
  return &iso_euler_cu->eqn;
}

/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_ten_moment.h>
#include <gkyl_dg_ten_moment_priv.h>
#include <gkyl_util.h>
}

#include <cassert>

// CUDA kernel to set device pointers to the kernels and to the terms of the equation object.
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_ten_moment_set_cu_dev_ptrs(struct dg_ten_moment *tm)
{
  dg_ten_moment_set_kernels(tm);
}

struct gkyl_dg_eqn *
gkyl_dg_ten_moment_cu_dev_inew(const struct gkyl_dg_ten_moment_inp *inp)
{
  struct dg_ten_moment *tm = (struct dg_ten_moment *)gkyl_malloc(sizeof(struct dg_ten_moment));
  dg_ten_moment_setup(tm, inp);

  tm->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(tm->eqn.flags);

  // The device copy holds the device pointers of the arrays and of the arrays of the node geometry; the
  // host object keeps the handles it acquired.
  struct dg_ten_moment tm_dev = *tm;
  tm_dev.node_geom = 0;
  tm_dev.conf_flux_surf = tm->conf_flux_surf->on_dev;
  tm_dev.face_frame = tm->face_frame->on_dev;
  tm_dev.face_map = tm->face_map->on_dev;
  tm_dev.vol_map = tm->vol_map->on_dev;
  struct dg_ten_moment *tm_cu =
    (struct dg_ten_moment *)gkyl_cu_malloc(sizeof(struct dg_ten_moment));
  gkyl_cu_memcpy(tm_cu, &tm_dev, sizeof(struct dg_ten_moment), GKYL_CU_MEMCPY_H2D);

  dg_ten_moment_set_cu_dev_ptrs<<<1, 1>>>(tm_cu);

  tm->eqn.on_dev = &tm_cu->eqn;

  return &tm->eqn;
}

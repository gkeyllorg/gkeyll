/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_mhd.h>
#include <gkyl_dg_mhd_priv.h>
#include <gkyl_util.h>
}

#include <cassert>

// CUDA kernel to set device pointers to the kernels and to the terms of the equation object.
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_mhd_set_cu_dev_ptrs(struct dg_mhd *mhd)
{
  dg_mhd_set_kernels(mhd);
}

struct gkyl_dg_eqn *
gkyl_dg_mhd_cu_dev_inew(const struct gkyl_dg_mhd_inp *inp)
{
  struct dg_mhd *mhd = (struct dg_mhd *)gkyl_malloc(sizeof(struct dg_mhd));
  dg_mhd_setup(mhd, inp);

  mhd->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(mhd->eqn.flags);

  // The device copy holds the device pointers of the arrays and of the arrays of the node geometry; the
  // host object keeps the handles it acquired.
  struct dg_mhd mhd_dev = *mhd;
  mhd_dev.node_geom = 0;
  mhd_dev.conf_flux_surf = mhd->conf_flux_surf->on_dev;
  mhd_dev.face_frame = mhd->face_frame->on_dev;
  mhd_dev.face_map = mhd->face_map->on_dev;
  mhd_dev.vol_map = mhd->vol_map->on_dev;
  struct dg_mhd *mhd_cu = (struct dg_mhd *)gkyl_cu_malloc(sizeof(struct dg_mhd));
  gkyl_cu_memcpy(mhd_cu, &mhd_dev, sizeof(struct dg_mhd), GKYL_CU_MEMCPY_H2D);

  dg_mhd_set_cu_dev_ptrs<<<1, 1>>>(mhd_cu);

  mhd->eqn.on_dev = &mhd_cu->eqn;

  return &mhd->eqn;
}

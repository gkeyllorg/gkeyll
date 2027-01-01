/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_sr_mhd.h>
#include <gkyl_dg_sr_mhd_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_mhd_priv.h>
}

#include <cassert>

// CUDA kernel to set device pointers to the kernels and to the terms of the equation object.
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_sr_mhd_set_cu_dev_ptrs(struct dg_sr_mhd *sr_mhd)
{
  dg_sr_mhd_set_kernels(sr_mhd);
}

struct gkyl_dg_eqn *
gkyl_dg_sr_mhd_cu_dev_inew(const struct gkyl_dg_sr_mhd_inp *inp)
{
  struct dg_sr_mhd *sr_mhd = (struct dg_sr_mhd *)gkyl_malloc(sizeof(struct dg_sr_mhd));
  dg_sr_mhd_setup(sr_mhd, inp);

  sr_mhd->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(sr_mhd->eqn.flags);

  // The device copy holds the device pointers of the arrays and of the arrays of the node geometry; the
  // host object keeps the handles it acquired.
  struct dg_sr_mhd sr_mhd_dev = *sr_mhd;
  sr_mhd_dev.node_geom = 0;
  sr_mhd_dev.prim = sr_mhd->prim->on_dev;
  sr_mhd_dev.conf_flux_surf = sr_mhd->conf_flux_surf->on_dev;
  sr_mhd_dev.face_frame = sr_mhd->face_frame->on_dev;
  sr_mhd_dev.face_map = sr_mhd->face_map->on_dev;
  sr_mhd_dev.vol_map = sr_mhd->vol_map->on_dev;
  // The tables of the equation of state on the device.
  sr_mhd_dev.par.eos = container_of(inp->wv_eqn, struct wv_sr_mhd, eqn)->eos_dev;
  struct dg_sr_mhd *sr_mhd_cu = (struct dg_sr_mhd *)gkyl_cu_malloc(sizeof(struct dg_sr_mhd));
  gkyl_cu_memcpy(sr_mhd_cu, &sr_mhd_dev, sizeof(struct dg_sr_mhd), GKYL_CU_MEMCPY_H2D);

  dg_sr_mhd_set_cu_dev_ptrs<<<1, 1>>>(sr_mhd_cu);

  sr_mhd->eqn.on_dev = &sr_mhd_cu->eqn;

  return &sr_mhd->eqn;
}

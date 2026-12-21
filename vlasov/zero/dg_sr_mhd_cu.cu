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

// CUDA kernel to set device pointers to the kernels and to the volume and surface terms.
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_sr_mhd_set_cu_dev_ptrs(struct dg_sr_mhd *sr_mhd, int cdim)
{
  dg_sr_mhd_set_kernels(sr_mhd, cdim);
}

struct gkyl_dg_eqn *
gkyl_dg_sr_mhd_cu_dev_inew(const struct gkyl_dg_sr_mhd_inp *inp)
{
  struct dg_sr_mhd *sr_mhd = (struct dg_sr_mhd *)gkyl_malloc(sizeof(struct dg_sr_mhd));
  dg_sr_mhd_setup(sr_mhd, inp);
  sr_mhd->vol = 0;
  for (int d = 0; d < 3; ++d) {
    sr_mhd->surf[d] = 0;
    sr_mhd->flux_surf[d] = 0;
  }
  sr_mhd->eqn.vol_term = 0;
  sr_mhd->eqn.surf_term = 0;
  sr_mhd->eqn.face_flux_term = 0;
  sr_mhd->eqn.excision_face_flux_term = 0;

  sr_mhd->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(sr_mhd->eqn.flags);

  // The device copy holds the device pointers of the arrays; the host object keeps the handles
  // it acquired.
  struct dg_sr_mhd sr_mhd_dev = *sr_mhd;
  sr_mhd_dev.prim = sr_mhd->prim->on_dev;
  sr_mhd_dev.conf_flux_surf = sr_mhd->conf_flux_surf->on_dev;
  sr_mhd_dev.jacob_pos = sr_mhd->jacob_pos->on_dev;
  sr_mhd_dev.pos_map = 0;
  sr_mhd_dev.geom = sr_mhd->geom->on_dev;
  // The tables of the equation of state on the device.
  sr_mhd_dev.par.eos = container_of(inp->wv_eqn, struct wv_sr_mhd, eqn)->eos_dev;
  struct dg_sr_mhd *sr_mhd_cu = (struct dg_sr_mhd *)gkyl_cu_malloc(sizeof(struct dg_sr_mhd));
  gkyl_cu_memcpy(sr_mhd_cu, &sr_mhd_dev, sizeof(struct dg_sr_mhd), GKYL_CU_MEMCPY_H2D);

  dg_sr_mhd_set_cu_dev_ptrs<<<1, 1>>>(sr_mhd_cu, inp->cbasis->ndim);

  sr_mhd->eqn.on_dev = &sr_mhd_cu->eqn;

  return &sr_mhd->eqn;
}

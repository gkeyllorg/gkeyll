/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_mhd.h>
#include <gkyl_dg_mhd_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_mhd_priv.h>
}

#include <cassert>

// CUDA kernel to set device pointers to the kernels and to the volume and surface terms.
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_mhd_set_cu_dev_ptrs(struct dg_mhd *mhd, int cdim)
{
  dg_mhd_set_kernels(mhd, cdim);
}

struct gkyl_dg_eqn *
gkyl_dg_mhd_cu_dev_inew(const struct gkyl_dg_mhd_inp *inp)
{
  struct dg_mhd *mhd = (struct dg_mhd *)gkyl_malloc(sizeof(struct dg_mhd));
  dg_mhd_setup(mhd, inp);
  mhd->vol = 0;
  for (int d = 0; d < 3; ++d) {
    mhd->surf[d] = 0;
    mhd->flux_surf[d] = 0;
  }
  mhd->eqn.vol_term = 0;
  mhd->eqn.surf_term = 0;
  mhd->eqn.face_flux_term = 0;
  mhd->eqn.excision_face_flux_term = 0;

  mhd->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(mhd->eqn.flags);

  // The device copy holds the device pointers of the arrays; the host object keeps the handles
  // it acquired.
  struct dg_mhd mhd_dev = *mhd;
  mhd_dev.conf_flux_surf = mhd->conf_flux_surf->on_dev;
  mhd_dev.jacob_pos = mhd->jacob_pos->on_dev;
  mhd_dev.pos_map = 0;
  mhd_dev.geom = mhd->geom->on_dev;
  // The tables of the equation of state on the device (SR MHD).
  if (mhd->kind == DG_MHD_SR) {
    mhd_dev.par.eos = container_of(inp->wv_eqn, struct wv_sr_mhd, eqn)->eos_dev;
  }
  struct dg_mhd *mhd_cu = (struct dg_mhd *)gkyl_cu_malloc(sizeof(struct dg_mhd));
  gkyl_cu_memcpy(mhd_cu, &mhd_dev, sizeof(struct dg_mhd), GKYL_CU_MEMCPY_H2D);

  dg_mhd_set_cu_dev_ptrs<<<1, 1>>>(mhd_cu, inp->cbasis->ndim);

  mhd->eqn.on_dev = &mhd_cu->eqn;

  return &mhd->eqn;
}

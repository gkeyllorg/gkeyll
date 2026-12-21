/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_sr_ultra_rel_euler.h>
#include <gkyl_dg_sr_ultra_rel_euler_priv.h>
#include <gkyl_util.h>
}

#include <cassert>

// CUDA kernel to set device pointers to the kernels and to the volume and surface terms.
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_sr_ultra_rel_euler_set_cu_dev_ptrs(struct dg_sr_ultra_rel_euler *sr_ultra_rel_euler, int cdim)
{
  sr_ultra_rel_euler->vol = dg_sr_ultra_rel_euler_vol_kernels.kernels[cdim - 1];
  for (int d = 0; d < cdim; ++d) {
    sr_ultra_rel_euler->surf[d] = dg_sr_ultra_rel_euler_surf_kernels[d].kernels[cdim - 1];
  }
  sr_ultra_rel_euler->eqn.vol_term = dg_sr_ultra_rel_euler_vol;
  sr_ultra_rel_euler->eqn.surf_term = dg_sr_ultra_rel_euler_surf;
  dg_sr_ultra_rel_euler_set_face_flux(sr_ultra_rel_euler, cdim);
}

struct gkyl_dg_eqn *
gkyl_dg_sr_ultra_rel_euler_cu_dev_inew(const struct gkyl_dg_sr_ultra_rel_euler_inp *inp)
{
  struct dg_sr_ultra_rel_euler *sr_ultra_rel_euler =
    (struct dg_sr_ultra_rel_euler *)gkyl_malloc(sizeof(struct dg_sr_ultra_rel_euler));
  dg_sr_ultra_rel_euler_setup(sr_ultra_rel_euler, inp);
  sr_ultra_rel_euler->vol = 0;
  for (int d = 0; d < 3; ++d) {
    sr_ultra_rel_euler->surf[d] = 0;
  }
  sr_ultra_rel_euler->eqn.vol_term = 0;
  sr_ultra_rel_euler->eqn.surf_term = 0;
  sr_ultra_rel_euler->eqn.face_flux_term = 0;
  sr_ultra_rel_euler->eqn.excision_face_flux_term = 0;

  sr_ultra_rel_euler->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(sr_ultra_rel_euler->eqn.flags);

  // The device copy holds the device pointers of the arrays; the host object keeps the handles
  // it acquired.
  struct dg_sr_ultra_rel_euler sr_ultra_rel_euler_dev = *sr_ultra_rel_euler;
  sr_ultra_rel_euler_dev.prim = sr_ultra_rel_euler->prim->on_dev;
  sr_ultra_rel_euler_dev.conf_flux_surf = sr_ultra_rel_euler->conf_flux_surf->on_dev;
  sr_ultra_rel_euler_dev.jacob_pos = sr_ultra_rel_euler->jacob_pos->on_dev;
  sr_ultra_rel_euler_dev.pos_map = 0;
  sr_ultra_rel_euler_dev.geom = sr_ultra_rel_euler->geom->on_dev;
  struct dg_sr_ultra_rel_euler *sr_ultra_rel_euler_cu =
    (struct dg_sr_ultra_rel_euler *)gkyl_cu_malloc(sizeof(struct dg_sr_ultra_rel_euler));
  gkyl_cu_memcpy(
    sr_ultra_rel_euler_cu, &sr_ultra_rel_euler_dev, sizeof(struct dg_sr_ultra_rel_euler),
    GKYL_CU_MEMCPY_H2D
  );

  dg_sr_ultra_rel_euler_set_cu_dev_ptrs<<<1, 1>>>(sr_ultra_rel_euler_cu, inp->cbasis->ndim);

  sr_ultra_rel_euler->eqn.on_dev = &sr_ultra_rel_euler_cu->eqn;

  return &sr_ultra_rel_euler->eqn;
}

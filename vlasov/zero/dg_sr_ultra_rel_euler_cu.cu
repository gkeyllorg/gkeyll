/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_sr_ultra_rel_euler.h>
#include <gkyl_dg_sr_ultra_rel_euler_priv.h>
#include <gkyl_util.h>
}

#include <cassert>

// CUDA kernel to set device pointers to the kernels and to the terms of the equation object.
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_sr_ultra_rel_euler_set_cu_dev_ptrs(struct dg_sr_ultra_rel_euler *sr_ultra_rel_euler)
{
  dg_sr_ultra_rel_euler_set_kernels(sr_ultra_rel_euler);
}

struct gkyl_dg_eqn *
gkyl_dg_sr_ultra_rel_euler_cu_dev_inew(const struct gkyl_dg_sr_ultra_rel_euler_inp *inp)
{
  struct dg_sr_ultra_rel_euler *sr_ultra_rel_euler =
    (struct dg_sr_ultra_rel_euler *)gkyl_malloc(sizeof(struct dg_sr_ultra_rel_euler));
  dg_sr_ultra_rel_euler_setup(sr_ultra_rel_euler, inp);

  sr_ultra_rel_euler->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(sr_ultra_rel_euler->eqn.flags);

  // The device copy holds the device pointers of the arrays and of the arrays of the node geometry; the
  // host object keeps the handles it acquired.
  struct dg_sr_ultra_rel_euler sr_ultra_rel_euler_dev = *sr_ultra_rel_euler;
  sr_ultra_rel_euler_dev.node_geom = 0;
  sr_ultra_rel_euler_dev.prim = sr_ultra_rel_euler->prim->on_dev;
  sr_ultra_rel_euler_dev.conf_flux_surf = sr_ultra_rel_euler->conf_flux_surf->on_dev;
  sr_ultra_rel_euler_dev.face_frame = sr_ultra_rel_euler->face_frame->on_dev;
  sr_ultra_rel_euler_dev.face_map = sr_ultra_rel_euler->face_map->on_dev;
  sr_ultra_rel_euler_dev.vol_map = sr_ultra_rel_euler->vol_map->on_dev;
  struct dg_sr_ultra_rel_euler *sr_ultra_rel_euler_cu =
    (struct dg_sr_ultra_rel_euler *)gkyl_cu_malloc(sizeof(struct dg_sr_ultra_rel_euler));
  gkyl_cu_memcpy(
    sr_ultra_rel_euler_cu, &sr_ultra_rel_euler_dev, sizeof(struct dg_sr_ultra_rel_euler),
    GKYL_CU_MEMCPY_H2D
  );

  dg_sr_ultra_rel_euler_set_cu_dev_ptrs<<<1, 1>>>(sr_ultra_rel_euler_cu);

  sr_ultra_rel_euler->eqn.on_dev = &sr_ultra_rel_euler_cu->eqn;

  return &sr_ultra_rel_euler->eqn;
}

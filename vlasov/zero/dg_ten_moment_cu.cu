/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_ten_moment.h>
#include <gkyl_dg_ten_moment_priv.h>
#include <gkyl_util.h>
}

#include <cassert>

// CUDA kernel to set device pointers to the kernels and to the volume and surface terms.
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_ten_moment_set_cu_dev_ptrs(struct dg_ten_moment *tm, int cdim)
{
  dg_ten_moment_set_kernels(tm, cdim);
}

struct gkyl_dg_eqn *
gkyl_dg_ten_moment_cu_dev_inew(const struct gkyl_dg_ten_moment_inp *inp)
{
  struct dg_ten_moment *tm = (struct dg_ten_moment *)gkyl_malloc(sizeof(struct dg_ten_moment));
  dg_ten_moment_setup(tm, inp);
  tm->vol = 0;
  for (int d = 0; d < 3; ++d) {
    tm->surf[d] = 0;
    tm->flux_surf[d] = 0;
  }
  tm->eqn.vol_term = 0;
  tm->eqn.surf_term = 0;
  tm->eqn.face_flux_term = 0;
  tm->eqn.excision_face_flux_term = 0;

  tm->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(tm->eqn.flags);

  // The device copy holds the device pointers of the arrays; the host object keeps the handles
  // it acquired.
  struct dg_ten_moment tm_dev = *tm;
  tm_dev.conf_flux_surf = tm->conf_flux_surf->on_dev;
  tm_dev.jacob_pos = tm->jacob_pos->on_dev;
  tm_dev.pos_map = 0;
  tm_dev.geom = tm->geom->on_dev;
  struct dg_ten_moment *tm_cu =
    (struct dg_ten_moment *)gkyl_cu_malloc(sizeof(struct dg_ten_moment));
  gkyl_cu_memcpy(tm_cu, &tm_dev, sizeof(struct dg_ten_moment), GKYL_CU_MEMCPY_H2D);

  dg_ten_moment_set_cu_dev_ptrs<<<1, 1>>>(tm_cu, inp->cbasis->ndim);

  tm->eqn.on_dev = &tm_cu->eqn;

  return &tm->eqn;
}

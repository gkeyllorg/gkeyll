/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_gr_euler.h>
#include <gkyl_dg_gr_euler_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_euler_priv.h>
}

#include <cassert>

__global__ static void
dg_gr_euler_set_cu_dev_ptrs(struct dg_gr_euler *gr_euler)
{
  dg_gr_euler_set_kernels(gr_euler);
}

struct gkyl_dg_eqn *
gkyl_dg_gr_euler_cu_dev_inew(const struct gkyl_dg_gr_euler_inp *inp)
{
  struct dg_gr_euler *gr_euler = (struct dg_gr_euler *)gkyl_malloc(sizeof(struct dg_gr_euler));
  dg_gr_euler_setup(gr_euler, inp);

  gr_euler->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(gr_euler->eqn.flags);

  // The device copy holds the device pointers of the arrays and the equation of state of the
  // device copy of the equation object (its tables in device memory).
  assert(gkyl_wv_eqn_is_cu_dev(inp->wv_eqn));
  struct dg_gr_euler gr_euler_dev = *gr_euler;
  if (gr_euler->sys == 0) {
    gr_euler_dev.par.eos = container_of(inp->wv_eqn, struct wv_gr_euler, sr.eqn)->sr.eos_dev;
  }
  gr_euler_dev.face_frame = gr_euler->face_frame->on_dev;
  gr_euler_dev.face_map = gr_euler->face_map->on_dev;
  gr_euler_dev.vol_gr_geom = gr_euler->vol_gr_geom->on_dev;
  gr_euler_dev.vol_map = gr_euler->vol_map->on_dev;
  gr_euler_dev.press_fac = gr_euler->press_fac->on_dev;
  gr_euler_dev.prim = gr_euler->prim->on_dev;
  gr_euler_dev.conf_flux_surf = gr_euler->conf_flux_surf->on_dev;

  struct dg_gr_euler *gr_euler_cu =
    (struct dg_gr_euler *)gkyl_cu_malloc(sizeof(struct dg_gr_euler));
  gkyl_cu_memcpy(gr_euler_cu, &gr_euler_dev, sizeof(struct dg_gr_euler), GKYL_CU_MEMCPY_H2D);
  dg_gr_euler_set_cu_dev_ptrs<<<1, 1>>>(gr_euler_cu);

  gr_euler->eqn.on_dev = &gr_euler_cu->eqn;
  return &gr_euler->eqn;
}

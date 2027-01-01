/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_gr_mhd.h>
#include <gkyl_dg_gr_mhd_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_gr_mhd_priv.h>
}

#include <cassert>

__global__ static void
dg_gr_mhd_set_cu_dev_ptrs(struct dg_gr_mhd *gr_mhd)
{
  dg_gr_mhd_set_kernels(gr_mhd);
}

struct gkyl_dg_eqn *
gkyl_dg_gr_mhd_cu_dev_inew(const struct gkyl_dg_gr_mhd_inp *inp)
{
  struct dg_gr_mhd *gr_mhd = (struct dg_gr_mhd *)gkyl_malloc(sizeof(struct dg_gr_mhd));
  dg_gr_mhd_setup(gr_mhd, inp);
  gr_mhd->vol = 0;
  for (int d = 0; d < 3; ++d) {
    gr_mhd->surf[d] = 0;
    gr_mhd->flux_surf[d] = 0;
    gr_mhd->edge_flux_surf[d] = 0;
  }
  gr_mhd->eqn.vol_term = 0;
  gr_mhd->eqn.surf_term = 0;
  gr_mhd->eqn.face_flux_term = 0;
  gr_mhd->eqn.excision_face_flux_term = 0;
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    gr_mhd->eqn.boundary_face_flux_term[e] = 0;
  }

  gr_mhd->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(gr_mhd->eqn.flags);

  // The device copy holds the device pointers of the arrays and the equation of state of the
  // device copy of the equation object (its tables in device memory).
  assert(gkyl_wv_eqn_is_cu_dev(inp->wv_eqn));
  struct dg_gr_mhd gr_mhd_dev = *gr_mhd;
  gr_mhd_dev.par.eos = container_of(inp->wv_eqn, struct wv_gr_mhd, sr.eqn)->sr.eos_dev;
  gr_mhd_dev.face_frame = gr_mhd->face_frame->on_dev;
  gr_mhd_dev.face_map = gr_mhd->face_map->on_dev;
  gr_mhd_dev.vol_gr_geom = gr_mhd->vol_gr_geom->on_dev;
  gr_mhd_dev.vol_map = gr_mhd->vol_map->on_dev;
  gr_mhd_dev.press_fac = gr_mhd->press_fac->on_dev;
  gr_mhd_dev.prim = gr_mhd->prim->on_dev;
  gr_mhd_dev.conf_flux_surf = gr_mhd->conf_flux_surf->on_dev;

  struct dg_gr_mhd *gr_mhd_cu = (struct dg_gr_mhd *)gkyl_cu_malloc(sizeof(struct dg_gr_mhd));
  gkyl_cu_memcpy(gr_mhd_cu, &gr_mhd_dev, sizeof(struct dg_gr_mhd), GKYL_CU_MEMCPY_H2D);
  dg_gr_mhd_set_cu_dev_ptrs<<<1, 1>>>(gr_mhd_cu);

  gr_mhd->eqn.on_dev = &gr_mhd_cu->eqn;
  return &gr_mhd->eqn;
}

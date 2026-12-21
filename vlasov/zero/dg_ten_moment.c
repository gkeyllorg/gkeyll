#include <assert.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_ten_moment.h>
#include <gkyl_dg_ten_moment_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_ten_moment.h>

void
gkyl_dg_ten_moment_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_eqn *base = container_of(ref, struct gkyl_dg_eqn, ref_count);
  struct dg_ten_moment *tm = container_of(base, struct dg_ten_moment, eqn);
  gkyl_array_release(tm->conf_flux_surf);
  gkyl_vlasov_position_map_release(tm->pos_map);
  gkyl_wave_geom_release(tm->geom);
  if (gkyl_dg_eqn_is_cu_dev(base)) {
    // free inner on_dev object
    gkyl_cu_free(container_of(base->on_dev, struct dg_ten_moment, eqn));
  }
  gkyl_free(tm);
}

void
dg_ten_moment_setup(struct dg_ten_moment *tm, const struct gkyl_dg_ten_moment_inp *inp)
{
  const struct gkyl_wv_eqn *wv = inp->wv_eqn;
  assert(wv->type == GKYL_EQN_TEN_MOMENT);
  assert(inp->cbasis->poly_order == 1);
  assert(
    inp->cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
    inp->cbasis->b_type == GKYL_BASIS_MODAL_TENSOR
  );
  assert(inp->pos_map && inp->conf_flux_surf && inp->geom);
  int cdim = inp->cbasis->ndim;

  tm->eqn.num_equations = wv->num_equations;
  tm->conf_range = *inp->conf_range;
  tm->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  tm->num_surf = cdim == 1 ? 1 : inp->cbasis->num_basis / 2;
  tm->pos_map = gkyl_vlasov_position_map_acquire(inp->pos_map);
  tm->jacob_pos = inp->pos_map->jacob_pos; // Borrowed; kept alive by the acquired pos_map.
  tm->eqn.boundary_surf_term = 0;
  tm->eqn.num_face_flux = tm->eqn.num_equations * tm->num_surf;
  memset(&tm->par, 0, sizeof(tm->par));
  tm->par.rp_type = gkyl_wv_ten_moment_rp_type(wv);
  tm->geom = gkyl_wave_geom_acquire(inp->geom);
  tm->eqn.ref_count = gkyl_ref_count_init(gkyl_dg_ten_moment_free);
}

struct gkyl_dg_eqn *
gkyl_dg_ten_moment_inew(const struct gkyl_dg_ten_moment_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_ten_moment_cu_dev_inew(inp);
  }
#endif

  struct dg_ten_moment *tm = gkyl_malloc(sizeof(struct dg_ten_moment));
  dg_ten_moment_setup(tm, inp);
  dg_ten_moment_set_kernels(tm, inp->cbasis->ndim);
  assert(tm->vol);

  tm->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(tm->eqn.flags);
  tm->eqn.on_dev = &tm->eqn; // CPU eqn obj points to itself

  return &tm->eqn;
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_eqn *
gkyl_dg_ten_moment_cu_dev_inew(const struct gkyl_dg_ten_moment_inp *inp)
{
  assert(false);
  return 0;
}

#endif

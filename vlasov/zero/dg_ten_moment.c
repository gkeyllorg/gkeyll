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
  gkyl_dg_metric_records_release(tm->records);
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
  assert(inp->conf_flux_surf && inp->records);
  int cdim = inp->cbasis->ndim;
  tm->cdim = cdim;

  tm->eqn.num_equations = wv->num_equations;
  tm->conf_range = *inp->conf_range;
  tm->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  tm->num_surf = cdim == 1 ? 1 : inp->cbasis->num_basis / 2;
  tm->eqn.num_face_flux = tm->eqn.num_equations * tm->num_surf;
  tm->par = (gkyl_ten_moment_inp){.rp_type = gkyl_wv_ten_moment_rp_type(wv)};

  // The records of the geometry at the nodes of the kernels, 2 per direction, with the Cartesian
  // components of the momentum and of the second moment (no chart).
  const struct gkyl_dg_metric_records *records = inp->records;
  assert(records->cdim == cdim && records->num_quad == inp->cbasis->poly_order + 1);
  // The kernels read as many nodes per direction of a face as in the volume.
  assert(records->num_surf_quad == records->num_quad);
  assert(records->chart_src == 0);
  tm->records = gkyl_dg_metric_records_acquire(records);
  tm->face_frame = records->face;
  tm->face_map = records->face_map;
  tm->vol_map = records->vol_map;
  tm->stride = records->stride;
  tm->map_stride = records->map_stride;
  tm->num_surf_nodes = records->num_surf_nodes;

  // Flux boundary conditions of the edges: copy and reflecting edges.
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    tm->bc[e] = GKYL_DG_FLUID_FLUX_BC_NONE;
    tm->ext_side[e] = 1;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    enum gkyl_dg_fluid_flux_bc bc = inp->bc[e];
    assert(
      bc == GKYL_DG_FLUID_FLUX_BC_NONE || bc == GKYL_DG_FLUID_FLUX_BC_COPY ||
      bc == GKYL_DG_FLUID_FLUX_BC_REFLECT
    );
    tm->bc[e] = bc;
    // The exterior state of a copy is the trace on the face of the cell opposite to the edge.
    int edge = e < cdim ? -1 : 1;
    tm->ext_side[e] = bc == GKYL_DG_FLUID_FLUX_BC_REFLECT ? edge : -edge;
  }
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
  dg_ten_moment_set_kernels(tm);
  for (int d = 0; d < tm->cdim; ++d) {
    assert(tm->surf[d]);
  }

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

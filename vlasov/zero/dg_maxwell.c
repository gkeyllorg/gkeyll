#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_maxwell.h>
#include <gkyl_dg_maxwell_priv.h>
#include <gkyl_util.h>

void
gkyl_maxwell_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_eqn *base = container_of(ref, struct gkyl_dg_eqn, ref_count);

  if (gkyl_dg_eqn_is_cu_dev(base)) {
    // free inner on_dev object
    struct dg_maxwell *maxwell = container_of(base->on_dev, struct dg_maxwell, eqn);
    gkyl_cu_free(maxwell);
  }

  struct dg_maxwell *maxwell = container_of(base, struct dg_maxwell, eqn);

  gkyl_array_release(maxwell->conf_flux_surf);
  gkyl_dg_metric_records_release(maxwell->records);

  gkyl_free(maxwell);
}

struct gkyl_dg_eqn *
gkyl_dg_maxwell_inew(const struct gkyl_dg_maxwell_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_maxwell_cu_dev_inew(inp);
  }
#endif
  struct dg_maxwell *maxwell = gkyl_malloc(sizeof(struct dg_maxwell));

  int cdim = inp->cbasis->ndim;
  int poly_order = inp->cbasis->poly_order;

  // Configuration-space range for indexing the face fluxes and the position-map Jacobian. The
  // Jacobian (borrowed) is the per-conf-cell J of the C^0 linear position map. It is required:
  // callers without a nonuniform position map pass an identity position map's Jacobian (J = 1 at
  // every quadrature point), which keeps the kernels bit-identical to the uniform-grid case.
  assert(inp->crange);
  maxwell->crange = *inp->crange;
  assert(inp->jacob_pos);
  maxwell->jacob_pos = inp->jacob_pos;
  maxwell->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);

  maxwell->records = gkyl_dg_metric_records_acquire(inp->records);
  maxwell->metric_vol = inp->records->vol;
  maxwell->metric_stride = inp->records->stride;
  maxwell->vol_map = inp->records->vol_map;
  maxwell->map_stride = inp->records->map_stride;

  maxwell->eqn.num_equations = 8;
  // GR Maxwell is written in units of the speed of light.
  if (inp->field_id == GKYL_FIELD_GR_D_B) {
    assert(fabs(inp->lightSpeed - 1.0) < 1e-12);
  }
  // The volume terms read the speed of light and the correction speeds.
  gkyl_maxwell_inp maxwell_data = {
    .c = inp->lightSpeed,
    .chi = inp->elcErrorSpeedFactor,
    .gamma = inp->mgnErrorSpeedFactor,
  };
  maxwell->maxwell_data = maxwell_data;

  dg_maxwell_set_kernels(maxwell, inp->cbasis->b_type, cdim, poly_order);

  maxwell->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(maxwell->eqn.flags);
  maxwell->eqn.ref_count = gkyl_ref_count_init(gkyl_maxwell_free);
  maxwell->eqn.on_dev = &maxwell->eqn; // CPU eqn obj points to itself

  return &maxwell->eqn;
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_eqn *
gkyl_dg_maxwell_cu_dev_inew(const struct gkyl_dg_maxwell_inp *inp)
{
  assert(false);
  return 0;
}

#endif

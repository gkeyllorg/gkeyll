/* -*- c++ -*- */

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_maxwell.h>
#include <gkyl_dg_maxwell_priv.h>
}

#include <cassert>

// CUDA kernel to set the device pointers of the volume and surface kernels.
__global__ void static dg_maxwell_set_cu_dev_ptrs(
  struct dg_maxwell *maxwell, enum gkyl_basis_type b_type, int cdim, int poly_order, bool is_mapped
)
{
  dg_maxwell_set_kernels(maxwell, b_type, cdim, poly_order, is_mapped);
}

struct gkyl_dg_eqn *
gkyl_dg_maxwell_cu_dev_inew(const struct gkyl_dg_maxwell_inp *inp)
{
  struct dg_maxwell *maxwell = (struct dg_maxwell *)gkyl_malloc(sizeof(struct dg_maxwell));

  // set basic parameters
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

  maxwell->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(maxwell->eqn.flags);
  maxwell->eqn.ref_count = gkyl_ref_count_init(gkyl_maxwell_free);

  // Configuration-space range for indexing the face fluxes and the position-map Jacobian (device
  // array). The Jacobian is required: callers without a nonuniform position map pass an identity
  // position map's Jacobian (J = 1 at every quadrature point), which keeps the kernels
  // bit-identical to the uniform-grid case.
  assert(inp->crange);
  maxwell->crange = *inp->crange;
  assert(inp->jacob_pos);
  maxwell->jacob_pos = inp->jacob_pos->on_dev;
  struct gkyl_array *conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  maxwell->conf_flux_surf = conf_flux_surf->on_dev;

  // Records of the geometry (device arrays): the metric and the terms of the map at the volume
  // nodes.
  maxwell->records = gkyl_dg_metric_records_acquire(inp->records);
  maxwell->metric_vol = inp->records->vol->on_dev;
  maxwell->metric_stride = inp->records->stride;
  maxwell->vol_map = inp->records->vol_map->on_dev;

  // copy the host struct to device struct
  struct dg_maxwell *maxwell_cu = (struct dg_maxwell *)gkyl_cu_malloc(sizeof(struct dg_maxwell));
  gkyl_cu_memcpy(maxwell_cu, maxwell, sizeof(struct dg_maxwell), GKYL_CU_MEMCPY_H2D);
  dg_maxwell_set_cu_dev_ptrs<<<1, 1>>>(
    maxwell_cu, inp->cbasis->b_type, inp->cbasis->ndim, inp->cbasis->poly_order,
    inp->records->is_mapped
  );

  // set parent on_dev pointer
  maxwell->eqn.on_dev = &maxwell_cu->eqn;

  // Host-side equation object should store host pointers.
  maxwell->conf_flux_surf = conf_flux_surf;
  maxwell->metric_vol = inp->records->vol;
  maxwell->vol_map = inp->records->vol_map;

  return &maxwell->eqn;
}

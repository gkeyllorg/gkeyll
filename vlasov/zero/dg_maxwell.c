#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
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
  if (maxwell->is_gr) {
    gkyl_surf_and_vol_node_arrays_release(maxwell->lapse);
    gkyl_surf_and_vol_node_arrays_release(maxwell->shift);
    gkyl_surf_and_vol_node_arrays_release(maxwell->h_ij);
    gkyl_surf_and_vol_node_arrays_release(maxwell->h_ij_inv);
    gkyl_surf_and_vol_node_arrays_release(maxwell->det_h);
  }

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

  maxwell->is_gr = inp->field_id == GKYL_FIELD_GR_D_B;
  if (maxwell->is_gr) {
    maxwell->lapse = gkyl_surf_and_vol_node_arrays_acquire(inp->lapse);
    maxwell->shift = gkyl_surf_and_vol_node_arrays_acquire(inp->shift);
    maxwell->h_ij = gkyl_surf_and_vol_node_arrays_acquire(inp->h_ij);
    maxwell->h_ij_inv = gkyl_surf_and_vol_node_arrays_acquire(inp->h_ij_inv);
    maxwell->det_h = gkyl_surf_and_vol_node_arrays_acquire(inp->det_h);
  }

  maxwell->eqn.num_equations = 8;
  if (maxwell->is_gr) {
    assert(fabs(inp->lightSpeed - 1.0) < 1e-12);
  }
  maxwell->maxwell_data.c = inp->lightSpeed;
  maxwell->maxwell_data.chi = inp->elcErrorSpeedFactor;
  maxwell->maxwell_data.gamma = inp->mgnErrorSpeedFactor;
  maxwell->gr_maxwell_data.chi = inp->elcErrorSpeedFactor;
  maxwell->gr_maxwell_data.gamma = inp->mgnErrorSpeedFactor;
  maxwell->gr_maxwell_data.K_phi = 0.0;
  maxwell->gr_maxwell_data.K_psi = 0.0;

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

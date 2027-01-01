// Private header: not for direct use
#pragma once

#include <assert.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_dg_pkpm_map_grad_priv.h>
#include <gkyl_maxwell_kernels.h>
#include <gkyl_pkpm_vars_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

typedef int (*pkpm_bvar_t)(const double *em, double *GKYL_RESTRICT b);
typedef int (*pkpm_dtB_over_magB_t)(
  const double *em, const double *dt_em, double *GKYL_RESTRICT out
);

struct gkyl_dg_calc_pkpm_bvar {
  int cdim; // Configuration space dimensionality
  pkpm_bvar_t pkpm_bvar; // kernel computing b = B/|B| at the Gauss-Legendre nodes
  pkpm_dtB_over_magB_t pkpm_dtB_over_magB; // kernel computing d_t B/|B| at the same nodes
  // gradient of b along each direction of the grid (taken at blend = 1: the weak gradient)
  pkpm_in_cell_grad_t pkpm_grad[3];
  double dx[GKYL_MAX_CDIM]; // configuration-space cell spacing (for the gradient)
  // Node geometry (acquired; host pointer, 0 on the device copy), its terms of the map
  // at the volume nodes (struct gkyl_dg_map_vol; borrowed, device pointer on the device copy) and
  // the cell stride of those.
  const struct gkyl_dg_node_geom *node_geom;
  const struct gkyl_array *vol_map;
  int map_stride;
  int num_nodes; // Gauss-Legendre nodes of a cell (those of gkyl_dg_conf_nodal).
  dg_conf_nodal_kern_t conf_to_nodal; // Expansion to node values.
  dg_conf_nodal_kern_t conf_to_modal; // Node values to expansion.
  int num_null_b; // number of null-field nodes in the last advance (host copy)
  int *num_null_b_dev; // device counter (0 on host)

  uint32_t flags;
  struct gkyl_dg_calc_pkpm_bvar *on_dev; // pointer to itself or device data
};

// Set the geometry and the nodal kernels of the updater from its input (shared by the host and
// device constructors; the device copy takes the device array of the terms of the map).
static inline void
dg_calc_pkpm_bvar_set_geom(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_dg_calc_pkpm_bvar_inp *inp
)
{
  up->num_nodes = inp->conf_basis->num_basis;
  assert(inp->node_geom);
  assert(inp->node_geom->cdim == up->cdim && inp->node_geom->num_quad == 2);
  assert(inp->node_geom->num_vol_nodes == up->num_nodes);
  up->node_geom = gkyl_dg_node_geom_acquire(inp->node_geom);
  up->vol_map = inp->node_geom->vol_map;
  up->map_stride = inp->node_geom->map_stride;
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[up->cdim - 1];
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[up->cdim - 1];
}

// Direct nodal normalization kernels (p=1 serendipity only; indexed by cdim-1)
GKYL_CU_D static const pkpm_bvar_t ser_pkpm_bvar_kernels[] = {
  em_bvar_nodal_1x_ser_p1, em_bvar_nodal_2x_ser_p1, em_bvar_nodal_3x_ser_p1
};

// d_t B/|B| at the nodes of b (p=1 serendipity only; indexed by cdim-1)
GKYL_CU_D static const pkpm_dtB_over_magB_t ser_pkpm_dtB_over_magB_kernels[] = {
  pkpm_dtB_over_magB_1x_ser_p1, pkpm_dtB_over_magB_2x_ser_p1, pkpm_dtB_over_magB_3x_ser_p1
};

GKYL_CU_D static pkpm_dtB_over_magB_t
choose_pkpm_dtB_over_magB_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  if (poly_order == 1 &&
      (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)) {
    return ser_pkpm_dtB_over_magB_kernels[cdim - 1];
  }
  return 0;
}

GKYL_CU_D static pkpm_bvar_t
choose_pkpm_bvar_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  assert(poly_order == 1);
  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
    case GKYL_BASIS_MODAL_TENSOR: // the same basis at polynomial order 1
      return ser_pkpm_bvar_kernels[cdim - 1];
      break;
    default:
      assert(false);
      break;
  }
  return 0;
}

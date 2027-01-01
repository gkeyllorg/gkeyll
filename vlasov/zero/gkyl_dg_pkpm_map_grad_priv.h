// Private header: not for direct use
#pragma once

#include <gkyl_basis.h>
#include <gkyl_dg_conf_nodal_priv.h>
#include <gkyl_dg_map.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_pkpm_vars_kernels.h>
#include <gkyl_util.h>

// Gradient of a three-component field along one direction of the grid, with the share blend of
// the jump of each of the two faces of the direction lifted into the cell: the in-cell gradient
// at blend = 0, the weak (surface-averaged) gradient at blend = 1.
typedef void (*pkpm_in_cell_grad_t)(
  const double *dxv, double blend_lo, double blend_up, const double *q_l, const double *q_c,
  const double *q_r, double *GKYL_RESTRICT grad
);

typedef struct {
  pkpm_in_cell_grad_t kernels[3];
} gkyl_dg_pkpm_in_cell_grad_kern_list;

// p=1 serendipity only; indexed [cdim-1].kernels[dir].
GKYL_CU_D static const gkyl_dg_pkpm_in_cell_grad_kern_list ser_pkpm_in_cell_grad_kernels[] = {
  {pkpm_vars_in_cell_grad_x_1x_ser_p1, NULL, NULL}, // 0
  {pkpm_vars_in_cell_grad_x_2x_ser_p1, pkpm_vars_in_cell_grad_y_2x_ser_p1, NULL}, // 1
  {pkpm_vars_in_cell_grad_x_3x_ser_p1, pkpm_vars_in_cell_grad_y_3x_ser_p1,
   pkpm_vars_in_cell_grad_z_3x_ser_p1} // 2
};

GKYL_CU_D static pkpm_in_cell_grad_t
choose_pkpm_in_cell_grad_kern(enum gkyl_basis_type b_type, int cdim, int poly_order, int dir)
{
  if (poly_order == 1 &&
      (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)) {
    return ser_pkpm_in_cell_grad_kernels[cdim - 1].kernels[dir];
  }
  return 0;
}

// Gradient of a three-component field along the Cartesian directions in one cell, from its
// gradients along the directions of the grid: at each Gauss-Legendre node
// d q_j / d x_i = sum_a e^a_i d_a q_j, with the dual vector e^a = J e^a rjac of the terms of the
// map and d_a the derivative along coordinate a of the grid, as the expansion through the node
// values. grad_grid holds d_a q_j as [a][j][mode] and grad the result as [i][j][mode], for the
// cdim directions a of the grid and the first cdim Cartesian directions i (those the dual vectors
// of the grid span).
GKYL_CU_DH static inline void
dg_pkpm_map_grad_cell(
  int cdim, int num_nodes, dg_conf_nodal_kern_t conf_to_nodal, dg_conf_nodal_kern_t conf_to_modal,
  const struct gkyl_dg_map_vol *map, const double *grad_grid, double *GKYL_RESTRICT grad
)
{
  double node_grid[3][PKPM_MAX_CONF_BASIS], node_grad[PKPM_MAX_CONF_BASIS];
  for (int j = 0; j < 3; ++j) {
    for (int a = 0; a < cdim; ++a) {
      conf_to_nodal(&grad_grid[(3 * a + j) * num_nodes], node_grid[a]);
    }
    for (int i = 0; i < cdim; ++i) {
      for (int n = 0; n < num_nodes; ++n) {
        double jac_grad = 0.0;
        for (int a = 0; a < cdim; ++a) {
          jac_grad += map[n].jac_dual[a][i] * node_grid[a][n];
        }
        node_grad[n] = map[n].rjac * jac_grad;
      }
      conf_to_modal(node_grad, &grad[(3 * i + j) * num_nodes]);
    }
  }
}

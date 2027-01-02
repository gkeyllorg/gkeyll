// Private header: not for direct use
#pragma once

#include <assert.h>
#include <math.h>

#include <gkyl_basis.h>
#include <gkyl_dg_conf_nodal_priv.h>
#include <gkyl_dg_map.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_pkpm_vars_kernels.h>
#include <gkyl_util.h>

// Largest number of Gauss-Legendre nodes of a face (3x).
#define PKPM_MAP_GRAD_MAX_FACE_NODES 4
// Largest number of modes of the p=1 expansion over a face (3x).
#define PKPM_MAP_GRAD_MAX_FACE_BASIS (PKPM_MAX_CONF_BASIS / 2)

// Tables of the faces of a cell, for the side of a gradient beyond an edge of the domain: a field
// is traced at the 2 Gauss-Legendre nodes per direction of a face, and the p=1 expansion over the
// face through the node values is the trace of a cell expansion that is uniform across the face.
struct dg_pkpm_map_grad_faces {
  int num_nodes; // Gauss-Legendre nodes of a face, 2^(cdim-1).
  // Configuration basis at the nodes of the upper (0) and the lower (1) face of a cell in each
  // direction, [direction][face][node][basis], the nodes in row-major order of the directions
  // across the face.
  double trace[GKYL_MAX_CDIM][2][PKPM_MAP_GRAD_MAX_FACE_NODES][PKPM_MAX_CONF_BASIS];
  // Mode of the cell that is uniform along each direction and equals mode a of the faces of that
  // direction over sqrt(2), [direction][a].
  int cell_mode[GKYL_MAX_CDIM][PKPM_MAP_GRAD_MAX_FACE_BASIS];
  dg_conf_nodal_kern_t to_modal; // Node values of a face to its p=1 expansion.
};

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

// The p=1 expansion of a face of a 1x grid, a point: the value itself.
GKYL_CU_DH static void
dg_pkpm_map_grad_point_to_modal(const double *in, double *GKYL_RESTRICT out)
{
  out[0] = in[0];
}

// Node values of a face to its p=1 expansion (the kernel of a grid of cdim - 1 dimensions).
GKYL_CU_D static dg_conf_nodal_kern_t
dg_pkpm_map_grad_choose_face_to_modal(int cdim)
{
  return cdim > 1 ? dg_conf_nodal_conf_to_modal_kernels.kernels[cdim - 2] :
                    dg_pkpm_map_grad_point_to_modal;
}

// Set the tables of the faces of a cell of the p=1 basis conf_basis (not the kernel to_modal,
// which the device copy sets on the device).
static inline void
dg_pkpm_map_grad_faces_set(struct dg_pkpm_map_grad_faces *faces, const struct gkyl_basis *conf_basis)
{
  int cdim = conf_basis->ndim, num_basis = conf_basis->num_basis;
  assert(conf_basis->poly_order == 1 && num_basis <= PKPM_MAX_CONF_BASIS);
  faces->num_nodes = num_basis / 2;
  assert(faces->num_nodes <= PKPM_MAP_GRAD_MAX_FACE_NODES);
  struct gkyl_basis face_basis;
  if (cdim > 1) {
    gkyl_cart_modal_serendip(&face_basis, cdim - 1, 1);
    assert(face_basis.num_basis == faces->num_nodes);
  }

  int node_lower[GKYL_MAX_CDIM] = {0}, node_upper[GKYL_MAX_CDIM] = {0};
  for (int t = 0; t < cdim - 1; ++t) {
    node_upper[t] = 1;
  }
  struct gkyl_range node_range;
  gkyl_range_init(&node_range, cdim > 1 ? cdim - 1 : 1, node_lower, node_upper);
  assert(node_range.volume == faces->num_nodes);
  const double ordinate[2] = {-0.5773502691896258, 0.5773502691896258};
  for (int d = 0; d < cdim; ++d) {
    struct gkyl_range_iter node_iter;
    gkyl_range_iter_init(&node_iter, &node_range);
    while (gkyl_range_iter_next(&node_iter)) {
      long node = gkyl_range_idx(&node_range, node_iter.idx);
      double z[GKYL_MAX_CDIM], z_face[GKYL_MAX_CDIM] = {0.0};
      for (int t = 0, dt = 0; dt < cdim; ++dt) {
        if (dt != d) {
          z_face[t] = ordinate[node_iter.idx[t]];
          z[dt] = ordinate[node_iter.idx[t++]];
        }
      }
      for (int face = 0; face < 2; ++face) {
        z[d] = face == 0 ? 1.0 : -1.0;
        conf_basis->eval(z, faces->trace[d][face][node]);
      }
      // The modes with the same value on the two faces are uniform along the direction; in the
      // order of the basis they are the modes of a face over sqrt(2).
      double face_modes[PKPM_MAP_GRAD_MAX_FACE_BASIS] = {1.0};
      if (cdim > 1) {
        face_basis.eval(z_face, face_modes);
      }
      int num_uniform = 0;
      for (int m = 0; m < num_basis; ++m) {
        if (faces->trace[d][0][node][m] == faces->trace[d][1][node][m]) {
          assert(num_uniform < faces->num_nodes);
          assert(node == 0 || faces->cell_mode[d][num_uniform] == m);
          assert(fabs(M_SQRT2 * faces->trace[d][0][node][m] - face_modes[num_uniform]) < 1.0e-14);
          faces->cell_mode[d][num_uniform++] = m;
        }
      }
      assert(num_uniform == faces->num_nodes);
    }
  }
}

// Value at a node of a face of a p=1 field from its modal coefficients.
GKYL_CU_DH static inline double
dg_pkpm_map_grad_trace_at(int num_basis, const double *table, const double *coeff)
{
  double val = 0.0;
  for (int m = 0; m < num_basis; ++m) {
    val += table[m] * coeff[m];
  }
  return val;
}

// The expansion ext of a three-component field in a cell, uniform along a direction, whose trace
// on the faces of that direction is the expansion surf over a face, [component][mode]:
// cell_mode are the modes of the cell that are uniform along the direction.
GKYL_CU_DH static inline void
dg_pkpm_map_grad_ext_cell(
  int num_basis, const int *cell_mode, const double *surf, double *GKYL_RESTRICT ext
)
{
  int num_face_basis = num_basis / 2;
  for (int k = 0; k < 3; ++k) {
    for (int m = 0; m < num_basis; ++m) {
      ext[k * num_basis + m] = 0.0;
    }
    for (int a = 0; a < num_face_basis; ++a) {
      ext[k * num_basis + cell_mode[a]] = M_SQRT2 * surf[k * num_face_basis + a];
    }
  }
}

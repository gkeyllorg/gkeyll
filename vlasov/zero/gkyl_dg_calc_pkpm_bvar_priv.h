// Private header: not for direct use
#pragma once

#include <assert.h>
#include <math.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_pkpm_bvar.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_dg_pkpm_map_grad_priv.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_maxwell_kernels.h>
#include <gkyl_pkpm_vars_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

// Largest number of Gauss-Legendre nodes of a face (3x).
#define PKPM_BVAR_MAX_FACE_NODES 4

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
  // Field direction on the exterior side of the edges ([d] the lower edge of direction d,
  // [d + cdim] the upper one): its kind, and for a wall the factors of the components of the
  // evolved field along the normal and across it in the difference between its image and itself.
  enum gkyl_dg_pkpm_bvar_edge edge_type[2 * GKYL_MAX_CDIM];
  double edge_wall[2 * GKYL_MAX_CDIM][2];
  int num_face_nodes; // Gauss-Legendre nodes of a face, 2^(cdim-1).
  // Configuration basis at the Gauss-Legendre nodes of the upper (0) and the lower (1) face of a
  // cell in each direction, [direction][face][node][basis].
  double face_trace[GKYL_MAX_CDIM][2][PKPM_BVAR_MAX_FACE_NODES][PKPM_MAX_CONF_BASIS];
  dg_conf_nodal_kern_t face_to_modal; // Node values of a face to its p=1 expansion.
  // Frames of the nodes of the lower faces (struct gkyl_gr_face_frame; borrowed from the node
  // geometry, device pointer on the device copy) and their cell stride.
  const struct gkyl_array *face_frames;
  int frame_stride;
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

// The p=1 expansion of a face of a 1x grid, a point: the value itself.
GKYL_CU_DH static void
dg_calc_pkpm_bvar_point_to_modal(const double *in, double *GKYL_RESTRICT out)
{
  out[0] = in[0];
}

// Node values of a face to its p=1 expansion (the kernel of a grid of cdim - 1 dimensions).
GKYL_CU_D static dg_conf_nodal_kern_t
choose_pkpm_bvar_face_to_modal(int cdim)
{
  return cdim > 1 ? dg_conf_nodal_conf_to_modal_kernels.kernels[cdim - 2] :
                    dg_calc_pkpm_bvar_point_to_modal;
}

// Set the exterior field direction of the edges from the input (shared by the host and device
// constructors; the device copy takes the device array of the frames): the kinds, the factors of
// the walls, and the configuration basis at the Gauss-Legendre nodes of the two faces of a cell in
// each direction, in row-major order of the directions across the face.
static inline void
dg_calc_pkpm_bvar_set_edges(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_dg_calc_pkpm_bvar_inp *inp
)
{
  int cdim = up->cdim, num_basis = inp->conf_basis->num_basis;
  bool has_edge = false;
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    up->edge_type[e] = GKYL_DG_PKPM_BVAR_EDGE_NONE;
    up->edge_wall[e][0] = up->edge_wall[e][1] = 0.0;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    up->edge_type[e] = inp->edge[e];
    has_edge = has_edge || inp->edge[e] != GKYL_DG_PKPM_BVAR_EDGE_NONE;
    // The image of the evolved field minus the field: -2 times its component along the normal
    // (perfect electrical conductor) or -2 times its components across it (symmetry plane).
    if (inp->edge[e] == GKYL_DG_PKPM_BVAR_EDGE_PEC_WALL) {
      up->edge_wall[e][0] = -2.0;
    } else if (inp->edge[e] == GKYL_DG_PKPM_BVAR_EDGE_SYM_WALL) {
      up->edge_wall[e][1] = -2.0;
    }
  }
  up->num_face_nodes = 1;
  for (int d = 1; d < cdim; ++d) {
    up->num_face_nodes *= 2;
  }
  assert(up->num_face_nodes <= PKPM_BVAR_MAX_FACE_NODES && num_basis <= PKPM_MAX_CONF_BASIS);
  assert(!has_edge || inp->node_geom->num_surf_nodes == up->num_face_nodes);
  up->face_frames = inp->node_geom->face;
  up->frame_stride = inp->node_geom->stride;

  int node_lower[GKYL_MAX_CDIM] = {0}, node_upper[GKYL_MAX_CDIM] = {0};
  for (int t = 0; t < cdim - 1; ++t) {
    node_upper[t] = 1;
  }
  struct gkyl_range node_range;
  gkyl_range_init(&node_range, cdim > 1 ? cdim - 1 : 1, node_lower, node_upper);
  assert(node_range.volume == up->num_face_nodes);
  const double ordinate[2] = {-0.5773502691896258, 0.5773502691896258};
  struct gkyl_range_iter node_iter;
  gkyl_range_iter_init(&node_iter, &node_range);
  while (gkyl_range_iter_next(&node_iter)) {
    long node = gkyl_range_idx(&node_range, node_iter.idx);
    for (int d = 0; d < cdim; ++d) {
      for (int face = 0; face < 2; ++face) {
        double z[GKYL_MAX_CDIM];
        z[d] = face == 0 ? 1.0 : -1.0;
        for (int t = 0, dt = 0; dt < cdim; ++dt) {
          if (dt != d) {
            z[dt] = ordinate[node_iter.idx[t++]];
          }
        }
        inp->conf_basis->eval(z, up->face_trace[d][face][node]);
      }
    }
  }
}

// Value at a node of a face of a p=1 field from its modal coefficients.
GKYL_CU_DH static inline double
dg_calc_pkpm_bvar_trace_at(int num_basis, const double *table, const double *coeff)
{
  double val = 0.0;
  for (int m = 0; m < num_basis; ++m) {
    val += table[m] * coeff[m];
  }
  return val;
}

// The field direction on the exterior side of the face of direction dir of a boundary cell on the
// lower (edge = -1) or the upper (edge = +1) edge of that direction: em_skin, tot_em_skin and
// b_skin are the evolved field, the total field and the field direction of the boundary cell,
// b_ghost the field direction of the ghost cell, and frame the frames of the nodes of the face.
// Fills b_edge with the expansion over the face, [component][mode].
GKYL_CU_DH static inline void
dg_calc_pkpm_bvar_edge_face(
  const struct gkyl_dg_calc_pkpm_bvar *up, int dir, int edge, const double *em_skin,
  const double *tot_em_skin, const double *b_skin, const double *b_ghost,
  const struct gkyl_gr_face_frame *frame, double *GKYL_RESTRICT b_edge
)
{
  int num_basis = up->num_nodes, num_face_nodes = up->num_face_nodes;
  int e = edge < 0 ? dir : dir + up->cdim;
  enum gkyl_dg_pkpm_bvar_edge type = up->edge_type[e];
  // The face of the boundary cell on the edge, and its opposite face, which is also the face of
  // the ghost cell on the edge (0 the upper face of a cell, 1 its lower).
  int face_on = edge < 0 ? 1 : 0, face_opp = 1 - face_on;
  double node_b[3][PKPM_BVAR_MAX_FACE_NODES];
  for (int i = 0; i < num_face_nodes; ++i) {
    const double *table_on = up->face_trace[dir][face_on][i];
    const double *table_opp = up->face_trace[dir][face_opp][i];
    if (type == GKYL_DG_PKPM_BVAR_EDGE_SKIN) {
      for (int k = 0; k < 3; ++k) {
        node_b[k][i] = dg_calc_pkpm_bvar_trace_at(num_basis, table_on, &b_skin[k * num_basis]);
      }
    } else if (type == GKYL_DG_PKPM_BVAR_EDGE_COPY) {
      for (int k = 0; k < 3; ++k) {
        node_b[k][i] = dg_calc_pkpm_bvar_trace_at(num_basis, table_opp, &b_skin[k * num_basis]);
      }
    } else if (type == GKYL_DG_PKPM_BVAR_EDGE_GHOST) {
      for (int k = 0; k < 3; ++k) {
        node_b[k][i] = dg_calc_pkpm_bvar_trace_at(num_basis, table_opp, &b_ghost[k * num_basis]);
      }
    } else {
      const double *normal = frame[i].norm;
      double b[3], evolved[3], total[3], evolved_normal = 0.0, mag_sq = 0.0;
      for (int k = 0; k < 3; ++k) {
        b[k] = dg_calc_pkpm_bvar_trace_at(num_basis, table_on, &b_skin[k * num_basis]);
        evolved[k] = dg_calc_pkpm_bvar_trace_at(num_basis, table_on, &em_skin[(3 + k) * num_basis]);
        total[k] =
          dg_calc_pkpm_bvar_trace_at(num_basis, table_on, &tot_em_skin[(3 + k) * num_basis]);
        evolved_normal += normal[k] * evolved[k];
        mag_sq += total[k] * total[k];
      }
      double mag = sqrt(mag_sq), ext[3], ext_sq = 0.0;
      for (int k = 0; k < 3; ++k) {
        double along = normal[k] * evolved_normal, across = evolved[k] - along;
        ext[k] = mag * b[k] + up->edge_wall[e][0] * along + up->edge_wall[e][1] * across;
        ext_sq += ext[k] * ext[k];
      }
      double ext_inv = ext_sq > 0.0 ? 1.0 / sqrt(ext_sq) : 0.0;
      for (int k = 0; k < 3; ++k) {
        node_b[k][i] = ext_inv * ext[k];
      }
    }
  }
  int num_face_basis = num_basis / 2;
  for (int k = 0; k < 3; ++k) {
    up->face_to_modal(node_b[k], &b_edge[k * num_face_basis]);
  }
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

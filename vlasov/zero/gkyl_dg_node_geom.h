#pragma once

#include <gkyl_dg_array_mask.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_dg_map.h>
#include <gkyl_evalf_def.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_ref_count.h>

// Object type
typedef struct gkyl_dg_node_geom gkyl_dg_node_geom;

// Node geometry at the Gauss-Legendre nodes of the cells of a DG grid, num_quad of them
// per direction in the volume and num_surf_quad per direction of a face. An element of an array holds the node geometry of all the nodes of a cell: one at each
// volume node (the first direction slowest, as gkyl_ndim_ordinates_weights and gkyl_dg_geom order
// them), or cdim blocks, direction by direction, of one at each surface node of the lower face of
// the cell in the direction. Cell loc of the range has element stride*loc of an array, and element
// map_stride*loc of the terms of the map: all cells share the first element where the node geometry is
// the same in every cell (the stride is then 0).
struct gkyl_dg_node_geom {
  int cdim; // Configuration-space dimensions.
  bool is_mapped; // Whether the grid is mapped by mapc2p (the geometry of a gkyl_dg_geom).
  int num_quad; // Gauss-Legendre nodes per direction.
  int num_surf_quad; // Gauss-Legendre nodes per direction of a face.
  int num_surf_nodes; // Surface nodes of a face: num_surf_quad^(cdim-1).
  int num_vol_nodes; // Volume nodes of a cell: num_quad^cdim.
  int stride; // 1: an element per cell; 0: one element for all cells.
  int map_stride; // The same for face_map and vol_map.
  // All arrays are device arrays on the GPU, and 0 where the node geometry does not hold them.
  struct gkyl_array *face; // Frames of the lower faces: struct gkyl_gr_face_frame.
  struct gkyl_array *vol; // Metric at the volume nodes: struct gkyl_gr_node_metric.
  struct gkyl_array *face_map; // Terms of the map on the lower faces: struct gkyl_dg_map_face.
  struct gkyl_array *vol_map; // Terms of the map at the volume nodes: struct gkyl_dg_map_vol.
  // With with_fluid_terms: at the volume nodes, the metric with the gradient of the slab with cdim
  // coordinates (gkyl_gr_metric_point_slab) and the frame of the coordinate directions, struct
  // gkyl_gr_node_geom.
  struct gkyl_array *vol_gr_geom;
  // With with_center: frames of the center of a cell, cdim + 1 struct gkyl_gr_face_frame: one per
  // direction of the grid, then that of the coordinate directions.
  struct gkyl_array *center;
  // With map_with_sqrt_det: gradient of the metric and pressure factor at the volume nodes, struct
  // gkyl_dg_chart_source.
  struct gkyl_array *chart_src;
  // With with_fluid_terms: at the volume nodes, three doubles, for each momentum component i the
  // weak divergence g_i of alpha J e^a_i times rjac of the terms of the map, minus
  // alpha gamma^jk d_i gamma_jk / 2 + d_i alpha = d_i (alpha sqrt(gamma)) / sqrt(gamma) of the
  // node. g_i is taken with the quadrature of the fluxes (the volume nodes of the cell and the
  // surface nodes of its faces), so that a momentum source that gains J p times press_fac cancels
  // the flux terms of a uniform pressure p.
  struct gkyl_array *press_fac;
  struct gkyl_ref_count ref_count;
};

// Input packaged as a struct
struct gkyl_dg_node_geom_inp {
  const struct gkyl_rect_grid *grid; // Configuration-space grid.
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions.
  const struct gkyl_range *range; // Range of the cells (that of the arrays the node geometry serves).
  int num_quad; // Nodes per direction (0: those of dg_geom, or p + 1 without one).
  int num_surf_quad; // Nodes per direction of a face (0: those of dg_geom, or num_quad without one).
  // Geometry of the grid mapped by mapc2p (gkyl_dg_geom_new on the host, over a range that holds
  // range), or 0: the geometry is then that of the map of each coordinate on its own with the
  // Jacobians jacob_pos.
  const struct gkyl_dg_geom *dg_geom;
  // Without a dg_geom, the Jacobian of the position map in each direction of every cell of range
  // (cdim blocks of entries with the same value, the first of each read), or 0 for the identity.
  const struct gkyl_array *jacob_pos;
  // Without a dg_geom, the map to the physical coordinates at which the metric is read (0: the
  // identity), and its context.
  dg_gr_maxwell_nodes_c2p_t c2p_func;
  void *c2p_func_ctx;
  // Metric at a physical position: GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM values, the members of
  // a struct gkyl_gr_metric_point (gkyl_gr_spacetime_eval_metric_point for a spacetime), and its
  // context. 0 for the Minkowski spacetime in the Cartesian chart.
  evalf_t metric_func;
  void *metric_ctx;
  // Mask of the live cells of range (true: live, false: excised), or 0: every cell is live. The
  // metric is read at the volume nodes of the live cells and at the nodes of the faces of the
  // live cells; the other nodes take the Minkowski metric, so that no point inside of a block
  // of excised cells is read.
  struct gkyl_dg_array_mask *mask;
  bool with_center; // Whether the node geometry holds the frames of the cell centers.
  // Whether the state of the fluid the node geometry serves carries sqrt(det gamma_ij) (metric_func is
  // required): J is then everywhere the Jacobian of the map times sqrt(det gamma_ij) at the node.
  // map_with_sqrt_det: a Newtonian fluid in a chart of flat space (chart_src).
  // with_fluid_terms: a relativistic fluid (vol_gr_geom and press_fac).
  bool map_with_sqrt_det;
  bool with_fluid_terms;
  bool use_gpu; // Whether the node geometry is read on the GPU.
};

/**
 * Create the geometry at the nodes of the cells of a range. The geometry of the map
 * at the nodes (position, dual vectors, Jacobian, and the triple and area element of each face) is
 * that of dg_geom, or that of the position map with one Jacobian per direction in each cell, the
 * identity without one. The metric is that of metric_func at the physical position of each node.
 * With them:
 *
 * - The frame of a face node is that of gkyl_gr_metric_point_face_frame for the metric at the node
 *   and the triple of the face, with lenr and shift times the area element of the face, as
 *   gkyl_wave_geom builds the frames of a grid in a spacetime.
 * - The terms of the map are J e^a_i and the area element at the nodes, and the reciprocals rjac of
 *   the projection of J on the basis, by the quadrature of the volume nodes, with J the Jacobian of
 *   the map. On the lower faces of the lowest cells of the range, rjac[0] is the trace from the
 *   cell itself.
 * - The frame of the center of a cell in a direction is that of the metric at the mean position of
 *   its volume nodes and of the triple of the mean J e^d and tangent vectors, without an area. The
 *   last frame of the center is that of the metric there and of the coordinate directions, as the
 *   frames of vol_gr_geom at the volume nodes.
 *
 * For a state that carries sqrt(det gamma_ij) (map_with_sqrt_det, with_fluid_terms), J is the
 * Jacobian of the map times sqrt(det gamma_ij) at the node: in J e^a_i, in the projection, and in
 * lenr and shift of the frames. Where the projection is not positive, or sqrt(det gamma_ij) of a
 * face node vanishes (a face on an axis of the chart), the reciprocal and lenr are 0: no state is
 * formed there. The pressure factors are computed in the cells that have an upper neighbor in the
 * range in every direction (0 in the others).
 *
 * @param inp Input parameters defined in gkyl_dg_node_geom_inp struct.
 * @return New node geometry.
 */
struct gkyl_dg_node_geom *gkyl_dg_node_geom_new(const struct gkyl_dg_node_geom_inp *inp);

/**
 * Frames of the surface nodes of the lower face of a cell in a direction.
 *
 * @param face Frames of the lower faces (face of the node geometry; a device array on the GPU).
 * @param stride Cell stride of the frames (stride of the node geometry).
 * @param num_surf_nodes Surface nodes of a face (num_surf_nodes of the node geometry).
 * @param dir Direction of the face.
 * @param loc Linear index of the cell in the range of the node geometry.
 * @return Frames of the nodes of the face.
 */
GKYL_CU_DH static inline const struct gkyl_gr_face_frame *
gkyl_dg_node_geom_face_frames(
  const struct gkyl_array *face, int stride, int num_surf_nodes, int dir, long loc
)
{
  const struct gkyl_gr_face_frame *frame =
    (const struct gkyl_gr_face_frame *)gkyl_array_cfetch(face, stride * loc);
  return &frame[dir * num_surf_nodes];
}

/**
 * Terms of the map at the surface nodes of the lower face of a cell in a direction.
 *
 * @param face_map Terms of the map at the nodes of the lower faces (face_map of the node geometry; a
 *   device array on the GPU).
 * @param map_stride Cell stride of the terms of the map (map_stride of the node geometry).
 * @param num_surf_nodes Surface nodes of a face (num_surf_nodes of the node geometry).
 * @param dir Direction of the face.
 * @param loc Linear index of the cell in the range of the node geometry.
 * @return Terms of the map at the nodes of the face.
 */
GKYL_CU_DH static inline const struct gkyl_dg_map_face *
gkyl_dg_node_geom_face_map(
  const struct gkyl_array *face_map, int map_stride, int num_surf_nodes, int dir, long loc
)
{
  const struct gkyl_dg_map_face *map =
    (const struct gkyl_dg_map_face *)gkyl_array_cfetch(face_map, map_stride * loc);
  return &map[dir * num_surf_nodes];
}

/**
 * Linear index of the cell whose lower face is a given face of a boundary cell: the boundary cell
 * for its lower face, the cell above it for its upper face (the ghost cell at an upper edge, the
 * neighbor inside the domain at a lower edge).
 *
 * @param edge -1 for a boundary cell at a lower edge, +1 at an upper edge.
 * @param side Face of the boundary cell: -1 for its lower face, +1 for its upper face.
 * @param loc_skin Linear index of the boundary cell.
 * @param loc_ghost Linear index of its neighbor beyond the edge, in the same range.
 * @return Linear index of the cell that holds the node geometry of the face.
 */
GKYL_CU_DH static inline long
gkyl_dg_node_geom_skin_face_loc(int edge, int side, long loc_skin, long loc_ghost)
{
  return side < 0 ? loc_skin : loc_skin + edge * (loc_ghost - loc_skin);
}

/**
 * Acquire a pointer to the node geometry.
 *
 * @param ng Node geometry.
 * @return Acquired pointer.
 */
struct gkyl_dg_node_geom *gkyl_dg_node_geom_acquire(const struct gkyl_dg_node_geom *ng);

/**
 * Release the node geometry.
 *
 * @param ng Node geometry to release.
 */
void gkyl_dg_node_geom_release(const struct gkyl_dg_node_geom *ng);

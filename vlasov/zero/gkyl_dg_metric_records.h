#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_map.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_evalf_def.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_ref_count.h>

// Object type
typedef struct gkyl_dg_metric_records gkyl_dg_metric_records;

// Records of the geometry at the Gauss-Legendre nodes of the cells of a DG grid: at each of the
// n^(cdim-1) surface nodes of the lower face of a cell in each direction, the frame of the face
// (struct gkyl_gr_face_frame) and the terms of the map (struct gkyl_dg_map_face), and at each of
// the n^cdim volume nodes of a cell, the metric (struct gkyl_gr_node_metric) and the terms of the
// map (struct gkyl_dg_map_vol), with n = p + 1 nodes per direction on a grid without a map and
// the nodes of the geometry on a grid mapped by mapc2p. In a uniform geometry all cells and nodes
// share the records of the first element of the arrays: a reader takes element stride*loc of an
// array for the cell loc, and record stride*n of a block for the node n. The terms of the map
// have a stride of their own, map_stride, which is 0 on a grid without a map. The records may also
// hold, at the volume nodes, the metric with its gradient and the frame of the coordinate
// directions (struct gkyl_gr_node_geom), and on a grid without a map, at the center of each cell,
// the frame of each direction (struct gkyl_gr_face_frame), with the stride of face and vol.
struct gkyl_dg_metric_records {
  int cdim; // Configuration-space dimensions.
  bool is_mapped; // Whether the grid is mapped by mapc2p (the records of a gkyl_dg_geom).
  int stride; // 1: a record per node of every cell; 0: one record per block for all cells.
  int num_face_rec; // Records per direction in an element of face: num_surf_nodes, or 1.
  int num_vol_rec; // Records in an element of vol: num_vol_nodes, or 1.
  int map_stride; // Stride of face_map and vol_map: 1 with a map, 0 without.
  int num_face_map_rec; // Records per direction in an element of face_map: num_surf_nodes, or 1.
  int num_vol_map_rec; // Records in an element of vol_map: num_vol_nodes, or 1.
  int num_surf_nodes; // Surface Gauss-Legendre nodes of a face.
  int num_vol_nodes; // Volume Gauss-Legendre nodes of a cell.
  // Frames of the lower faces of a cell: cdim blocks of num_face_rec struct gkyl_gr_face_frame,
  // direction by direction (a device array on the GPU).
  struct gkyl_array *face;
  // Metric at the volume nodes of a cell: num_vol_rec struct gkyl_gr_node_metric (a device array on
  // the GPU).
  struct gkyl_array *vol;
  // Terms of the map: cdim blocks of num_face_map_rec struct gkyl_dg_map_face, and
  // num_vol_map_rec struct gkyl_dg_map_vol (device arrays on the GPU). Without a map, one element
  // holds J e^a_i the identity, and reciprocals and areas of 1.
  struct gkyl_array *face_map;
  struct gkyl_array *vol_map;
  // Metric, its gradient and the frame of the coordinate directions at the volume nodes of a cell:
  // num_vol_rec struct gkyl_gr_node_geom (a device array on the GPU), with the metric function of
  // the input on a grid without a map and without node arrays, and with with_fluid_terms on a
  // mapped grid; 0 otherwise.
  struct gkyl_array *node_geom;
  // Frames of the center of a cell: cdim struct gkyl_gr_face_frame, direction by direction (a
  // device array on the GPU), with with_center; 0 otherwise.
  struct gkyl_array *center;
  // Gradient of the metric and pressure factor at the volume nodes of a cell: num_vol_rec
  // struct gkyl_dg_chart_source (a device array on the GPU), with map_with_sqrt_det; 0 otherwise.
  struct gkyl_array *chart_src;
  // With with_fluid_terms (0 otherwise), for a fluid whose state carries sqrt(gamma), gamma the
  // determinant of gamma_ij:
  // - face_dens, on a grid without a map (0 on a mapped grid, where the reciprocals rjac of the
  //   terms of the map take its place): at each surface node of the lower faces of a cell (cdim
  //   blocks of num_face_rec pairs of doubles, direction by direction), sqrt(gamma) of the node
  //   over the trace there of the expansion of sqrt(gamma) of the cell below the face ([0]) and
  //   of the cell ([1]); 0 where that trace is not positive.
  // - press_fac: at each volume node of a cell (num_vol_rec triples of doubles), for each
  //   momentum component i, g_i / J - (alpha gamma^jk d_i gamma_jk / 2 + d_i alpha), the second
  //   term d_i (alpha sqrt(gamma)) / sqrt(gamma) at the node. Without a map, J = sqrt(gamma) of
  //   the node and g_i is the weak derivative of alpha sqrt(gamma) along i; on a mapped grid,
  //   1/J = rjac of the terms of the map at the node (J the Jacobian of the map times sqrt(gamma))
  //   and g_i is the weak divergence of alpha J e^a_i. Both are taken with the volume nodes of the
  //   cell and the surface nodes of its faces, so that a momentum source that gains J p times
  //   press_fac cancels the flux terms of a uniform pressure p.
  struct gkyl_array *face_dens;
  struct gkyl_array *press_fac;
  struct gkyl_ref_count ref_count;
};

// Input packaged as a struct
struct gkyl_dg_metric_records_inp {
  const struct gkyl_rect_grid *grid; // Configuration-space grid.
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions.
  const struct gkyl_range *range; // Range of the cells (that of the arrays the records serve).
  // Lapse, shift, spatial metric gamma_ij, inverse metric gamma^ij and sqrt(det gamma_ij) at the
  // surface and volume nodes of the cells of range (gkyl_dg_gr_maxwell_surf_and_vol_nodes; their
  // host arrays are read), on a grid without a map, or all 0.
  const struct gkyl_surf_and_vol_node_arrays *lapse;
  const struct gkyl_surf_and_vol_node_arrays *shift;
  const struct gkyl_surf_and_vol_node_arrays *h_ij;
  const struct gkyl_surf_and_vol_node_arrays *h_ij_inv;
  const struct gkyl_surf_and_vol_node_arrays *det_h;
  // Geometry of the grid mapped by mapc2p (gkyl_dg_geom_new on the host, over a range that holds
  // range), or 0 for the grid without a map: the records have its nquad nodes per direction. With
  // a geometry the node arrays above are 0.
  const struct gkyl_dg_geom *dg_geom;
  // Metric at a physical position: GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM values, the members of
  // a struct gkyl_gr_metric_point (gkyl_gr_spacetime_eval_metric_point for a spacetime), and its
  // context. It is read at the positions of the nodes of the geometry on a mapped grid; at the
  // nodes of the cells, at the physical positions c2p_func gives, on a grid without a map and
  // without node arrays; and at the cell centers for with_center. 0 for the Minkowski spacetime in
  // the Cartesian chart.
  evalf_t metric_func;
  void *metric_ctx;
  // Map from the coordinates of the grid to physical coordinates on a grid without a map (0: the
  // identity), and its context.
  dg_gr_maxwell_nodes_c2p_t c2p_func;
  void *c2p_func_ctx;
  // Whether the records hold the frames of the cell centers (on a grid without a map; with the
  // node arrays, metric_func is required).
  bool with_center;
  // With metric_func, at polynomial order 1, on a grid without a map and without node arrays or
  // on a mapped grid: whether the records hold the terms of a fluid whose state carries
  // sqrt(gamma) (face_dens without a map, node_geom on a mapped grid, and press_fac); on a mapped
  // grid the terms of the map then carry sqrt(det gamma_ij) as with map_with_sqrt_det. Without a
  // map, the position-map Jacobian per direction of each cell (cdim blocks of 2 entries, the
  // first of each read; 0: the identity) gives the physical size of a cell in direction d,
  // jacob_pos[2 d] dx[d].
  bool with_fluid_terms;
  const struct gkyl_array *jacob_pos;
  // With a geometry and metric_func: whether the terms of the map carry sqrt(det gamma_ij) of the
  // metric, for a state densitized by J sqrt(gamma) whose values at the nodes are then those of
  // the state itself (a Newtonian fluid in a chart of flat space), and the records hold the
  // gradient of the metric and the pressure factor at the volume nodes (chart_src).
  bool map_with_sqrt_det;
  bool use_gpu; // Whether the records are read on the GPU.
};

/**
 * Create the records of the geometry at the nodes of the cells of a range. Without a map, the
 * frame of a face node is that of gkyl_gr_metric_point_face_frame for the metric at the node and
 * the triple (normal, first and second tangents) of the face in the Cartesian wave geometry of the
 * grid (gkyl_wave_geom without a mapping), so that the faces have the frames that the
 * finite-volume solvers build for the same spacetime. The metric of the nodes is that of the node
 * arrays, or that of metric_func at the physical positions of the nodes; with metric_func the
 * records also hold, at the volume nodes, the metric with the gradient of the slab with cdim
 * coordinates (gkyl_gr_metric_point_slab) and the frame of gkyl_gr_metric_point_face_frame for the
 * triple of the coordinate directions. The frame of the center of a cell in a direction is that of
 * gkyl_gr_metric_point_face_frame for the metric of metric_func at the physical position of the
 * center (the identity metric without metric_func) and the triple of the lower face of the cell in
 * the direction.
 *
 * With a map (dg_geom), the metric is that of metric_func at the position x of each node in the
 * geometry, and the frame of a face node is that of gkyl_gr_metric_point_face_frame for this
 * metric and the triple of the face in the geometry, with lenr and shift times the area element
 * of the face, as gkyl_wave_geom builds the frames of a mapped grid in a spacetime. The terms of
 * the map come from the geometry: J e^a_i = Jc e^a at the volume nodes, the area element of the
 * face at the surface nodes, and the projection of J is that of the values Jc at the volume nodes
 * with their Gauss-Legendre weights. On the lower faces of the lowest cells of the range, rjac[0]
 * is the trace from the cell itself.
 *
 * With map_with_sqrt_det, or with with_fluid_terms on a mapped grid, J is everywhere the Jacobian
 * of the map times sqrt(det gamma_ij) at the node: in J e^a_i, in the projection whose reciprocals
 * are rjac, and in the lenr and shift of the frames (the area element times sqrt(gamma)). On a
 * face where that projection is not positive, a face on an axis of the chart, where sqrt(gamma)
 * vanishes, the reciprocal is set to 0: no state is formed there. The pressure factors of
 * chart_src and of with_fluid_terms are computed in the cells of the range that have an upper
 * neighbor in the range in every direction (0 in the others). With with_fluid_terms on a mapped
 * grid, node_geom holds the metric of metric_func at the position of each volume node with the
 * gradient of the slab with cdim coordinates and the frame of the coordinate directions, as on a
 * grid without a map.
 *
 * @param inp Input parameters defined in gkyl_dg_metric_records_inp struct.
 * @return New records.
 */
struct gkyl_dg_metric_records *gkyl_dg_metric_records_new(
  const struct gkyl_dg_metric_records_inp *inp
);

/**
 * Frames of the surface nodes of the lower face of a cell in a direction: node i of the face has
 * element stride*i of the returned block.
 *
 * @param face Frames of the lower faces (face of the records; a device array on the GPU).
 * @param stride Stride of the records (stride of the records).
 * @param num_face_rec Records per direction in an element of face (num_face_rec of the records).
 * @param dir Direction of the face.
 * @param loc Linear index of the cell in the range of the records.
 * @return Frames of the nodes of the face.
 */
GKYL_CU_DH static inline const struct gkyl_gr_face_frame *
gkyl_dg_metric_records_face_frames(
  const struct gkyl_array *face, int stride, int num_face_rec, int dir, long loc
)
{
  const struct gkyl_gr_face_frame *frame =
    (const struct gkyl_gr_face_frame *)gkyl_array_cfetch(face, stride * loc);
  return &frame[dir * num_face_rec];
}

/**
 * Terms of the map at the surface nodes of the lower face of a cell in a direction: node i of the
 * face has element map_stride*i of the returned block.
 *
 * @param face_map Terms of the map at the nodes of the lower faces (face_map of the records; a
 *   device array on the GPU).
 * @param map_stride Stride of the terms of the map (map_stride of the records).
 * @param num_face_map_rec Records per direction in an element of face_map (num_face_map_rec of
 *   the records).
 * @param dir Direction of the face.
 * @param loc Linear index of the cell in the range of the records.
 * @return Terms of the map at the nodes of the face.
 */
GKYL_CU_DH static inline const struct gkyl_dg_map_face *
gkyl_dg_metric_records_face_map(
  const struct gkyl_array *face_map, int map_stride, int num_face_map_rec, int dir, long loc
)
{
  const struct gkyl_dg_map_face *map =
    (const struct gkyl_dg_map_face *)gkyl_array_cfetch(face_map, map_stride * loc);
  return &map[dir * num_face_map_rec];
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
 * @return Linear index of the cell that holds the records of the face.
 */
GKYL_CU_DH static inline long
gkyl_dg_metric_records_skin_face_loc(int edge, int side, long loc_skin, long loc_ghost)
{
  return side < 0 ? loc_skin : loc_skin + edge * (loc_ghost - loc_skin);
}

/**
 * Acquire a pointer to the records.
 *
 * @param rec Records.
 * @return Acquired pointer.
 */
struct gkyl_dg_metric_records *gkyl_dg_metric_records_acquire(
  const struct gkyl_dg_metric_records *rec
);

/**
 * Release the records.
 *
 * @param rec Records to release.
 */
void gkyl_dg_metric_records_release(const struct gkyl_dg_metric_records *rec);

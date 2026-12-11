#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_map.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_spacetime.h>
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
// n = p + 2 on a grid mapped by mapc2p. In a uniform geometry all cells and nodes share the
// records of the first element of the arrays: a reader takes element stride*loc of an array for
// the cell loc, and record stride*n of a block for the node n. The terms of the map have a stride
// of their own, map_stride, which is 0 on a grid without a map.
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
  struct gkyl_ref_count ref_count;
};

// Input packaged as a struct
struct gkyl_dg_metric_records_inp {
  const struct gkyl_rect_grid *grid; // Configuration-space grid.
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions.
  const struct gkyl_range *range; // Range of the cells (that of the arrays the records serve).
  // Lapse, shift, spatial metric gamma_ij, inverse metric gamma^ij and sqrt(det gamma_ij) at the
  // surface and volume nodes of the cells of range (gkyl_dg_gr_maxwell_surf_and_vol_nodes; their
  // host arrays are read). All 0: the Minkowski spacetime in the Cartesian chart, with uniform
  // records.
  const struct gkyl_surf_and_vol_node_arrays *lapse;
  const struct gkyl_surf_and_vol_node_arrays *shift;
  const struct gkyl_surf_and_vol_node_arrays *h_ij;
  const struct gkyl_surf_and_vol_node_arrays *h_ij_inv;
  const struct gkyl_surf_and_vol_node_arrays *det_h;
  // Geometry of the grid mapped by mapc2p (gkyl_dg_geom_new on the host, with nquad =
  // poly_order + 2, over a range that holds range), or 0 for the grid without a map. With a
  // geometry the node arrays above are 0.
  const struct gkyl_dg_geom *dg_geom;
  // Spacetime whose metric is read at the positions of the nodes of the geometry (with dg_geom
  // only), or 0 for the Minkowski spacetime in the Cartesian chart.
  const struct gkyl_gr_spacetime *spacetime;
  bool use_gpu; // Whether the records are read on the GPU.
};

/**
 * Create the records of the geometry at the nodes of the cells of a range. Without a map, the
 * frame of a face node is that of gkyl_gr_metric_point_face_frame for the metric at the node and
 * the triple (normal, first and second tangents) of the face in the Cartesian wave geometry of the
 * grid (gkyl_wave_geom without a mapping), so that the faces have the frames that the
 * finite-volume solvers build for the same spacetime.
 *
 * With a map (dg_geom), the metric is that of the spacetime at the position x of each node in the
 * geometry, and the frame of a face node is that of gkyl_gr_metric_point_face_frame for this
 * metric and the triple of the face in the geometry, with lenr and shift times the area element
 * of the face, as gkyl_wave_geom builds the frames of a mapped grid in a spacetime. The terms of
 * the map come from the geometry: J e^a_i = Jc e^a at the volume nodes, the area element of the
 * face at the surface nodes, and the projection of J is that of the values Jc at the volume nodes
 * with their Gauss-Legendre weights. On the lower faces of the lowest cells of the range, rjac[0]
 * is the trace from the cell itself.
 *
 * @param inp Input parameters defined in gkyl_dg_metric_records_inp struct.
 * @return New records.
 */
struct gkyl_dg_metric_records *gkyl_dg_metric_records_new(
  const struct gkyl_dg_metric_records_inp *inp
);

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

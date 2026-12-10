#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_ref_count.h>

// Object type
typedef struct gkyl_dg_metric_records gkyl_dg_metric_records;

// Records of the geometry at the Gauss-Legendre nodes of the cells of a DG grid: at each of the
// (p+1)^(cdim-1) surface nodes of the lower face of a cell in each direction, the frame of the
// face (struct gkyl_gr_face_frame), and at each of the (p+1)^cdim volume nodes of a cell, the
// metric (struct gkyl_gr_node_metric). In a uniform geometry all cells and nodes share the records
// of the first element of the arrays: a reader takes element stride*loc of an array for the cell
// loc, and record stride*n of a block for the node n.
struct gkyl_dg_metric_records {
  int cdim; // Configuration-space dimensions.
  int stride; // 1: a record per node of every cell; 0: one record per block for all cells.
  int num_face_rec; // Records per direction in an element of face: num_surf_nodes, or 1.
  int num_vol_rec; // Records in an element of vol: num_vol_nodes, or 1.
  int num_surf_nodes; // Surface Gauss-Legendre nodes of a face.
  int num_vol_nodes; // Volume Gauss-Legendre nodes of a cell.
  // Frames of the lower faces of a cell: cdim blocks of num_face_rec struct gkyl_gr_face_frame,
  // direction by direction (a device array on the GPU).
  struct gkyl_array *face;
  // Metric at the volume nodes of a cell: num_vol_rec struct gkyl_gr_node_metric (a device array on
  // the GPU).
  struct gkyl_array *vol;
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
  bool use_gpu; // Whether the records are read on the GPU.
};

/**
 * Create the records of the geometry at the nodes of the cells of a range. The frame of a face
 * node is that of gkyl_gr_metric_point_face_frame for the metric at the node and the triple
 * (normal, first and second tangents) of the face in the Cartesian wave geometry of the grid
 * (gkyl_wave_geom without a mapping), so that the faces have the frames that the finite-volume
 * solvers build for the same spacetime.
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

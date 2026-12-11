#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>

// Object type
typedef struct gkyl_dg_gr_fluid_geom gkyl_dg_gr_fluid_geom;

// Map from computational to physical coordinates.
typedef void (*gkyl_dg_gr_fluid_geom_c2p_t)(const double *xcomp, double *xphys, void *ctx);

// Input packaged as a struct
struct gkyl_dg_gr_fluid_geom_inp {
  const struct gkyl_rect_grid *grid; // Configuration-space grid.
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  // Spacetime: the coordinates of the grid are its first cdim coordinates, the others are zero.
  const struct gkyl_gr_spacetime *spacetime;
  // Wave geometry of the grid in flat space: the triple of each face, from which the frame of
  // the face is built.
  const struct gkyl_wave_geom *geom;
  gkyl_dg_gr_fluid_geom_c2p_t c2p_func; // Computational to physical coordinates (0: identity).
  void *c2p_func_ctx; // Context for c2p_func.
};

/**
 * Create an updater that samples the geometry of a spacetime at the points where a DG fluid at
 * polynomial order 1 reads it, with the nodes of gkyl_dg_gr_maxwell_surf_and_vol_nodes: at the
 * 2^cdim interior Gauss-Legendre nodes of each cell (the node order of gkyl_dg_conf_nodal) the
 * metric, its gradient (that of the slab metric of gkyl_gr_metric_point_slab with cdim
 * coordinates) and an orthonormal frame (struct gkyl_gr_node_geom), and at the
 * 2^(cdim-1) surface Gauss-Legendre nodes of the lower face of each cell in each direction the
 * orthonormal frame of the face, its lenr and its shift (struct gkyl_gr_face_frame), and at the
 * center of each cell the frame of each direction (struct gkyl_gr_face_frame, its unit normal along
 * gamma^ij n_j of the direction). The geometry of a face is that of the metric at the node of the
 * face, so it is the same for the two cells of the face. The spacetime is evaluated on the host.
 *
 * @param inp Input parameters defined in gkyl_dg_gr_fluid_geom_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_gr_fluid_geom *gkyl_dg_gr_fluid_geom_inew(const struct gkyl_dg_gr_fluid_geom_inp *inp
);

/**
 * Size in bytes of the geometry of the interior nodes of a cell: 2^cdim struct gkyl_gr_node_geom.
 *
 * @param cbasis Configuration-space basis functions.
 * @return Size of an element of the array of node geometry.
 */
size_t gkyl_dg_gr_fluid_geom_node_size(const struct gkyl_basis *cbasis);

/**
 * Size in bytes of the frames of the lower faces of a cell: for each direction, 2^(cdim-1)
 * struct gkyl_gr_face_frame.
 *
 * @param cbasis Configuration-space basis functions.
 * @return Size of an element of the array of face frames.
 */
size_t gkyl_dg_gr_fluid_geom_face_size(const struct gkyl_basis *cbasis);

/**
 * Size in bytes of the frames of the center of a cell: one struct gkyl_gr_face_frame per
 * direction.
 *
 * @param cbasis Configuration-space basis functions.
 * @return Size of an element of the array of center frames.
 */
size_t gkyl_dg_gr_fluid_geom_center_size(const struct gkyl_basis *cbasis);

/**
 * Sample the geometry at a time on the cells of a range.
 *
 * @param up Updater.
 * @param tm Time at which the spacetime is evaluated.
 * @param range Range to sample: a sub-range of the range the arrays are defined on, which is the
 *   range of the wave geometry.
 * @param node_geom Output host array (GKYL_USER) of the geometry of the interior nodes of each
 *   cell: elements of gkyl_dg_gr_fluid_geom_node_size bytes.
 * @param face_frame Output host array (GKYL_USER) of the frames of the nodes of the lower faces
 *   of each cell, direction by direction: elements of gkyl_dg_gr_fluid_geom_face_size bytes.
 * @param center_frame Output host array (GKYL_USER) of the frames of the center of each cell,
 *   direction by direction: elements of gkyl_dg_gr_fluid_geom_center_size bytes (NULL: the frames
 *   of the centers are not computed).
 */
void gkyl_dg_gr_fluid_geom_advance(
  const struct gkyl_dg_gr_fluid_geom *up, double tm, const struct gkyl_range *range,
  struct gkyl_array *node_geom, struct gkyl_array *face_frame, struct gkyl_array *center_frame
);

/**
 * Delete the updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_gr_fluid_geom_release(struct gkyl_dg_gr_fluid_geom *up);

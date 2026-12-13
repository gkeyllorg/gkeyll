#pragma once

#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_wave_geom.h>

// Object type
typedef struct gkyl_dg_limiter_ghost gkyl_dg_limiter_ghost;

// Input packaged as a struct
struct gkyl_dg_limiter_ghost_inp {
  int dir; // Direction normal to the edge.
  enum gkyl_edge_loc edge; // Lower or upper edge.
  int num_comp; // Number of components of the state (num_basis coefficients each).
  int num_basis; // Number of basis functions (coefficient 0 is the cell average).
  // Components odd across the edge (num_comp flags; NULL if none): their ghost average is minus
  // the boundary-cell average.
  const bool *is_odd;
  // Wall whose normal is not a coordinate direction (a grid mapped by mapc2p): the wave geometry
  // of the grid, on the extended range, and the first of the three components of a vector whose
  // part along the normal of each face of the edge is odd across it (its is_odd flags are false);
  // 0 without such a wall.
  const struct gkyl_wave_geom *wall_geom;
  int wall_vec_comp;
  const struct gkyl_range *range; // Local range (at least two cells along dir).
  const struct gkyl_range *range_ext; // Extended range indexing the state.
  const struct gkyl_range *ghost_r; // Ghost range of the edge (one cell wide along dir).
  bool use_gpu; // Whether to run on the GPU.
};

/**
 * Create a new updater that sets the cell averages of the ghost cells of an edge for a slope
 * limiter that reads the cell averages of the neighbors. The ghost average of every component is
 * the linear extrapolation 2 qbar_b - qbar_i of the boundary cell b and the cell i next to it, so
 * the limiter compares the slope of the boundary cell with the one-sided difference
 * qbar_i - qbar_b on both sides; that of an odd component is -qbar_b, the mirror image. With
 * wall_geom, the vector of wall_vec_comp is extrapolated in the frames of the faces along dir:
 * with n and t_k the normal and the tangents of the face between the ghost cell and the boundary
 * cell and t'_k the tangents of the next face inward, the ghost average is the mirror image
 * v - 2 (v . n) n of v = v_b + sum_k (v_b . t_k - v_i . t'_k) t_k, with v_b and v_i the averages
 * of the boundary cell and of the cell next to it. A flow that turns with the grid along dir
 * (radial on a polar grid) then has the ghost average of its continuation across a wall along a
 * ray. The other coefficients of the ghost cells are left as they are. The
 * ghost averages may be unphysical (a negative density): the limiter must read them only through
 * differences of averages.
 *
 * @param inp Input parameters.
 * @return New updater pointer.
 */
struct gkyl_dg_limiter_ghost *gkyl_dg_limiter_ghost_inew(const struct gkyl_dg_limiter_ghost_inp *inp
);

/**
 * Create the updater on NV-GPU. See the inew method for documentation.
 */
struct gkyl_dg_limiter_ghost *gkyl_dg_limiter_ghost_cu_dev_inew(
  const struct gkyl_dg_limiter_ghost_inp *inp
);

/**
 * Set the cell averages of the ghost cells of the edge from the boundary cells.
 *
 * @param up Updater.
 * @param state State whose ghost cells of the edge are overwritten (coefficient 0 only).
 */
void gkyl_dg_limiter_ghost_advance(const struct gkyl_dg_limiter_ghost *up, struct gkyl_array *state);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_limiter_ghost_release(struct gkyl_dg_limiter_ghost *up);

#pragma once

#include <gkyl_array.h>
#include <gkyl_range.h>

// Object type
typedef struct gkyl_dg_bc_wedge gkyl_dg_bc_wedge;

// Input packaged as a struct
struct gkyl_dg_bc_wedge_inp {
  int num_comp; // Number of components of the state (num_basis coefficients each).
  int num_basis; // Number of basis functions.
  int vec_comp; // First of the three components of the vector that is rotated.
  double rot[3][3]; // Rotation applied to the vector in the ghost cells.
  const struct gkyl_range *range_ext; // Extended range indexing the state.
  const struct gkyl_range *ghost_r; // Ghost range of the edge.
  bool use_gpu; // Whether to run on the GPU.
};

/**
 * Create a new updater for the ghost cells of a wedge edge. On a grid whose map repeats up to a
 * rotation over the extent of a direction, the cells beyond an edge of that direction are the
 * cells of the opposite edge rotated: a state in the Cartesian components of the physical space
 * has, in the ghost cells, the scalars of the periodic image and its vectors rotated. The updater
 * applies the rotation to the three components of one vector, in every coefficient of the ghost
 * cells of the edge, which hold the periodic image.
 *
 * @param inp Input parameters.
 * @return New updater pointer.
 */
struct gkyl_dg_bc_wedge *gkyl_dg_bc_wedge_inew(const struct gkyl_dg_bc_wedge_inp *inp);

/**
 * Create the updater on NV-GPU. See the inew method for documentation.
 */
struct gkyl_dg_bc_wedge *gkyl_dg_bc_wedge_cu_dev_inew(const struct gkyl_dg_bc_wedge_inp *inp);

/**
 * Rotate the vector of the state in the ghost cells of the edge.
 *
 * @param up Updater.
 * @param state State whose ghost cells of the edge hold the periodic image.
 */
void gkyl_dg_bc_wedge_advance(const struct gkyl_dg_bc_wedge *up, struct gkyl_array *state);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_bc_wedge_release(struct gkyl_dg_bc_wedge *up);

#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

// Object type
typedef struct gkyl_dg_calc_pkpm_bvar gkyl_dg_calc_pkpm_bvar;

// Field direction on the exterior side of the faces of an edge of the range the updater is advanced
// on (gkyl_dg_calc_pkpm_bvar_edge).
enum gkyl_dg_pkpm_bvar_edge {
  GKYL_DG_PKPM_BVAR_EDGE_NONE = 0, // None: the edge has no exterior side.
  // The field direction of the boundary cell on the face: a field that continues through the edge.
  GKYL_DG_PKPM_BVAR_EDGE_SKIN,
  // The field direction of the boundary cell on its opposite face, at the same nodes: what a
  // boundary cell repeated beyond the edge has on the edge.
  GKYL_DG_PKPM_BVAR_EDGE_COPY,
  GKYL_DG_PKPM_BVAR_EDGE_GHOST, // The field direction of the ghost cell on the face (a held field).
  // A perfect electrical conductor: the direction of the total field with the image of the evolved
  // field in the wall, whose component along the normal of the face is reversed.
  GKYL_DG_PKPM_BVAR_EDGE_PEC_WALL,
  // A symmetry plane: the same with the components of the evolved field across the normal
  // reversed.
  GKYL_DG_PKPM_BVAR_EDGE_SYM_WALL
};

// Input packaged as a struct
struct gkyl_dg_calc_pkpm_bvar_inp {
  const struct gkyl_rect_grid *conf_grid; // Configuration-space grid.
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions (p=1 serendipity).
  // Node geometry of the configuration-space grid, with 2 nodes per direction in the
  // volume (the terms of the map at the volume nodes), which gkyl_dg_calc_pkpm_bvar_grad reads.
  const struct gkyl_dg_node_geom *node_geom;
  // Field direction on the exterior side of each edge: [d] the lower edge of direction d,
  // [d + cdim] the upper one. With an edge that is not GKYL_DG_PKPM_BVAR_EDGE_NONE the node
  // geometry has 2 nodes per direction of a face.
  enum gkyl_dg_pkpm_bvar_edge edge[2 * GKYL_MAX_CDIM];
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create new updater to compute the magnetic field unit vector b = B/|B| for the
 * PKPM model by direct normalization at the 2^cdim Gauss-Legendre nodes of each cell,
 * interpolated to the p=1 modal basis.
 *
 * Policy for a vanishing field: at a node where |B| = 0 the unit vector is set to
 * zero; the number of such nodes encountered in the last advance is available through
 * gkyl_dg_calc_pkpm_bvar_num_null_b. Only p=1 serendipity bases are supported.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_pkpm_bvar_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_pkpm_bvar *gkyl_dg_calc_pkpm_bvar_inew(
  const struct gkyl_dg_calc_pkpm_bvar_inp *inp
);

/**
 * Create new updater to compute the magnetic field unit vector on NV-GPU.
 * See new() method for documentation.
 */
struct gkyl_dg_calc_pkpm_bvar *gkyl_dg_calc_pkpm_bvar_cu_dev_inew(
  const struct gkyl_dg_calc_pkpm_bvar_inp *inp
);

/**
 * Compute the magnetic field unit vector b = B/|B| (three p=1 components).
 *
 * @param up         Updater for computing the magnetic field unit vector.
 * @param conf_range Configuration space range to compute b over (the caller passes
 *                   the extended range when b is needed in ghost cells).
 * @param em         Input total electromagnetic field [Ex, Ey, Ez, Bx, By, Bz, phi, psi].
 * @param bvar       Output magnetic field unit vector [bx, by, bz].
 */
void gkyl_dg_calc_pkpm_bvar_advance(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, struct gkyl_array *bvar
);

/**
 * Compute d_t B/|B| at the 2^cdim Gauss-Legendre nodes where b = B/|B| is defined,
 * interpolated to p=1 with the same rule (the division by |B| is done at those nodes, as for b).
 * The first-harmonic force kernels form d_t b = (I - b b) . (d_t B/|B|) from it as a product
 * with the p=1 b at their own points. Zero at nodes where |B| = 0.
 *
 * @param up         Updater for computing the magnetic field unit vector.
 * @param conf_range Configuration space range.
 * @param em         Input physical electromagnetic field [Ex, Ey, Ez, Bx, By, Bz, phi, psi].
 * @param dt_em      Input time derivative of the physical field (the Maxwell right-hand side).
 * @param dtB_over_magB Output d_t B/|B| [x, y, z].
 * @return Number of null-field nodes.
 */
int gkyl_dg_calc_pkpm_bvar_dtB_over_magB(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, const struct gkyl_array *dt_em, struct gkyl_array *dtB_over_magB
);

/**
 * Host-side wrapper for computing d_t B/|B| on device.
 */
int gkyl_dg_calc_pkpm_bvar_dtB_over_magB_cu(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, const struct gkyl_array *dt_em, struct gkyl_array *dtB_over_magB
);

/**
 * Number of Gauss-Legendre nodes at which |B| vanished in the last advance
 * (b was set to zero there).
 *
 * @param up Updater for computing the magnetic field unit vector.
 * @return Number of null-field nodes in the last advance.
 */
int gkyl_dg_calc_pkpm_bvar_num_null_b(const struct gkyl_dg_calc_pkpm_bvar *up);

/**
 * Compute the weak (surface-averaged) gradient of b, the p=1 expansions of d b_j / d x_i for
 * each of the first cdim Cartesian directions i and each component j, stored per cell as
 * [direction][component][mode] (cdim * 3 * num_basis entries): the weak gradient along each
 * coordinate a of the grid with the average of the two traces at each face, d_a b_j, and at the
 * 2^cdim Gauss-Legendre nodes of the cell d b_j / d x_i = sum_a e^a_i d_a b_j with the dual
 * vectors e^a of the node geometry, interpolated to p=1. The gradients of u, xi and rho are computed by
 * gkyl_dg_calc_pkpm_vars_in_cell_grad. The kinetic mirror terms form div b from it.
 *
 * On a face of an edge of conf_range the updater has an exterior field direction on, the trace
 * beyond the face is that direction (gkyl_dg_calc_pkpm_bvar_edge) and the cell beyond the edge is
 * not read. On every other face it is the trace of the neighbor of the cell.
 *
 * @param up         Updater for computing the magnetic field unit vector.
 * @param conf_range Configuration space range (interior cells).
 * @param bvar       Input magnetic field unit vector, defined on the extended range.
 * @param bvar_edge  Input field direction on the exterior side of the edge faces, in the ghost
 *                   cells beyond them (gkyl_dg_calc_pkpm_bvar_edge). NULL is accepted where the
 *                   updater has no exterior field direction on any edge.
 * @param grad_b     Output weak gradient of b.
 */
void gkyl_dg_calc_pkpm_bvar_grad(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *bvar, const struct gkyl_array *bvar_edge, struct gkyl_array *grad_b
);

/**
 * Host-side wrapper for computing the weak gradient of b on device.
 */
void gkyl_dg_calc_pkpm_bvar_grad_cu(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *bvar, const struct gkyl_array *bvar_edge, struct gkyl_array *grad_b
);

/**
 * Compute the field direction on the exterior side of the faces of the edges of a range, for the
 * edges the updater has one on: the p=1 expansion over the face of its values at the 2^(cdim-1)
 * Gauss-Legendre nodes of the face (in 1x the value itself), stored in the ghost cell beyond the
 * face as [component][mode of the face], 3 * num_basis / 2 entries.
 *
 * At a node of a wall whose unit normal is n (the frame of the node), with b the trace of the field
 * direction of the boundary cell, B_e the trace of its evolved field and |B| the magnitude of the
 * trace of its total field, the exterior direction is the unit vector along |B| b + (B_e' - B_e):
 * B_e' is the image of the evolved field in the wall, B_e - 2 n (n . B_e) for a perfect electrical
 * conductor and 2 n (n . B_e) - B_e for a symmetry plane. A field that is not evolved (the
 * external field) has no image: it continues through the wall. Zero where that vector vanishes.
 *
 * @param up         Updater for computing the magnetic field unit vector.
 * @param conf_range Configuration space range (interior cells), a sub-range of the extended range
 *                   the arrays are defined on.
 * @param em         Input physical evolved electromagnetic field [Ex, Ey, Ez, Bx, By, Bz, phi, psi].
 * @param tot_em     Input physical total electromagnetic field (evolved plus external).
 * @param bvar       Input magnetic field unit vector, defined on the extended range.
 * @param bvar_edge  Output field direction on the exterior side of the edge faces, in the ghost
 *                   cells beyond them.
 */
void gkyl_dg_calc_pkpm_bvar_edge(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, const struct gkyl_array *tot_em, const struct gkyl_array *bvar,
  struct gkyl_array *bvar_edge
);

/**
 * Host-side wrapper for computing the exterior field direction of the edges on device.
 */
void gkyl_dg_calc_pkpm_bvar_edge_cu(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, const struct gkyl_array *tot_em, const struct gkyl_array *bvar,
  struct gkyl_array *bvar_edge
);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_calc_pkpm_bvar_release(struct gkyl_dg_calc_pkpm_bvar *up);

/**
 * Host-side wrapper for computing the magnetic field unit vector on device.
 */
void gkyl_dg_calc_pkpm_bvar_advance_cu(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, struct gkyl_array *bvar
);

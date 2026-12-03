#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_evalf_def.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

// Object type
typedef struct gkyl_eval_on_quad_nodes gkyl_eval_on_quad_nodes;

// Map from computational to physical coordinates.
typedef void (*gkyl_eval_on_quad_nodes_c2p_t)(const double *xcomp, double *xphys, void *ctx);

// Input packaged as a struct
struct gkyl_eval_on_quad_nodes_inp {
  const struct gkyl_rect_grid *grid; // Grid.
  // Basis: its dimension and polynomial order set the nodes (poly_order + 1 per direction).
  const struct gkyl_basis *basis;
  const struct gkyl_range *range; // Range whose cells are sampled.
  int num_ret_vals; // Number of values the function returns.
  evalf_t eval; // Function to sample, eval(t, x, fout, ctx).
  void *ctx; // Context for eval.
  gkyl_eval_on_quad_nodes_c2p_t c2p_func; // Computational to physical coordinates (0: identity).
  void *c2p_func_ctx; // Context for c2p_func.
};

/**
 * Create an updater that samples a function at the (p+1)^ndim Gauss-Legendre points of each cell
 * of a range (row-major order of the points, the last direction fastest, as in the projection
 * updaters), without projecting it on a basis: the values an updater that works at those points
 * takes directly. At p = 1 they are the values there of the expansion that gkyl_proj_on_basis
 * with p + 1 points per direction gives. The physical coordinates of the points are computed
 * once, in the constructor. The function is evaluated on the host.
 *
 * @param inp Input parameters defined in gkyl_eval_on_quad_nodes_inp struct.
 * @return New updater pointer.
 */
struct gkyl_eval_on_quad_nodes *gkyl_eval_on_quad_nodes_inew(
  const struct gkyl_eval_on_quad_nodes_inp *inp
);

/**
 * Number of Gauss-Legendre points per cell of a basis, (poly_order + 1)^ndim.
 *
 * @param basis Basis.
 * @return Number of points.
 */
int gkyl_eval_on_quad_nodes_num_nodes(const struct gkyl_basis *basis);

/**
 * Sample the function at a time on the cells of the range of the updater.
 *
 * @param up Updater.
 * @param tm Time at which the function is evaluated.
 * @param out Output host array indexed by the range of the updater, with num_ret_vals times the
 *   number of points components per cell: value c at point q is component q * num_ret_vals + c.
 */
void gkyl_eval_on_quad_nodes_advance(
  const struct gkyl_eval_on_quad_nodes *up, double tm, struct gkyl_array *out
);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_eval_on_quad_nodes_release(struct gkyl_eval_on_quad_nodes *up);

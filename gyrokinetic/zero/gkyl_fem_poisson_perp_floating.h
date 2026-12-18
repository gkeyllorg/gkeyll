#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_comm.h>
#include <gkyl_fem_poisson_bctype.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

// Maximum number of floating sets (the lower-x boundary and the biased lines).
#define GKYL_FEM_POISSON_PERP_FLOATING_MAX_SETS 2

// Object type
typedef struct gkyl_fem_poisson_perp_floating gkyl_fem_poisson_perp_floating;

// Input parameters for the perpendicular Poisson solver with floating potentials.
struct gkyl_fem_poisson_perp_floating_inp {
  const struct gkyl_rect_grid *grid; // Configuration-space grid (2x or 3x).
  struct gkyl_basis basis; // Configuration-space basis (p=1).
  const struct gkyl_range *local; // Local range in which to solve.
  const struct gkyl_range *local_ext; // Local extended range.
  struct gkyl_poisson_bc *bcs; // Perpendicular boundary conditions.
  struct gkyl_poisson_bias_line_list *bias_line_list; // Biased lines (NULL if none).
  bool float_lower_x; // Whether the (Dirichlet) lower-x boundary floats; its value is ignored.
  bool float_bias_lines; // Whether the biased lines float as one set; their values are ignored.
  struct gkyl_array *epsilon; // Polarization weight (permittivity) tensor.
  struct gkyl_comm *comm; // Communicator to reduce over ranks.
  bool use_gpu; // Whether to run on the GPU.
};

/**
 * Create a new updater solving the perpendicular Poisson problem
 *   - nabla_perp . (epsilon nabla_perp phi) = rho
 * in which the potential on each floating set (the lower-x boundary, the biased lines, or
 * both) is an unknown constant fixed by requiring that the set carries no net charge. The
 * solution is phi = phi_g + sum_k Phi_k psi_k, with phi_g the solution with the floating sets
 * grounded and psi_k the response to a unit potential on set k (computed once here). With
 * a(u,v) = int epsilon grad_perp u . grad_perp v, the potentials solve
 *   sum_l a(psi_k,psi_l) Phi_l = int rho psi_k - a(psi_k,phi_0),
 * where phi_0 is the grounded solution with rho = 0. Nonzero Neumann values are not supported.
 * Free using gkyl_fem_poisson_perp_floating_release.
 *
 * @param inp Input parameters.
 * @return New updater pointer.
 */
struct gkyl_fem_poisson_perp_floating *gkyl_fem_poisson_perp_floating_inew(
  const struct gkyl_fem_poisson_perp_floating_inp *inp
);

/**
 * Solve for the potential with the floating sets grounded, and for the floating potentials.
 *
 * @param up Updater object.
 * @param rho Right-hand side (DG, on local).
 * @param phi Output potential with the floating sets grounded (DG, on local).
 */
void gkyl_fem_poisson_perp_floating_advance(
  struct gkyl_fem_poisson_perp_floating *up, struct gkyl_array *rho, struct gkyl_array *phi
);

/**
 * Add the response of the floating sets, sum_k Phi_k psi_k, to a grounded potential.
 *
 * @param up Updater object.
 * @param phi Potential to increment (DG, on local).
 */
void gkyl_fem_poisson_perp_floating_accumulate(
  const struct gkyl_fem_poisson_perp_floating *up, struct gkyl_array *phi
);

/**
 * Number of floating sets, ordered as the lower-x boundary (if floating) then the biased lines.
 *
 * @param up Updater object.
 * @return Number of floating sets.
 */
int gkyl_fem_poisson_perp_floating_num_sets(const struct gkyl_fem_poisson_perp_floating *up);

/**
 * Floating potentials computed by the last advance (host memory).
 *
 * @param up Updater object.
 * @return Potential of each floating set.
 */
const double *gkyl_fem_poisson_perp_floating_potentials(
  const struct gkyl_fem_poisson_perp_floating *up
);

/**
 * Response to a unit potential on a floating set, all other boundary and bias values zero.
 *
 * @param up Updater object.
 * @param set Index of the floating set.
 * @return Unit response (DG, on local).
 */
const struct gkyl_array *gkyl_fem_poisson_perp_floating_response(
  const struct gkyl_fem_poisson_perp_floating *up, int set
);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_fem_poisson_perp_floating_release(struct gkyl_fem_poisson_perp_floating *up);

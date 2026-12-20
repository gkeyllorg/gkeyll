#pragma once

#include <stdbool.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_velocity_map.h>

// Object type.
typedef struct gkyl_dg_vlasov_wall gkyl_dg_vlasov_wall;

// Hamiltonian of a particle at a point of a wall, in the momentum components p_a the velocity
// directions of the grid carry: lapse (sqrt(1 + Q_ab p_a p_b) - s_a p_a) for a relativistic
// species, Q_ab p_a p_b / 2 - s_a p_a otherwise, up to terms that do not depend on the momentum.
struct gkyl_dg_vlasov_wall_point {
  double mom_metric[3][3]; // Q_ab, symmetric and positive definite.
  double shift[3]; // s_a.
};

/**
 * Hamiltonian of a particle at a point of a wall.
 *
 * @param dir Configuration-space direction the wall is normal to.
 * @param edge Edge of the wall: 0 lower, 1 upper.
 * @param xc Computational coordinates of the point (one per configuration-space direction).
 * @param wall_point On output, the Hamiltonian at the point.
 * @param ctx Context of the function.
 */
typedef void (*gkyl_dg_vlasov_wall_point_t)(
  int dir, int edge, const double *xc, struct gkyl_dg_vlasov_wall_point *wall_point, void *ctx
);

// Input of the wall updater.
struct gkyl_dg_vlasov_wall_inp {
  const struct gkyl_rect_grid *phase_grid; // Phase-space grid.
  const struct gkyl_basis *phase_basis; // Phase-space basis.
  int cdim; // Number of configuration-space directions.
  const struct gkyl_range *phase_range; // Phase-space range the species is updated on.
  // Equation object of the species: its boundary surface term gives the flux of a boundary cell
  // through a face of the edge of the domain.
  const struct gkyl_dg_eqn *equation;
  // Velocity map of the species: the momentum of each computational velocity coordinate.
  const struct gkyl_vlasov_velocity_map *vel_map;
  // Whether the lower and the upper edge of each configuration-space direction are walls (only
  // the edges this range holds).
  bool is_wall[GKYL_MAX_CDIM][2];
  bool is_rel; // Whether the Hamiltonian is the relativistic one.
  // Hamiltonian at the points of the walls. NULL: Q is the identity and s is zero.
  gkyl_dg_vlasov_wall_point_t wall_point;
  void *wall_point_ctx; // Context of wall_point.
  bool use_gpu; // Whether the updater runs on the device.
};

/**
 * Create a new updater of the reflecting walls of a kinetic species: walls at rest in the
 * coordinates of the grid, normal to a configuration-space direction d whose momentum the grid
 * carries (velocity direction d).
 *
 * A particle that reaches the wall leaves it with the momentum of the same Hamiltonian and the
 * same momentum components along the other directions: with A = Q_dd, B = sum_{b != d} Q_db p_b,
 * C = sum_{b, c != d} Q_bc p_b p_c - B^2 / A, q = sqrt(A) (p_d + B / A) and V = s_d / sqrt(A), the
 * image of q is (2 V W - (1 + V^2) q) / (1 - V^2), W = sqrt(1 + C + q^2), for a relativistic
 * species, and 2 V - q otherwise.
 *
 * The updater acts on the flux of the boundary cells through the wall with nothing beyond the
 * wall, which the solver of the species computes when the ghost cells of the wall are empty: the
 * flux that leaves along each line of p_d (at the Gauss-Legendre nodes of the other coordinates
 * of the face) is integrated over the pieces of each cell that map into one cell of the line,
 * against the Legendre polynomials of that cell at the image momentum, and the flux this gives
 * is added to the right-hand side of that cell with the opposite sign. An image beyond the
 * velocity grid goes to the cell at the end of the line. The number of particles that crosses
 * the wall is then zero to round-off, for every Hamiltonian and velocity map; on a velocity grid
 * whose cells map into cells (a uniform grid symmetric about zero, with V = 0 and B = 0) the
 * update equals that of ghost cells holding the mirror image of the boundary cells.
 *
 * @param inp Input parameters.
 * @return New updater.
 */
struct gkyl_dg_vlasov_wall *gkyl_dg_vlasov_wall_inew(const struct gkyl_dg_vlasov_wall_inp *inp);

/**
 * Add the flux that returns from the walls to the right-hand side of the boundary cells.
 *
 * @param up Updater.
 * @param fin Distribution function, with empty ghost cells beyond the walls.
 * @param rhs Right-hand side, incremented in the boundary cells of the walls. It already holds
 *   the flux that leaves through the walls.
 */
void gkyl_dg_vlasov_wall_advance(
  struct gkyl_dg_vlasov_wall *up, const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Release the updater.
 *
 * @param up Updater.
 */
void gkyl_dg_vlasov_wall_release(struct gkyl_dg_vlasov_wall *up);

#pragma once

// Private header of dg_vlasov_wall: the object and the functions of one boundary cell, static and
// GKYL_CU_DH so that the host and the device loops call the same code.

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_vlasov_wall.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

// Largest number of basis functions of a phase-space cell (the tensor basis of order 2 in 2x3v).
#define GKYL_DG_VLASOV_WALL_MAX_BASIS 243
// Largest number of Gauss-Legendre nodes of a cell along a velocity direction.
#define GKYL_DG_VLASOV_WALL_MAX_NODES 4
// Largest number of Gauss-Legendre points of a piece of a cell.
#define GKYL_DG_VLASOV_WALL_MAX_QUAD 8
// Number of values of a point of a wall: Q_ab (9) and s_a (3).
#define GKYL_DG_VLASOV_WALL_POINT_SIZE 12
// Number of Newton iterations that invert the velocity map of a cell.
#define GKYL_DG_VLASOV_WALL_NUM_NEWTON 4

// Nodes and tables of the walls normal to one configuration-space direction. A face of such a
// wall has the coordinates of the other configuration-space directions and of every velocity
// direction; its lines run along the velocity direction of the wall, at the tangential nodes:
// the tensor products of the Gauss-Legendre nodes of the other coordinates.
struct dg_vlasov_wall_dir {
  int num_conf_nodes; // Tangential nodes in configuration space.
  int num_vel_nodes; // Tangential nodes in velocity space.
  // Reference coordinates of the tangential nodes in configuration space (cdim per node; the
  // entry of the direction of the wall is not used) and in velocity space (vdim per node).
  struct gkyl_array *conf_node_coords, *vel_node_coords;
  // Weight of each tangential node (configuration node * num_vel_nodes + velocity node).
  struct gkyl_array *tan_weights;
  int num_face_modes; // Basis functions that do not depend on the coordinate normal to the wall.
  struct gkyl_array *face_modes; // Their indices in the basis (integers).
  // Legendre coefficients, along the line, of each such basis function at each tangential node:
  // [mode * num_line_nodes + order] per node.
  struct gkyl_array *line_coefs;
};

// One wall.
struct dg_vlasov_wall_edge {
  bool is_active; // Whether the edge is a wall whose normal momentum the grid carries.
  int dir; // Configuration-space direction the wall is normal to.
  int side; // -1: lower edge, +1: upper edge.
  struct gkyl_range skin; // Boundary cells of the wall in phase space.
  // Strides of the cells of the wall in out_modes (phase-space directions) and in points
  // (configuration-space directions); zero along dir.
  long stride[GKYL_MAX_DIM], conf_stride[GKYL_MAX_CDIM];
  // Coefficients, on the basis functions that do not depend on the normal coordinate, of the
  // boundary surface term of each boundary cell with nothing beyond the wall.
  struct gkyl_array *out_modes;
  // Hamiltonian at the tangential configuration-space nodes of each cell of the wall
  // (GKYL_DG_VLASOV_WALL_POINT_SIZE values per node).
  struct gkyl_array *points;
  // Basis functions at the nodes of the face of a boundary cell on the wall: num_basis values
  // per node (conf node * num_vel_nodes + vel node) * num_line_nodes + line node.
  struct gkyl_array *basis_face;
};

struct gkyl_dg_vlasov_wall {
  struct gkyl_rect_grid grid; // Phase-space grid.
  int cdim, vdim, pdim; // Dimensions.
  int num_basis; // Number of basis functions of a phase-space cell.
  struct gkyl_range phase_range; // Phase-space range the species is updated on.
  struct gkyl_range vel_range; // Velocity-space range of the velocity map.
  const struct gkyl_dg_eqn *equation; // Equation object of the species.
  const struct gkyl_vlasov_velocity_map *vel_map; // Velocity map of the species.
  const struct gkyl_array *vmap; // Its map (four coefficients per velocity direction).
  bool is_rel; // Whether the Hamiltonian is the relativistic one.

  int num_line_nodes; // Gauss-Legendre nodes of a cell along a line.
  double line_nodes[GKYL_DG_VLASOV_WALL_MAX_NODES], line_weights[GKYL_DG_VLASOV_WALL_MAX_NODES];
  // Legendre polynomials at the nodes of a line: [node][order].
  double line_pol[GKYL_DG_VLASOV_WALL_MAX_NODES][GKYL_DG_VLASOV_WALL_MAX_NODES];
  int num_quad; // Gauss-Legendre points of a piece of a cell.
  double quad_nodes[GKYL_DG_VLASOV_WALL_MAX_QUAD], quad_weights[GKYL_DG_VLASOV_WALL_MAX_QUAD];

  struct dg_vlasov_wall_dir dirs[GKYL_MAX_CDIM];
  struct dg_vlasov_wall_edge edges[GKYL_MAX_CDIM][2];

  bool use_gpu; // Whether the updater runs on the device.
  // The updater on the device, whose arrays, equation and velocity map are the device ones (the
  // updater itself on the host).
  struct gkyl_dg_vlasov_wall *on_dev;
};

// Image of the momentum along a line of a wall.
struct dg_vlasov_wall_line {
  double sqrt_a; // sqrt(A).
  double b_over_a; // B / A.
  double c; // C.
  double v; // V.
  bool is_rel; // Whether the Hamiltonian is the relativistic one.
};

// Legendre polynomials of orders 0 to num - 1 at x.
GKYL_CU_DH static inline void
dg_vlasov_wall_legendre(int num, double x, double *pol)
{
  pol[0] = 1.0;
  if (num > 1) {
    pol[1] = x;
  }
  for (int k = 2; k < num; ++k) {
    pol[k] = ((2 * k - 1) * x * pol[k - 1] - (k - 1) * pol[k - 2]) / k;
  }
}

// Momentum of the reference coordinate xi of a velocity cell, from the four coefficients of the
// velocity map of a direction (orthonormal Legendre polynomials).
GKYL_CU_DH static inline double
dg_vlasov_wall_vmap(const double *coefs, double xi)
{
  return 0.7071067811865476 * coefs[0] + 1.224744871391589 * coefs[1] * xi +
         0.7905694150420949 * coefs[2] * (3.0 * xi * xi - 1.0) +
         0.9354143466934853 * coefs[3] * (5.0 * xi * xi - 3.0) * xi;
}

// Derivative of the momentum with respect to the reference coordinate.
GKYL_CU_DH static inline double
dg_vlasov_wall_vmap_der(const double *coefs, double xi)
{
  return 1.224744871391589 * coefs[1] + 4.743416490252569 * coefs[2] * xi +
         0.9354143466934853 * coefs[3] * (15.0 * xi * xi - 3.0);
}

// Reference coordinate of a momentum in a velocity cell, kept in the cell: a momentum beyond an
// end of the cell gives that end.
GKYL_CU_DH static inline double
dg_vlasov_wall_vmap_inv(const double *coefs, double mom)
{
  double mom_lo = dg_vlasov_wall_vmap(coefs, -1.0), mom_up = dg_vlasov_wall_vmap(coefs, 1.0);
  double xi = fmin(fmax(2.0 * (mom - mom_lo) / (mom_up - mom_lo) - 1.0, -1.0), 1.0);
  for (int it = 0; it < GKYL_DG_VLASOV_WALL_NUM_NEWTON; ++it) {
    double res = dg_vlasov_wall_vmap(coefs, xi) - mom;
    xi = fmin(fmax(xi - res / dg_vlasov_wall_vmap_der(coefs, xi), -1.0), 1.0);
  }
  return xi;
}

// Image of a momentum along a line of a wall (gkyl_dg_vlasov_wall_inew).
GKYL_CU_DH static inline double
dg_vlasov_wall_image(const struct dg_vlasov_wall_line *line, double mom)
{
  double q = line->sqrt_a * (mom + line->b_over_a), v = line->v;
  double q_image = 2.0 * v - q;
  if (line->is_rel) {
    double energy = sqrt(1.0 + line->c + q * q);
    q_image = (2.0 * v * energy - (1.0 + v * v) * q) / ((1.0 - v) * (1.0 + v));
  }
  return q_image / line->sqrt_a - line->b_over_a;
}

// Index of a boundary cell of a wall in the arrays of the wall, from its strides.
GKYL_CU_DH static inline long
dg_vlasov_wall_cell(int ndim, const long *stride, const int *lower, const int *idx)
{
  long loc = 0;
  for (int d = 0; d < ndim; ++d) {
    loc += stride[d] * (idx[d] - lower[d]);
  }
  return loc;
}

// Coefficients of the map of velocity direction vel_dir in the velocity cell of a phase-space
// cell, with the index of that direction replaced by cell.
GKYL_CU_DH static inline const double *
dg_vlasov_wall_vmap_coefs(
  const struct gkyl_dg_vlasov_wall *up, const int *idx, int vel_dir, int cell
)
{
  int idx_vel[GKYL_MAX_DIM];
  for (int b = 0; b < up->vdim; ++b) {
    idx_vel[b] = idx[up->cdim + b];
  }
  idx_vel[vel_dir] = cell;
  const double *vmap =
    (const double *)gkyl_array_cfetch(up->vmap, gkyl_range_idx(&up->vel_range, idx_vel));
  return vmap + 4 * vel_dir;
}

// Cell of the line through a phase-space cell that holds a momentum: the last cell whose lower
// end is not above it, and the first cell of the line for a momentum below the grid.
GKYL_CU_DH static inline int
dg_vlasov_wall_find_cell(
  const struct gkyl_dg_vlasov_wall *up, const int *idx, int vel_dir, double mom
)
{
  int lo = up->vel_range.lower[vel_dir], hi = up->vel_range.upper[vel_dir];
  while (lo < hi) {
    int mid = (lo + hi + 1) / 2;
    double mom_lo = dg_vlasov_wall_vmap(dg_vlasov_wall_vmap_coefs(up, idx, vel_dir, mid), -1.0);
    if (mom_lo <= mom) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

/**
 * Boundary surface term of a boundary cell of a wall with nothing beyond the wall, on the basis
 * functions that do not depend on the coordinate normal to the wall: with F the flux through the
 * face along the direction of the wall, the term on basis function k is
 * -side (2 / dx) int F psi_k dS, so F = -side dx sum_k term_k psi_k over these functions.
 *
 * @param up Updater.
 * @param edge Wall.
 * @param idx Phase-space index of the boundary cell.
 * @param f_skin Distribution function of the boundary cell.
 * @param out_modes On output, the term on each such basis function.
 */
GKYL_CU_DH static inline void
dg_vlasov_wall_out_modes(
  const struct gkyl_dg_vlasov_wall *up, const struct dg_vlasov_wall_edge *edge, const int *idx,
  const double *f_skin, double *out_modes
)
{
  int dir = edge->dir, idx_ghost[GKYL_MAX_DIM];
  double xc_skin[GKYL_MAX_DIM], xc_ghost[GKYL_MAX_DIM];
  for (int d = 0; d < up->pdim; ++d) {
    idx_ghost[d] = idx[d];
  }
  idx_ghost[dir] += edge->side;
  gkyl_rect_grid_cell_center(&up->grid, idx, xc_skin);
  gkyl_rect_grid_cell_center(&up->grid, idx_ghost, xc_ghost);

  double f_empty[GKYL_DG_VLASOV_WALL_MAX_BASIS], term[GKYL_DG_VLASOV_WALL_MAX_BASIS];
  for (int k = 0; k < up->num_basis; ++k) {
    f_empty[k] = 0.0;
    term[k] = 0.0;
  }
  // The boundary surface term takes the face between the cell and its neighbour on the side
  // -edge: the ghost cell beyond the wall.
  up->equation->boundary_surf_term(
    up->equation, dir, xc_ghost, xc_skin, up->grid.dx, up->grid.dx, idx_ghost, idx, -edge->side,
    f_empty, f_skin, term
  );
  const struct dg_vlasov_wall_dir *wd = &up->dirs[dir];
  const int *face_modes = (const int *)gkyl_array_cfetch(wd->face_modes, 0);
  for (int m = 0; m < wd->num_face_modes; ++m) {
    out_modes[m] = term[face_modes[m]];
  }
}

/**
 * Add the flux that returns from a wall to the right-hand side of one boundary cell: on each line
 * through the cell, the flux that leaves the cells whose images lie in it.
 *
 * @param up Updater.
 * @param edge Wall.
 * @param idx Phase-space index of the boundary cell.
 * @param rhs Right-hand side of the cell, incremented.
 */
GKYL_CU_DH static inline void
dg_vlasov_wall_push_cell(
  const struct gkyl_dg_vlasov_wall *up, const struct dg_vlasov_wall_edge *edge, const int *idx,
  double *GKYL_RESTRICT rhs
)
{
  int cdim = up->cdim, vdim = up->vdim, dir = edge->dir, num_basis = up->num_basis;
  int num_line = up->num_line_nodes;
  const struct dg_vlasov_wall_dir *wd = &up->dirs[dir];
  const int *lower = edge->skin.lower;
  int cell_lo = up->vel_range.lower[dir], cell_up = up->vel_range.upper[dir];
  int cell = idx[cdim + dir];

  const double *points = (const double *)gkyl_array_cfetch(
    edge->points, dg_vlasov_wall_cell(cdim, edge->conf_stride, lower, idx)
  );
  const double *coefs_cell = dg_vlasov_wall_vmap_coefs(up, idx, dir, cell);
  double mom_lo = dg_vlasov_wall_vmap(coefs_cell, -1.0);
  double mom_up = dg_vlasov_wall_vmap(coefs_cell, 1.0);

  int idx_src[GKYL_MAX_DIM];
  for (int d = 0; d < up->pdim; ++d) {
    idx_src[d] = idx[d];
  }

  for (int nc = 0; nc < wd->num_conf_nodes; ++nc) {
    const double *point = points + GKYL_DG_VLASOV_WALL_POINT_SIZE * nc;
    for (int nv = 0; nv < wd->num_vel_nodes; ++nv) {
      int node = nc * wd->num_vel_nodes + nv;
      // Image of the momentum on the line: the momenta of the other velocity directions are
      // those of the node.
      const double *vel_node = (const double *)gkyl_array_cfetch(wd->vel_node_coords, nv);
      double mom_tan[3] = {0.0, 0.0, 0.0};
      for (int b = 0; b < vdim; ++b) {
        mom_tan[b] =
          dg_vlasov_wall_vmap(dg_vlasov_wall_vmap_coefs(up, idx, b, idx[cdim + b]), vel_node[b]);
      }
      mom_tan[dir] = 0.0;
      double a = point[3 * dir + dir], b_lin = 0.0, c_sq = 0.0;
      for (int b = 0; b < vdim; ++b) {
        b_lin += point[3 * dir + b] * mom_tan[b];
        for (int c = 0; c < vdim; ++c) {
          c_sq += point[3 * b + c] * mom_tan[b] * mom_tan[c];
        }
      }
      struct dg_vlasov_wall_line line;
      line.sqrt_a = sqrt(a);
      line.b_over_a = b_lin / a;
      line.c = c_sq - b_lin * b_lin / a;
      line.v = point[9 + dir] / sqrt(a);
      line.is_rel = up->is_rel;

      // The momenta whose images lie in the cell: an interval of the line, which reaches the end
      // of the grid for the cell at the other end of the line (images beyond the grid).
      double pre_lo = dg_vlasov_wall_image(&line, mom_up);
      double pre_up = dg_vlasov_wall_image(&line, mom_lo);
      int src_lo = cell_lo, src_up = cell_up;
      double xi_lo = -1.0, xi_up = 1.0;
      if (cell != cell_up) {
        src_lo = dg_vlasov_wall_find_cell(up, idx, dir, pre_lo);
        xi_lo = dg_vlasov_wall_vmap_inv(dg_vlasov_wall_vmap_coefs(up, idx, dir, src_lo), pre_lo);
      }
      if (cell != cell_lo) {
        src_up = dg_vlasov_wall_find_cell(up, idx, dir, pre_up);
        xi_up = dg_vlasov_wall_vmap_inv(dg_vlasov_wall_vmap_coefs(up, idx, dir, src_up), pre_up);
      }

      // Legendre coefficients of the flux that arrives: the flux that leaves each piece,
      // integrated against the Legendre polynomials of the cell at the image momentum.
      double arrive[GKYL_DG_VLASOV_WALL_MAX_NODES] = {0.0};
      for (int src = src_lo; src <= src_up; ++src) {
        idx_src[cdim + dir] = src;
        const double *out_modes = (const double *)gkyl_array_cfetch(
          edge->out_modes, dg_vlasov_wall_cell(up->pdim, edge->stride, lower, idx_src)
        );
        double leave[GKYL_DG_VLASOV_WALL_MAX_NODES] = {0.0};
        const double *line_coefs = (const double *)gkyl_array_cfetch(wd->line_coefs, node);
        for (int m = 0; m < wd->num_face_modes; ++m) {
          for (int j = 0; j < num_line; ++j) {
            leave[j] += out_modes[m] * line_coefs[m * num_line + j];
          }
        }
        const double *coefs_src = dg_vlasov_wall_vmap_coefs(up, idx, dir, src);
        double left = src == src_lo ? xi_lo : -1.0, right = src == src_up ? xi_up : 1.0;
        double mid = 0.5 * (left + right), half = 0.5 * (right - left);
        for (int g = 0; g < up->num_quad; ++g) {
          double xi = mid + half * up->quad_nodes[g];
          double pol[GKYL_DG_VLASOV_WALL_MAX_NODES], flux = 0.0;
          dg_vlasov_wall_legendre(num_line, xi, pol);
          for (int j = 0; j < num_line; ++j) {
            flux += leave[j] * pol[j];
          }
          double mom_image = dg_vlasov_wall_image(&line, dg_vlasov_wall_vmap(coefs_src, xi));
          dg_vlasov_wall_legendre(num_line, dg_vlasov_wall_vmap_inv(coefs_cell, mom_image), pol);
          for (int k = 0; k < num_line; ++k) {
            arrive[k] += (k + 0.5) * up->quad_weights[g] * half * flux * pol[k];
          }
        }
      }

      // The flux that arrives at the nodes of the line, added to the right-hand side with the
      // sign opposite to that of the flux that left.
      const double *tan_weight = (const double *)gkyl_array_cfetch(wd->tan_weights, node);
      for (int q = 0; q < num_line; ++q) {
        const double *basis_face =
          (const double *)gkyl_array_cfetch(edge->basis_face, (long)node * num_line + q);
        double flux = 0.0;
        for (int k = 0; k < num_line; ++k) {
          flux += arrive[k] * up->line_pol[q][k];
        }
        double fac = -2.0 * tan_weight[0] * up->line_weights[q] * flux;
        for (int k = 0; k < num_basis; ++k) {
          rhs[k] += fac * basis_face[k];
        }
      }
    }
  }
}

#ifdef GKYL_HAVE_CUDA
/**
 * Device twin of gkyl_dg_vlasov_wall_advance.
 *
 * @param up Updater.
 * @param fin Distribution function (device array).
 * @param rhs Right-hand side (device array), incremented in the boundary cells of the walls.
 */
void gkyl_dg_vlasov_wall_advance_cu(
  struct gkyl_dg_vlasov_wall *up, const struct gkyl_array *fin, struct gkyl_array *rhs
);
#endif

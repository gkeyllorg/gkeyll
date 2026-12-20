#pragma once

#include <gkyl_chart.h>
#include <gkyl_dg_geom.h>
#include <gkyl_evalf_def.h>
#include <gkyl_gr_stationary.h>
#include <gkyl_rect_grid.h>

// Geometry of a kinetic species from a chart and a spacetime: the functions of position (and of
// momentum, for the Hamiltonians) that the triad and canonical Poisson-bracket solvers sample,
// from the metric of the spacetime pulled back to the chart. The species has vdim velocity
// directions along the first vdim directions of the chart context, the first ndim of which the
// grid carries; the directions from ndim up to vdim are those of a symmetry of the metric, and
// the directions beyond vdim are not part of the motion: with vdim < 3 the species moves on the
// surface of the first vdim directions with the metric that surface inherits, to which the shift
// must be tangent.
struct gkyl_vlasov_chart_geom_ctx {
  // Chart, spacetime, coordinates of the directions and held values; ndim is the number of
  // coordinates of position the functions below are passed.
  struct gkyl_chart_metric_ctx chart_ctx;
  int vdim; // Number of velocity directions.
  // Mapping of the grid into the coordinates of the chart (mapc2p 0: the grid has the coordinates
  // of the chart). With it the functions below take computational coordinates and give the
  // metric and the shift in the basis of the computational coordinates: those of the chart taken
  // through the tangent vectors of the cubic interpolant of the map (gkyl_dg_geom_map_cell),
  // which are continuous from cell to cell. The functions of the vierbein are those of a grid
  // without a mapping (the gradient of the vierbein needs the second derivatives of the map).
  const struct gkyl_rect_grid *map_grid; // Grid of the mapping.
  evalf_t mapc2p; // Mapping function.
  void *mapc2p_ctx; // Context of mapc2p.
  struct gkyl_dg_geom_map_cell map_cell; // Cubic of the cell of the last point evaluated.
};

/**
 * Position and tangent vectors of the mapping of the context at a point: the cubic interpolant of
 * mapc2p in the cell of the point (gkyl_dg_geom_map_cell_eval), which the metric of a mapped grid
 * is taken through. A point on a face of a cell takes the cubic of the cell above it (the cubic
 * is C^1, so the position and the tangents are those of either cell). The context must have a
 * mapping.
 *
 * @param geom_ctx Context with a mapping (keeps the cubic of the cell of the point).
 * @param xn Computational coordinates of the point (map_grid->ndim of them).
 * @param x On output, the coordinates of the chart at the point.
 * @param tang On output, tang[k] = d x / d xi_k along the computational coordinates xi (the unit
 *   vector of direction k beyond the dimension of the grid).
 */
void gkyl_vlasov_chart_geom_map_eval(
  struct gkyl_vlasov_chart_geom_ctx *geom_ctx, const double *xn, struct gkyl_vec3 *x,
  struct gkyl_vec3 tang[3]
);

/**
 * Covariant vierbein e_i^a of the triad solvers: the triad made by Gram-Schmidt of the coordinate
 * basis from the last direction to the first (the last leg along the last direction, the first
 * along the gradient of the first coordinate), which is the upper triangular Cholesky factor of
 * the first vdim x vdim block of the spatial metric, h_ij = e_i^a e_j^a with e_i^a = 0 for a < i
 * (gkyl_gr_metric_point_triad). With three velocity directions its legs are those of the frame of
 * gkyl_gr_metric_point_face_frame for the coordinate directions. Sets vdim * vdim values,
 * fout[i * vdim + a] = e_i^a (coordinate index i, frame index a).
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the vierbein.
 * @param ctx Pointer to a struct gkyl_vlasov_chart_geom_ctx.
 */
void gkyl_vlasov_chart_geom_eval_vierbein(double t, const double *xn, double *fout, void *ctx);

/**
 * Contravariant vierbein e_a^i, the legs of the triad: the inverse of the covariant vierbein.
 * Sets vdim * vdim values, fout[a * vdim + i] = e_a^i.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the contravariant vierbein.
 * @param ctx Pointer to a struct gkyl_vlasov_chart_geom_ctx.
 */
void gkyl_vlasov_chart_geom_eval_vierbein_inv(double t, const double *xn, double *fout, void *ctx);

/**
 * Gradient of the covariant vierbein, from the derivatives of the metric
 * (gkyl_gr_metric_point_triad_grad). Sets vdim^3 values, fout[vdim * vdim * k + i * vdim + a] =
 * d_k e_i^a, zero along the directions k the grid does not carry.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the gradient of the vierbein.
 * @param ctx Pointer to a struct gkyl_vlasov_chart_geom_ctx.
 */
void gkyl_vlasov_chart_geom_eval_vierbein_gradient(
  double t, const double *xn, double *fout, void *ctx
);

/**
 * Hamiltonian of the general relativistic triad solver, H = alpha sqrt(1 + p_a p_a) - p_a e_i^a
 * beta^i, with p_a the momentum along the legs of the triad. Sets 1 value.
 *
 * @param t Time.
 * @param xn Point of phase space: ndim coordinates, then vdim momenta.
 * @param fout On output, the Hamiltonian.
 * @param ctx Pointer to a struct gkyl_vlasov_chart_geom_ctx.
 */
void gkyl_vlasov_chart_geom_eval_triad_gr_hamil(double t, const double *xn, double *fout, void *ctx);

/**
 * Spatial metric h_ij of the canonical Poisson-bracket solvers (that of the first vdim
 * directions). Sets vdim (vdim + 1) / 2 values, the upper triangle by rows (11, 12, 13, 22, 23,
 * 33 with vdim = 3).
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the metric.
 * @param ctx Pointer to a struct gkyl_vlasov_chart_geom_ctx.
 */
void gkyl_vlasov_chart_geom_eval_h_ij(double t, const double *xn, double *fout, void *ctx);

/**
 * Inverse h^ij of the spatial metric of the first vdim directions, in the layout of
 * gkyl_vlasov_chart_geom_eval_h_ij.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the inverse metric.
 * @param ctx Pointer to a struct gkyl_vlasov_chart_geom_ctx.
 */
void gkyl_vlasov_chart_geom_eval_h_ij_inv(double t, const double *xn, double *fout, void *ctx);

/**
 * Square root of the determinant of the spatial metric of the first vdim directions. Sets 1
 * value.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the square root of the determinant.
 * @param ctx Pointer to a struct gkyl_vlasov_chart_geom_ctx.
 */
void gkyl_vlasov_chart_geom_eval_sqrt_det_h(double t, const double *xn, double *fout, void *ctx);

/**
 * Hamiltonian of the canonical Poisson-bracket solver, H = h^ij p_i p_j / 2 - beta^i p_i, with
 * p_i the covariant momentum in the basis of the chart. Sets 1 value.
 *
 * @param t Time.
 * @param xn Point of phase space: ndim coordinates, then vdim momenta.
 * @param fout On output, the Hamiltonian.
 * @param ctx Pointer to a struct gkyl_vlasov_chart_geom_ctx.
 */
void gkyl_vlasov_chart_geom_eval_canonical_hamil(
  double t, const double *xn, double *fout, void *ctx
);

/**
 * Hamiltonian of the general relativistic canonical Poisson-bracket solver, H = alpha sqrt(1 +
 * h^ij p_i p_j) - beta^i p_i. Sets 1 value.
 *
 * @param t Time.
 * @param xn Point of phase space: ndim coordinates, then vdim momenta.
 * @param fout On output, the Hamiltonian.
 * @param ctx Pointer to a struct gkyl_vlasov_chart_geom_ctx.
 */
void gkyl_vlasov_chart_geom_eval_canonical_gr_hamil(
  double t, const double *xn, double *fout, void *ctx
);

/**
 * Covariant shift beta_i = h_ij beta^j: the flow of the frame of the chart (the background flow
 * of the canonical Poisson-bracket moments). Sets vdim values.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the covariant shift.
 * @param ctx Pointer to a struct gkyl_vlasov_chart_geom_ctx.
 */
void gkyl_vlasov_chart_geom_eval_shift_cov(double t, const double *xn, double *fout, void *ctx);

/**
 * Potential of the shift, -beta^i beta_i / 2 (the centrifugal potential of a rotating frame; the
 * effective potential of the canonical Poisson-bracket moments). Sets 1 value.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the potential.
 * @param ctx Pointer to a struct gkyl_vlasov_chart_geom_ctx.
 */
void gkyl_vlasov_chart_geom_eval_shift_potential(
  double t, const double *xn, double *fout, void *ctx
);

/**
 * Size of the part of the shift that is not tangent to the surface of the first vdim directions,
 * at a point: the largest component of the shift along the directions beyond vdim, times the
 * scale factor of the direction. Zero with vdim = 3.
 *
 * @param geom_ctx Chart, spacetime and number of velocity directions.
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @return Largest component of the shift off the surface.
 */
double gkyl_vlasov_chart_geom_shift_off_surface(
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx, double t, const double *xn
);

/**
 * How far the reversal of the momentum of one direction is from the specular reflection of a wall
 * at rest in the coordinates, the surface of constant coordinate of that direction. The reflection
 * keeps the Hamiltonian and the covariant momenta along the wall, p_dir -> -p_dir + 2 (beta^dir -
 * sum_j h^{dir j} p_j)/h^{dir dir} without relativity: it is the reversal where the shift and the
 * other directions are tangent to the wall.
 *
 * @param geom_ctx Chart, spacetime, mapping and number of velocity directions.
 * @param dir Direction of the wall.
 * @param t Time.
 * @param xn Coordinates of a point of the wall (ndim of them).
 * @return Largest of |h^{dir j}|/sqrt(h^{dir dir} h^{jj}) over the other directions and of the
 *   cosine of the angle between the shift and the normal of the wall (0: the two are the same).
 */
double gkyl_vlasov_chart_geom_wall_mixing(
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx, int dir, double t, const double *xn
);

/**
 * Hamiltonian of a particle at a point, in the momenta of the velocity directions: with the lapse
 * as a factor, sqrt(1 + Q_ab p_a p_b) - s_a p_a for a relativistic species, and
 * Q_ab p_a p_b / 2 - s_a p_a otherwise. The canonical Poisson-bracket models have Q = h^ij (the
 * inverse of the metric of the velocity directions) and s = beta^i (over the lapse with
 * relativity); the triad models have Q = identity and s_a = e_i^a beta^i over the lapse.
 *
 * @param geom_ctx Chart, spacetime, mapping and number of velocity directions.
 * @param is_triad Whether the momenta are those of the legs of the triad (otherwise the covariant
 *   ones of the canonical Poisson-bracket models).
 * @param is_rel Whether the species is relativistic.
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param mom_metric On output, Q_ab (the identity beyond the velocity directions).
 * @param shift On output, s_a (zero beyond the velocity directions).
 */
void gkyl_vlasov_chart_geom_wall_point(
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx, bool is_triad, bool is_rel, double t,
  const double *xn, double mom_metric[3][3], double shift[3]
);

/**
 * How far the leg of the triad of one direction is from the normal of the surfaces of constant
 * coordinate of that direction. A reflecting wall of the triad models reverses the momentum of
 * the leg of its direction, in the frame of the wall: the reflection where that leg is the normal
 * (the first direction for every metric).
 *
 * @param geom_ctx Chart, spacetime, mapping and number of velocity directions.
 * @param dir Direction of the wall.
 * @param t Time.
 * @param xn Coordinates of a point of the wall (ndim of them).
 * @return Largest of |e_i^dir| sqrt(h^ii) over the other directions i (0: the leg is the normal).
 */
double gkyl_vlasov_chart_geom_triad_wall_mixing(
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx, int dir, double t, const double *xn
);

// Context of the functions of a stationary state (gkyl_gr_stationary) for the general
// relativistic triad solver. The momenta of the solver are those of a particle of unit mass
// along the legs of the triad, and its distribution is a density in them: sqrt(h) m^vdim times
// the density in the covariant momenta, h the determinant of the metric of the first vdim
// directions and m the mass of a particle of the state.
struct gkyl_vlasov_chart_geom_stationary_ctx {
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx; // Geometry of the species (no mapping).
  struct gkyl_gr_stationary *stationary; // Stationary state, on the chart of geom_ctx.
  double mass; // Mass of a particle of the state.
};

/**
 * Distribution of a stationary state given as a distribution (gkyl_gr_stationary_is_distf) for
 * the triad solver: sqrt(h) m^vdim F(E, L), with E = m H the energy of the particle, H the
 * Hamiltonian of the solver, and L = m p_a e_i^a psi^i its angular momentum about the axis of
 * the hole, psi the generator of the rotations. Sets 1 value.
 *
 * @param t Time.
 * @param xn Point of phase space: ndim coordinates, then vdim momenta.
 * @param fout On output, the distribution.
 * @param ctx Pointer to a struct gkyl_vlasov_chart_geom_stationary_ctx.
 */
void gkyl_vlasov_chart_geom_eval_triad_gr_stationary_distf(
  double t, const double *xn, double *fout, void *ctx
);

/**
 * Density of the local thermal equilibrium of a stationary state for the triad solver: sqrt(h)
 * times the number density. Sets 1 value.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the density.
 * @param ctx Pointer to a struct gkyl_vlasov_chart_geom_stationary_ctx.
 */
void gkyl_vlasov_chart_geom_eval_triad_gr_stationary_density(
  double t, const double *xn, double *fout, void *ctx
);

/**
 * Drift of the local thermal equilibrium of a stationary state for the triad solver: the spatial
 * part of the four-velocity that the normal observers measure, W v, along the legs of the triad,
 * (U^i + beta^i U^t) e_i^a. Sets vdim values.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the drift.
 * @param ctx Pointer to a struct gkyl_vlasov_chart_geom_stationary_ctx.
 */
void gkyl_vlasov_chart_geom_eval_triad_gr_stationary_drift(
  double t, const double *xn, double *fout, void *ctx
);

/**
 * Temperature of the local thermal equilibrium of a stationary state. Sets 1 value.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of them).
 * @param fout On output, the temperature.
 * @param ctx Pointer to a struct gkyl_vlasov_chart_geom_stationary_ctx.
 */
void gkyl_vlasov_chart_geom_eval_triad_gr_stationary_temp(
  double t, const double *xn, double *fout, void *ctx
);

#pragma once

#include <gkyl_dg_array_mask.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_limiter_ghost.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_range.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_dg_fluid_limiter gkyl_dg_fluid_limiter;

// Input packaged as a struct
struct gkyl_dg_fluid_limiter_inp {
  // Wave equation object, which selects the eigensystem: gkyl_wv_euler, gkyl_wv_iso_euler,
  // gkyl_wv_sr_euler, gkyl_wv_sr_ultra_rel_euler, gkyl_wv_gr_euler, gkyl_wv_gr_ultra_rel_euler,
  // gkyl_wv_mhd or gkyl_wv_sr_mhd (identity and position maps).
  const struct gkyl_wv_eqn *wv_eqn;
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  const struct gkyl_range *range; // Range of the state array, that of the node geometry.
  // Node geometry of the grid, at 2 Gauss-Legendre nodes per direction. The slope limiter
  // needs the frames of the cell centers (with_center).
  const struct gkyl_dg_node_geom *node_geom;
  // Floor of the positivity limiter, relative to the values of the constant physical state with the
  // cell averages of the cell (0: the default, 1e-2).
  double positivity_eps;
  // Edges of the range of the positivity limiter on an axis of the chart of the node geometry, [dir] lower
  // and [dir + cdim] upper. A face there has no area (to round-off) and no state is formed on it.
  bool axis[2 * GKYL_MAX_CDIM];
  // Factor of the differences of the coefficients of the neighboring cell averages (0: the
  // default, 1/sqrt(3), with which the slope coefficient of a linear function on a uniform grid is
  // half of the limit). A smaller (larger) factor makes the limiter more (less) diffusive.
  double limiter_fac;
  // Mask of the live cells of range (true: live, false: excised), or 0: every cell is live. An
  // excised cell is not limited. In the slope limiter an excised neighbor of a live cell stands,
  // by the flux boundary condition of the surface of the excised cells (excision_bc), for the
  // cell averages of the live cell extrapolated through it from its neighbor on the other side
  // (its own averages when that one is excised too; GKYL_DG_FLUID_FLUX_BC_COPY), for its own
  // averages with the momentum and, for MHD, the magnetic field reversed along the direction
  // (GKYL_DG_FLUID_FLUX_BC_REFLECT), or for the state the excised cell holds
  // (GKYL_DG_FLUID_FLUX_BC_NONE).
  struct gkyl_dg_array_mask *mask;
  enum gkyl_dg_fluid_flux_bc excision_bc;
  bool use_gpu; // Whether to run on the GPU (not with the general relativistic equations).
};

/**
 * Create the limiters of the fluid state at polynomial order 1, for every Euler-family system and
 * every geometry of the grid, and for Newtonian, special and general relativistic MHD: the
 * characteristic slope limiter (Cockburn & Shu 1998) and the positivity limiter (Zhang & Shu 2010).
 * The evolved state is J times the state of the system, [rho, S_i, E], [rho, S_i], [D, S_i, tau],
 * [E, S_i], [rho, S_i, E, B_i, psi] or [D, S_i, tau, B_i, psi], with J the Jacobian of the map of
 * the grid, times sqrt(det gamma_ij) where the node geometry carries it, and the momentum S_i with its
 * index down in the basis of the chart (the magnetic field B_i of Newtonian and SR MHD takes the
 * frames as S_i does; that of GR MHD, B^i with its index up, takes them by their reciprocals,
 * B^i e^a_i, and GR MHD has the eigensystem of SR MHD). Both limiters
 * keep the cell averages of the evolved state. The characteristic decomposition of MHD has the seven
 * waves of MHD with B_n fixed and the two waves of the normal field of its divergence scheme
 * (gkyl_mhd_frame_char_amp, gkyl_sr_mhd_frame_char_amp).
 *
 * The constant physical state of a cell is the one whose evolved state has the cell averages of the
 * cell: a density and the components of the momentum along the legs of the orthonormal frame of the
 * coordinate directions at every node. Its evolved state varies in the cell with J and with the
 * frame; where they do not change in the cell it is the cell average.
 *
 * Positivity limiter: at a set of points of the cell, each with the components S_i e_a^i of the
 * momentum along the legs of an orthonormal frame there, the density (rho or D) and the margin of
 * the system stay above positivity_eps times the values of the constant physical state of the cell
 * at the same point. The margin is the internal energy E - |S|^2/(2 rho) (Euler),
 * q = tau + D - sqrt(D^2 + |S|^2) (relativistic gas with a rest-mass density, with the admissible
 * set of Wu & Tang 2015) or q = E - |S| (ultra-relativistic gas); an isothermal gas has the density
 * alone. MHD: the internal energy E - |S|^2/(2 rho) - |B|^2/2 - psi^2/2; SR MHD: the q of the
 * relativistic gas, a condition every admissible state meets but which does not ensure one with the
 * magnetic field (the primitive recovery maps such a state to a nearby admissible one). The
 * difference of the evolved state from that of the constant physical state, first in the density,
 * then in every component together, is scaled by the largest factors that give these bounds. The admissible set is a convex cone: the factor J of the state does not matter, and a
 * state between admissible ones is admissible. The points are:
 *
 * - the 2^cdim vertices of the cell in a Cartesian basis (uniform and mapped grids), where the
 *   state is multilinear: it is then admissible everywhere in the cell;
 * - the volume and surface Gauss-Legendre nodes of the cell, where the scheme forms states, in a
 *   chart (the node geometry carries sqrt(det gamma_ij)): the admissible set depends on the metric there.
 *
 * At the volume nodes the constant physical state is admissible wherever it is at one of them. At
 * the other points its evolved state is a polynomial of the cell, which for a cold fast gas can be
 * inadmissible where the metric varies: such a point sets no bound. A cell whose constant physical
 * state is inadmissible keeps its state.
 *
 * Slope limiter: it acts on the physical state q, at each of the 2^cdim interior Gauss-Legendre
 * nodes of a cell the evolved state over J with the momentum by its components along the legs of
 * the orthonormal frame of the coordinate directions at the node. The cell average of q is the
 * constant physical state of the cell: it depends on the cell averages of the evolved state alone,
 * not on the slopes of the cell, and its differences between cells hold no difference of the metric
 * or of the map.
 *
 * In every cell and direction of the grid, the slope of q and limiter_fac times the differences
 * of its cell average with those of the two neighbors are decomposed on the eigenvectors of the
 * flux Jacobian of the system at the cell average, in the frame of the center of the cell for the
 * direction. Each amplitude is limited by minmod, and the cell loses the eigenvectors times the
 * removed amplitudes; the mixed coefficients lose the same fraction of their amplitudes. Every
 * direction limits the same unlimited cell and the changes add up. The evolved state takes the
 * change of J (q_lim - q - beta) at the nodes, its momentum with the index down, with the constant
 * beta that keeps the cell averages of the evolved state: those averages are untouched, a cell in
 * which no amplitude is limited keeps its coefficients exactly, and a uniform q has no slope to
 * limit. Where the cell average of q is outside the admissible set of the system, which has no real
 * characteristic speeds there, every amplitude is removed and the cell takes the constant physical
 * state. This can happen with admissible nodes where the metric varies across the cell. The result
 * can have inadmissible points: the positivity limiter comes after the slope limiter.
 *
 * @param inp Input parameters defined in gkyl_dg_fluid_limiter_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_fluid_limiter *gkyl_dg_fluid_limiter_inew(const struct gkyl_dg_fluid_limiter_inp *inp
);

/**
 * Create the updater on NV-GPU. See the inew method for documentation.
 */
struct gkyl_dg_fluid_limiter *gkyl_dg_fluid_limiter_cu_dev_inew(
  const struct gkyl_dg_fluid_limiter_inp *inp
);

/**
 * Limit the slopes of the evolved state in the cells of a range with the characteristic limiter
 * (the node geometry holds the frames of the cell centers). The cells next to the range are read only
 * through differences of cell averages.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range: a sub-range of the range of the node geometry, with one
 *   layer of cells beyond it in every direction.
 * @param num_ghost Number of ghost rules.
 * @param ghost Ghost rules of the edges of conf_range whose ghost cells do not hold neighbors:
 *   they set the cell averages of q there from q of the boundary cells (the vector of a wall_geom
 *   by its components along the legs of the frames of the nodes).
 * @param fluid In/out evolved state.
 */
void gkyl_dg_fluid_limiter_slope(
  struct gkyl_dg_fluid_limiter *up, const struct gkyl_range *conf_range, int num_ghost,
  struct gkyl_dg_limiter_ghost *const *ghost, struct gkyl_array *fluid
);

/**
 * Keep the evolved state admissible at the points of the cells of a range with the positivity
 * limiter.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range: a sub-range of the range of the node geometry, with the
 *   cells beyond its upper edges in it, whose edges are those of the axis entries of the input.
 * @param fluid In/out evolved state.
 * @param count If not 0, three values per cell, increased by one where the limiter scaled the
 *   density, scaled every component, and kept the state of a cell whose constant physical state is
 *   inadmissible.
 */
void gkyl_dg_fluid_limiter_positivity(
  struct gkyl_dg_fluid_limiter *up, const struct gkyl_range *conf_range, struct gkyl_array *fluid,
  struct gkyl_array *count
);

/**
 * Delete the updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_fluid_limiter_release(struct gkyl_dg_fluid_limiter *up);

/**
 * Host-side wrappers for the limiters on device.
 */
void gkyl_dg_fluid_limiter_slope_cu(
  struct gkyl_dg_fluid_limiter *up, const struct gkyl_range *conf_range, int num_ghost,
  struct gkyl_dg_limiter_ghost *const *ghost, struct gkyl_array *fluid
);
void gkyl_dg_fluid_limiter_positivity_cu(
  struct gkyl_dg_fluid_limiter *up, const struct gkyl_range *conf_range, struct gkyl_array *fluid,
  struct gkyl_array *count
);

#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_limiter_ghost.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_dg_fluid_limiter gkyl_dg_fluid_limiter;

// Input packaged as a struct
struct gkyl_dg_fluid_limiter_inp {
  // Wave equation object, which selects the eigensystem: gkyl_wv_euler, gkyl_wv_iso_euler,
  // gkyl_wv_sr_euler, gkyl_wv_sr_ultra_rel_euler, gkyl_wv_gr_euler or gkyl_wv_gr_ultra_rel_euler.
  const struct gkyl_wv_eqn *wv_eqn;
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  const struct gkyl_range *range; // Range of the state array, that of the records.
  // Records of the geometry of the grid with the frames of the cell centers (with_center), at 2
  // Gauss-Legendre nodes per direction.
  const struct gkyl_dg_metric_records *records;
  // Factor of the differences of the coefficients of the neighboring cell averages (0: the
  // default, 1/sqrt(3), with which the slope coefficient of a linear function on a uniform grid is
  // half of the limit). A smaller (larger) factor makes the limiter more (less) diffusive.
  double limiter_fac;
  bool use_gpu; // Whether to run on the GPU (not with the general relativistic equations).
};

/**
 * Create a characteristic slope limiter (Cockburn & Shu 1998) of the fluid state at polynomial
 * order 1, for every Euler-family system and every geometry of the grid. The evolved state is J
 * times the state of the system, [rho, S_i, E], [rho, S_i], [D, S_i, tau] or [E, S_i], with J the
 * Jacobian of the map of the grid, times sqrt(det gamma_ij) where the records carry it, and the
 * momentum S_i with its index down in the basis of the chart. The limiter acts on the physical
 * state q: at each of the 2^cdim interior Gauss-Legendre nodes of a cell the evolved state over J,
 * with the momentum by its components S_i e_a^i along the legs of the orthonormal frame of the
 * coordinate directions at the node. The cell average of q is the constant physical state whose
 * evolved state has the cell averages of the cell: it depends on these averages alone, not on the
 * slopes of the cell, and its differences between cells hold no difference of the metric or of the
 * map.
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
 * state. This can happen with admissible nodes where the metric varies across the cell.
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
 * Limit the slopes of the evolved state in the cells of a range. The cells next to the range are
 * read only through differences of cell averages.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range: a sub-range of the range of the records, with one
 *   layer of cells beyond it in every direction.
 * @param num_ghost Number of ghost rules.
 * @param ghost Ghost rules of the edges of conf_range whose ghost cells do not hold neighbors:
 *   they set the cell averages of q there from q of the boundary cells (the vector of a wall_geom
 *   by its components along the legs of the frames of the nodes).
 * @param fluid In/out evolved state.
 */
void gkyl_dg_fluid_limiter_advance(
  struct gkyl_dg_fluid_limiter *up, const struct gkyl_range *conf_range, int num_ghost,
  struct gkyl_dg_limiter_ghost *const *ghost, struct gkyl_array *fluid
);

/**
 * Delete the updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_fluid_limiter_release(struct gkyl_dg_fluid_limiter *up);

/**
 * Host-side wrapper for the limiter on device.
 */
void gkyl_dg_fluid_limiter_advance_cu(
  struct gkyl_dg_fluid_limiter *up, const struct gkyl_range *conf_range, int num_ghost,
  struct gkyl_dg_limiter_ghost *const *ghost, struct gkyl_array *fluid
);

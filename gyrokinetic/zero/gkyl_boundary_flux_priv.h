#pragma once

#include <gkyl_boundary_flux.h>

// Host launcher of the device boundary flux; same contract as gkyl_boundary_flux_advance_cu.
typedef void (*boundary_flux_advance_t)(
  const struct gkyl_boundary_flux *up, const struct gkyl_array *fIn, struct gkyl_array *fluxOut
);

struct gkyl_boundary_flux {
  int dir; // Direction perpendicular to the sheath boundary.
  enum gkyl_edge_loc edge; // Lower or upper boundary.
  struct gkyl_rect_grid grid; // Phase-space grid object.
  struct gkyl_range skin_r, ghost_r; // Skin and ghost ranges.
  int num_eqns; // Number of equation objects.
  struct gkyl_dg_eqn **eqns; // Equation objects.
  struct gkyl_dg_eqn **eqns_ho; // Equation objects on the host.
  bool use_gpu; // Whether to run on GPU.
  // Device launcher chosen at creation (host pointer; NULL on the host).
  boundary_flux_advance_t advance_cu;

  uint32_t flags;
  struct gkyl_boundary_flux *on_dev; // pointer to itself or device data
};

// A ghost cell of the updater and its skin neighbour across the boundary.
struct boundary_flux_cell {
  int idx_g[GKYL_MAX_DIM], idx_s[GKYL_MAX_DIM]; // Ghost and skin cell indices.
  double xc_g[GKYL_MAX_DIM], xc_s[GKYL_MAX_DIM]; // Ghost and skin cell centers.
  const double *fg_c, *fs_c; // Input at the ghost and skin cells.
  double *fluxOut_g; // Output at the ghost cell.
};

/**
 * Set the cell pair of linear index loc in the ghost range (one thread of a device boundary-flux kernel).
 *
 * @param up Boundary flux updater (on device).
 * @param loc Linear index in the ghost range.
 * @param fIn Input distribution function.
 * @param fluxOut Output flux.
 * @param cell Cell pair to set.
 */
GKYL_CU_DH static inline void
boundary_flux_cell_set(
  const struct gkyl_boundary_flux *up, long loc, const struct gkyl_array *fIn,
  struct gkyl_array *fluxOut, struct boundary_flux_cell *cell
)
{
  gkyl_sub_range_inv_idx(&up->ghost_r, loc, cell->idx_g);

  gkyl_copy_int_arr(up->ghost_r.ndim, cell->idx_g, cell->idx_s);
  cell->idx_s[up->dir] = up->edge == GKYL_LOWER_EDGE ? cell->idx_g[up->dir] + 1 :
                                                       cell->idx_g[up->dir] - 1;

  gkyl_rect_grid_cell_center(&up->grid, cell->idx_g, cell->xc_g);
  gkyl_rect_grid_cell_center(&up->grid, cell->idx_s, cell->xc_s);

  long linidx_g = gkyl_range_idx(&up->ghost_r, cell->idx_g);
  long linidx_s = gkyl_range_idx(&up->skin_r, cell->idx_s);

  cell->fg_c = (const double *)gkyl_array_cfetch(fIn, linidx_g);
  cell->fs_c = (const double *)gkyl_array_cfetch(fIn, linidx_s);
  cell->fluxOut_g = (double *)gkyl_array_fetch(fluxOut, linidx_g);
}

#ifdef GKYL_HAVE_CUDA
/**
 * Create new boundary_flux updater on the GPU.
 *
 * @param dir Direction in which to apply BC.
 * @param edge Lower or upper edge at which to apply BC (see gkyl_edge_loc).
 * @param grid Grid object (on device)
 * @param skin_r Skin range.
 * @param ghost_r Ghost range.
 * @param num_eqns Number of equation objects.
 * @param eqns Equation objects.
 * @return New updater pointer.
 */
gkyl_boundary_flux *gkyl_boundary_flux_cu_dev_new(
  int dir, enum gkyl_edge_loc edge, const struct gkyl_rect_grid *grid,
  const struct gkyl_range *skin_r, const struct gkyl_range *ghost_r, int num_eqns,
  const struct gkyl_dg_eqn **eqns
);

/**
 * Launcher of the boundary flux of a single gyrokinetic equation object (defined in
 * dg_gyrokinetic_cu.cu), whose kernel calls the equation's boundary_diag directly.
 *
 * @param num_eqns Number of equation objects.
 * @param eqns Equation objects.
 * @return Launcher, or NULL unless eqns is one gyrokinetic equation object.
 */
boundary_flux_advance_t gkyl_dg_gyrokinetic_select_boundary_flux_cu(
  int num_eqns, const struct gkyl_dg_eqn **eqns
);

/**
 * Compute the boundary flux on the GPU.
 *
 * @param up Boundary flux updater.
 * @param fIn Input distribution function.
 * @param fluxOut Output flux.
 */
void gkyl_boundary_flux_advance_cu(
  gkyl_boundary_flux *up, const struct gkyl_array *fIn, struct gkyl_array *fluxOut
);

/**
 * True iff every equation of up has a zero-stack non-RDC fast path (see
 * boundary_flux_fast_cu.cu) for up->dir and up->edge. Positive activation probe.
 *
 * @param up Boundary flux updater.
 * @return true if gkyl_boundary_flux_advance_cu runs entirely through the fast path.
 */
bool gkyl_boundary_flux_is_fast_cu(const struct gkyl_boundary_flux *up);

/**
 * Run the boundary flux of one equation through the non-RDC fast path.
 *
 * @param up Boundary flux updater.
 * @param eqn_idx Index of the equation in up->eqns_ho to run.
 * @param fIn Input distribution function.
 * @param fluxOut Output flux.
 * @return true if the fast path ran; false if this equation is unsupported (caller must fall back).
 */
bool gkyl_boundary_flux_try_eqn_fast_cu(
  const struct gkyl_boundary_flux *up, int eqn_idx, const struct gkyl_array *fIn,
  struct gkyl_array *fluxOut
);
#endif

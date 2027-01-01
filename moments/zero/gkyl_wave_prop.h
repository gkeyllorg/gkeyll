#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_comm.h>
#include <gkyl_evalf_def.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Limiters
enum gkyl_wave_limiter {
  GKYL_NO_LIMITER = 1, // to allow default to be 0
  GKYL_MIN_MOD,
  GKYL_SUPERBEE,
  GKYL_VAN_LEER,
  GKYL_MONOTONIZED_CENTERED,
  GKYL_BEAM_WARMING,
  GKYL_ZERO
};

// Wave-splitting to use
enum gkyl_wave_split_type {
  GKYL_WAVE_QWAVE = 0, // default: split jump in Q
  GKYL_WAVE_FWAVE // split jump in F
};

struct gkyl_wave_prop_status {
  int success; // 1 if step worked, 0 otherwise
  double dt_suggested; // suggested time-step
  double max_speed; // max wave speed due to sweep in one direction
};

// Object type for updater
typedef struct gkyl_wave_prop gkyl_wave_prop;

// Parameters for constructor
struct gkyl_wave_prop_inp {
  const struct gkyl_rect_grid *grid; // grid on which to solve equations
  const struct gkyl_wv_eqn *equation; // equation solver
  const struct gkyl_range *update_range; // range wave_prop will operate on
  const struct gkyl_range *update_range_ext; // extended range for wave_prop allocations
  enum gkyl_wave_limiter limiter; // limiter to use
  int num_up_dirs; // number of update directions
  int update_dirs[GKYL_MAX_DIM]; // directions to update
  double cfl; // CFL number to use

  bool force_low_order_flux; // if true, only low-order flux is used
  // Check the invariant domain of each updated cell after a 1D sweep. The faces of a cell outside
  // the domain take the low-order flux without second-order correction, and the check repeats
  // until no further cell leaves the domain.
  bool check_inv_domain;

  // Periodic directions. The lower and the upper edge of a periodic direction are the same faces,
  // and both copies of a face take the low-order flux if a cell next to one of them leaves the
  // invariant domain.
  int num_periodic_dir;
  int periodic_dirs[GKYL_MAX_DIM];

  enum gkyl_wave_split_type split_type; // type of splitting to use

  // Set if the geometry of the faces varies across the cells (a mapped grid). For an equation
  // with flux_func, the update of a cell then includes the flux of the cell state through its
  // two faces, which makes the update equal to the difference of the fluxes of the two faces.
  // The second-order correction includes the geometry terms, which need char_parts_func and a
  // geometry with one more layer of cells than update_range_ext on the upper side of the update
  // directions. force_low_order_flux removes these terms. The fluctuations alone update an
  // equation without flux_func.
  bool is_geom_varying;
  // Set for the lower and the upper edge of the grid in each direction if the ghost cells hold
  // the mirror image of the cells (a wall). The faces of a wall edge take no second-order
  // correction, so that no flux crosses the wall. The updater uses these flags with the geometry
  // terms of is_geom_varying.
  bool is_wall_edge[GKYL_MAX_DIM][2];
  // Set for the lower and the upper edge of the grid in each direction if the edge is a physical
  // boundary. The ghost cells beyond a physical boundary hold the boundary condition and lie
  // outside the grid, and the geometry of the grid ends at the boundary face. The faces beyond
  // the boundary take the geometry of that face, and the geometry terms of the boundary face
  // take the edge cell for both sides. The updater uses these flags with the geometry terms of
  // is_geom_varying.
  bool is_physical_edge[GKYL_MAX_DIM][2];

  const struct gkyl_wave_geom *geom; // geometry
  const struct gkyl_comm *comm; // communcator

  bool use_gpu; // are we using GPUs?
  // Set to update each cell of a device sweep in one kernel. The kernel reads the five cell
  // states of the stencil of a cell and solves the Riemann problems of four faces, in place of
  // one Riemann problem per face with the waves of all the faces stored. The solution is the
  // same. The fused update needs the same geometry in every cell, so an updater with
  // is_geom_varying stores the faces. The host update ignores this flag.
  bool fuse_cell_update;
  // A device updater whose work arrays this updater uses in place of its own, or NULL. The two
  // updaters need equations with the same number of equations and waves, the same extended
  // range and the same force_low_order_flux and is_geom_varying. The caller must not advance
  // them at the same time. The host update has small work arrays and ignores work_src.
  const struct gkyl_wave_prop *work_src;
};

// Some statics from update calls
struct gkyl_wave_prop_stats {
  long n_calls; // number of calls to updater
  long n_bad_advance_calls; // number of calls in which positivity had to be fixed
  long n_bad_cells; // number  of cells fixed
  long n_max_bad_cells; // maximum number of cells fixed in any call
};

/**
 * Create new updater to update equations using wave-propagation
 * algorithm.
 *
 * @param winp Input for creating updater. See gkyl_wave_prop_inp above.
 * @return New updater object.
 */
gkyl_wave_prop *gkyl_wave_prop_new(const struct gkyl_wave_prop_inp *winp);

/**
 * Compute wave-propagation update. The update_range MUST be a sub-range
 * of the range on which the array is defined. That is, it must be
 * either the same range as the array range, or one created using the
 * gkyl_sub_range_init method.
 *
 * @param wv Updater object
 * @param tm Current time
 * @param dt time-step
 * @param update_range Range on which to compute.
 * @param phi Mask of the embedded geometry, negative in the masked cells. The host update
 *   accepts NULL for no masked cell.
 * @param qin Input to updater
 * @param qout Solution at tm+dt
 * @return Status of the update, with the suggested time-step.
 */
struct gkyl_wave_prop_status gkyl_wave_prop_advance(
  gkyl_wave_prop *wv, double tm, double dt, const struct gkyl_range *update_range,
  const struct gkyl_array *phi, const struct gkyl_array *qin, struct gkyl_array *qout
);

/**
 * Compute an estimate of maximum stable time-step for given input
 * state 'qin'
 *
 * @param wv Updater object
 * @param update_range Range on which to compute.
 * @param qin Input to compute dt for
 * @return maximum stable time-step
 */
double gkyl_wave_prop_max_dt(
  const gkyl_wave_prop *wv, const struct gkyl_range *update_range, const struct gkyl_array *qin
);

/**
 * Fetch statics
 *
 * @param wv Updater object
 * @return statics from all calls to this updater
 */
struct gkyl_wave_prop_stats gkyl_wave_prop_stats(const gkyl_wave_prop *wv);

/**
 * Delete updater.
 *
 * @param wv Updater to delete.
 */
void gkyl_wave_prop_release(gkyl_wave_prop *wv);

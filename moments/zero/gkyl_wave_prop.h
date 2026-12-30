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
  enum gkyl_wave_limiter limiter; // limiter to use
  int num_up_dirs; // number of update directions
  int update_dirs[GKYL_MAX_DIM]; // directions to update
  double cfl; // CFL number to use

  bool force_low_order_flux; // if true, only low-order flux is used
  // Check the invariant domain of the updated state of every cell after each 1D sweep, and give the
  // faces of the cells outside it the low-order flux without second-order correction (the other
  // faces keep their flux), until no other cell leaves the domain. An equation that takes the
  // geometry of the face checks the state in the frames of both faces of the cell.
  bool check_inv_domain;
  // Ranges of the cells this rank updates, and of these with their ghost cells, on which the
  // communicator syncs (NULL: the whole grid, with two ghost cells).
  const struct gkyl_range *update_range, *update_range_ext;
  // Directions whose lower and upper edges are the same faces (periodic, or the two edges of a
  // wedge): both copies of such a face take the same flux.
  int num_periodic_dir;
  int periodic_dirs[GKYL_MAX_DIM];

  enum gkyl_wave_split_type split_type; // type of splitting to use

  // Whether the geometry of the faces varies across the cells (a map, or the metric of a
  // spacetime). The cells of an equation with a flux function are then advanced by the difference
  // of the fluxes of their two faces (the fluctuations and the flux of the state of the cell
  // through its own faces), and the second-order correction takes the terms of the variation of
  // the geometry for every Riemann solver; an equation without a flux function takes these terms
  // for the waves of a characteristic solver only (has_char_waves of the equation). The terms
  // need the characteristic fields of the equation (char_parts_func, or flux_jac_vec_func) and,
  // for an equation with a flux function, a geometry with one more layer of cells than
  // update_range_ext on the upper side of the update directions. Without the second-order
  // correction of the solver of the equation (force_low_order_flux) there are no such terms.
  bool is_geom_varying;
  // Whether the ghost cells of the lower and of the upper edge of the grid in each direction hold
  // the mirror image of the cells (a wall) instead of a continuation of the solution. Where the
  // terms of is_geom_varying are taken for an equation with a flux function, the faces of such an
  // edge take no second-order correction, as the faces of masked cells, so that the wall lets
  // nothing through.
  bool is_wall_edge[GKYL_MAX_DIM][2];
  // Whether the lower and the upper edge of the grid in each direction are physical boundaries:
  // the ghost cells beyond them hold what the boundary condition sets and are not cells of the
  // grid (as those beyond a periodic, a wedge or a mirror edge are). Where the terms of is_geom_varying are
  // taken for an equation with a flux function, those of a face on such an edge take the flux of
  // the edge cell through its own faces for both sides: the geometry of the grid ends at the
  // face of the boundary.
  bool is_physical_edge[GKYL_MAX_DIM][2];

  const struct gkyl_wave_geom *geom; // geometry
  const struct gkyl_comm *comm; // communcator
};

// Some statics from update calls (of this rank)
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
 */
gkyl_wave_prop *gkyl_wave_prop_new(const struct gkyl_wave_prop_inp *winp);

/**
 * Compute wave-propagation update. The update_range MUST be a sub-range
 * of the range on which the array is defined. That is, it must be
 * either the same range as the array range, or one created using the
 * gkyl_sub_range_init method.
 *
 * The result does not depend on the decomposition of the grid, and the update is conservative
 * across the edges of the ranks and the periodic edges also where the low-order flux is used. The
 * call is collective over the ranks of the communicator.
 *
 * @param wv Updater object
 * @param tm Current time
 * @param dt time-step
 * @param update_range Range on which to compute.
 * @param phi Mask of the cells: negative in cells inside an embedded surface, which are left as they
 *   are and give no second-order correction at their faces; also needed in the ghost cells. NULL: no
 *   masked cells.
 * @param qin Input to updater
 * @param qout Solution at tm+dt
 * @return Status: whether the time step was stable, the time step suggested, and the largest speed.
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

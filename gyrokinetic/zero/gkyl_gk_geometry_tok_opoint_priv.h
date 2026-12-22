#pragma once
#include <gkyl_tok_geo.h>

// Classification against the physical boundary, before deriving any metric.
enum tok_point_membership {
  TOK_POINT_UNRESOLVED = -1, // Sampling could not determine membership reliably.
  TOK_POINT_OUTSIDE, // Point lies outside the physical block.
  TOK_POINT_INSIDE // Point lies inside the physical block or on its boundary.
};

// Operation-owned catalogue; never shared across changing equilibria.
struct tok_critical_points {
  int count; // Number of deduplicated critical points.
  int capacity; // Allocated entries in each array.
  double *R; // Owned critical-point radii [m].
  double *Z; // Owned source-frame heights [m].
  double *psi; // Owned poloidal flux values.
  int *is_o; // Owned flags: nonzero for extrema, zero for saddles.
};

/**
 * Collect critical points with bounded, growable storage. An overflow retries the
 * scan so deduplication always sees the complete stored catalogue on success.
 *
 * @param efit Equilibrium to scan; borrowed and unchanged.
 * @param initial_capacity Initial number of entries, at least one.
 * @param points Empty output catalogue, owned by the caller on success.
 * @return True on success; false for an unsupported catalogue bound.
 */
bool tok_geometry_critical_points(
  struct gkyl_efit *efit, int initial_capacity, struct tok_critical_points *points
);

/**
 * Release an operation-owned catalogue and clear its members.
 *
 * @param points Catalogue to clear; empty catalogues are accepted.
 */
void tok_geometry_critical_points_release(struct tok_critical_points *points);

/**
 * Classify points against a block's mapped physical boundary using production corner mapping.
 * Closed-core holes and the actual cropped theta interval are retained. Boundary sampling
 * is refined until membership is separated from the measured chord error.
 * A 1x block is tested as a fixed-flux curve, excluding its artificial radial width.
 *
 * @param geo Equilibrium and contour-construction state.
 * @param inp Block input with its three-dimensional computational grid and arc metadata.
 * @param pmap Resolved position map; not optimized or modified by this query.
 * @param world_dim Simulation dimension (1, 2 or 3), before grid augmentation.
 * @param count Number of query points.
 * @param R Query radii [m].
 * @param Z Query heights [m], including the chosen reflection transform.
 * @param result Output membership for each query; unresolved if tracing/refinement fails.
 * @return True if every point was classified.
 */
bool tok_geometry_classify_points(
  struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_position_map *pmap,
  int world_dim, int count, const double *R, const double *Z, enum tok_point_membership *result
);

/**
 * Reject extra cubic-equilibrium O-points only when they belong to this mapped block.
 * The main magnetic axis is identified spatially; a valid vessel excludes external wells.
 *
 * @param geo This block's equilibrium.
 * @param inp This block's grid and physical endpoint declarations.
 * @param pmap Resolved position map.
 * @param world_dim Simulation dimension (1, 2 or 3), before grid augmentation.
 * @param set_extents Measure the complete block's theta extent, as multiblock construction does.
 * @return True on a completed check with no extra O-point in the requested physical region.
 */
bool tok_geometry_check_opoints(
  struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_position_map *pmap,
  int world_dim, bool set_extents
);

/**
 * Identify the declared axis among critical points in the oriented source frame.
 *
 * @param efit Equilibrium retaining the file axis before artificial reflection.
 * @param count Number of critical points.
 * @param R Critical-point radii [m].
 * @param Z Critical-point source heights [m].
 * @param is_o Nonzero for O-points, zero for saddles.
 * @return Nearest O-point within two equilibrium cells, or -1 if none is associated.
 */
int tok_geometry_axis_index(
  const struct gkyl_efit *efit, int count, const double *R, const double *Z, const int *is_o
);

/**
 * Check one physical block using an immutable, fully deduplicated catalogue.
 *
 * @param geo Block-local contour state borrowing the catalogue's equilibrium.
 * @param inp Block grid and endpoint inputs.
 * @param pmap Resolved position map.
 * @param world_dim Simulation dimension before augmentation.
 * @param set_extents Whether to measure the complete block's theta extent.
 * @param points Complete critical-point catalogue for geo->efit; not modified.
 * @return True if the physical block contains no additional O-point.
 */
bool tok_geometry_check_opoints_catalogue(
  struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_position_map *pmap,
  int world_dim, bool set_extents, const struct tok_critical_points *points
);

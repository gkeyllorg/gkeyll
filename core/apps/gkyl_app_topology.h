#pragma once

#include <stdbool.h>

#include <gkyl_app.h>

/**
 * Check the topology of an app: every edge of every grid direction has a kind, and the periodic
 * and wedge kinds are on both edges of a direction. Exits with a message otherwise.
 *
 * @param app_name Name of the app, for the message.
 * @param cdim Number of grid directions.
 * @param topology Kinds of the edges of each direction (cdim entries).
 */
void gkyl_app_topology_check(
  const char *app_name, int cdim, const struct gkyl_topology_dir *topology
);

/**
 * Kind of an edge.
 *
 * @param topology Kinds of the edges of each direction.
 * @param dir Direction.
 * @param edge Edge: 0 lower, 1 upper.
 * @return Kind of the edge.
 */
enum gkyl_topology_edge_type gkyl_app_topology_edge(
  const struct gkyl_topology_dir *topology, int dir, int edge
);

/**
 * Directions whose edges are of a given kind on both sides (the periodic or the wedge directions).
 *
 * @param cdim Number of grid directions.
 * @param topology Kinds of the edges of each direction (cdim entries).
 * @param type Kind of the edges (GKYL_TOPOLOGY_PERIODIC or GKYL_TOPOLOGY_WEDGE).
 * @param dirs On output, the directions, in increasing order.
 * @return Number of such directions.
 */
int gkyl_app_topology_dirs(
  int cdim, const struct gkyl_topology_dir *topology, enum gkyl_topology_edge_type type, int *dirs
);

/**
 * Check a boundary condition of a species or of a field against the topology: a physical or
 * mirror edge needs one, and no other edge takes one. Exits with a message otherwise.
 *
 * @param object Name of the species or field, for the message.
 * @param topology Kinds of the edges of each direction.
 * @param dir Direction.
 * @param edge Edge: 0 lower, 1 upper.
 * @param is_set Whether the object gives a boundary condition on the edge.
 */
void gkyl_app_topology_check_bc(
  const char *object, const struct gkyl_topology_dir *topology, int dir, int edge, bool is_set
);

/**
 * Boundary condition of a species on an edge: checked against the topology
 * (gkyl_app_topology_check_bc), it is the one the species gives on a physical or mirror edge,
 * and the one the kind of the edge sets elsewhere (GKYL_SPECIES_COPY on a periodic edge, where it
 * is not used, GKYL_SPECIES_WEDGE on a wedge edge, GKYL_SPECIES_AXIS on an axis or origin edge).
 * Exits with a message when the species gives one of the conditions the topology sets, or gives
 * a mirror edge a condition other than GKYL_SPECIES_REFLECT and GKYL_SPECIES_NO_SLIP.
 *
 * @param object Name of the species, for the message.
 * @param topology Kinds of the edges of each direction.
 * @param dir Direction.
 * @param edge Edge: 0 lower, 1 upper.
 * @param input Boundary condition the species gives (GKYL_SPECIES_BC_UNSET for none).
 * @return Boundary condition of the edge.
 */
enum gkyl_species_bc_type gkyl_app_topology_species_bc(
  const char *object, const struct gkyl_topology_dir *topology, int dir, int edge,
  enum gkyl_species_bc_type input
);

/**
 * Boundary condition of a field on an edge: checked against the topology
 * (gkyl_app_topology_check_bc), it is the one the field gives on a physical or mirror edge, and
 * the one the kind of the edge sets elsewhere (GKYL_FIELD_COPY on a periodic edge, where it is not
 * used, GKYL_FIELD_WEDGE on a wedge edge, GKYL_FIELD_THETA_POLE on an axis edge). Exits with a
 * message when the field gives one of the conditions the topology sets, gives a mirror edge a
 * condition other than GKYL_FIELD_PEC_WALL and GKYL_FIELD_SYM_WALL, or on an origin edge.
 *
 * @param object Name of the field, for the message.
 * @param topology Kinds of the edges of each direction.
 * @param dir Direction.
 * @param edge Edge: 0 lower, 1 upper.
 * @param input Boundary condition the field gives (GKYL_FIELD_BC_UNSET for none).
 * @return Boundary condition of the edge.
 */
enum gkyl_field_bc_type gkyl_app_topology_field_bc(
  const char *object, const struct gkyl_topology_dir *topology, int dir, int edge,
  enum gkyl_field_bc_type input
);

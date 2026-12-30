#pragma once

#include <stdbool.h>

#include <gkyl_app.h>
#include <gkyl_chart.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_util.h>

// Mapping of one configuration-space direction.
struct gkyl_app_mapc2p_pos {
  void *mapc2p_pos_ctx; // Context for the mapping function.
  // Mapping function of the direction: xc is the computational coordinate and on output xp is
  // the corresponding physical coordinate. NULL: the identity map.
  void (*mapc2p_pos_func)(double t, const double *xc, double *xp, void *ctx);
};

// Geometry of an app: the coordinates the grid carries, the mapping into them, and the kind of
// every edge of the grid. Each app says at its geometry member which of these it takes and which
// solvers take them; it exits with a message on the others.
struct gkyl_app_geometry {
  // Chart whose coordinates the grid has, or with mapc2p the coordinates the map gives (default:
  // Cartesian): cylindrical (r, z, phi), spherical (r, theta, phi) or spheroidal (r, theta, phi;
  // see gkyl_chart.h), in the order of the directions that coordinates gives. The coordinates
  // the grid does not carry are those of a symmetry of the solution (theta = pi/2 in the
  // spherical and spheroidal charts), on which the metric must not depend, or are held.
  enum gkyl_chart_kind chart;
  // Parameter a of the spheroidal chart (the spin of a Kerr-Schild or Boyer-Lindquist black hole
  // whose horizons are to be surfaces of constant r); 0 for the other charts.
  double spheroidal_parameter;
  // Coordinate of the chart (0, 1 or 2 in its order) of each direction of the app, the grid
  // directions first, then the directions of the state that the grid does not carry (the
  // velocity directions of a kinetic species, the components of the momentum of a fluid and of
  // the field): read up to the first repeated value and completed with the coordinates not named,
  // in increasing order, so that zeros are the order of the chart ({0, 2} with the cylindrical
  // chart: a grid of (r, phi), or of r with velocities along r and phi, and the components in the
  // order (r, phi, z)). The user functions take the coordinates of the grid directions, and the
  // vector components they give are in the order of the directions.
  int coordinates[3];
  // Coordinates of the chart held at a value (by coordinate of the chart) and the values, for
  // coordinates the grid does not carry; the derivatives along them are dropped, as along a
  // symmetry. A kinetic species whose velocity directions do not include them moves on the
  // surface of its directions with the metric that surface inherits (the sphere of radius R:
  // spherical chart, coordinates {1, 2}, r held at R); a fluid has the state of that surface,
  // with its momentum along a held coordinate unforced. A coordinate that is neither carried nor
  // held takes the value of the symmetry (0; theta = pi/2).
  bool is_held[3];
  double held[3];

  void *c2p_ctx; // Context for the mapc2p function.
  // Mapping of the grid: xc are the computational coordinates and on output xp are the
  // corresponding coordinates of the chart (the physical coordinates).
  void (*mapc2p)(double t, const double *xc, double *xp, void *ctx);

  // Mapping of each configuration-space direction on its own (a stretch of the direction).
  struct gkyl_app_mapc2p_pos mapc2p_pos[GKYL_MAX_CDIM];

  // Kind of the lower and of the upper edge of every grid direction (one entry per grid
  // direction, all needed): physical and mirror edges, where each species and the field give a
  // boundary condition, and edges that take none (see gkyl_topology_edge_type).
  struct gkyl_topology_dir topology[GKYL_MAX_CDIM];
};

// Spacetime of an app. Each app says at its spacetime member which solvers take it.
struct gkyl_app_spacetime {
  // Spacetime (NULL: flat space) whose lapse, shift and spatial metric set the geometry of the
  // general relativistic solvers.
  const struct gkyl_gr_spacetime *metric;
  // Whether the cells whose centre lies in the excision region of the spacetime are excised:
  // they are masked and left as they are.
  bool use_excision;
  // Angular velocity of the frame of the chart about the Z axis of the Cartesian-like coordinates
  // of the spacetime (0: none), for a metric that is stationary and symmetric about that axis: the
  // coordinates turn with the frame, which adds the shift frame_rotation d/dphi to the metric and
  // leaves its lapse and spatial metric as they are.
  double frame_rotation;
};

#pragma once

#include <stdbool.h>
#include <gkyl_array_rio.h>

// Update status
struct gkyl_update_status {
  bool success; // status of update
  double dt_actual; // actual time-step taken
  double dt_suggested; // suggested stable time-step
};

// Status of restart
struct gkyl_app_restart_status {
  enum gkyl_array_rio_status io_status; // status of the file read
  int frame; // frame number of file read
  double stime; // simulation time at which data was read
  double dt_suggested; // time-step suggested by the last update before the write (0: none)
};

// inputs from user for specifying range and communicator to use
struct gkyl_app_comm_low_inp {
  struct gkyl_range local_range; // local range over which App operates
  struct gkyl_comm *comm; // communicator to use
};

// BC for blocks
struct gkyl_block_physical_bcs {
  int bidx; // block index
  int dir; // direction in which BC is specified
  enum gkyl_edge_loc edge; // which edge this BC is for
  int bc_type; // BC code
};

// Parallelization-related inputs.
struct gkyl_app_parallelism_inp {
  bool use_gpu; // Run on the GPU(s).
  int cuts[3]; // Number of subdomain in each dimension.
  struct gkyl_comm *comm; // Communicator to use.
};

// Kind of an edge of the grid: what lies beyond it. The topology of an app gives one for the lower
// and the upper edge of every grid direction.
enum gkyl_topology_edge_type {
  GKYL_TOPOLOGY_UNSET = 0, // Not given.
  // Boundary of the domain: every species and the field give it a boundary condition.
  GKYL_TOPOLOGY_PHYSICAL,
  // The direction closes on itself (both edges): a period of a translation, or the full turn of an
  // angle (0 to 2 pi). Beyond an edge is the state of the opposite edge.
  GKYL_TOPOLOGY_PERIODIC,
  // The direction covers a part of the full turn of an angle about an axis, over which the
  // solution repeats (both edges). Beyond an edge is the state of the opposite edge turned by the
  // angle of the wedge: vector components in a Cartesian basis are rotated.
  GKYL_TOPOLOGY_WEDGE,
  // On the symmetry axis of the chart (r = 0 of the cylindrical chart, a pole of the spherical
  // chart), where the faces have no area: no flux.
  GKYL_TOPOLOGY_AXIS,
  // The origin of the spherical chart (r = 0), where the faces have no area: no flux.
  GKYL_TOPOLOGY_ORIGIN,
  // A plane of mirror symmetry of the domain: the edge is flat, and the geometry beyond it is the
  // mirror image of the geometry inside. Every species and the field give it a boundary condition
  // whose exterior state is an image of the interior one (GKYL_SPECIES_REFLECT or
  // GKYL_SPECIES_NO_SLIP; GKYL_FIELD_PEC_WALL or GKYL_FIELD_SYM_WALL).
  GKYL_TOPOLOGY_MIRROR
};

// Kinds of the two edges of a grid direction.
struct gkyl_topology_dir {
  enum gkyl_topology_edge_type lower, upper;
};

// Boundary conditions on particles. Species give them on the edges the topology lists as physical
// or mirror (GKYL_TOPOLOGY_PHYSICAL, GKYL_TOPOLOGY_MIRROR) and on no other edge.
enum gkyl_species_bc_type {
  GKYL_SPECIES_BC_UNSET = 0, // Not given.
  GKYL_SPECIES_COPY, // copy BCs
  GKYL_SPECIES_SKIP, // Do not apply any BCs to field
  GKYL_SPECIES_REFLECT, // perfect reflector
  GKYL_SPECIES_ABSORB, // Absorbing BCs
  GKYL_SPECIES_NO_SLIP, // no-slip boundary conditions
  // Edge of a wedge (GKYL_TOPOLOGY_WEDGE). Set by the app from the topology; not an input.
  GKYL_SPECIES_WEDGE,
  GKYL_SPECIES_FUNC, // Function boundary conditions
  GKYL_SPECIES_FIXED_FUNC, // Fixed function, time-independent, boundary conditions
  GKYL_SPECIES_EMISSION, // Emission spectrum BCs
  GKYL_SPECIES_ZERO_FLUX, // Zero flux BCs; must be applied on both lower and upper BC
  GKYL_SPECIES_RECYCLE, // Recycling BCs
  // Inflow BCs: the density and temperature of the initial condition with the velocity of the
  // boundary cell
  GKYL_SPECIES_INFLOW,
  // Open BCs: inflow BCs where the boundary cell flows in, copy BCs where it flows out
  GKYL_SPECIES_OPEN,
  // Axis of a chart of flat space (r = 0, or a pole of the spherical chart), where the faces have
  // no area: no flux. Set by the app from the topology (GKYL_TOPOLOGY_AXIS, GKYL_TOPOLOGY_ORIGIN);
  // not an input.
  GKYL_SPECIES_AXIS,
  // Radiative edge of an evolved spacetime: the ghost cells extrapolate the departure of the
  // boundary cell from flat space with the fall-off in the distance to the origin of an isolated
  // source.
  GKYL_SPECIES_RADIATIVE,
  // Outflow edge of an evolved spacetime: in the ghost cells, the characteristic fields that leave
  // the domain take the linear extrapolation of the two cells at the edge, and those that enter
  // take the state of the boundary cell (no wave enters).
  GKYL_SPECIES_OUTFLOW
};

// Boundary conditions on fields. The field gives them on the edges the topology lists as physical
// or mirror (GKYL_TOPOLOGY_PHYSICAL, GKYL_TOPOLOGY_MIRROR) and on no other edge.
enum gkyl_field_bc_type {
  GKYL_FIELD_BC_UNSET = 0, // Not given.
  GKYL_FIELD_COPY, // copy BCs
  GKYL_FIELD_SKIP, // Do not apply any BCs to field
  GKYL_FIELD_PEC_WALL, // Maxwell's perfect electrical conductor (zero normal B and zero tangent E)
  GKYL_FIELD_SYM_WALL, // Maxwell's symmetry BC (zero normal E and zero tangent B)
  GKYL_FIELD_RESERVOIR, // Reservoir Maxwell's BCs for heat flux problem
  // Edge of a wedge (GKYL_TOPOLOGY_WEDGE). Set by the app from the topology; not an input.
  GKYL_FIELD_WEDGE,
  GKYL_FIELD_FUNC, // Function boundary conditions
  GKYL_FIELD_FIXED_FUNC, // Fixed function, time-independent, boundary conditions
  GKYL_FIELD_DIRICHLET, // Dirichlet boundary conditions
  GKYL_FIELD_NEUMANN, // Nemann boundary conditions
  // Pole of spherical and spherical-like coordinates (theta = 0 and theta = pi). Set by the app
  // from the topology (GKYL_TOPOLOGY_AXIS); not an input.
  GKYL_FIELD_THETA_POLE,
  GKYL_FIELD_NONE, // Do not apply any boundary conditions
  // Maxwell's absorbing (outflow) BC: only the outgoing waves at the boundary face
  GKYL_FIELD_ABSORB,
  // Maxwell's open (characteristic) BC: the incoming waves are those of the initial condition,
  // the outgoing ones leave
  GKYL_FIELD_OPEN,
  // Maxwell's open BC for an outflow side: as GKYL_FIELD_OPEN, with a held field that relaxes to
  // the field of the boundary cell, so the field of the plasma that flows out is not pulled back
  // to the initial one
  GKYL_FIELD_OPEN_RELAX
};

// Type of file import for initial conditions
enum gkyl_ic_import_type {
  GKYL_IC_IMPORT_NONE = 0,
  GKYL_IC_IMPORT_F, // Import f only.
  GKYL_IC_IMPORT_AF // Import f and scale by alpha(x).
};

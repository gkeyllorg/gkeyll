#include <stdio.h>

#include <gkyl_app_topology.h>
#include <gkyl_util.h>

// Names of the edge kinds, in the order of enum gkyl_topology_edge_type.
static const char *topology_edge_names[] = {"unset", "physical", "periodic", "wedge",
                                            "axis",  "origin",   "mirror"};

// Names of the directions and of the edges, for the messages.
static const char *topology_dir_names[] = {"x", "y", "z"};
static const char *topology_side_names[] = {"lower", "upper"};

void
gkyl_app_topology_check(const char *app_name, int cdim, const struct gkyl_topology_dir *topology)
{
  char msg[512];
  for (int d = 0; d < cdim; ++d) {
    enum gkyl_topology_edge_type kinds[2] = {topology[d].lower, topology[d].upper};
    for (int e = 0; e < 2; ++e) {
      if (kinds[e] == GKYL_TOPOLOGY_UNSET) {
        snprintf(
          msg, sizeof(msg),
          "%s: the topology of the geometry does not give the kind of the %s %s edge (physical, "
          "periodic, wedge, axis, origin or mirror).",
          app_name, topology_side_names[e], topology_dir_names[d]
        );
        gkyl_exit(msg);
      }
    }
    bool is_pair[2] = {
      kinds[0] == GKYL_TOPOLOGY_PERIODIC || kinds[0] == GKYL_TOPOLOGY_WEDGE,
      kinds[1] == GKYL_TOPOLOGY_PERIODIC || kinds[1] == GKYL_TOPOLOGY_WEDGE
    };
    if ((is_pair[0] || is_pair[1]) && kinds[0] != kinds[1]) {
      snprintf(
        msg, sizeof(msg),
        "%s: the topology of the geometry gives the %s direction a %s lower edge and a %s upper "
        "edge; a periodic or wedge direction has that kind on both edges.",
        app_name, topology_dir_names[d], topology_edge_names[kinds[0]],
        topology_edge_names[kinds[1]]
      );
      gkyl_exit(msg);
    }
  }
}

enum gkyl_topology_edge_type
gkyl_app_topology_edge(const struct gkyl_topology_dir *topology, int dir, int edge)
{
  return edge == 0 ? topology[dir].lower : topology[dir].upper;
}

int
gkyl_app_topology_dirs(
  int cdim, const struct gkyl_topology_dir *topology, enum gkyl_topology_edge_type type, int *dirs
)
{
  int num_dirs = 0;
  for (int d = 0; d < cdim; ++d) {
    if (topology[d].lower == type && topology[d].upper == type) {
      dirs[num_dirs++] = d;
    }
  }
  return num_dirs;
}

void
gkyl_app_topology_check_bc(
  const char *object, const struct gkyl_topology_dir *topology, int dir, int edge, bool is_set
)
{
  enum gkyl_topology_edge_type kind = gkyl_app_topology_edge(topology, dir, edge);
  bool takes_bc = kind == GKYL_TOPOLOGY_PHYSICAL || kind == GKYL_TOPOLOGY_MIRROR;
  char msg[512];
  if (takes_bc && !is_set) {
    snprintf(
      msg, sizeof(msg),
      "%s: no boundary condition on the %s %s edge, which the topology of the geometry lists as "
      "%s.",
      object, topology_side_names[edge], topology_dir_names[dir], topology_edge_names[kind]
    );
    gkyl_exit(msg);
  }
  if (!takes_bc && is_set) {
    snprintf(
      msg, sizeof(msg),
      "%s: a boundary condition on the %s %s edge, which the topology of the geometry lists as "
      "%s; boundary conditions go on physical and mirror edges only.",
      object, topology_side_names[edge], topology_dir_names[dir], topology_edge_names[kind]
    );
    gkyl_exit(msg);
  }
}

// Exit: the object gives a boundary condition that the topology sets.
static void
topology_exit_not_an_input(const char *object, int dir, int edge, const char *bc_name)
{
  char msg[512];
  snprintf(
    msg, sizeof(msg),
    "%s: the %s boundary condition on the %s %s edge is not an input; the topology of the "
    "geometry sets it.",
    object, bc_name, topology_side_names[edge], topology_dir_names[dir]
  );
  gkyl_exit(msg);
}

// Exit: the object gives a mirror edge a boundary condition whose exterior state is not an image
// of the interior one.
static void
topology_exit_not_an_image(const char *object, int dir, int edge, const char *bc_names)
{
  char msg[512];
  snprintf(
    msg, sizeof(msg),
    "%s: the %s %s edge is a mirror edge of the topology of the geometry, which takes %s.", object,
    topology_side_names[edge], topology_dir_names[dir], bc_names
  );
  gkyl_exit(msg);
}

enum gkyl_species_bc_type
gkyl_app_topology_species_bc(
  const char *object, const struct gkyl_topology_dir *topology, int dir, int edge,
  enum gkyl_species_bc_type input
)
{
  gkyl_app_topology_check_bc(object, topology, dir, edge, input != GKYL_SPECIES_BC_UNSET);
  enum gkyl_species_bc_type bc_type = input;
  switch (gkyl_app_topology_edge(topology, dir, edge)) {
    case GKYL_TOPOLOGY_PHYSICAL:
      if (input == GKYL_SPECIES_WEDGE) {
        topology_exit_not_an_input(object, dir, edge, "wedge");
      }
      if (input == GKYL_SPECIES_AXIS) {
        topology_exit_not_an_input(object, dir, edge, "axis");
      }
      break;

    case GKYL_TOPOLOGY_MIRROR:
      if (input != GKYL_SPECIES_REFLECT && input != GKYL_SPECIES_NO_SLIP) {
        topology_exit_not_an_image(
          object, dir, edge,
          "a reflecting or no-slip wall (GKYL_SPECIES_REFLECT, GKYL_SPECIES_NO_SLIP)"
        );
      }
      break;

    case GKYL_TOPOLOGY_WEDGE:
      bc_type = GKYL_SPECIES_WEDGE;
      break;

    case GKYL_TOPOLOGY_AXIS:
    case GKYL_TOPOLOGY_ORIGIN:
      bc_type = GKYL_SPECIES_AXIS;
      break;

    default:
      bc_type = GKYL_SPECIES_COPY;
      break;
  }
  return bc_type;
}

enum gkyl_field_bc_type
gkyl_app_topology_field_bc(
  const char *object, const struct gkyl_topology_dir *topology, int dir, int edge,
  enum gkyl_field_bc_type input
)
{
  gkyl_app_topology_check_bc(object, topology, dir, edge, input != GKYL_FIELD_BC_UNSET);
  enum gkyl_field_bc_type bc_type = input;
  switch (gkyl_app_topology_edge(topology, dir, edge)) {
    case GKYL_TOPOLOGY_PHYSICAL:
      if (input == GKYL_FIELD_WEDGE) {
        topology_exit_not_an_input(object, dir, edge, "wedge");
      }
      if (input == GKYL_FIELD_THETA_POLE) {
        topology_exit_not_an_input(object, dir, edge, "pole");
      }
      break;

    case GKYL_TOPOLOGY_MIRROR:
      if (input != GKYL_FIELD_PEC_WALL && input != GKYL_FIELD_SYM_WALL) {
        topology_exit_not_an_image(
          object, dir, edge,
          "a perfectly conducting or symmetry wall (GKYL_FIELD_PEC_WALL, GKYL_FIELD_SYM_WALL)"
        );
      }
      break;

    case GKYL_TOPOLOGY_WEDGE:
      bc_type = GKYL_FIELD_WEDGE;
      break;

    case GKYL_TOPOLOGY_AXIS:
      bc_type = GKYL_FIELD_THETA_POLE;
      break;

    case GKYL_TOPOLOGY_ORIGIN: {
      char msg[512];
      snprintf(
        msg, sizeof(msg), "%s: an origin edge (the %s %s edge) is not available for a field.",
        object, topology_side_names[edge], topology_dir_names[dir]
      );
      gkyl_exit(msg);
      break;
    }

    default:
      bc_type = GKYL_FIELD_COPY;
      break;
  }
  return bc_type;
}

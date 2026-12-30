#ifdef GKYL_HAVE_LUA

#include <gkyl_app.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_blackhole_isotropic.h>
#include <gkyl_gr_blackhole_trumpet.h>
#include <gkyl_gr_boyer_lindquist.h>
#include <gkyl_gr_brill_lindquist.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_neutronstar.h>
#include <gkyl_lua_utils.h>
#include <gkyl_lw_priv.h>
#include <gkyl_util.h>

#include <stdio.h>

// Define options for moments of a distribution function.
static const struct gkyl_str_int_pair distribution_moms[] = {
  {"M0", GKYL_F_MOMENT_M0}, // Number density.
  {"M1", GKYL_F_MOMENT_M1}, // Momentum density.
  {"M2", GKYL_F_MOMENT_M2}, // Kinetic energy density.
  {"M2par", GKYL_F_MOMENT_M2PAR}, // Parallel kinetic energy density.
  {"M2perp", GKYL_F_MOMENT_M2PERP}, // Perpendicular kinetic energy density.
  {"M2ij", GKYL_F_MOMENT_M2IJ}, // Kinetic energy tensor..
  {"M3", GKYL_F_MOMENT_M3}, // Heat flux.
  {"M3par", GKYL_F_MOMENT_M3PAR}, // Parallel energy flux.
  {"M3perp", GKYL_F_MOMENT_M3PERP}, // Perpendicular energy flux.
  {"M3ijk", GKYL_F_MOMENT_M3IJK}, // Heat flux in lab frame.
  {"MaxwellianMoments", GKYL_F_MOMENT_MAXWELLIAN}, // M0, drift speed, T/m.
  {"BiMaxwellianMoments", GKYL_F_MOMENT_BIMAXWELLIAN}, // M0, drift speed, Tpar/m, Tperp/m.
  {"LTEMoments", GKYL_F_MOMENT_LTE}, // Maxwellian or Maxwell-Juttner moments.
  {"M0M1M2", GKYL_F_MOMENT_M0M1M2}, // M0, M1, M2.
  {"M0M1M2parM2perp", GKYL_F_MOMENT_M0M1M2PARM2PERP}, // M0, M1, M2par, M2perp.
  {"HamiltonianMoments", GKYL_F_MOMENT_HAMILTONIAN}, // M0, mass*M1, H moments.
  {"M1_from_H", GKYL_F_MOMENT_M1_FROM_H}, // dH/dv / m moment.
  {"EnergyMoment", GKYL_F_MOMENT_ENERGY}, // H moment.
  {"EnergyFlux", GKYL_F_MOMENT_ENERGY_FLUX}, // H*dH/dv /m moment.
  {"M0_upper", GKYL_F_MOMENT_M0_UPPER}, // Partial M0 above a threshold velocity (vdim = 1).
  {"M0_lower", GKYL_F_MOMENT_M0_LOWER}, // Partial M0 below a threshold velocity (vdim = 1).
  {0, 0}
};

// Species boundary conditions -> enum map.
static const struct gkyl_str_int_pair species_bcs[] = {
  {"bcCopy", GKYL_SPECIES_COPY},
  {"bcWall", GKYL_SPECIES_REFLECT},
  {"bcReflect", GKYL_SPECIES_REFLECT},
  {"bcAbsorb", GKYL_SPECIES_ABSORB},
  {"bcNoSlip", GKYL_SPECIES_NO_SLIP},
  {"bcFunc", GKYL_SPECIES_FUNC},
  {"bcFixedFunc", GKYL_SPECIES_FIXED_FUNC},
  {"bcZeroFlux", GKYL_SPECIES_ZERO_FLUX},
  {"bcRecycle", GKYL_SPECIES_RECYCLE},
  {"bcEmission", GKYL_SPECIES_EMISSION},
  {"bcInflow", GKYL_SPECIES_INFLOW},
  {"bcOpen", GKYL_SPECIES_OPEN},
  {"bcRadiative", GKYL_SPECIES_RADIATIVE},
  {"bcOutflow", GKYL_SPECIES_OUTFLOW},
  {0, 0}
};

// Field boundary conditions -> enum map.
static const struct gkyl_str_int_pair field_bcs[] = {
  {"bcCopy", GKYL_FIELD_COPY},
  {"bcWall", GKYL_FIELD_PEC_WALL},
  {"bcPECWall", GKYL_FIELD_PEC_WALL},
  {"bcSymWall", GKYL_FIELD_SYM_WALL},
  {"bcReservoir", GKYL_FIELD_RESERVOIR},
  {"bcFunc", GKYL_FIELD_FUNC},
  {"bcFixedFunc", GKYL_FIELD_FIXED_FUNC},
  {"bcAbsorb", GKYL_FIELD_ABSORB},
  {"bcOpen", GKYL_FIELD_OPEN},
  {"bcOpenRelax", GKYL_FIELD_OPEN_RELAX},
  {0, 0}
};

// Kinds of the edges of the grid -> enum map.
static const struct gkyl_str_int_pair topology_edges[] = {
  {"Physical", GKYL_TOPOLOGY_PHYSICAL},
  {"Periodic", GKYL_TOPOLOGY_PERIODIC},
  {"Wedge", GKYL_TOPOLOGY_WEDGE},
  {"Axis", GKYL_TOPOLOGY_AXIS},
  {"Origin", GKYL_TOPOLOGY_ORIGIN},
  {"Mirror", GKYL_TOPOLOGY_MIRROR},
  {0, 0}
};

// Stationary states of a stationary spacetime -> enum map.
static const struct gkyl_str_int_pair stationary_states[] = {
  {"Hydrostatic", GKYL_GR_STATIONARY_HYDROSTATIC},
  {"Tolman", GKYL_GR_STATIONARY_TOLMAN},
  {"SlabInflow", GKYL_GR_STATIONARY_SLAB_INFLOW},
  {"Michel", GKYL_GR_STATIONARY_MICHEL},
  {"PetrichShapiroTeukolsky", GKYL_GR_STATIONARY_PETRICH_SHAPIRO_TEUKOLSKY},
  {"Wald", GKYL_GR_STATIONARY_WALD},
  {"RingOrbits", GKYL_GR_STATIONARY_RING_ORBITS},
  {0, 0}
};

void
gkyl_register_distribution_moment_types(lua_State *L)
{
  register_types(L, distribution_moms, "Moment");
}

void
gkyl_register_species_bc_types(lua_State *L)
{
  register_types(L, species_bcs, "SpeciesBc");
}

void
gkyl_register_field_bc_types(lua_State *L)
{
  register_types(L, field_bcs, "FieldBc");
}

void
gkyl_register_topology_types(lua_State *L)
{
  register_types(L, topology_edges, "Topology");
}

int
gkyl_lw_get_topology(lua_State *L, const char *block, struct gkyl_topology_dir *topology)
{
  int num_dirs = 0;
  if (!glua_tbl_has_key(L, "topology")) {
    luaL_error(
      L,
      "%s: \"topology\" is needed: one { lower = G0.Topology.<kind>, upper = G0.Topology.<kind> } "
      "per grid direction (kinds: Physical, Periodic, Wedge, Axis, Origin)!",
      block
    );
  }
  with_lua_tbl_tbl(L, "topology")
  {
    num_dirs = glua_objlen(L);
    if (num_dirs < 1 || num_dirs > GKYL_MAX_CDIM) {
      luaL_error(L, "%s: \"topology\" takes one entry per grid direction (1 to 3)!", block);
    }
    for (int d = 0; d < num_dirs; ++d) {
      bool is_table = glua_tbl_iget_tbl(L, d + 1);
      if (is_table) {
        topology[d].lower = glua_tbl_get_integer(L, "lower", GKYL_TOPOLOGY_UNSET);
        topology[d].upper = glua_tbl_get_integer(L, "upper", GKYL_TOPOLOGY_UNSET);
      }
      lua_pop(L, 1);
      if (!is_table || topology[d].lower == GKYL_TOPOLOGY_UNSET ||
          topology[d].upper == GKYL_TOPOLOGY_UNSET) {
        luaL_error(
          L,
          "%s: entry %d of \"topology\" must be { lower = G0.Topology.<kind>, upper = "
          "G0.Topology.<kind> }!",
          block, d + 1
        );
      }
    }
  }
  return num_dirs;
}

struct gkyl_gr_spacetime *
gkyl_lw_get_blackhole(lua_State *L, const char *block)
{
  double mass = glua_tbl_get_number(L, "mass", 1.0);
  double spin = glua_tbl_get_number(L, "spin", 0.0);
  double pos_x = glua_tbl_get_number(L, "posX", 0.0);
  double pos_y = glua_tbl_get_number(L, "posY", 0.0);
  double pos_z = glua_tbl_get_number(L, "posZ", 0.0);
  double excision_radius = glua_tbl_get_number(L, "excisionRadius", 0.0);
  const char *coordinates = glua_tbl_get_string(L, "coordinates", "kerr-schild");
  if (strcmp(coordinates, "boyer-lindquist") == 0) {
    return gkyl_gr_boyer_lindquist_inew(&(struct gkyl_gr_boyer_lindquist_inp){
      .mass = mass,
      .spin = spin,
      .pos_x = pos_x,
      .pos_y = pos_y,
      .pos_z = pos_z,
      .excision_radius = excision_radius,
    });
  }
  if (strcmp(coordinates, "isotropic") == 0) {
    return gkyl_gr_blackhole_isotropic_inew(&(struct gkyl_gr_blackhole_isotropic_inp){
      .mass = mass,
      .spin = spin,
      .pos_x = pos_x,
      .pos_y = pos_y,
      .pos_z = pos_z,
      .excision_radius = excision_radius,
    });
  }
  if (strcmp(coordinates, "trumpet") == 0) {
    if (spin != 0.0) {
      luaL_error(L, "%s: the \"trumpet\" coordinates are those of a hole without spin!", block);
    }
    return gkyl_gr_blackhole_trumpet_inew(&(struct gkyl_gr_blackhole_trumpet_inp){
      .mass = mass,
      .pos_x = pos_x,
      .pos_y = pos_y,
      .pos_z = pos_z,
      .excision_radius = excision_radius,
    });
  }
  if (strcmp(coordinates, "kerr-schild") != 0) {
    luaL_error(
      L,
      "%s: \"coordinates\" is \"kerr-schild\", \"boyer-lindquist\", \"isotropic\" or "
      "\"trumpet\"!",
      block
    );
  }
  return gkyl_gr_blackhole_inew(&(struct gkyl_gr_blackhole_inp){
    .mass = mass,
    .spin = spin,
    .pos_x = pos_x,
    .pos_y = pos_y,
    .pos_z = pos_z,
    .excision_radius = excision_radius,
  });
}

// Magic numbers of the Lua objects of the geometry and spacetime inputs (their first member).
enum lw_magic_ids {
  LW_GEOMETRY_MAGIC = 1000, // Geometry of an app.
  LW_SPACETIME_METRIC_MAGIC, // Metric of a spacetime.
  LW_SPACETIME_MAGIC // Spacetime of an app.
};

// Metatable names of the Lua objects of the geometry and spacetime inputs.
#define LW_GEOMETRY_METATABLE_NM "GkeyllZero.App.Geometry"
#define LW_SPACETIME_METRIC_METATABLE_NM "GkeyllZero.App.Spacetime.Metric"
#define LW_SPACETIME_METATABLE_NM "GkeyllZero.App.Spacetime"

// Lua userdata object of the geometry input of an app.
struct lw_geometry {
  int magic; // This must be first element in the struct.
  enum gkyl_chart_kind chart; // Chart.
  double spheroidal_parameter; // Parameter of the spheroidal chart.
  int coordinates[3]; // Coordinate of the chart of each direction of the app.
  bool is_held[3]; // Coordinates of the chart held at a value.
  double held[3]; // Values of the held coordinates.
  int num_topology_dirs; // Number of directions the topology lists.
  struct gkyl_topology_dir topology[GKYL_MAX_CDIM]; // Kind of the edges of each direction.
  int mapc2p_ref; // Lua registry reference to mapc2p (LUA_NOREF for none).
  // Lua registry references to the per-direction mappings (LUA_NOREF for none).
  int mapc2p_pos_ref[GKYL_MAX_CDIM];
};

// Chart of the geometry table on top of the stack: chart = "cartesian" (the default),
// "cylindrical", "spherical" or "spheroidal".
static enum gkyl_chart_kind
lw_geometry_chart(lua_State *L)
{
  const char *name = glua_tbl_get_string(L, "chart", "cartesian");
  const char *names[4] = {"cartesian", "cylindrical", "spherical", "spheroidal"};
  enum gkyl_chart_kind kinds[4] = {
    GKYL_CHART_CART, GKYL_CHART_CYL, GKYL_CHART_SPH, GKYL_CHART_SPHEROIDAL
  };
  for (int k = 0; k < 4; ++k) {
    if (strcmp(name, names[k]) == 0) {
      return kinds[k];
    }
  }
  luaL_error(
    L, "Geometry: unknown chart \"%s\" (cartesian, cylindrical, spherical or spheroidal).", name
  );
  return GKYL_CHART_CART;
}

// Names of the coordinates of a chart, in its order.
static void
lw_geometry_coord_names(enum gkyl_chart_kind chart, const char *names[3])
{
  const char *by_chart[4][3] = {
    [GKYL_CHART_CART] = {"x", "y", "z"},
    [GKYL_CHART_CYL] = {"r", "z", "phi"},
    [GKYL_CHART_SPH] = {"r", "theta", "phi"},
    [GKYL_CHART_SPHEROIDAL] = {"r", "theta", "phi"},
  };
  for (int c = 0; c < 3; ++c) {
    names[c] = by_chart[chart][c];
  }
}

// Coordinates of the directions of the app and held coordinates of the geometry table on top of
// the stack: coordinates = { "r", "phi" } names the coordinates of the chart of the directions
// (the order of the chart without it), held = { r = 1.0 } the coordinates held at a value.
static void
lw_geometry_coordinates(lua_State *L, struct lw_geometry *geometry)
{
  const char *names[3];
  lw_geometry_coord_names(geometry->chart, names);
  with_lua_tbl_tbl(L, "coordinates")
  {
    int num_named = glua_objlen(L);
    if (num_named > 3) {
      luaL_error(L, "Geometry: \"coordinates\" names at most three coordinates!");
    }
    bool is_named[3] = {false, false, false};
    for (int i = 0; i < num_named; ++i) {
      const char *name = glua_tbl_iget_string(L, i + 1, "");
      int coord = -1;
      for (int c = 0; c < 3; ++c) {
        coord = strcmp(name, names[c]) == 0 ? c : coord;
      }
      if (coord < 0 || is_named[coord]) {
        luaL_error(
          L,
          "Geometry: \"coordinates\" names each of \"%s\", \"%s\", \"%s\" at most once (got \"%s\")!",
          names[0], names[1], names[2], name
        );
      }
      is_named[coord] = true;
      geometry->coordinates[i] = coord;
    }
    // The entries after the named ones repeat the first, which ends the list
    // (gkyl_chart_dirs).
    for (int i = num_named; i < 3 && num_named > 0; ++i) {
      geometry->coordinates[i] = geometry->coordinates[0];
    }
  }
  with_lua_tbl_tbl(L, "held")
  {
    for (int c = 0; c < 3; ++c) {
      geometry->is_held[c] = glua_tbl_has_key(L, names[c]);
      geometry->held[c] = glua_tbl_get_number(L, names[c], 0.0);
    }
  }
}

// Geometry.new { ... } (gkyl_lw_register_geometry).
static int
lw_geometry_new(lua_State *L)
{
  struct lw_geometry geometry = {.magic = LW_GEOMETRY_MAGIC};
  geometry.chart = lw_geometry_chart(L);
  geometry.spheroidal_parameter = glua_tbl_get_number(L, "spheroidalParameter", 0.0);
  lw_geometry_coordinates(L, &geometry);
  geometry.num_topology_dirs = gkyl_lw_get_topology(L, "Geometry", geometry.topology);

  geometry.mapc2p_ref = LUA_NOREF;
  if (glua_tbl_get_func(L, "mapc2p")) {
    geometry.mapc2p_ref = luaL_ref(L, LUA_REGISTRYINDEX);
  }
  for (int d = 0; d < GKYL_MAX_CDIM; d++) {
    geometry.mapc2p_pos_ref[d] = LUA_NOREF;
  }
  with_lua_tbl_tbl(L, "mapc2pPos")
  {
    for (int d = 0; d < GKYL_MAX_CDIM; d++) {
      if (glua_tbl_iget_tbl(L, d + 1)) {
        if (glua_tbl_get_func(L, "pmap")) {
          geometry.mapc2p_pos_ref[d] = luaL_ref(L, LUA_REGISTRYINDEX);
        }
      }
      lua_pop(L, 1);
    }
  }

  struct lw_geometry *geometry_lw = lua_newuserdata(L, sizeof(*geometry_lw));
  *geometry_lw = geometry;

  // Set metatable.
  luaL_getmetatable(L, LW_GEOMETRY_METATABLE_NM);
  lua_setmetatable(L, -2);

  // Anchor the constructor's input table as this userdata's environment: any Lua-wrapped objects
  // it contains then live exactly as long as this object.
  if (lua_istable(L, 1)) {
    lua_pushvalue(L, 1);
    lua_setfenv(L, -2);
  }

  return 1;
}

// Geometry constructor.
static struct luaL_Reg lw_geometry_ctor[] = {{"new", lw_geometry_new}, {0, 0}};

void
gkyl_lw_register_geometry(lua_State *L, const char *app)
{
  char lib_name[128];
  snprintf(lib_name, sizeof(lib_name), "G0.%s.Geometry", app);
  luaL_newmetatable(L, LW_GEOMETRY_METATABLE_NM);
  luaL_register(L, lib_name, lw_geometry_ctor);
}

void
gkyl_lw_get_geometry(
  lua_State *L, const char *app, int cdim, struct gkyl_app_geometry *geometry,
  struct gkyl_lw_geometry_ctx *ctx
)
{
  struct lw_geometry *geometry_lw = 0;
  with_lua_tbl_key(L, "geometry")
  {
    if (lua_type(L, -1) == LUA_TUSERDATA) {
      struct lw_geometry *glw = lua_touserdata(L, -1);
      if (glw->magic == LW_GEOMETRY_MAGIC) {
        geometry_lw = glw;
      }
    }
  }
  if (!geometry_lw) {
    luaL_error(L, "App: \"geometry\" is needed (%s.Geometry.new { topology = { ... } })!", app);
  }
  if (geometry_lw->num_topology_dirs != cdim) {
    luaL_error(
      L, "App: the topology of the geometry lists %d directions and the grid has %d!",
      geometry_lw->num_topology_dirs, cdim
    );
  }
  *geometry = (struct gkyl_app_geometry){
    .chart = geometry_lw->chart,
    .spheroidal_parameter = geometry_lw->spheroidal_parameter,
  };
  for (int c = 0; c < 3; c++) {
    geometry->coordinates[c] = geometry_lw->coordinates[c];
    geometry->is_held[c] = geometry_lw->is_held[c];
    geometry->held[c] = geometry_lw->held[c];
  }
  for (int d = 0; d < cdim; d++) {
    geometry->topology[d] = geometry_lw->topology[d];
  }

  // Mapping of the (scalar) computational coordinate of each direction that has one.
  for (int d = 0; d < cdim; d++) {
    if (geometry_lw->mapc2p_pos_ref[d] != LUA_NOREF) {
      ctx->mapc2p_pos_ctx[d] = (struct lua_func_ctx){
        .func_ref = geometry_lw->mapc2p_pos_ref[d],
        .ndim = 1,
        .nret = 1,
        .L = L,
      };
      geometry->mapc2p_pos[d].mapc2p_pos_func = gkyl_lw_eval_cb;
      geometry->mapc2p_pos[d].mapc2p_pos_ctx = &ctx->mapc2p_pos_ctx[d];
    }
  }

  if (geometry_lw->mapc2p_ref != LUA_NOREF) {
    ctx->mapc2p_ctx = (struct lua_func_ctx){
      .func_ref = geometry_lw->mapc2p_ref,
      .ndim = cdim,
      .nret = cdim,
      .L = L,
    };
    geometry->mapc2p = gkyl_lw_eval_cb;
    geometry->c2p_ctx = &ctx->mapc2p_ctx;
  }
}

// Lua userdata object of the metric of a spacetime.
struct lw_spacetime_metric {
  int magic; // This must be first element in the struct.
  struct gkyl_gr_spacetime *spacetime; // Spacetime owned by this object.
};

// Lua userdata object of the spacetime input of an app.
struct lw_spacetime {
  int magic; // This must be first element in the struct.
  struct gkyl_app_spacetime spacetime; // Input struct of the spacetime.
};

// Release the spacetime of a metric object.
static int
lw_spacetime_metric_gc(lua_State *L)
{
  struct lw_spacetime_metric *metric_lw = luaL_checkudata(L, 1, LW_SPACETIME_METRIC_METATABLE_NM);
  gkyl_gr_spacetime_release(metric_lw->spacetime);
  return 0;
}

// Push the metric object of a spacetime on the stack.
static int
lw_spacetime_metric_push(lua_State *L, struct gkyl_gr_spacetime *spacetime)
{
  struct lw_spacetime_metric *metric_lw = lua_newuserdata(L, sizeof(*metric_lw));
  metric_lw->magic = LW_SPACETIME_METRIC_MAGIC;
  metric_lw->spacetime = spacetime;
  luaL_getmetatable(L, LW_SPACETIME_METRIC_METATABLE_NM);
  lua_setmetatable(L, -2);
  return 1;
}

// Spacetime.Minkowski.new { }.
static int
lw_spacetime_minkowski_new(lua_State *L)
{
  return lw_spacetime_metric_push(L, gkyl_gr_minkowski_new(false));
}

// Spacetime.BlackHole.new { ... } (gkyl_lw_get_blackhole).
static int
lw_spacetime_blackhole_new(lua_State *L)
{
  return lw_spacetime_metric_push(L, gkyl_lw_get_blackhole(L, "Spacetime.BlackHole"));
}

// Spacetime.NeutronStar.new { ... } (gkyl_lw_register_spacetime).
static int
lw_spacetime_neutronstar_new(lua_State *L)
{
  struct gkyl_gr_neutronstar_inp inp = {
    .mass = glua_tbl_get_number(L, "mass", 1.0),
    .spin = glua_tbl_get_number(L, "spin", 0.0),
    .mass_quadrupole = glua_tbl_get_number(L, "massQuadrupole", 0.0),
    .spin_octupole = glua_tbl_get_number(L, "spinOctupole", 0.0),
    .mass_hexadecapole = glua_tbl_get_number(L, "massHexadecapole", 0.0),
    .pos_x = glua_tbl_get_number(L, "posX", 0.0),
    .pos_y = glua_tbl_get_number(L, "posY", 0.0),
    .pos_z = glua_tbl_get_number(L, "posZ", 0.0),
    .use_gpu = false,
  };
  return lw_spacetime_metric_push(L, gkyl_gr_neutronstar_inew(&inp));
}

// Spacetime.BrillLindquist.new { ... } (gkyl_lw_register_spacetime).
static int
lw_spacetime_brill_lindquist_new(lua_State *L)
{
  struct gkyl_gr_brill_lindquist_inp inp = {
    .mass1 = glua_tbl_get_number(L, "mass1", 1.0),
    .mass2 = glua_tbl_get_number(L, "mass2", 1.0),
    .pos_x1 = glua_tbl_get_number(L, "posX1", 0.0),
    .pos_y1 = glua_tbl_get_number(L, "posY1", 0.0),
    .pos_z1 = glua_tbl_get_number(L, "posZ1", 0.0),
    .pos_x2 = glua_tbl_get_number(L, "posX2", 0.0),
    .pos_y2 = glua_tbl_get_number(L, "posY2", 0.0),
    .pos_z2 = glua_tbl_get_number(L, "posZ2", 0.0),
    .excision_radius1 = glua_tbl_get_number(L, "excisionRadius1", 0.0),
    .excision_radius2 = glua_tbl_get_number(L, "excisionRadius2", 0.0),
    .use_gpu = false,
  };
  return lw_spacetime_metric_push(L, gkyl_gr_brill_lindquist_inew(&inp));
}

// Arguments of a method of a metric object: the object, then (t, x, y, z) and, for a method that
// differences the metric, the spacings (dx, dy, dz).
struct lw_metric_args {
  struct gkyl_gr_spacetime *spacetime; // Spacetime of the object.
  double t, x, y, z; // Time and point.
  double dx, dy, dz; // Spacings of the finite differences.
};

static struct lw_metric_args
lw_metric_get_args(lua_State *L, bool has_spacings)
{
  struct lw_spacetime_metric *metric_lw = luaL_checkudata(L, 1, LW_SPACETIME_METRIC_METATABLE_NM);
  struct lw_metric_args args = {
    .spacetime = metric_lw->spacetime,
    .t = luaL_checknumber(L, 2),
    .x = luaL_checknumber(L, 3),
    .y = luaL_checknumber(L, 4),
    .z = luaL_checknumber(L, 5),
  };
  if (has_spacings) {
    args.dx = luaL_checknumber(L, 6);
    args.dy = luaL_checknumber(L, 7);
    args.dz = luaL_checknumber(L, 8);
  }
  return args;
}

// Row pointers of a 3 x 3 buffer and of a 3 x 3 x 3 buffer, as the spacetime functions take them.
struct lw_metric_buffer {
  double vals[27]; // Values.
  double *rows[9]; // Rows of the values.
  double **mats[3]; // The three 3 x 3 blocks of rows.
};

static void
lw_metric_buffer_init(struct lw_metric_buffer *buffer)
{
  for (int i = 0; i < 9; ++i) {
    buffer->rows[i] = &buffer->vals[3 * i];
  }
  for (int i = 0; i < 3; ++i) {
    buffer->mats[i] = &buffer->rows[3 * i];
  }
}

// Push a table of 3 numbers.
static void
lw_metric_push_vec(lua_State *L, const double *vec)
{
  lua_createtable(L, 3, 0);
  for (int i = 0; i < 3; i++) {
    lua_pushnumber(L, vec[i]);
    lua_rawseti(L, -2, i + 1);
  }
}

// Push a table of 3 tables of 3 numbers.
static void
lw_metric_push_mat(lua_State *L, double **mat)
{
  lua_createtable(L, 3, 0);
  for (int i = 0; i < 3; i++) {
    lw_metric_push_vec(L, mat[i]);
    lua_rawseti(L, -2, i + 1);
  }
}

static int
lw_metric_spatial_metric_tensor(lua_State *L)
{
  struct lw_metric_args args = lw_metric_get_args(L, false);
  struct lw_metric_buffer buffer;
  lw_metric_buffer_init(&buffer);
  double **mat = buffer.mats[0];
  args.spacetime->spatial_metric_tensor_func(args.spacetime, args.t, args.x, args.y, args.z, &mat);
  lw_metric_push_mat(L, mat);
  return 1;
}

static int
lw_metric_inv_spatial_metric_tensor(lua_State *L)
{
  struct lw_metric_args args = lw_metric_get_args(L, false);
  struct lw_metric_buffer buffer;
  lw_metric_buffer_init(&buffer);
  double **mat = buffer.mats[0];
  args.spacetime->spatial_inv_metric_tensor_func(
    args.spacetime, args.t, args.x, args.y, args.z, &mat
  );
  lw_metric_push_mat(L, mat);
  return 1;
}

static int
lw_metric_spatial_metric_det(lua_State *L)
{
  struct lw_metric_args args = lw_metric_get_args(L, false);
  double det;
  args.spacetime->spatial_metric_det_func(args.spacetime, args.t, args.x, args.y, args.z, &det);
  lua_pushnumber(L, det);
  return 1;
}

static int
lw_metric_lapse_function(lua_State *L)
{
  struct lw_metric_args args = lw_metric_get_args(L, false);
  double lapse;
  args.spacetime->lapse_function_func(args.spacetime, args.t, args.x, args.y, args.z, &lapse);
  lua_pushnumber(L, lapse);
  return 1;
}

static int
lw_metric_shift_vector(lua_State *L)
{
  struct lw_metric_args args = lw_metric_get_args(L, false);
  double vals[3], *vec = vals;
  args.spacetime->shift_vector_func(args.spacetime, args.t, args.x, args.y, args.z, &vec);
  lw_metric_push_vec(L, vec);
  return 1;
}

static int
lw_metric_excision_region(lua_State *L)
{
  struct lw_metric_args args = lw_metric_get_args(L, false);
  bool in_excision_region;
  args.spacetime->excision_region_func(
    args.spacetime, args.t, args.x, args.y, args.z, &in_excision_region
  );
  lua_pushboolean(L, in_excision_region);
  return 1;
}

static int
lw_metric_conformal_factor(lua_State *L)
{
  struct lw_metric_args args = lw_metric_get_args(L, false);
  double factor;
  args.spacetime->conformal_factor_func(args.spacetime, args.t, args.x, args.y, args.z, &factor);
  lua_pushnumber(L, factor);
  return 1;
}

static int
lw_metric_bssn_conformal_factor(lua_State *L)
{
  struct lw_metric_args args = lw_metric_get_args(L, false);
  double factor;
  args.spacetime->bssn_conformal_factor_func(
    args.spacetime, args.t, args.x, args.y, args.z, &factor
  );
  lua_pushnumber(L, factor);
  return 1;
}

static int
lw_metric_extrinsic_curvature_tensor(lua_State *L)
{
  struct lw_metric_args args = lw_metric_get_args(L, true);
  struct lw_metric_buffer buffer;
  lw_metric_buffer_init(&buffer);
  double **mat = buffer.mats[0];
  args.spacetime->extrinsic_curvature_tensor_func(
    args.spacetime, args.t, args.x, args.y, args.z, args.dx, args.dy, args.dz, &mat
  );
  lw_metric_push_mat(L, mat);
  return 1;
}

static int
lw_metric_lapse_function_der(lua_State *L)
{
  struct lw_metric_args args = lw_metric_get_args(L, true);
  double vals[3], *vec = vals;
  args.spacetime->lapse_function_der_func(
    args.spacetime, args.t, args.x, args.y, args.z, args.dx, args.dy, args.dz, &vec
  );
  lw_metric_push_vec(L, vec);
  return 1;
}

static int
lw_metric_shift_vector_der(lua_State *L)
{
  struct lw_metric_args args = lw_metric_get_args(L, true);
  struct lw_metric_buffer buffer;
  lw_metric_buffer_init(&buffer);
  double **mat = buffer.mats[0];
  args.spacetime->shift_vector_der_func(
    args.spacetime, args.t, args.x, args.y, args.z, args.dx, args.dy, args.dz, &mat
  );
  lw_metric_push_mat(L, mat);
  return 1;
}

static int
lw_metric_spatial_metric_tensor_der(lua_State *L)
{
  struct lw_metric_args args = lw_metric_get_args(L, true);
  struct lw_metric_buffer buffer;
  lw_metric_buffer_init(&buffer);
  double ***mats = buffer.mats;
  args.spacetime->spatial_metric_tensor_der_func(
    args.spacetime, args.t, args.x, args.y, args.z, args.dx, args.dy, args.dz, &mats
  );
  lua_createtable(L, 3, 0);
  for (int i = 0; i < 3; i++) {
    lw_metric_push_mat(L, mats[i]);
    lua_rawseti(L, -2, i + 1);
  }
  return 1;
}

static int
lw_metric_conformal_factor_der(lua_State *L)
{
  struct lw_metric_args args = lw_metric_get_args(L, true);
  double vals[3], *vec = vals;
  args.spacetime->conformal_factor_der_func(
    args.spacetime, args.t, args.x, args.y, args.z, args.dx, args.dy, args.dz, &vec
  );
  lw_metric_push_vec(L, vec);
  return 1;
}

static int
lw_metric_bssn_conformal_factor_der(lua_State *L)
{
  struct lw_metric_args args = lw_metric_get_args(L, true);
  double vals[3], *vec = vals;
  args.spacetime->bssn_conformal_factor_der_func(
    args.spacetime, args.t, args.x, args.y, args.z, args.dx, args.dy, args.dz, &vec
  );
  lw_metric_push_vec(L, vec);
  return 1;
}

static int
lw_metric_bssn_conformal_factor_der2(lua_State *L)
{
  struct lw_metric_args args = lw_metric_get_args(L, true);
  struct lw_metric_buffer buffer;
  lw_metric_buffer_init(&buffer);
  double **mat = buffer.mats[0];
  args.spacetime->bssn_conformal_factor_der2_func(
    args.spacetime, args.t, args.x, args.y, args.z, args.dx, args.dy, args.dz, &mat
  );
  lw_metric_push_mat(L, mat);
  return 1;
}

// Methods of a metric object.
static struct luaL_Reg lw_metric_funcs[] = {
  {"spatialMetricTensor", lw_metric_spatial_metric_tensor},
  {"invSpatialMetricTensor", lw_metric_inv_spatial_metric_tensor},
  {"spatialMetricDeterminant", lw_metric_spatial_metric_det},
  {"lapseFunction", lw_metric_lapse_function},
  {"shiftVector", lw_metric_shift_vector},
  {"excisionRegion", lw_metric_excision_region},
  {"conformalFactor", lw_metric_conformal_factor},
  {"bssnConformalFactor", lw_metric_bssn_conformal_factor},
  {"extrinsicCurvatureTensor", lw_metric_extrinsic_curvature_tensor},
  {"lapseFunctionDer", lw_metric_lapse_function_der},
  {"shiftVectorDer", lw_metric_shift_vector_der},
  {"spatialMetricTensorDer", lw_metric_spatial_metric_tensor_der},
  {"conformalFactorDer", lw_metric_conformal_factor_der},
  {"bssnConformalFactorDer", lw_metric_bssn_conformal_factor_der},
  {"bssnConformalFactorDer2", lw_metric_bssn_conformal_factor_der2},
  {0, 0}
};

struct gkyl_gr_spacetime *
gkyl_lw_get_metric(lua_State *L)
{
  struct gkyl_gr_spacetime *metric = 0;
  with_lua_tbl_key(L, "metric")
  {
    if (lua_type(L, -1) == LUA_TUSERDATA) {
      struct lw_spacetime_metric *metric_lw = lua_touserdata(L, -1);
      if (metric_lw->magic == LW_SPACETIME_METRIC_MAGIC) {
        metric = metric_lw->spacetime;
      }
    }
  }
  return metric;
}

int
gkyl_lw_spacetime_new(lua_State *L)
{
  if (glua_tbl_get_bool(L, "evolve", false)) {
    return luaL_error(L, "Spacetime: \"evolve\" must be false; the metric is fixed!");
  }
  struct gkyl_app_spacetime spacetime = {};
  spacetime.metric = gkyl_lw_get_metric(L);
  spacetime.use_excision = glua_tbl_get_bool(L, "excision", false);
  spacetime.frame_rotation = glua_tbl_get_number(L, "frameRotation", 0.0);
  if (!spacetime.metric && spacetime.frame_rotation == 0.0) {
    return luaL_error(
      L, "Spacetime: \"metric\" is needed (Spacetime.Minkowski.new, BlackHole.new, "
         "NeutronStar.new or BrillLindquist.new)!"
    );
  }

  struct lw_spacetime *spacetime_lw = lua_newuserdata(L, sizeof(*spacetime_lw));
  spacetime_lw->magic = LW_SPACETIME_MAGIC;
  spacetime_lw->spacetime = spacetime;

  // Set metatable.
  luaL_getmetatable(L, LW_SPACETIME_METATABLE_NM);
  lua_setmetatable(L, -2);

  // Anchor the constructor's input table as this userdata's environment: the metric object lives
  // as long as this object.
  if (lua_istable(L, 1)) {
    lua_pushvalue(L, 1);
    lua_setfenv(L, -2);
  }

  return 1;
}

// Spacetime constructors.
static struct luaL_Reg lw_spacetime_ctor[] = {{"new", gkyl_lw_spacetime_new}, {0, 0}};
static struct luaL_Reg lw_spacetime_minkowski_ctor[] = {{"new", lw_spacetime_minkowski_new}, {0, 0}};
static struct luaL_Reg lw_spacetime_blackhole_ctor[] = {{"new", lw_spacetime_blackhole_new}, {0, 0}};
static struct luaL_Reg lw_spacetime_neutronstar_ctor[] = {
  {"new", lw_spacetime_neutronstar_new},
  {0, 0}
};
static struct luaL_Reg lw_spacetime_brill_lindquist_ctor[] = {
  {"new", lw_spacetime_brill_lindquist_new},
  {0, 0}
};

void
gkyl_lw_register_spacetime(lua_State *L, const char *app)
{
  luaL_newmetatable(L, LW_SPACETIME_METATABLE_NM);
  lua_pop(L, 1);

  luaL_newmetatable(L, LW_SPACETIME_METRIC_METATABLE_NM);
  lua_pushstring(L, "__gc");
  lua_pushcfunction(L, lw_spacetime_metric_gc);
  lua_settable(L, -3);
  lua_pushvalue(L, -1);
  lua_setfield(L, -2, "__index");
  luaL_register(L, NULL, lw_metric_funcs);
  lua_pop(L, 1);

  const char *names[5] = {"", ".Minkowski", ".BlackHole", ".NeutronStar", ".BrillLindquist"};
  const struct luaL_Reg *ctors[5] = {
    lw_spacetime_ctor, lw_spacetime_minkowski_ctor, lw_spacetime_blackhole_ctor,
    lw_spacetime_neutronstar_ctor, lw_spacetime_brill_lindquist_ctor
  };
  for (int k = 0; k < 5; ++k) {
    char lib_name[128];
    snprintf(lib_name, sizeof(lib_name), "G0.%s.Spacetime%s", app, names[k]);
    luaL_register(L, lib_name, ctors[k]);
    lua_pop(L, 1);
  }
}

void
gkyl_lw_get_spacetime(lua_State *L, struct gkyl_app_spacetime *spacetime)
{
  with_lua_tbl_key(L, "spacetime")
  {
    if (lua_type(L, -1) == LUA_TUSERDATA) {
      struct lw_spacetime *spacetime_lw = lua_touserdata(L, -1);
      if (spacetime_lw->magic == LW_SPACETIME_MAGIC) {
        *spacetime = spacetime_lw->spacetime;
      }
    }
  }
}

void
gkyl_register_stationary_types(lua_State *L)
{
  register_types(L, stationary_states, "Stationary");
}

bool
gkyl_lw_get_stationary(lua_State *L, const char *block, struct gkyl_gr_stationary_inp *inp)
{
  if (!glua_tbl_has_key(L, "stationary")) {
    return false;
  }
  with_lua_tbl_tbl(L, "stationary")
  {
    int state = glua_tbl_get_integer(L, "state", -1);
    if (state < 0) {
      luaL_error(
        L,
        "%s: \"stationary\" needs \"state\", one of G0.Stationary (Hydrostatic, Tolman, "
        "SlabInflow, Michel, PetrichShapiroTeukolsky, Wald, RingOrbits)!",
        block
      );
    }
    *inp = (struct gkyl_gr_stationary_inp){
      .id = state,
      .ref_dens = glua_tbl_get_number(L, "refDensity", 0.0),
      .ref_pres = glua_tbl_get_number(L, "refPressure", 0.0),
      .ref_vel = glua_tbl_get_number(L, "refVelocity", 0.0),
      .sonic_radius = glua_tbl_get_number(L, "sonicRadius", 0.0),
      .michel_relax_spin = glua_tbl_get_bool(L, "relaxSpin", false),
      .energy_inf = glua_tbl_get_number(L, "energyInf", 0.0),
      .field_inf = glua_tbl_get_number(L, "fieldInf", 0.0),
      .flow_field = glua_tbl_get_number(L, "flowField", 0.0),
      .ring_dens = glua_tbl_get_number(L, "ringDensity", 0.0),
      .ring_radius = glua_tbl_get_number(L, "ringRadius", 0.0),
      .ring_temp = glua_tbl_get_number(L, "ringTemperature", 0.0),
      .ring_width = glua_tbl_get_number(L, "ringWidth", 0.0),
    };
    if (glua_tbl_has_key(L, "refPoint")) {
      with_lua_tbl_tbl(L, "refPoint")
      {
        int num_coords = glua_objlen(L);
        for (int d = 0; d < num_coords && d < 3; ++d) {
          inp->ref_point[d] = glua_tbl_iget_number(L, d + 1, 0.0);
        }
      }
    }
  }
  return true;
}

void
gkyl_lw_get_bc_types(lua_State *L, const char *block, const char *key, int *lower, int *upper)
{
  *lower = *upper = 0;
  with_lua_tbl_tbl(L, key)
  {
    bool is_valid = glua_objlen(L) == 0;
    int *types[2] = {lower, upper};
    const char *sides[2] = {"lower", "upper"};
    for (int e = 0; e < 2 && is_valid; ++e) {
      with_lua_tbl_key(L, sides[e])
      {
        is_valid = lua_type(L, -1) == LUA_TTABLE;
        if (is_valid) {
          *types[e] = glua_tbl_get_integer(L, "type", 0);
          is_valid = *types[e] != 0;
        }
      }
    }
    if (!is_valid) {
      luaL_error(
        L,
        "%s: \"%s\" must be { lower = { type = ... }, upper = { type = ... } }, with a side for "
        "each physical or mirror edge of the direction (see the topology of the geometry) and no "
        "other!",
        block, key
      );
    }
  }
}

void
gkyl_lw_eval_cb(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct lua_func_ctx *fr = ctx;
  lua_State *L = fr->L;

  int ndim = fr->ndim;
  int nret = fr->nret;
  lua_rawgeti(L, LUA_REGISTRYINDEX, fr->func_ref);
  lua_pushnumber(L, t);
  lua_createtable(L, GKYL_MAX_DIM, 0);

  for (int i = 0; i < ndim; ++i) {
    lua_pushnumber(L, xn[i]);
    lua_rawseti(L, -2, i + 1);
  }

  if (lua_pcall(L, 2, nret, 0)) {
    const char *ret = lua_tostring(L, -1);
    luaL_error(L, "*** gkyl_lw_eval_cb ERROR: %s\n", ret);
  }

  for (int i = nret - 1; i >= 0; --i) { // need to fetch in reverse order
    fout[i] = lua_tonumber(L, -1);
    lua_pop(L, 1);
  }
}

#endif

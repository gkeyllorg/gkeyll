#ifdef GKYL_HAVE_LUA

#include <gkyl_app.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_blackhole_isotropic.h>
#include <gkyl_gr_boyer_lindquist.h>
#include <gkyl_lua_utils.h>
#include <gkyl_lw_priv.h>
#include <gkyl_util.h>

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
static const struct gkyl_str_int_pair topology_edges[] = {{"Physical", GKYL_TOPOLOGY_PHYSICAL},
                                                          {"Periodic", GKYL_TOPOLOGY_PERIODIC},
                                                          {"Wedge", GKYL_TOPOLOGY_WEDGE},
                                                          {"Axis", GKYL_TOPOLOGY_AXIS},
                                                          {"Origin", GKYL_TOPOLOGY_ORIGIN},
                                                          {0, 0}};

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
  if (strcmp(coordinates, "kerr-schild") != 0) {
    luaL_error(
      L, "%s: \"coordinates\" is \"kerr-schild\", \"boyer-lindquist\" or \"isotropic\"!", block
    );
  }
  return gkyl_gr_blackhole_new(false, mass, spin, pos_x, pos_y, pos_z);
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
        "each physical edge of the direction (see the topology of the geometry) and no other!",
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

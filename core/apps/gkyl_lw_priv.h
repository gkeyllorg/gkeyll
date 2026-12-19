#pragma once

#ifdef GKYL_HAVE_LUA

#include <gkyl_app.h>
#include <gkyl_basis.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_gr_stationary.h>
#include <gkyl_util.h>

#include <lua.h>
#include <lualib.h>
#include <lauxlib.h>
#include <gkyl_mom_type.h>

#include <string.h>

// Get basis type from string
static enum gkyl_basis_type
get_basis_type(const char *bnm)
{
  if (strcmp(bnm, "serendipity") == 0) {
    return GKYL_BASIS_MODAL_SERENDIPITY;
  }
  if (strcmp(bnm, "tensor") == 0) {
    return GKYL_BASIS_MODAL_TENSOR;
  }

  return GKYL_BASIS_MODAL_SERENDIPITY;
}

static void
register_types(lua_State *L, const struct gkyl_str_int_pair types[], const char *nm)
{
  lua_getglobal(L, "G0"); // push in a table inside global G0 table
  lua_pushstring(L, nm);

  lua_newtable(L);
  for (int i = 0; types[i].str != 0; ++i) {
    lua_pushstring(L, types[i].str);
    lua_pushinteger(L, types[i].val);
    lua_rawset(L, -3);
  }

  lua_rawset(L, -3);
}

// Used in call back passed to the initial conditions
struct lua_func_ctx {
  int func_ref; // reference to Lua function in registery
  int ndim, nret; // dimensions of function, number of return values
  lua_State *L; // Lua state
};

/**
 * Add distribution moment flags for species into Lua interpreter.
 *
 * @param L Lua state to use.
 */
void gkyl_register_distribution_moment_types(lua_State *L);

/**
 * Add boundary condition flags for species into Lua interpreter.
 *
 * @param L Lua state to use.
 */
void gkyl_register_species_bc_types(lua_State *L);

/**
 * Add boundary condition flags for field into Lua interpreter.
 *
 * @param L Lua state to use.
 */
void gkyl_register_field_bc_types(lua_State *L);

/**
 * Add the kinds of the edges of the grid (G0.Topology) into Lua interpreter.
 *
 * @param L Lua state to use.
 */
void gkyl_register_topology_types(lua_State *L);

/**
 * Topology of the geometry table on top of the stack: topology = { { lower = G0.Topology.<kind>,
 * upper = G0.Topology.<kind> }, ... }, one entry per grid direction. Raises a Lua error when the
 * table is missing or an entry lacks a side.
 *
 * @param L Lua state to use.
 * @param block Name of the geometry constructor, for the message.
 * @param topology On output, the kinds of the edges of each direction (GKYL_MAX_CDIM entries).
 * @return Number of directions the table lists.
 */
int gkyl_lw_get_topology(lua_State *L, const char *block, struct gkyl_topology_dir *topology);

/**
 * Black hole of the table on top of the stack, { mass = 1, spin = 0, posX = 0, posY = 0,
 * posZ = 0, coordinates = "kerr-schild", excisionRadius = 0 }: a black hole in the
 * Cartesian-like form of the coordinates named by "coordinates", "kerr-schild" (default),
 * "boyer-lindquist" or "isotropic". The last two take excisionRadius (default: the horizon), the
 * radius of the surface of the excision region. Raises a Lua error for any other coordinates.
 *
 * @param L Lua state to use.
 * @param block Name of the constructor, for the message.
 * @return New spacetime object of the black hole.
 */
struct gkyl_gr_spacetime *gkyl_lw_get_blackhole(lua_State *L, const char *block);

/**
 * Add the stationary states of a stationary spacetime (G0.Stationary) into Lua interpreter.
 *
 * @param L Lua state to use.
 */
void gkyl_register_stationary_types(lua_State *L);

/**
 * Stationary state of the table on top of the stack: stationary = { state = G0.Stationary.<state>,
 * ... } with the keys refPoint (a table of coordinates), refDensity, refPressure, refVelocity,
 * sonicRadius, relaxSpin, energyInf, fieldInf, ringDensity, ringRadius, ringTemperature and
 * ringWidth, for the members of struct gkyl_gr_stationary_inp of the same names. The chart, the
 * spacetime, the equation of state and the mass of a particle are left for the app to set. Raises
 * a Lua error when the table has no state.
 *
 * @param L Lua state to use.
 * @param block Name of the constructor, for the message.
 * @param inp On output, the stationary state (unchanged without the table).
 * @return Whether the table on top of the stack has a stationary state.
 */
bool gkyl_lw_get_stationary(lua_State *L, const char *block, struct gkyl_gr_stationary_inp *inp);

/**
 * Boundary-condition types of the two edges of a direction, from the table `key` of the table on
 * top of the stack: key = { lower = { type = ... }, upper = { type = ... } }, with a side for each
 * physical edge only. Raises a Lua error for any other form.
 *
 * @param L Lua state to use.
 * @param block Name of the species or field constructor, for the message.
 * @param key Name of the table ("bcx", "bcy" or "bcz").
 * @param lower On output, type of the lower edge (0 when the table has no lower side).
 * @param upper On output, type of the upper edge (0 when the table has no upper side).
 */
void gkyl_lw_get_bc_types(lua_State *L, const char *block, const char *key, int *lower, int *upper);

/**
 * Wrapper around Lua function for use in eval callbacks.
 */
void gkyl_lw_eval_cb(
  double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx
);

#endif

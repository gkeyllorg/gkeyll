#pragma once

#ifdef GKYL_HAVE_LUA

#include <gkyl_app.h>
#include <gkyl_app_geometry.h>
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
 * "boyer-lindquist", "isotropic" or "trumpet" (the stationary 1+log slice of a hole without spin,
 * in isotropic coordinates). excisionRadius (default: the horizon) is the radius, in those
 * coordinates, of the surface of the excision region. Raises a Lua error for any other
 * coordinates, and for a spin with the "trumpet" coordinates.
 *
 * @param L Lua state to use.
 * @param block Name of the constructor, for the message.
 * @return New spacetime object of the black hole.
 */
struct gkyl_gr_spacetime *gkyl_lw_get_blackhole(lua_State *L, const char *block);

// Contexts of the mapping functions of a geometry given in Lua. The app object holds them while
// the app runs.
struct gkyl_lw_geometry_ctx {
  struct lua_func_ctx mapc2p_ctx; // Context of mapc2p.
  struct lua_func_ctx mapc2p_pos_ctx[GKYL_MAX_CDIM]; // Contexts of the per-direction mappings.
};

/**
 * Add the geometry constructor of an app into Lua interpreter: G0.<app>.Geometry.new {
 *   chart = "cylindrical", spheroidalParameter = 0.0,
 *   coordinates = { "r", "phi" }, held = { z = 0.0 },
 *   mapc2p = function (t, xc) ... end,
 *   mapc2pPos = { { pmap = function (t, xc) ... end }, ... },
 *   topology = { { lower = G0.Topology.Axis, upper = G0.Topology.Physical }, ... },
 * }
 * where chart (absent for Cartesian) is the chart whose coordinates the grid has ("cylindrical",
 * "spherical" or "spheroidal", the last with its parameter spheroidalParameter), coordinates
 * (optional) names the coordinates of the chart of the directions of the app, held (optional) the
 * coordinates held at a value, mapc2p (optional) maps the computational coordinates to the
 * coordinates of the chart, mapc2pPos (optional) holds a per-direction mapping "pmap" of the
 * (scalar) computational coordinate of each direction that has one, and topology gives the kind
 * of the lower and of the upper edge of every grid direction (G0.Topology.Physical, Periodic,
 * Wedge, Axis or Origin).
 *
 * @param L Lua state to use.
 * @param app Name of the app in G0 ("Vlasov", "Moments").
 */
void gkyl_lw_register_geometry(lua_State *L, const char *app);

/**
 * Geometry of the app table on top of the stack (its "geometry" key, an object of
 * G0.<app>.Geometry.new). Raises a Lua error when the key is missing or is not such an object,
 * and when its topology does not list cdim directions.
 *
 * @param L Lua state to use.
 * @param app Name of the app in G0, for the messages.
 * @param cdim Number of grid directions.
 * @param geometry On output, the geometry input of the app; its mapping functions point to ctx.
 * @param ctx On output, the contexts of the mapping functions.
 */
void gkyl_lw_get_geometry(
  lua_State *L, const char *app, int cdim, struct gkyl_app_geometry *geometry,
  struct gkyl_lw_geometry_ctx *ctx
);

/**
 * Add the spacetime constructors of an app into Lua interpreter:
 * - G0.<app>.Spacetime.new { metric = <metric>, excision = false, frameRotation = 0.0,
 *   evolve = false }, the spacetime input of the app: metric is one of the objects below
 *   (it may be left out with a frame rotation: flat space), excision (default false) excises the
 *   cells whose centre lies in the excision region of the metric, frameRotation (default 0) is
 *   the angular velocity of the frame of the chart about the Z axis. The metric is fixed: evolve
 *   (default false) must be false.
 * - G0.<app>.Spacetime.Minkowski.new { }.
 * - G0.<app>.Spacetime.BlackHole.new { ... } (gkyl_lw_get_blackhole).
 * - G0.<app>.Spacetime.NeutronStar.new { mass = 1, spin = 0, massQuadrupole = 0,
 *   spinOctupole = 0, massHexadecapole = 0, posX = 0, posY = 0, posZ = 0 }.
 * - G0.<app>.Spacetime.BrillLindquist.new { mass1 = 1, mass2 = 1, posX1 = 0, posY1 = 0,
 *   posZ1 = 0, posX2 = 0, posY2 = 0, posZ2 = 0, excisionRadius1 = 0, excisionRadius2 = 0 }:
 *   excisionRadius1 and excisionRadius2 (default: the horizon of each hole) are the coordinate radii
 *   of the excision regions about the two holes.
 * A metric object has the methods, each at a time and a point (t, x, y, z) of the Cartesian-like
 * coordinates of the spacetime: spatialMetricTensor, invSpatialMetricTensor,
 * spatialMetricDeterminant, lapseFunction, shiftVector, excisionRegion, conformalFactor,
 * bssnConformalFactor, and, with the spacings (dx, dy, dz) of the finite differences after the
 * point: extrinsicCurvatureTensor, lapseFunctionDer, shiftVectorDer, spatialMetricTensorDer,
 * conformalFactorDer, bssnConformalFactorDer, bssnConformalFactorDer2. Scalars are numbers
 * (excisionRegion a boolean), vectors and tensors are tables indexed from 1; a derivative has
 * the direction of the derivative as its first index.
 *
 * @param L Lua state to use.
 * @param app Name of the app in G0 ("Vlasov", "Moments").
 */
void gkyl_lw_register_spacetime(lua_State *L, const char *app);

/**
 * G0.<app>.Spacetime.new (gkyl_lw_register_spacetime): pushes the object of the spacetime input
 * of the table on top of the stack.
 *
 * @param L Lua state to use.
 * @return Number of values pushed (1).
 */
int gkyl_lw_spacetime_new(lua_State *L);

/**
 * Metric of the table on top of the stack (its "metric" key, an object of
 * G0.<app>.Spacetime.Minkowski.new, BlackHole.new, NeutronStar.new or BrillLindquist.new).
 *
 * @param L Lua state to use.
 * @return Metric (0 when the key is missing or is not such an object). It belongs to the Lua
 *   object of the metric: a caller that outlives that object acquires it.
 */
struct gkyl_gr_spacetime *gkyl_lw_get_metric(lua_State *L);

/**
 * Spacetime of the app table on top of the stack (its "spacetime" key, an object of
 * G0.<app>.Spacetime.new). Without the key the output is left as it is.
 *
 * @param L Lua state to use.
 * @param spacetime On output, the spacetime input of the app. The metric belongs to the Lua
 *   object of the metric: a caller that outlives that object acquires it.
 */
void gkyl_lw_get_spacetime(lua_State *L, struct gkyl_app_spacetime *spacetime);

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

#ifdef GKYL_HAVE_LUA

#include <gkyl_alloc.h>
#include <gkyl_bc_emission.h>
#include <gkyl_eqn_type.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_schwarzschild.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_lua_utils.h>
#include <gkyl_lw_priv.h>
#include <gkyl_null_comm.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_lw.h>
#include <gkyl_vlasov_priv.h>
#include <gkyl_wv_advect.h>
#include <gkyl_wv_canonical_pb_fluid.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>
#include <gkyl_wv_iso_euler.h>
#include <gkyl_wv_sr_euler.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>
#include <gkyl_zero_lw.h>

#include <lua.h>
#include <lualib.h>
#include <lauxlib.h>
#include <limits.h>
#include <math.h>

#include <string.h>

#include <stc/coption.h>
#include <kann.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

// Poisson boundary conditions -> enum map.
static const struct gkyl_str_int_pair poisson_bcs[] = {
  {"bcPeriodic", GKYL_POISSON_PERIODIC},
  {"bcDirichlet", GKYL_POISSON_DIRICHLET},
  {"bcNeumann", GKYL_POISSON_NEUMANN},
  {"bcRobin", GKYL_POISSON_ROBIN},
  {0, 0}
};

// Vlasov projection type -> enum map.
static const struct gkyl_str_int_pair projection_type[] = {
  {"Func", GKYL_PROJ_FUNC},
  {"MaxwellianPrimitive", GKYL_PROJ_MAXWELLIAN_PRIM},
  {"MaxwellianLab", GKYL_PROJ_MAXWELLIAN_LAB},
  {"BiMaxwellian", GKYL_PROJ_BIMAXWELLIAN},
  {"LTE", GKYL_PROJ_VLASOV_LTE},
  {0, 0}
};

// Vlasov model type -> enum map.
static const struct gkyl_str_int_pair model_type[] = {
  {"Default", GKYL_MODEL_DEFAULT},
  {"SR", GKYL_MODEL_SR},
  {"CanonicalPB", GKYL_MODEL_CANONICAL_PB},
  {"CanonicalPBGR", GKYL_MODEL_CANONICAL_PB_GR},
  {"Triad", GKYL_MODEL_TRIAD},
  {"TriadGR", GKYL_MODEL_TRIAD_GR},
  {0, 0}
};

// Vlasov field type -> enum map.
static const struct gkyl_str_int_pair field_type[] = {
  {"Default", GKYL_FIELD_E_B},
  {"Phi", GKYL_FIELD_PHI},
  {"Null", GKYL_FIELD_NULL},
  {"GR", GKYL_FIELD_GR_D_B},
  {0, 0}
};

// Riemann solver of the Maxwell field -> enum map.
static const struct gkyl_str_int_pair maxwell_rp_type[] = {
  {"Default", GKYL_MAXWELL_FRAME_RP_DEFAULT},
  {"Roe", GKYL_MAXWELL_FRAME_RP_ROE},
  {"Lax", GKYL_MAXWELL_FRAME_RP_LAX},
  {0, 0}
};

// Triad preset geometry type -> enum map.
static const struct gkyl_str_int_pair triad_geom_type[] = {
  {"None", GKYL_TRIAD_NONE},
  {"Flat", GKYL_TRIAD_FLAT},
  {"Annulus", GKYL_TRIAD_ANNULUS},
  {"Cylindrical_rz", GKYL_TRIAD_CYLINDRICAL_RZ},
  {"Spherical_rtheta", GKYL_TRIAD_SPHERICAL_RTHETA},
  {"GR_KS_rphi", GKYL_TRIAD_GR_KERR_SCHILD_RPHI},
  {"GR_KS_r", GKYL_TRIAD_GR_KERR_SCHILD_R},
  {"GR_KS_rtheta", GKYL_TRIAD_GR_KERR_SCHILD_RTHETA},
  {"GR_KS_3V", GKYL_TRIAD_GR_KERR_SCHILD_3V},
  {"GR_KS_Cart_3V", GKYL_TRIAD_CART_GR_KERR_SCHILD_3V},
  {0, 0}
};

// Vlasov collision type -> enum map.
static const struct gkyl_str_int_pair collision_type[] = {
  {"None", GKYL_NO_COLLISIONS},
  {"BGK", GKYL_BGK_COLLISIONS},
  {"LBO", GKYL_LBO_COLLISIONS},
  {"FPO", GKYL_FPO_COLLISIONS},
  {0, 0}
};

// Vlasov source type -> enum map.
static const struct gkyl_str_int_pair source_type[] = {
  {"None", GKYL_NO_SOURCE},
  {"Func", GKYL_FUNC_SOURCE},
  {"Proj", GKYL_PROJ_SOURCE},
  {"Adapt", GKYL_PROJ_ADAPT_DENSITY_SOURCE},
  {"BoundaryFlux", GKYL_BFLUX_SOURCE},
  {0, 0}
};

// Vlasov radiation type -> enum map.
static const struct gkyl_str_int_pair radiation_type[] = {
  {"None", GKYL_VM_NO_RADIATION},
  {"Compton", GKYL_VM_COMPTON_RADIATION},
  {"Curvature", GKYL_VM_CURVATURE_RADIATION},
  {0, 0}
};

// Kind of the species of a side of an entry of the collision rates -> enum map.
static const struct gkyl_str_int_pair coll_side_type[] =
  {{"Charged", GKYL_VLASOV_COLL_SIDE_CHARGED}, {"Neutral", GKYL_VLASOV_COLL_SIDE_NEUTRAL}, {0, 0}};

void
gkyl_register_poisson_bc_types(lua_State *L)
{
  register_types(L, poisson_bcs, "PoissonBc");
}

void
gkyl_register_vlasov_projection_types(lua_State *L)
{
  register_types(L, projection_type, "Projection");
}

void
gkyl_register_vlasov_model_types(lua_State *L)
{
  register_types(L, model_type, "Model");
}

void
gkyl_register_vlasov_field_types(lua_State *L)
{
  register_types(L, field_type, "FieldModel");
}

void
gkyl_register_vlasov_maxwell_rp_types(lua_State *L)
{
  register_types(L, maxwell_rp_type, "MaxwellRP");
}

void
gkyl_register_vlasov_triad_geom_types(lua_State *L)
{
  register_types(L, triad_geom_type, "TriadGeom");
}

void
gkyl_register_vlasov_collision_types(lua_State *L)
{
  register_types(L, collision_type, "Collisions");
}

void
gkyl_register_vlasov_source_types(lua_State *L)
{
  register_types(L, source_type, "Source");
}

void
gkyl_register_vlasov_radiation_types(lua_State *L)
{
  register_types(L, radiation_type, "VMRadiation");
}

void
gkyl_register_vlasov_coll_side_types(lua_State *L)
{
  register_types(L, coll_side_type, "CollSide");
}

// Stored rate coefficients of Schunk and Nagy (gkyl_coll_rate_data.h) -> enum map.
static const struct gkyl_str_int_pair schunk_nagy_type[] = {
  {"ElcN2", GKYL_COLL_RATE_SN_ELC_N2},
  {"ElcO2", GKYL_COLL_RATE_SN_ELC_O2},
  {"ElcO", GKYL_COLL_RATE_SN_ELC_O},
  {"IonN2", GKYL_COLL_RATE_SN_ION_N2},
  {"IonO2", GKYL_COLL_RATE_SN_ION_O2},
  {"IonO", GKYL_COLL_RATE_SN_ION_O},
  {"OpO", GKYL_COLL_RATE_SN_OP_O},
  {"O2pO2", GKYL_COLL_RATE_SN_O2P_O2},
  {0, 0}
};

void
gkyl_register_vlasov_schunk_nagy_types(lua_State *L)
{
  register_types(L, schunk_nagy_type, "SchunkNagy");
}

// A rate coefficient given as a Lua function k(T, pair), with pair.mass and pair.charge the
// masses and the charges of the two species (1: a species of the first side of the entry).
struct vm_coll_rate_lw_ctx {
  lua_State *L; // Lua state.
  int func_ref; // Lua registry reference to the function.
};

static double
vm_coll_rate_lw_cb(double temp, const struct gkyl_vlasov_coll_pair *pair, void *ctx)
{
  struct vm_coll_rate_lw_ctx *fr = ctx;
  lua_State *L = fr->L;
  lua_rawgeti(L, LUA_REGISTRYINDEX, fr->func_ref);
  lua_pushnumber(L, temp);
  lua_createtable(L, 0, 2);
  const char *key[2] = {"mass", "charge"};
  const double *val[2] = {pair->mass, pair->charge};
  for (int k = 0; k < 2; ++k) {
    lua_createtable(L, 2, 0);
    for (int i = 0; i < 2; ++i) {
      lua_pushnumber(L, val[k][i]);
      lua_rawseti(L, -2, i + 1);
    }
    lua_setfield(L, -2, key[k]);
  }
  if (lua_pcall(L, 2, 1, 0)) {
    const char *ret = lua_tostring(L, -1);
    luaL_error(L, "*** collisionRates rate function ERROR: %s\n", ret);
  }
  double coef = lua_tonumber(L, -1);
  lua_pop(L, 1);
  return coef;
}

// Read a side of an entry of the collision rates from the value on top of the stack: the name
// of a species, a table of names, or a kind (G0.CollSide.Charged, G0.CollSide.Neutral).
static void
vm_coll_rate_lw_side(lua_State *L, struct gkyl_vlasov_coll_side *side)
{
  *side = (struct gkyl_vlasov_coll_side){.kind = GKYL_VLASOV_COLL_SIDE_NAMED};
  if (lua_type(L, -1) == LUA_TNUMBER) {
    side->kind = lua_tointeger(L, -1);
  } else if (lua_type(L, -1) == LUA_TSTRING) {
    side->num_species = 1;
    strcpy(side->species[0], lua_tostring(L, -1));
  } else if (lua_istable(L, -1)) {
    int num_names = glua_objlen(L);
    if (num_names > GKYL_MAX_SPECIES) {
      luaL_error(L, "collisionRates: a side of an entry names too many species.");
    }
    side->num_species = num_names;
    for (int k = 0; k < num_names; ++k) {
      strcpy(side->species[k], glua_tbl_iget_string(L, k + 1, ""));
    }
  } else {
    luaL_error(
      L, "collisionRates: a side of an entry is a species name, a table of names or a G0.CollSide."
    );
  }
}

// Magic IDs for use in distinguishing various species and field types.
enum vlasov_magic_ids {
  VLASOV_SPECIES_DEFAULT = 100, // Kinetic species.
  VLASOV_FIELD_DEFAULT, // Field.
  VLASOV_FLUID_SPECIES_DEFAULT, // Fluid species.
  VLASOV_PKPM_SPECIES_DEFAULT, // PKPM species.
  VLASOV_EQN_DEFAULT, // Equation object.
  VLASOV_EMISSION_DEFAULT, // Emission model or emitting-wall context object.
  VLASOV_GEOM_DEFAULT, // Preset triad geometries.
  VLASOV_GEOMETRY_DEFAULT, // Geometry of the app.
  VLASOV_SPACETIME_METRIC_DEFAULT, // Metric of a spacetime.
  VLASOV_SPACETIME_DEFAULT // Spacetime of the app.
};

// Metatable name for equation object input struct.
#define VLASOV_WAVE_EQN_METATABLE_NM "GkeyllZero.App.Vlasov.Eq"

// Methods for manipulating gkyl_wv_eqn objects.

// Lua userdata object for constructing wave equation objects.
struct wv_eqn_lw {
  int magic; // This must be the first element in the struct.
  struct gkyl_wv_eqn *eqn; // Equation object.
};

// Clean up memory allocated for equation object.
static int
wv_eqn_lw_gc(lua_State *L)
{
  struct wv_eqn_lw **l_wv_lw = GKYL_CHECK_UDATA(L, VLASOV_WAVE_EQN_METATABLE_NM);
  struct wv_eqn_lw *wv_lw = *l_wv_lw;

  gkyl_wv_eqn_release(wv_lw->eqn);
  gkyl_free(*l_wv_lw);

  return 0;
}

// Get the equation object of the userdata on top of the stack.
static struct gkyl_wv_eqn *
wv_eqn_get(lua_State *L)
{
  struct wv_eqn_lw **l_wv_lw = luaL_checkudata(L, -1, VLASOV_WAVE_EQN_METATABLE_NM);
  struct wv_eqn_lw *wv_lw = *l_wv_lw;

  return wv_lw->eqn;
}

/* *************** */
/* Euler Equations */
/* *************** */

static bool vm_lw_use_gpu(lua_State *L);

// Boundary conditions of a fluid species on the two edges of a direction, from the table `key` of
// the table on top of the stack (gkyl_lw_get_bc_types).
static void
vm_lw_get_species_bcs(lua_State *L, const char *block, const char *key, struct gkyl_vlasov_bcs *bcs)
{
  int lower = 0, upper = 0;
  gkyl_lw_get_bc_types(L, block, key, &lower, &upper);
  bcs->lower.type = lower;
  bcs->upper.type = upper;
}

// Boundary conditions of the field on the two edges of a direction, from the table `key` of the
// table on top of the stack (gkyl_lw_get_bc_types).
static void
vm_lw_get_field_bcs(lua_State *L, const char *key, struct gkyl_vlasov_field_bcs *bcs)
{
  int lower = 0, upper = 0;
  gkyl_lw_get_bc_types(L, "Field", key, &lower, &upper);
  bcs->lower.type = lower;
  bcs->upper.type = upper;
}

// Check that the BC table on top of the stack has no array part: a kinetic species takes
// { lower = { type = ... }, upper = { type = ... } }, either side optional.
static void
vm_lw_check_bc_sides(lua_State *L, const char *key)
{
  if (glua_objlen(L) != 0) {
    luaL_error(
      L, "Species: \"%s\" must be { lower = { type = ... }, upper = { type = ... } }!", key
    );
  }
}

// Euler.new { gasGamma = 1.4, rpType = G0.EulerRP.HLLC }
// where rpType is one of G0.EulerRP.Roe, G0.EulerRP.Lax, G0.EulerRP.HLL or G0.EulerRP.HLLC
// (default HLLC): the Riemann solver of the numerical flux of the DG Euler fluid.
static int
eqn_euler_lw_new(lua_State *L)
{
  double gas_gamma = glua_tbl_get_number(L, "gasGamma", 1.4);
  enum gkyl_wv_euler_rp rp_type = glua_tbl_get_integer(L, "rpType", WV_EULER_RP_HLLC);
  if (rp_type != WV_EULER_RP_ROE && rp_type != WV_EULER_RP_HLLC && rp_type != WV_EULER_RP_LAX &&
      rp_type != WV_EULER_RP_HLL) {
    return luaL_error(
      L, "Euler: \"rpType\" must be G0.EulerRP.Roe, G0.EulerRP.HLLC, G0.EulerRP.Lax or "
         "G0.EulerRP.HLL!"
    );
  }

  struct wv_eqn_lw *euler_lw = gkyl_malloc(sizeof(*euler_lw));

  // The fluid-species limiter dereferences the equation on the device, so the
  // equation needs its device copy whenever the run is on the GPU.
  euler_lw->magic = VLASOV_EQN_DEFAULT;
  euler_lw->eqn = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = gas_gamma,
    .rp_type = rp_type,
    .use_gpu = vm_lw_use_gpu(L),
  });

  // Create Lua userdata.
  struct wv_eqn_lw **l_euler_lw = lua_newuserdata(L, sizeof(struct wv_eqn_lw *));
  *l_euler_lw = euler_lw; // Point userdata to the equation object.

  // Set metatable.
  luaL_getmetatable(L, VLASOV_WAVE_EQN_METATABLE_NM);
  lua_setmetatable(L, -2);

  return 1;
}

// Equation constructor.
static struct luaL_Reg eqn_euler_ctor[] = {{"new", eqn_euler_lw_new}, {0, 0}};

/* ************************** */
/* Isothermal Euler Equations */
/* ************************** */

// IsoEuler.new { vThermal = 1.0, rpType = G0.IsoEulerRP.Roe }
// where rpType is one of G0.IsoEulerRP.Roe or G0.IsoEulerRP.Lax (default Roe): the Riemann
// solver of the numerical flux of the DG isothermal Euler fluid. Not available on the GPU.
static int
eqn_iso_euler_lw_new(lua_State *L)
{
  double vt = glua_tbl_get_number(L, "vThermal", -1.0);
  if (vt < 0) {
    return luaL_error(L, "Thermal velocity \"vThermal\" not specified properly!");
  }
  enum gkyl_wv_iso_euler_rp rp_type = glua_tbl_get_integer(L, "rpType", WV_ISO_EULER_RP_ROE);
  if (rp_type != WV_ISO_EULER_RP_ROE && rp_type != WV_ISO_EULER_RP_LAX) {
    return luaL_error(L, "IsoEuler: \"rpType\" must be G0.IsoEulerRP.Roe or G0.IsoEulerRP.Lax!");
  }

  struct wv_eqn_lw *iso_euler_lw = gkyl_malloc(sizeof(*iso_euler_lw));
  iso_euler_lw->magic = VLASOV_EQN_DEFAULT;
  iso_euler_lw->eqn = gkyl_wv_iso_euler_inew(&(struct gkyl_wv_iso_euler_inp){
    .vt = vt,
    .rp_type = rp_type,
    .use_gpu = false,
  });

  // Create Lua userdata.
  struct wv_eqn_lw **l_iso_euler_lw = lua_newuserdata(L, sizeof(struct wv_eqn_lw *));
  *l_iso_euler_lw = iso_euler_lw; // Point userdata to the equation object.

  // Set metatable.
  luaL_getmetatable(L, VLASOV_WAVE_EQN_METATABLE_NM);
  lua_setmetatable(L, -2);

  return 1;
}

// Equation constructor.
static struct luaL_Reg eqn_iso_euler_ctor[] = {{"new", eqn_iso_euler_lw_new}, {0, 0}};

/* ************************************ */
/* Special Relativistic Euler Equations */
/* ************************************ */

// SrEuler.new { eos = G0.SrEulerEOS.Synge, gasGamma = 5/3, vdim = 3, rpType = G0.SrEulerRP.HLLC }
// where eos is one of G0.SrEulerEOS.Ideal (with gasGamma), G0.SrEulerEOS.RC or
// G0.SrEulerEOS.Synge (with vdim), and rpType one of G0.SrEulerRP.HLLC, G0.SrEulerRP.HLL or
// G0.SrEulerRP.Lax (default HLLC): the Riemann solver of the numerical flux of the DG SR Euler
// fluid.
static int
eqn_sr_euler_lw_new(lua_State *L)
{
  enum gkyl_wv_sr_euler_eos eos = glua_tbl_get_integer(L, "eos", WV_SR_EULER_EOS_IDEAL);
  double gas_gamma = glua_tbl_get_number(L, "gasGamma", 5.0 / 3.0);
  int vdim = glua_tbl_get_integer(L, "vdim", 3);
  enum gkyl_wv_sr_euler_rp rp_type = glua_tbl_get_integer(L, "rpType", WV_SR_EULER_RP_HLLC);
  if (eos != WV_SR_EULER_EOS_IDEAL && eos != WV_SR_EULER_EOS_RC && eos != WV_SR_EULER_EOS_SYNGE) {
    return luaL_error(
      L, "SrEuler: \"eos\" must be G0.SrEulerEOS.Ideal, G0.SrEulerEOS.RC or G0.SrEulerEOS.Synge!"
    );
  }
  if (rp_type != WV_SR_EULER_RP_HLLC && rp_type != WV_SR_EULER_RP_HLL &&
      rp_type != WV_SR_EULER_RP_LAX) {
    return luaL_error(
      L, "SrEuler: \"rpType\" must be G0.SrEulerRP.HLLC, G0.SrEulerRP.HLL or G0.SrEulerRP.Lax!"
    );
  }

  struct wv_eqn_lw *sr_euler_lw = gkyl_malloc(sizeof(*sr_euler_lw));

  sr_euler_lw->magic = VLASOV_EQN_DEFAULT;
  sr_euler_lw->eqn = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
    .eos = eos,
    .gas_gamma = gas_gamma,
    .vdim = vdim,
    .rp_type = rp_type,
    .use_gpu = vm_lw_use_gpu(L),
  });

  // Create Lua userdata.
  struct wv_eqn_lw **l_sr_euler_lw = lua_newuserdata(L, sizeof(struct wv_eqn_lw *));
  *l_sr_euler_lw = sr_euler_lw; // Point userdata to the equation object.

  // Set metatable.
  luaL_getmetatable(L, VLASOV_WAVE_EQN_METATABLE_NM);
  lua_setmetatable(L, -2);

  return 1;
}

// The SR Euler equation object at Lua stack index 1.
static const struct gkyl_wv_eqn *
eqn_sr_euler_lw_get(lua_State *L)
{
  struct wv_eqn_lw **l_wv_lw = luaL_checkudata(L, 1, VLASOV_WAVE_EQN_METATABLE_NM);
  const struct gkyl_wv_eqn *eqn = (*l_wv_lw)->eqn;
  if (eqn->type != GKYL_EQN_SR_EULER) {
    luaL_error(L, "SrEuler: the equation object is not an SR Euler object!");
  }
  return eqn;
}

// SrEuler.consVars(eqn, rho, theta, ux, uy, uz) returns D, Sx, Sy, Sz, tau: the conserved state
// of rest-frame density rho, theta = p/rho and four-velocity u with the equation of state of eqn.
static int
eqn_sr_euler_lw_cons_vars(lua_State *L)
{
  const struct gkyl_wv_eqn *eqn = eqn_sr_euler_lw_get(L);
  double u[3] = {luaL_checknumber(L, 4), luaL_checknumber(L, 5), luaL_checknumber(L, 6)};
  double q[5];
  gkyl_wv_sr_euler_cons_vars(eqn, luaL_checknumber(L, 2), luaL_checknumber(L, 3), u, q);
  for (int i = 0; i < 5; ++i) {
    lua_pushnumber(L, q[i]);
  }
  return 5;
}

// SrEuler.primVars(eqn, D, Sx, Sy, Sz, tau) returns rho, theta, ux, uy, uz.
static int
eqn_sr_euler_lw_prim_vars(lua_State *L)
{
  const struct gkyl_wv_eqn *eqn = eqn_sr_euler_lw_get(L);
  double q[5], v[5];
  for (int i = 0; i < 5; ++i) {
    q[i] = luaL_checknumber(L, 2 + i);
  }
  gkyl_wv_sr_euler_prim_vars(eqn, q, v);
  for (int i = 0; i < 5; ++i) {
    lua_pushnumber(L, v[i]);
  }
  return 5;
}

// Equation constructor and state maps.
static struct luaL_Reg eqn_sr_euler_ctor[] = {
  {"new", eqn_sr_euler_lw_new},
  {"consVars", eqn_sr_euler_lw_cons_vars},
  {"primVars", eqn_sr_euler_lw_prim_vars},
  {0, 0}
};

/* ******************************************************************************* */
/* Special Relativistic Euler Equations (Ultra-Relativistic Equation of State) */
/* ******************************************************************************* */

// SrUltraRelEuler.new { gasGamma = 4/3, rpType = G0.SrUltraRelEulerRP.HLLC }
// where rpType is one of G0.SrUltraRelEulerRP.HLLC, G0.SrUltraRelEulerRP.HLL,
// G0.SrUltraRelEulerRP.Roe or G0.SrUltraRelEulerRP.Lax (default HLLC): the Riemann solver of the
// numerical flux of the DG SR Euler fluid of an ultra-relativistic gas, state [E, S_x, S_y, S_z].
static int
eqn_sr_ultra_rel_euler_lw_new(lua_State *L)
{
  double gas_gamma = glua_tbl_get_number(L, "gasGamma", 4.0 / 3.0);
  enum gkyl_wv_sr_ultra_rel_euler_rp rp_type =
    glua_tbl_get_integer(L, "rpType", WV_SR_ULTRA_REL_EULER_RP_HLLC);
  if (rp_type != WV_SR_ULTRA_REL_EULER_RP_HLLC && rp_type != WV_SR_ULTRA_REL_EULER_RP_HLL &&
      rp_type != WV_SR_ULTRA_REL_EULER_RP_ROE && rp_type != WV_SR_ULTRA_REL_EULER_RP_LAX) {
    return luaL_error(
      L, "SrUltraRelEuler: \"rpType\" must be G0.SrUltraRelEulerRP.HLLC, "
         "G0.SrUltraRelEulerRP.HLL, G0.SrUltraRelEulerRP.Roe or G0.SrUltraRelEulerRP.Lax!"
    );
  }

  struct wv_eqn_lw *sr_ultra_rel_euler_lw = gkyl_malloc(sizeof(*sr_ultra_rel_euler_lw));

  sr_ultra_rel_euler_lw->magic = VLASOV_EQN_DEFAULT;
  sr_ultra_rel_euler_lw->eqn =
    gkyl_wv_sr_ultra_rel_euler_inew(&(struct gkyl_wv_sr_ultra_rel_euler_inp){
      .gas_gamma = gas_gamma,
      .rp_type = rp_type,
      .use_gpu = vm_lw_use_gpu(L),
    });

  // Create Lua userdata.
  struct wv_eqn_lw **l_sr_ultra_rel_euler_lw = lua_newuserdata(L, sizeof(struct wv_eqn_lw *));
  *l_sr_ultra_rel_euler_lw = sr_ultra_rel_euler_lw; // Point userdata to the equation object.

  // Set metatable.
  luaL_getmetatable(L, VLASOV_WAVE_EQN_METATABLE_NM);
  lua_setmetatable(L, -2);

  return 1;
}

// The ultra-relativistic SR Euler equation object at Lua stack index 1.
static const struct gkyl_wv_eqn *
eqn_sr_ultra_rel_euler_lw_get(lua_State *L)
{
  struct wv_eqn_lw **l_wv_lw = luaL_checkudata(L, 1, VLASOV_WAVE_EQN_METATABLE_NM);
  const struct gkyl_wv_eqn *eqn = (*l_wv_lw)->eqn;
  if (eqn->type != GKYL_EQN_SR_ULTRA_REL_EULER) {
    luaL_error(
      L, "SrUltraRelEuler: the equation object is not an ultra-relativistic SR Euler object!"
    );
  }
  return eqn;
}

// SrUltraRelEuler.consVars(eqn, e, vx, vy, vz) returns E, Sx, Sy, Sz: the conserved state of
// rest-frame energy density e and velocity v with the adiabatic index of eqn.
static int
eqn_sr_ultra_rel_euler_lw_cons_vars(lua_State *L)
{
  const struct gkyl_wv_eqn *eqn = eqn_sr_ultra_rel_euler_lw_get(L);
  double vel[3] = {luaL_checknumber(L, 3), luaL_checknumber(L, 4), luaL_checknumber(L, 5)};
  double q[4];
  gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, luaL_checknumber(L, 2), vel, q);
  for (int i = 0; i < 4; ++i) {
    lua_pushnumber(L, q[i]);
  }
  return 4;
}

// SrUltraRelEuler.primVars(eqn, E, Sx, Sy, Sz) returns e, vx, vy, vz.
static int
eqn_sr_ultra_rel_euler_lw_prim_vars(lua_State *L)
{
  const struct gkyl_wv_eqn *eqn = eqn_sr_ultra_rel_euler_lw_get(L);
  double q[4], v[4];
  for (int i = 0; i < 4; ++i) {
    q[i] = luaL_checknumber(L, 2 + i);
  }
  gkyl_wv_sr_ultra_rel_euler_prim_vars(eqn, q, v);
  for (int i = 0; i < 4; ++i) {
    lua_pushnumber(L, v[i]);
  }
  return 4;
}

// Equation constructor and state maps.
static struct luaL_Reg eqn_sr_ultra_rel_euler_ctor[] = {
  {"new", eqn_sr_ultra_rel_euler_lw_new},
  {"consVars", eqn_sr_ultra_rel_euler_lw_cons_vars},
  {"primVars", eqn_sr_ultra_rel_euler_lw_prim_vars},
  {0, 0}
};

/* ************************************************************************ */
/* General Relativistic Euler Equations (Ideal and Ultra-Relativistic Gases) */
/* ************************************************************************ */

// Riemann solvers of the GR Euler objects by name.
static const struct gkyl_str_int_pair vm_gr_euler_rp_type[] =
  {{"hllc", WV_GR_EULER_RP_HLLC}, {"hll", WV_GR_EULER_RP_HLL}, {"lax", WV_GR_EULER_RP_LAX}, {0, 0}};
static const struct gkyl_str_int_pair vm_gr_ultra_rel_euler_rp_type[] = {
  {"hllc", WV_GR_ULTRA_REL_EULER_RP_HLLC},
  {"hll", WV_GR_ULTRA_REL_EULER_RP_HLL},
  {"roe", WV_GR_ULTRA_REL_EULER_RP_ROE},
  {"lax", WV_GR_ULTRA_REL_EULER_RP_LAX},
  {0, 0}
};

// Value of the Riemann solver named by the "rpType" field of the table on top of the stack
// (default_name when absent); an unknown name is an error.
static int
vm_gr_rp_type(
  lua_State *L, const struct gkyl_str_int_pair *pairs, const char *default_name,
  const char *eqn_name
)
{
  const char *rp_str = glua_tbl_get_string(L, "rpType", default_name);
  int rp_type = gkyl_search_str_int_pair_by_str(pairs, rp_str, -1);
  if (rp_type < 0) {
    luaL_error(L, "%s: unknown rpType \"%s\".", eqn_name, rp_str);
  }
  return rp_type;
}

// GREuler.new { gasGamma = 5/3, rpType = "hllc" }
// where rpType is one of "hllc", "hll" (in the locally flat frame of each face node) or "lax"
// (in the curved coordinates): the DG GR Euler fluid of an ideal gas, state
// sqrt(gamma) [D, S_x, S_y, S_z, tau], on the spacetime of the app (Spacetime.new).
static int
eqn_gr_euler_lw_new(lua_State *L)
{
  struct wv_eqn_lw *gr_euler_lw = gkyl_malloc(sizeof(*gr_euler_lw));

  double gas_gamma = glua_tbl_get_number(L, "gasGamma", 5.0 / 3.0);
  enum gkyl_wv_gr_euler_rp rp_type = vm_gr_rp_type(L, vm_gr_euler_rp_type, "hllc", "GREuler");

  gr_euler_lw->magic = VLASOV_EQN_DEFAULT;
  gr_euler_lw->eqn = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = gas_gamma,
    .rp_type = rp_type,
  });

  // Create Lua userdata.
  struct wv_eqn_lw **l_gr_euler_lw = lua_newuserdata(L, sizeof(struct wv_eqn_lw *));
  *l_gr_euler_lw = gr_euler_lw; // Point userdata to the equation object.

  // Set metatable.
  luaL_getmetatable(L, VLASOV_WAVE_EQN_METATABLE_NM);
  lua_setmetatable(L, -2);

  return 1;
}

// Equation constructor.
static struct luaL_Reg eqn_gr_euler_ctor[] = {{"new", eqn_gr_euler_lw_new}, {0, 0}};

// GRUltraRelEuler.new { gasGamma = 4/3, rpType = "hllc" }
// where rpType is one of "hllc", "hll", "roe" (in the locally flat frame of each face node) or
// "lax" (in the curved coordinates): the DG GR Euler fluid of an ultra-relativistic gas, state
// sqrt(gamma) [E, S_x, S_y, S_z], on the spacetime of the app (Spacetime.new).
static int
eqn_gr_ultra_rel_euler_lw_new(lua_State *L)
{
  struct wv_eqn_lw *gr_ultra_rel_euler_lw = gkyl_malloc(sizeof(*gr_ultra_rel_euler_lw));

  double gas_gamma = glua_tbl_get_number(L, "gasGamma", 4.0 / 3.0);
  enum gkyl_wv_gr_ultra_rel_euler_rp rp_type =
    vm_gr_rp_type(L, vm_gr_ultra_rel_euler_rp_type, "hllc", "GRUltraRelEuler");

  gr_ultra_rel_euler_lw->magic = VLASOV_EQN_DEFAULT;
  gr_ultra_rel_euler_lw->eqn = gkyl_wv_gr_ultra_rel_euler_inew(
    &(struct gkyl_wv_gr_ultra_rel_euler_inp){.gas_gamma = gas_gamma, .rp_type = rp_type}
  );

  // Create Lua userdata.
  struct wv_eqn_lw **l_gr_ultra_rel_euler_lw = lua_newuserdata(L, sizeof(struct wv_eqn_lw *));
  *l_gr_ultra_rel_euler_lw = gr_ultra_rel_euler_lw; // Point userdata to the equation object.

  // Set metatable.
  luaL_getmetatable(L, VLASOV_WAVE_EQN_METATABLE_NM);
  lua_setmetatable(L, -2);

  return 1;
}

// Equation constructor.
static struct luaL_Reg eqn_gr_ultra_rel_euler_ctor[] = {
  {"new", eqn_gr_ultra_rel_euler_lw_new},
  {0, 0}
};

/* ****************************** */
/* Advection Equation */
/* ****************************** */

// Advect.new { }
static int
eqn_advect_lw_new(lua_State *L)
{
  struct wv_eqn_lw *advect_lw = gkyl_malloc(sizeof(*advect_lw));

  advect_lw->magic = VLASOV_EQN_DEFAULT;
  // Set a constant speed of 1.0; Advection velocity in DG advection equation
  // is handled by the app_advect function initialized in the FluidSpecies table.
  advect_lw->eqn = gkyl_wv_advect_new(1.0, false);

  // Create Lua userdata.
  struct wv_eqn_lw **l_advect_lw = lua_newuserdata(L, sizeof(struct wv_eqn_lw *));
  *l_advect_lw = advect_lw; // Point userdata to the equation object.

  // Set metatable.
  luaL_getmetatable(L, VLASOV_WAVE_EQN_METATABLE_NM);
  lua_setmetatable(L, -2);

  return 1;
}

// Equation constructor.
static struct luaL_Reg eqn_advect_ctor[] = {{"new", eqn_advect_lw_new}, {0, 0}};

/* ****************************** */
/* incompressible Euler Equations */
/* ****************************** */

// IncompressEuler.new { }
static int
eqn_incompress_euler_lw_new(lua_State *L)
{
  struct wv_eqn_lw *incompress_euler_lw = gkyl_malloc(sizeof(*incompress_euler_lw));

  incompress_euler_lw->magic = VLASOV_EQN_DEFAULT;
  incompress_euler_lw->eqn = gkyl_wv_can_pb_incompress_euler_new();

  // Create Lua userdata.
  struct wv_eqn_lw **l_incompress_euler_lw = lua_newuserdata(L, sizeof(struct wv_eqn_lw *));
  *l_incompress_euler_lw = incompress_euler_lw; // Point userdata to the equation object.

  // Set metatable.
  luaL_getmetatable(L, VLASOV_WAVE_EQN_METATABLE_NM);
  lua_setmetatable(L, -2);

  return 1;
}

// Equation constructor.
static struct luaL_Reg eqn_incompress_euler_ctor[] = {{"new", eqn_incompress_euler_lw_new}, {0, 0}};

/* *********************** */
/* Hasegawa-Mima Equations */
/* *********************** */

// HasegawaMima.new { }
static int
eqn_hasegawa_mima_lw_new(lua_State *L)
{
  struct wv_eqn_lw *hasegawa_mima_lw = gkyl_malloc(sizeof(*hasegawa_mima_lw));

  hasegawa_mima_lw->magic = VLASOV_EQN_DEFAULT;
  hasegawa_mima_lw->eqn = gkyl_wv_can_pb_hasegawa_mima_new();

  // Create Lua userdata.
  struct wv_eqn_lw **l_hasegawa_mima_lw = lua_newuserdata(L, sizeof(struct wv_eqn_lw *));
  *l_hasegawa_mima_lw = hasegawa_mima_lw; // Point userdata to the equation object.

  // Set metatable.
  luaL_getmetatable(L, VLASOV_WAVE_EQN_METATABLE_NM);
  lua_setmetatable(L, -2);

  return 1;
}

// Equation constructor.
static struct luaL_Reg eqn_hasegawa_mima_ctor[] = {{"new", eqn_hasegawa_mima_lw_new}, {0, 0}};

/* *************************** */
/* Hasegawa-Wakatani Equations */
/* *************************** */

// HasegawaWakatani.new { alpha = 1.0, is_modified = false }
// Set is_modified=true to utilized modified Hasegawa-Wakatani system which
// subtracts off zonal component of adiabatic coupling term.
static int
eqn_hasegawa_wakatani_lw_new(lua_State *L)
{
  struct wv_eqn_lw *hasegawa_wakatani_lw = gkyl_malloc(sizeof(*hasegawa_wakatani_lw));

  double alpha = glua_tbl_get_number(L, "alpha", 1.0);
  bool is_modified = glua_tbl_get_bool(L, "is_modified", false);

  hasegawa_wakatani_lw->magic = VLASOV_EQN_DEFAULT;
  hasegawa_wakatani_lw->eqn = gkyl_wv_can_pb_hasegawa_wakatani_new(alpha, is_modified);

  // Create Lua userdata.
  struct wv_eqn_lw **l_hasegawa_wakatani_lw = lua_newuserdata(L, sizeof(struct wv_eqn_lw *));
  *l_hasegawa_wakatani_lw = hasegawa_wakatani_lw; // Point userdata to the equation object.

  // Set metatable.
  luaL_getmetatable(L, VLASOV_WAVE_EQN_METATABLE_NM);
  lua_setmetatable(L, -2);

  return 1;
}

// Equation constructor.
static struct luaL_Reg eqn_hasegawa_wakatani_ctor[] = {
  {"new", eqn_hasegawa_wakatani_lw_new},
  {0, 0}
};

// Register and load all wave equation objects.
static void
eqn_openlibs(lua_State *L)
{
  luaL_newmetatable(L, VLASOV_WAVE_EQN_METATABLE_NM);

  lua_pushstring(L, "__gc");
  lua_pushcfunction(L, wv_eqn_lw_gc);
  lua_settable(L, -3);

  luaL_register(L, "G0.Vlasov.Eq.Euler", eqn_euler_ctor);
  luaL_register(L, "G0.Vlasov.Eq.IsoEuler", eqn_iso_euler_ctor);
  luaL_register(L, "G0.Vlasov.Eq.SrEuler", eqn_sr_euler_ctor);
  luaL_register(L, "G0.Vlasov.Eq.SrUltraRelEuler", eqn_sr_ultra_rel_euler_ctor);
  luaL_register(L, "G0.Vlasov.Eq.GREuler", eqn_gr_euler_ctor);
  luaL_register(L, "G0.Vlasov.Eq.GRUltraRelEuler", eqn_gr_ultra_rel_euler_ctor);
  luaL_register(L, "G0.Vlasov.Eq.LinearAdvection", eqn_advect_ctor);
  luaL_register(L, "G0.Vlasov.Eq.IncompressEuler", eqn_incompress_euler_ctor);
  luaL_register(L, "G0.Vlasov.Eq.HasegawaMima", eqn_hasegawa_mima_ctor);
  luaL_register(L, "G0.Vlasov.Eq.HasegawaWakatani", eqn_hasegawa_wakatani_ctor);
}

// Emitting-wall boundary condition context, defined with the emission objects below.
static struct gkyl_bc_emission_ctx *emission_get(lua_State *L);
static struct gkyl_bc_emission_ctx *emission_get_retained(lua_State *L);

/* *************** */
/* Species methods */
/* *************** */

// Metatable name for species input struct.
#define VLASOV_SPECIES_METATABLE_NM "GkeyllZero.App.Vlasov.Species"

// Lua userdata object for constructing species input.
// One projection of a kinetic species read from a Lua table in the format of the entries of
// "projections": the background of a held species.
struct vm_lw_projection {
  bool is_set; // Was the table given?
  enum gkyl_projection_id proj_id; // Projection type.
  bool has_init_func, has_density_func, has_V_drift_func, has_temp_func; // Which functions given.
  struct lua_func_ctx init_func_ref, density_func_ref, V_drift_func_ref, temp_func_ref;
  bool correct_all_moms; // Correct all moments in the projection, or only the density?
  double iter_eps; // Error tolerance for moment fixes (density is always exact).
  int max_iter; // Maximum number of iterations for moment fixes.
  bool use_last_converged; // Use the last iteration regardless of convergence?
};

// Read the projection table on top of the stack: its function "init" returns nret_init values,
// "driftVelocityInit" vdim values.
static struct vm_lw_projection
vm_lw_projection_read(lua_State *L, int nret_init, int vdim)
{
  struct vm_lw_projection p = {.is_set = true};
  p.proj_id = glua_tbl_get_integer(L, "projectionID", 0);
  const char *names[4] = {"init", "densityInit", "driftVelocityInit", "temperatureInit"};
  int nrets[4] = {nret_init, 1, vdim, 1};
  bool *has[4] = {&p.has_init_func, &p.has_density_func, &p.has_V_drift_func, &p.has_temp_func};
  struct lua_func_ctx *refs[4] = {
    &p.init_func_ref, &p.density_func_ref, &p.V_drift_func_ref, &p.temp_func_ref
  };
  for (int k = 0; k < 4; ++k) {
    int ref = LUA_NOREF;
    *has[k] = false;
    if (glua_tbl_get_func(L, names[k])) {
      ref = luaL_ref(L, LUA_REGISTRYINDEX);
      *has[k] = true;
    }
    *refs[k] = (struct lua_func_ctx){.func_ref = ref, .ndim = 0, .nret = nrets[k], .L = L};
  }
  p.correct_all_moms = glua_tbl_get_bool(L, "correctAllMoments", true);
  p.iter_eps = glua_tbl_get_number(L, "iterationEpsilon", pow(10.0, -12.0));
  p.max_iter = glua_tbl_get_integer(L, "maxIterations", 100);
  p.use_last_converged = glua_tbl_get_bool(L, "useLastConverged", true);
  return p;
}

struct vlasov_species_lw {
  int magic; // This must be first element in the struct.

  struct gkyl_vlasov_kinetic_species vm_species; // Input struct to construct species.
  // Species identity: the name is the App table key, charge and mass are read
  // from the species table.
  char name[128];
  double charge, mass;
  int vdim; // Velocity space dimensions.

  bool has_cov_tangent_basis_func; // Is there a covariant tangent basis function?
  struct lua_func_ctx
    cov_tangent_basis_func_ref; // Lua registry reference to covariant tangent basis function.

  bool has_triad_basis_func; // Is there a triad basis function?
  struct lua_func_ctx triad_basis_func_ref; // Lua registry reference to triad basis function.

  bool has_triad_basis_gradient_func; // Is there a triad basis gradient function?
  struct lua_func_ctx
    triad_basis_gradient_func_ref; // Lua registry reference to triad basis gradient function.

  bool has_vierbein_func; // Is there a vierbein function?
  struct lua_func_ctx vierbein_func_ref; // Lua registry reference to vierbein function.

  bool has_vierbein_gradient_func; // Is there a vierbein gradient function?
  struct lua_func_ctx
    vierbein_gradient_func_ref; // Lua registry reference to vierbein gradient function.

  bool has_hamiltonian_func; // Is there a Hamiltonian function?
  struct lua_func_ctx hamiltonian_func_ref; // Lua registry reference to Hamiltonian function.

  bool has_metric_func; // Is there an metric tensor function?
  struct lua_func_ctx metric_func_ref; // Lua registry reference to metric tensor function.

  bool has_inverse_metric_func; // Is there an inverse metric tensor function?
  struct lua_func_ctx
    inverse_metric_func_ref; // Lua registry reference to inverse metric tensor function.

  bool has_metric_determinant_func; // Is there a metric determinant function?
  struct lua_func_ctx
    metric_determinant_func_ref; // Lua registry reference to metric determinant function.
  bool has_background_flows_func; // Is there a background flows function (extended Hamiltonian)?
  // Extended Hamiltonian with the flows and the potential of the shift of the spacetime.
  bool use_extended_hamil_def;
  struct lua_func_ctx
    background_flows_func_ref; // Lua registry reference to background flows function.
  bool
    has_effective_potential_func; // Is there an effective potential function (extended Hamiltonian)?
  struct lua_func_ctx
    effective_potential_func_ref; // Lua registry reference to effective potential function.

  int num_init; // Number of projection objects.
  enum gkyl_projection_id proj_id[GKYL_MAX_PROJ]; // Projection type.

  bool has_init_func[GKYL_MAX_PROJ]; // Is there an initialization function?
  struct lua_func_ctx
    init_func_ref[GKYL_MAX_PROJ]; // Lua registry reference to initialization function.

  bool has_density_init_func[GKYL_MAX_PROJ]; // Is there a density initialization function?
  struct lua_func_ctx
    density_init_func_ref[GKYL_MAX_PROJ]; // Lua registry reference to density initialization function.

  bool has_V_drift_init_func[GKYL_MAX_PROJ]; // Is there a drift velocity initialiation function?
  struct lua_func_ctx V_drift_init_func_ref
    [GKYL_MAX_PROJ]; // Lua registry reference to drift velocity initialization function.

  bool has_temp_init_func[GKYL_MAX_PROJ]; // Is there a temperature initialization function?
  struct lua_func_ctx temp_init_func_ref
    [GKYL_MAX_PROJ]; // Lua registry reference to temperature initialization function.

  bool has_mapc2p_vel_func[GKYL_MAX_CDIM]; // Is there a velocity-space mapping?
  struct lua_func_ctx
    mapc2p_vel_func_ref[GKYL_MAX_CDIM]; // Lua registry reference to velocity-space mapping function.

  bool
    correct_all_moms[GKYL_MAX_PROJ]; // Are we correcting all moments in projections, or only density?
  double iter_eps
    [GKYL_MAX_PROJ]; // Error tolerance for moment fixes in projections (density is always exact).
  int max_iter[GKYL_MAX_PROJ]; // Maximum number of iterations for moment fixes in projections.
  bool use_last_converged
    [GKYL_MAX_PROJ]; // Use last iteration value in projections regardless of convergence?
  struct vm_lw_projection background; // Background of a held species (is_set: given).

  enum gkyl_collision_id collision_id; // Collision type.
  double nu_frac; // Rescales collision frequencies (default = 1).
  bool write_coll_diagnostics; // Whether to output diagnostics.

  bool has_self_nu_func; // Is there a self-collision frequency function?
  struct lua_func_ctx
    self_nu_func_ref; // Lua registry reference to self-collision frequency function.

  int num_cross_collisions; // Number of species that we cross-collide with.
  char collide_with[GKYL_MAX_SPECIES][128]; // Names of species that we cross-collide with.
  bool has_cross_nu_func[GKYL_MAX_SPECIES]; // Are there cross-collision frequency functions?
  struct lua_func_ctx cross_nu_func_ref
    [GKYL_MAX_SPECIES]; // Lua registry reference to cross-collision frequency functions.

  // Parameters used to compute the Coulomb Logarithm.
  double den_ref; // Reference density.
  double temp_ref; // Reference temperature.
  double hbar, eps0; // Planck's constant/2 pi, vacuum permittivity.

  bool lte_correct_all_moms; // Are we correcting all moments in collisions, or only density?
  double lte_iter_eps; // Error tolerance for moment fixes in collisions (density is always exact).
  int lte_max_iter; // Maximum number of iterations for moment fixes in collisions.
  bool lte_use_last_converged; // Use last iteration value in collisions regardless of convergence?
  bool output_f_lte; // Should f_lte be written out (for calculating transport coefficients)?

  bool fixed_temp_relax; // Are BGK collisions relaxing to a fixed input temperature?
  bool is_implicit; // Boolean for using implicit BGK collisions (backward Euler in each RK3 stage).

  enum gkyl_source_id source_id; // Source type.

  double source_length; // Length used to scale the source function.
  char source_species[128]; // Name of species to use for the source.

  int num_sources; // Number of projection objects in source.
  enum gkyl_projection_id source_proj_id[GKYL_MAX_PROJ]; // Projection type in source.

  bool source_has_init_func[GKYL_MAX_PROJ]; // Is there an initialization function in source?
  struct lua_func_ctx source_init_func_ref
    [GKYL_MAX_PROJ]; // Lua registry reference to initialization function in source.

  bool source_has_density_init_func
    [GKYL_MAX_PROJ]; // Is there a density initialization function in source?
  struct lua_func_ctx source_density_init_func_ref
    [GKYL_MAX_PROJ]; // Lua registry reference to density initialization function in source.

  bool source_has_V_drift_init_func
    [GKYL_MAX_PROJ]; // Is there a drift velocity initialization function in source?
  struct lua_func_ctx source_V_drift_init_func_ref
    [GKYL_MAX_PROJ]; // Lua registry reference to drift velocity initialization function in source.

  bool source_has_temp_init_func
    [GKYL_MAX_PROJ]; // Is there a temperature initialization function in source?
  struct lua_func_ctx source_temp_init_func_ref
    [GKYL_MAX_PROJ]; // Lua registry reference to temperature initialization function in source.

  bool source_correct_all_moms
    [GKYL_MAX_PROJ]; // Are we correcting all moments in projections, or only density, in source?
  double source_iter_eps
    [GKYL_MAX_PROJ]; // Error tolerance for moment fixes in projections (density is always exact) in source.
  int source_max_iter
    [GKYL_MAX_PROJ]; // Maximum number of iterations for moment fixes in projections in source.
  bool source_use_last_converged
    [GKYL_MAX_PROJ]; // Use last iteration value in projection regardless of convergence in source?

  int num_cross_source; // Number of species that we are sourcing with.
  char source_with[GKYL_MAX_SPECIES][128]; // Names of species that we are using for cross sources.
  double source_with_v_thresh
    [GKYL_MAX_SPECIES]; // Threshold velocity if re-scaling density based on partial moments.
  double source_with_f_thresh
    [GKYL_MAX_SPECIES]; // Threshold f for accumulating partial moments for re-scaling density.
  bool source_with_upper_half
    [GKYL_MAX_SPECIES]; // Are you using the upper-half or lower-half plane for partial moments?
  int source_with_proj
    [GKYL_MAX_SPECIES]; // Which projection function is being used with this adaptive source?
  bool write_source; // Are we writing out the source?
  bool evolve_source; // Are our sources time-dependent?
  bool filter; // Are we filtering the rescaled density source?
  int num_filters; // Are we filtering repeatedly?

  enum gkyl_vlasov_radiation_id radiation_id; // Radiation type.
  double t_cool; // Cooling time in radiation operator rad_force ~ -1/t_cool*drag
  double p0; // (four-) velocity to cool to.

  bool has_source_bgk; // Is there a temperature source?
  bool source_bgk_is_implicit; // Temperature source: backward Euler instead of the explicit update?
  struct lua_func_ctx source_bgk_rate_func_ref; // Lua registry reference to the source rate.
  struct lua_func_ctx source_bgk_temp_func_ref; // Lua registry reference to the source temperature.

  bool has_app_accel_func; // Is there an applied acceleration initialization function?
  struct lua_func_ctx
    app_accel_func_ref; // Lua registry reference to applied acceleration initialization function.
  bool evolve_app_accel; // Is the applied acceleration evolved?
};

static int
vlasov_species_lw_new(lua_State *L)
{
  int vdim = 0;
  struct gkyl_vlasov_kinetic_species vm_species = {};

  vm_species.model_id = glua_tbl_get_integer(L, "modelID", 0);

  double sp_charge = glua_tbl_get_number(L, "charge", 0.0);
  double sp_mass = glua_tbl_get_number(L, "mass", 1.0);

  with_lua_tbl_tbl(L, "cells")
  {
    vdim = glua_objlen(L);

    for (int d = 0; d < vdim; d++) {
      vm_species.cells[d] = glua_tbl_iget_integer(L, d + 1, 0);
    }
  }

  with_lua_tbl_tbl(L, "lower")
  {
    for (int d = 0; d < vdim; d++) {
      vm_species.lower[d] = glua_tbl_iget_number(L, d + 1, 0);
    }
  }

  with_lua_tbl_tbl(L, "upper")
  {
    for (int d = 0; d < vdim; d++) {
      vm_species.upper[d] = glua_tbl_iget_number(L, d + 1, 0);
    }
  }

  bool use_lo = glua_tbl_get_bool(L, "useLo", false);
  vm_species.use_lo = use_lo;

  bool use_vierbein = glua_tbl_get_bool(L, "useVierbein", false);
  vm_species.use_vierbein = use_vierbein;

  bool evolve = glua_tbl_get_bool(L, "evolve", true);
  vm_species.is_static = !evolve;
  vm_species.no_collisionless_terms = glua_tbl_get_bool(L, "noCollisionlessTerms", false);
  bool write_cell_avg = glua_tbl_get_bool(L, "writeCellAvg", false);
  vm_species.write_cell_avg = write_cell_avg;

  vm_species.skip_cell_thresh = glua_tbl_get_number(L, "skipCellThresh", 0.0);

  with_lua_tbl_tbl(L, "diagnostics")
  {
    int num_diag_moments = glua_objlen(L);

    for (int i = 0; i < num_diag_moments; i++) {
      vm_species.diag_moments[i] = glua_tbl_iget_integer(L, i + 1, 0);
    }

    vm_species.num_diag_moments = num_diag_moments;
  }

  with_lua_tbl_tbl(L, "bcx")
  {
    vm_lw_check_bc_sides(L, "bcx");
    with_lua_tbl_tbl(L, "lower")
    {
      vm_species.bcx.lower.type = glua_tbl_get_integer(L, "type", 0);
      with_lua_tbl_key(L, "emission")
      {
        vm_species.bcx.lower.aux_ctx = emission_get_retained(L);
      }
    }

    with_lua_tbl_tbl(L, "upper")
    {
      vm_species.bcx.upper.type = glua_tbl_get_integer(L, "type", 0);
      with_lua_tbl_key(L, "emission")
      {
        vm_species.bcx.upper.aux_ctx = emission_get_retained(L);
      }
    }
  }

  with_lua_tbl_tbl(L, "bcy")
  {
    vm_lw_check_bc_sides(L, "bcy");
    with_lua_tbl_tbl(L, "lower")
    {
      vm_species.bcy.lower.type = glua_tbl_get_integer(L, "type", 0);
      with_lua_tbl_key(L, "emission")
      {
        vm_species.bcy.lower.aux_ctx = emission_get_retained(L);
      }
    }

    with_lua_tbl_tbl(L, "upper")
    {
      vm_species.bcy.upper.type = glua_tbl_get_integer(L, "type", 0);
      with_lua_tbl_key(L, "emission")
      {
        vm_species.bcy.upper.aux_ctx = emission_get_retained(L);
      }
    }
  }

  with_lua_tbl_tbl(L, "bcz")
  {
    vm_lw_check_bc_sides(L, "bcz");
    with_lua_tbl_tbl(L, "lower")
    {
      vm_species.bcz.lower.type = glua_tbl_get_integer(L, "type", 0);
      with_lua_tbl_key(L, "emission")
      {
        vm_species.bcz.lower.aux_ctx = emission_get_retained(L);
      }
    }

    with_lua_tbl_tbl(L, "upper")
    {
      vm_species.bcz.upper.type = glua_tbl_get_integer(L, "type", 0);
      with_lua_tbl_key(L, "emission")
      {
        vm_species.bcz.upper.aux_ctx = emission_get_retained(L);
      }
    }
  }

  bool has_mapc2p_vel_func[GKYL_MAX_CDIM];
  int mapc2p_vel_func_ref[GKYL_MAX_CDIM];
  for (int d = 0; d < vdim; d++) {
    has_mapc2p_vel_func[d] = false;
    mapc2p_vel_func_ref[d] = LUA_NOREF;
  }
  with_lua_tbl_tbl(L, "mapc2pVel")
  {
    for (int d = 0; d < vdim; d++) {
      if (glua_tbl_iget_tbl(L, d + 1)) {
        if (glua_tbl_get_func(L, "vmap")) {
          has_mapc2p_vel_func[d] = true;
          mapc2p_vel_func_ref[d] = luaL_ref(L, LUA_REGISTRYINDEX);
        }
      }
      lua_pop(L, 1);
    }
  }

  bool has_cov_tangent_basis_func = false;
  int cov_tangent_basis_func_ref = LUA_NOREF;

  bool has_triad_basis_func = false;
  int triad_basis_func_ref = LUA_NOREF;

  bool has_triad_basis_gradient_func = false;
  int triad_basis_gradient_func_ref = LUA_NOREF;

  bool has_vierbein_func = false;
  int vierbein_func_ref = LUA_NOREF;

  bool has_vierbein_gradient_func = false;
  int vierbein_gradient_func_ref = LUA_NOREF;

  bool has_hamiltonian_func = false;
  int hamiltonian_func_ref = LUA_NOREF;

  bool has_metric_func = false;
  int metric_func_ref = LUA_NOREF;

  bool has_inverse_metric_func = false;
  int inverse_metric_func_ref = LUA_NOREF;

  bool has_metric_determinant_func = false;
  int metric_determinant_func_ref = LUA_NOREF;
  bool has_background_flows_func = false;
  bool use_extended_hamil_def = glua_tbl_get_bool(L, "useExtendedHamilDef", false);
  int background_flows_func_ref = LUA_NOREF;
  bool has_effective_potential_func = false;
  int effective_potential_func_ref = LUA_NOREF;

  if (glua_tbl_get_func(L, "covTangentBasis")) {
    cov_tangent_basis_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_cov_tangent_basis_func = true;
  }

  if (glua_tbl_get_func(L, "triadBasis")) {
    triad_basis_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_triad_basis_func = true;
  }

  if (glua_tbl_get_func(L, "triadBasisGradient")) {
    triad_basis_gradient_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_triad_basis_gradient_func = true;
  }

  if (glua_tbl_get_func(L, "vierbein")) {
    vierbein_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_vierbein_func = true;
  }

  if (glua_tbl_get_func(L, "vierbeinGradient")) {
    vierbein_gradient_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_vierbein_gradient_func = true;
  }

  if (glua_tbl_get_func(L, "hamiltonian")) {
    hamiltonian_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_hamiltonian_func = true;
  }

  if (glua_tbl_get_func(L, "metric")) {
    metric_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_metric_func = true;
  }

  if (glua_tbl_get_func(L, "inverseMetric")) {
    inverse_metric_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_inverse_metric_func = true;
  }

  if (glua_tbl_get_func(L, "metricDeterminant")) {
    metric_determinant_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_metric_determinant_func = true;
  }

  // Extended Hamiltonian: background flows and effective potential (used together).
  if (glua_tbl_get_func(L, "backgroundFlows")) {
    background_flows_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_background_flows_func = true;
  }

  if (glua_tbl_get_func(L, "effectivePotential")) {
    effective_potential_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_effective_potential_func = true;
  }

  enum gkyl_projection_id proj_id[GKYL_MAX_PROJ];

  bool has_init_func[GKYL_MAX_PROJ];
  int init_func_ref[GKYL_MAX_PROJ];

  bool has_density_init_func[GKYL_MAX_PROJ];
  int density_init_func_ref[GKYL_MAX_PROJ];

  bool has_V_drift_init_func[GKYL_MAX_PROJ];
  int V_drift_init_func_ref[GKYL_MAX_PROJ];

  bool has_temp_init_func[GKYL_MAX_PROJ];
  int temp_init_func_ref[GKYL_MAX_PROJ];

  bool correct_all_moms[GKYL_MAX_PROJ];
  double iter_eps[GKYL_MAX_PROJ];
  int max_iter[GKYL_MAX_PROJ];
  bool use_last_converged[GKYL_MAX_PROJ];

  int num_init = glua_tbl_get_integer(L, "numInit", 0);

  // Background of a held species: one projection in the format of those of "projections".
  struct vm_lw_projection background = {.is_set = false};
  with_lua_tbl_tbl(L, "background")
  {
    background = vm_lw_projection_read(L, 1, vdim);
  }

  with_lua_tbl_tbl(L, "projections")
  {
    for (int i = 0; i < num_init; i++) {
      if (glua_tbl_iget_tbl(L, i + 1)) {
        proj_id[i] = glua_tbl_get_integer(L, "projectionID", 0);

        init_func_ref[i] = LUA_NOREF;
        has_init_func[i] = false;
        if (glua_tbl_get_func(L, "init")) {
          init_func_ref[i] = luaL_ref(L, LUA_REGISTRYINDEX);
          has_init_func[i] = true;
        }

        density_init_func_ref[i] = LUA_NOREF;
        has_density_init_func[i] = false;
        if (glua_tbl_get_func(L, "densityInit")) {
          density_init_func_ref[i] = luaL_ref(L, LUA_REGISTRYINDEX);
          has_density_init_func[i] = true;
        }

        V_drift_init_func_ref[i] = LUA_NOREF;
        has_V_drift_init_func[i] = false;
        if (glua_tbl_get_func(L, "driftVelocityInit")) {
          V_drift_init_func_ref[i] = luaL_ref(L, LUA_REGISTRYINDEX);
          has_V_drift_init_func[i] = true;
        }

        temp_init_func_ref[i] = LUA_NOREF;
        has_temp_init_func[i] = false;
        if (glua_tbl_get_func(L, "temperatureInit")) {
          temp_init_func_ref[i] = luaL_ref(L, LUA_REGISTRYINDEX);
          has_temp_init_func[i] = true;
        }

        correct_all_moms[i] = glua_tbl_get_bool(L, "correctAllMoments", true);
        iter_eps[i] = glua_tbl_get_number(L, "iterationEpsilon", pow(10.0, -12.0));
        max_iter[i] = glua_tbl_get_integer(L, "maxIterations", 100);
        use_last_converged[i] = glua_tbl_get_bool(L, "useLastConverged", true);

        lua_pop(L, 1);
      }
    }
  }

  bool lte_correct_all_moms = false;
  double lte_iter_eps = pow(10.0, -12.0);
  int lte_max_iter = 100;
  bool lte_use_last_converged = true;
  bool output_f_lte = false;
  with_lua_tbl_tbl(L, "correct")
  {
    lte_correct_all_moms = glua_tbl_get_bool(L, "correctAllMoments", true);
    lte_iter_eps = glua_tbl_get_number(L, "iterationEpsilon", pow(10.0, -12.0));
    lte_max_iter = glua_tbl_get_integer(L, "maxIterations", 100);
    lte_use_last_converged = glua_tbl_get_bool(L, "useLastConverged", true);
    output_f_lte = glua_tbl_get_bool(L, "outputfLTE", false);
  }

  enum gkyl_collision_id collision_id = GKYL_NO_COLLISIONS;
  double nu_frac = 1.0;
  bool write_coll_diagnostics = false;

  bool has_self_nu_func = false;
  int self_nu_func_ref = LUA_NOREF;

  int num_cross_collisions = 0;
  char collide_with[GKYL_MAX_SPECIES][128];
  bool has_cross_nu_func[GKYL_MAX_SPECIES];
  int cross_nu_func_ref[GKYL_MAX_SPECIES];

  double den_ref = 0.0;
  double temp_ref = 0.0;
  double hbar = 0.0, eps0 = 0.0;
  bool fixed_temp_relax = false;
  bool is_implicit = false;
  with_lua_tbl_tbl(L, "collisions")
  {
    collision_id = glua_tbl_get_integer(L, "collisionID", 0);
    nu_frac = glua_tbl_get_number(L, "nuFrac", 1.0);
    write_coll_diagnostics = glua_tbl_get_bool(L, "writeDiagnostics", false);

    if (glua_tbl_get_func(L, "selfNu")) {
      self_nu_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
      has_self_nu_func = true;
    }

    num_cross_collisions = glua_tbl_get_integer(L, "numCrossCollisions", 0);
    with_lua_tbl_tbl(L, "collideWith")
    {
      for (int i = 0; i < num_cross_collisions; i++) {
        const char *collide_with_char = glua_tbl_iget_string(L, i + 1, "");
        strcpy(collide_with[i], collide_with_char);
        // Initialize cross nu function pointers.
        // These are only used if user specifies functional form of cross
        // collision frequency.
        has_cross_nu_func[i] = false;
        cross_nu_func_ref[i] = LUA_NOREF;
      }
    }
    // Set user-defined cross collision frequency if specified.
    with_lua_tbl_tbl(L, "collideWithCrossNu")
    {
      for (int i = 0; i < num_cross_collisions; i++) {
        if (glua_tbl_iget_tbl(L, i + 1)) {
          if (glua_tbl_get_func(L, "crossNu")) {
            cross_nu_func_ref[i] = luaL_ref(L, LUA_REGISTRYINDEX);
            has_cross_nu_func[i] = true;
          }
        }
        lua_pop(L, 1);
      }
    }
    // Parameters used to compute Coulomb logarithm.
    den_ref = glua_tbl_get_number(L, "n0", 1.0);
    temp_ref = glua_tbl_get_number(L, "T0", 1.0);
    hbar = glua_tbl_get_number(L, "hbar", 1.0);
    eps0 = glua_tbl_get_number(L, "epsilon0", 1.0);
    // BGK collisions specific inputs
    fixed_temp_relax = glua_tbl_get_bool(L, "fixedTempRelax", false);
    is_implicit = glua_tbl_get_bool(L, "useImplicitCollisionScheme", false);
  }

  enum gkyl_source_id source_id = GKYL_NO_SOURCE;

  double source_length = 1.0;
  char source_species[128] = {'\0'};

  int num_cross_source = 0;
  char source_with[GKYL_MAX_SPECIES][128];
  double source_with_v_thresh[GKYL_MAX_SPECIES];
  double source_with_f_thresh[GKYL_MAX_SPECIES];
  bool source_with_upper_half[GKYL_MAX_SPECIES];
  int source_with_proj[GKYL_MAX_SPECIES];
  bool write_source = false;
  bool evolve_source = false;
  bool filter = false;
  int num_filters = 0;

  int num_sources = 0;
  enum gkyl_projection_id source_proj_id[GKYL_MAX_PROJ];

  bool source_has_init_func[GKYL_MAX_PROJ];
  int source_init_func_ref[GKYL_MAX_PROJ];

  bool source_has_density_init_func[GKYL_MAX_PROJ];
  int source_density_init_func_ref[GKYL_MAX_PROJ];

  bool source_has_V_drift_init_func[GKYL_MAX_PROJ];
  int source_V_drift_init_func_ref[GKYL_MAX_PROJ];

  bool source_has_temp_init_func[GKYL_MAX_PROJ];
  int source_temp_init_func_ref[GKYL_MAX_PROJ];

  bool source_correct_all_moms[GKYL_MAX_PROJ];
  double source_iter_eps[GKYL_MAX_PROJ];
  int source_max_iter[GKYL_MAX_PROJ];
  bool source_use_last_converged[GKYL_MAX_PROJ];

  with_lua_tbl_tbl(L, "source")
  {
    source_id = glua_tbl_get_integer(L, "sourceID", 0);

    source_length = glua_tbl_get_number(L, "sourceLength", 1.0);
    const char *source_species_char = glua_tbl_get_string(L, "sourceSpecies", "");
    strcpy(source_species, source_species_char);

    num_cross_source = glua_tbl_get_integer(L, "numCrossSources", 0);
    with_lua_tbl_tbl(L, "sourceWith")
    {
      for (int i = 0; i < num_cross_source; i++) {
        const char *source_with_char = glua_tbl_iget_string(L, i + 1, "");
        strcpy(source_with[i], source_with_char);
      }
    }
    with_lua_tbl_tbl(L, "sourceWithVThresh")
    {
      for (int i = 0; i < num_cross_source; i++) {
        source_with_v_thresh[i] = glua_tbl_iget_number(L, i + 1, 0.0);
      }
    }
    with_lua_tbl_tbl(L, "sourceWithFThresh")
    {
      for (int i = 0; i < num_cross_source; i++) {
        source_with_f_thresh[i] = glua_tbl_iget_number(L, i + 1, 0.0);
      }
    }
    with_lua_tbl_tbl(L, "sourceWithUpperHalf")
    {
      for (int i = 0; i < num_cross_source; i++) {
        source_with_upper_half[i] = glua_tbl_iget_bool(L, i + 1, false);
      }
    }
    with_lua_tbl_tbl(L, "sourceWithProj")
    {
      for (int i = 0; i < num_cross_source; i++) {
        // Indices are off by 1 between Lua and C.
        source_with_proj[i] = glua_tbl_iget_integer(L, i + 1, 0) - 1;
      }
    }
    write_source = glua_tbl_get_bool(L, "writeSource", false);
    evolve_source = glua_tbl_get_bool(L, "evolveSource", false);
    filter = glua_tbl_get_bool(L, "filter", false);
    num_filters = glua_tbl_get_integer(L, "numFilters", 0);

    num_sources = glua_tbl_get_integer(L, "numSources", 0);

    with_lua_tbl_tbl(L, "projections")
    {
      for (int i = 0; i < num_sources; i++) {
        if (glua_tbl_iget_tbl(L, i + 1)) {
          source_proj_id[i] = glua_tbl_get_integer(L, "projectionID", 0);

          source_init_func_ref[i] = LUA_NOREF;
          source_has_init_func[i] = false;
          if (glua_tbl_get_func(L, "init")) {
            source_init_func_ref[i] = luaL_ref(L, LUA_REGISTRYINDEX);
            source_has_init_func[i] = true;
          }

          source_density_init_func_ref[i] = LUA_NOREF;
          source_has_density_init_func[i] = false;
          if (glua_tbl_get_func(L, "densityInit")) {
            source_density_init_func_ref[i] = luaL_ref(L, LUA_REGISTRYINDEX);
            source_has_density_init_func[i] = true;
          }

          source_V_drift_init_func_ref[i] = LUA_NOREF;
          source_has_V_drift_init_func[i] = false;
          if (glua_tbl_get_func(L, "driftVelocityInit")) {
            source_V_drift_init_func_ref[i] = luaL_ref(L, LUA_REGISTRYINDEX);
            source_has_V_drift_init_func[i] = true;
          }

          source_temp_init_func_ref[i] = LUA_NOREF;
          source_has_temp_init_func[i] = false;
          if (glua_tbl_get_func(L, "temperatureInit")) {
            source_temp_init_func_ref[i] = luaL_ref(L, LUA_REGISTRYINDEX);
            source_has_temp_init_func[i] = true;
          }

          // Sources default to the uncorrected LTE projection: the moment
          // correction requires a target density that is positive throughout
          // every cell, which localized or ramped sources rarely satisfy.
          source_correct_all_moms[i] = glua_tbl_get_bool(L, "correctAllMoments", false);
          source_iter_eps[i] = glua_tbl_get_number(L, "iterationEpsilon", pow(10.0, -12.0));
          source_max_iter[i] = glua_tbl_get_integer(L, "maxIterations", 100);
          source_use_last_converged[i] = glua_tbl_get_bool(L, "useLastConverged", true);

          lua_pop(L, 1);
        }
      }
    }
  }

  enum gkyl_vlasov_radiation_id radiation_id = GKYL_VM_NO_RADIATION;
  double t_cool = 0.0;
  double p0 = 0.0;
  with_lua_tbl_tbl(L, "radiation")
  {
    radiation_id = glua_tbl_get_integer(L, "radiationID", 0);
    t_cool =
      glua_tbl_get_number(L, "coolingTime", 1.0); // Default to 1.0 so 1/t_cool is not singular.
    p0 = glua_tbl_get_number(L, "p0", 0.0);
  }

  bool has_source_bgk = false, source_bgk_is_implicit = false;
  int source_bgk_rate_func_ref = LUA_NOREF, source_bgk_temp_func_ref = LUA_NOREF;
  with_lua_tbl_tbl(L, "sourceBGK")
  {
    has_source_bgk = true;
    source_bgk_is_implicit = glua_tbl_get_bool(L, "useImplicitScheme", false);
    if (glua_tbl_get_func(L, "rateProfile")) {
      source_bgk_rate_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    }
    if (glua_tbl_get_func(L, "tempShape")) {
      source_bgk_temp_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    }
  }

  bool has_app_accel_func = false;
  int app_accel_func_ref = LUA_NOREF;
  bool evolve_app_accel = false;
  if (glua_tbl_get_func(L, "appliedAccel")) {
    app_accel_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_app_accel_func = true;

    evolve_app_accel = glua_tbl_get_bool(L, "evolveAppliedAccel", false);
  }

  struct vlasov_species_lw *vms_lw = lua_newuserdata(L, sizeof(*vms_lw));
  vms_lw->magic = VLASOV_SPECIES_DEFAULT;
  vms_lw->name[0] = '\0'; // set from the App-table key when the species is collected
  vms_lw->vdim = vdim;
  vms_lw->vm_species = vm_species;
  vms_lw->charge = sp_charge;
  vms_lw->mass = sp_mass;

  for (int i = 0; i < vdim; i++) {
    vms_lw->has_mapc2p_vel_func[i] = has_mapc2p_vel_func[i];
    vms_lw->mapc2p_vel_func_ref[i] = (struct lua_func_ctx){
      .func_ref = mapc2p_vel_func_ref[i],
      .ndim = 0, // This will be set later.
      .nret = 1,
      .L = L,
    };
  }

  vms_lw->has_cov_tangent_basis_func = has_cov_tangent_basis_func;
  vms_lw->cov_tangent_basis_func_ref = (struct lua_func_ctx){
    .func_ref = cov_tangent_basis_func_ref,
    .ndim = 0, // This will be set later.
    .nret = vdim * vdim,
    .L = L,
  };

  vms_lw->has_triad_basis_func = has_triad_basis_func;
  vms_lw->triad_basis_func_ref = (struct lua_func_ctx){
    .func_ref = triad_basis_func_ref,
    .ndim = 0, // This will be set later.
    .nret = vdim * vdim,
    .L = L,
  };

  vms_lw->has_triad_basis_gradient_func = has_triad_basis_gradient_func;
  vms_lw->triad_basis_gradient_func_ref = (struct lua_func_ctx){
    .func_ref = triad_basis_gradient_func_ref,
    .ndim = 0, // This will be set later.
    .nret = vdim * vdim * vdim,
    .L = L,
  };

  vms_lw->has_vierbein_func = has_vierbein_func;
  vms_lw->vierbein_func_ref = (struct lua_func_ctx){
    .func_ref = vierbein_func_ref,
    .ndim = 0, // This will be set later.
    .nret = vdim * vdim,
    .L = L,
  };

  vms_lw->has_vierbein_gradient_func = has_vierbein_gradient_func;
  vms_lw->vierbein_gradient_func_ref = (struct lua_func_ctx){
    .func_ref = vierbein_gradient_func_ref,
    .ndim = 0, // This will be set later.
    .nret = vdim * vdim * vdim,
    .L = L,
  };

  vms_lw->has_hamiltonian_func = has_hamiltonian_func;
  vms_lw->hamiltonian_func_ref = (struct lua_func_ctx){
    .func_ref = hamiltonian_func_ref,
    .ndim = 0, // This will be set later.
    .nret = 1,
    .L = L,
  };

  vms_lw->has_metric_func = has_metric_func;
  vms_lw->metric_func_ref = (struct lua_func_ctx){
    .func_ref = metric_func_ref,
    .ndim = 0, // This will be set later.
    .nret = (vdim * (vdim + 1)) / 2,
    .L = L,
  };

  vms_lw->has_inverse_metric_func = has_inverse_metric_func;
  vms_lw->inverse_metric_func_ref = (struct lua_func_ctx){
    .func_ref = inverse_metric_func_ref,
    .ndim = 0, // This will be set later.
    .nret = (vdim * (vdim + 1)) / 2,
    .L = L,
  };

  vms_lw->has_metric_determinant_func = has_metric_determinant_func;
  vms_lw->metric_determinant_func_ref = (struct lua_func_ctx){
    .func_ref = metric_determinant_func_ref,
    .ndim = 0, // This will be set later.
    .nret = 1,
    .L = L,
  };

  vms_lw->has_background_flows_func = has_background_flows_func;
  vms_lw->use_extended_hamil_def = use_extended_hamil_def;
  vms_lw->background_flows_func_ref = (struct lua_func_ctx){
    .func_ref = background_flows_func_ref,
    .ndim = 0, // This will be set later.
    .nret = vdim,
    .L = L,
  };

  vms_lw->has_effective_potential_func = has_effective_potential_func;
  vms_lw->effective_potential_func_ref = (struct lua_func_ctx){
    .func_ref = effective_potential_func_ref,
    .ndim = 0, // This will be set later.
    .nret = 1,
    .L = L,
  };

  vms_lw->num_init = num_init;
  vms_lw->background = background;
  for (int i = 0; i < num_init; i++) {
    vms_lw->proj_id[i] = proj_id[i];

    vms_lw->has_init_func[i] = has_init_func[i];
    vms_lw->init_func_ref[i] = (struct lua_func_ctx){
      .func_ref = init_func_ref[i],
      .ndim = 0, // This will be set later.
      .nret = 1,
      .L = L,
    };

    vms_lw->has_density_init_func[i] = has_density_init_func[i];
    vms_lw->density_init_func_ref[i] = (struct lua_func_ctx){
      .func_ref = density_init_func_ref[i],
      .ndim = 0, // This will be set later.
      .nret = 1,
      .L = L,
    };

    vms_lw->has_V_drift_init_func[i] = has_V_drift_init_func[i];
    vms_lw->V_drift_init_func_ref[i] = (struct lua_func_ctx){
      .func_ref = V_drift_init_func_ref[i],
      .ndim = 0, // This will be set later.
      .nret = vdim,
      .L = L,
    };

    vms_lw->has_temp_init_func[i] = has_temp_init_func[i];
    vms_lw->temp_init_func_ref[i] = (struct lua_func_ctx){
      .func_ref = temp_init_func_ref[i],
      .ndim = 0, // This will be set later.
      .nret = 1,
      .L = L,
    };

    vms_lw->correct_all_moms[i] = correct_all_moms[i];
    vms_lw->iter_eps[i] = iter_eps[i];
    vms_lw->max_iter[i] = max_iter[i];
    vms_lw->use_last_converged[i] = use_last_converged[i];
  }

  vms_lw->source_id = source_id;
  vms_lw->num_sources = num_sources;

  strcpy(vms_lw->source_species, source_species);
  vms_lw->source_length = source_length;

  vms_lw->num_cross_source = num_cross_source;
  for (int i = 0; i < num_cross_source; i++) {
    strcpy(vms_lw->source_with[i], source_with[i]);
    vms_lw->source_with_v_thresh[i] = source_with_v_thresh[i];
    vms_lw->source_with_f_thresh[i] = source_with_f_thresh[i];
    vms_lw->source_with_upper_half[i] = source_with_upper_half[i];
    vms_lw->source_with_proj[i] = source_with_proj[i];
  }
  vms_lw->write_source = write_source;
  vms_lw->evolve_source = evolve_source;
  vms_lw->filter = filter;
  vms_lw->num_filters = num_filters;

  for (int i = 0; i < num_sources; i++) {
    vms_lw->source_proj_id[i] = source_proj_id[i];

    vms_lw->source_has_init_func[i] = source_has_init_func[i];
    vms_lw->source_init_func_ref[i] = (struct lua_func_ctx){
      .func_ref = source_init_func_ref[i],
      .ndim = 0, // This will be set later.
      .nret = 1,
      .L = L,
    };

    vms_lw->source_has_density_init_func[i] = source_has_density_init_func[i];
    vms_lw->source_density_init_func_ref[i] = (struct lua_func_ctx){
      .func_ref = source_density_init_func_ref[i],
      .ndim = 0, // This will be set later.
      .nret = 1,
      .L = L,
    };

    vms_lw->source_has_V_drift_init_func[i] = source_has_V_drift_init_func[i];
    vms_lw->source_V_drift_init_func_ref[i] = (struct lua_func_ctx){
      .func_ref = source_V_drift_init_func_ref[i],
      .ndim = 0, // This will be set later.
      .nret = vdim,
      .L = L,
    };

    vms_lw->source_has_temp_init_func[i] = source_has_temp_init_func[i];
    vms_lw->source_temp_init_func_ref[i] = (struct lua_func_ctx){
      .func_ref = source_temp_init_func_ref[i],
      .ndim = 0, // This will be set later.
      .nret = 1,
      .L = L,
    };

    vms_lw->source_correct_all_moms[i] = source_correct_all_moms[i];
    vms_lw->source_iter_eps[i] = source_iter_eps[i];
    vms_lw->source_max_iter[i] = source_max_iter[i];
    vms_lw->source_use_last_converged[i] = source_use_last_converged[i];
  }

  vms_lw->collision_id = collision_id;
  vms_lw->nu_frac = nu_frac;
  vms_lw->write_coll_diagnostics = write_coll_diagnostics;

  vms_lw->has_self_nu_func = has_self_nu_func;
  vms_lw->self_nu_func_ref =
    (struct lua_func_ctx){.func_ref = self_nu_func_ref, .ndim = 0, .nret = 1, .L = L};

  vms_lw->num_cross_collisions = num_cross_collisions;
  for (int i = 0; i < num_cross_collisions; i++) {
    strcpy(vms_lw->collide_with[i], collide_with[i]);
    vms_lw->has_cross_nu_func[i] = has_cross_nu_func[i];
    vms_lw->cross_nu_func_ref[i] = (struct lua_func_ctx){
      .func_ref = cross_nu_func_ref[i],
      .ndim = 0, // This will be set later.
      .nret = 1,
      .L = L,
    };
  }
  vms_lw->den_ref = den_ref;
  vms_lw->temp_ref = temp_ref;
  vms_lw->hbar = hbar;
  vms_lw->eps0 = eps0;
  vms_lw->fixed_temp_relax = fixed_temp_relax;
  vms_lw->is_implicit = is_implicit;

  vms_lw->lte_correct_all_moms = lte_correct_all_moms;
  vms_lw->lte_iter_eps = lte_iter_eps;
  vms_lw->lte_max_iter = lte_max_iter;
  vms_lw->lte_use_last_converged = lte_use_last_converged;
  vms_lw->output_f_lte = output_f_lte;

  vms_lw->radiation_id = radiation_id;
  vms_lw->t_cool = t_cool;
  vms_lw->p0 = p0;

  vms_lw->has_source_bgk = has_source_bgk;
  vms_lw->source_bgk_is_implicit = source_bgk_is_implicit;
  vms_lw->source_bgk_rate_func_ref = (struct lua_func_ctx){
    .func_ref = source_bgk_rate_func_ref,
    .ndim = 0, // This will be set later.
    .nret = 1,
    .L = L,
  };
  vms_lw->source_bgk_temp_func_ref = (struct lua_func_ctx){
    .func_ref = source_bgk_temp_func_ref,
    .ndim = 0, // This will be set later.
    .nret = 1,
    .L = L,
  };

  vms_lw->has_app_accel_func = has_app_accel_func;
  vms_lw->app_accel_func_ref = (struct lua_func_ctx){
    .func_ref = app_accel_func_ref,
    .ndim = 0, // This will be set later.
    .nret = 3,
    .L = L,
  };
  vms_lw->evolve_app_accel = evolve_app_accel;

  // Set metatable.
  luaL_getmetatable(L, VLASOV_SPECIES_METATABLE_NM);
  lua_setmetatable(L, -2);

  // Anchor the constructor's input table as this userdata's environment: any
  // Lua-wrapped objects it contains then live exactly as long as this object.
  // Composes with the App-level anchor, so inputs-of-inputs stay reachable for
  // the app's lifetime.
  if (lua_istable(L, 1)) {
    lua_pushvalue(L, 1);
    lua_setfenv(L, -2);
  }

  return 1;
}

// Species constructor.
static struct luaL_Reg vm_species_ctor[] = {{"new", vlasov_species_lw_new}, {0, 0}};

/* **************** */
/* Geometry methods */
/* **************** */

// Metatable name for geometry input struct.
#define VLASOV_GEOM_METATABLE_NM "GkeyllZero.App.Vlasov.Geom"

// Lua userdata object for constructing the preset triad geometries.
struct vlasov_geom_lw {
  int magic; // This must be first element in the struct.
  struct gkyl_vlasov_geom vlasov_geom; // Input struct to construct geometry.
};

// Geom.new { massBH = 1, spinBH = 0, usePresetGeom = false, triadPresetGeomType = 0 }: the preset
// triad geometries of the kinetic species and of the GR field.
static int
vlasov_geom_lw_new(lua_State *L)
{
  if (glua_tbl_has_key(L, "spacetime") || glua_tbl_has_key(L, "blackHoleParameters")) {
    return luaL_error(
      L, "Geom: the spacetime is the \"spacetime\" of the app (Vlasov.Spacetime.new { metric = "
         "Vlasov.Spacetime.BlackHole.new { ... } })!"
    );
  }
  if (glua_tbl_has_key(L, "chart")) {
    return luaL_error(
      L, "Geom: the chart is in the \"geometry\" of the app (Vlasov.Geometry.new { chart = ... })!"
    );
  }

  struct gkyl_vlasov_geom vm_geom = {};

  vm_geom.mass_bh = glua_tbl_get_number(L, "massBH", 1.0);
  vm_geom.spin_bh = glua_tbl_get_number(L, "spinBH", 0.0);

  vm_geom.triad_preset_geom_type = glua_tbl_get_integer(L, "triadPresetGeomType", 0);

  bool use_preset_geom = glua_tbl_get_bool(L, "usePresetGeom", false);
  vm_geom.use_preset_geom = use_preset_geom;

  struct vlasov_geom_lw *geom_lw = lua_newuserdata(L, sizeof(*geom_lw));
  geom_lw->magic = VLASOV_GEOM_DEFAULT;
  geom_lw->vlasov_geom = vm_geom;

  // Set metatable.
  luaL_getmetatable(L, VLASOV_GEOM_METATABLE_NM);
  lua_setmetatable(L, -2);

  // Anchor the constructor's input table as this userdata's environment: any
  // Lua-wrapped objects it contains then live exactly as long as this object.
  // Composes with the App-level anchor, so inputs-of-inputs stay reachable for
  // the app's lifetime.
  if (lua_istable(L, 1)) {
    lua_pushvalue(L, 1);
    lua_setfenv(L, -2);
  }

  return 1;
}

// Preset geometry constructor.
static struct luaL_Reg vm_geom_ctor[] = {{"new", vlasov_geom_lw_new}, {0, 0}};

// Metatable name for the geometry input of the app.
#define VLASOV_GEOMETRY_METATABLE_NM "GkeyllZero.App.Vlasov.Geometry"

// Lua userdata object for constructing the geometry input of the app.
struct vlasov_geometry_lw {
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
// "cylindrical", "polar", "spherical" or "spheroidal".
static enum gkyl_chart_kind
vlasov_geometry_lw_chart(lua_State *L)
{
  const char *name = glua_tbl_get_string(L, "chart", "cartesian");
  const char *names[5] = {"cartesian", "cylindrical", "spherical", "polar", "spheroidal"};
  enum gkyl_chart_kind kinds[5] = {
    GKYL_CHART_CART, GKYL_CHART_CYL, GKYL_CHART_SPH, GKYL_CHART_POLAR, GKYL_CHART_SPHEROIDAL
  };
  for (int k = 0; k < 5; ++k) {
    if (strcmp(name, names[k]) == 0) {
      return kinds[k];
    }
  }
  luaL_error(
    L, "Geometry: unknown chart \"%s\" (cartesian, cylindrical, polar, spherical or spheroidal).",
    name
  );
  return GKYL_CHART_CART;
}

// Names of the coordinates of a chart, in its order.
static void
vlasov_geometry_lw_coord_names(enum gkyl_chart_kind chart, const char *names[3])
{
  const char *by_chart[5][3] = {
    [GKYL_CHART_CART] = {"x", "y", "z"},
    [GKYL_CHART_CYL] = {"r", "z", "phi"},
    [GKYL_CHART_SPH] = {"r", "theta", "phi"},
    [GKYL_CHART_POLAR] = {"r", "phi", "z"},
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
vlasov_geometry_lw_coordinates(lua_State *L, struct vlasov_geometry_lw *geometry)
{
  const char *names[3];
  vlasov_geometry_lw_coord_names(geometry->chart, names);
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

// Geometry.new {
//   chart = "cylindrical",
//   mapc2p = function (t, xc) ... end,
//   mapc2pPos = { { pmap = function (t, xc) ... end }, ... },
//   topology = { { lower = G0.Topology.Axis, upper = G0.Topology.Physical }, ... },
// }
// where chart (absent for Cartesian) is the chart whose coordinates the grid has ("cylindrical",
// "polar", "spherical" or "spheroidal", the last with its parameter spheroidalParameter),
// coordinates and held (optional, vlasov_geometry_lw_coordinates), mapc2p
// (optional) maps the computational coordinates to the coordinates of the chart, mapc2pPos (optional) holds a per-direction mapping "pmap" of the (scalar) computational
// coordinate of each direction that has one, and topology gives the kind of the lower and of the
// upper edge of every grid direction (G0.Topology.Physical, Periodic, Wedge, Axis or Origin).
static int
vlasov_geometry_lw_new(lua_State *L)
{
  struct vlasov_geometry_lw geometry = {.magic = VLASOV_GEOMETRY_DEFAULT};
  geometry.chart = vlasov_geometry_lw_chart(L);
  geometry.spheroidal_parameter = glua_tbl_get_number(L, "spheroidalParameter", 0.0);
  vlasov_geometry_lw_coordinates(L, &geometry);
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

  struct vlasov_geometry_lw *geometry_lw = lua_newuserdata(L, sizeof(*geometry_lw));
  *geometry_lw = geometry;

  // Set metatable.
  luaL_getmetatable(L, VLASOV_GEOMETRY_METATABLE_NM);
  lua_setmetatable(L, -2);

  // Anchor the constructor's input table (see vlasov_geom_lw_new).
  if (lua_istable(L, 1)) {
    lua_pushvalue(L, 1);
    lua_setfenv(L, -2);
  }

  return 1;
}

// Geometry constructor.
static struct luaL_Reg vm_geometry_ctor[] = {{"new", vlasov_geometry_lw_new}, {0, 0}};

/* ****************** */
/* Spacetime methods  */
/* ****************** */

// Metatable names for the metric of a spacetime and for the spacetime input of the app.
#define VLASOV_SPACETIME_METRIC_METATABLE_NM "GkeyllZero.App.Vlasov.Spacetime.Metric"
#define VLASOV_SPACETIME_METATABLE_NM "GkeyllZero.App.Vlasov.Spacetime"

// Lua userdata object of the metric of a spacetime.
struct vlasov_spacetime_metric_lw {
  int magic; // This must be first element in the struct.
  struct gkyl_gr_spacetime *spacetime; // Spacetime owned by this object.
};

// Lua userdata object for constructing the spacetime input of the app.
struct vlasov_spacetime_lw {
  int magic; // This must be first element in the struct.
  struct gkyl_vlasov_spacetime vlasov_spacetime; // Input struct of the spacetime.
};

// Release the spacetime of a metric object.
static int
vlasov_spacetime_metric_lw_gc(lua_State *L)
{
  struct vlasov_spacetime_metric_lw *metric_lw =
    luaL_checkudata(L, 1, VLASOV_SPACETIME_METRIC_METATABLE_NM);
  gkyl_gr_spacetime_release(metric_lw->spacetime);
  return 0;
}

// Push the metric object of a spacetime on the stack.
static int
vlasov_spacetime_metric_lw_push(lua_State *L, struct gkyl_gr_spacetime *spacetime)
{
  struct vlasov_spacetime_metric_lw *metric_lw = lua_newuserdata(L, sizeof(*metric_lw));
  metric_lw->magic = VLASOV_SPACETIME_METRIC_DEFAULT;
  metric_lw->spacetime = spacetime;
  luaL_getmetatable(L, VLASOV_SPACETIME_METRIC_METATABLE_NM);
  lua_setmetatable(L, -2);
  return 1;
}

// Spacetime.Minkowski.new { }: flat spacetime in Cartesian coordinates.
static int
vlasov_spacetime_minkowski_lw_new(lua_State *L)
{
  return vlasov_spacetime_metric_lw_push(L, gkyl_gr_minkowski_new(false));
}

// Spacetime.BlackHole.new { mass = 1, spin = 0, posX = 0, posY = 0, posZ = 0 }: a black hole in
// Cartesian Kerr-Schild coordinates, or with coordinates = "schwarzschild" (default
// "kerr-schild") a black hole without spin in Schwarzschild coordinates.
static int
vlasov_spacetime_blackhole_lw_new(lua_State *L)
{
  double mass = glua_tbl_get_number(L, "mass", 1.0);
  double spin = glua_tbl_get_number(L, "spin", 0.0);
  double pos_x = glua_tbl_get_number(L, "posX", 0.0);
  double pos_y = glua_tbl_get_number(L, "posY", 0.0);
  double pos_z = glua_tbl_get_number(L, "posZ", 0.0);
  const char *coordinates = glua_tbl_get_string(L, "coordinates", "kerr-schild");
  if (strcmp(coordinates, "schwarzschild") == 0) {
    if (spin != 0.0) {
      return luaL_error(L, "Spacetime.BlackHole: Schwarzschild coordinates take no spin!");
    }
    return vlasov_spacetime_metric_lw_push(
      L, gkyl_gr_schwarzschild_new(false, mass, pos_x, pos_y, pos_z)
    );
  }
  if (strcmp(coordinates, "kerr-schild") != 0) {
    return luaL_error(
      L, "Spacetime.BlackHole: \"coordinates\" is \"kerr-schild\" or \"schwarzschild\"!"
    );
  }
  return vlasov_spacetime_metric_lw_push(
    L, gkyl_gr_blackhole_new(false, mass, spin, pos_x, pos_y, pos_z)
  );
}

// Spacetime.new { metric = Vlasov.Spacetime.BlackHole.new { mass = 1, spin = 0 }, evolve = false }
// where metric gives the lapse, shift and spatial metric of the GR fields, of the GR Euler
// fluid species and of the kinetic species with the triad and canonical Poisson-bracket models.
// The metric is fixed: evolve (default false) must be false. frameRotation (optional) is the
// angular velocity of the frame of the chart about the Z axis; with it the metric may be left
// out (flat space).
static int
vlasov_spacetime_lw_new(lua_State *L)
{
  if (glua_tbl_get_bool(L, "evolve", false)) {
    return luaL_error(L, "Spacetime: \"evolve\" must be false; the metric is fixed!");
  }
  struct gkyl_vlasov_spacetime vm_spacetime = {};
  with_lua_tbl_key(L, "metric")
  {
    if (lua_type(L, -1) == LUA_TUSERDATA) {
      struct vlasov_spacetime_metric_lw *metric_lw = lua_touserdata(L, -1);
      if (metric_lw->magic == VLASOV_SPACETIME_METRIC_DEFAULT) {
        vm_spacetime.metric = metric_lw->spacetime;
      }
    }
  }
  vm_spacetime.frame_rotation = glua_tbl_get_number(L, "frameRotation", 0.0);
  if (!vm_spacetime.metric && vm_spacetime.frame_rotation == 0.0) {
    return luaL_error(
      L, "Spacetime: \"metric\" is needed (Vlasov.Spacetime.Minkowski.new or "
         "Vlasov.Spacetime.BlackHole.new)!"
    );
  }

  struct vlasov_spacetime_lw *spacetime_lw = lua_newuserdata(L, sizeof(*spacetime_lw));
  spacetime_lw->magic = VLASOV_SPACETIME_DEFAULT;
  spacetime_lw->vlasov_spacetime = vm_spacetime;

  // Set metatable.
  luaL_getmetatable(L, VLASOV_SPACETIME_METATABLE_NM);
  lua_setmetatable(L, -2);

  // Anchor the constructor's input table (see vlasov_geom_lw_new): the metric object lives as
  // long as this object.
  if (lua_istable(L, 1)) {
    lua_pushvalue(L, 1);
    lua_setfenv(L, -2);
  }

  return 1;
}

// Spacetime constructors.
static struct luaL_Reg vm_spacetime_ctor[] = {{"new", vlasov_spacetime_lw_new}, {0, 0}};
static struct luaL_Reg vm_spacetime_minkowski_ctor[] = {
  {"new", vlasov_spacetime_minkowski_lw_new},
  {0, 0}
};
static struct luaL_Reg vm_spacetime_blackhole_ctor[] = {
  {"new", vlasov_spacetime_blackhole_lw_new},
  {0, 0}
};

/* ********************* */
/* Fluid Species methods */
/* ********************* */

// Metatable name for fluid species input struct.
#define VLASOV_FLUID_SPECIES_METATABLE_NM "GkeyllZero.App.Vlasov.FluidSpecies"

// Lua userdata object for constructing fluid species input.
struct vlasov_fluid_species_lw {
  int magic; // This must be first element in the struct.

  struct gkyl_vlasov_fluid_species vlasov_fluid_species; // Input struct to construct fluid species.
  // Species identity (see vlasov_species_lw).
  char name[128];
  double charge, mass;
  struct lua_func_ctx init_ctx; // Lua registry reference to initialization function.
  bool has_background_func; // Is there a background function (a held fluid)?
  struct lua_func_ctx background_ctx; // Lua registry reference to the background function.

  bool has_app_advect_func; // Is there an applied advection function?
  struct lua_func_ctx app_advect_func_ref; // Lua registry reference to applied advection function.

  bool has_n0_func; // Is there a background density function?
  struct lua_func_ctx n0_func_ref; // Lua registry reference to background density function.

  bool has_app_accel_func; // Is there an applied acceleration function?
  struct lua_func_ctx app_accel_func_ref; // Lua registry reference to applied acceleration function.
  bool evolve_app_accel; // Is the applied acceleration evolved?

  bool has_diffusion_func; // Is there a diffusion tensor function?
  struct lua_func_ctx diffusion_func_ref; // Lua registry reference to diffusion tensor function.

  // Collisions with other species (names and scalars are in the input struct).
  bool has_cross_nu_func[GKYL_MAX_SPECIES]; // Are there cross-collision frequency functions?
  struct lua_func_ctx cross_nu_func_ref
    [GKYL_MAX_SPECIES]; // Lua registry references to cross-collision frequency functions.

  // Source: the LTE projections of a projected or boundary-flux source (the scalars and names are
  // in the input struct).
  struct lua_func_ctx source_density_ref[GKYL_MAX_PROJ]; // Lua registry references to densities.
  struct lua_func_ctx source_temp_ref[GKYL_MAX_PROJ]; // Lua registry references to temperatures.
  bool source_has_V_drift[GKYL_MAX_PROJ]; // Is there a drift velocity function?
  struct lua_func_ctx source_V_drift_ref[GKYL_MAX_PROJ]; // Lua registry references to drifts.

  // Temperature source (Euler fluids).
  bool has_source_bgk; // Is there a temperature source?
  struct lua_func_ctx source_bgk_rate_ref; // Lua registry reference to the source rate.
  struct lua_func_ctx source_bgk_temp_ref; // Lua registry reference to the source temperature.
};

// Release the fluid species' reference on its equation object.
static int
vm_fluid_species_lw_gc(lua_State *L)
{
  struct vlasov_fluid_species_lw *vmfs_lw =
    luaL_checkudata(L, 1, VLASOV_FLUID_SPECIES_METATABLE_NM);
  gkyl_wv_eqn_release(vmfs_lw->vlasov_fluid_species.equation);
  return 0;
}

static int
vlasov_fluid_species_lw_new(lua_State *L)
{
  int vdim = 0;
  struct gkyl_vlasov_fluid_species vm_fluid_species = {};

  double sp_charge = glua_tbl_get_number(L, "charge", 0.0);
  double sp_mass = glua_tbl_get_number(L, "mass", 1.0);

  bool has_eqn = false;
  with_lua_tbl_key(L, "equation")
  {
    vm_fluid_species.equation = wv_eqn_get(L);
    has_eqn = true;
  }

  if (!has_eqn) {
    return luaL_error(L, "Fluid species \"equation\" not specfied or incorrect type!");
  }

  int init_ref = LUA_NOREF;
  if (glua_tbl_get_func(L, "init")) {
    init_ref = luaL_ref(L, LUA_REGISTRYINDEX);
  } else {
    return luaL_error(L, "Fluid species must have an \"init\" function for initial conditions!");
  }
  // Background of a held fluid (same format as init), and the nodal evaluation of both.
  int background_ref = LUA_NOREF;
  bool has_background_func = false;
  if (glua_tbl_get_func(L, "background")) {
    background_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_background_func = true;
  }
  vm_fluid_species.eval_on_nodes = glua_tbl_get_bool(L, "evalOnNodes", false);

  // Slope limiter factor and relative floor of the vertex positivity limiter (0: defaults).
  vm_fluid_species.limit_fluid = glua_tbl_get_bool(L, "limitFluid", false);
  vm_fluid_species.is_static = !glua_tbl_get_bool(L, "evolve", true);
  vm_fluid_species.limiter_fac = glua_tbl_get_number(L, "limiterFac", 0.0);
  vm_fluid_species.positivity_eps = glua_tbl_get_number(L, "positivityEps", 0.0);

  bool has_app_advect_func = false;
  int app_advect_func_ref = LUA_NOREF;

  if (glua_tbl_get_func(L, "appAdvect")) {
    app_advect_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_app_advect_func = true;
  }

  bool has_n0_func = false;
  int n0_func_ref = LUA_NOREF;

  if (glua_tbl_get_func(L, "n0")) {
    n0_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_n0_func = true;
  }

  bool has_app_accel_func = false;
  int app_accel_func_ref = LUA_NOREF;
  bool evolve_app_accel = false;
  if (glua_tbl_get_func(L, "appliedAccel")) {
    app_accel_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_app_accel_func = true;

    evolve_app_accel = glua_tbl_get_bool(L, "evolveAppliedAccel", false);
  }

  bool has_diffusion_func = false;
  int diffusion_func_ref = LUA_NOREF;

  with_lua_tbl_tbl(L, "diffusion")
  {
    vm_fluid_species.diffusion.D = glua_tbl_get_number(L, "diffusionCoefficient", 0.0);
    vm_fluid_species.diffusion.order = glua_tbl_get_integer(L, "diffusionOrder", 2);

    if (glua_tbl_get_func(L, "diffusionTensor")) {
      diffusion_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
      has_diffusion_func = true;
    }
  }

  // Collisions with PKPM species and other Euler fluids (the exchange of the fluid states).
  bool has_cross_nu_func[GKYL_MAX_SPECIES] = {false};
  int cross_nu_func_ref[GKYL_MAX_SPECIES];
  with_lua_tbl_tbl(L, "collisions")
  {
    struct gkyl_vlasov_collisions *coll = &vm_fluid_species.collisions;
    coll->nu_frac = glua_tbl_get_number(L, "nuFrac", 1.0);
    coll->write_coll_diagnostics = glua_tbl_get_bool(L, "writeDiagnostics", false);
    // Parameters used to compute Coulomb logarithm.
    coll->den_ref = glua_tbl_get_number(L, "n0", 1.0);
    coll->temp_ref = glua_tbl_get_number(L, "T0", 1.0);
    coll->hbar = glua_tbl_get_number(L, "hbar", 1.0);
    coll->eps0 = glua_tbl_get_number(L, "epsilon0", 1.0);

    coll->num_cross_collisions = glua_tbl_get_integer(L, "numCrossCollisions", 0);
    with_lua_tbl_tbl(L, "collideWith")
    {
      for (int i = 0; i < coll->num_cross_collisions; i++) {
        strcpy(coll->collide_with[i], glua_tbl_iget_string(L, i + 1, ""));
        cross_nu_func_ref[i] = LUA_NOREF;
      }
    }
    // Cross-collision frequencies, one table per entry of collideWith.
    with_lua_tbl_tbl(L, "collideWithCrossNu")
    {
      for (int i = 0; i < coll->num_cross_collisions; i++) {
        if (glua_tbl_iget_tbl(L, i + 1)) {
          if (glua_tbl_get_func(L, "crossNu")) {
            cross_nu_func_ref[i] = luaL_ref(L, LUA_REGISTRYINDEX);
            has_cross_nu_func[i] = true;
          }
        }
        lua_pop(L, 1);
      }
    }
  }

  // Source: a projected or boundary-flux source with LTE projections, as for kinetic species.
  int source_density_ref[GKYL_MAX_PROJ], source_temp_ref[GKYL_MAX_PROJ];
  int source_V_drift_ref[GKYL_MAX_PROJ];
  for (int i = 0; i < GKYL_MAX_PROJ; ++i) {
    source_density_ref[i] = source_temp_ref[i] = source_V_drift_ref[i] = LUA_NOREF;
  }
  with_lua_tbl_tbl(L, "source")
  {
    struct gkyl_vlasov_fluid_source *src = &vm_fluid_species.source;
    src->source_id = glua_tbl_get_integer(L, "sourceID", 0);
    src->source_length = glua_tbl_get_number(L, "sourceLength", 1.0);
    strcpy(src->source_species, glua_tbl_get_string(L, "sourceSpecies", ""));
    src->write_source = glua_tbl_get_bool(L, "writeSource", false);
    src->num_sources = glua_tbl_get_integer(L, "numSources", 0);
    if (src->num_sources > GKYL_MAX_PROJ) {
      return luaL_error(L, "Fluid species source: too many projections!");
    }
    with_lua_tbl_tbl(L, "projections")
    {
      for (int i = 0; i < src->num_sources; i++) {
        if (glua_tbl_iget_tbl(L, i + 1)) {
          src->projection[i].proj_id = glua_tbl_get_integer(L, "projectionID", 0);
          if (glua_tbl_get_func(L, "densityInit")) {
            source_density_ref[i] = luaL_ref(L, LUA_REGISTRYINDEX);
          }
          if (glua_tbl_get_func(L, "temperatureInit")) {
            source_temp_ref[i] = luaL_ref(L, LUA_REGISTRYINDEX);
          }
          if (glua_tbl_get_func(L, "driftVelocityInit")) {
            source_V_drift_ref[i] = luaL_ref(L, LUA_REGISTRYINDEX);
          }
          lua_pop(L, 1);
        }
      }
    }
  }

  // Temperature source (Euler fluids), as for kinetic species.
  bool has_source_bgk = false;
  int source_bgk_rate_ref = LUA_NOREF, source_bgk_temp_ref = LUA_NOREF;
  with_lua_tbl_tbl(L, "sourceBGK")
  {
    has_source_bgk = true;
    vm_fluid_species.source_bgk.is_implicit = glua_tbl_get_bool(L, "useImplicitScheme", false);
    if (glua_tbl_get_func(L, "rateProfile")) {
      source_bgk_rate_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    }
    if (glua_tbl_get_func(L, "tempShape")) {
      source_bgk_temp_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    }
  }

  vm_lw_get_species_bcs(L, "FluidSpecies", "bcx", &vm_fluid_species.bcx);

  vm_lw_get_species_bcs(L, "FluidSpecies", "bcy", &vm_fluid_species.bcy);

  vm_lw_get_species_bcs(L, "FluidSpecies", "bcz", &vm_fluid_species.bcz);

  struct vlasov_fluid_species_lw *vmfs_lw = lua_newuserdata(L, sizeof(*vmfs_lw));
  vmfs_lw->magic = VLASOV_FLUID_SPECIES_DEFAULT;
  vmfs_lw->name[0] = '\0'; // set from the App-table key when the species is collected
  vmfs_lw->vlasov_fluid_species = vm_fluid_species;
  // The userdata owns a reference on the equation object, released by its __gc;
  // acquired here, after validation, so a constructor error cannot leak it.
  vmfs_lw->vlasov_fluid_species.equation = gkyl_wv_eqn_acquire(vm_fluid_species.equation);
  vmfs_lw->charge = sp_charge;
  vmfs_lw->mass = sp_mass;

  vmfs_lw->init_ctx = (struct lua_func_ctx){
    .func_ref = init_ref,
    .ndim = 0, // This will be set later.
    .nret = vm_fluid_species.equation->num_equations,
    .L = L,
  };
  vmfs_lw->has_background_func = has_background_func;
  vmfs_lw->background_ctx = (struct lua_func_ctx){
    .func_ref = background_ref,
    .ndim = 0, // This will be set later.
    .nret = vm_fluid_species.equation->num_equations,
    .L = L,
  };

  for (int i = 0; i < vm_fluid_species.collisions.num_cross_collisions; i++) {
    vmfs_lw->has_cross_nu_func[i] = has_cross_nu_func[i];
    vmfs_lw->cross_nu_func_ref[i] =
      (struct lua_func_ctx){.func_ref = cross_nu_func_ref[i], .ndim = 0, .nret = 1, .L = L};
  }

  for (int i = 0; i < vm_fluid_species.source.num_sources; i++) {
    vmfs_lw->source_density_ref[i] =
      (struct lua_func_ctx){.func_ref = source_density_ref[i], .ndim = 0, .nret = 1, .L = L};
    vmfs_lw->source_temp_ref[i] =
      (struct lua_func_ctx){.func_ref = source_temp_ref[i], .ndim = 0, .nret = 1, .L = L};
    vmfs_lw->source_has_V_drift[i] = source_V_drift_ref[i] != LUA_NOREF;
    vmfs_lw->source_V_drift_ref[i] =
      (struct lua_func_ctx){.func_ref = source_V_drift_ref[i], .ndim = 0, .nret = 3, .L = L};
  }
  vmfs_lw->has_source_bgk = has_source_bgk;
  vmfs_lw->source_bgk_rate_ref =
    (struct lua_func_ctx){.func_ref = source_bgk_rate_ref, .ndim = 0, .nret = 1, .L = L};
  vmfs_lw->source_bgk_temp_ref =
    (struct lua_func_ctx){.func_ref = source_bgk_temp_ref, .ndim = 0, .nret = 1, .L = L};

  vmfs_lw->has_app_advect_func = has_app_advect_func;
  vmfs_lw->app_advect_func_ref = (struct lua_func_ctx){
    .func_ref = app_advect_func_ref,
    .ndim = 0, // This will be set later.
    .nret = 3,
    .L = L,
  };

  vmfs_lw->has_n0_func = has_n0_func;
  vmfs_lw->n0_func_ref = (struct lua_func_ctx){
    .func_ref = n0_func_ref,
    .ndim = 0, // This will be set later.
    .nret = 1,
    .L = L,
  };

  vmfs_lw->has_app_accel_func = has_app_accel_func;
  vmfs_lw->app_accel_func_ref = (struct lua_func_ctx){
    .func_ref = app_accel_func_ref,
    .ndim = 0, // This will be set later.
    .nret = 3,
    .L = L,
  };
  vmfs_lw->evolve_app_accel = evolve_app_accel;

  vmfs_lw->has_diffusion_func = has_diffusion_func;
  vmfs_lw->diffusion_func_ref = (struct lua_func_ctx){
    .func_ref = diffusion_func_ref,
    .ndim = 0, // This will be set later.
    .nret = 1, // This will be set later.
    .L = L,
  };

  // Set metatable.
  luaL_getmetatable(L, VLASOV_FLUID_SPECIES_METATABLE_NM);
  lua_setmetatable(L, -2);

  // Anchor the constructor's input table as this userdata's environment: any
  // Lua-wrapped objects it contains (e.g. a fluid species' equation object)
  // then live exactly as long as this object. Composes with the App-level
  // anchor, so inputs-of-inputs stay reachable for the app's lifetime.
  if (lua_istable(L, 1)) {
    lua_pushvalue(L, 1);
    lua_setfenv(L, -2);
  }

  return 1;
}

// Species constructor.
static struct luaL_Reg vm_fluid_species_ctor[] = {{"new", vlasov_fluid_species_lw_new}, {0, 0}};

/* ******************** */
/* PKPM species methods */
/* ******************** */

// Metatable name for PKPM species input struct.
#define VLASOV_PKPM_SPECIES_METATABLE_NM "GkeyllZero.App.Vlasov.PKPMSpecies"

// Lua userdata object for constructing the input of a PKPM species: both of its blocks, the
// kinetic one (the grid of the normalized velocity, the distributions, collisions, sources) and
// the fluid one.
struct vlasov_pkpm_species_lw {
  int magic; // This must be first element in the struct.

  struct gkyl_vlasov_species pkpm_species; // Input struct to construct species.
  int vdim; // Velocity space dimensions.
  bool evolve; // Is this species evolved?

  bool has_dist_init_func; // Is there a distribution initialization function?
  struct lua_func_ctx
    dist_init_func_ref; // Lua registry reference to distribution initialization function.

  bool has_fluid_init_func; // Is there a fluid initialization function?
  struct lua_func_ctx fluid_init_func_ref; // Lua registry reference to fluid initialization function.

  bool has_mapc2p_vel_func[GKYL_MAX_CDIM]; // Is there a velocity-space mapping?
  struct lua_func_ctx
    mapc2p_vel_func_ref[GKYL_MAX_CDIM]; // Lua registry reference to velocity-space mapping function.

  struct vm_lw_projection dist_background; // Background distributions of a held species.
  bool has_fluid_background_func; // Is there a fluid background function (a held species)?
  struct lua_func_ctx fluid_background_func_ref; // Lua registry reference to it.

  bool has_applied_acceleration_func; // Is there an applied acceleration initialization function?
  struct lua_func_ctx
    applied_acceleration_func_ref; // Lua registry reference to applied acceleration initialization function.
  bool evolve_applied_acceleration; // Is the applied acceleration evolved?

  enum gkyl_collision_id collision_id; // Collision type.

  bool has_self_nu_func; // Is there a self-collision frequency function?
  struct lua_func_ctx
    self_nu_func_ref; // Lua registry reference to self-collision frequency function.

  int num_cross_collisions; // Number of species that we cross-collide with.
  char collide_with[GKYL_MAX_SPECIES][128]; // Names of species that we cross-collide with.
  double nu_frac; // Rescales collision frequencies (default = 1).
  double den_ref; // Reference density.
  double temp_ref; // Reference temperature.
  double hbar, eps0; // Planck's constant/2 pi, vacuum permittivity.
  bool has_cross_nu_func[GKYL_MAX_SPECIES]; // Are there cross-collision frequency functions?
  struct lua_func_ctx cross_nu_func_ref
    [GKYL_MAX_SPECIES]; // Lua registry references to cross-collision frequency functions.
  bool is_implicit; // BGK: backward Euler instead of the explicit update?
  bool write_coll_diagnostics; // Write the gains from the partners of the exchange?

  bool has_source_bgk; // Is there a temperature source?
  bool source_bgk_is_implicit; // Temperature source: backward Euler instead of the explicit update?
  struct lua_func_ctx source_bgk_rate_func_ref; // Lua registry reference to the source rate.
  struct lua_func_ctx source_bgk_temp_func_ref; // Lua registry reference to the source temperature.

  enum gkyl_source_id source_id; // Source type.
  double source_length; // Boundary-flux source: the length the density profile integrates to.
  char source_species[128]; // Boundary-flux source: species whose wall losses set the rate.
  bool write_source; // Write the fluid image of the source at frame 0?
  int num_sources; // Number of source projections.
  enum gkyl_projection_id source_proj_id; // Projection type of the source.
  bool has_source_density_func; // Is there a source density function?
  struct lua_func_ctx source_density_func_ref; // Lua registry reference to the source density.
  bool has_source_temp_func; // Is there a source temperature function?
  struct lua_func_ctx source_temp_func_ref; // Lua registry reference to the source temperature.
  bool has_source_drift_func; // Is there a source drift-velocity function?
  struct lua_func_ctx source_drift_func_ref; // Lua registry reference to the source drift velocity.
};

static int
vlasov_pkpm_species_lw_new(lua_State *L)
{
  int vdim = 0;
  struct gkyl_vlasov_species pkpm_species = {.type = GKYL_SPECIES_PKPM};

  pkpm_species.charge = glua_tbl_get_number(L, "charge", 0.0);
  pkpm_species.mass = glua_tbl_get_number(L, "mass", 1.0);

  bool evolve = glua_tbl_get_bool(L, "evolve", true);

  bool has_dist_init_func = false;
  int dist_init_func_ref = LUA_NOREF;
  bool has_mapc2p_vel_func[GKYL_MAX_CDIM];
  int mapc2p_vel_func_ref[GKYL_MAX_CDIM];
  for (int d = 0; d < GKYL_MAX_CDIM; d++) {
    has_mapc2p_vel_func[d] = false;
    mapc2p_vel_func_ref[d] = LUA_NOREF;
  }
  struct vm_lw_projection dist_background = {.is_set = false};
  bool has_fluid_background_func = false;
  int fluid_background_func_ref = LUA_NOREF;

  enum gkyl_collision_id collision_id = GKYL_NO_COLLISIONS;

  bool has_self_nu_func = false;
  int self_nu_func_ref = LUA_NOREF;

  int num_cross_collisions = 0;
  char collide_with[GKYL_MAX_SPECIES][128];
  bool has_cross_nu_func[GKYL_MAX_SPECIES];
  int cross_nu_func_ref[GKYL_MAX_SPECIES];
  double nu_frac = 1.0, den_ref = 0.0, temp_ref = 0.0, hbar = 0.0, eps0 = 0.0;

  bool is_implicit = false;
  bool write_coll_diagnostics = false;

  // Temperature source nu_Q (f_M(n, u, T_Q) - f): the rate nu_Q and the temperature T_Q.
  bool has_source_bgk = false, source_bgk_is_implicit = false;
  int source_bgk_rate_func_ref = LUA_NOREF, source_bgk_temp_func_ref = LUA_NOREF;

  // Source: one LTE profile (density, isotropic temperature, drift velocity), a single
  // projection.
  enum gkyl_source_id source_id = GKYL_NO_SOURCE;
  double source_length = 1.0;
  char source_species[128] = "";
  bool write_source = false;
  int num_sources = 0;
  enum gkyl_projection_id source_proj_id = GKYL_PROJ_FUNC;
  int source_density_func_ref = LUA_NOREF, source_temp_func_ref = LUA_NOREF,
      source_drift_func_ref = LUA_NOREF;
  bool has_source_density_func = false, has_source_temp_func = false, has_source_drift_func = false;

  // Kinetic block: the grid of the normalized velocity, the initial condition of the
  // distributions, collisions, sources and the kinetic BCs.
  with_lua_tbl_tbl(L, "kinetic")
  {
    pkpm_species.kinetic.gyro_mix = glua_tbl_get_number(L, "gyroMix", 0.0);
    pkpm_species.kinetic.num_face_nodes = glua_tbl_get_integer(L, "numFaceNodes", 0);

    with_lua_tbl_tbl(L, "cells")
    {
      vdim = glua_objlen(L);

      for (int d = 0; d < vdim; d++) {
        pkpm_species.kinetic.cells[d] = glua_tbl_iget_integer(L, d + 1, 0);
      }
    }

    with_lua_tbl_tbl(L, "lower")
    {
      for (int d = 0; d < vdim; d++) {
        pkpm_species.kinetic.lower[d] = glua_tbl_iget_number(L, d + 1, 0);
      }
    }

    with_lua_tbl_tbl(L, "upper")
    {
      for (int d = 0; d < vdim; d++) {
        pkpm_species.kinetic.upper[d] = glua_tbl_iget_number(L, d + 1, 0);
      }
    }

    // Mapping of the normalized velocity, as for a kinetic species.
    with_lua_tbl_tbl(L, "mapc2pVel")
    {
      for (int d = 0; d < vdim; d++) {
        if (glua_tbl_iget_tbl(L, d + 1)) {
          if (glua_tbl_get_func(L, "vmap")) {
            has_mapc2p_vel_func[d] = true;
            mapc2p_vel_func_ref[d] = luaL_ref(L, LUA_REGISTRYINDEX);
          }
        }
        lua_pop(L, 1);
      }
    }

    with_lua_tbl_tbl(L, "bcx")
    {
      with_lua_tbl_tbl(L, "lower")
      {
        pkpm_species.kinetic.bcx.lower.type = glua_tbl_get_integer(L, "type", 0);
      }

      with_lua_tbl_tbl(L, "upper")
      {
        pkpm_species.kinetic.bcx.upper.type = glua_tbl_get_integer(L, "type", 0);
      }
    }

    with_lua_tbl_tbl(L, "bcy")
    {
      with_lua_tbl_tbl(L, "lower")
      {
        pkpm_species.kinetic.bcy.lower.type = glua_tbl_get_integer(L, "type", 0);
      }

      with_lua_tbl_tbl(L, "upper")
      {
        pkpm_species.kinetic.bcy.upper.type = glua_tbl_get_integer(L, "type", 0);
      }
    }

    with_lua_tbl_tbl(L, "bcz")
    {
      with_lua_tbl_tbl(L, "lower")
      {
        pkpm_species.kinetic.bcz.lower.type = glua_tbl_get_integer(L, "type", 0);
      }

      with_lua_tbl_tbl(L, "upper")
      {
        pkpm_species.kinetic.bcz.upper.type = glua_tbl_get_integer(L, "type", 0);
      }
    }

    // Initial condition: one function projection of the eight blocks
    // [F, G, M0_perp (x, y, z), N_perp (x, y, z)].
    pkpm_species.kinetic.num_init = glua_tbl_get_integer(L, "numInit", 0);

    with_lua_tbl_tbl(L, "projections")
    {
      if (glua_tbl_iget_tbl(L, 1)) {
        pkpm_species.kinetic.projection[0].proj_id = glua_tbl_get_integer(L, "projectionID", 0);

        if (glua_tbl_get_func(L, "init")) {
          dist_init_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
          has_dist_init_func = true;
        }

        lua_pop(L, 1);
      }
    }

    // Background distributions of a held species: one function projection of the eight blocks.
    with_lua_tbl_tbl(L, "background")
    {
      dist_background = vm_lw_projection_read(L, PKPM_DIST_NUM_BLOCKS, vdim);
    }

    with_lua_tbl_tbl(L, "collisions")
    {
      collision_id = glua_tbl_get_integer(L, "collisionID", 0);
      is_implicit = glua_tbl_get_bool(L, "useImplicitCollisionScheme", false);
      write_coll_diagnostics = glua_tbl_get_bool(L, "writeDiagnostics", false);
      nu_frac = glua_tbl_get_number(L, "nuFrac", 1.0);
      // Parameters used to compute Coulomb logarithm.
      den_ref = glua_tbl_get_number(L, "n0", 1.0);
      temp_ref = glua_tbl_get_number(L, "T0", 1.0);
      hbar = glua_tbl_get_number(L, "hbar", 1.0);
      eps0 = glua_tbl_get_number(L, "epsilon0", 1.0);

      if (glua_tbl_get_func(L, "selfNu")) {
        self_nu_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
        has_self_nu_func = true;
      }

      num_cross_collisions = glua_tbl_get_integer(L, "numCrossCollisions", 0);
      with_lua_tbl_tbl(L, "collideWith")
      {
        for (int i = 0; i < num_cross_collisions; i++) {
          const char *collide_with_char = glua_tbl_iget_string(L, i + 1, "");
          strcpy(collide_with[i], collide_with_char);
          has_cross_nu_func[i] = false;
          cross_nu_func_ref[i] = LUA_NOREF;
        }
      }
      // Cross-collision frequencies, one table per entry of collideWith.
      with_lua_tbl_tbl(L, "collideWithCrossNu")
      {
        for (int i = 0; i < num_cross_collisions; i++) {
          if (glua_tbl_iget_tbl(L, i + 1)) {
            if (glua_tbl_get_func(L, "crossNu")) {
              cross_nu_func_ref[i] = luaL_ref(L, LUA_REGISTRYINDEX);
              has_cross_nu_func[i] = true;
            }
          }
          lua_pop(L, 1);
        }
      }
    }

    with_lua_tbl_tbl(L, "sourceBGK")
    {
      has_source_bgk = true;
      source_bgk_is_implicit = glua_tbl_get_bool(L, "useImplicitScheme", false);
      if (glua_tbl_get_func(L, "rateProfile")) {
        source_bgk_rate_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
      }
      if (glua_tbl_get_func(L, "tempShape")) {
        source_bgk_temp_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
      }
    }

    with_lua_tbl_tbl(L, "source")
    {
      source_id = glua_tbl_get_integer(L, "sourceID", 0);
      source_length = glua_tbl_get_number(L, "sourceLength", 1.0);
      strcpy(source_species, glua_tbl_get_string(L, "sourceSpecies", ""));
      write_source = glua_tbl_get_bool(L, "writeSource", false);

      num_sources = glua_tbl_get_integer(L, "numSources", 0);
      with_lua_tbl_tbl(L, "projections")
      {
        if (glua_tbl_iget_tbl(L, 1)) {
          source_proj_id = glua_tbl_get_integer(L, "projectionID", 0);

          if (glua_tbl_get_func(L, "densityInit")) {
            source_density_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
            has_source_density_func = true;
          }
          if (glua_tbl_get_func(L, "temperatureInit")) {
            source_temp_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
            has_source_temp_func = true;
          }
          if (glua_tbl_get_func(L, "driftVelocityInit")) {
            source_drift_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
            has_source_drift_func = true;
          }
          lua_pop(L, 1);
        }
      }
    }
  }

  bool has_fluid_init_func = false;
  int fluid_init_func_ref = LUA_NOREF;

  bool has_applied_acceleration_func = false;
  int applied_acceleration_func_ref = LUA_NOREF;
  bool evolve_applied_acceleration = false;

  // Fluid block: the initial condition of the fluid state, the positivity floor, momentum
  // diffusion, the applied acceleration and the fluid BCs.
  with_lua_tbl_tbl(L, "fluid")
  {
    pkpm_species.fluid.positivity_eps = glua_tbl_get_number(L, "positivityEps", 0.0);
    pkpm_species.fluid.limit_fluid = glua_tbl_get_bool(L, "limitFluid", false);
    pkpm_species.fluid.eval_on_nodes = glua_tbl_get_bool(L, "evalOnNodes", false);

    if (glua_tbl_get_func(L, "background")) {
      fluid_background_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
      has_fluid_background_func = true;
    }

    if (glua_tbl_get_func(L, "init")) {
      fluid_init_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
      has_fluid_init_func = true;
    }

    if (glua_tbl_get_func(L, "appliedAccel")) {
      applied_acceleration_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
      has_applied_acceleration_func = true;

      evolve_applied_acceleration = glua_tbl_get_bool(L, "evolveAppliedAccel", false);
    }

    with_lua_tbl_tbl(L, "diffusion")
    {
      pkpm_species.fluid.diffusion.D = glua_tbl_get_number(L, "diffusionCoefficient", 0.0);
      pkpm_species.fluid.diffusion.order = glua_tbl_get_integer(L, "diffusionOrder", 2);
    }

    vm_lw_get_species_bcs(L, "PKPMSpecies fluid", "bcx", &pkpm_species.fluid.bcx);

    vm_lw_get_species_bcs(L, "PKPMSpecies fluid", "bcy", &pkpm_species.fluid.bcy);

    vm_lw_get_species_bcs(L, "PKPMSpecies fluid", "bcz", &pkpm_species.fluid.bcz);
  }

  struct vlasov_pkpm_species_lw *pkpm_s_lw = lua_newuserdata(L, sizeof(*pkpm_s_lw));
  pkpm_s_lw->magic = VLASOV_PKPM_SPECIES_DEFAULT;
  pkpm_s_lw->vdim = vdim;
  pkpm_s_lw->evolve = evolve;
  pkpm_s_lw->pkpm_species = pkpm_species;

  pkpm_s_lw->has_dist_init_func = has_dist_init_func;
  pkpm_s_lw->dist_init_func_ref = (struct lua_func_ctx){
    .func_ref = dist_init_func_ref,
    .ndim = 0, // Set by the app.
    .nret = PKPM_DIST_NUM_BLOCKS,
    .L = L,
  };

  pkpm_s_lw->has_fluid_init_func = has_fluid_init_func;
  pkpm_s_lw->fluid_init_func_ref = (struct lua_func_ctx){
    .func_ref = fluid_init_func_ref,
    .ndim = 0, // Set by the app.
    .nret = 5,
    .L = L,
  };

  for (int d = 0; d < GKYL_MAX_CDIM; d++) {
    pkpm_s_lw->has_mapc2p_vel_func[d] = has_mapc2p_vel_func[d];
    pkpm_s_lw->mapc2p_vel_func_ref[d] = (struct lua_func_ctx){
      .func_ref = mapc2p_vel_func_ref[d],
      .ndim = 0, // Set by the app.
      .nret = 1,
      .L = L,
    };
  }

  pkpm_s_lw->dist_background = dist_background;
  pkpm_s_lw->has_fluid_background_func = has_fluid_background_func;
  pkpm_s_lw->fluid_background_func_ref = (struct lua_func_ctx){
    .func_ref = fluid_background_func_ref,
    .ndim = 0, // Set by the app.
    .nret = 5,
    .L = L,
  };

  pkpm_s_lw->has_applied_acceleration_func = has_applied_acceleration_func;
  pkpm_s_lw->applied_acceleration_func_ref = (struct lua_func_ctx){
    .func_ref = applied_acceleration_func_ref,
    .ndim = 0, // Set by the app.
    .nret = 3,
    .L = L,
  };
  pkpm_s_lw->evolve_applied_acceleration = evolve_applied_acceleration;

  pkpm_s_lw->collision_id = collision_id;
  pkpm_s_lw->write_coll_diagnostics = write_coll_diagnostics;

  pkpm_s_lw->has_self_nu_func = has_self_nu_func;
  pkpm_s_lw->self_nu_func_ref =
    (struct lua_func_ctx){.func_ref = self_nu_func_ref, .ndim = 0, .nret = 1, .L = L};

  pkpm_s_lw->nu_frac = nu_frac;
  pkpm_s_lw->den_ref = den_ref;
  pkpm_s_lw->temp_ref = temp_ref;
  pkpm_s_lw->hbar = hbar;
  pkpm_s_lw->eps0 = eps0;
  pkpm_s_lw->num_cross_collisions = num_cross_collisions;
  for (int i = 0; i < num_cross_collisions; i++) {
    strcpy(pkpm_s_lw->collide_with[i], collide_with[i]);
    pkpm_s_lw->has_cross_nu_func[i] = has_cross_nu_func[i];
    pkpm_s_lw->cross_nu_func_ref[i] =
      (struct lua_func_ctx){.func_ref = cross_nu_func_ref[i], .ndim = 0, .nret = 1, .L = L};
  }
  pkpm_s_lw->is_implicit = is_implicit;

  pkpm_s_lw->has_source_bgk = has_source_bgk;
  pkpm_s_lw->source_bgk_is_implicit = source_bgk_is_implicit;
  pkpm_s_lw->source_bgk_rate_func_ref =
    (struct lua_func_ctx){.func_ref = source_bgk_rate_func_ref, .ndim = 0, .nret = 1, .L = L};
  pkpm_s_lw->source_bgk_temp_func_ref =
    (struct lua_func_ctx){.func_ref = source_bgk_temp_func_ref, .ndim = 0, .nret = 1, .L = L};

  pkpm_s_lw->source_id = source_id;
  pkpm_s_lw->source_length = source_length;
  strcpy(pkpm_s_lw->source_species, source_species);
  pkpm_s_lw->write_source = write_source;
  pkpm_s_lw->num_sources = num_sources;
  pkpm_s_lw->source_proj_id = source_proj_id;
  pkpm_s_lw->has_source_density_func = has_source_density_func;
  pkpm_s_lw->source_density_func_ref =
    (struct lua_func_ctx){.func_ref = source_density_func_ref, .ndim = 0, .nret = 1, .L = L};
  pkpm_s_lw->has_source_temp_func = has_source_temp_func;
  pkpm_s_lw->source_temp_func_ref =
    (struct lua_func_ctx){.func_ref = source_temp_func_ref, .ndim = 0, .nret = 1, .L = L};
  pkpm_s_lw->has_source_drift_func = has_source_drift_func;
  pkpm_s_lw->source_drift_func_ref =
    (struct lua_func_ctx){.func_ref = source_drift_func_ref, .ndim = 0, .nret = 3, .L = L};

  // Set metatable.
  luaL_getmetatable(L, VLASOV_PKPM_SPECIES_METATABLE_NM);
  lua_setmetatable(L, -2);

  return 1;
}

// Species constructor.
static struct luaL_Reg vm_pkpm_species_ctor[] = {{"new", vlasov_pkpm_species_lw_new}, {0, 0}};

/* ************* */
/* Field methods */
/* ************* */

// Metatable name for field input struct.
#define VLASOV_FIELD_METATABLE_NM "GkeyllZero.App.Vlasov.Field"

// Lua userdata object for constructing field input.
struct vlasov_field_lw {
  int magic; // This must be first element in the struct.

  struct gkyl_vlasov_field vm_field; // Input struct to construct field.

  struct lua_func_ctx init_ref; // Lua registry reference to initilization function.

  bool has_external_potential_func; // Is there an external potential initialization function?
  struct lua_func_ctx
    external_potential_func_ref; // Lua registry reference to external potential initialization function.
  bool evolve_external_potential; // Is the external potential evolved?

  bool has_external_field_func; // Is there an external field initialization function?
  struct lua_func_ctx
    external_field_func_ref; // Lua registry reference to external field initialization function.
  bool evolve_external_field; // Is the external field evolved?

  bool has_applied_current_func; // Is there an applied current initialization function?
  struct lua_func_ctx
    applied_current_func_ref; // Lua registry reference to applied current initialization function.
  bool evolve_applied_current; // Is the applied current evolved?

  bool has_sigma_func; // Is there a resistive layer function?
  struct lua_func_ctx sigma_func_ref; // Lua registry reference to resistive layer function.
};

static int
vlasov_field_lw_new(lua_State *L)
{
  int vdim = 0;
  struct gkyl_vlasov_field vm_field = {};

  vm_field.field_id = glua_tbl_get_integer(L, "fieldID", 0);

  vm_field.epsilon0 = glua_tbl_get_number(L, "epsilon0", 1.0);
  vm_field.mu0 = glua_tbl_get_number(L, "mu0", 1.0);
  vm_field.alpha_g = glua_tbl_get_number(L, "alphaG", 0.0);
  vm_field.mu_sq = glua_tbl_get_number(L, "muSq", 0.0);
  vm_field.elcErrorSpeedFactor = glua_tbl_get_number(L, "elcErrorSpeedFactor", 0.0);
  vm_field.mgnErrorSpeedFactor = glua_tbl_get_number(L, "mgnErrorSpeedFactor", 0.0);
  vm_field.mgnErrorDampFactor = glua_tbl_get_number(L, "mgnErrorDampFactor", 0.0);
  vm_field.upwind_tau = glua_tbl_get_number(L, "upwindTau", 0.0);
  vm_field.rp_type = glua_tbl_get_integer(L, "rpType", GKYL_MAXWELL_FRAME_RP_DEFAULT);
  if (vm_field.rp_type != GKYL_MAXWELL_FRAME_RP_DEFAULT &&
      vm_field.rp_type != GKYL_MAXWELL_FRAME_RP_ROE &&
      vm_field.rp_type != GKYL_MAXWELL_FRAME_RP_LAX) {
    return luaL_error(
      L, "Field: \"rpType\" must be G0.MaxwellRP.Default, G0.MaxwellRP.Roe or G0.MaxwellRP.Lax!"
    );
  }
  vm_field.bc_open_relax_time = glua_tbl_get_number(L, "bcOpenRelaxTime", 0.0);
  vm_field.K_phi = glua_tbl_get_number(L, "K_phi", 0.0);
  vm_field.K_psi = glua_tbl_get_number(L, "K_psi", 0.0);
  vm_field.limit_em = glua_tbl_get_bool(L, "limitField", false);
  vm_field.use_ghost_current = glua_tbl_get_bool(L, "useGhostCurrent", false);
  vm_field.use_geom_sources = glua_tbl_get_bool(L, "useGeomSources", true);

  bool evolve = glua_tbl_get_bool(L, "evolve", true);
  vm_field.is_static = !evolve;

  int init_ref = LUA_NOREF;
  if (glua_tbl_get_func(L, "init")) {
    init_ref = luaL_ref(L, LUA_REGISTRYINDEX);
  }

  vm_lw_get_field_bcs(L, "bcx", &vm_field.bcx);

  vm_lw_get_field_bcs(L, "bcy", &vm_field.bcy);

  vm_lw_get_field_bcs(L, "bcz", &vm_field.bcz);

  with_lua_tbl_tbl(L, "poissonBcs")
  {
    with_lua_tbl_tbl(L, "lowerType")
    {
      int nbc = glua_objlen(L);

      for (int i = 0; i < nbc; i++) {
        vm_field.poisson_bcs.lo_type[i] = glua_tbl_iget_integer(L, i + 1, 0);
      }
    }

    with_lua_tbl_tbl(L, "upperType")
    {
      int nbc = glua_objlen(L);

      for (int i = 0; i < nbc; i++) {
        vm_field.poisson_bcs.up_type[i] = glua_tbl_iget_integer(L, i + 1, 0);
      }
    }

    with_lua_tbl_tbl(L, "lowerValue")
    {
      int nbc = glua_objlen(L);

      for (int i = 0; i < nbc; i++) {
        struct gkyl_poisson_bc_value lower_bc = {.v = {glua_tbl_iget_number(L, i + 1, 0.0)}};

        vm_field.poisson_bcs.lo_value[i] = lower_bc;
      }
    }

    with_lua_tbl_tbl(L, "upperValue")
    {
      int nbc = glua_objlen(L);

      for (int i = 0; i < nbc; i++) {
        struct gkyl_poisson_bc_value upper_bc = {.v = {glua_tbl_iget_number(L, i + 1, 0.0)}};

        vm_field.poisson_bcs.up_value[i] = upper_bc;
      }
    }
  }

  bool has_external_potential_func = false;
  int external_potential_func_ref = LUA_NOREF;
  bool evolve_external_potential = false;

  if (glua_tbl_get_func(L, "externalPotentialInit")) {
    external_potential_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_external_potential_func = true;

    evolve_external_potential = glua_tbl_get_bool(L, "evolveExternalPotential", false);
  }

  bool has_external_field_func = false;
  int external_field_func_ref = LUA_NOREF;
  bool evolve_external_field = false;

  if (glua_tbl_get_func(L, "externalFieldInit")) {
    external_field_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_external_field_func = true;

    evolve_external_field = glua_tbl_get_bool(L, "evolveExternalField", false);
  }

  bool has_applied_current_func = false;
  int applied_current_func_ref = LUA_NOREF;
  bool evolve_applied_current = false;

  if (glua_tbl_get_func(L, "appliedCurrent")) {
    applied_current_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_applied_current_func = true;

    evolve_applied_current = glua_tbl_get_bool(L, "evolveAppliedCurrent", false);
  }

  bool has_sigma_func = false;
  int sigma_func_ref = LUA_NOREF;

  if (glua_tbl_get_func(L, "sigma")) {
    sigma_func_ref = luaL_ref(L, LUA_REGISTRYINDEX);
    has_sigma_func = true;
  }

  struct vlasov_field_lw *vmf_lw = lua_newuserdata(L, sizeof(*vmf_lw));

  vmf_lw->magic = VLASOV_FIELD_DEFAULT;
  vmf_lw->vm_field = vm_field;

  vmf_lw->init_ref = (struct lua_func_ctx){
    .func_ref = init_ref,
    .ndim = 0, // This will be set later.
    .nret = 6,
    .L = L,
  };

  vmf_lw->has_external_potential_func = has_external_potential_func;
  vmf_lw->external_potential_func_ref = (struct lua_func_ctx){
    .func_ref = external_potential_func_ref,
    .ndim = 0, // This will be set later.
    .nret = 4,
    .L = L,
  };
  vmf_lw->evolve_external_potential = evolve_external_potential;

  vmf_lw->has_external_field_func = has_external_field_func;
  vmf_lw->external_field_func_ref = (struct lua_func_ctx){
    .func_ref = external_field_func_ref,
    .ndim = 0, // This will be set later.
    .nret = 6,
    .L = L,
  };
  vmf_lw->evolve_external_field = evolve_external_field;

  vmf_lw->has_applied_current_func = has_applied_current_func;
  vmf_lw->applied_current_func_ref = (struct lua_func_ctx){
    .func_ref = applied_current_func_ref,
    .ndim = 0, // This will be set later.
    .nret = 3,
    .L = L,
  };
  vmf_lw->evolve_applied_current = evolve_applied_current;

  vmf_lw->has_sigma_func = has_sigma_func;
  vmf_lw->sigma_func_ref = (struct lua_func_ctx){
    .func_ref = sigma_func_ref,
    .ndim = 0, // This will be set later.
    .nret = 1,
    .L = L,
  };

  // Set metatable.
  luaL_getmetatable(L, VLASOV_FIELD_METATABLE_NM);
  lua_setmetatable(L, -2);

  // Anchor the constructor's input table as this userdata's environment: any
  // Lua-wrapped objects it contains then live exactly as long as this object.
  // Composes with the App-level anchor, so inputs-of-inputs stay reachable for
  // the app's lifetime.
  if (lua_istable(L, 1)) {
    lua_pushvalue(L, 1);
    lua_setfenv(L, -2);
  }

  return 1;
}

// Field constructor.
static struct luaL_Reg vm_field_ctor[] = {{"new", vlasov_field_lw_new}, {0, 0}};

/* *********** */
/* App methods */
/* *********** */

// Metatable name for top-level Vlasov App.
#define VLASOV_APP_METATABLE_NM "GkeyllZero.App.Vlasov"

// Lua userdata object for holding Vlasov app and run parameters.
struct vlasov_app_lw {
  gkyl_vlasov_app *app; // Vlasov app object.

  // App-owned copies of the Lua callback contexts captured from the species,
  // fluid species and field userdata, carrying this app's coordinate
  // dimensions. The userdata keep only templates, so apps never share or
  // mutate each other's contexts.
  struct lua_func_ctx *ctx_pool;
  int num_ctx, max_ctx;

  bool has_mapc2p_pos_func[GKYL_MAX_CDIM]; // Is there a (per-direction) configuration-space mapping?
  struct lua_func_ctx
    mapc2p_pos_func_ctx[GKYL_MAX_CDIM]; // Lua registry reference to configuration-space mapping.
  struct lua_func_ctx mapc2p_ctx; // Function context for mapc2p.

  double t_start, t_end; // Start and end times of simulation.
  int num_frames; // Number of data frames to write.
  int field_energy_calcs; // Number of times to calculate field energy.
  int integrated_mom_calcs; // Number of times to calculate integrated moments.
  int integrated_L2_f_calcs; // Number of times to calculate integrated L2 norm of distribution function.
  double dt_failure_tol; // Minimum allowable fraction of initial time-step.
  int num_failures_max; // Maximum allowable number of consecutive small time-steps.

  struct gkyl_vlasov_nn nn; // Neural-network options (PKPM species).
};

// Copy a callback context into the app's pool, set the coordinate dimension
// it is called with, and return the app-owned copy. The pool capacity is the
// number of context records the captured userdata can hold, so it never fills.
static struct lua_func_ctx *
vm_app_ctx(struct vlasov_app_lw *app_lw, const struct lua_func_ctx *ref, int ndim)
{
  struct lua_func_ctx *ctx = &app_lw->ctx_pool[app_lw->num_ctx++];
  *ctx = *ref;
  ctx->ndim = ndim;
  return ctx;
}

// Set a projection of the app input from one read with vm_lw_projection_read: "init" lives on the
// phase space of dimension pdim, the moments on the configuration space of dimension cdim.
static void
vm_lw_projection_set(
  struct vlasov_app_lw *app_lw, const struct vm_lw_projection *p, int cdim, int pdim,
  struct gkyl_vlasov_projection *out
)
{
  out->proj_id = p->proj_id;
  if (p->has_init_func) {
    out->func = gkyl_lw_eval_cb;
    out->ctx_func = vm_app_ctx(app_lw, &p->init_func_ref, pdim);
  }
  if (p->has_density_func) {
    out->density = gkyl_lw_eval_cb;
    out->ctx_density = vm_app_ctx(app_lw, &p->density_func_ref, cdim);
  }
  if (p->has_V_drift_func) {
    out->V_drift = gkyl_lw_eval_cb;
    out->ctx_V_drift = vm_app_ctx(app_lw, &p->V_drift_func_ref, cdim);
  }
  if (p->has_temp_func) {
    out->temp = gkyl_lw_eval_cb;
    out->ctx_temp = vm_app_ctx(app_lw, &p->temp_func_ref, cdim);
  }
  out->correct_all_moms = p->correct_all_moms;
  out->iter_eps = p->iter_eps;
  out->max_iter = p->max_iter;
  out->use_last_converged = p->use_last_converged;
}

// Gets all species objects from the App table, which must be on top of
// the stack, into the pointer array and returns their number. Each object is
// assigned its name from its table key; nothing else in the userdata is
// modified (the callback contexts an app uses are its own copies).
static int
get_species_inp(lua_State *L, struct vlasov_species_lw *species[GKYL_MAX_SPECIES])
{
  enum { TKEY = -2, TVAL = -1 };

  int curr = 0;
  lua_pushnil(L); // Initial key is nil.
  while (lua_next(L, TKEY) != 0) {
    // Key at TKEY and value at TVAL.
    if (lua_type(L, TVAL) == LUA_TUSERDATA) {
      struct vlasov_species_lw *vms = lua_touserdata(L, TVAL);

      if (vms->magic == VLASOV_SPECIES_DEFAULT) {
        if (lua_type(L, TKEY) != LUA_TSTRING) {
          return luaL_error(
            L, "Species must be stored under a string key (its name) in the App table!"
          );
        }
        const char *key = lua_tolstring(L, TKEY, 0);
        if (strlen(key) >= sizeof(vms->name)) {
          return luaL_error(
            L, "Species name '%s' is too long (max %d characters)!", key, (int)sizeof(vms->name) - 1
          );
        }
        strcpy(vms->name, key);

        if (curr >= GKYL_MAX_SPECIES) {
          return luaL_error(L, "Too many species: at most %d are supported!", GKYL_MAX_SPECIES);
        }
        species[curr++] = vms;
      }
    }
    lua_pop(L, 1);
  }

  return curr;
}

// Comparison method to sort species array by species name.
static int
species_compare_func(const void *a, const void *b)
{
  const struct vlasov_species_lw *const *spa = a;
  const struct vlasov_species_lw *const *spb = b;
  return strcmp((*spa)->name, (*spb)->name);
}
// Gets all PKPM species objects from the App table, which must be on top of
// the stack, into the pointer array and returns their number. Each object is
// assigned its name from its table key; nothing else in the userdata is
// modified.
static int
get_pkpm_species_inp(lua_State *L, struct vlasov_pkpm_species_lw *species[GKYL_MAX_SPECIES])
{
  enum { TKEY = -2, TVAL = -1 };

  int curr = 0;
  lua_pushnil(L); // Initial key is nil.
  while (lua_next(L, TKEY) != 0) {
    // Key at TKEY and value at TVAL.
    if (lua_type(L, TVAL) == LUA_TUSERDATA) {
      struct vlasov_pkpm_species_lw *pkpm_s = lua_touserdata(L, TVAL);

      if (pkpm_s->magic == VLASOV_PKPM_SPECIES_DEFAULT) {
        if (lua_type(L, TKEY) == LUA_TSTRING) {
          const char *key = lua_tolstring(L, TKEY, 0);
          strcpy(pkpm_s->pkpm_species.name, key);
        }
        species[curr++] = pkpm_s;
      }
    }
    lua_pop(L, 1);
  }

  return curr;
}

// Comparison method to sort PKPM species array by species name.
static int
pkpm_species_compare_func(const void *a, const void *b)
{
  const struct vlasov_pkpm_species_lw *const *spa = a;
  const struct vlasov_pkpm_species_lw *const *spb = b;
  return strcmp((*spa)->pkpm_species.name, (*spb)->pkpm_species.name);
}

// Gets all fluid species objects from the App table, which must be on top of
// the stack, into the pointer array and returns their number. Each object is
// assigned its name from its table key; nothing else in the userdata is
// modified (the callback contexts an app uses are its own copies).
static int
get_fluid_species_inp(lua_State *L, struct vlasov_fluid_species_lw *fluid_species[GKYL_MAX_SPECIES])
{
  enum { TKEY = -2, TVAL = -1 };

  int curr = 0;
  lua_pushnil(L); // Initial key is nil.
  while (lua_next(L, TKEY) != 0) {
    // Key at TKEY and value at TVAL.
    if (lua_type(L, TVAL) == LUA_TUSERDATA) {
      struct vlasov_fluid_species_lw *vmfs = lua_touserdata(L, TVAL);

      if (vmfs->magic == VLASOV_FLUID_SPECIES_DEFAULT) {
        if (lua_type(L, TKEY) != LUA_TSTRING) {
          return luaL_error(
            L, "Fluid species must be stored under a string key (its name) in the App table!"
          );
        }
        const char *key = lua_tolstring(L, TKEY, 0);
        if (strlen(key) >= sizeof(vmfs->name)) {
          return luaL_error(
            L, "Fluid species name '%s' is too long (max %d characters)!", key,
            (int)sizeof(vmfs->name) - 1
          );
        }
        strcpy(vmfs->name, key);

        if (curr >= GKYL_MAX_SPECIES) {
          return luaL_error(
            L, "Too many fluid species: at most %d are supported!", GKYL_MAX_SPECIES
          );
        }
        fluid_species[curr++] = vmfs;
      }
    }
    lua_pop(L, 1);
  }

  return curr;
}

// Comparison method to sort fluid species array by fluid species name.
static int
fluid_species_compare_func(const void *a, const void *b)
{
  const struct vlasov_fluid_species_lw *const *spa = a;
  const struct vlasov_fluid_species_lw *const *spb = b;
  return strcmp((*spa)->name, (*spb)->name);
}

static struct gkyl_tool_args *
tool_args_from_argv(int optind, int argc, char *const *argv)
{
  struct gkyl_tool_args *targs = gkyl_malloc(sizeof *targs);

  targs->argc = argc - optind;
  targs->argv = 0;

  if (targs->argc > 0) {
    targs->argv = gkyl_malloc(targs->argc * sizeof(char *));
    for (int i = optind, j = 0; i < argc; ++i, ++j) {
      targs->argv[j] = gkyl_malloc(strlen(argv[i]) + 1);
      strcpy(targs->argv[j], argv[i]);
    }
  }

  return targs;
}

// CLI parser for main script.
struct script_cli {
  bool help; // Show help.
  bool step_mode; // Run for fixed number of steps? (for valgrind/cuda-memcheck)
  int num_steps; // Number of steps.
  bool use_mpi; // Should we use MPI?
  bool use_gpu; // Should this be run on GPU?
  bool trace_mem; // Should we trace memory allocation/deallocation?
  bool use_verbose; // Should we use verbose output?
  bool is_restart; // Is this a restarted simulation?
  int restart_frame; // Which frame to restart simulation from.

  struct gkyl_tool_args *rest;
};

static struct script_cli
vm_parse_script_cli(struct gkyl_tool_args *acv)
{
  struct script_cli cli = {
    .help = -false,
    .step_mode = false,
    .num_steps = INT_MAX,
    .use_mpi = false,
    .use_gpu = false,
    .trace_mem = false,
    .use_verbose = false,
    .is_restart = false,
    .restart_frame = 0,
  };

#ifdef GKYL_HAVE_MPI
  cli.use_mpi = true;
#endif
#ifdef GKYL_HAVE_CUDA
  cli.use_gpu = true;
#endif

  coption_long longopts[] = {{0}};
  const char *shortopts = "+hVs:SGmr:";

  coption opt = coption_init();
  int c;
  while ((c = coption_get(&opt, acv->argc, acv->argv, shortopts, longopts)) != -1) {
    switch (c) {
      case 'h':
        cli.help = true;
        break;

      case 's':
        cli.num_steps = atoi(opt.arg);
        break;

      case 'S':
        cli.use_mpi = false;
        break;

      case 'G':
        cli.use_gpu = false;
        break;

      case 'm':
        cli.trace_mem = true;
        break;

      case 'V':
        cli.use_verbose = true;
        break;

      case 'r':
        cli.is_restart = true;
        cli.restart_frame = atoi(opt.arg);
        break;

      case '?':
        break;
    }
  }

  cli.rest = tool_args_from_argv(opt.ind, acv->argc, acv->argv);

  return cli;
}

/* ************************************************ */
/* Emitting-wall boundary condition (emission objects) */
/* ************************************************ */

// The emission models and the emitting-wall context are Lua userdata wrapping the
// corresponding gkyl objects, in the same way the wave-equation objects are. A species
// uses one through its boundary condition table:
//   bcx = { upper = { type = G0.SpeciesBc.bcEmission, emission = emission_ctx } }
// Because the species anchors its input table, the objects live as long as the species.

// Whether this run is on the GPU (the models need device copies when it is).
// Under MPI the communicator, which picks each rank's device, is only created with
// the app, after the script has built these objects. Select the device now so the
// device copies do not all land on device 0.
static bool
vm_lw_use_gpu(lua_State *L)
{
  struct gkyl_tool_args *args = gkyl_tool_args_new(L);
  struct script_cli cli = vm_parse_script_cli(args);
  bool use_gpu = cli.use_gpu;
  gkyl_tool_args_release(cli.rest);
  gkyl_tool_args_release(args);
#ifdef GKYL_HAVE_NCCL
  if (use_gpu) {
    with_lua_global(L, "GKYL_MPI_COMM")
    {
      if (lua_islightuserdata(L, -1)) {
        struct {
          MPI_Comm comm;
        } *lw_mpi_comm_world = lua_touserdata(L, -1);
        gkyl_nccl_comm_set_device(lw_mpi_comm_world->comm);
      }
    }
  }
#endif
  return use_gpu;
}

#define VLASOV_EMISSION_SPECTRUM_METATABLE_NM "GkeyllZero.App.Vlasov.EmissionSpectrum"
#define VLASOV_EMISSION_YIELD_METATABLE_NM "GkeyllZero.App.Vlasov.EmissionYield"
#define VLASOV_EMISSION_ELASTIC_METATABLE_NM "GkeyllZero.App.Vlasov.EmissionElastic"
#define VLASOV_EMISSION_METATABLE_NM "GkeyllZero.App.Vlasov.Emission"

struct emission_spectrum_lw {
  int magic; // This must be the first element in the struct.
  struct gkyl_emission_spectrum_model *model;
};

struct emission_yield_lw {
  int magic; // This must be the first element in the struct.
  struct gkyl_emission_yield_model *model;
};

struct emission_elastic_lw {
  int magic; // This must be the first element in the struct.
  struct gkyl_emission_elastic_model *model;
};

struct emission_lw {
  int magic; // This must be the first element in the struct.
  struct gkyl_bc_emission_ctx *ctx;
};

static int
emission_spectrum_lw_gc(lua_State *L)
{
  struct emission_spectrum_lw **l_lw = GKYL_CHECK_UDATA(L, VLASOV_EMISSION_SPECTRUM_METATABLE_NM);
  gkyl_emission_spectrum_model_release((*l_lw)->model);
  gkyl_free(*l_lw);
  return 0;
}

static int
emission_yield_lw_gc(lua_State *L)
{
  struct emission_yield_lw **l_lw = GKYL_CHECK_UDATA(L, VLASOV_EMISSION_YIELD_METATABLE_NM);
  gkyl_emission_yield_model_release((*l_lw)->model);
  gkyl_free(*l_lw);
  return 0;
}

static int
emission_elastic_lw_gc(lua_State *L)
{
  struct emission_elastic_lw **l_lw = GKYL_CHECK_UDATA(L, VLASOV_EMISSION_ELASTIC_METATABLE_NM);
  gkyl_emission_elastic_model_release((*l_lw)->model);
  gkyl_free(*l_lw);
  return 0;
}

static int
emission_lw_gc(lua_State *L)
{
  struct emission_lw **l_lw = GKYL_CHECK_UDATA(L, VLASOV_EMISSION_METATABLE_NM);
  gkyl_bc_emission_release((*l_lw)->ctx);
  gkyl_free(*l_lw);
  return 0;
}

// Wrap a freshly created model in a userdata with the given metatable (the object on the
// top of the stack is the result).
static int
emission_spectrum_lw_push(lua_State *L, struct gkyl_emission_spectrum_model *model)
{
  struct emission_spectrum_lw *lw = gkyl_malloc(sizeof(*lw));
  lw->magic = VLASOV_EMISSION_DEFAULT;
  lw->model = model;
  struct emission_spectrum_lw **l_lw = lua_newuserdata(L, sizeof(struct emission_spectrum_lw *));
  *l_lw = lw;
  luaL_getmetatable(L, VLASOV_EMISSION_SPECTRUM_METATABLE_NM);
  lua_setmetatable(L, -2);
  return 1;
}

static int
emission_yield_lw_push(lua_State *L, struct gkyl_emission_yield_model *model)
{
  struct emission_yield_lw *lw = gkyl_malloc(sizeof(*lw));
  lw->magic = VLASOV_EMISSION_DEFAULT;
  lw->model = model;
  struct emission_yield_lw **l_lw = lua_newuserdata(L, sizeof(struct emission_yield_lw *));
  *l_lw = lw;
  luaL_getmetatable(L, VLASOV_EMISSION_YIELD_METATABLE_NM);
  lua_setmetatable(L, -2);
  return 1;
}

static int
emission_elastic_lw_push(lua_State *L, struct gkyl_emission_elastic_model *model)
{
  struct emission_elastic_lw *lw = gkyl_malloc(sizeof(*lw));
  lw->magic = VLASOV_EMISSION_DEFAULT;
  lw->model = model;
  struct emission_elastic_lw **l_lw = lua_newuserdata(L, sizeof(struct emission_elastic_lw *));
  *l_lw = lw;
  luaL_getmetatable(L, VLASOV_EMISSION_ELASTIC_METATABLE_NM);
  lua_setmetatable(L, -2);
  return 1;
}

static int
emission_lw_push(lua_State *L, struct gkyl_bc_emission_ctx *ctx)
{
  struct emission_lw *lw = gkyl_malloc(sizeof(*lw));
  lw->magic = VLASOV_EMISSION_DEFAULT;
  lw->ctx = ctx;
  struct emission_lw **l_lw = lua_newuserdata(L, sizeof(struct emission_lw *));
  *l_lw = lw;
  luaL_getmetatable(L, VLASOV_EMISSION_METATABLE_NM);
  lua_setmetatable(L, -2);
  return 1;
}

// Get the wrapped objects (the userdata is on the top of the stack).
static struct gkyl_emission_spectrum_model *
emission_spectrum_get(lua_State *L)
{
  struct emission_spectrum_lw **l_lw =
    luaL_checkudata(L, -1, VLASOV_EMISSION_SPECTRUM_METATABLE_NM);
  return (*l_lw)->model;
}

static struct gkyl_emission_yield_model *
emission_yield_get(lua_State *L)
{
  struct emission_yield_lw **l_lw = luaL_checkudata(L, -1, VLASOV_EMISSION_YIELD_METATABLE_NM);
  return (*l_lw)->model;
}

static struct gkyl_emission_elastic_model *
emission_elastic_get(lua_State *L)
{
  struct emission_elastic_lw **l_lw = luaL_checkudata(L, -1, VLASOV_EMISSION_ELASTIC_METATABLE_NM);
  return (*l_lw)->model;
}

static struct gkyl_bc_emission_ctx *
emission_get(lua_State *L)
{
  struct emission_lw **l_lw = luaL_checkudata(L, -1, VLASOV_EMISSION_METATABLE_NM);
  return (*l_lw)->ctx;
}

// As emission_get, and also retain the emission object (on top of the stack) for the
// life of the program, as the input functions are: the species anchors its input
// table, which the caller may still modify after constructing the species.
static struct gkyl_bc_emission_ctx *
emission_get_retained(lua_State *L)
{
  struct gkyl_bc_emission_ctx *ctx = emission_get(L);
  lua_pushvalue(L, -1);
  luaL_ref(L, LUA_REGISTRYINDEX);
  return ctx;
}

// Emission spectra. Every model takes `charge`, the unit charge converting m v^2 / 2 to the
// energy unit of its parameters (the elementary charge for parameters in eV; 1 when the
// parameters are given in the code's energy unit).

// EmissionSpectrum.ChungEverhart.new { charge = 1.602e-19, phi = 4.68 }
static int
emission_spectrum_chung_everhart_lw_new(lua_State *L)
{
  double charge = glua_tbl_get_number(L, "charge", 1.0);
  double phi = glua_tbl_get_number(L, "phi", 1.0);
  return emission_spectrum_lw_push(
    L, gkyl_emission_spectrum_chung_everhart_new(charge, phi, vm_lw_use_gpu(L))
  );
}

// EmissionSpectrum.Gaussian.new { charge = 1.602e-19, E0 = 1.97, tau = 0.88 }
static int
emission_spectrum_gaussian_lw_new(lua_State *L)
{
  double charge = glua_tbl_get_number(L, "charge", 1.0);
  double E_0 = glua_tbl_get_number(L, "E0", 1.0);
  double tau = glua_tbl_get_number(L, "tau", 1.0);
  return emission_spectrum_lw_push(
    L, gkyl_emission_spectrum_gaussian_new(charge, E_0, tau, vm_lw_use_gpu(L))
  );
}

// EmissionSpectrum.Maxwellian.new { charge = 1.602e-19, vt = 1.0 }
static int
emission_spectrum_maxwellian_lw_new(lua_State *L)
{
  double charge = glua_tbl_get_number(L, "charge", 1.0);
  double vt = glua_tbl_get_number(L, "vt", 1.0);
  return emission_spectrum_lw_push(
    L, gkyl_emission_spectrum_maxwellian_new(charge, vt, vm_lw_use_gpu(L))
  );
}

static struct luaL_Reg emission_spectrum_chung_everhart_ctor[] = {
  {"new", emission_spectrum_chung_everhart_lw_new},
  {0, 0}
};
static struct luaL_Reg emission_spectrum_gaussian_ctor[] = {
  {"new", emission_spectrum_gaussian_lw_new},
  {0, 0}
};
static struct luaL_Reg emission_spectrum_maxwellian_ctor[] = {
  {"new", emission_spectrum_maxwellian_lw_new},
  {0, 0}
};

// Emission yields.

// EmissionYield.FurmanPivi.new { charge, deltaHat, EHat, t1, t2, t3, t4, s }
static int
emission_yield_furman_pivi_lw_new(lua_State *L)
{
  double charge = glua_tbl_get_number(L, "charge", 1.0);
  double deltahat_ts = glua_tbl_get_number(L, "deltaHat", 1.0);
  double Ehat_ts = glua_tbl_get_number(L, "EHat", 1.0);
  double t1 = glua_tbl_get_number(L, "t1", 0.66);
  double t2 = glua_tbl_get_number(L, "t2", 0.8);
  double t3 = glua_tbl_get_number(L, "t3", 0.7);
  double t4 = glua_tbl_get_number(L, "t4", 1.0);
  double s = glua_tbl_get_number(L, "s", 1.54);
  return emission_yield_lw_push(
    L, gkyl_emission_yield_furman_pivi_new(
         charge, deltahat_ts, Ehat_ts, t1, t2, t3, t4, s, vm_lw_use_gpu(L)
       )
  );
}

// EmissionYield.Schou.new { charge, intWall, a2, a3, a4, a5, nw }
static int
emission_yield_schou_lw_new(lua_State *L)
{
  double charge = glua_tbl_get_number(L, "charge", 1.0);
  double int_wall = glua_tbl_get_number(L, "intWall", 1.0);
  double a2 = glua_tbl_get_number(L, "a2", 0.0);
  double a3 = glua_tbl_get_number(L, "a3", 0.0);
  double a4 = glua_tbl_get_number(L, "a4", 0.0);
  double a5 = glua_tbl_get_number(L, "a5", 0.0);
  double nw = glua_tbl_get_number(L, "nw", 1.0);
  return emission_yield_lw_push(
    L, gkyl_emission_yield_schou_new(charge, int_wall, a2, a3, a4, a5, nw, vm_lw_use_gpu(L))
  );
}

// EmissionYield.SchouSRIM.new { charge, intWall, lorentzNorm, E0, tau, alpha, beta,
//   gaussNorm, gaussE0, gaussTau }
static int
emission_yield_schou_srim_lw_new(lua_State *L)
{
  double charge = glua_tbl_get_number(L, "charge", 1.0);
  double int_wall = glua_tbl_get_number(L, "intWall", 1.0);
  double lorentz_norm = glua_tbl_get_number(L, "lorentzNorm", 1.0);
  double E0 = glua_tbl_get_number(L, "E0", 1.0);
  double tau = glua_tbl_get_number(L, "tau", 1.0);
  double alpha = glua_tbl_get_number(L, "alpha", 1.0);
  double beta = glua_tbl_get_number(L, "beta", 1.0);
  double gauss_norm = glua_tbl_get_number(L, "gaussNorm", 1.0);
  double gauss_E0 = glua_tbl_get_number(L, "gaussE0", 1.0);
  double gauss_tau = glua_tbl_get_number(L, "gaussTau", 1.0);
  return emission_yield_lw_push(
    L, gkyl_emission_yield_schou_srim_new(
         charge, int_wall, lorentz_norm, E0, tau, alpha, beta, gauss_norm, gauss_E0, gauss_tau,
         vm_lw_use_gpu(L)
       )
  );
}

// EmissionYield.Constant.new { charge, delta }
static int
emission_yield_constant_lw_new(lua_State *L)
{
  double charge = glua_tbl_get_number(L, "charge", 1.0);
  double delta = glua_tbl_get_number(L, "delta", 0.0);
  return emission_yield_lw_push(
    L, gkyl_emission_yield_constant_new(charge, delta, vm_lw_use_gpu(L))
  );
}

static struct luaL_Reg emission_yield_furman_pivi_ctor[] = {
  {"new", emission_yield_furman_pivi_lw_new},
  {0, 0}
};
static struct luaL_Reg emission_yield_schou_ctor[] = {{"new", emission_yield_schou_lw_new}, {0, 0}};
static struct luaL_Reg emission_yield_schou_srim_ctor[] = {
  {"new", emission_yield_schou_srim_lw_new},
  {0, 0}
};
static struct luaL_Reg emission_yield_constant_ctor[] = {
  {"new", emission_yield_constant_lw_new},
  {0, 0}
};

// Elastic (backscattering) yields.

// EmissionElastic.FurmanPivi.new { charge, P1Inf, P1Hat, EHat, W, p }
static int
emission_elastic_furman_pivi_lw_new(lua_State *L)
{
  double charge = glua_tbl_get_number(L, "charge", 1.0);
  double P1_inf = glua_tbl_get_number(L, "P1Inf", 0.0);
  double P1_hat = glua_tbl_get_number(L, "P1Hat", 0.0);
  double E_hat = glua_tbl_get_number(L, "EHat", 0.0);
  double W = glua_tbl_get_number(L, "W", 1.0);
  double p = glua_tbl_get_number(L, "p", 1.0);
  return emission_elastic_lw_push(
    L, gkyl_emission_elastic_furman_pivi_new(charge, P1_inf, P1_hat, E_hat, W, p, vm_lw_use_gpu(L))
  );
}

// EmissionElastic.Cazaux.new { charge, EF, phi }
static int
emission_elastic_cazaux_lw_new(lua_State *L)
{
  double charge = glua_tbl_get_number(L, "charge", 1.0);
  double E_f = glua_tbl_get_number(L, "EF", 1.0);
  double phi = glua_tbl_get_number(L, "phi", 1.0);
  return emission_elastic_lw_push(
    L, gkyl_emission_elastic_cazaux_new(charge, E_f, phi, vm_lw_use_gpu(L))
  );
}

// EmissionElastic.Constant.new { charge, delta }
static int
emission_elastic_constant_lw_new(lua_State *L)
{
  double charge = glua_tbl_get_number(L, "charge", 1.0);
  double delta = glua_tbl_get_number(L, "delta", 0.0);
  return emission_elastic_lw_push(
    L, gkyl_emission_elastic_constant_new(charge, delta, vm_lw_use_gpu(L))
  );
}

static struct luaL_Reg emission_elastic_furman_pivi_ctor[] = {
  {"new", emission_elastic_furman_pivi_lw_new},
  {0, 0}
};
static struct luaL_Reg emission_elastic_cazaux_ctor[] = {
  {"new", emission_elastic_cazaux_lw_new},
  {0, 0}
};
static struct luaL_Reg emission_elastic_constant_ctor[] = {
  {"new", emission_elastic_constant_lw_new},
  {0, 0}
};

// Read the impacting species names of an emission table into in_species (none if absent).
static int
emission_read_in_species(lua_State *L, char in_species[][128])
{
  int num_species = 0;
  with_lua_tbl_tbl(L, "inSpecies")
  {
    num_species = glua_objlen(L);
    for (int i = 0; i < num_species; ++i) {
      const char *nm = glua_tbl_iget_string(L, i + 1, "");
      strcpy(in_species[i], nm);
    }
  }
  return num_species;
}

// Read the impacting species names of a material preset, which needs at least one.
static int
emission_in_species(lua_State *L, char in_species[][128])
{
  int num_species = emission_read_in_species(L, in_species);
  if (num_species == 0) {
    luaL_error(L, "Emission \"inSpecies\" (the impacting species) not specified!");
  }
  return num_species;
}

// Emission.new {
//   tBound = 0.0, -- time over which the emission is ramped up from zero
//   inSpecies = { "elc" }, -- impacting species, one spectrum and yield per species
//   spectrum = { spectrum_model }, yield = { yield_model },
//   elastic = elastic_model, -- optional
// }
// inSpecies may be absent when the elastic model is given (elastic backscattering only).
static int
emission_lw_new(lua_State *L)
{
  double t_bound = glua_tbl_get_number(L, "tBound", 0.0);
  char in_species[GKYL_MAX_SPECIES][128];
  int num_species = emission_read_in_species(L, in_species);

  struct gkyl_emission_spectrum_model *spectrum_model[GKYL_MAX_SPECIES] = {0};
  struct gkyl_emission_yield_model *yield_model[GKYL_MAX_SPECIES] = {0};
  struct gkyl_emission_elastic_model *elastic_model = 0;

  int num_spectrum = 0, num_yield = 0;
  with_lua_tbl_tbl(L, "spectrum")
  {
    num_spectrum = glua_objlen(L);
    for (int i = 0; i < num_spectrum && i < GKYL_MAX_SPECIES; ++i) {
      lua_rawgeti(L, -1, i + 1);
      if (lua_isuserdata(L, -1)) {
        spectrum_model[i] = emission_spectrum_get(L);
      }
      lua_pop(L, 1);
    }
  }
  with_lua_tbl_tbl(L, "yield")
  {
    num_yield = glua_objlen(L);
    for (int i = 0; i < num_yield && i < GKYL_MAX_SPECIES; ++i) {
      lua_rawgeti(L, -1, i + 1);
      if (lua_isuserdata(L, -1)) {
        yield_model[i] = emission_yield_get(L);
      }
      lua_pop(L, 1);
    }
  }
  if (num_spectrum != num_species || num_yield != num_species) {
    return luaL_error(
      L, "Emission needs one \"spectrum\" and one \"yield\" model per impacting species!"
    );
  }
  for (int i = 0; i < num_species; ++i) {
    if (!spectrum_model[i] || !yield_model[i]) {
      return luaL_error(L, "Emission \"spectrum\"/\"yield\" entry %d is not a model object!", i + 1);
    }
  }
  bool elastic = false;
  with_lua_tbl_key(L, "elastic")
  {
    elastic_model = emission_elastic_get(L);
    elastic = true;
  }
  if (num_species == 0 && !elastic) {
    return luaL_error(
      L, "Emission needs impacting species (\"inSpecies\") or an \"elastic\" model!"
    );
  }

  return emission_lw_push(
    L, gkyl_bc_emission_new(
         num_species, t_bound, elastic, spectrum_model, yield_model, elastic_model, in_species
       )
  );
}

// Material presets (physical units, parameters in eV): Emission.Copper.new { tBound, inSpecies }
// and likewise LithiumOxidized, LithiumClean (electron impact) and IonImpactCopper.
static int
emission_copper_lw_new(lua_State *L)
{
  double t_bound = glua_tbl_get_number(L, "tBound", 0.0);
  char in_species[GKYL_MAX_SPECIES][128];
  int num_species = emission_in_species(L, in_species);
  return emission_lw_push(
    L, gkyl_bc_emission_secondary_electron_copper_new(
         num_species, t_bound, in_species, vm_lw_use_gpu(L)
       )
  );
}

static int
emission_lithium_oxidized_lw_new(lua_State *L)
{
  double t_bound = glua_tbl_get_number(L, "tBound", 0.0);
  char in_species[GKYL_MAX_SPECIES][128];
  int num_species = emission_in_species(L, in_species);
  return emission_lw_push(
    L, gkyl_bc_emission_secondary_electron_lithium_oxidized_new(
         num_species, t_bound, in_species, vm_lw_use_gpu(L)
       )
  );
}

static int
emission_lithium_clean_lw_new(lua_State *L)
{
  double t_bound = glua_tbl_get_number(L, "tBound", 0.0);
  char in_species[GKYL_MAX_SPECIES][128];
  int num_species = emission_in_species(L, in_species);
  return emission_lw_push(
    L, gkyl_bc_emission_secondary_electron_lithium_clean_new(
         num_species, t_bound, in_species, vm_lw_use_gpu(L)
       )
  );
}

static int
emission_ion_impact_copper_lw_new(lua_State *L)
{
  double t_bound = glua_tbl_get_number(L, "tBound", 0.0);
  char in_species[GKYL_MAX_SPECIES][128];
  int num_species = emission_in_species(L, in_species);
  return emission_lw_push(
    L, gkyl_bc_emission_ion_impact_copper_new(num_species, t_bound, in_species, vm_lw_use_gpu(L))
  );
}

static struct luaL_Reg emission_ctor[] = {{"new", emission_lw_new}, {0, 0}};
static struct luaL_Reg emission_copper_ctor[] = {{"new", emission_copper_lw_new}, {0, 0}};
static struct luaL_Reg emission_lithium_oxidized_ctor[] = {
  {"new", emission_lithium_oxidized_lw_new},
  {0, 0}
};
static struct luaL_Reg emission_lithium_clean_ctor[] = {
  {"new", emission_lithium_clean_lw_new},
  {0, 0}
};
static struct luaL_Reg emission_ion_impact_copper_ctor[] = {
  {"new", emission_ion_impact_copper_lw_new},
  {0, 0}
};

// Register and load all emission objects.
static void
emission_openlibs(lua_State *L)
{
  luaL_newmetatable(L, VLASOV_EMISSION_SPECTRUM_METATABLE_NM);
  lua_pushstring(L, "__gc");
  lua_pushcfunction(L, emission_spectrum_lw_gc);
  lua_settable(L, -3);
  luaL_register(
    L, "G0.Vlasov.EmissionSpectrum.ChungEverhart", emission_spectrum_chung_everhart_ctor
  );
  luaL_register(L, "G0.Vlasov.EmissionSpectrum.Gaussian", emission_spectrum_gaussian_ctor);
  luaL_register(L, "G0.Vlasov.EmissionSpectrum.Maxwellian", emission_spectrum_maxwellian_ctor);

  luaL_newmetatable(L, VLASOV_EMISSION_YIELD_METATABLE_NM);
  lua_pushstring(L, "__gc");
  lua_pushcfunction(L, emission_yield_lw_gc);
  lua_settable(L, -3);
  luaL_register(L, "G0.Vlasov.EmissionYield.FurmanPivi", emission_yield_furman_pivi_ctor);
  luaL_register(L, "G0.Vlasov.EmissionYield.Schou", emission_yield_schou_ctor);
  luaL_register(L, "G0.Vlasov.EmissionYield.SchouSRIM", emission_yield_schou_srim_ctor);
  luaL_register(L, "G0.Vlasov.EmissionYield.Constant", emission_yield_constant_ctor);

  luaL_newmetatable(L, VLASOV_EMISSION_ELASTIC_METATABLE_NM);
  lua_pushstring(L, "__gc");
  lua_pushcfunction(L, emission_elastic_lw_gc);
  lua_settable(L, -3);
  luaL_register(L, "G0.Vlasov.EmissionElastic.FurmanPivi", emission_elastic_furman_pivi_ctor);
  luaL_register(L, "G0.Vlasov.EmissionElastic.Cazaux", emission_elastic_cazaux_ctor);
  luaL_register(L, "G0.Vlasov.EmissionElastic.Constant", emission_elastic_constant_ctor);

  luaL_newmetatable(L, VLASOV_EMISSION_METATABLE_NM);
  lua_pushstring(L, "__gc");
  lua_pushcfunction(L, emission_lw_gc);
  lua_settable(L, -3);
  luaL_register(L, "G0.Vlasov.Emission", emission_ctor);
  luaL_register(L, "G0.Vlasov.Emission.Copper", emission_copper_ctor);
  luaL_register(L, "G0.Vlasov.Emission.LithiumOxidized", emission_lithium_oxidized_ctor);
  luaL_register(L, "G0.Vlasov.Emission.LithiumClean", emission_lithium_clean_ctor);
  luaL_register(L, "G0.Vlasov.Emission.IonImpactCopper", emission_ion_impact_copper_ctor);
}

// Create top-level App object.
static int
vm_app_new(lua_State *L)
{
  struct vlasov_app_lw *app_lw = gkyl_malloc(sizeof(*app_lw));
  app_lw->max_ctx = GKYL_MAX_SPECIES *
                      (sizeof(struct vlasov_species_lw) + sizeof(struct vlasov_fluid_species_lw) +
                       sizeof(struct vlasov_pkpm_species_lw)) /
                      sizeof(struct lua_func_ctx) +
                    sizeof(struct vlasov_field_lw) / sizeof(struct lua_func_ctx);
  app_lw->ctx_pool = gkyl_malloc(sizeof(struct lua_func_ctx[app_lw->max_ctx]));
  app_lw->num_ctx = 0;

  // The output prefix to use is stored in the global
  // GKYL_OUT_PREFIX. If this is not found then "g0-vlasov" is used.
  const char *sim_name = "g0-vlasov";

  with_lua_global(L, "GKYL_OUT_PREFIX")
  {
    if (lua_isstring(L, -1)) {
      sim_name = lua_tostring(L, -1);
    }
  }

  // Initialize app using table inputs (table is on top of stack).

  app_lw->t_start = glua_tbl_get_number(L, "tStart", 0.0);
  app_lw->t_end = glua_tbl_get_number(L, "tEnd", 1.0);
  app_lw->num_frames = glua_tbl_get_integer(L, "nFrame", 1);
  app_lw->field_energy_calcs = glua_tbl_get_integer(L, "fieldEnergyCalcs", INT_MAX);
  app_lw->integrated_L2_f_calcs = glua_tbl_get_integer(L, "integratedL2fCalcs", INT_MAX);
  app_lw->integrated_mom_calcs = glua_tbl_get_integer(L, "integratedMomentCalcs", INT_MAX);
  app_lw->dt_failure_tol = glua_tbl_get_number(L, "dtFailureTol", 1.0e-4);
  app_lw->num_failures_max = glua_tbl_get_integer(L, "numFailuresMax", 20);

  // Neural-network options (PKPM species): one table. Without it no network is trained or tested.
  struct gkyl_vlasov_nn nn = {
    .train_ab_initio = true,
    .nn_width = 256,
    .nn_depth = 5,
    .num_trains = INT_MAX,
    .num_nn_writes = 1,
    .num_tests = 1,
  };
  with_lua_tbl_tbl(L, "neuralNet")
  {
    nn.train_nn = glua_tbl_get_bool(L, "trainNN", false);
    nn.train_ab_initio = glua_tbl_get_bool(L, "trainAbInitio", true);
    nn.nn_width = glua_tbl_get_integer(L, "NNWidth", 256);
    nn.nn_depth = glua_tbl_get_integer(L, "NNDepth", 5);
    strcpy(nn.train_nn_file, glua_tbl_get_string(L, "trainNNFile", ""));
    nn.num_trains = glua_tbl_get_integer(L, "numTrains", INT_MAX);
    nn.num_nn_writes = glua_tbl_get_integer(L, "numNNWrites", 1);

    with_lua_tbl_tbl(L, "inputMoms")
    {
      nn.num_input_moms = glua_objlen(L);
      assert(nn.num_input_moms <= GKYL_VLASOV_NN_MAX_MOMS);

      for (int i = 0; i < nn.num_input_moms; i++) {
        // Indices are off by 1 between Lua and C.
        nn.input_moms[i] = glua_tbl_iget_integer(L, i + 1, 0) - 1;
      }
    }

    with_lua_tbl_tbl(L, "outputMoms")
    {
      nn.num_output_moms = glua_objlen(L);
      assert(nn.num_output_moms <= GKYL_VLASOV_NN_MAX_MOMS);

      for (int i = 0; i < nn.num_output_moms; i++) {
        // Indices are off by 1 between Lua and C.
        nn.output_moms[i] = glua_tbl_iget_integer(L, i + 1, 0) - 1;
      }
    }

    nn.test_nn = glua_tbl_get_bool(L, "testNN", false);
    strcpy(nn.test_nn_file, glua_tbl_get_string(L, "testNNFile", ""));
    nn.num_tests = glua_tbl_get_integer(L, "numTests", 1);
  }
  app_lw->nn = nn;

  struct gkyl_vm vm = {}; // Input table for app.
  vm.nn = nn;

  strcpy(vm.name, sim_name);

  int cdim = 0;
  with_lua_tbl_tbl(L, "cells")
  {
    vm.cdim = cdim = glua_objlen(L);

    for (int d = 0; d < cdim; d++) {
      vm.cells[d] = glua_tbl_iget_integer(L, d + 1, 0);
    }
  }
  if (cdim == 0) {
    return luaL_error(L, "App must define a non-empty \"cells\" table!");
  }
  for (int d = 0; d < cdim; d++) {
    if (vm.cells[d] < 1) {
      return luaL_error(L, "App \"cells[%d]\" must be > 0 (got %d)", d + 1, vm.cells[d]);
    }
  }

  int cuts[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; d++) {
    cuts[d] = 1;
  }

  with_lua_tbl_tbl(L, "decompCuts")
  {
    int ncuts = glua_objlen(L);

    for (int d = 0; d < ncuts; d++) {
      cuts[d] = glua_tbl_iget_integer(L, d + 1, 0);
    }
  }

  with_lua_tbl_tbl(L, "lower")
  {
    for (int d = 0; d < cdim; d++) {
      vm.lower[d] = glua_tbl_iget_number(L, d + 1, 0);
    }
  }

  with_lua_tbl_tbl(L, "upper")
  {
    for (int d = 0; d < cdim; d++) {
      vm.upper[d] = glua_tbl_iget_number(L, d + 1, 0);
    }
  }

  // Geometry of the app: chart, mapping and topology of the grid.
  const char *retired_keys[3] = {"mapc2p", "mapc2pPos", "periodicDirs"};
  for (int k = 0; k < 3; ++k) {
    if (glua_tbl_has_key(L, retired_keys[k])) {
      return luaL_error(
        L,
        "App: \"%s\" is not an input of the app; the mapping and the topology (the periodic "
        "directions) are in its \"geometry\" (Vlasov.Geometry.new)!",
        retired_keys[k]
      );
    }
  }
  struct vlasov_geometry_lw *geometry_lw = 0;
  with_lua_tbl_key(L, "geometry")
  {
    if (lua_type(L, -1) == LUA_TUSERDATA) {
      struct vlasov_geometry_lw *glw = lua_touserdata(L, -1);
      if (glw->magic == VLASOV_GEOMETRY_DEFAULT) {
        geometry_lw = glw;
      }
    }
  }
  if (!geometry_lw) {
    return luaL_error(
      L, "App: \"geometry\" is needed (Vlasov.Geometry.new { topology = { ... } })!"
    );
  }
  if (geometry_lw->num_topology_dirs != cdim) {
    return luaL_error(
      L, "App: the topology of the geometry lists %d directions and the grid has %d!",
      geometry_lw->num_topology_dirs, cdim
    );
  }
  vm.geometry.chart = geometry_lw->chart;
  vm.geometry.spheroidal_parameter = geometry_lw->spheroidal_parameter;
  for (int c = 0; c < 3; c++) {
    vm.geometry.coordinates[c] = geometry_lw->coordinates[c];
    vm.geometry.is_held[c] = geometry_lw->is_held[c];
    vm.geometry.held[c] = geometry_lw->held[c];
  }
  for (int d = 0; d < cdim; d++) {
    vm.geometry.topology[d] = geometry_lw->topology[d];
  }

  // Per-direction non-uniform configuration-space mapping: the mapping of the (scalar)
  // computational coordinate of each direction that has one. The other directions use the
  // identity map.
  for (int d = 0; d < cdim; d++) {
    app_lw->has_mapc2p_pos_func[d] = geometry_lw->mapc2p_pos_ref[d] != LUA_NOREF;
    if (app_lw->has_mapc2p_pos_func[d]) {
      app_lw->mapc2p_pos_func_ctx[d] = (struct lua_func_ctx){
        .func_ref = geometry_lw->mapc2p_pos_ref[d],
        .ndim = 1, // per-direction map: one (scalar) computational coordinate
        .nret = 1,
        .L = L,
      };
      vm.geometry.mapc2p_pos[d].mapc2p_pos_func = gkyl_lw_eval_cb;
      vm.geometry.mapc2p_pos[d].mapc2p_pos_ctx = &app_lw->mapc2p_pos_func_ctx[d];
    }
  }

  // mapc2p function.
  vm.geometry.c2p_ctx = 0;
  vm.geometry.mapc2p = 0;
  if (geometry_lw->mapc2p_ref != LUA_NOREF) {
    app_lw->mapc2p_ctx = (struct lua_func_ctx){
      .func_ref = geometry_lw->mapc2p_ref,
      .ndim = cdim,
      .nret = cdim,
      .L = L,
    };
    vm.geometry.mapc2p = gkyl_lw_eval_cb;
    vm.geometry.c2p_ctx = &app_lw->mapc2p_ctx;
  }

  // Spacetime of the app.
  with_lua_tbl_key(L, "spacetime")
  {
    if (lua_type(L, -1) == LUA_TUSERDATA) {
      struct vlasov_spacetime_lw *slw = lua_touserdata(L, -1);
      if (slw->magic == VLASOV_SPACETIME_DEFAULT) {
        vm.spacetime = slw->vlasov_spacetime;
      }
    }
  }

  vm.cfl_frac = glua_tbl_get_number(L, "cflFrac", 0.95);
  vm.poly_order = glua_tbl_get_integer(L, "polyOrder", 1);

  vm.basis_type = get_basis_type(glua_tbl_get_string(L, "basis", "serendipity"));

  // Set all geom input.
  with_lua_tbl_key(L, "geom")
  {
    if (lua_type(L, -1) == LUA_TUSERDATA) {
      struct vlasov_geom_lw *glw = lua_touserdata(L, -1);

      if (glw->magic == VLASOV_GEOM_DEFAULT) {
        vm.geom = glw->vlasov_geom;
      }
    }
  }

  struct vlasov_species_lw *species[GKYL_MAX_SPECIES];

  // Set all species input.
  int num_kinetic_species = get_species_inp(L, species);

  // Need to sort the species[] array by name of the species before
  // proceeding as there is no way to ensure that all cores loop over
  // Lua tables in the same order.
  qsort(species, num_kinetic_species, sizeof(struct vlasov_species_lw *), species_compare_func);

  for (int s = 0; s < num_kinetic_species; s++) {
    vm.species[s].type = GKYL_SPECIES_VLASOV;
    vm.species[s].kinetic = species[s]->vm_species;
    strcpy(vm.species[s].name, species[s]->name);
    vm.species[s].charge = species[s]->charge;
    vm.species[s].mass = species[s]->mass;
    vm.vdim = species[s]->vdim;

    for (int i = 0; i < species[s]->vdim; i++) {
      if (species[s]->has_mapc2p_vel_func[i]) {
        vm.species[s].kinetic.mapc2p_vel[i].mapc2p_vel_func = gkyl_lw_eval_cb;
        // Per-direction map: the velocity map evaluates it on a 1D grid with a
        // one-component coordinate, so the callback must read a single input.
        vm.species[s].kinetic.mapc2p_vel[i].mapc2p_vel_ctx =
          vm_app_ctx(app_lw, &species[s]->mapc2p_vel_func_ref[i], 1);
      }
    }

    if (species[s]->has_cov_tangent_basis_func) {
      vm.species[s].kinetic.cov_tangent_basis = gkyl_lw_eval_cb;
      vm.species[s].kinetic.cov_tangent_basis_ctx =
        vm_app_ctx(app_lw, &species[s]->cov_tangent_basis_func_ref, cdim);
    }

    if (species[s]->has_triad_basis_func) {
      vm.species[s].kinetic.triad_basis = gkyl_lw_eval_cb;
      vm.species[s].kinetic.triad_basis_ctx =
        vm_app_ctx(app_lw, &species[s]->triad_basis_func_ref, cdim);
    }

    if (species[s]->has_triad_basis_gradient_func) {
      vm.species[s].kinetic.triad_basis_gradient = gkyl_lw_eval_cb;
      vm.species[s].kinetic.triad_basis_gradient_ctx =
        vm_app_ctx(app_lw, &species[s]->triad_basis_gradient_func_ref, cdim);
    }

    if (species[s]->has_vierbein_func) {
      vm.species[s].kinetic.vierbein = gkyl_lw_eval_cb;
      vm.species[s].kinetic.vierbein_ctx = vm_app_ctx(app_lw, &species[s]->vierbein_func_ref, cdim);
    }

    if (species[s]->has_vierbein_gradient_func) {
      vm.species[s].kinetic.vierbein_gradient = gkyl_lw_eval_cb;
      vm.species[s].kinetic.vierbein_gradient_ctx =
        vm_app_ctx(app_lw, &species[s]->vierbein_gradient_func_ref, cdim);
    }

    if (species[s]->has_hamiltonian_func) {
      vm.species[s].kinetic.hamil = gkyl_lw_eval_cb;
      vm.species[s].kinetic.hamil_ctx =
        vm_app_ctx(app_lw, &species[s]->hamiltonian_func_ref, cdim + species[s]->vdim);
    }

    if (species[s]->has_metric_func) {
      vm.species[s].kinetic.h_ij = gkyl_lw_eval_cb;
      vm.species[s].kinetic.h_ij_ctx = vm_app_ctx(app_lw, &species[s]->metric_func_ref, cdim);
    }

    if (species[s]->has_inverse_metric_func) {
      vm.species[s].kinetic.h_ij_inv = gkyl_lw_eval_cb;
      vm.species[s].kinetic.h_ij_inv_ctx =
        vm_app_ctx(app_lw, &species[s]->inverse_metric_func_ref, cdim);
    }

    if (species[s]->has_metric_determinant_func) {
      vm.species[s].kinetic.det_h = gkyl_lw_eval_cb;
      vm.species[s].kinetic.det_h_ctx =
        vm_app_ctx(app_lw, &species[s]->metric_determinant_func_ref, cdim);
    }

    vm.species[s].kinetic.use_extended_hamil_def = species[s]->use_extended_hamil_def;
    if (species[s]->has_background_flows_func && species[s]->has_effective_potential_func) {
      vm.species[s].kinetic.use_extended_hamil_def = true;
      vm.species[s].kinetic.background_flows = gkyl_lw_eval_cb;
      vm.species[s].kinetic.background_flows_ctx =
        vm_app_ctx(app_lw, &species[s]->background_flows_func_ref, cdim);
      vm.species[s].kinetic.effective_potential = gkyl_lw_eval_cb;
      vm.species[s].kinetic.effective_potential_ctx =
        vm_app_ctx(app_lw, &species[s]->effective_potential_func_ref, cdim);
    }

    vm.species[s].kinetic.num_init = species[s]->num_init;
    for (int i = 0; i < species[s]->num_init; i++) {
      vm.species[s].kinetic.projection[i].proj_id = species[s]->proj_id[i];

      if (species[s]->has_init_func[i]) {
        vm.species[s].kinetic.projection[i].func = gkyl_lw_eval_cb;
        vm.species[s].kinetic.projection[i].ctx_func =
          vm_app_ctx(app_lw, &species[s]->init_func_ref[i], cdim + species[s]->vdim);
      }

      if (species[s]->has_density_init_func[i]) {
        vm.species[s].kinetic.projection[i].density = gkyl_lw_eval_cb;
        vm.species[s].kinetic.projection[i].ctx_density =
          vm_app_ctx(app_lw, &species[s]->density_init_func_ref[i], cdim);
      }

      if (species[s]->has_V_drift_init_func[i]) {
        vm.species[s].kinetic.projection[i].V_drift = gkyl_lw_eval_cb;
        vm.species[s].kinetic.projection[i].ctx_V_drift =
          vm_app_ctx(app_lw, &species[s]->V_drift_init_func_ref[i], cdim);
      }

      if (species[s]->has_temp_init_func[i]) {
        vm.species[s].kinetic.projection[i].temp = gkyl_lw_eval_cb;
        vm.species[s].kinetic.projection[i].ctx_temp =
          vm_app_ctx(app_lw, &species[s]->temp_init_func_ref[i], cdim);
      }

      vm.species[s].kinetic.projection[i].correct_all_moms = species[s]->correct_all_moms[i];
      vm.species[s].kinetic.projection[i].iter_eps = species[s]->iter_eps[i];
      vm.species[s].kinetic.projection[i].max_iter = species[s]->max_iter[i];
      vm.species[s].kinetic.projection[i].use_last_converged = species[s]->use_last_converged[i];
    }

    if (species[s]->background.is_set) {
      vm_lw_projection_set(
        app_lw, &species[s]->background, cdim, cdim + species[s]->vdim,
        &vm.species[s].kinetic.background
      );
    }

    vm.species[s].kinetic.collisions.collision_id = species[s]->collision_id;
    vm.species[s].kinetic.collisions.nu_frac = species[s]->nu_frac;
    vm.species[s].kinetic.collisions.write_coll_diagnostics = species[s]->write_coll_diagnostics;
    if (species[s]->has_self_nu_func) {
      vm.species[s].kinetic.collisions.self_nu = gkyl_lw_eval_cb;
      vm.species[s].kinetic.collisions.self_nu_ctx =
        vm_app_ctx(app_lw, &species[s]->self_nu_func_ref, cdim);
    }

    vm.species[s].kinetic.collisions.num_cross_collisions = species[s]->num_cross_collisions;
    for (int i = 0; i < species[s]->num_cross_collisions; i++) {
      strcpy(vm.species[s].kinetic.collisions.collide_with[i], species[s]->collide_with[i]);
      if (species[s]->has_cross_nu_func[i]) {
        vm.species[s].kinetic.collisions.cross_nu[i] = gkyl_lw_eval_cb;
        vm.species[s].kinetic.collisions.cross_nu_ctx[i] =
          vm_app_ctx(app_lw, &species[s]->cross_nu_func_ref[i], cdim);
      }
    }
    vm.species[s].kinetic.collisions.den_ref = species[s]->den_ref;
    vm.species[s].kinetic.collisions.temp_ref = species[s]->temp_ref;
    vm.species[s].kinetic.collisions.hbar = species[s]->hbar;
    vm.species[s].kinetic.collisions.eps0 = species[s]->eps0;
    vm.species[s].kinetic.collisions.fixed_temp_relax = species[s]->fixed_temp_relax;
    vm.species[s].kinetic.collisions.is_implicit = species[s]->is_implicit;

    vm.species[s].kinetic.correct.correct_all_moms = species[s]->lte_correct_all_moms;
    vm.species[s].kinetic.correct.iter_eps = species[s]->lte_iter_eps;
    vm.species[s].kinetic.correct.max_iter = species[s]->lte_max_iter;
    vm.species[s].kinetic.correct.use_last_converged = species[s]->lte_use_last_converged;
    vm.species[s].kinetic.correct.output_f_lte = species[s]->output_f_lte;

    vm.species[s].kinetic.source.source_id = species[s]->source_id;

    vm.species[s].kinetic.source.source_length = species[s]->source_length;
    strcpy(vm.species[s].kinetic.source.source_species, species[s]->source_species);

    vm.species[s].kinetic.source.num_cross_source = species[s]->num_cross_source;
    for (int i = 0; i < species[s]->num_cross_source; i++) {
      strcpy(vm.species[s].kinetic.source.source_with[i], species[s]->source_with[i]);
      vm.species[s].kinetic.source.source_with_v_thresh[i] = species[s]->source_with_v_thresh[i];
      vm.species[s].kinetic.source.source_with_f_thresh[i] = species[s]->source_with_f_thresh[i];
      vm.species[s].kinetic.source.source_with_upper_half[i] =
        species[s]->source_with_upper_half[i];
      vm.species[s].kinetic.source.source_with_proj[i] = species[s]->source_with_proj[i];
    }
    vm.species[s].kinetic.source.write_source = species[s]->write_source;
    vm.species[s].kinetic.source.evolve_source = species[s]->evolve_source;
    vm.species[s].kinetic.source.filter = species[s]->filter;
    vm.species[s].kinetic.source.num_filters = species[s]->num_filters;

    vm.species[s].kinetic.source.num_sources = species[s]->num_sources;
    for (int i = 0; i < species[s]->num_sources; i++) {
      vm.species[s].kinetic.source.projection[i].proj_id = species[s]->source_proj_id[i];

      if (species[s]->source_has_init_func[i]) {
        vm.species[s].kinetic.source.projection[i].func = gkyl_lw_eval_cb;
        vm.species[s].kinetic.source.projection[i].ctx_func =
          vm_app_ctx(app_lw, &species[s]->source_init_func_ref[i], cdim + species[s]->vdim);
      }

      if (species[s]->source_has_density_init_func[i]) {
        vm.species[s].kinetic.source.projection[i].density = gkyl_lw_eval_cb;
        vm.species[s].kinetic.source.projection[i].ctx_density =
          vm_app_ctx(app_lw, &species[s]->source_density_init_func_ref[i], cdim);
      }

      if (species[s]->source_has_V_drift_init_func[i]) {
        vm.species[s].kinetic.source.projection[i].V_drift = gkyl_lw_eval_cb;
        vm.species[s].kinetic.source.projection[i].ctx_V_drift =
          vm_app_ctx(app_lw, &species[s]->source_V_drift_init_func_ref[i], cdim);
      }

      if (species[s]->source_has_temp_init_func[i]) {
        vm.species[s].kinetic.source.projection[i].temp = gkyl_lw_eval_cb;
        vm.species[s].kinetic.source.projection[i].ctx_temp =
          vm_app_ctx(app_lw, &species[s]->source_temp_init_func_ref[i], cdim);
      }

      vm.species[s].kinetic.source.projection[i].correct_all_moms =
        species[s]->source_correct_all_moms[i];
      vm.species[s].kinetic.source.projection[i].iter_eps = species[s]->source_iter_eps[i];
      vm.species[s].kinetic.source.projection[i].max_iter = species[s]->source_max_iter[i];
      vm.species[s].kinetic.source.projection[i].use_last_converged =
        species[s]->source_use_last_converged[i];
    }

    vm.species[s].kinetic.radiation.radiation_id = species[s]->radiation_id;
    vm.species[s].kinetic.radiation.t_cool = species[s]->t_cool;
    vm.species[s].kinetic.radiation.p0 = species[s]->p0;

    if (species[s]->has_app_accel_func) {
      vm.species[s].kinetic.app_accel = gkyl_lw_eval_cb;
      vm.species[s].kinetic.app_accel_ctx =
        vm_app_ctx(app_lw, &species[s]->app_accel_func_ref, cdim);

      vm.species[s].kinetic.app_accel_evolve = species[s]->evolve_app_accel;
    }

    if (species[s]->has_source_bgk) {
      vm.species[s].kinetic.source_bgk = (struct gkyl_vlasov_source_bgk){
        .source_bgk_id = GKYL_SOURCE_BGK_HEATING,
        .rate_profile = gkyl_lw_eval_cb,
        .rate_profile_ctx = vm_app_ctx(app_lw, &species[s]->source_bgk_rate_func_ref, cdim),
        .temp_shape = gkyl_lw_eval_cb,
        .temp_shape_ctx = vm_app_ctx(app_lw, &species[s]->source_bgk_temp_func_ref, cdim),
        .is_implicit = species[s]->source_bgk_is_implicit,
      };
    }
  }

  struct vlasov_fluid_species_lw *fluid_species[GKYL_MAX_SPECIES];

  // Set all fluid species input.
  int num_fluid_species = get_fluid_species_inp(L, fluid_species);
  // Kinetic and fluid species share vm.species[]; check the combined count.
  if (num_kinetic_species + num_fluid_species > GKYL_MAX_SPECIES) {
    return luaL_error(
      L, "Too many species: %d kinetic + %d fluid exceeds GKYL_MAX_SPECIES (%d)!",
      num_kinetic_species, num_fluid_species, GKYL_MAX_SPECIES
    );
  }
  vm.num_species = num_kinetic_species + num_fluid_species;

  // Need to sort the fluid_species[] array by name of the fluid species before
  // proceeding as there is no way to ensure that all cores loop over
  // Lua tables in the same order.
  qsort(
    fluid_species, num_fluid_species, sizeof(struct vlasov_fluid_species_lw *),
    fluid_species_compare_func
  );

  for (int s = 0; s < num_fluid_species; s++) {
    vm.species[num_kinetic_species + s].type = GKYL_SPECIES_FLUID;
    vm.species[num_kinetic_species + s].fluid = fluid_species[s]->vlasov_fluid_species;
    strcpy(vm.species[num_kinetic_species + s].name, fluid_species[s]->name);
    vm.species[num_kinetic_species + s].charge = fluid_species[s]->charge;
    vm.species[num_kinetic_species + s].mass = fluid_species[s]->mass;

    vm.species[num_kinetic_species + s].fluid.init = gkyl_lw_eval_cb;
    vm.species[num_kinetic_species + s].fluid.ctx =
      vm_app_ctx(app_lw, &fluid_species[s]->init_ctx, cdim);
    if (fluid_species[s]->has_background_func) {
      vm.species[num_kinetic_species + s].fluid.background = gkyl_lw_eval_cb;
      vm.species[num_kinetic_species + s].fluid.background_ctx =
        vm_app_ctx(app_lw, &fluid_species[s]->background_ctx, cdim);
    }

    if (fluid_species[s]->has_app_advect_func) {
      vm.species[num_kinetic_species + s].fluid.advection.velocity = gkyl_lw_eval_cb;
      vm.species[num_kinetic_species + s].fluid.advection.velocity_ctx =
        vm_app_ctx(app_lw, &fluid_species[s]->app_advect_func_ref, cdim);
    }

    if (fluid_species[s]->has_n0_func) {
      vm.species[num_kinetic_species + s].fluid.can_pb_n0 = gkyl_lw_eval_cb;
      vm.species[num_kinetic_species + s].fluid.can_pb_n0_ctx =
        vm_app_ctx(app_lw, &fluid_species[s]->n0_func_ref, cdim);
    }

    if (fluid_species[s]->has_app_accel_func) {
      vm.species[num_kinetic_species + s].fluid.app_accel = gkyl_lw_eval_cb;
      vm.species[num_kinetic_species + s].fluid.app_accel_ctx =
        vm_app_ctx(app_lw, &fluid_species[s]->app_accel_func_ref, cdim);
      vm.species[num_kinetic_species + s].fluid.app_accel_evolve =
        fluid_species[s]->evolve_app_accel;
    }

    if (fluid_species[s]->has_diffusion_func) {
      vm.species[num_kinetic_species + s].fluid.diffusion.Dij = gkyl_lw_eval_cb;
      struct lua_func_ctx *dij_ctx =
        vm_app_ctx(app_lw, &fluid_species[s]->diffusion_func_ref, cdim);
      dij_ctx->nret = cdim == 2 ? 3 : 6; // symmetric diffusion tensor components
      vm.species[num_kinetic_species + s].fluid.diffusion.Dij_ctx = dij_ctx;
    }

    struct gkyl_vlasov_collisions *coll = &vm.species[num_kinetic_species + s].fluid.collisions;
    for (int i = 0; i < coll->num_cross_collisions; i++) {
      if (fluid_species[s]->has_cross_nu_func[i]) {
        coll->cross_nu[i] = gkyl_lw_eval_cb;
        coll->cross_nu_ctx[i] = vm_app_ctx(app_lw, &fluid_species[s]->cross_nu_func_ref[i], cdim);
      }
    }

    struct gkyl_vlasov_fluid_source *fsrc = &vm.species[num_kinetic_species + s].fluid.source;
    for (int i = 0; i < fsrc->num_sources; i++) {
      if (fluid_species[s]->source_density_ref[i].func_ref != LUA_NOREF) {
        fsrc->projection[i].density = gkyl_lw_eval_cb;
        fsrc->projection[i].ctx_density =
          vm_app_ctx(app_lw, &fluid_species[s]->source_density_ref[i], cdim);
      }
      if (fluid_species[s]->source_temp_ref[i].func_ref != LUA_NOREF) {
        fsrc->projection[i].temp = gkyl_lw_eval_cb;
        fsrc->projection[i].ctx_temp =
          vm_app_ctx(app_lw, &fluid_species[s]->source_temp_ref[i], cdim);
      }
      if (fluid_species[s]->source_has_V_drift[i]) {
        fsrc->projection[i].V_drift = gkyl_lw_eval_cb;
        fsrc->projection[i].ctx_V_drift =
          vm_app_ctx(app_lw, &fluid_species[s]->source_V_drift_ref[i], cdim);
      }
    }

    if (fluid_species[s]->has_source_bgk) {
      struct gkyl_vlasov_source_bgk *sbgk = &vm.species[num_kinetic_species + s].fluid.source_bgk;
      sbgk->source_bgk_id = GKYL_SOURCE_BGK_HEATING;
      sbgk->rate_profile = gkyl_lw_eval_cb;
      sbgk->rate_profile_ctx = vm_app_ctx(app_lw, &fluid_species[s]->source_bgk_rate_ref, cdim);
      sbgk->temp_shape = gkyl_lw_eval_cb;
      sbgk->temp_shape_ctx = vm_app_ctx(app_lw, &fluid_species[s]->source_bgk_temp_ref, cdim);
    }
  }

  struct vlasov_pkpm_species_lw *pkpm_species[GKYL_MAX_SPECIES];

  // Set all PKPM species input: they follow the kinetic and the fluid species in vm.species[].
  int num_pkpm_species = get_pkpm_species_inp(L, pkpm_species);
  if (vm.num_species + num_pkpm_species > GKYL_MAX_SPECIES) {
    return luaL_error(
      L, "Too many species: %d kinetic and fluid + %d PKPM exceeds GKYL_MAX_SPECIES (%d)!",
      vm.num_species, num_pkpm_species, GKYL_MAX_SPECIES
    );
  }

  // Need to sort the pkpm_species[] array by name of the species before
  // proceeding as there is no way to ensure that all cores loop over
  // Lua tables in the same order.
  qsort(
    pkpm_species, num_pkpm_species, sizeof(struct vlasov_pkpm_species_lw *),
    pkpm_species_compare_func
  );

  for (int s = 0; s < num_pkpm_species; s++) {
    const struct vlasov_pkpm_species_lw *ps = pkpm_species[s];
    struct gkyl_vlasov_species *sp = &vm.species[vm.num_species + s];
    *sp = ps->pkpm_species;
    int pdim = cdim + ps->vdim;

    if (ps->has_dist_init_func) {
      sp->kinetic.projection[0].func = gkyl_lw_eval_cb;
      sp->kinetic.projection[0].ctx_func = vm_app_ctx(app_lw, &ps->dist_init_func_ref, pdim);
    }
    if (ps->has_fluid_init_func) {
      sp->fluid.init = gkyl_lw_eval_cb;
      sp->fluid.ctx = vm_app_ctx(app_lw, &ps->fluid_init_func_ref, cdim);
    }
    for (int i = 0; i < ps->vdim; i++) {
      if (ps->has_mapc2p_vel_func[i]) {
        sp->kinetic.mapc2p_vel[i].mapc2p_vel_func = gkyl_lw_eval_cb;
        // Per-direction map: the velocity map evaluates it on a 1D grid with a
        // one-component coordinate, so the callback must read a single input.
        sp->kinetic.mapc2p_vel[i].mapc2p_vel_ctx =
          vm_app_ctx(app_lw, &ps->mapc2p_vel_func_ref[i], 1);
      }
    }
    if (ps->dist_background.is_set) {
      vm_lw_projection_set(app_lw, &ps->dist_background, cdim, pdim, &sp->kinetic.background);
    }
    if (ps->has_fluid_background_func) {
      sp->fluid.background = gkyl_lw_eval_cb;
      sp->fluid.background_ctx = vm_app_ctx(app_lw, &ps->fluid_background_func_ref, cdim);
    }

    if (ps->has_applied_acceleration_func) {
      sp->fluid.app_accel = gkyl_lw_eval_cb;
      sp->fluid.app_accel_ctx = vm_app_ctx(app_lw, &ps->applied_acceleration_func_ref, cdim);
      sp->fluid.app_accel_evolve = ps->evolve_applied_acceleration;
    }

    sp->kinetic.collisions.collision_id = ps->collision_id;
    if (ps->has_self_nu_func) {
      sp->kinetic.collisions.self_nu = gkyl_lw_eval_cb;
      sp->kinetic.collisions.self_nu_ctx = vm_app_ctx(app_lw, &ps->self_nu_func_ref, cdim);
    }

    sp->kinetic.collisions.num_cross_collisions = ps->num_cross_collisions;
    for (int i = 0; i < ps->num_cross_collisions; i++) {
      strcpy(sp->kinetic.collisions.collide_with[i], ps->collide_with[i]);
      if (ps->has_cross_nu_func[i]) {
        sp->kinetic.collisions.cross_nu[i] = gkyl_lw_eval_cb;
        sp->kinetic.collisions.cross_nu_ctx[i] =
          vm_app_ctx(app_lw, &ps->cross_nu_func_ref[i], cdim);
      }
    }
    sp->kinetic.collisions.is_implicit = ps->is_implicit;
    sp->kinetic.collisions.write_coll_diagnostics = ps->write_coll_diagnostics;
    sp->kinetic.collisions.nu_frac = ps->nu_frac;
    sp->kinetic.collisions.den_ref = ps->den_ref;
    sp->kinetic.collisions.temp_ref = ps->temp_ref;
    sp->kinetic.collisions.hbar = ps->hbar;
    sp->kinetic.collisions.eps0 = ps->eps0;

    if (ps->has_source_bgk) {
      sp->kinetic.source_bgk = (struct gkyl_vlasov_source_bgk){
        .source_bgk_id = GKYL_SOURCE_BGK_HEATING,
        .rate_profile = gkyl_lw_eval_cb,
        .rate_profile_ctx = vm_app_ctx(app_lw, &ps->source_bgk_rate_func_ref, cdim),
        .temp_shape = gkyl_lw_eval_cb,
        .temp_shape_ctx = vm_app_ctx(app_lw, &ps->source_bgk_temp_func_ref, cdim),
        .is_implicit = ps->source_bgk_is_implicit,
      };
    }

    if (ps->source_id != GKYL_NO_SOURCE) {
      sp->kinetic.source.source_id = ps->source_id;
      sp->kinetic.source.source_length = ps->source_length;
      strcpy(sp->kinetic.source.source_species, ps->source_species);
      sp->kinetic.source.write_source = ps->write_source;
      sp->kinetic.source.num_sources = ps->num_sources;
      sp->kinetic.source.projection[0].proj_id = ps->source_proj_id;

      if (ps->has_source_density_func) {
        sp->kinetic.source.projection[0].density = gkyl_lw_eval_cb;
        sp->kinetic.source.projection[0].ctx_density =
          vm_app_ctx(app_lw, &ps->source_density_func_ref, cdim);
      }
      if (ps->has_source_temp_func) {
        sp->kinetic.source.projection[0].temp = gkyl_lw_eval_cb;
        sp->kinetic.source.projection[0].ctx_temp =
          vm_app_ctx(app_lw, &ps->source_temp_func_ref, cdim);
      }
      if (ps->has_source_drift_func) {
        sp->kinetic.source.projection[0].V_drift = gkyl_lw_eval_cb;
        sp->kinetic.source.projection[0].ctx_V_drift =
          vm_app_ctx(app_lw, &ps->source_drift_func_ref, cdim);
      }
    }
  }
  vm.num_species += num_pkpm_species;

  // Iterations of the collisional exchange of the fluid states (see struct gkyl_vm).
  vm.coll_exchange_iters = glua_tbl_get_integer(L, "collExchangeIters", 1);

  // Collision rates of pairs of species (see struct gkyl_vlasov_coll_rate): a list of entries
  //   { between = { side, side }, rate = function (T, pair) ... end, tempRange = { T1, T2 },
  //     numTemp = 256 },   { between = ..., rateTable = { k, ... }, tempRange = { T1, T2 } }
  //   or   { between = ..., rateData = G0.SchunkNagy.ElcN2 }   (a stored rate coefficient, SI),
  // each side the name of a species, a table of names, or G0.CollSide.Charged / Neutral. The
  // functions and the tables are read while the app is created.
  struct vm_coll_rate_lw_ctx coll_rate_ctx[GKYL_VLASOV_MAX_COLL_RATES];
  double *coll_rate_table[GKYL_VLASOV_MAX_COLL_RATES] = {0};
  with_lua_tbl_tbl(L, "collisionRates")
  {
    int num_rates = glua_objlen(L);
    if (num_rates > GKYL_VLASOV_MAX_COLL_RATES) {
      return luaL_error(L, "collisionRates has too many entries.");
    }
    vm.num_coll_rates = num_rates;
    for (int e = 0; e < num_rates; ++e) {
      struct gkyl_vlasov_coll_rate *rate = &vm.coll_rates[e];
      if (!glua_tbl_iget_tbl(L, e + 1)) {
        return luaL_error(L, "collisionRates: every entry is a table.");
      }
      bool has_between = false;
      with_lua_tbl_tbl(L, "between")
      {
        has_between = glua_objlen(L) == 2;
        for (int d = 0; has_between && d < 2; ++d) {
          lua_rawgeti(L, -1, d + 1);
          vm_coll_rate_lw_side(L, &rate->side[d]);
          lua_pop(L, 1);
        }
      }
      if (!has_between) {
        return luaL_error(L, "collisionRates: an entry needs between = { side, side }.");
      }
      struct gkyl_vlasov_coll_rate_law *law = &rate->momentum;
      law->num_temp = glua_tbl_get_integer(L, "numTemp", 0);
      law->data = glua_tbl_get_integer(L, "rateData", GKYL_COLL_RATE_DATA_NONE);
      with_lua_tbl_tbl(L, "tempRange")
      {
        law->temp_lower = glua_tbl_iget_number(L, 1, 0.0);
        law->temp_upper = glua_tbl_iget_number(L, 2, 0.0);
      }
      if (glua_tbl_get_func(L, "rate")) {
        coll_rate_ctx[e] =
          (struct vm_coll_rate_lw_ctx){.L = L, .func_ref = luaL_ref(L, LUA_REGISTRYINDEX)};
        law->func = vm_coll_rate_lw_cb;
        law->ctx = &coll_rate_ctx[e];
      }
      with_lua_tbl_tbl(L, "rateTable")
      {
        law->num_temp = glua_objlen(L);
        coll_rate_table[e] = gkyl_malloc(sizeof(double[law->num_temp > 0 ? law->num_temp : 1]));
        for (int i = 0; i < law->num_temp; ++i) {
          coll_rate_table[e][i] = glua_tbl_iget_number(L, i + 1, 0.0);
        }
        law->rate = coll_rate_table[e];
      }
      lua_pop(L, 1);
    }
  }

  // Set field input. The field's fieldID selects the solver (Maxwell by default).
  vm.skip_field = glua_tbl_get_bool(L, "skipField", false);
  if (glua_tbl_has_key(L, "isElectrostatic")) {
    return luaL_error(
      L, "isElectrostatic was removed: set fieldID = G0.FieldModel.Phi in the field table."
    );
  }
  if (vm.skip_field && glua_tbl_has_key(L, "field")) {
    return luaL_error(L, "skipField = true and a field table are mutually exclusive.");
  }
  // Momentum-carrying fluids with the Maxwell field: explicit coupling in the SSP-RK3 stages
  // instead of the implicit fluid-EM coupling of the staggered operator split.
  vm.use_explicit_sources = glua_tbl_get_bool(L, "useExplicitSources", false);

  with_lua_tbl_key(L, "field")
  {
    if (lua_type(L, -1) == LUA_TUSERDATA) {
      struct vlasov_field_lw *vmf = lua_touserdata(L, -1);

      if (vmf->magic == VLASOV_FIELD_DEFAULT) {
        vm.field = vmf->vm_field;

        vm.field.init = gkyl_lw_eval_cb;
        vm.field.ctx = vm_app_ctx(app_lw, &vmf->init_ref, cdim);

        if (vmf->has_external_potential_func) {
          vm.field.external_potentials = gkyl_lw_eval_cb;
          vm.field.external_potentials_ctx =
            vm_app_ctx(app_lw, &vmf->external_potential_func_ref, cdim);

          vm.field.external_potentials_evolve = vmf->evolve_external_potential;
        }

        if (vmf->has_external_field_func) {
          vm.field.ext_em = gkyl_lw_eval_cb;
          vm.field.ext_em_ctx = vm_app_ctx(app_lw, &vmf->external_field_func_ref, cdim);

          vm.field.ext_em_evolve = vmf->evolve_external_field;
        }

        if (vmf->has_applied_current_func) {
          vm.field.app_current = gkyl_lw_eval_cb;
          vm.field.app_current_ctx = vm_app_ctx(app_lw, &vmf->applied_current_func_ref, cdim);

          vm.field.app_current_evolve = vmf->evolve_applied_current;
        }

        if (vmf->has_sigma_func) {
          vm.field.sigma = gkyl_lw_eval_cb;
          vm.field.sigma_ctx = vm_app_ctx(app_lw, &vmf->sigma_func_ref, cdim);
        }
      }
    }
  }

  // Create parallelism.
  struct gkyl_comm *comm = 0;

  for (int d = 0; d < cdim; d++) {
    vm.parallelism.cuts[d] = cuts[d];
  }

  // The general diffusion tensor has cross terms whose stencil reaches corner ghost
  // cells, so these need to be synced when a fluid species uses one.
  bool sync_corners = false;
  for (int s = 0; s < num_fluid_species; ++s) {
    if (fluid_species[s]->has_diffusion_func) {
      sync_corners = true;
    }
  }

  struct gkyl_tool_args *args = gkyl_tool_args_new(L);
  struct script_cli script_cli = vm_parse_script_cli(args);

  script_cli.use_mpi = false;
  with_lua_global(L, "GKYL_MPI_COMM")
  {
    if (lua_islightuserdata(L, -1)) {
      script_cli.use_mpi = true;
    }
  }

#ifdef GKYL_HAVE_MPI
  if (script_cli.use_gpu && script_cli.use_mpi) {
#ifdef GKYL_HAVE_NCCL
    with_lua_global(L, "GKYL_MPI_COMM")
    {
      if (lua_islightuserdata(L, -1)) {
        struct {
          MPI_Comm comm;
        } *lw_mpi_comm_world = lua_touserdata(L, -1);
        MPI_Comm mpi_comm = lw_mpi_comm_world->comm;

        int nrank = 1; // Number of processors in simulation.
        MPI_Comm_size(mpi_comm, &nrank);

        comm = gkyl_nccl_comm_new(&(struct gkyl_nccl_comm_inp){
          .mpi_comm = mpi_comm,
          .sync_corners = sync_corners,
        });
      }
    }
#else
    printf("Using CUDA and MPI together requires NCCL.\n");
    assert(0 == 1);
#endif
  } else if (script_cli.use_mpi) {
    with_lua_global(L, "GKYL_MPI_COMM")
    {
      if (lua_islightuserdata(L, -1)) {
        struct {
          MPI_Comm comm;
        } *lw_mpi_comm_world = lua_touserdata(L, -1);
        MPI_Comm mpi_comm = lw_mpi_comm_world->comm;

        int nrank = 1; // Number of processors in simulation.
        MPI_Comm_size(mpi_comm, &nrank);

        comm = gkyl_mpi_comm_new(&(struct gkyl_mpi_comm_inp){
          .mpi_comm = mpi_comm,
          .sync_corners = sync_corners,
        });
      }
    }
  } else {
    comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){
      .use_gpu = script_cli.use_gpu,
      .sync_corners = sync_corners,
    });
  }
#else
  comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){
    .use_gpu = script_cli.use_gpu,
    .sync_corners = sync_corners,
  });
#endif

  if (comm == 0) {
    comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){
      .use_gpu = script_cli.use_gpu,
      .sync_corners = sync_corners,
    });
  }

  vm.parallelism.comm = comm;
  vm.parallelism.use_gpu = script_cli.use_gpu;

  int rank;
  gkyl_comm_get_rank(comm, &rank);

  int comm_sz;
  gkyl_comm_get_size(comm, &comm_sz);

  int tot_cuts = 1;
  for (int d = 0; d < cdim; d++) {
    tot_cuts *= cuts[d];
  }

  if (tot_cuts != comm_sz) {
    printf("tot_cuts = %d (%d)\n", tot_cuts, comm_sz);
    luaL_error(L, "Number of ranks and cuts do not match!");
  }

  app_lw->app = gkyl_vlasov_app_new(&vm);

  // The collision rates were read by the app.
  for (int e = 0; e < vm.num_coll_rates; ++e) {
    if (vm.coll_rates[e].momentum.func) {
      luaL_unref(L, LUA_REGISTRYINDEX, coll_rate_ctx[e].func_ref);
    }
    gkyl_free(coll_rate_table[e]);
  }

  gkyl_comm_release(comm);

  // Create Lua userdata.
  struct vlasov_app_lw **l_app_lw = lua_newuserdata(L, sizeof(struct vlasov_app_lw *));
  *l_app_lw = app_lw; // Point it to the Lua app pointer.

  // Set metatable.
  luaL_getmetatable(L, VLASOV_APP_METATABLE_NM);
  lua_setmetatable(L, -2);

  // Anchor the userdata captured from the input table (species, fluid species,
  // field, geometry) in a private table set as the app userdata's environment,
  // so they live exactly as long as the app whatever the caller later does to
  // its input table. The callback contexts the app uses are its own copies
  // (ctx_pool); the userdata hold the registry references to the Lua functions.
  lua_newtable(L);
  lua_pushnil(L);
  while (lua_next(L, 1) != 0) {
    if (lua_type(L, -1) == LUA_TUSERDATA) {
      lua_pushvalue(L, -2);
      lua_pushvalue(L, -2);
      lua_rawset(L, -5);
    }
    lua_pop(L, 1);
  }
  lua_setfenv(L, -2);

  gkyl_tool_args_release(script_cli.rest);
  gkyl_tool_args_release(args);

  return 1;
}

// Apply initial conditions. (time) -> bool.
static int
vm_app_apply_ic(lua_State *L)
{
  bool status = true;

  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  double t0 = luaL_optnumber(L, 2, app_lw->t_start);
  gkyl_vlasov_app_apply_ic(app_lw->app, t0);

  lua_pushboolean(L, status);
  return 1;
}

// Apply initial conditions to field. (time) -> bool.
static int
vm_app_apply_ic_field(lua_State *L)
{
  bool status = true;

  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  double t0 = luaL_optnumber(L, 2, app_lw->t_start);
  gkyl_vlasov_app_apply_ic_field(app_lw->app, t0);

  lua_pushboolean(L, status);
  return 1;
}

// Find a species by name. (name) -> index (-1 if not found).
static int
vm_app_find_species(lua_State *L)
{
  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  lua_pushinteger(L, gkyl_vlasov_app_find_species(app_lw->app, luaL_checkstring(L, 2)));
  return 1;
}

// Apply initial conditions to species. (sidx, time) -> bool.
static int
vm_app_apply_ic_species(lua_State *L)
{
  bool status = true;

  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  int sidx = luaL_checkinteger(L, 2);
  double t0 = luaL_optnumber(L, 3, app_lw->t_start);
  gkyl_vlasov_app_apply_ic_species(app_lw->app, sidx, t0);

  lua_pushboolean(L, status);
  return 1;
}

// Compute integrated moments. (tm) -> bool.
static int
vm_app_calc_integrated_mom(lua_State *L)
{
  bool status = true;

  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  double tm = luaL_checknumber(L, 2);
  gkyl_vlasov_app_calc_integrated_mom(app_lw->app, tm);

  lua_pushboolean(L, status);
  return 1;
}

// Compute integrated L2 norm of distribution function. (tm) -> bool.
static int
vm_app_calc_integrated_L2_f(lua_State *L)
{
  bool status = true;

  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  double tm = luaL_checknumber(L, 2);
  gkyl_vlasov_app_calc_integrated_L2_f(app_lw->app, tm);

  lua_pushboolean(L, status);
  return 1;
}

// Compute integrated field energy (L2 norm of each field
// component). (tm) -> bool.
static int
vm_app_calc_field_energy(lua_State *L)
{
  bool status = true;

  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  double tm = luaL_checknumber(L, 2);
  gkyl_vlasov_app_calc_field_energy(app_lw->app, tm);

  lua_pushboolean(L, status);
  return 1;
}

// Write solution (field and species) to file (time, frame) -> bool.
static int
vm_app_write(lua_State *L)
{
  bool status = true;

  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  double tm = luaL_checknumber(L, 2);
  int frame = luaL_checkinteger(L, 3);
  gkyl_vlasov_app_write(app_lw->app, tm, frame);

  lua_pushboolean(L, status);
  return 1;
}

// Write field to file (time, frame) -> bool.
static int
vm_app_write_field(lua_State *L)
{
  bool status = true;

  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  double tm = luaL_checknumber(L, 2);
  int frame = luaL_checkinteger(L, 3);
  gkyl_vlasov_app_write_field(app_lw->app, tm, frame);

  lua_pushboolean(L, status);
  return 1;
}

// Write species solution to file (sidx, time, frame) -> bool.
static int
vm_app_write_species(lua_State *L)
{
  bool status = true;

  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  int sidx = luaL_checkinteger(L, 2);
  double tm = luaL_checknumber(L, 3);
  int frame = luaL_checkinteger(L, 4);
  gkyl_vlasov_app_write_species(app_lw->app, sidx, tm, frame);

  lua_pushboolean(L, status);
  return 1;
}

// Write diagnostic moments to file (time, frame) -> bool.
static int
vm_app_write_mom(lua_State *L)
{
  bool status = true;

  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  double tm = luaL_checknumber(L, 2);
  int frame = luaL_checkinteger(L, 3);
  gkyl_vlasov_app_write_mom(app_lw->app, tm, frame);

  lua_pushboolean(L, status);
  return 1;
}

// Write integrated moments to file () -> bool.
static int
vm_app_write_integrated_mom(lua_State *L)
{
  bool status = true;

  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  gkyl_vlasov_app_write_integrated_mom(app_lw->app);

  lua_pushboolean(L, status);
  return 1;
}

// Write integrated L2 norm of f to file () -> bool.
static int
vm_app_write_integrated_L2_f(lua_State *L)
{
  bool status = true;

  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  gkyl_vlasov_app_write_integrated_L2_f(app_lw->app);

  lua_pushboolean(L, status);
  return 1;
}

// Write integrated field energy to file () -> bool.
static int
vm_app_write_field_energy(lua_State *L)
{
  bool status = true;

  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  gkyl_vlasov_app_write_field_energy(app_lw->app);

  lua_pushboolean(L, status);
  return 1;
}

// Write simulation statistics to JSON. () -> bool.
static int
vm_app_stat_write(lua_State *L)
{
  bool status = true;

  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  gkyl_vlasov_app_stat_write(app_lw->app);

  lua_pushboolean(L, status);
  return 1;
}

// Write data from simulation to file.
static void
write_data(struct gkyl_tm_trigger *iot, gkyl_vlasov_app *app, double t_curr, bool force_write)
{
  if (gkyl_tm_trigger_check_and_bump(iot, t_curr) || force_write) {
    int frame = iot->curr - 1;
    if (force_write) {
      frame = iot->curr;
    }

    gkyl_vlasov_app_write(app, t_curr, frame);
    gkyl_vlasov_app_write_field_energy(app);
    gkyl_vlasov_app_write_integrated_mom(app);
    gkyl_vlasov_app_write_integrated_L2_f(app);
    gkyl_vlasov_app_write_mom(app, t_curr, frame);
  }
}

// Calculate and append field energy to dynvector.
static void
calc_field_energy(struct gkyl_tm_trigger *fet, gkyl_vlasov_app *app, double t_curr, bool force_calc)
{
  if (gkyl_tm_trigger_check_and_bump(fet, t_curr) || force_calc) {
    gkyl_vlasov_app_calc_field_energy(app, t_curr);
  }
}

// Calculate and append integrated moments to dynvector.
static void
calc_integrated_mom(
  struct gkyl_tm_trigger *imt, gkyl_vlasov_app *app, double t_curr, bool force_calc
)
{
  if (gkyl_tm_trigger_check_and_bump(imt, t_curr) || force_calc) {
    gkyl_vlasov_app_calc_integrated_mom(app, t_curr);
  }
}

// Calculate and append integrated L2 norm of distribution function to dynvector.
static void
calc_integrated_L2_f(
  struct gkyl_tm_trigger *l2t, gkyl_vlasov_app *app, double t_curr, bool force_calc
)
{
  if (gkyl_tm_trigger_check_and_bump(l2t, t_curr) || force_calc) {
    gkyl_vlasov_app_calc_integrated_L2_f(app, t_curr);
  }
}

// Step message context.
struct step_message_trigs {
  int log_count; // Number of times logging called.
  int tenth, p1c;
  struct gkyl_tm_trigger log_trig; // 10% trigger.
  struct gkyl_tm_trigger log_trig_1p; // 1% trigger.
};

// Write log message to console.
static void
write_step_message(
  const struct gkyl_vlasov_app *app, struct step_message_trigs *trigs, int step, double t_curr,
  double dt_next
)
{
  if (gkyl_tm_trigger_check_and_bump(&trigs->log_trig, t_curr)) {
    if (trigs->log_count > 0) {
      gkyl_vlasov_app_cout(
        app, stdout, " Step %6d at time %#11.8g.  Time-step  %.6e.  Completed %g%s\n", step, t_curr,
        dt_next, trigs->tenth * 10.0, "%"
      );
    } else {
      trigs->log_count += 1;
    }

    trigs->tenth += 1;
  }
  if (gkyl_tm_trigger_check_and_bump(&trigs->log_trig_1p, t_curr)) {
    gkyl_vlasov_app_cout(app, stdout, "%d", trigs->p1c);
    trigs->p1c = (trigs->p1c + 1) % 10;
  }
}

static void
show_help(const struct gkyl_vlasov_app *app)
{
  gkyl_vlasov_app_cout(app, stdout, "Vlasov script takes the following arguments:\n");
  gkyl_vlasov_app_cout(app, stdout, " -h   Print this help message and exit\n");
  gkyl_vlasov_app_cout(app, stdout, " -sN  Only run N steps of simulation\n");
  gkyl_vlasov_app_cout(app, stdout, " -S   Do not initialize MPI\n");
  gkyl_vlasov_app_cout(app, stdout, " -G   Do not initialize CUDA\n");
  gkyl_vlasov_app_cout(app, stdout, " -m   Run memory tracer\n");
  gkyl_vlasov_app_cout(app, stdout, " -V   Show verbose output\n");
  gkyl_vlasov_app_cout(app, stdout, " -rN  Restart simulation from frame N\n");

  gkyl_vlasov_app_cout(app, stdout, "\n");
}
// Neural networks of the moments of the PKPM species in the run loop: a network per species is
// trained on the diagnostic moments (and written), or loaded and tested against them, on the
// cadences of the neuralNet options.
struct vm_nn_run {
  struct gkyl_vlasov_nn
    *nn; // Options (training or testing is disabled when a network file is missing).
  struct gkyl_tm_trigger train_trig, write_trig,
    test_trig; // Triggers of training, output and testing.
  kad_node_t **layers; // Layers of the networks trained ab initio.
  struct gkyl_kann_net **ann, **ann_test; // Networks trained, and networks tested (by species).
  struct gkyl_kn_vec *input_data, *output_data; // Training data across the domain.
  // Test data across the domain: inputs, outputs and the outputs the networks predict.
  struct gkyl_kn_vec *input_data_real, *output_data_real, *output_data_predicted;
};

static void
train_mom(
  struct gkyl_tm_trigger *nn, gkyl_vlasov_app *app, double t_curr, bool force_train,
  struct gkyl_kann_net **ann, int num_input_moms, int *input_moms, int num_output_moms,
  int *output_moms, struct gkyl_kn_vec *input_data, struct gkyl_kn_vec *output_data
)
{
  if (gkyl_tm_trigger_check_and_bump(nn, t_curr) || force_train) {
    int frame = nn->curr - 1;
    if (force_train) {
      frame = nn->curr;
    }

    gkyl_vlasov_app_train(
      app, t_curr, frame, ann, num_input_moms, input_moms, num_output_moms, output_moms, input_data,
      output_data
    );
  }
}

static void
write_nn(
  struct gkyl_tm_trigger *nnw, gkyl_vlasov_app *app, double t_curr, bool force_write,
  struct gkyl_kann_net **ann
)
{
  if (gkyl_tm_trigger_check_and_bump(nnw, t_curr) || force_write) {
    int frame = nnw->curr - 1;
    if (force_write) {
      frame = nnw->curr;
    }

    gkyl_vlasov_app_write_nn(app, t_curr, frame, ann);
  }
}

static void
test_mom(
  struct gkyl_tm_trigger *nnt, gkyl_vlasov_app *app, double t_curr, bool force_test,
  struct gkyl_kann_net **ann, int num_input_moms, int *input_moms, int num_output_moms,
  int *output_moms, struct gkyl_kn_vec *input_data_real, struct gkyl_kn_vec *output_data_real,
  struct gkyl_kn_vec *output_data_predicted
)
{
  if (gkyl_tm_trigger_check_and_bump(nnt, t_curr) || force_test) {
    int frame = nnt->curr - 1;
    if (force_test) {
      frame = nnt->curr;
    }

    gkyl_vlasov_app_test(
      app, t_curr, frame, ann, num_input_moms, input_moms, num_output_moms, output_moms,
      input_data_real, output_data_real, output_data_predicted
    );
  }
}

// Train (and write) and test the networks when their triggers fire, or regardless with force.
static void
vm_nn_run_advance(struct vm_nn_run *nr, gkyl_vlasov_app *app, double t_curr, bool force)
{
  if (!nr) {
    return;
  }
  struct gkyl_vlasov_nn *nn = nr->nn;
  if (nn->train_nn) {
    train_mom(
      &nr->train_trig, app, t_curr, force, nr->ann, nn->num_input_moms, nn->input_moms,
      nn->num_output_moms, nn->output_moms, nr->input_data, nr->output_data
    );
    write_nn(&nr->write_trig, app, t_curr, force, nr->ann);
  }
  if (nn->test_nn) {
    test_mom(
      &nr->test_trig, app, t_curr, force, nr->ann_test, nn->num_input_moms, nn->input_moms,
      nn->num_output_moms, nn->output_moms, nr->input_data_real, nr->output_data_real,
      nr->output_data_predicted
    );
  }
}

// Set up the training and the testing of the networks at the start of a run, with their first
// calls. Returns NULL when the options ask for neither.
static struct vm_nn_run *
vm_nn_run_new(
  struct gkyl_vlasov_nn *nn, gkyl_vlasov_app *app, double t_curr, double t_end, int frame_curr
)
{
  if (!nn->train_nn && !nn->test_nn) {
    return 0;
  }
  struct vm_nn_run *nr = gkyl_malloc(sizeof(*nr));
  nr->nn = nn;

  // Create trigger for neural network training.
  nr->train_trig =
    (struct gkyl_tm_trigger){.dt = t_end / nn->num_trains, .tcurr = t_curr, .curr = frame_curr};
  nr->layers = gkyl_malloc(sizeof(kad_node_t *) * app->num_species);
  nr->ann = gkyl_malloc(sizeof(struct gkyl_kann_net *) * app->num_species);
  for (int i = 0; i < app->num_species; i++) {
    nr->ann[i] = 0;
  }
  // Number of DG coefficients per moment carried into/out of the network.
  int nn_num_coeff = (app->poly_order == 1) ? ((app->cdim == 1) ? 2 : 4) : 3;
  int nn_input_dim = nn->num_input_moms * nn_num_coeff;
  int nn_output_dim = nn->num_output_moms * nn_num_coeff;
  if (nn->train_nn) {
    if (nn->train_ab_initio) {
      for (int i = 0; i < app->num_species; i++) {
        kad_node_t **t = nr->layers;
        t[i] = kann_layer_input(nn_input_dim);
        for (int j = 0; j < nn->nn_depth; j++) {
          t[i] = kann_layer_dense(t[i], nn->nn_width);
          t[i] = kad_tanh(t[i]);
        }
        t[i] = kann_layer_cost(t[i], nn_output_dim, KANN_C_MSE);
        nr->ann[i] = gkyl_kann_net_new(t[i], app->use_gpu);
      }
    } else {
      for (int i = 0; i < app->num_species; i++) {
        const char *fmt = "%s-%s.dat";
        int sz = gkyl_calc_strlen(fmt, nn->train_nn_file, app->species[i].name);
        char fileNm[sz + 1];
        snprintf(fileNm, sizeof fileNm, fmt, nn->train_nn_file, app->species[i].name);
        FILE *file = fopen(fileNm, "r");
        if (file != NULL) {
          nr->ann[i] = gkyl_kann_net_load(fileNm, app->use_gpu);
          fclose(file);
        } else {
          nr->ann[i] = 0;
          nn->train_nn = false;
          fprintf(
            stderr, "Neural network for species %s not found! Disabling NN training.\n",
            app->species[i].name
          );
        }
      }
    }
  }

  int cell_count = 0;
  if (app->cdim == 1) {
    cell_count = app->grid.cells[0];
  } else if (app->cdim == 2) {
    cell_count = app->grid.cells[0] * app->grid.cells[1];
  }
  nr->input_data = gkyl_kn_vec_new(cell_count, nn_input_dim);
  nr->output_data = gkyl_kn_vec_new(cell_count, nn_output_dim);

  // Create trigger for neural network writing.
  nr->write_trig =
    (struct gkyl_tm_trigger){.dt = t_end / nn->num_nn_writes, .tcurr = t_curr, .curr = frame_curr};

  // Create trigger for neural network testing.
  nr->test_trig =
    (struct gkyl_tm_trigger){.dt = t_end / nn->num_tests, .tcurr = t_curr, .curr = frame_curr};
  nr->ann_test = gkyl_malloc(sizeof(struct gkyl_kann_net *) * app->num_species);
  for (int i = 0; i < app->num_species; i++) {
    nr->ann_test[i] = 0;
  }
  if (nn->test_nn) {
    for (int i = 0; i < app->num_species; i++) {
      const char *fmt = "%s-%s.dat";
      int sz = gkyl_calc_strlen(fmt, nn->test_nn_file, app->species[i].name);
      char fileNm[sz + 1];
      snprintf(fileNm, sizeof fileNm, fmt, nn->test_nn_file, app->species[i].name);
      FILE *file = fopen(fileNm, "r");
      if (file != NULL) {
        nr->ann_test[i] = gkyl_kann_net_load(fileNm, app->use_gpu);
        fclose(file);
      } else {
        nr->ann_test[i] = 0;
        nn->test_nn = false;
        fprintf(
          stderr, "Neural network for species %s not found! Disabling NN testing.\n",
          app->species[i].name
        );
      }
    }
  }
  nr->input_data_real = gkyl_kn_vec_new(cell_count, nn_input_dim);
  nr->output_data_real = gkyl_kn_vec_new(cell_count, nn_output_dim);
  nr->output_data_predicted = gkyl_kn_vec_new(cell_count, nn_output_dim);

  vm_nn_run_advance(nr, app, t_curr, false);

  return nr;
}

// The last training and testing of a run, and the release of the networks and their data.
static void
vm_nn_run_finish(struct vm_nn_run *nr, gkyl_vlasov_app *app, double t_curr)
{
  if (!nr) {
    return;
  }
  vm_nn_run_advance(nr, app, t_curr, false);
  for (int i = 0; i < app->num_species; i++) {
    if (nr->ann[i]) {
      gkyl_kann_net_release(nr->ann[i]);
    }
    if (nr->ann_test[i]) {
      gkyl_kann_net_release(nr->ann_test[i]);
    }
  }
  gkyl_free(nr->layers);
  gkyl_free(nr->ann);
  gkyl_free(nr->ann_test);
  gkyl_kn_vec_release(nr->input_data);
  gkyl_kn_vec_release(nr->output_data);
  gkyl_kn_vec_release(nr->input_data_real);
  gkyl_kn_vec_release(nr->output_data_real);
  gkyl_kn_vec_release(nr->output_data_predicted);
  gkyl_free(nr);
}

// Run simulation. (num_steps) -> bool. num_steps is optional.
static int
vm_app_run(lua_State *L)
{
  bool ret_status = true;

  // Get app object.
  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;
  struct gkyl_vlasov_app *app = app_lw->app;

  // Parse command lines arguments passed to input file.
  struct gkyl_tool_args *args = gkyl_tool_args_new(L);

  struct script_cli script_cli = vm_parse_script_cli(args);
  if (script_cli.help) {
    show_help(app);
    gkyl_tool_args_release(script_cli.rest);
    gkyl_tool_args_release(args);
    goto freeresources;
  }

  gkyl_tool_args_release(script_cli.rest);
  gkyl_tool_args_release(args);

  // Initial and final simulation times.
  double t_curr = app_lw->t_start, t_end = app_lw->t_end;
  long num_steps = script_cli.num_steps;

  gkyl_vlasov_app_cout(app, stdout, "Initializing Vlasov Simulation ...\n");

  if (script_cli.trace_mem) {
    gkyl_cu_dev_mem_debug_set(true);
    gkyl_mem_debug_set(true);
  }

  // Initialize simulation.
  bool is_restart = script_cli.is_restart;
  int restart_frame = script_cli.restart_frame;

  int frame_curr = 0;
  double dt_suggested = 0.0; // step suggested before the restart frame was written (0: none)
  if (is_restart) {
    struct gkyl_app_restart_status status = gkyl_vlasov_app_read_from_frame(app, restart_frame);

    if (status.io_status != GKYL_ARRAY_RIO_SUCCESS) {
      return luaL_error(
        L, "Failed to read restart frame %d! (%s)", restart_frame,
        gkyl_array_rio_status_msg(status.io_status)
      );
    }

    frame_curr = status.frame;
    t_curr = status.stime;
    dt_suggested = status.dt_suggested;

    gkyl_vlasov_app_cout(app, stdout, "Restarting from frame %d", frame_curr);
    gkyl_vlasov_app_cout(app, stdout, " at time = %g\n", t_curr);
  } else {
    gkyl_vlasov_app_apply_ic(app, t_curr);
  }

  int num_frames = app_lw->num_frames;
  int field_energy_calcs = app_lw->field_energy_calcs;
  int integrated_mom_calcs = app_lw->integrated_mom_calcs;
  int integrated_L2_f_calcs = app_lw->integrated_L2_f_calcs;
  // Triggers for IO and logging.
  struct gkyl_tm_trigger io_trig = {
    .dt = t_end / num_frames,
    .tcurr = gkyl_tm_trigger_anchor(t_end / num_frames, t_curr),
    .curr = frame_curr,
  };
  struct gkyl_tm_trigger fe_trig = {
    .dt = t_end / field_energy_calcs,
    .tcurr = t_curr,
    .curr = frame_curr,
  };
  struct gkyl_tm_trigger im_trig = {
    .dt = t_end / integrated_mom_calcs,
    .tcurr = t_curr,
    .curr = frame_curr,
  };
  struct gkyl_tm_trigger l2f_trig = {
    .dt = t_end / integrated_L2_f_calcs,
    .tcurr = t_curr,
    .curr = frame_curr,
  };

  struct step_message_trigs m_trig = {
    .log_count = 0,
    .tenth = t_curr > 0.0 ? (int)floor(t_curr / t_end * 10.0) : 0.0,
    .p1c = t_curr > 0.0 ? (int)floor(t_curr / t_end * 100.0) % 10 : 0.0,
    .log_trig = {.dt = t_end / 10.0, .tcurr = t_curr},
    .log_trig_1p = {.dt = t_end / 100.0, .tcurr = t_curr},
  };

  // Training and testing of the neural networks of PKPM species (NULL without the options).
  struct vm_nn_run *nn_run = vm_nn_run_new(&app_lw->nn, app, t_curr, t_end, frame_curr);

  struct timespec tm_ic0 = gkyl_wall_clock();
  // Compute and write the initial diagnostics.
  calc_field_energy(&fe_trig, app, t_curr, false);
  calc_integrated_mom(&im_trig, app, t_curr, false);
  calc_integrated_L2_f(&l2f_trig, app, t_curr, false);
  write_data(&io_trig, app, t_curr, false);

  gkyl_vlasov_app_cout(
    app, stdout, "Initialization completed in %g sec\n\n", gkyl_time_diff_now_sec(tm_ic0)
  );

  // The requested time-step is shortened near the end of the simulation so that the final step
  // lands exactly on t_end. The first update of a new run is asked for the time left; a restart
  // asks for what the uninterrupted run asked for.
  struct gkyl_tm_step tms = {.t_end = t_end};
  gkyl_tm_step_request(&tms, t_curr, dt_suggested > 0.0 ? dt_suggested : t_end - t_curr);

  // Initialize small time-step check.
  double dt_init = -1.0, dt_failure_tol = app_lw->dt_failure_tol;
  int num_failures = 0, num_failures_max = app_lw->num_failures_max;

  bool use_verbose = script_cli.use_verbose;

  long step = 1;
  while ((t_curr < t_end) && (step <= num_steps)) {
    if (use_verbose) {
      gkyl_vlasov_app_cout(app, stdout, "Taking time-step %ld at t = %g ...", step, t_curr);
    }
    struct gkyl_update_status status = gkyl_vlasov_update(app, tms.dt);
    if (use_verbose) {
      gkyl_vlasov_app_cout(app, stdout, " dt = %g\n", status.dt_actual);
    }

    // A step that is not positive and finite (from a NaN rate) is a failed update.
    if (!status.success || !(status.dt_actual > 0.0) || !isfinite(status.dt_actual)) {
      gkyl_vlasov_app_cout(app, stdout, "** Update method failed! Aborting simulation ....\n");
      ret_status = false;
      break;
    }

    bool is_clipped = gkyl_tm_step_is_clipped(&tms, status.dt_actual);
    t_curr = gkyl_tm_step_advance(&tms, t_curr, status.dt_actual);
    if (t_curr == t_end) {
      gkyl_tm_trigger_snap_to_end(&fe_trig, t_end);
      gkyl_tm_trigger_snap_to_end(&im_trig, t_end);
      gkyl_tm_trigger_snap_to_end(&l2f_trig, t_end);
      gkyl_tm_trigger_snap_to_end(&io_trig, t_end);
    }
    gkyl_tm_step_request(&tms, t_curr, status.dt_suggested);

    calc_field_energy(&fe_trig, app, t_curr, false);
    calc_integrated_mom(&im_trig, app, t_curr, false);
    calc_integrated_L2_f(&l2f_trig, app, t_curr, false);
    write_data(&io_trig, app, t_curr, false);
    vm_nn_run_advance(nn_run, app, t_curr, false);

    if (dt_init < 0.0) {
      dt_init = status.dt_actual;
    } else if (!is_clipped && status.dt_actual < dt_failure_tol * dt_init) {
      num_failures += 1;

      gkyl_vlasov_app_cout(app, stdout, "WARNING: Time-step dt = %g", status.dt_actual);
      gkyl_vlasov_app_cout(app, stdout, " is below %g*dt_init ...", dt_failure_tol);
      gkyl_vlasov_app_cout(app, stdout, " num_failures = %d\n", num_failures);
      if (num_failures >= num_failures_max) {
        gkyl_vlasov_app_cout(app, stdout, "ERROR: Time-step was below %g*dt_init ", dt_failure_tol);
        gkyl_vlasov_app_cout(
          app, stdout, "%d consecutive times. Aborting simulation ....\n", num_failures_max
        );

        calc_field_energy(&fe_trig, app, t_curr, true);
        calc_integrated_mom(&im_trig, app, t_curr, true);
        calc_integrated_L2_f(&l2f_trig, app, t_curr, true);
        write_data(&io_trig, app, t_curr, true);
        vm_nn_run_advance(nn_run, app, t_curr, true);

        ret_status = false;
        break;
      }
    } else {
      num_failures = 0;
    }

    if (!use_verbose) {
      write_step_message(app, &m_trig, step, t_curr, status.dt_suggested);
    }

    step += 1;
  }

  calc_field_energy(&fe_trig, app, t_curr, false);
  calc_integrated_mom(&im_trig, app, t_curr, false);
  calc_integrated_L2_f(&l2f_trig, app, t_curr, false);
  write_data(&io_trig, app, t_curr, false);
  vm_nn_run_finish(nn_run, app, t_curr);
  gkyl_vlasov_app_stat_write(app);

  struct gkyl_vlasov_stat stat = gkyl_vlasov_app_stat(app);

  gkyl_vlasov_app_cout(app, stdout, "\n");
  gkyl_vlasov_app_cout(app, stdout, "Number of update calls %ld\n", stat.nup);
  gkyl_vlasov_app_cout(app, stdout, "Number of forward-Euler calls %ld\n", stat.nfeuler);
  gkyl_vlasov_app_cout(app, stdout, "Number of RK stage-2 failures %ld\n", stat.nstage_2_fail);
  if (stat.nstage_2_fail > 0) {
    gkyl_vlasov_app_cout(
      app, stdout, "  Max rel dt diff for RK stage-2 failures %g\n", stat.stage_2_dt_diff[1]
    );
    gkyl_vlasov_app_cout(
      app, stdout, "  Min rel dt diff for RK stage-2 failures %g\n", stat.stage_2_dt_diff[0]
    );
  }
  gkyl_vlasov_app_cout(app, stdout, "Number of RK stage-3 failures %ld\n", stat.nstage_3_fail);
  gkyl_vlasov_app_cout(app, stdout, "Species RHS calc took %g secs\n", stat.species_rhs_tm);
  gkyl_vlasov_app_cout(
    app, stdout, "Species collisions RHS calc took %g secs\n", stat.species_coll_tm
  );
  gkyl_vlasov_app_cout(app, stdout, "Field RHS calc took %g secs\n", stat.field_rhs_tm);
  gkyl_vlasov_app_cout(
    app, stdout, "Species collisional moments took %g secs\n", stat.species_coll_mom_tm
  );
  gkyl_vlasov_app_cout(app, stdout, "Total updates took %g secs\n", stat.total_tm);

  // A failed simulation raises a Lua error, so that gkeyll exits with a nonzero status.
  if (!ret_status) {
    return luaL_error(L, "Simulation failed: the time-step update failed or stayed too small.");
  }

freeresources:

  lua_pushboolean(L, ret_status);
  return 1;
}

// Clean up memory allocated for simulation.
static int
vm_app_gc(lua_State *L)
{
  struct vlasov_app_lw **l_app_lw = GKYL_CHECK_UDATA(L, VLASOV_APP_METATABLE_NM);
  struct vlasov_app_lw *app_lw = *l_app_lw;

  gkyl_vlasov_app_release(app_lw->app);
  gkyl_free(app_lw->ctx_pool);
  gkyl_free(*l_app_lw);

  return 0;
}

// App constructor.
static struct luaL_Reg vm_app_ctor[] = {{"new", vm_app_new}, {0, 0}};

// App methods.
static struct luaL_Reg vm_app_funcs[] = {
  {"apply_ic", vm_app_apply_ic},
  {"apply_ic_field", vm_app_apply_ic_field},
  {"apply_ic_species", vm_app_apply_ic_species},
  {"find_species", vm_app_find_species},
  {"calc_integrated_mom", vm_app_calc_integrated_mom},
  {"calc_integrated_L2_f", vm_app_calc_integrated_L2_f},
  {"calc_field_energy", vm_app_calc_field_energy},
  {"write", vm_app_write},
  {"write_field", vm_app_write_field},
  {"write_species", vm_app_write_species},
  {"write_mom", vm_app_write_mom},
  {"write_integrated_mom", vm_app_write_integrated_mom},
  {"write_integrated_L2_f", vm_app_write_integrated_L2_f},
  {"write_field_energy", vm_app_write_field_energy},
  {"stat_write", vm_app_stat_write},
  {"run", vm_app_run},
  {0, 0}
};

static void
app_openlibs(lua_State *L)
{
  // Register top-level App.
  do {
    luaL_newmetatable(L, VLASOV_APP_METATABLE_NM);

    lua_pushstring(L, "__gc");
    lua_pushcfunction(L, vm_app_gc);
    lua_settable(L, -3);

    lua_pushvalue(L, -1);
    lua_setfield(L, -2, "__index");
    luaL_register(L, NULL, vm_app_funcs);

    luaL_register(L, "G0.Vlasov.App", vm_app_ctor);

  } while (0);

  // Register the preset triad geometry input struct.
  do {
    luaL_newmetatable(L, VLASOV_GEOM_METATABLE_NM);
    luaL_register(L, "G0.Vlasov.Geom", vm_geom_ctor);
  } while (0);

  // Register the geometry input struct of the app.
  do {
    luaL_newmetatable(L, VLASOV_GEOMETRY_METATABLE_NM);
    luaL_register(L, "G0.Vlasov.Geometry", vm_geometry_ctor);
  } while (0);

  // Register the spacetime input struct of the app and the metrics of the spacetimes.
  do {
    luaL_newmetatable(L, VLASOV_SPACETIME_METATABLE_NM);
    luaL_register(L, "G0.Vlasov.Spacetime", vm_spacetime_ctor);

    luaL_newmetatable(L, VLASOV_SPACETIME_METRIC_METATABLE_NM);
    lua_pushstring(L, "__gc");
    lua_pushcfunction(L, vlasov_spacetime_metric_lw_gc);
    lua_settable(L, -3);
    luaL_register(L, "G0.Vlasov.Spacetime.Minkowski", vm_spacetime_minkowski_ctor);
    luaL_register(L, "G0.Vlasov.Spacetime.BlackHole", vm_spacetime_blackhole_ctor);
  } while (0);

  // Register Species input struct.
  do {
    luaL_newmetatable(L, VLASOV_SPECIES_METATABLE_NM);
    luaL_register(L, "G0.Vlasov.Species", vm_species_ctor);
  } while (0);

  // Register Fluid Species input struct.
  do {
    luaL_newmetatable(L, VLASOV_FLUID_SPECIES_METATABLE_NM);
    lua_pushstring(L, "__gc");
    lua_pushcfunction(L, vm_fluid_species_lw_gc);
    lua_settable(L, -3);
    luaL_register(L, "G0.Vlasov.FluidSpecies", vm_fluid_species_ctor);
  } while (0);

  // Register PKPM Species input struct.
  do {
    luaL_newmetatable(L, VLASOV_PKPM_SPECIES_METATABLE_NM);
    luaL_register(L, "G0.Vlasov.PKPMSpecies", vm_pkpm_species_ctor);
  } while (0);

  // Register Field input struct.
  do {
    luaL_newmetatable(L, VLASOV_FIELD_METATABLE_NM);
    luaL_register(L, "G0.Vlasov.Field", vm_field_ctor);
  } while (0);
}

void
gkyl_vlasov_lw_openlibs(lua_State *L)
{
  gkyl_register_poisson_bc_types(L);

  // Register the Vlasov enum tables.
  gkyl_register_vlasov_projection_types(L);
  gkyl_register_vlasov_model_types(L);
  gkyl_register_vlasov_field_types(L);
  gkyl_register_vlasov_maxwell_rp_types(L);
  gkyl_register_vlasov_triad_geom_types(L);
  gkyl_register_vlasov_collision_types(L);
  gkyl_register_vlasov_source_types(L);
  gkyl_register_vlasov_radiation_types(L);
  gkyl_register_vlasov_coll_side_types(L);
  gkyl_register_vlasov_schunk_nagy_types(L);

  eqn_openlibs(L);
  emission_openlibs(L);
  app_openlibs(L);
}

#endif

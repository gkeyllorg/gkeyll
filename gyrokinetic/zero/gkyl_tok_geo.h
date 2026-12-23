#pragma once

#include <math.h>
#include <stdbool.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_efit.h>
#include <gkyl_evalf_def.h>
#include <gkyl_math.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_position_map.h>

typedef struct gk_geometry gk_geometry;

// Some cumulative statistics
struct gkyl_tok_geo_stat {
  long nquad_cont_calls; // num calls from quadrature
  long nroot_cont_calls; // num calls from root-finder
};

typedef void (*plate_func)(double s, double *RZ);

// Explicit material target on the unchanged EQDSK limiter. Segment i joins
// vertex i to (i+1)%limiter_n. Supply a connected, nonclosed sequence in either
// file order or its reverse; no device-dependent divertor labels are inferred.
struct gkyl_tok_geo_wall_target {
  int num_segments;
  const int *segments;
};

// Type of flux surface
enum gkyl_tok_geo_type {
  // Full blocks to be used as stand alone simulations
  GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT, // Full Outboard SOL of double-null (DN) configuration
  GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN, // Full Inboard SOL of DN configuration
  GKYL_GEOMETRY_TOKAMAK_LSN_SOL, // Full SOL of a lower single-null (LSN) configuration
  GKYL_GEOMETRY_TOKAMAK_USN_UP, // Full SOL of an upper single-null (USN) configuration -- not yet implemented
  GKYL_GEOMETRY_TOKAMAK_CORE, // Full core

  // 6 SOL Block Types for DN multi-block simulations
  GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO, // Section of outboard SOL below lower xpt
  GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID, // Section of outboard SOL between xpts
  GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP, // Section of outboard SOL above upper xpt
  GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO, // Section of inboard SOL below lower xpt
  GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID, // Section of inboard SOL between xpts
  GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP, // Section of inboard SOL above upper xpt

  // 3 SOL Block Types for LSN multi-block simulations
  GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO, // Outboard divertor leg of LSN
  GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID, // Middle portion of LSN SOL between X-points
  GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP, // Inboard divertor leg of LSN

  // PF Block types that can be used with SN or DN configurations in multi-block simulations
  GKYL_GEOMETRY_TOKAMAK_PF_UP_L, // Left half of Private flux region at top (inboard upper plate to upper xpt)
  GKYL_GEOMETRY_TOKAMAK_PF_UP_R, // Right half of Private flux region at top (upper xpt to outboard upper plate)
  GKYL_GEOMETRY_TOKAMAK_PF_LO_L, // Left half of Private flux region at bottom (lower xpt to inboard lower plate)
  GKYL_GEOMETRY_TOKAMAK_PF_LO_R, // Right half of Private flux region at bottom (outboard lower plate to lower xpt)

  // Core Block types that can be used with SN or DN configurations in multi-block simulations
  GKYL_GEOMETRY_TOKAMAK_CORE_L, // Left half of core (upper to lower xpt)
  GKYL_GEOMETRY_TOKAMAK_CORE_R, // Right half of core (lower to upper xpt)

  GKYL_GEOMETRY_TOKAMAK_IWL // Inner Wall Limited
};

struct tok_wall_trial;

struct gkyl_tok_geo {
  struct gkyl_efit *efit;

  struct gkyl_rect_grid rzgrid; // RZ grid on which psi(R,Z) is defined
  struct gkyl_range rzlocal; // local range over which psiRZ is defined
  struct gkyl_range rzlocal_ext; // extended range
  struct gkyl_rect_grid rzgrid_cubic; // RZ grid on which the cubic rep of psi(R,Z) is defined
  struct gkyl_range rzlocal_cubic; // local range over which the cubic rep of psiRZ is defined
  struct gkyl_range rzlocal_cubic_ext; // extended range
  struct gkyl_basis rzbasis; // basis functions for R,Z grid
  struct gkyl_basis rzbasis_cubic; // cubic basis functions for R,Z grid
  int num_rzbasis; // number of basis functions in RZ
  const struct gkyl_array *psiRZ; // psi(R,Z) DG representation
  const struct gkyl_array *psiRZ_cubic; // cubic psi(R,Z) DG representation
  // Conservative enclosure of psi over each RZ cell (2 components, lo and
  // hi). Lets the R-root scan skip cells that cannot hold the requested
  // level set. NULL when the enclosure does not apply.
  struct gkyl_array *psi_cell_bounds;
  // Coarse enclosure over runs of psi_block_size neighbouring R cells, so a
  // whole run can be rejected with one test. NULL when unavailable.
  double *psi_block_bounds;
  int psi_block_size;
  int psi_num_blocks;
  struct gkyl_basis_ops_evalf *evf; // wrapper for cubic evaluation

  struct gkyl_rect_grid fgrid; // flux grid for fpol
  struct gkyl_range frange; // flux range
  struct gkyl_range frange_ext; // extended range
  struct gkyl_basis fbasis; // psi basis for fpol
  const struct gkyl_array *fpoldg; // fpol(psi) dg rep
  const struct gkyl_array *fpolprimedg; // fpol'(psi) dg rep
  const struct gkyl_array *qdg; // q(psi) dg rep

  double cocos_psi_factor; // sigma_RphiZ*sigma_Bp/(2*pi)^eBp.
  int theta_orientation; // Reference contour traversal relative to B_p (+1 or -1).
  double sibry; // psi of separatrix as given by EFIT
  double psisep; // Separatrix flux of the selected psi(R,Z) reconstruction.
  double zmaxis; // z of magnetic axis
  // rleft : If you are in a circular kind of region (like a single null SOL or the core) and
  // theta is greater than theta of the upper turning point (so we have already traced the
  // entire right half of the surface), nodes/roots with R closest to rleft will be chosen.
  double rleft;
  double rright;
  // rmin : No root with R < rmin will ever be chosen. rmin is interpreted as maybe a machine
  // boundary. So, no node will be placed at r < rmin.
  double rmin;
  double rmax;

  // Flag and functions to specify the plate location/shape in RZ coordinates
  // The functions should specify R(s) and Z(s) on the plate where s is a parameter \in [0,1]
  //
  // RESOLUTION FLOOR. The strike point is found by sampling the plate at 512
  // uniform values of s and bracketing sign changes of psi(plate(s)) - psi0.
  // Two consequences a plate author needs to know, both measured (gate 4):
  //
  //   * Two crossings of the same flux surface separated by less than the
  //     sample spacing, 1/512 of the plate parameter, are not resolved.
  //   * A crossing that is TANGENT -- the plate grazes the surface without
  //     passing through it -- is not found at all, because there is no sign
  //     change to bracket.
  //
  // In both cases the library REFUSES the domain (TOK_GEO_ACTIVE_PLATE_FAILED)
  // rather than guessing a strike point, so the failure is conservative. Shape
  // a plate with features coarser than 1/512 of its length, and avoid grazing
  // incidence, or expect a rejection you have to diagnose.
  // For single null, the "lower" plate is the outboard plate and the "upper plate" is the inboard plate
  // For IWL, when s=0, the plate function must return the coordinates of the corner of the limiter plate
  // at the inboard midplane which lies on the LCFS.
  bool plate_spec;
  // Continue an insufficient plate on the actual EQDSK limiter. Default off.
  bool extend_to_limiter;
  plate_func plate_func_lower;
  plate_func plate_func_upper;
  struct gkyl_tok_geo_wall_target divertor_wall[2]; // owned copies; callback lower/upper slots

  struct {
    int max_iter;
    double eps;
  } root_param;
  struct {
    int max_level;
    double eps;
  } quad_param;

  bool inexact_roots; // If true we will allow approximate roots when no root is found
  bool use_cubics; // If true will use the cubic rep of psi rather than the quadratic representation
  bool use_hyperbolic_numbers; // Select the hyperbolic radial solver instead of bracketed Newton.
  bool is_verbose; // Print construction diagnostics (gkyl_tok_geo_grid_inp.is_verbose).

  // pointer to root finder (depends on polyorder)
  struct RdRdZ_sol (*calc_roots)(
    const double *psi, double psi0, double Z, double xc[2], double dx[2]
  );

  double (*calc_grad_psi)(const double *psih, const double eta[2], const double dx[2]);

  struct gkyl_tok_geo_stat stat;
  struct gkyl_array *mc2p_nodal_fd;
  struct gkyl_range *nrange;
  double *dzc;

  // The enclosures above (psi_cell_bounds, psi_block_*) for the cubic
  // representation psiRZ_cubic on rzgrid_cubic. Built only with use_cubics;
  // NULL otherwise.
  struct gkyl_array *psi_cell_bounds_cubic;
  double *psi_block_bounds_cubic;
  int psi_block_size_cubic;
  int psi_num_blocks_cubic;
  // The cubic tensor basis under exchange of its coordinates:
  // b_k(x, y) = b_{cubic_transpose[k]}(y, x). Lets the Z-root solve at fixed R
  // reuse the R-root coefficients. cubic_transpose_ok is false if no such
  // permutation was found, and the Z solve then keeps its sampling scan.
  int cubic_transpose[16];
  bool cubic_transpose_ok;
  struct tok_wall_trial *wall_trial; // Borrowed construction-only trial context; NULL normally.
};

// Inputs to create a new GK geometry creation object

enum gkyl_tok_geo_xptcut_trial_failure {
  GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_OK = 0, // No trial failure has been recorded.
  GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_INVALID_PARAMETER, // Invalid trial input or unavailable equilibrium.
  GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_CONTOUR, // Flux-contour tracking or displacement bounds failed.
  GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_BRANCH, // Displacement selected a different contour branch.
  GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_TRACE_ORDERING, // Trace points lost their required ordering.
  GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_NONFINITE_MAP, // A required map sample or metric input is nonfinite or invalid.
  GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_CELL_JACOBIAN, // Sampled cell determinant is degenerate or has invalid orientation.
  GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_METRIC_JACOBIAN, // Production metric determinant or derived metric is invalid.
  GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_REMOTE_FAILURE, // Block-rank agreement failed without a more specific local reason.
  GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_OPOINT // The requested physical region failed deferred O-point validation.
};

// Status shared by one diagnostic optimizer trial and the mapping/metric
// builders. Applications should leave the corresponding trial pointer unset.
struct gkyl_tok_geo_xptcut_trial_status {
  bool contour_valid; // Contour tracking and displacement-bound checks passed.
  bool branch_valid; // Displaced points remain on the intended contour branch.
  bool trace_ordering_valid; // Traced points preserve their required order.
  bool finite_map_valid; // Required map samples and metric prerequisites are finite and valid.
  bool cell_jacobian_valid; // Sampled cell determinants pass magnitude and orientation guards.
  bool jacobian_valid; // Production metric determinants and derived quantities are valid.
  int jacobian_sign; // Accepted determinant orientation; zero until established.
  int first_failure_reason; // First local failure enum value, or a failure propagated from another rank.
  double max_realized_displacement; // Largest measured displacement along a flux contour [m].
  double
    min_cell_jacobian_margin; // Smallest determinant magnitude divided by its tangent-norm scale.
};

// Inputs to create geometry for a specific computational grid
struct gkyl_tok_geo_grid_inp {
  struct gkyl_rect_grid cgrid;
  struct gkyl_basis cbasis;
  enum gkyl_tok_geo_type ftype; // type of geometry
  bool half_domain; // For use in double null simulations
  // If true, will set the domain to be the lower
  // half of the tokamak (below Z=0)

  double rclose; // closest R to region of interest to discriminate
  double rleft; // closest R to inboard SOL
  double rright; // closest R to outboard SOL
  double rmin, rmax; // Minimum and Maximum R of the machine
  double zmin, zmax; // extents of Z for integration
  double zmin_left, zmin_right; // for lower single null and PF cases diff b/t in and outboard side
  double zmax_left, zmax_right; // for upper single null and PF cases diff b/t in and outboard side

  // For a half-domain double-null SOL, supply either or both plate curves when plate_spec is true.
  // A missing curve is the reflection of its partner about Z=zmaxis.
  bool plate_spec; // whether a shape function is provided for divertor plates
  // Continue an insufficient plate on the actual EQDSK limiter. Default off.
  bool extend_to_limiter; // whether a shape function is provided for divertor plates
  // With extension enabled, explicit wall arcs replace the corresponding
  // material plate target. Slot 0 is plate_func_lower, slot 1 plate_func_upper
  // (LSN: outboard/inboard, not geometric lower/upper). Zero entries preserve
  // the original plate policy. Inputs are copied. Native material-face maps
  // follow the wall bends; strike-point chords only visualize that curved face.
  struct gkyl_tok_geo_wall_target divertor_wall[2];

  // Reject a grid that leaves the equilibrium's vessel outline. Default off:
  // the outline is then not consulted for containment (reported as
  // TOK_GEO_WALL_NOT_ENFORCED when is_verbose is set). When on, the outline must be usable (gkyl_tok_wall_usable); an absent,
  // degenerate or malformed outline is rejected, since containment cannot be
  // judged against it. Every tokamak block of a multiblock app must declare
  // the same value.
  bool enforce_wall;
  plate_func plate_func_lower; // lower plate specification. Gives R,Z in terms of s \in [0,1]
  plate_func plate_func_upper; // upper plate specification. Gives R,Z in terms of s \in [0,1]
  // In a lower single null "lower" is the outer divertor and
  // "upper" is the inner divertor

  bool inexact_roots; // If true we will allow approximate roots when no root is found
  bool use_cubics; // If true will use the cubic rep of psi rather than the quadratic representation
  bool use_hyperbolic_numbers; // Select the hyperbolic radial solver instead of bracketed Newton.
  // Print construction diagnostics to stderr. Default off: only errors and
  // warnings are printed. The gyrokinetic app sets it from
  // gkyl_gyrokinetic_geometry.is_verbose.
  bool is_verbose;
  bool check_opoints; // Internal: finish multiblock O-point validation after resolving built-in maps.
  bool
    redistribute_theta; // Opt in to retained radial-row redistribution for straight_xpt_ray (components 4--6).
  bool relaxed_xptcut; // Route supported half-domain X-point cuts through
    // the delta-s parameterization. The initial mode
    // enforces delta_s=0 and is exactly the straight ray.
  bool relaxed_xptcut_sweep; // Master enable for a nonzero delta-s: with
    // this false, relaxed_xptcut_delta_s_coeff
    // is ignored and the X-point cut stays exactly the
    // straight ray regardless of its value. Used
    // both for diagnostic-only sweeps/trials and,
    // once a coefficient has been selected and
    // guard-checked, for the applied production
    // choice -- it does not by itself imply
    // either.
  double relaxed_xptcut_delta_s_coeff; // Peak B1 coefficient [m].
  double relaxed_xptcut_delta_s_bound; // Hard displacement bound [m].
  bool relaxed_xptcut_optimize; // Run the diagnostic bounded optimizer.
  bool relaxed_xptcut_optimizer_trial; // Internal trial marker.
  struct gkyl_tok_geo_xptcut_trial_status
    *relaxed_xptcut_trial_status; // Internal trial status; otherwise NULL.

  // Parameters for root finder: leave unset to use defaults
  struct {
    int max_iter; // typically 20
    double eps; // typically 1e-10
  } root_param;
  // Parameters for nmumerical quadrature: leave unset to use default
  struct {
    int max_levels; // typically 6-7
    double eps; // typically 1e-10
  } quad_param;
  bool straight_core_xpt_ray; // Use the X-point ray mapping on CORE_L and CORE_R.
  bool
    straight_xpt_ray; // Use straight X-point rays for the LSN core X-point cut and split core, PF and DN SOL blocks.
  // Split core, DN SOL and PF blocks use the rays to trace each row and place their cuts at the separatrix arc fractions.

  // Normalized separatrix interval assigned by the extent query, ordered as for outward-increasing psi.
  double arc_frac_lo, arc_frac_hi;
  bool arc_frac_valid; // True when the query returned a finite, increasing interval.
  // Computational theta bounds of the complete block. Keep these when cropping the grid.
  // To relabel the block, change these bounds and retain the assigned arc fractions.
  double block_theta_lo, block_theta_up;
};

// A usable vessel outline: enough finite vertices to bound a region. This is the
// single predicate behind every wall decision; the enforcement sites must not
// re-derive it, or they will disagree the way the reader and its consumers did.
static inline bool
gkyl_tok_wall_usable(const struct gkyl_efit *e)
{
  return e && e->limiter_status == 1 && e->limiter_n >= 3 && e->limiter_R && e->limiter_Z;
}

enum gkyl_tok_wall_policy {
  GKYL_TOK_WALL_POLICY_ENFORCE = 0, // requested, usable outline: enforce containment
  GKYL_TOK_WALL_POLICY_NOT_ENFORCED, // not requested: build without containment tests
  GKYL_TOK_WALL_POLICY_REJECT_UNUSABLE, // requested, but the outline is absent or degenerate
  GKYL_TOK_WALL_POLICY_REJECT_MALFORMED // requested, but the outline record is unreadable
};

// Decide the vessel-outline policy for one block. Pure: the caller reports, with
// its own context. Absence of a wall is deliberately NOT treated as being
// outside one -- that conflation is what made wall-less equilibria unbuildable.
static inline enum gkyl_tok_wall_policy
gkyl_tok_wall_policy_for(const struct gkyl_tok_geo_grid_inp *inp, const struct gkyl_efit *e)
{
  if (!(inp && inp->enforce_wall)) {
    return GKYL_TOK_WALL_POLICY_NOT_ENFORCED;
  }
  if (gkyl_tok_wall_usable(e)) {
    return GKYL_TOK_WALL_POLICY_ENFORCE;
  }
  return e && e->limiter_status == -1 ? GKYL_TOK_WALL_POLICY_REJECT_MALFORMED :
                                        GKYL_TOK_WALL_POLICY_REJECT_UNUSABLE;
}

// Name for diagnostics, so every site reports the same reason string.
static inline const char *
gkyl_tok_wall_policy_reason(enum gkyl_tok_wall_policy p)
{
  switch (p) {
    case GKYL_TOK_WALL_POLICY_ENFORCE:
      return "enforced";
    case GKYL_TOK_WALL_POLICY_NOT_ENFORCED:
      return "not_requested";
    case GKYL_TOK_WALL_POLICY_REJECT_UNUSABLE:
      return "requested_but_outline_unusable";
    case GKYL_TOK_WALL_POLICY_REJECT_MALFORMED:
      return "requested_but_outline_malformed";
  }
  return "unknown";
}

/**
 * Create new updater to compute the geometry needed in GK
 * simulations.
 *
 * @param efit_inp Input parameters related to EFIT data
 * @param grid_inp Input parameters related to computational grid
 */
struct gkyl_tok_geo *gkyl_tok_geo_new(
  const struct gkyl_efit_inp *inp, const struct gkyl_tok_geo_grid_inp *grid_inp
);

/**
 * Project a full-contour q profile at Gauss-Legendre nodes on a 1D physical-psi grid.
 * Closed contours give signed COCOS q; open contours give full-connection winding.
 * Split blocks on the same branch use the same complete contour.
 *
 * @param geo Tokamak equilibrium (host).
 * @param inp Branch and plate specification.
 * @param grid One-dimensional physical-psi grid, without a position map.
 * @param basis One-dimensional modal basis.
 * @param qprofile Output array of grid->cells[0] cells, without ghosts.
 */
void gkyl_tok_geo_calc_qprofile(
  struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp,
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *basis, struct gkyl_array *qprofile
);

/**
 * Calculate Cy=(R_omp(psi_ref)-R_axis)/|q(psi_ref)|, sampling the projected q profile.
 *
 * @param geo Tokamak equilibrium (host).
 * @param inp Branch and plate specification.
 * @param grid One-dimensional physical-psi grid.
 * @param poly_order Polynomial order of the q profile.
 * @param psi_ref Reference flux, within grid bounds.
 * @return Positive reference binormal scale in meters (nonfinite if no OMP root or q is zero).
 */
double gkyl_tok_geo_calc_Cy(
  struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp,
  const struct gkyl_rect_grid *grid, int poly_order, double psi_ref
);

/**
 * Get R(psi,Z) for specified psi and Z. Multiple roots may be returned,
 * or none. The caller must allocate all output arrays for nmaxroots entries.
 *
 * @param geo Geometry object.
 * @param psi Poloidal flux value.
 * @param Z Vertical coordinate.
 * @param nmaxroots Maximum number of roots to return.
 * @param R Output radii of the roots.
 * @param dRdZ Output dR/dZ along each contour branch.
 * @param dR Output radial component of an unnormalized contour tangent.
 * @param dZ Output vertical component of an unnormalized contour tangent.
 * @return Number of roots returned, or zero if none are found.
 */
int gkyl_tok_geo_R_psiZ(
  const struct gkyl_tok_geo *geo, double psi, double Z, int nmaxroots, double *R, double *dRdZ,
  double *dR, double *dZ
);

/**
 * Integrate along a specified psi countour and return its length. The
 * contour must lie completely inside the RZ domain of the psiRZ DG
 * field. The @a rclose parameter is used to select amongst the
 * multiple possible countours with the same psi. Foe example, to
 * select a flux surface on the outboard side of a double-null
 * configuration choose rclose to be Rmax.
 *
 * @param geo Geometry object
 * @param psi Psi value of contour
 * @param zmin Starting z location
 * @param zmax Ending z location
 * @param rclose Value of radial coordinate to discrimate between multiple
 *    contours
 * @return Length of contour
 */
double gkyl_tok_geo_integrate_psi_contour(
  const struct gkyl_tok_geo *geo, double psi, double zmin, double zmax, double rclose
);

/**
 * Compute physical coordinates (mapc2p)  given computational coordinates
 *
 * @param geo Geometry object
 * @param xn computational coordinates
 * @param ret physical coordinates
 */
void gkyl_tok_geo_mapc2p(
  const struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp, const double *xn,
  double *ret
);

/**
 * Compute geometry (mapc2p) on a specified computational grid.
 *
 * @param up gk_geometry object
 * @param nodal range of computational grid
 * @param dzc grid spacing of nodal range
 * @param geo gkyl_tok_geo object with efit dats and root finder specs 
 * @param inp tok_geo_grid_inp Input structure for creating mapc2p
 * @param position_map position map object
 */
void gkyl_tok_geo_calc(
  struct gk_geometry *up, struct gkyl_range *nrange, struct gkyl_tok_geo *geo,
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_position_map *position_map
);

/**
 * Compute geometry (mapc2p) on a specified computational grid.
 *
 * @param up gk_geometry object
 * @param nodal range of computational grid
 * @param dzc grid spacing of nodal range
 * @param geo gkyl_tok_geo object with efit dats and root finder specs 
 * @param inp tok_geo_grid_inp Input structure for creating mapc2p
 * @param position_map position map object
 */
void gkyl_tok_geo_calc_interior(
  struct gk_geometry *up, struct gkyl_range *nrange, double dzc[3], struct gkyl_tok_geo *geo,
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_position_map *position_map
);

/**
 * Compute geometry (mapc2p) on a specified computational grid.
 *
 * @param up gk_geometry object
 * @param nodal range of computational grid
 * @param dzc grid spacing of nodal range
 * @param geo gkyl_tok_geo object with efit dats and root finder specs 
 * @param inp tok_geo_grid_inp Input structure for creating mapc2p
 * @param position_map position map object
 */
void gkyl_tok_geo_calc_surface(
  struct gk_geometry *up, int dir, struct gkyl_range *nrange, double dzc[3],
  struct gkyl_tok_geo *geo, struct gkyl_tok_geo_grid_inp *inp,
  struct gkyl_position_map *position_map
);

/**
 * Compute the poloidal bounds of a block and record the normalized separatrix interval they assign.
 *
 * @param inp Block configuration. Receives the arc fractions, their validity and the complete block theta bounds.
 * @param geo Tokamak geometry supplying the active equilibrium and traversal direction.
 * @param theta_lo Output lower computational poloidal bound [rad].
 * @param theta_up Output upper computational poloidal bound [rad].
 */
void gkyl_tok_geo_set_extent(
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, double *theta_lo, double *theta_up
);

/**
 * Measure a complete block's poloidal separatrix arc, independent of its theta labels or grid crop.
 * Supports split DN SOL, private-flux and split-core blocks, and the single-null closed core and
 * three split LSN SOL blocks. Enable straight_xpt_ray, or straight_core_xpt_ray for a split core.
 * Sizing either split-core branch requires both midplane crossings. Sizing either private-flux leg
 * requires both strikes for that X-point.
 *
 * @param inp Block topology, search bounds and plates.
 * @param geo Existing tokamak equilibrium supplying the active flux reconstruction.
 * @return Length [m], or -1 for an unsupported block, disabled option, missing required X-points
 *   or untraceable separatrix.
 */
double gkyl_tok_geo_separatrix_arc(
  const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo
);

/**
 * Return cumulative statistics from geometry computations
 *
 * @param geo Geometry object
 * @return Cumulative statistics
 */
struct gkyl_tok_geo_stat gkyl_tok_geo_get_stat(const struct gkyl_tok_geo *geo);

/**
 * Does this block take the extended, topology-aware construction?
 *
 * Exposed because it is a property of a block that its NEIGHBOURS need to
 * agree with.  The extended path reparameterizes a block's separatrix row (the
 * theta ladder, and the |grad psi| poloidal measure) while the legacy path does
 * not, so two blocks that share that row and disagree about taking it will
 * place different nodes along it -- an X-point cut error that is invisible per block
 * and grows with resolution.  A multiblock consistency check needs to ask this
 * question of both sides of an interface, so the predicate lives here rather
 * than being restated where it is checked.
 *
 * @param inp Grid input for one block
 * @return true if this block uses the extended construction
 */
bool gkyl_tok_geo_uses_extended_construction(const struct gkyl_tok_geo_grid_inp *inp);

/**
 * Delete updater.
 *
 * @param geo Geometry object to delete
 */
void gkyl_tok_geo_release(struct gkyl_tok_geo *geo);

/**
 * Check active material endpoints at a requested flux, without writing a grid.
 * Uses mapping's leg/window checks, target ownership and connected limiter
 * continuation for both supplied and reflected callbacks.
 *
 * @param geo Equilibrium, callbacks and optional wall targets.
 * @param inp Block topology, half-domain flag and radial bounds.
 * @param psi Requested physical flux in the equilibrium's native convention.
 * @return True if all active endpoints have admissible strikes; this does not
 *   certify that the complete contour or grid can be constructed.
 */
bool gkyl_tok_geo_check_plate_coverage(
  const struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp, double psi
);

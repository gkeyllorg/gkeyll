#pragma once
#include <gkyl_tok_geo_priv.h>
#include <gkyl_alloc.h>
#include <gkyl_util.h>
#include <stdint.h>
#include <string.h>

// Opaque, operation-owned tracing caches; never shared between concurrent operations.
struct tok_optional_workspace;
struct tok_wall_trial;

/**
 * Allocate an empty workspace for one optional geometry or sizing operation.
 *
 * @param trial Borrowed trial context; NULL for ordinary construction.
 * @return Owned workspace; release after the operation completes.
 */
struct tok_optional_workspace *tok_optional_workspace_new(struct tok_wall_trial *trial);

/**
 * Release cached traces and all storage owned by a workspace.
 *
 * @param work Owned workspace; must not be used after this call.
 */
void tok_optional_workspace_release(struct tok_optional_workspace *work);

/**
 * Select only explicitly requested component 4--6 construction features.
 *
 * @param inp Block input supplying the optional feature flags.
 * @return True when the additional construction policy is requested.
 */
static inline bool
tok_optional_requested(const struct gkyl_tok_geo_grid_inp *inp)
{
  return inp->redistribute_theta || inp->extend_to_limiter || inp->enforce_wall ||
         inp->relaxed_xpt_seam || inp->relaxed_xpt_seam_optimize ||
         inp->relaxed_xpt_seam_optimizer_trial;
}

static inline bool
tok_ext_construction(const struct gkyl_tok_geo_grid_inp *inp)
{
  return inp->straight_xpt_ray;
}

/**
 * Return the complete block's theta width, including when its grid is cropped.
 *
 * @param inp Block input in the reference traversal.
 * @param lo Output lower theta bound of the complete block.
 * @return Reference interval width.
 */
static inline double
tok_optional_theta_width(const struct gkyl_tok_geo_grid_inp *inp, double *lo)
{
  double up = inp->block_theta_up;
  *lo = inp->block_theta_lo;
  if (!gkyl_is_dfinite(*lo) || !gkyl_is_dfinite(up) || !(up > *lo)) {
    *lo = inp->cgrid.lower[2];
    up = inp->cgrid.upper[2];
  }
  return up - *lo;
}

static inline void
tok_set_arc_interval(const struct gkyl_tok_geo_grid_inp *inp, struct arc_length_ctx *a)
{
  double lo, w = tok_optional_theta_width(inp, &lo), up = lo + w;
  // A geometry-supplied interval wins: it does not move when the extent does,
  // which is the entire point of making it explicit.
  if (inp->arc_frac_valid) {
    a->arc_lo = inp->arc_frac_lo * a->arcL_tot;
    a->arc_hi = inp->arc_frac_hi * a->arcL_tot;
  } else {
    a->arc_lo = (lo + M_PI) / 2 / M_PI * a->arcL_tot;
    a->arc_hi = (up + M_PI) / 2 / M_PI * a->arcL_tot;
  }
  a->arc_darc_dtheta = w > 0.0 ? (a->arc_hi - a->arc_lo) / w : a->arcL_tot / (2.0 * M_PI);
  a->arc_interval_valid = w > 0.0 && gkyl_is_dfinite(a->arc_lo) && gkyl_is_dfinite(a->arc_hi);
}

static inline double
tok_arc_from_theta(
  const struct gkyl_tok_geo_grid_inp *inp, const struct arc_length_ctx *a, double theta
)
{
  double lo, w = tok_optional_theta_width(inp, &lo);
  return a->arc_lo + (theta - lo) / w * (a->arc_hi - a->arc_lo);
}

static inline double
integrate_psi_contour_memo(
  const struct gkyl_tok_geo *geo, double psi, double zmin, double zmax, double rclose,
  bool use_memo, bool fill_memo, double *memo
)
{
  struct arc_length_ctx row = {.geo = geo, .psi = psi};
  double result =
    tok_integrate_psi_contour_memo(&row, zmin, zmax, rclose, use_memo, fill_memo, memo);
  gkyl_free(row.face_z);
  gkyl_free(row.dg_pieces);
  return result;
}

// Experimental reuse of the existing bounded extended turning-point finder.
bool tok_ext_turning_point(
  const struct gkyl_tok_geo_grid_inp *inp, const struct gkyl_tok_geo *geo, double psi, bool upper,
  double *rturn, double *zturn
);

/**
 * Locate a flux row's endpoints and prepare its arc-length state.
 *
 * @param inp Block endpoint and normalization inputs.
 * @param geo Equilibrium and mutable block geometry state.
 * @param arc_ctx Row tracing state to populate.
 * @param pctx Plate root-solving context.
 * @param psi_curr Row flux.
 * @param alpha_curr Field-line label.
 * @param arc_memo Arc-integration cache for the row.
 * @param arc_memo_left Arc-integration cache for the inboard branch.
 * @param arc_memo_right Arc-integration cache for the outboard branch.
 * @param work Tracing workspace owned by the current operation.
 */
void tok_optional_find_endpoints(
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, struct arc_length_ctx *arc_ctx,
  struct plate_ctx *pctx, double psi_curr, double alpha_curr, double *arc_memo,
  double *arc_memo_left, double *arc_memo_right, struct tok_optional_workspace *work
);

/* Initialize only the state needed by the ordered X-point mapping.  Unlike
 * tok_optional_find_endpoints, this does not integrate and invert the legacy
 * independently normalized contour-arclength map. */
void tok_prepare_ordered_map(
  struct gkyl_tok_geo_grid_inp *inp, struct arc_length_ctx *arc_ctx, double psi_curr
);

bool tok_xpt_classify_branch_at_point(
  const struct gkyl_tok_geo_grid_inp *inp, const struct arc_length_ctx *arc_ctx, double Rpoint,
  double Zpoint, double psi, bool *resolved, bool *on_right
);

/**
 * Set theta extents and equilibrium state for optional arc normalization.
 *
 * @param inp Block inputs; receives measured arc information.
 * @param geo Equilibrium and mutable block geometry state.
 * @param theta_lo Output lower computational extent.
 * @param theta_up Output upper computational extent.
 * @param work Tracing workspace owned by the current operation.
 */
void tok_optional_geo_set_extent(
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, double *theta_lo, double *theta_up,
  struct tok_optional_workspace *work
);

/*
 * Used to set arc_ctx attributes before using ridders to find z
*/
void tok_optional_set_ridders(
  struct gkyl_tok_geo_grid_inp *inp, struct arc_length_ctx *arc_ctx, double psi_curr,
  double arcL_curr, double *rclose, double *ridders_min, double *ridders_max
);

// Fallback only after the original plate has no resolved intersection.
// Follows a connected wall continuation from an endpoint, never a global wall root.
bool tok_limiter_plate_intersection(
  const struct gkyl_tok_geo *geo, plate_func plate, double psi, double *R, double *Z
);

// A configured target is authoritative: never fall back to a different wall
// region or an old callback when this target has no unique native flux root.
int tok_divertor_wall_slot(const struct gkyl_tok_geo *geo, plate_func plate);
bool tok_divertor_wall_intersection(
  const struct gkyl_tok_geo *geo, int slot, double psi, double *r, double *z
);

// 0: covered; 1: only an explicit enabled wall target lacks an admissible strike;
// 2: an original/extension-disabled plate lacks coverage. Only status 1 is
// eligible for a reported inward rho retry, with fixed bounds still covered.
int tok_plate_coverage_status(
  const struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp, double psi
);

/**
 * Resolve a material point with common root selection and inactive-target fallback.
 *
 * @param inp Block topology, radial window and half-domain flag.
 * @param geo Equilibrium with callbacks and optional targets.
 * @param lower Requested material callback slot.
 * @param psi Requested flux.
 * @param rz Output physical strike [m].
 * @return True for a strike on the requested leg inside the radial window.
 */
bool tok_optional_plate_point(
  const struct gkyl_tok_geo_grid_inp *inp, const struct gkyl_tok_geo *geo, bool lower, double psi,
  double rz[2]
);

struct tok_wall_context;

/**
 * Test a point against the vessel and this operation's declared plate regions.
 *
 * @param efit Borrowed equilibrium owning the vessel.
 * @param p Physical R,Z point [m].
 * @param wall Borrowed containment context; NULL checks the vessel alone.
 * @return True for an inside or on-boundary point.
 */
bool tok_wall_point_inside(
  const struct gkyl_efit *efit, const double p[2], const struct tok_wall_context *wall
);

/**
 * Estimate a segment's excursion outside the admitted region, for reporting only.
 *
 * @param efit Borrowed equilibrium owning the vessel.
 * @param a First physical R,Z endpoint [m].
 * @param b Last physical R,Z endpoint [m].
 * @param wall Borrowed containment context; NULL checks the vessel alone.
 * @return Estimated distance outside the outline [m]; never a containment verdict.
 */
double tok_wall_segment_excursion(
  const struct gkyl_efit *efit, const double a[2], const double b[2],
  const struct tok_wall_context *wall
);

/**
 * Test an entire straight segment, including crossings of a concave boundary.
 *
 * @param efit Borrowed equilibrium owning the vessel.
 * @param a First physical R,Z endpoint [m].
 * @param b Last physical R,Z endpoint [m].
 * @param wall Borrowed containment context; NULL checks the vessel alone.
 * @return True if the whole represented edge is admitted.
 */
bool tok_wall_segment_inside(
  const struct gkyl_efit *efit, const double a[2], const double b[2],
  const struct tok_wall_context *wall
);

// This project builds with -ffast-math, which can erase gkyl_is_dfinite() checks.
// Inspect the IEEE-754 exponent without floating-point comparisons.
static inline bool
tok_geo_finite(double value)
{
  uint64_t bits;
  memcpy(&bits, &value, sizeof bits);
  volatile uint64_t exponent = bits & UINT64_C(0x7ff0000000000000);
  return exponent != UINT64_C(0x7ff0000000000000);
}

/**
 * Test the entire represented quadratic (or linear) boundary curve.
 *
 * @param efit Borrowed equilibrium owning the vessel.
 * @param p0 First physical R,Z point [m].
 * @param pm Midpoint of the parameterized curve [m].
 * @param p1 Last physical R,Z point [m].
 * @param wall Borrowed containment context; NULL checks the vessel alone.
 * @return True if the whole curve is admitted.
 */
bool tok_wall_curve_inside(
  const struct gkyl_efit *efit, const double p0[2], const double pm[2], const double p1[2],
  const struct tok_wall_context *wall
);

/**
 * Build an LSN row in the workspace and measure its exact contour arcs.
 *
 * @param geo Equilibrium supplying the flux surface.
 * @param psi Row flux.
 * @param zmin_right Outboard strike height [m].
 * @param zmax Height joining the outboard and inboard branches [m].
 * @param zmin_left Inboard strike height [m].
 * @param rright Outboard radial root reference [m].
 * @param rleft Inboard radial root reference [m].
 * @param arc_right Optional output arc from outboard strike to the top [m].
 * @param arc_tot Optional output total row arc [m].
 * @param sep_arcs Optional four separatrix arcs, split at both X-point encounters and the top [m].
 * @param work Tracing workspace owned by the current operation.
 * @return True on success; false when a required trace or separatrix split is unavailable.
 */
bool tok_optional_lsn_row(
  const struct gkyl_tok_geo *geo, double psi, double zmin_right, double zmax, double zmin_left,
  double rright, double rleft, double *arc_right, double *arc_tot, double sep_arcs[4],
  struct tok_optional_workspace *work
);

// How finely the plate root finder resolves a declared plate: uniform samples
// in s on [0,1] (tok_plate_flux_intersection). The wall pocket samples the
// plate the same way, so both see the same plate.
#define TOK_PLATE_NSAMP 512

// The region between a declared plate and the vessel outline, as a closed
// polygon (see tok_wall_pocket_build). n==0: none.
struct tok_wall_pocket {
  int n; // Number of polygon vertices; zero for an absent pocket.
  double *R; // Owned polygon radial coordinates [m].
  double *Z; // Owned polygon vertical coordinates [m].
  const struct gkyl_efit *owner; // Borrowed equilibrium whose declared plate this pocket represents.
};

// Declared-plate regions owned by one block containment operation.
struct tok_wall_context {
  struct tok_wall_pocket pockets[2]; // Owned lower/upper plate polygons and their borrowed owners.
};

/** What tok_wall_pocket_build found about the plate itself. */
struct tok_wall_plate_report {
  bool beyond_band; // some of the plate lies outside the outline by more
    // than the outline resolves there (its sagitta band)
  double rz[2]; // the worst such point; the non-finite value when the
    // plate is not finite
  double beyond_m; // how far past the band it lies there
  double outside_m; // how far outside the outline it lies there
};

/**
 * Build the region between a declared plate and its vessel outline.
 * Plate nodes become polygon vertices. Excursions beyond the outline's
 * resolution band are reported, while the driver's declared plate is retained.
 *
 * @param efit Borrowed owning equilibrium; it must outlive the pocket.
 * @param plate Declared plate callback; NULL fails without creating a pocket.
 * @param reflect Reflect callback coordinates about zmid when true.
 * @param zmid Reflection height [m].
 * @param nnodes Number of additional physical plate nodes.
 * @param nodes Physical R,Z pairs; may be NULL when nnodes is zero.
 * @param pk Output owned polygon; release before rebuilding in the same storage.
 * @param rep Output plate/outline discrepancy report.
 * @return True when a pocket is built; false for missing plate/outline or
 *   nonfinite callback data, leaving pk empty.
 */
bool tok_wall_pocket_build(
  const struct gkyl_efit *efit, plate_func plate, bool reflect, double zmid, int nnodes,
  const double *nodes, struct tok_wall_pocket *pk, struct tok_wall_plate_report *rep
);

/**
 * Release a pocket polygon and clear its borrowed owner.
 *
 * @param pk Pocket to release; its storage remains caller-owned.
 */
void tok_wall_pocket_release(struct tok_wall_pocket *pk);

/**
 * Release both polygons and clear the containment context.
 *
 * @param wall Caller-owned context, left empty and reusable.
 */
void tok_wall_context_release(struct tok_wall_context *wall);

/* Shared reviewed primitives. */
double tok_arc_length_func(double Z, void *ctx);
double tok_dphidtheta_func(double Z, void *ctx);
double tok_bmag_func(double r_curr, double Z, void *ctx);
void tok_curlbhat_func(double psi, double r_curr, double Z, double phi, double *curlbhat, void *ctx);
double tok_qprofile_func(void *ctx);
int tok_geo_xpts(const struct gkyl_tok_geo *geo, const double **r, const double **z);
/**
 * Find vertical intersections of a flux surface at fixed major radius.
 *
 * @param geo Tokamak geometry supplying the active flux representation.
 * @param psi Poloidal flux defining the surface.
 * @param R Major radius of the search line [m].
 * @param nmax Maximum number of intersections to write.
 * @param Z Output vertical coordinates [m], in ascending order, with capacity nmax.
 * @return Number of intersections written, or zero if none were found.
 */
int tok_geo_Z_psiR(const struct gkyl_tok_geo *geo, double psi, double R, int nmax, double *Z);
void tok_contour_derivatives(
  double Zvert, double tangent_R, double tangent_Z, double dTheta_dtheta,
  struct arc_length_ctx *ctx, double deriv[3]
);
/**
 * Evaluate the signed toroidal field function F and optionally its flux derivative.
 * Outside the EFIT profile grid, extend F at the boundary flux as a constant.
 *
 * @param geo Equilibrium supplying the flux profiles and boundary flux.
 * @param psi Requested poloidal flux.
 * @param fpolprime Output dF/dpsi, or NULL to evaluate only F.
 * @return Signed F = R B_phi [T m].
 */
double tok_fpol_at_psi(const struct gkyl_tok_geo *geo, double psi, double *fpolprime);
void tok_verify_contour_orientation(struct gkyl_tok_geo_grid_inp *inp, struct arc_length_ctx *ctx);
/**
 * Evaluate the position-map slope using a positive stencil width and ordered grid bounds.
 *
 * @param gpm Position map for the computational grid.
 * @param ix_map Index of the coordinate map to differentiate.
 * @param x Computational coordinate at which to evaluate the slope.
 * @param delta Finite-difference step in that coordinate. Its magnitude sets the stencil width.
 * @param bound_a First computational grid endpoint.
 * @param bound_b Opposite computational grid endpoint, which may be smaller than bound_a.
 * @return Signed derivative of the mapped coordinate with respect to x.
 */
double tok_position_map_slope(
  const struct gkyl_position_map *gpm, int ix_map, double x, double delta, double bound_a,
  double bound_b
);
/**
 * Evaluate the active equilibrium flux at a point in the poloidal plane.
 *
 * @param geo Tokamak equilibrium and its active DG or cubic flux representation.
 * @param R Major radius [m].
 * @param Z Vertical coordinate [m].
 * @return Poloidal flux at (R, Z).
 */
double tok_eval_psi_rz(const struct gkyl_tok_geo *geo, double R, double Z);
/**
 * Intersect the local chord normal with the requested flux surface.
 *
 * @param geo Equilibrium supplying the active flux.
 * @param psi Requested flux.
 * @param r0 Radius of the starting point on the chord [m].
 * @param z0 Height of the starting point on the chord [m].
 * @param dr Radial chord component [m].
 * @param dz Vertical chord component [m].
 * @param r Output radius [m].
 * @param z Output height [m].
 * @return True if the local normal intersects the contour within half a chord.
 */
bool tok_chord_normal_solve(
  const struct gkyl_tok_geo *geo, double psi, double r0, double z0, double dr, double dz, double *r,
  double *z
);
/**
 * Bisect a contour piece and estimate its arc from the change in chord length.
 *
 * @param geo Equilibrium supplying the active flux.
 * @param psi Requested flux.
 * @param r0 Starting radius [m].
 * @param z0 Starting height [m].
 * @param r1 End radius [m].
 * @param z1 End height [m].
 * @param depth Number of subdivisions from the reference chord.
 * @param row Receives the refined stations in traversal order.
 * @return True if the midpoint projections succeeded.
 */
bool tok_contour_leaves(
  const struct gkyl_tok_geo *geo, double psi, double r0, double z0, double r1, double z1, int depth,
  struct tok_flux_trace *row
);
/**
 * Append an endpoint and accumulate its distance along the contour.
 *
 * @param row Trace owning the reusable point buffer.
 * @param r Endpoint radius [m].
 * @param z Endpoint height [m].
 * @param length Arc measured from the preceding endpoint [m].
 */
void tok_append_arc(struct tok_flux_trace *row, double r, double z, double length);

/**
 * Construct corner geometry with explicitly selected endpoint and redistribution policies.
 *
 * @param up Output geometry object.
 * @param nrange Corner-node range to fill.
 * @param geo Equilibrium supplying the shared tracing primitives.
 * @param inp Block inputs and optional feature settings.
 * @param position_map Computational position maps.
 * @param work Tracing workspace owned by the current operation.

 */
void tok_optional_calc(
  struct gk_geometry *up, struct gkyl_range *nrange, struct gkyl_tok_geo *geo,
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_position_map *position_map,
  struct tok_optional_workspace *work
);

/**
 * Construct interior quadrature geometry with the selected optional policies.
 *
 * @param up Output geometry object.
 * @param nrange Interior-node range to fill.
 * @param dzc Finite-difference spacings in the three computational directions.
 * @param geo Equilibrium supplying the shared tracing primitives.
 * @param inp Block inputs and optional feature settings.
 * @param position_map Computational position maps.
 * @param work Tracing workspace owned by the current operation.

 */
void tok_optional_calc_interior(
  struct gk_geometry *up, struct gkyl_range *nrange, double dzc[3], struct gkyl_tok_geo *geo,
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_position_map *position_map,
  struct tok_optional_workspace *work
);

/**
 * Construct surface quadrature geometry with the selected optional policies.
 *
 * @param up Output geometry object.
 * @param dir Surface-normal computational direction.
 * @param nrange Surface-node range to fill.
 * @param dzc Finite-difference spacings in the three computational directions.
 * @param geo Equilibrium supplying the shared tracing primitives.
 * @param inp Block inputs and optional feature settings.
 * @param position_map Computational position maps.
 * @param work Tracing workspace owned by the current operation.

 */
void tok_optional_calc_surface(
  struct gk_geometry *up, int dir, struct gkyl_range *nrange, double dzc[3],
  struct gkyl_tok_geo *geo, struct gkyl_tok_geo_grid_inp *inp,
  struct gkyl_position_map *position_map, struct tok_optional_workspace *work
);

/**
 * Measure the block interval using the optional endpoint policy.
 *
 * @param inp Block inputs; receives the measured arc fractions.
 * @param geo Equilibrium to trace.
 * @param theta_lo Output lower computational extent.
 * @param theta_up Output upper computational extent.
 * @param work Tracing workspace owned by the current operation.

 */
void tok_optional_set_extent(
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, double *theta_lo, double *theta_up,
  struct tok_optional_workspace *work
);

/**
 * Measure the separatrix arc for the optional endpoint policy.
 *
 * @param inp Block inputs and optional feature settings.
 * @param geo Equilibrium to trace.
 * @param work Tracing workspace owned by the current operation.
 * @return Poloidal arc length in metres, or -1 if unavailable.
 */
double tok_optional_separatrix_arc(
  const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo,
  struct tok_optional_workspace *work
);

void set_lower_iwl_plate(
  struct gkyl_tok_geo *geo, struct arc_length_ctx *arc_ctx, struct plate_ctx *pctx, double psi_curr
);

void set_upper_iwl_plate(
  struct gkyl_tok_geo *geo, struct arc_length_ctx *arc_ctx, struct plate_ctx *pctx, double psi_curr
);

/**
 * Sample the production corner map without wall containment enforcement or wall-trial capture.
 * Endpoint and optional tracer selection remain unchanged.
 *
 * @param up Corner-array owner.
 * @param nrange Local corner-node range.
 * @param geo Equilibrium and tracing state.
 * @param inp Block endpoint and optional construction rules.
 * @param position_map Resolved position map.
 * @param work Tracing workspace owned by the current operation.

 */
void tok_optional_calc_boundary(
  struct gk_geometry *up, struct gkyl_range *nrange, struct gkyl_tok_geo *geo,
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_position_map *position_map,
  struct tok_optional_workspace *work
);

// Whether a missing callback can be obtained from the opposite half-domain.
bool tok_optional_reflect_plate(const struct gkyl_tok_geo_grid_inp *inp);

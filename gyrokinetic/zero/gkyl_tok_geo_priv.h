#pragma once
#include <assert.h>
#include <float.h>
#include <gkyl_tok_geo.h>
#include <gkyl_dg_basis_ops.h>
#include <gkyl_efit.h>
#include <complex.h>

// One point on a refined poloidal flux contour.
struct tok_arc_point {
  double r; // Major radius [m].
  double z; // Vertical coordinate [m].
  double arc; // Poloidal arc length from the first point in the trace [m].
  bool phase_station; // Use this grid-height crossing or LSN landmark for phase quadrature.
};

// Maximum number of reference points per flux row, including both endpoints.
enum { TOK_SEP_TRACE_N = 257 };

// Reference points and refined arc lengths used to place nodes along one flux row.
struct tok_flux_trace {
  double r[TOK_SEP_TRACE_N]; // Major radius of each reference point [m].
  double z[TOK_SEP_TRACE_N]; // Vertical coordinate of each reference point [m].
  double s[TOK_SEP_TRACE_N]; // Cumulative poloidal arc length at each reference point [m].
  double theta_lo; // Lower poloidal coordinate of the stored trace [rad].
  double theta_up; // Upper poloidal coordinate of the stored trace [rad].
  int n; // Number of reference points in the row.
  bool sweep_r; // True if the segment was traced at fixed R, false for fixed Z.
  bool through_midplane; // For a cached separatrix, the midplane phase reference lies inside the row.
  bool fixed_first; // True if the first reference point is at theta_lo, false for theta_up.
  struct tok_arc_point *points; // Row-owned buffer of refined points in traversal order.
  size_t count; // Number of refined points in the buffer.
  size_t capacity; // Number of refined points the buffer can hold.
};

// One station used to integrate and reference the field-line angle on a measured row.
struct tok_phase_station {
  double rz[2]; // Physical (R,Z) on the selected flux surface [m].
  double arc; // Poloidal length from the first station [m].
  double phi; // Toroidal angle from the row's reference [rad].
};

// Affine map from the block's theta labels to the theta used to trace its physical arc.
struct tok_theta_map {
  double block_lo; // Origin in computational theta [rad].
  double contour_lo; // Corresponding origin in contour theta [rad].
  double slope; // Positive derivative of contour theta with respect to block theta.
};

// One measured interval between equilibrium-cell faces on the current flux surface.
struct tok_dg_arc_piece {
  double lo, hi; // Integration limits [m]. An empty interval marks an unused slot.
  double rclose; // Radius used to select the contour branch [m].
  double length; // Poloidal arc over these limits [m].
};

// Function context to pass to root finder
struct arc_length_ctx {
  const struct gkyl_tok_geo *geo;
  struct tok_theta_map theta_map; // Shared by all flux rows in this geometry pass.
  double rplate; // Strike radius from plate_func_lower [m].
  double rplate_upper; // Strike radius from plate_func_upper [m].
  struct tok_flux_trace *node_trace; // Pass-owned separatrix segment or LSN SOL row.
  struct tok_ray_map *ray_map; // Opt-in X-point rays and current row, owned by this geometry pass.
  struct tok_phase_station *phase; // Pass-owned buffer, reused across radial rows.
  size_t phase_count, phase_capacity; // Valid angle stations and allocated station count.
  double phase_fpol; // Signed R B_phi of this row.
  bool trace_sweep_r; // Coordinate held fixed when projecting the current ordered node.
  struct tok_dg_arc_piece *dg_pieces; // Pass-owned lengths between successive faces on either branch.
  double *face_z; // Pass-owned sorted heights of the DG radial-face crossings on this surface [m].
  size_t num_face_z, face_capacity; // Valid crossing count and allocated buffer length.
  double face_psi; // Flux used to fill face_z, shared by both branches of this surface.
  double *arc_memo;
  double *arc_memo_left;
  double *arc_memo_right;
  double psi, rclose, zmin, arcL;
  double rleft, rright, zmax;
  double zmin_left, zmin_right; // for single null full SOL only
  double zmax_left, zmax_right; // for PF UP region (or upper SN, not yet implemented)
  double zmin_iwl, zmax_iwl; // for IWL
  double zmin_iwl_plate, zmax_iwl_plate; // for IWL
  double arcL_right; // this is for when we need to switch sides
  double arcL_left; // this is for when we need to switch sides
  double arcL_tot; // total arc length
  double arcL_start; // For core bloks only. arc length between theta=0 and lower turning point
  // measured counterclockwise from left side
  // ONE arc interval per block, and the single darc/dtheta that goes with it.
  // See gate7/continuity/THETA_ARCHITECTURE.md. Set once per psi at the end of
  // tok_find_endpoints / tok_prepare_ordered_map; left zero they are unused and
  // the historical expressions apply.
  double arc_lo, arc_hi, arc_darc_dtheta;
  bool arc_interval_valid;
  double xpt_ray_r0, xpt_ray_z0; // Far-surface endpoint of the straight X-point ray.
  double xpt_anchor_r, xpt_anchor_z; // Intersection of that ray with the current surface.
  double xpt_ray_psi0;
  bool xpt_ray_initialized, xpt_anchor_valid;
  bool xpt_ray_branch_valid, xpt_ray_on_right;
  bool xpt_map_valid; // Whether the X-point ray's arc interval has been validated.
  // Orientation-adaptive, arc-length-ordered trace of this block's exact
  // separatrix segment.  The legacy R(Z)-only representation can skip a
  // segment when the contour turns in Z near an X-point.
  double *sep_trace_r, *sep_trace_z, *sep_trace_s;
  int sep_trace_n, sep_trace_capacity;
  bool sep_trace_initialized, sep_trace_param_is_r;
  // Route selection is per block, not per flux surface.  A topology names one
  // parameterization, but near the X point a contour can turn in Z and defeat
  // it; the generic route then arbitrates.  If that happens for any surface in
  // this block, every surface in the block must use the generic route too --
  // the two routes lay theta nodes down differently, and mixing them across
  // adjacent psi rows makes consecutive flux surfaces cross.
  bool ext_force_generic_route;
  bool ext_last_trace_used_generic;
  // Which crossing of the target surface anchors an X-point-ray endpoint when
  // the ray crosses more than once.  Set only by tok_ext_build_domain_trace's
  // retry, after the first-crossing anchor has produced a trace that no route
  // could build; see the retry's comment for why the ray cannot decide this.
  bool ext_ray_use_last_crossing;
  // An X-point-ray end off the separatrix is the arc-fraction X-point cut
  // (tok_ext_arc_xptcut_point), which starts from the straight-ray crossing.  Set
  // only on the scratch contexts that the X-point cut builds its chain with, so that there
  // the end IS the straight-ray crossing and the X-point cut never recurses.
  bool ext_raw_ray_endpoints;
  // Ordered trace of the opposite (far) radial boundary and a monotone
  // correspondence v=g(u) from the separatrix trace to that boundary.
  // Intermediate flux surfaces are obtained by intersecting the resulting
  // non-crossing radial chords with psi=constant.  This prevents independently
  // normalized contour arc lengths from folding the first radial cell.
  double *far_trace_r, *far_trace_z, *far_trace_s, *trace_corr_v;
  int far_trace_n, trace_corr_n;
  bool far_trace_initialized, far_trace_param_is_r;
  bool ordered_boundaries_initialized;
  // Theta correspondence w(u,psi), one row per node row of the block, built by
  // the row rule (tok_ext_build_theta_rows) from the separatrix to the far
  // boundary.  trace_corr_v above is a boundary-to-boundary map, so the
  // two-point blend built from it is smooth in psi and cannot represent a
  // discontinuity at an INTERIOR surface -- which is exactly what a plate-root
  // annihilation (204951) or a near-tangent X-point ray (205004) produces.
  // Row k holds ext_ladder_n node positions at radial fraction
  // ext_ladder_rf[k].  Those fractions are NOT uniform: they are the block's
  // own node rows, placed by the position map (see
  // tok_ext_ladder_rung_fractions).  ext_ladder_rf has ext_ladder_m+1 entries
  // and increases monotonically from 0 (separatrix) to 1 (far surface).
  double *ext_ladder_w;
  double *ext_ladder_rf;
  int ext_ladder_m, ext_ladder_n;
  bool ext_ladder_initialized, ext_ladder_failed;
  // The same map that places the node rows.  The ladder must march through it,
  // or its rungs sit at different flux surfaces than the rows it is built for.
  const struct gkyl_position_map *position_map;
  // A modest per-psi trace supplies an ordered tangent and the cumulative
  // toroidal field-line integral on exactly the same R-Z path.
  double *map_trace_r, *map_trace_z, *map_trace_s, *map_trace_phi;
  int map_trace_n;
  double map_trace_psi, map_trace_phi_ref;
  bool map_trace_initialized;
  double phi_right; // this is for when we need to switch sides
  double phi_left; // this is for when we need to switch sides
  double phi_bot; // For new way of trying to do core
  bool right; // on right side of turning points
  bool pre; // on left side starting from theta=0
  double arcL_q1; // For IWL, arc length in quadrant 1
  double arcL_q2; // For IWL, arc length in quadrant 2
  double arcL_q3; // For IWL, arc length in quadrant 3
  double arcL_q4; // For IWL, arc length in quadrant 4
  bool q1, q2, q3, q4; // For IWL
  double zmaxis;
  enum gkyl_tok_geo_type ftype; // type of geometry
};

// Context to pass to endpoint finder
struct plate_ctx {
  const struct gkyl_tok_geo *geo;
  double psi_curr;
  bool lower; // Select the supplied lower or upper callback.
  bool reflect; // Mirror its curve about the magnetic-axis height before evaluating flux.
};

/**
 * Evaluate the prescribed plate curve in the half-plane of the requested strike.
 *
 * @param ctx Selected plate and equilibrium.
 * @param s Plate parameter in [0,1].
 * @param rz Output (R,Z) on the direct or reflected plate [m].
 */
static inline void
tok_plate_coords(const struct plate_ctx *ctx, double s, double rz[2])
{
  plate_func plate = ctx->lower ? ctx->geo->plate_func_lower : ctx->geo->plate_func_upper;
  plate(s, rz);
  if (ctx->reflect) {
    rz[1] = 2.0 * ctx->geo->zmaxis - rz[1];
  }
}

// some helper functions
static double
choose_closest(double ref, double *R, double *out, int nr)
{
  //return fabs(R[0]-ref) < fabs(R[1]-ref) ? out[0] : out[1];
  int imin = 0;
  double min = fabs(R[0] - ref);
  for (int i = 1; i < nr; i++) {
    if (fabs(R[i] - ref) < min) {
      imin = i;
      min = fabs(R[i] - ref);
    }
  }
  return out[imin];
}

static inline double
SQ(double x)
{
  return x * x;
}
static inline double
CUB(double x)
{
  return x * x * x;
}
static inline double complex
cSQ(double complex x)
{
  return cpow(x, 2.0 + 0.0 * I);
}
static double complex
cCUB(double complex x)
{
  return cpow(x, 3.0 + 0.0 * I);
}
static double complex
croot(double complex x, double n)
{
  double complex power = 1.0 / n + 0.0 * I;
  return cpow(x, power);
}

static inline int
get_idx(int dir, double x, const struct gkyl_rect_grid *grid, const struct gkyl_range *range)
{
  double xlower = grid->lower[dir], dx = grid->dx[dir];
  int idx = range->lower[dir] + (int)floor((x - xlower) / dx);
  return idx <= range->upper[dir] ? idx : range->upper[dir];
}

// struct for solutions to roots
struct RdRdZ_sol {
  int nsol;
  double R[4], dRdZ[4];
  double dR[4];
  double dZ[4];
};

// Compute roots R(psi,Z) and dR/dZ(psi,Z) in a p=1 DG cell
static inline struct RdRdZ_sol
calc_RdR_p1(const double *psi, double psi0, double Z, double xc[2], double dx[2])
{
  struct RdRdZ_sol sol = {.nsol = 0};

  double y = (Z - xc[1]) / (dx[1] * 0.5);

  double rnorm =
    (-(1.732050807568877 * psi[2] * y) / (3.0 * psi[3] * y + 1.732050807568877 * psi[1])) +
    (2.0 * psi0) / (3.0 * psi[3] * y + 1.732050807568877 * psi[1]) -
    (1.0 * psi[0]) / (3.0 * psi[3] * y + 1.732050807568877 * psi[1]);

  if ((-1 <= rnorm) && (rnorm < 1)) {
    double drdznorm = -(3.0 * (2.0 * psi[3] * psi0 - 1.0 * psi[0] * psi[3] + psi[1] * psi[2])) /
                      SQ(3.0 * psi[3] * y + 1.732050807568877 * psi[1]);

    sol.nsol = 1;
    sol.R[0] = rnorm * dx[0] * 0.5 + xc[0];
    sol.dRdZ[0] = drdznorm * dx[0] / dx[1];

    // Supply the oriented contour tangent, with the same scaling as the quadratic solver.
    double dpsidx = 1.5 * psi[3] * y + 0.8660254037844386 * psi[1];
    double dpsidy = 1.5 * psi[3] * rnorm + 0.8660254037844386 * psi[2];
    sol.dR[0] = -dpsidy * dx[0];
    sol.dZ[0] = dpsidx * dx[1];
  }
  return sol;
}

// Compute roots R(psi,Z) and dR/dZ(psi,Z) in a p=2 DG cell with tensor basis
static inline struct RdRdZ_sol
calc_RdR_p2_tensor(const double *psi, double psi0, double Z, double xc[2], double dx[2])
{
  struct RdRdZ_sol sol = {.nsol = 0};
  double y = (Z - xc[1]) / (dx[1] * 0.5);

  double aq = 0.125 * (45.0 * psi[8] * SQ(y) + 23.2379000772445 * psi[6] * y - 15.0 * psi[8] +
                       13.41640786499874 * psi[4]);
  double bq = 0.125 * (23.2379000772445 * psi[7] * SQ(y) + 12.0 * psi[3] * y -
                       7.745966692414834 * psi[7] + 6.928203230275509 * psi[1]);
  double cq =
    0.125 * ((13.41640786499874 * psi[5] - 15.0 * psi[8]) * SQ(y) +
             (6.928203230275509 * psi[2] - 7.745966692414834 * psi[6]) * y + 5.0 * psi[8] -
             4.47213595499958 * psi[5] - 4.47213595499958 * psi[4] + 4.0 * psi[0]) -
    psi0;

  double delta2 = bq * bq - 4 * aq * cq;

  if (delta2 > 0) {
    double r1, r2;
    double delta = sqrt(delta2);
    // compute both roots
    if (bq >= 0) {
      r1 = (-bq - delta) / (2 * aq);
      r2 = 2 * cq / (-bq - delta);
    } else {
      r1 = 2 * cq / (-bq + delta);
      r2 = (-bq + delta) / (2 * aq);
    }

    int sidx = 0;
    if ((-1 <= r1) && (r1 < 1)) {
      sol.nsol += 1;
      sol.R[sidx] = r1 * dx[0] * 0.5 + xc[0];

      double x = r1;
      double C = 0.125 * (SQ(x) * (90.0 * psi[8] * y + 23.2379000772445 * psi[6]) +
                          x * (46.47580015448901 * psi[7] * y + 12.0 * psi[3]) +
                          2 * (13.41640786499874 * psi[5] - 15.0 * psi[8]) * y -
                          7.745966692414834 * psi[6] + 6.928203230275509 * psi[2]);
      double A = 0.125 * (2 * x *
                            (45.0 * psi[8] * SQ(y) + 23.2379000772445 * psi[6] * y - 15.0 * psi[8] +
                             13.41640786499874 * psi[4]) +
                          23.2379000772445 * psi[7] * SQ(y) + 12.0 * psi[3] * y -
                          7.745966692414834 * psi[7] + 6.928203230275509 * psi[1]);
      sol.dRdZ[sidx] = -C / A * dx[0] / dx[1];
      sol.dR[sidx] = -C * dx[0];
      sol.dZ[sidx] = A * dx[1];

      sidx += 1;
    }
    if ((-1 <= r2) && (r2 < 1)) {
      sol.nsol += 1;
      sol.R[sidx] = r2 * dx[0] * 0.5 + xc[0];

      double x = r2;
      double C = 0.125 * (SQ(x) * (90.0 * psi[8] * y + 23.2379000772445 * psi[6]) +
                          x * (46.47580015448901 * psi[7] * y + 12.0 * psi[3]) +
                          2 * (13.41640786499874 * psi[5] - 15.0 * psi[8]) * y -
                          7.745966692414834 * psi[6] + 6.928203230275509 * psi[2]);
      double A = 0.125 * (2 * x *
                            (45.0 * psi[8] * SQ(y) + 23.2379000772445 * psi[6] * y - 15.0 * psi[8] +
                             13.41640786499874 * psi[4]) +
                          23.2379000772445 * psi[7] * SQ(y) + 12.0 * psi[3] * y -
                          7.745966692414834 * psi[7] + 6.928203230275509 * psi[1]);
      sol.dRdZ[sidx] = -C / A * dx[0] / dx[1];
      sol.dR[sidx] = -C * dx[0];
      sol.dZ[sidx] = A * dx[1];

      sidx += 1;
    }
  }
  return sol;
}

// Compute roots R(psi,Z) and dR/dZ(psi,Z) in a p=2 DG cell with tensor basis
// Use more accurate roots from numerical recipes in C 2007 section 5.6
static inline struct RdRdZ_sol
calc_RdR_p2_tensor_nrc(const double *psi, double psi0, double Z, double xc[2], double dx[2])
{
  struct RdRdZ_sol sol = {.nsol = 0};
  double y = (Z - xc[1]) / (dx[1] * 0.5);

  double aq = 0.125 * (45.0 * psi[8] * SQ(y) + 23.2379000772445 * psi[6] * y - 15.0 * psi[8] +
                       13.41640786499874 * psi[4]);
  double bq = 0.125 * (23.2379000772445 * psi[7] * SQ(y) + 12.0 * psi[3] * y -
                       7.745966692414834 * psi[7] + 6.928203230275509 * psi[1]);
  double cq =
    0.125 * ((13.41640786499874 * psi[5] - 15.0 * psi[8]) * SQ(y) +
             (6.928203230275509 * psi[2] - 7.745966692414834 * psi[6]) * y + 5.0 * psi[8] -
             4.47213595499958 * psi[5] - 4.47213595499958 * psi[4] + 4.0 * psi[0]) -
    psi0;

  double delta2 = bq * bq - 4 * aq * cq;

  if (delta2 > 0) {
    double r1, r2;
    double delta = sqrt(delta2);
    //// compute both roots
    double qq = -0.5 * (bq + copysign(delta, bq));
    r1 = qq / aq;
    r2 = cq / qq;

    int sidx = 0;
    if ((-1 <= r1) && (r1 < 1)) {
      sol.nsol += 1;
      sol.R[sidx] = r1 * dx[0] * 0.5 + xc[0];

      double x = r1;
      double C = 0.125 * (SQ(x) * (90.0 * psi[8] * y + 23.2379000772445 * psi[6]) +
                          x * (46.47580015448901 * psi[7] * y + 12.0 * psi[3]) +
                          2 * (13.41640786499874 * psi[5] - 15.0 * psi[8]) * y -
                          7.745966692414834 * psi[6] + 6.928203230275509 * psi[2]);
      double A = 0.125 * (2 * x *
                            (45.0 * psi[8] * SQ(y) + 23.2379000772445 * psi[6] * y - 15.0 * psi[8] +
                             13.41640786499874 * psi[4]) +
                          23.2379000772445 * psi[7] * SQ(y) + 12.0 * psi[3] * y -
                          7.745966692414834 * psi[7] + 6.928203230275509 * psi[1]);
      sol.dRdZ[sidx] = -C / A * dx[0] / dx[1];
      sol.dR[sidx] = -C * dx[0];
      sol.dZ[sidx] = A * dx[1];

      sidx += 1;
    }
    if ((-1 <= r2) && (r2 < 1)) {
      sol.nsol += 1;
      sol.R[sidx] = r2 * dx[0] * 0.5 + xc[0];

      double x = r2;
      double C = 0.125 * (SQ(x) * (90.0 * psi[8] * y + 23.2379000772445 * psi[6]) +
                          x * (46.47580015448901 * psi[7] * y + 12.0 * psi[3]) +
                          2 * (13.41640786499874 * psi[5] - 15.0 * psi[8]) * y -
                          7.745966692414834 * psi[6] + 6.928203230275509 * psi[2]);
      double A = 0.125 * (2 * x *
                            (45.0 * psi[8] * SQ(y) + 23.2379000772445 * psi[6] * y - 15.0 * psi[8] +
                             13.41640786499874 * psi[4]) +
                          23.2379000772445 * psi[7] * SQ(y) + 12.0 * psi[3] * y -
                          7.745966692414834 * psi[7] + 6.928203230275509 * psi[1]);
      sol.dRdZ[sidx] = -C / A * dx[0] / dx[1];
      sol.dR[sidx] = -C * dx[0];
      sol.dZ[sidx] = A * dx[1];

      sidx += 1;
    }
  }
  return sol;
}

// Compute roots R(psi,Z) and dR/dZ(psi,Z) in a p=2 DG cell with tensor basis if delta2 is negative but very small
static inline struct RdRdZ_sol
calc_RdR_p2_tensor_with_tolerance(
  const double *psi, double psi0, double Z, double xc[2], double dx[2]
)
{
  struct RdRdZ_sol sol = {.nsol = 0};
  double y = (Z - xc[1]) / (dx[1] * 0.5);

  double aq = 0.125 * (45.0 * psi[8] * SQ(y) + 23.2379000772445 * psi[6] * y - 15.0 * psi[8] +
                       13.41640786499874 * psi[4]);
  double bq = 0.125 * (23.2379000772445 * psi[7] * SQ(y) + 12.0 * psi[3] * y -
                       7.745966692414834 * psi[7] + 6.928203230275509 * psi[1]);
  double cq =
    0.125 * ((13.41640786499874 * psi[5] - 15.0 * psi[8]) * SQ(y) +
             (6.928203230275509 * psi[2] - 7.745966692414834 * psi[6]) * y + 5.0 * psi[8] -
             4.47213595499958 * psi[5] - 4.47213595499958 * psi[4] + 4.0 * psi[0]) -
    psi0;

  double delta2 = bq * bq - 4 * aq * cq;
  if (delta2 > 0) {
    return sol;
  }

  if (fabs(delta2) < 1.0e-20) {
    // x = [-b +/- sqrt(b^2 - 4ac)] / 2a
    // If b^2-4ac = 0 then we have one root x = -b/2a
    double r = -bq / 2.0 / aq;

    int sidx = 0;
    if ((-1 <= r) && (r < 1)) {
      sol.nsol += 1;
      sol.R[sidx] = r * dx[0] * 0.5 + xc[0];

      double x = r;
      double C = 0.125 * (SQ(x) * (90.0 * psi[8] * y + 23.2379000772445 * psi[6]) +
                          x * (46.47580015448901 * psi[7] * y + 12.0 * psi[3]) +
                          2 * (13.41640786499874 * psi[5] - 15.0 * psi[8]) * y -
                          7.745966692414834 * psi[6] + 6.928203230275509 * psi[2]);
      double A = 0.125 * (2 * x *
                            (45.0 * psi[8] * SQ(y) + 23.2379000772445 * psi[6] * y - 15.0 * psi[8] +
                             13.41640786499874 * psi[4]) +
                          23.2379000772445 * psi[7] * SQ(y) + 12.0 * psi[3] * y -
                          7.745966692414834 * psi[7] + 6.928203230275509 * psi[1]);
      sol.dRdZ[sidx] = -C / A * dx[0] / dx[1];
      sol.dR[sidx] = -C * dx[0];
      sol.dZ[sidx] = A * dx[1];

      sidx += 1;
    }
  }
  return sol;
}

// Real roots of the per-cell cubic (use_cubics).
//
// Along a row of fixed Z, psi restricted to one cell of the p=3 tensor
// representation is a cubic in the cell coordinate x in [-1, 1]. Its real
// roots are found directly: the cubic is split at its critical points (the
// roots of a quadratic, closed form), so every piece is monotone and holds at
// most one root, and each piece whose ends differ in sign is solved by
// Newton's method kept inside that bracket. This replaced Durand-Kerner on
// the monic cubic (2026-10-03). Dividing by the cubic coefficient, which is
// small on a smooth psi, sent two roots far outside the cell; the complex
// iteration then averaged 13 steps and hit its cap of 100 in 2.3% of cells,
// and a real root was accepted only if its imaginary part fell below a fixed
// 1e-14. Measured on NSTX-U 204046 and 203532 (358400 cells each) the roots
// agree with it to 6e-13 m, none is gained or lost, and this is 11x faster
// per cell.

/**
 * Evaluate a cubic by Horner’s rule.
 *
 * @param c Polynomial coefficients in ascending powers of the reference coordinate.
 * @param x Reference-cell coordinate.
 * @return Polynomial value at x.
 */
static inline double
tok_cubic_eval(const double c[4], double x)
{
  return ((c[3] * x + c[2]) * x + c[1]) * x + c[0];
}

/**
 * Evaluate the cubic derivative for the bracketed Newton step.
 *
 * @param c Polynomial coefficients in ascending powers of the reference coordinate.
 * @param x Reference-cell coordinate.
 * @return Derivative of the polynomial with respect to x.
 */
static inline double
tok_cubic_deriv(const double c[4], double x)
{
  return (3.0 * c[3] * x + 2.0 * c[2]) * x + c[1];
}

/**
 * Bound on the rounding error of tok_cubic_eval (Higham 2002, eq. 5.3:
 * gamma_2n times the polynomial with |c_i| at |x|, n = 3), plus cerr, the
 * absolute error the coefficients carry before evaluation.
 *
 * @param c Polynomial coefficients in ascending powers of the reference coordinate.
 * @param x Reference-cell coordinate at which the cubic is evaluated.
 * @param cerr Absolute error bound from assembling the polynomial coefficients.
 * @return Absolute error bound for the evaluated polynomial value.
 */
static inline double
tok_cubic_eval_err(const double c[4], double x, double cerr)
{
  const double g6 = 6.0 * DBL_EPSILON / (1.0 - 6.0 * DBL_EPSILON);
  double ax = fabs(x);
  return g6 * (((fabs(c[3]) * ax + fabs(c[2])) * ax + fabs(c[1])) * ax + fabs(c[0])) + cerr;
}

/**
 * The one root of p in (lo, hi), where p is monotone and p(lo) = flo and
 * p(hi) = fhi differ in sign. Newton from the secant point until its step is
 * at the resolution of x in [-1, 1]; a step that would leave the bracket
 * becomes a bisection. (Stopping instead when
 * |p| enters its rounding bound stops early: that bound is a guarantee, far
 * wider than the actual noise, and it is for classifying breakpoints.)
 *
 * @param c Polynomial coefficients in ascending powers of the reference coordinate.
 * @param lo Lower end of a bracket on which the polynomial is monotone.
 * @param hi Upper end of the bracket in reference-cell coordinates.
 * @param flo Polynomial value at lo.
 * @param fhi Polynomial value at hi, of opposite sign to flo.
 * @return Reference-cell coordinate of the bracketed root.
 */
static inline double
tok_cubic_bracketed_root(const double c[4], double lo, double hi, double flo, double fhi)
{
  double x = lo - flo * (hi - lo) / (fhi - flo);
  if (!(x > lo && x < hi)) {
    x = 0.5 * (lo + hi);
  }
  for (int it = 0; it < 128; ++it) {
    double fx = tok_cubic_eval(c, x);
    if (fx == 0.0) {
      break;
    }
    if ((fx > 0.0) == (flo > 0.0)) {
      lo = x;
      flo = fx;
    } else {
      hi = x;
    }
    double xn = x - fx / tok_cubic_deriv(c, x);
    if (!(xn > lo && xn < hi)) {
      xn = 0.5 * (lo + hi);
    }
    if (fabs(xn - x) <= 2.0 * DBL_EPSILON || hi - lo <= 2.0 * DBL_EPSILON) {
      x = xn;
      break;
    }
    x = xn;
  }
  return x;
}

/**
 * Real roots of the cubic c on the cell [-1, 1), ascending; returns how many
 * (at most 3). cerr is the absolute error the coefficients carry.
 *
 * Each breakpoint (the cell ends and the critical points inside) is
 * classified by the sign of p there, or as zero when |p| is within its
 * rounding error. Every piece between two signed breakpoints of opposite sign
 * holds one root. A run of zero breakpoints is where the cubic meets the
 * level within rounding: it crosses it (one root, at the run) when the values
 * on either side differ in sign, and only touches it when they agree. A touch
 * is a tangency, where dpsi/dx = 0 and dR/dZ is unbounded; it is reported as
 * no root, as calc_RdR_p2_tensor_nrc does (it requires a strictly positive
 * discriminant) and as the Durand-Kerner version did in effect. The cell is
 * half open like the quadratic ones: a run at the lower end belongs to this
 * cell and one at the upper end to the next, so a root on a shared edge is
 * reported once.
 *
 * @param c Polynomial coefficients in ascending powers of the reference coordinate.
 * @param cerr Absolute error bound from assembling the polynomial coefficients.
 * @param x Output reference coordinates of the crossings, in ascending order.
 * @return Number of crossings written in the half-open cell [-1, 1), from zero to three.
 */
static inline int
tok_cubic_cell_roots(const double c[4], double cerr, double x[3])
{
  double b[4];
  int nb = 0;
  b[nb++] = -1.0;
  // critical points: roots of 3 c3 x^2 + 2 c2 x + c1, in the stable form
  double A = 3.0 * c[3], B = 2.0 * c[2], C = c[1], cr[2];
  int nc = 0;
  if (A != 0.0) {
    double d = B * B - 4.0 * A * C;
    if (d >= 0.0) {
      double q = -0.5 * (B + copysign(sqrt(d), B));
      if (q != 0.0) {
        cr[nc++] = q / A;
        cr[nc++] = C / q;
      } else {
        cr[nc++] = 0.0;
      }
    }
  } else if (B != 0.0) {
    cr[nc++] = -C / B;
  }
  if (nc == 2 && cr[0] > cr[1]) {
    double t = cr[0];
    cr[0] = cr[1];
    cr[1] = t;
  }
  for (int i = 0; i < nc; ++i) {
    if (cr[i] > b[nb - 1] && cr[i] < 1.0) {
      b[nb++] = cr[i];
    }
  }
  b[nb++] = 1.0;

  double f[4];
  int s[4];
  for (int i = 0; i < nb; ++i) {
    f[i] = tok_cubic_eval(c, b[i]);
    s[i] = fabs(f[i]) <= tok_cubic_eval_err(c, b[i], cerr) ? 0 : (f[i] > 0.0 ? 1 : -1);
  }

  int n = 0;
  for (int i = 0; i < nb;) {
    if (s[i] != 0) {
      if (i + 1 < nb && s[i + 1] != 0 && s[i + 1] != s[i]) {
        x[n++] = tok_cubic_bracketed_root(c, b[i], b[i + 1], f[i], f[i + 1]);
      }
      ++i;
      continue;
    }
    int j = i;
    while (j + 1 < nb && s[j + 1] == 0) {
      ++j;
    }
    if (j == nb - 1) {
      break; // The upper face belongs to the next cell.
    }
    bool crossing;
    if (i > 0) {
      crossing = s[i - 1] != s[j + 1];
    } else {
      // At the lower face, the first resolved Taylor term distinguishes a
      // crossing (linear or cubic) from a tangency (quadratic).
      double tol = 8 * DBL_EPSILON * (3 * fabs(c[3]) + 2 * fabs(c[2]) + fabs(c[1])) + 3 * cerr;
      crossing = fabs(tok_cubic_deriv(c, -1)) > tol ||
                 (fabs(c[2] - 3 * c[3]) <= tol && fabs(c[3]) > tol);
    }
    if (crossing) {
      x[n++] = 0.5 * (b[i] + b[j]);
    }
    i = j + 1;
  }
  return n;
}

/**
 * psi(x, y) - psi0 at fixed y as a cubic in x, coefficients [x^0 .. x^3], for
 * the p=3 tensor basis on the reference cell.
 *
 * @param psi Sixteen tensor P3 modal coefficients of the cell flux.
 * @param psi0 Poloidal flux level to subtract.
 * @param y Fixed transverse reference-cell coordinate.
 * @param coeffs Output coefficients of psi(x, y) - psi0 in ascending powers of x.
 */
static inline void
tok_p3_row_coeffs(const double *psi, double psi0, double y, double coeffs[4])
{
  coeffs[3] = 0.125 * (175.0 * psi[15] * CUB(y) + 88.74119674649424 * psi[13] * SQ(y) +
                       (45.8257569495584 * psi[11] - 105.0 * psi[15]) * y +
                       26.45751311064591 * psi[8] - 29.58039891549808 * psi[13]);
  coeffs[2] = 0.125 * (88.74119674649424 * psi[14] * CUB(y) + 45.0 * psi[10] * SQ(y) +
                       (23.2379000772445 * psi[6] - 53.24471804789655 * psi[14]) * y +
                       13.41640786499874 * psi[4] - 15.0 * psi[10]);
  coeffs[1] = 0.125 * ((45.8257569495584 * psi[12] - 105.0 * psi[15]) * CUB(y) +
                       (23.2379000772445 * psi[7] - 53.24471804789655 * psi[13]) * SQ(y) +
                       (12.0 * psi[3] + 63.0 * psi[15] - 27.49545416973504 * psi[12] -
                        27.49545416973504 * psi[11]) *
                         y -
                       15.87450786638754 * psi[8] - 7.745966692414834 * psi[7] +
                       17.74823934929885 * psi[13] + 6.928203230275509 * psi[1]);
  coeffs[0] = 0.125 * ((26.45751311064591 * psi[9] - 29.58039891549808 * psi[14]) * CUB(y) +
                       (13.41640786499874 * psi[5] - 15.0 * psi[10]) * SQ(y) +
                       (-15.87450786638754 * psi[9] - 7.745966692414834 * psi[6] +
                        6.928203230275509 * psi[2] + 17.74823934929885 * psi[14]) *
                         y -
                       4.47213595499958 * psi[5] - 4.47213595499958 * psi[4] + 5.0 * psi[10]) +
              (0.5 * psi[0] - psi0);
}

/**
 * Absolute error the coefficients of tok_p3_row_coeffs carry. Each term
 * psi_k b_k expands into monomials whose coefficients sum in magnitude to at
 * most (4 sqrt(7/2))^2 = 56 -- the orthonormal p=3 Legendre polynomial's, the
 * largest -- for |x|, |y| <= 1. For an extrapolated row the nonconstant
 * terms can grow by up to |y|^3. The longest path through
 * the formulas above rounds fewer than 16 times; 32 is used.
 *
 * @param psi Sixteen tensor P3 modal coefficients of the cell flux.
 * @param psi0 Poloidal flux level subtracted from the expansion.
 * @param y Fixed transverse reference-cell coordinate, including extrapolated values.
 * @return Absolute roundoff bound for assembling the row polynomial.
 */
static inline double
tok_p3_coeff_err(const double *psi, double psi0, double y)
{
  // The mean mode and level cancel before summing the spatially varying terms.
  double s = 0;
  for (int k = 1; k < 16; ++k) {
    s += 56.0 * fabs(psi[k]);
  }
  s = fabs(0.5 * psi[0] - psi0) + s * fmax(1.0, fabs(y * y * y));
  return 32.0 * DBL_EPSILON / (1.0 - 32.0 * DBL_EPSILON) * s;
}

/**
 * Find radial crossings of a tensor P3 flux surface within one cell.
 *
 * @param psi Sixteen modal flux coefficients of the R-Z cell.
 * @param psi0 Requested poloidal flux.
 * @param Z Physical height of the search line [m].
 * @param xc Cell center (R, Z) [m].
 * @param dx Cell widths in R and Z [m].
 * @return Radial crossings, their dR/dZ slopes and unnormalized tangent components.
 */
static inline struct RdRdZ_sol
calc_RdR_p3(const double *psi, double psi0, double Z, double xc[2], double dx[2])
{
  struct RdRdZ_sol sol = {.nsol = 0};
  double y = (Z - xc[1]) / (dx[1] * 0.5);

  double coeffs[4], xr[3];
  tok_p3_row_coeffs(psi, psi0, y, coeffs);
  sol.nsol = tok_cubic_cell_roots(coeffs, tok_p3_coeff_err(psi, psi0, y), xr);

  for (int sidx = 0; sidx < sol.nsol; ++sidx) {
    double x = xr[sidx];
    sol.R[sidx] = x * dx[0] * 0.5 + xc[0];

    double dpsidx =
      6.5625000000000000e+01 * (x * x) * (y * y * y) * psi[15] + -9.6824583655185426e-01 * psi[7] +
      -6.6555897559870685e+00 * (y * y) * psi[13] + 5.7282196186947996e+00 * (y * y * y) * psi[12] +
      2.9047375096555625e+00 * psi[7] * (y * y) +
      3.3277948779935343e+01 * (x * x) * (y * y) * psi[13] +
      5.8094750193111251e+00 * psi[6] * x * y + -1.3125000000000000e+01 * (y * y * y) * psi[15] +
      9.9215674164922145e+00 * (x * x) * psi[8] + -3.7500000000000000e+00 * x * psi[10] +
      8.6602540378443860e-01 * psi[1] + -3.4369317712168801e+00 * y * psi[12] +
      -1.3311179511974137e+01 * x * psi[14] * y + -1.9843134832984430e+00 * psi[8] +
      -3.4369317712168801e+00 * y * psi[11] + -3.9375000000000000e+01 * (x * x) * y * psi[15] +
      1.7184658856084400e+01 * (x * x) * y * psi[11] + 2.2185299186623562e+00 * psi[13] +
      2.2185299186623560e+01 * x * psi[14] * (y * y * y) + 1.5000000000000000e+00 * y * psi[3] +
      -1.1092649593311780e+01 * (x * x) * psi[13] + 1.1250000000000000e+01 * x * (y * y) * psi[10] +
      7.8750000000000000e+00 * y * psi[15] + 3.3541019662496847e+00 * x * psi[4];
    double dpsidy =
      -9.6824583655185426e-01 * psi[6] + 1.5000000000000000e+00 * x * psi[3] +
      2.2185299186623560e+01 * (x * x * x) * y * psi[13] + 7.8750000000000000e+00 * x * psi[15] +
      3.3277948779935343e+01 * (x * x) * psi[14] * (y * y) + 2.2185299186623562e+00 * psi[14] +
      -3.4369317712168801e+00 * x * psi[12] + 9.9215674164922145e+00 * (y * y) * psi[9] +
      -3.4369317712168801e+00 * x * psi[11] + -1.3311179511974137e+01 * x * y * psi[13] +
      -1.1092649593311780e+01 * psi[14] * (y * y) +
      -3.9375000000000000e+01 * x * (y * y) * psi[15] +
      -1.3125000000000000e+01 * (x * x * x) * psi[15] + -3.7500000000000000e+00 * y * psi[10] +
      2.9047375096555625e+00 * psi[6] * (x * x) + 5.8094750193111251e+00 * psi[7] * x * y +
      -6.6555897559870685e+00 * (x * x) * psi[14] + 5.7282196186947996e+00 * (x * x * x) * psi[11] +
      -1.9843134832984430e+00 * psi[9] + 6.5625000000000000e+01 * (x * x * x) * (y * y) * psi[15] +
      3.3541019662496847e+00 * psi[5] * y + 1.1250000000000000e+01 * (x * x) * y * psi[10] +
      1.7184658856084400e+01 * x * (y * y) * psi[12] + 8.6602540378443860e-01 * psi[2];

    sol.dRdZ[sidx] = -dpsidy / dpsidx * dx[0] / dx[1];
    sol.dR[sidx] = -dpsidy * dx[0];
    sol.dZ[sidx] = dpsidx * dx[1];
  }

  return sol;
}

// hyperbolic roots version
static inline struct RdRdZ_sol
calc_RdR_p3_hyperbolic(const double *psi, double psi0, double Z, double xc[2], double dx[2])
{
  struct RdRdZ_sol sol = {.nsol = 0};
  double y = (Z - xc[1]) / (dx[1] * 0.5);
  double coeffs[4];
  // coeffs = [x^0, x^1, x^2, x^3]
  coeffs[3] = 0.125 * (175.0 * psi[15] * CUB(y) + 88.74119674649424 * psi[13] * SQ(y) +
                       (45.8257569495584 * psi[11] - 105.0 * psi[15]) * y +
                       26.45751311064591 * psi[8] - 29.58039891549808 * psi[13]);
  coeffs[2] = 0.125 * (88.74119674649424 * psi[14] * CUB(y) + 45.0 * psi[10] * SQ(y) +
                       (23.2379000772445 * psi[6] - 53.24471804789655 * psi[14]) * y +
                       13.41640786499874 * psi[4] - 15.0 * psi[10]);
  coeffs[1] = 0.125 * ((45.8257569495584 * psi[12] - 105.0 * psi[15]) * CUB(y) +
                       (23.2379000772445 * psi[7] - 53.24471804789655 * psi[13]) * SQ(y) +
                       (12.0 * psi[3] + 63.0 * psi[15] - 27.49545416973504 * psi[12] -
                        27.49545416973504 * psi[11]) *
                         y -
                       15.87450786638754 * psi[8] - 7.745966692414834 * psi[7] +
                       17.74823934929885 * psi[13] + 6.928203230275509 * psi[1]);
  coeffs[0] =
    0.125 * ((26.45751311064591 * psi[9] - 29.58039891549808 * psi[14]) * CUB(y) +
             (13.41640786499874 * psi[5] - 15.0 * psi[10]) * SQ(y) +
             (-15.87450786638754 * psi[9] - 7.745966692414834 * psi[6] +
              6.928203230275509 * psi[2] + 17.74823934929885 * psi[14]) *
               y -
             4.47213595499958 * psi[5] - 4.47213595499958 * psi[4] + 5.0 * psi[10] + 4.0 * psi[0]) -
    psi0;
  double A = coeffs[3];
  double B = coeffs[2] / 3.0;
  double C = coeffs[1];
  double D = coeffs[0];
  if (fabs(A) < 1e-10) { // We have a quadratic, use quadratic solve
    double aq = coeffs[2];
    double bq = coeffs[1];
    double cq = coeffs[0];
    double delta2 = bq * bq - 4 * aq * cq;
    if (delta2 > 0) {
      double r1, r2;
      double delta = sqrt(delta2);
      //// compute both roots
      double qq = -0.5 * (bq + copysign(delta, bq));
      r1 = qq / aq;
      r2 = cq / qq;
      int sidx = 0;
      if ((-1 <= r1) && (r1 < 1)) {
        sol.nsol += 1;
        sol.R[sidx] = r1 * dx[0] * 0.5 + xc[0];
        double x = r1;
        double dpsidx =
          6.5625000000000000e+01 * (x * x) * (y * y * y) * psi[15] +
          -9.6824583655185426e-01 * psi[7] + -6.6555897559870685e+00 * (y * y) * psi[13] +
          5.7282196186947996e+00 * (y * y * y) * psi[12] +
          2.9047375096555625e+00 * psi[7] * (y * y) +
          3.3277948779935343e+01 * (x * x) * (y * y) * psi[13] +
          5.8094750193111251e+00 * psi[6] * x * y +
          -1.3125000000000000e+01 * (y * y * y) * psi[15] +
          9.9215674164922145e+00 * (x * x) * psi[8] + -3.7500000000000000e+00 * x * psi[10] +
          8.6602540378443860e-01 * psi[1] + -3.4369317712168801e+00 * y * psi[12] +
          -1.3311179511974137e+01 * x * psi[14] * y + -1.9843134832984430e+00 * psi[8] +
          -3.4369317712168801e+00 * y * psi[11] + -3.9375000000000000e+01 * (x * x) * y * psi[15] +
          1.7184658856084400e+01 * (x * x) * y * psi[11] + 2.2185299186623562e+00 * psi[13] +
          2.2185299186623560e+01 * x * psi[14] * (y * y * y) + 1.5000000000000000e+00 * y * psi[3] +
          -1.1092649593311780e+01 * (x * x) * psi[13] +
          1.1250000000000000e+01 * x * (y * y) * psi[10] + 7.8750000000000000e+00 * y * psi[15] +
          3.3541019662496847e+00 * x * psi[4];
        double dpsidy =
          -9.6824583655185426e-01 * psi[6] + 1.5000000000000000e+00 * x * psi[3] +
          2.2185299186623560e+01 * (x * x * x) * y * psi[13] +
          7.8750000000000000e+00 * x * psi[15] +
          3.3277948779935343e+01 * (x * x) * psi[14] * (y * y) + 2.2185299186623562e+00 * psi[14] +
          -3.4369317712168801e+00 * x * psi[12] + 9.9215674164922145e+00 * (y * y) * psi[9] +
          -3.4369317712168801e+00 * x * psi[11] + -1.3311179511974137e+01 * x * y * psi[13] +
          -1.1092649593311780e+01 * psi[14] * (y * y) +
          -3.9375000000000000e+01 * x * (y * y) * psi[15] +
          -1.3125000000000000e+01 * (x * x * x) * psi[15] + -3.7500000000000000e+00 * y * psi[10] +
          2.9047375096555625e+00 * psi[6] * (x * x) + 5.8094750193111251e+00 * psi[7] * x * y +
          -6.6555897559870685e+00 * (x * x) * psi[14] +
          5.7282196186947996e+00 * (x * x * x) * psi[11] + -1.9843134832984430e+00 * psi[9] +
          6.5625000000000000e+01 * (x * x * x) * (y * y) * psi[15] +
          3.3541019662496847e+00 * psi[5] * y + 1.1250000000000000e+01 * (x * x) * y * psi[10] +
          1.7184658856084400e+01 * x * (y * y) * psi[12] + 8.6602540378443860e-01 * psi[2];
        sol.dRdZ[sidx] = -dpsidy / dpsidx * dx[0] / dx[1];
        sol.dR[sidx] = -dpsidy * dx[0];
        sol.dZ[sidx] = dpsidx * dx[1];
        sidx += 1;
      }
      if ((-1 <= r2) && (r2 < 1)) {
        sol.nsol += 1;
        sol.R[sidx] = r2 * dx[0] * 0.5 + xc[0];
        double x = r2;
        double dpsidx =
          6.5625000000000000e+01 * (x * x) * (y * y * y) * psi[15] +
          -9.6824583655185426e-01 * psi[7] + -6.6555897559870685e+00 * (y * y) * psi[13] +
          5.7282196186947996e+00 * (y * y * y) * psi[12] +
          2.9047375096555625e+00 * psi[7] * (y * y) +
          3.3277948779935343e+01 * (x * x) * (y * y) * psi[13] +
          5.8094750193111251e+00 * psi[6] * x * y +
          -1.3125000000000000e+01 * (y * y * y) * psi[15] +
          9.9215674164922145e+00 * (x * x) * psi[8] + -3.7500000000000000e+00 * x * psi[10] +
          8.6602540378443860e-01 * psi[1] + -3.4369317712168801e+00 * y * psi[12] +
          -1.3311179511974137e+01 * x * psi[14] * y + -1.9843134832984430e+00 * psi[8] +
          -3.4369317712168801e+00 * y * psi[11] + -3.9375000000000000e+01 * (x * x) * y * psi[15] +
          1.7184658856084400e+01 * (x * x) * y * psi[11] + 2.2185299186623562e+00 * psi[13] +
          2.2185299186623560e+01 * x * psi[14] * (y * y * y) + 1.5000000000000000e+00 * y * psi[3] +
          -1.1092649593311780e+01 * (x * x) * psi[13] +
          1.1250000000000000e+01 * x * (y * y) * psi[10] + 7.8750000000000000e+00 * y * psi[15] +
          3.3541019662496847e+00 * x * psi[4];
        double dpsidy =
          -9.6824583655185426e-01 * psi[6] + 1.5000000000000000e+00 * x * psi[3] +
          2.2185299186623560e+01 * (x * x * x) * y * psi[13] +
          7.8750000000000000e+00 * x * psi[15] +
          3.3277948779935343e+01 * (x * x) * psi[14] * (y * y) + 2.2185299186623562e+00 * psi[14] +
          -3.4369317712168801e+00 * x * psi[12] + 9.9215674164922145e+00 * (y * y) * psi[9] +
          -3.4369317712168801e+00 * x * psi[11] + -1.3311179511974137e+01 * x * y * psi[13] +
          -1.1092649593311780e+01 * psi[14] * (y * y) +
          -3.9375000000000000e+01 * x * (y * y) * psi[15] +
          -1.3125000000000000e+01 * (x * x * x) * psi[15] + -3.7500000000000000e+00 * y * psi[10] +
          2.9047375096555625e+00 * psi[6] * (x * x) + 5.8094750193111251e+00 * psi[7] * x * y +
          -6.6555897559870685e+00 * (x * x) * psi[14] +
          5.7282196186947996e+00 * (x * x * x) * psi[11] + -1.9843134832984430e+00 * psi[9] +
          6.5625000000000000e+01 * (x * x * x) * (y * y) * psi[15] +
          3.3541019662496847e+00 * psi[5] * y + 1.1250000000000000e+01 * (x * x) * y * psi[10] +
          1.7184658856084400e+01 * x * (y * y) * psi[12] + 8.6602540378443860e-01 * psi[2];
        sol.dRdZ[sidx] = -dpsidy / dpsidx * dx[0] / dx[1];
        sol.dR[sidx] = -dpsidy * dx[0];
        sol.dZ[sidx] = dpsidx * dx[1];
        sidx += 1;
      }
    }
    return sol;
  }
  double gamma = B / A;
  double a = C / 3 / A - SQ(gamma);
  double b = 2 * CUB(gamma) - C * gamma / A + D / A;
  double complex rho = -4.0 * a + 0.0 * I;
  double complex s = -4.0 * b + 0.0 * I;
  double complex t = csqrt(cSQ(s) - cCUB(rho));
  double complex alpha = -0.5 + 0.5 * sqrt(3.0) * I;
  double complex alpha_0 = 1.0;
  double complex alpha_1 = alpha;
  double complex alpha_2 = cSQ(alpha);
  double complex x_0 =
    (0.5 + 0.0 * I) * (alpha_0 * croot(s + t, 3.0) + rho / alpha_0 / croot(s + t, 3.0));
  double complex x_1 =
    (0.5 + 0.0 * I) * (alpha_1 * croot(s + t, 3.0) + rho / alpha_1 / croot(s + t, 3.0));
  double complex x_2 =
    (0.5 + 0.0 * I) * (alpha_2 * croot(s + t, 3.0) + rho / alpha_2 / croot(s + t, 3.0));
  double complex r0 = x_0 - (gamma + 0.0 * I);
  double complex r1 = x_1 - (gamma + 0.0 * I);
  double complex r2 = x_2 - (gamma + 0.0 * I);
  double complex roots[3] = {r0, r1, r2};
  int sidx = 0;
  for (int i = 0; i < 3; i++) {
    double rpart = creal(roots[i]);
    double impart = cimag(roots[i]);
    if (rpart < 1.0 && rpart > -1.0 && fabs(impart) < 1e-10) {
      sol.nsol += 1;
      sol.R[sidx] = rpart * dx[0] * 0.5 + xc[0];
      double x = rpart;
      double dpsidx =
        6.5625000000000000e+01 * (x * x) * (y * y * y) * psi[15] +
        -9.6824583655185426e-01 * psi[7] + -6.6555897559870685e+00 * (y * y) * psi[13] +
        5.7282196186947996e+00 * (y * y * y) * psi[12] + 2.9047375096555625e+00 * psi[7] * (y * y) +
        3.3277948779935343e+01 * (x * x) * (y * y) * psi[13] +
        5.8094750193111251e+00 * psi[6] * x * y + -1.3125000000000000e+01 * (y * y * y) * psi[15] +
        9.9215674164922145e+00 * (x * x) * psi[8] + -3.7500000000000000e+00 * x * psi[10] +
        8.6602540378443860e-01 * psi[1] + -3.4369317712168801e+00 * y * psi[12] +
        -1.3311179511974137e+01 * x * psi[14] * y + -1.9843134832984430e+00 * psi[8] +
        -3.4369317712168801e+00 * y * psi[11] + -3.9375000000000000e+01 * (x * x) * y * psi[15] +
        1.7184658856084400e+01 * (x * x) * y * psi[11] + 2.2185299186623562e+00 * psi[13] +
        2.2185299186623560e+01 * x * psi[14] * (y * y * y) + 1.5000000000000000e+00 * y * psi[3] +
        -1.1092649593311780e+01 * (x * x) * psi[13] +
        1.1250000000000000e+01 * x * (y * y) * psi[10] + 7.8750000000000000e+00 * y * psi[15] +
        3.3541019662496847e+00 * x * psi[4];
      double dpsidy =
        -9.6824583655185426e-01 * psi[6] + 1.5000000000000000e+00 * x * psi[3] +
        2.2185299186623560e+01 * (x * x * x) * y * psi[13] + 7.8750000000000000e+00 * x * psi[15] +
        3.3277948779935343e+01 * (x * x) * psi[14] * (y * y) + 2.2185299186623562e+00 * psi[14] +
        -3.4369317712168801e+00 * x * psi[12] + 9.9215674164922145e+00 * (y * y) * psi[9] +
        -3.4369317712168801e+00 * x * psi[11] + -1.3311179511974137e+01 * x * y * psi[13] +
        -1.1092649593311780e+01 * psi[14] * (y * y) +
        -3.9375000000000000e+01 * x * (y * y) * psi[15] +
        -1.3125000000000000e+01 * (x * x * x) * psi[15] + -3.7500000000000000e+00 * y * psi[10] +
        2.9047375096555625e+00 * psi[6] * (x * x) + 5.8094750193111251e+00 * psi[7] * x * y +
        -6.6555897559870685e+00 * (x * x) * psi[14] +
        5.7282196186947996e+00 * (x * x * x) * psi[11] + -1.9843134832984430e+00 * psi[9] +
        6.5625000000000000e+01 * (x * x * x) * (y * y) * psi[15] +
        3.3541019662496847e+00 * psi[5] * y + 1.1250000000000000e+01 * (x * x) * y * psi[10] +
        1.7184658856084400e+01 * x * (y * y) * psi[12] + 8.6602540378443860e-01 * psi[2];
      sol.dRdZ[sidx] = -dpsidy / dpsidx * dx[0] / dx[1];
      sol.dR[sidx] = -dpsidy * dx[0];
      sol.dZ[sidx] = dpsidx * dx[1];
      sidx += 1;
    }
  }
  return sol;
}

// Compute R(psi,Z) given a psi and Z. Can return multiple solutions
// or no solutions. The number of roots found is returned and are
// copied in the array R and dR. The calling function must ensure that
// these arrays are big enough to hold all roots required
static int
R_psiZ(
  const struct gkyl_tok_geo *geo, double psi, double Z, int nmaxroots, double *R, double *dRdZ,
  double *dR, double *dZ
)
{
  int zcell = get_idx(1, Z, &geo->rzgrid, &geo->rzlocal);

  int sidx = 0;
  int idx[2] = {0, zcell};
  double dx[2] = {geo->rzgrid.dx[0], geo->rzgrid.dx[1]};

  struct gkyl_range rangeR;
  gkyl_range_deflate(&rangeR, &geo->rzlocal, (int[]){0, 1}, (int[]){0, zcell});

  // The scan has to cover the whole row: a row normally holds fewer crossings
  // than nmaxroots, so it never exits early, and its cost therefore tracks the
  // equilibrium file's radial resolution rather than the grid being built.
  //
  // Where psi enclosures are available the row is walked in runs, rejecting a
  // whole run with one test and then the surviving cells individually; without
  // them the same loop degenerates to one run covering the row, i.e. the plain
  // scan. Either way the cells that are solved are visited in ascending R, so
  // the roots come back in the same order.
  const int rlo = geo->rzlocal.lower[0], rup = geo->rzlocal.upper[0];
  const bool bounded = geo->psi_cell_bounds && geo->psi_block_bounds && Z >= geo->rzgrid.lower[1] &&
                       Z <= geo->rzgrid.upper[1] && zcell >= geo->rzlocal.lower[1] &&
                       zcell <= geo->rzlocal.upper[1];
  const int bsz = bounded ? geo->psi_block_size : rup - rlo + 1;
  const int nblk = bounded ? geo->psi_num_blocks : 1;
  const double *blk =
    bounded ? geo->psi_block_bounds + 2 * (size_t)(zcell - geo->rzlocal.lower[1]) * nblk : 0;

  for (int ib = 0; ib < nblk && sidx < nmaxroots; ++ib) {
    if (blk && (psi < blk[2 * ib] || psi > blk[2 * ib + 1])) {
      continue;
    }
    int i0 = rlo + ib * bsz, i1 = i0 + bsz - 1;
    if (i1 > rup) {
      i1 = rup;
    }

    for (int ir = i0; ir <= i1 && sidx < nmaxroots; ++ir) {
      idx[0] = ir;
      long loc = gkyl_range_idx(&geo->rzlocal, idx);

      if (bounded) {
        const double *pbound = gkyl_array_cfetch(geo->psi_cell_bounds, loc);
        if (psi < pbound[0] || psi > pbound[1]) {
          continue;
        }
      }

      const double *psih = gkyl_array_cfetch(geo->psiRZ, loc);
      double xc[2];
      gkyl_rect_grid_cell_center(&geo->rzgrid, idx, xc);

      struct RdRdZ_sol sol = geo->calc_roots(psih, psi, Z, xc, dx);

      if (sol.nsol > 0) {
        for (int s = 0; s < sol.nsol && sidx < nmaxroots; ++s) {
          if ((sol.R[s] > geo->rmin) && (sol.R[s] < geo->rmax)) {
            R[sidx] = sol.R[s];
            dRdZ[sidx] = sol.dRdZ[s];
            dR[sidx] = sol.dR[s];
            dZ[sidx] = sol.dZ[s];
            sidx += 1;
          }
        }
      }
    }
  }

  // Try again if we didn't find any. This fallback keeps the plain full scan:
  // it runs only when the first pass found nothing, so its cost is irrelevant,
  // and leaving it unfiltered means it can still recover a root there.
  if (sidx == 0 && geo->inexact_roots) {
    struct gkyl_range_iter riter;
    gkyl_range_iter_init(&riter, &rangeR);
    while (gkyl_range_iter_next(&riter) && sidx < nmaxroots) {
      long loc = gkyl_range_idx(&rangeR, riter.idx);
      const double *psih = gkyl_array_cfetch(geo->psiRZ, loc);

      double xc[2];
      idx[0] = riter.idx[0];
      gkyl_rect_grid_cell_center(&geo->rzgrid, idx, xc);

      struct RdRdZ_sol sol = calc_RdR_p2_tensor_with_tolerance(psih, psi, Z, xc, dx);

      if (sol.nsol > 0) {
        for (int s = 0; s < sol.nsol && sidx < nmaxroots; ++s) {
          if ((sol.R[s] > geo->rmin) && (sol.R[s] < geo->rmax)) {
            R[sidx] = sol.R[s];
            dRdZ[sidx] = sol.dRdZ[s];
            dR[sidx] = sol.dR[s];
            dZ[sidx] = sol.dZ[s];
            sidx += 1;
          }
        }
      }
    }
  }

  return sidx;
}

// Compute R(psi,Z) given a psi and Z. Can return multiple solutions
// or no solutions. The number of roots found is returned and are
// copied in the array R and dR. The calling function must ensure that
// these arrays are big enough to hold all roots required
static int
R_psiZ_cubic(
  const struct gkyl_tok_geo *geo, double psi, double Z, int nmaxroots, double *R, double *dRdZ,
  double *dR, double *dZ
)
{
  int zcell = get_idx(1, Z, &geo->rzgrid_cubic, &geo->rzlocal_cubic);

  int sidx = 0;
  int idx[2] = {0, zcell};
  double dx[2] = {geo->rzgrid_cubic.dx[0], geo->rzgrid_cubic.dx[1]};

  // The two-level enclosure scan of R_psiZ, on the cubic representation's own
  // enclosures (2026-10-03; before, every cell of the row was solved, and 98%
  // of them hold no root). Without enclosures it is the plain scan of the
  // whole row. Cells are visited in ascending R either way.
  const int rlo = geo->rzlocal_cubic.lower[0], rup = geo->rzlocal_cubic.upper[0];
  const bool bounded = geo->psi_cell_bounds_cubic && geo->psi_block_bounds_cubic &&
                       Z >= geo->rzgrid_cubic.lower[1] && Z <= geo->rzgrid_cubic.upper[1] &&
                       zcell >= geo->rzlocal_cubic.lower[1] && zcell <= geo->rzlocal_cubic.upper[1];
  const int bsz = bounded ? geo->psi_block_size_cubic : rup - rlo + 1;
  const int nblk = bounded ? geo->psi_num_blocks_cubic : 1;
  const double *blk = bounded ? geo->psi_block_bounds_cubic +
                                  2 * (size_t)(zcell - geo->rzlocal_cubic.lower[1]) * nblk :
                                0;

  for (int ib = 0; ib < nblk && sidx < nmaxroots; ++ib) {
    if (blk && (psi < blk[2 * ib] || psi > blk[2 * ib + 1])) {
      continue;
    }
    int i0 = rlo + ib * bsz, i1 = i0 + bsz - 1;
    if (i1 > rup) {
      i1 = rup;
    }

    for (int ir = i0; ir <= i1 && sidx < nmaxroots; ++ir) {
      idx[0] = ir;
      long loc = gkyl_range_idx(&geo->rzlocal_cubic, idx);

      if (bounded) {
        const double *pbound = gkyl_array_cfetch(geo->psi_cell_bounds_cubic, loc);
        if (psi < pbound[0] || psi > pbound[1]) {
          continue;
        }
      }

      const double *psih = gkyl_array_cfetch(geo->psiRZ_cubic, loc);
      double xc[2];
      gkyl_rect_grid_cell_center(&geo->rzgrid_cubic, idx, xc);

      struct RdRdZ_sol sol = geo->calc_roots(psih, psi, Z, xc, dx);

      if (sol.nsol > 0) {
        for (int s = 0; s < sol.nsol && sidx < nmaxroots; ++s) {
          if ((sol.R[s] > geo->rmin) && (sol.R[s] < geo->rmax)) {
            R[sidx] = sol.R[s];
            dRdZ[sidx] = sol.dRdZ[s];
            dR[sidx] = sol.dR[s];
            dZ[sidx] = sol.dZ[s];
            sidx += 1;
          }
        }
      }
    }
  }

  return sidx;
}

/**
 * Evaluate first and optional second derivatives of the linear or quadratic DG flux.
 *
 * @param poly_order Tensor basis order, either 1 (four modes) or 2 (nine modes).
 * @param psih Modal coefficients of one equilibrium cell.
 * @param eta Reference-cell coordinates (R, Z).
 * @param dx Physical equilibrium-cell widths (dR, dZ) [m].
 * @param grad Output physical derivatives (dpsi/dR, dpsi/dZ).
 * @param hess Output physical derivatives (d2psi/dR2, d2psi/dZ2, d2psi/dRdZ), or NULL.
 */
static inline void
tok_eval_dg_flux_derivs(
  int poly_order, const double *psih, const double eta[2], const double dx[2], double grad[2],
  double hess[3]
)
{
  double x = eta[0], y = eta[1], dpsidx, dpsidy;
  assert(poly_order == 1 || poly_order == 2);
  if (poly_order == 1) {
    // A bilinear cell has no pure second derivatives, but retains its mixed derivative.
    dpsidx = 1.5 * psih[3] * y + 0.8660254037844386 * psih[1];
    dpsidy = 1.5 * psih[3] * x + 0.8660254037844386 * psih[2];
    if (hess) {
      hess[0] = hess[1] = 0;
      hess[2] = 1.5 * psih[3] * (2.0 / dx[0]) * (2.0 / dx[1]);
    }
  } else {
    dpsidx = 5.625 * psih[8] * (2.0 * x * SQ(y) - 0.6666666666666666 * x) +
             2.904737509655563 * psih[7] * (SQ(y) - 0.3333333333333333) +
             5.809475019311126 * psih[6] * x * y + 1.5 * psih[3] * y +
             3.354101966249684 * psih[4] * x + 0.8660254037844386 * psih[1];
    dpsidy = 5.625 * psih[8] * (2.0 * SQ(x) * y - 0.6666666666666666 * y) +
             5.809475019311126 * psih[7] * x * y + 3.354101966249684 * psih[5] * y +
             2.904737509655563 * psih[6] * (SQ(x) - 0.3333333333333333) + 1.5 * psih[3] * x +
             0.8660254037844386 * psih[2];
    if (hess) {
      double d2psidx2 = 11.25 * psih[8] * y * y + 5.809475019311125 * psih[6] * y - 3.75 * psih[8] +
                        3.354101966249685 * psih[4];
      double d2psidy2 = 11.25 * psih[8] * x * x + 5.809475019311125 * psih[7] * x - 3.75 * psih[8] +
                        3.354101966249685 * psih[5];
      double d2psidxdy = 22.5 * psih[8] * x * y + 5.809475019311125 * psih[7] * y +
                         5.809475019311125 * psih[6] * x + 1.5 * psih[3];
      hess[0] = d2psidx2 * (2.0 / dx[0]) * (2.0 / dx[0]);
      hess[1] = d2psidy2 * (2.0 / dx[1]) * (2.0 / dx[1]);
      hess[2] = d2psidxdy * (2.0 / dx[0]) * (2.0 / dx[1]);
    }
  }
  grad[0] = dpsidx * 2.0 / dx[0];
  grad[1] = dpsidy * 2.0 / dx[1];
}

/**
 * Evaluate the physical gradient magnitude of the linear DG flux.
 *
 * @param psih Modal coefficients of one equilibrium cell.
 * @param eta Reference-cell coordinates (R, Z).
 * @param dx Physical equilibrium-cell widths (dR, dZ) [m].
 * @return Magnitude of the poloidal flux gradient.
 */
static double
calc_grad_psi_p1(const double *psih, const double eta[2], const double dx[2])
{
  double grad[2];
  tok_eval_dg_flux_derivs(1, psih, eta, dx, grad, NULL);
  return sqrt(grad[0] * grad[0] + grad[1] * grad[1]);
}

/**
 * Evaluate the physical gradient magnitude of the quadratic DG flux.
 *
 * @param psih Modal coefficients of one equilibrium cell.
 * @param eta Reference-cell coordinates (R, Z).
 * @param dx Physical equilibrium-cell widths (dR, dZ) [m].
 * @return Magnitude of the poloidal flux gradient.
 */
static double
calc_grad_psi_p2_tensor(const double *psih, const double eta[2], const double dx[2])
{
  double grad[2];
  tok_eval_dg_flux_derivs(2, psih, eta, dx, grad, NULL);
  return sqrt(grad[0] * grad[0] + grad[1] * grad[1]);
}

static double
calc_grad_psi_p3(const double *psih, const double eta[2], const double dx[2])
{
  double x = eta[0];
  double y = eta[1];
  double dpsidx =
    6.5625000000000000e+01 * (x * x) * (y * y * y) * psih[15] + -9.6824583655185426e-01 * psih[7] +
    -6.6555897559870685e+00 * (y * y) * psih[13] + 5.7282196186947996e+00 * (y * y * y) * psih[12] +
    2.9047375096555625e+00 * psih[7] * (y * y) +
    3.3277948779935343e+01 * (x * x) * (y * y) * psih[13] +
    5.8094750193111251e+00 * psih[6] * x * y + -1.3125000000000000e+01 * (y * y * y) * psih[15] +
    9.9215674164922145e+00 * (x * x) * psih[8] + -3.7500000000000000e+00 * x * psih[10] +
    8.6602540378443860e-01 * psih[1] + -3.4369317712168801e+00 * y * psih[12] +
    -1.3311179511974137e+01 * x * psih[14] * y + -1.9843134832984430e+00 * psih[8] +
    -3.4369317712168801e+00 * y * psih[11] + -3.9375000000000000e+01 * (x * x) * y * psih[15] +
    1.7184658856084400e+01 * (x * x) * y * psih[11] + 2.2185299186623562e+00 * psih[13] +
    2.2185299186623560e+01 * x * psih[14] * (y * y * y) + 1.5000000000000000e+00 * y * psih[3] +
    -1.1092649593311780e+01 * (x * x) * psih[13] + 1.1250000000000000e+01 * x * (y * y) * psih[10] +
    7.8750000000000000e+00 * y * psih[15] + 3.3541019662496847e+00 * x * psih[4];
  double dpsidy =
    -9.6824583655185426e-01 * psih[6] + 1.5000000000000000e+00 * x * psih[3] +
    2.2185299186623560e+01 * (x * x * x) * y * psih[13] + 7.8750000000000000e+00 * x * psih[15] +
    3.3277948779935343e+01 * (x * x) * psih[14] * (y * y) + 2.2185299186623562e+00 * psih[14] +
    -3.4369317712168801e+00 * x * psih[12] + 9.9215674164922145e+00 * (y * y) * psih[9] +
    -3.4369317712168801e+00 * x * psih[11] + -1.3311179511974137e+01 * x * y * psih[13] +
    -1.1092649593311780e+01 * psih[14] * (y * y) +
    -3.9375000000000000e+01 * x * (y * y) * psih[15] +
    -1.3125000000000000e+01 * (x * x * x) * psih[15] + -3.7500000000000000e+00 * y * psih[10] +
    2.9047375096555625e+00 * psih[6] * (x * x) + 5.8094750193111251e+00 * psih[7] * x * y +
    -6.6555897559870685e+00 * (x * x) * psih[14] + 5.7282196186947996e+00 * (x * x * x) * psih[11] +
    -1.9843134832984430e+00 * psih[9] + 6.5625000000000000e+01 * (x * x * x) * (y * y) * psih[15] +
    3.3541019662496847e+00 * psih[5] * y + 1.1250000000000000e+01 * (x * x) * y * psih[10] +
    1.7184658856084400e+01 * x * (y * y) * psih[12] + 8.6602540378443860e-01 * psih[2];
  dpsidx = dpsidx * 2.0 / dx[0];
  dpsidy = dpsidy * 2.0 / dx[1];
  return sqrt(dpsidx * dpsidx + dpsidy * dpsidy);
}

// Function context to pass to coutour integration function
struct contour_ctx {
  const struct gkyl_tok_geo *geo;
  double psi, last_R;
  long ncall;
};

// Function to pass to numerical quadrature to integrate along a contour
static inline double
contour_func(double Z, void *ctx)
{
  struct contour_ctx *c = ctx;
  c->ncall += 1;
  double R[4] = {0}, dRdZ[4] = {0};
  double dR[4] = {0}, dZ[4] = {0};

  int nr = gkyl_tok_geo_R_psiZ(c->geo, c->psi, Z, 4, R, dRdZ, dR, dZ);
  double drdz = nr == 1 ? dRdZ[0] : choose_closest(c->last_R, R, dRdZ, nr);

  return nr > 0 ? sqrt(1 + drdz * drdz) : 0.0;
}

static inline double
phi_contour_func(double Z, void *ctx)
{
  struct contour_ctx *c = ctx;
  c->ncall += 1;
  double R[4] = {0}, dRdZ[4] = {0};
  double dR[4] = {0}, dZ[4] = {0};

  int nr = gkyl_tok_geo_R_psiZ(c->geo, c->psi, Z, 4, R, dRdZ, dR, dZ);
  double drdz = nr == 1 ? dRdZ[0] : choose_closest(c->last_R, R, dRdZ, nr);
  double r_curr = nr == 1 ? R[0] : choose_closest(c->last_R, R, R, nr);

  if (c->geo->use_cubics) {
    double xn[2] = {r_curr, Z};
    double fout[3];
    c->geo->efit->evf->eval_cubic_wgrad(0.0, xn, fout, c->geo->efit->evf->ctx);
    double dpsidR = fout[1];
    double dpsidZ = fout[2];
    double grad_psi_mag = sqrt(dpsidR * dpsidR + dpsidZ * dpsidZ);

    double result = (1 / r_curr / grad_psi_mag) * sqrt(1 + drdz * drdz);
    return nr > 0 ? result : 0.0;
  } else {
    int rzidx[2];
    int idxtemp = c->geo->rzlocal.lower[0] +
                  (int)floor((r_curr - c->geo->rzgrid.lower[0]) / c->geo->rzgrid.dx[0]);
    idxtemp = GKYL_MIN2(idxtemp, c->geo->rzlocal.upper[0]);
    idxtemp = GKYL_MAX2(idxtemp, c->geo->rzlocal.lower[0]);
    rzidx[0] = idxtemp;
    idxtemp =
      c->geo->rzlocal.lower[1] + (int)floor((Z - c->geo->rzgrid.lower[1]) / c->geo->rzgrid.dx[1]);
    idxtemp = GKYL_MIN2(idxtemp, c->geo->rzlocal.upper[1]);
    idxtemp = GKYL_MAX2(idxtemp, c->geo->rzlocal.lower[1]);
    rzidx[1] = idxtemp;

    long loc = gkyl_range_idx((&c->geo->rzlocal), rzidx);
    const double *psih = gkyl_array_cfetch(c->geo->psiRZ, loc);

    double xc[2];
    gkyl_rect_grid_cell_center((&c->geo->rzgrid), rzidx, xc);
    double x = (r_curr - xc[0]) / (c->geo->rzgrid.dx[0] * 0.5);
    double y = (Z - xc[1]) / (c->geo->rzgrid.dx[1] * 0.5);

    double eta[2] = {x, y};
    double grad_psi_mag = c->geo->calc_grad_psi(psih, eta, c->geo->rzgrid.dx);

    double result = (1 / r_curr / grad_psi_mag) * sqrt(1 + drdz * drdz);
    return nr > 0 ? result : 0.0;
  }
}

static inline double
dphidtheta_integrand(double Z, void *ctx)
{
  struct contour_ctx *c = ctx;
  c->ncall += 1;
  double R[4] = {0}, dRdZ[4] = {0};
  double dR[4] = {0}, dZ[4] = {0};

  int nr = gkyl_tok_geo_R_psiZ(c->geo, c->psi, Z, 4, R, dRdZ, dR, dZ);
  double drdz = nr == 1 ? dRdZ[0] : choose_closest(c->last_R, R, dRdZ, nr);
  double r_curr = nr == 1 ? R[0] : choose_closest(c->last_R, R, R, nr);

  if (c->geo->use_cubics) {
    double xn[2] = {r_curr, Z};
    double fout[3];
    c->geo->efit->evf->eval_cubic_wgrad(0.0, xn, fout, c->geo->efit->evf->ctx);
    double dpsidR = fout[1];
    double dpsidZ = fout[2];
    double grad_psi_mag = sqrt(dpsidR * dpsidR + dpsidZ * dpsidZ);

    double result = (1 / r_curr / grad_psi_mag);
    return nr > 0 ? result : 0.0;
  } else {
    int rzidx[2];
    int idxtemp = c->geo->rzlocal.lower[0] +
                  (int)floor((r_curr - c->geo->rzgrid.lower[0]) / c->geo->rzgrid.dx[0]);
    idxtemp = GKYL_MIN2(idxtemp, c->geo->rzlocal.upper[0]);
    idxtemp = GKYL_MAX2(idxtemp, c->geo->rzlocal.lower[0]);
    rzidx[0] = idxtemp;
    idxtemp =
      c->geo->rzlocal.lower[1] + (int)floor((Z - c->geo->rzgrid.lower[1]) / c->geo->rzgrid.dx[1]);
    idxtemp = GKYL_MIN2(idxtemp, c->geo->rzlocal.upper[1]);
    idxtemp = GKYL_MAX2(idxtemp, c->geo->rzlocal.lower[1]);
    rzidx[1] = idxtemp;

    long loc = gkyl_range_idx((&c->geo->rzlocal), rzidx);
    const double *psih = gkyl_array_cfetch(c->geo->psiRZ, loc);

    double xc[2];
    gkyl_rect_grid_cell_center((&c->geo->rzgrid), rzidx, xc);
    double x = (r_curr - xc[0]) / (c->geo->rzgrid.dx[0] * 0.5);
    double y = (Z - xc[1]) / (c->geo->rzgrid.dx[1] * 0.5);

    double eta[2] = {x, y};
    double grad_psi_mag = c->geo->calc_grad_psi(psih, eta, c->geo->rzgrid.dx);
    double result = (1 / r_curr / grad_psi_mag);
    return nr > 0 ? result : 0.0;
  }
}

/**
 * Integrate the poloidal arc on one branch, using the same face cuts for full and partial slabs.
 *
 * @param row Flux surface and pass-owned workspace for its radial-face crossings.
 * @param zmin Lower integration height [m].
 * @param zmax Upper integration height [m].
 * @param rclose Radius selecting the contour branch [m].
 * @param use_memo Use the caller's Z-slab arc cache.
 * @param fill_memo Populate the cache for this branch and flux.
 * @param memo Caller-owned slab lengths, or NULL when use_memo is false.
 * @return Poloidal arc length [m].
 */
double tok_integrate_psi_contour_memo(
  struct arc_length_ctx *row, double zmin, double zmax, double rclose, bool use_memo,
  bool fill_memo, double *memo
);

static double
integrate_phi_along_psi_contour_memo(
  const struct gkyl_tok_geo *geo, double psi, double zmin, double zmax, double rclose,
  bool use_memo, bool fill_memo, double *memo
)
{
  struct contour_ctx ctx = {.geo = geo, .psi = psi, .ncall = 0, .last_R = rclose};

  int nlevels = geo->quad_param.max_level;
  double eps = geo->quad_param.eps;

  struct gkyl_rect_grid rzgrid;
  struct gkyl_range rzlocal;
  if (geo->use_cubics) {
    rzgrid = geo->rzgrid_cubic;
    rzlocal = geo->rzlocal_cubic;
  } else {
    rzgrid = geo->rzgrid;
    rzlocal = geo->rzlocal;
  }

  double dz = rzgrid.dx[1];
  double zlo = rzgrid.lower[1];
  int izlo = rzlocal.lower[1], izup = rzlocal.upper[1];

  int ilo = get_idx(1, zmin, &rzgrid, &rzlocal);
  int iup = get_idx(1, zmax, &rzgrid, &rzlocal);

  double res = 0.0;
  for (int i = ilo; i <= iup; ++i) {
    double z1 = gkyl_median(zmin, zlo + (i - izlo) * dz, zlo + (i - izlo + 1) * dz);
    double z2 = gkyl_median(zmax, zlo + (i - izlo) * dz, zlo + (i - izlo + 1) * dz);

    if (z1 < z2) {
      if (use_memo) {
        if (fill_memo) {
          struct gkyl_qr_res res_local = gkyl_dbl_exp(phi_contour_func, &ctx, z1, z2, nlevels, eps);
          memo[i - izlo] = res_local.res;
          res += res_local.res;
        } else {
          if (z2 - z1 == dz) {
            res += memo[i - izlo];
          } else {
            struct gkyl_qr_res res_local =
              gkyl_dbl_exp(phi_contour_func, &ctx, z1, z2, nlevels, eps);
            res += res_local.res;
          }
        }
      } else {
        struct gkyl_qr_res res_local = gkyl_dbl_exp(phi_contour_func, &ctx, z1, z2, nlevels, eps);
        res += res_local.res;
      }
    }
  }

  ((struct gkyl_tok_geo *)geo)->stat.nquad_cont_calls += ctx.ncall;
  return res;
}

/**
 * Integrate to an interior node from a regular station of its bracket (PR #1168, 21296c927).
 *
 * @param ctx Current flux row.
 * @param row Ordered spatial trace.
 * @param lo Station preceding the node.
 * @param hi Station following the node.
 * @param rz Physical node coordinates [m].
 * @param phi Output signed toroidal phase [rad].
 * @return True if the node coincides with a station or the finite partial integral succeeds.
 */
bool tok_phase_in_bracket(
  const struct arc_length_ctx *ctx, const struct tok_flux_trace *row,
  const struct tok_phase_station *lo, const struct tok_phase_station *hi, const double rz[2],
  double *phi
);

/**
 * Invert the poloidal arc, accepting endpoint roundoff and bisecting if Ridders stalls.
 *
 * @param ctx Prepared flux row and selected height bracket.
 * @param flo Arc residual at the lower height [m].
 * @param fhi Arc residual at the upper height [m].
 * @return Height inside the bracket. Stops if the bracket is invalid or inversion fails.
 */
struct gkyl_qr_res tok_arc_root(struct arc_length_ctx *ctx, double flo, double fhi);

double phi_func(double alpha_curr, double Z, void *ctx);
double tok_plate_psi_func(double s, void *ctx);

/**
 * Locate a prescribed strike without terminating on a missing intersection.
 *
 * @param pctx Equilibrium and target flux.
 * @param lower Request the lower plate.
 * @param reflect_missing Allow the opposite callback to supply the reflected curve if this plate is absent.
 * @param rz Output strike position (R,Z) [m].
 * @return True if the plate intersects the requested flux.
 */
bool tok_try_plate_point(
  const struct plate_ctx *pctx, bool lower, bool reflect_missing, double rz[2]
);

/**
 * Check that a callback strike is inside the radial window and on its expected divertor leg.
 *
 * The leg follows from the side of the strike the SOL lies on, seen facing the X-point from a
 * private-flux row and the magnetic axis from an SOL row or the separatrix. This assumes that the leg
 * leaves the strike less than 90 degrees from that direction.
 *
 * @param geo Equilibrium, its X-points, magnetic axis and allowed radial bounds.
 * @param rz Actual callback strike position (R,Z) [m].
 * Inner-wall-limited endpoints are not on divertor legs and use tok_plate_nearer_requested_crossing.
 *
 * @param inboard True if the inboard divertor leg is expected, false for the outboard leg.
 * @return True if the strike is admissible.
 */
bool tok_plate_on_expected_leg(const struct gkyl_tok_geo *geo, const double rz[2], bool inboard);

/**
 * Check that an inner-wall-limited endpoint is inside the radial window and on the requested branch
 * of its flux surface: nearer the crossing found from the requested reference radius than the one
 * found from the opposite reference radius, at the endpoint's height.
 *
 * @param geo Equilibrium and allowed radial bounds.
 * @param psi Flux at the endpoint.
 * @param rz Actual endpoint position (R,Z) [m].
 * @param ref Reference radius selecting the requested branch [m].
 * @param opposite_ref Reference radius selecting the opposite branch [m].
 * @return True if the endpoint is admissible, allowing nearby DG roots on the same branch.
 */
bool tok_plate_nearer_requested_crossing(
  const struct gkyl_tok_geo *geo, double psi, const double rz[2], double ref, double opposite_ref
);

/**
 * Find both private-flux or lower-single-null SOL strike heights and prescribed radii.
 *
 * @param inp Block input with the fixed plate heights.
 * @param ctx Receives the left and right strike heights and prescribed strike radii [m].
 * @param pctx Plate solver with the active equilibrium.
 * @param psi Flux of the requested surface.
 * @param upper True for the upper private-flux pair; false for lower private flux or LSN SOL.
 * @return True if both strikes are available and callbacks obey the radial bounds and expected divertor-leg ordering.
 */
bool tok_try_set_pf_plates(
  const struct gkyl_tok_geo_grid_inp *inp, struct arc_length_ctx *ctx, struct plate_ctx *pctx,
  double psi, bool upper
);

/**
 * Find both private-flux or lower-single-null SOL strike heights and prescribed radii.
 *
 * @param inp Block input with the fixed plate heights.
 * @param ctx Receives the left and right strike heights and prescribed strike radii [m].
 * @param pctx Plate solver with the active equilibrium.
 * @param psi Flux of the requested surface.
 * @param upper True for the upper private-flux pair; false for lower private flux or LSN SOL.
 */
void tok_set_pf_plates(
  const struct gkyl_tok_geo_grid_inp *inp, struct arc_length_ctx *ctx, struct plate_ctx *pctx,
  double psi, bool upper
);

/**
 * Locate fixed-height or prescribed strikes on the requested double-null SOL leg.
 *
 * @param inp Block supplying the fixed strike heights.
 * @param geo Equilibrium, radial bounds and plate callbacks.
 * @param ctx Row flux and reference radius, updated with the strike radii and heights [m].
 * @return True if each strike lies inside the radial window on the expected divertor leg.
 */
bool tok_try_set_sol_strikes(
  const struct gkyl_tok_geo_grid_inp *inp, const struct gkyl_tok_geo *geo,
  struct arc_length_ctx *ctx
);

/*
 * Used to set zmin and zmax and attributes of arc_ctx before looping over arc length
*/
void tok_find_endpoints(
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, struct arc_length_ctx *arc_ctx,
  struct plate_ctx *pctx, double psi_curr, double alpha_curr, double *arc_memo,
  double *arc_memo_left, double *arc_memo_right
);

/**
 * Identify a block's position along a split double-null SOL branch from the lower plate.
 *
 * @param inp Block topology and half-domain selection.
 * @return 0 for the lower leg, 1 for the middle, 2 for the upper leg, or -1 outside this chain.
 */
static inline int
tok_dn_sol_segment(const struct gkyl_tok_geo_grid_inp *inp)
{
  switch (inp->ftype) {
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO:
      return 0;
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID:
      return 1;
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP:
      return inp->half_domain ? -1 : 2;
    default:
      return -1;
  }
}

/**
 * Locate a private-flux leg in the chain starting at the first plate callback.
 *
 * @param type Tokamak block type.
 * @return 0 for the first leg, 1 for the second, or -1 outside a private-flux pair.
 */
static inline int
tok_pf_segment(enum gkyl_tok_geo_type type)
{
  switch (type) {
    case GKYL_GEOMETRY_TOKAMAK_PF_LO_R:
    case GKYL_GEOMETRY_TOKAMAK_PF_UP_L:
      return 0;
    case GKYL_GEOMETRY_TOKAMAK_PF_LO_L:
    case GKYL_GEOMETRY_TOKAMAK_PF_UP_R:
      return 1;
    default:
      return -1;
  }
}

/**
 * Measure a private-flux leg's theta interval on the plate-to-plate separatrix.
 *
 * @param inp Private-flux topology, plate heights and branch reference radii.
 * @param geo Equilibrium supplying the X-point, flux and plate callbacks.
 * @param row Reusable trace storage. Its theta bounds cover the full chain for regular rows.
 * @param extent Output lower and upper theta labels of the requested leg [rad].
 * @return Arc length [m], or -1 if the chain cannot be traced.
 */
double tok_pf_extent(
  const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, struct tok_flux_trace *row,
  double extent[2]
);

/**
 * Measure a split double-null SOL block's theta interval on its separatrix chain.
 *
 * @param inp Block topology, plate heights and branch reference radii.
 * @param geo Equilibrium with its plate callbacks and COCOS 3 traversal direction.
 * @param row Reusable trace storage. Its theta bounds cover the path sampled on regular rows.
 * @param extent Output lower and upper theta labels of this block [rad].
 * @return Fraction of the chain from the lower strike to the lower X-point.
 */
double tok_split_sol_extent(
  const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, struct tok_flux_trace *row,
  double extent[2]
);

/**
 * Set a split-core ray block's theta bounds from the measured separatrix arcs.
 *
 * @param inp Core branch, domain selection and midplane reference radii.
 * @param geo Equilibrium with the active flux representation and COCOS 3 orientation.
 * @param row Reusable trace storage. Receives theta_lo and theta_up in radians.
 * @return First branch's arc fraction in chain order (inboard on a half core, outboard on a full core).
 */
double tok_split_core_extent(
  const struct gkyl_tok_geo_grid_inp *inp, const struct gkyl_tok_geo *geo,
  struct tok_flux_trace *row
);

/**
 * Check the block's required X-point count in the active flux reconstruction.
 *
 * @param inp Block topology and upper turning-point bracket.
 * @param geo Equilibrium supplying the DG or cubic X-points.
 * @param fatal Terminate with the construction diagnostic if too few X-points were found.
 * @return True if the block's X-point count requirement is met.
 */
bool tok_check_xpts(
  const struct gkyl_tok_geo_grid_inp *inp, const struct gkyl_tok_geo *geo, bool fatal
);

/**
 * Find the reference block's computational bounds for use in tracing or in a public extent query.
 *
 * @param inp Block configuration.
 * @param geo Tokamak geometry supplying the active equilibrium and traversal direction.
 * @param theta_lo Output lower computational poloidal bound [rad].
 * @param theta_up Output upper computational poloidal bound [rad].
 */
void tok_geo_set_extent(
  const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, double *theta_lo,
  double *theta_up
);

/*
 * Used to set arc_ctx attributes before using ridders to find z
*/
void tok_set_ridders(
  struct gkyl_tok_geo_grid_inp *inp, struct arc_length_ctx *arc_ctx, double psi_curr,
  double arcL_curr, double *rclose, double *ridders_min, double *ridders_max
);

/**
 * Find vertical crossings of a cubic flux contour at a fixed major radius.
 *
 * @param geo Geometry using the cubic representation.
 * @param psi Requested poloidal flux.
 * @param R Major radius within the equilibrium grid.
 * @param nmax Capacity of the output array.
 * @param Z Output vertical coordinates in ascending order.
 * @return Number of crossings written.
 */
int tok_geo_Z_psiR_cubic(const struct gkyl_tok_geo *geo, double psi, double R, int nmax, double *Z);

/**
 * Integrate F/(R |grad psi|) over the poloidal arc of one regular contour bracket.
 *
 * @param geo Equilibrium supplying the active flux and gradient.
 * @param psi Flux of the two endpoints.
 * @param fpol Signed toroidal field function R B_phi.
 * @param a Starting (R,Z) coordinates [m].
 * @param b Ending (R,Z) coordinates [m], on the same local branch.
 * @param angle Output increment for traversal along the poloidal field [rad].
 * @return True when both quadrature and contour projection succeed.
 */
bool tok_phi_integral(
  const struct gkyl_tok_geo *geo, double psi, double fpol, const double a[2], const double b[2],
  double *angle
);

/**
 * Measure the lower-single-null SOL trace or its closed core separatrix at equilibrium grid heights.
 *
 * @param ctx Current flux, branch radii, strike heights and upper turning height.
 * @param row Reusable trace, zero-initialized on first use. On success its reference points are
 *   the two sides of the upper turn, both saddle visits on the separatrix, and the strikes for SOL rows.
 *   The caller owns row->points, including after failure.
 * @return True if the complete requested row was measured.
 */
bool tok_lsn_exact_row(const struct arc_length_ctx *ctx, struct tok_flux_trace *row);

/**
 * Measure a prepared row once for all the nodes sampled on it.
 *
 * @param geo Equilibrium supplying the active flux.
 * @param psi Requested flux.
 * @param row Reference stations. Receives cumulative arc at each original and refined station.
 *   Initialize the point buffer to zero on first use and free row->points after the last call.
 */
void tok_measure_trace(const struct gkyl_tok_geo *geo, double psi, struct tok_flux_trace *row);

/**
 * Follow a single contour branch between two known points on the requested surface.
 * Follow the nearest crossing at intermediate steps when the equilibrium grid is finer
 * than the requested station spacing.
 *
 * @param geo Tokamak equilibrium and active flux representation.
 * @param psi Requested poloidal flux.
 * @param param_is_r True to sweep R and solve for Z, false to sweep Z and solve for R.
 * @param rfixed Starting major radius [m].
 * @param zfixed Starting height [m].
 * @param rx Ending major radius [m].
 * @param zx Ending height [m].
 * @param n Number of samples including both endpoints (at least three).
 * @param r Output major radii [m], in traversal order, valid on success.
 * @param z Output heights [m], in traversal order, valid on success.
 * @param cluster_fixed_endpoint Use quadratic R spacing near a midplane turning point.
 * @param refine Allow intermediate crossings to resolve long reference chords.
 * @param score Output dimensionless step-size score on success. Smaller is smoother.
 * @return True if the candidate resolves the branch and passes the continuity checks.
 */
bool tok_build_contour_candidate(
  const struct gkyl_tok_geo *geo, double psi, bool param_is_r, double rfixed, double zfixed,
  double rx, double zx, int n, double *r, double *z, bool cluster_fixed_endpoint, bool refine,
  double *score
);

/**
 * Locate the upper turn of a flux surface by bisecting from a known crossing.
 *
 * @param geo Equilibrium supplying the radial roots.
 * @param psi_curr Flux of the contour.
 * @param zlo Height with a known radial crossing [m].
 * @param zmax Upper height bracket [m], replaced by the upper turn.
 * @param tolerance Height tolerance [m], or zero for the default.
 */
void find_upper_turning_point(
  struct gkyl_tok_geo *geo, double psi_curr, double zlo, double *zmax, double tolerance
);

/**
 * Locate the lower and upper vertical turns of a core contour using the magnetic-axis midplane.
 *
 * @param geo Tokamak equilibrium with the core radial search bounds.
 * @param psi Poloidal flux of a contour crossing the midplane.
 * @param zlo Lower bracketing height [m], replaced by the lower turn.
 * @param zup Upper bracketing height [m], replaced by the upper turn.
 */
void tok_core_turning_points(struct gkyl_tok_geo *geo, double psi, double *zlo, double *zup);

/**
 * Trace one regular closed core surface through both vertical turning points.
 * Sample a full revolution from the supplied X-point cut in the COCOS 3 poloidal field direction.
 *
 * @param geo Equilibrium with the radial bounds and side references set for the core block.
 * @param psi Poloidal flux of the regular closed surface.
 * @param zlo Lower turning-point height from the core endpoint solver [m].
 * @param zup Upper turning-point height from the core endpoint solver [m].
 * @param n Number of output nodes including the repeated X-point cut, at least five.
 * @param rxptcut Major radius of the X-point cut on the requested surface [m].
 * @param zxptcut Height of the X-point cut [m].
 * @param r Output major radii [m], of length n and valid on success.
 * @param z Output heights [m], of length n and valid on success.
 * @return True if the two branches close and all samples can be placed on the surface.
 */
bool tok_ext_build_closed_core_trace(
  const struct gkyl_tok_geo *geo, double psi, double zlo, double zup, int n, double rxptcut,
  double zxptcut, double *r, double *z
);

/**
 * Trace a lower-single-null contour from its outboard end over the upper turn
 * to its inboard end, reversing the traversal for outward-decreasing flux.
 *
 * @param geo Equilibrium with the block's radial bounds and branch references.
 * @param psi Poloidal flux of the requested row.
 * @param zup Upper turning height of this row from the endpoint solver [m].
 * @param n Number of output nodes, including the endpoints, at least five.
 * @param outer Outboard endpoint (R,Z) on the row at or below the magnetic-axis height [m].
 * @param inner Inboard endpoint (R,Z) on the row at or below the magnetic-axis height [m].
 * @param r Output major radii [m], of length n and valid on success.
 * @param z Output heights [m], of length n and valid on success.
 * @return True if both ends connect through the upper turn and every sample lies on the row.
 */
bool tok_build_lsn_upper_trace(
  const struct gkyl_tok_geo *geo, double psi, double zup, int n, const double outer[2],
  const double inner[2], double *r, double *z
);

struct tok_core_ray {
  double xpt[2], far[2]; // Endpoints (R,Z) [m], at the active X-point and on the far core surface.
  double psi_far; // Physical poloidal flux at the far radial boundary.
};

/**
 * Aim a straight core ray from the selected null at the nearest point on the far core loop.
 *
 * @param geo Equilibrium with core radial search bounds and branch references.
 * @param upper Select the upper null of a double-null equilibrium, or false for the lower null.
 * @param psi_far Mapped physical flux of the block boundary farthest from the separatrix.
 * @param zlo Lower turning height of that far surface [m].
 * @param zup Upper turning height of that far surface [m].
 * @param ray Output ray, valid on success and reusable for every radial row of the block.
 * @return True if the selected null exists and the far core surface can be traced.
 */
bool tok_init_core_ray(
  const struct gkyl_tok_geo *geo, bool upper, double psi_far, double zlo, double zup,
  struct tok_core_ray *ray
);

/**
 * Intersect a flux surface with a prepared straight core ray.
 *
 * @param geo Equilibrium used to prepare the ray.
 * @param ray Core ray with both physical endpoints.
 * @param psi Requested flux between the separatrix and far boundary, inclusive.
 * @param end Output intersection (R,Z) [m], valid on success.
 * @return True if a crossing connected to the X-point can be located.
 */
bool tok_core_ray_endpoint(
  const struct gkyl_tok_geo *geo, const struct tok_core_ray *ray, double psi, double end[2]
);

/**
 * Trace a regular full or split core row, or the complete single-null separatrix.
 *
 * @param geo Equilibrium used to prepare the rays.
 * @param inp Core block type and half-domain selection.
 * @param lower Prepared ray from the lower null.
 * @param upper Prepared ray from the upper null. May be NULL for a full core or a half-domain block.
 * @param psi Requested core flux on the applicable rays.
 * @param zlo Lower turn of the requested row [m].
 * @param zup Upper turn of the requested row [m].
 * @param n Output node count including both endpoints, at least five.
 * @param r Output major radii [m] in the poloidal field direction, valid on success.
 * @param z Output heights [m] in the poloidal field direction, valid on success.
 * @return True if the selected arc was traced between the physical block endpoints.
 */
bool tok_build_core_block_trace(
  const struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp,
  const struct tok_core_ray *lower, const struct tok_core_ray *upper, double psi, double zlo,
  double zup, int n, double *r, double *z
);

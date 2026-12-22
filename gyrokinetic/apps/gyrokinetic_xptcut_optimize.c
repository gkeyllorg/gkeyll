#include <gkyl_gyrokinetic_xptcut_optimize_priv.h>
#include <gkyl_gyrokinetic_multib_priv.h>
#include <gkyl_gyrokinetic_geometry_interface_priv.h>
#include <gkyl_gyrokinetic_geometry_diag_priv.h>
#include <gkyl_efit.h>
#include <float.h>
#include <math.h>

// Initialization-only optimizer. Pair discovery, trial construction, measurement,
// search and application remain separate operations; none runs during time stepping.
// All candidate/status storage is operation-local, and the input is borrowed.

enum xpt_optimize_reject_reason {
  XPT_OPT_ACCEPTED = 0, // No rejection reason has been recorded.
  XPT_OPT_UNSUPPORTED_CONFIGURATION, // Unsupported dimension, order, decomposition or pair layout.
  XPT_OPT_INVALID_TOPOLOGY, // Endpoints do not form a compatible reciprocal X-point cut connection.
  XPT_OPT_INVALID_PARAMETERS, // X-point cut settings disagree or the coefficient/bound is invalid.
  XPT_OPT_TRIAL_MAPPING_FAILED, // Trial construction failed or exceeded the displacement bound.
  XPT_OPT_FIXED_INTERFACE_CHANGED, // Zero-map equivalence or a fixed-boundary/anchor check failed.
  XPT_OPT_RADIAL_ORDERING_FAILED, // X-point cut nodes failed to preserve radial progress.
  XPT_OPT_JACOBIAN_GUARD_FAILED, // Jacobian validity, orientation or baseline-ratio check failed.
  XPT_OPT_TRANSFER_FAILED, // Exchanging interface records between blocks failed.
  XPT_OPT_INCOMPLETE_INTERFACE, // The global interface sample count differs from the expected count.
  XPT_OPT_POINTWISE_CONSTRAINT_FAILED, // A paired sample failed geometry or objective prerequisites.
  XPT_OPT_OBJECTIVE_INVALID // The combined mismatch objective is nonfinite.
};

/**
 * Describe a candidate rejection for diagnostic output.
 *
 * @param reason Candidate rejection reason.
 * @return Static string; the caller must not free it.
 */
static const char *
xpt_optimize_reject_name(enum xpt_optimize_reject_reason reason)
{
  switch (reason) {
    case XPT_OPT_ACCEPTED:
      return "accepted";
    case XPT_OPT_UNSUPPORTED_CONFIGURATION:
      return "unsupported_configuration";
    case XPT_OPT_INVALID_TOPOLOGY:
      return "invalid_topology";
    case XPT_OPT_INVALID_PARAMETERS:
      return "invalid_parameters";
    case XPT_OPT_TRIAL_MAPPING_FAILED:
      return "trial_mapping_failed";
    case XPT_OPT_FIXED_INTERFACE_CHANGED:
      return "fixed_interface_changed";
    case XPT_OPT_RADIAL_ORDERING_FAILED:
      return "radial_ordering_failed";
    case XPT_OPT_JACOBIAN_GUARD_FAILED:
      return "jacobian_guard_failed";
    case XPT_OPT_TRANSFER_FAILED:
      return "transfer_failed";
    case XPT_OPT_INCOMPLETE_INTERFACE:
      return "incomplete_interface";
    case XPT_OPT_POINTWISE_CONSTRAINT_FAILED:
      return "pointwise_constraint_failed";
    case XPT_OPT_OBJECTIVE_INVALID:
      return "objective_invalid";
  }
  return "unknown";
}

struct xpt_optimize_pair {
  int bid[2]; // Global IDs of the paired blocks; an unresolved partner has ID -1.
  int edge[2]; // Computational X-point cut edges (0 lower, 1 upper); -1 if unresolved.
  enum gkyl_oriented_edge connection; // Partner edge and tangential orientation from endpoint 0.
  double bound; // Shared maximum absolute X-point cut displacement, in metres.
  bool valid; // Whether the pair passed topology, configuration and parameter checks.
  enum xpt_optimize_reject_reason reject_reason; // Reason the pair is ineligible for search.
};

struct xpt_optimize_candidate {
  int candidate_index; // Index of this evaluation in the search history.
  int refinement_round; // Zero for a coarse sample; positive for a refinement round.
  double coefficient; // Requested X-point cut-displacement coefficient, in metres.
  double bound; // Maximum permitted absolute displacement, in metres.
  bool valid; // Whether all candidate guards and objective prerequisites passed.
  bool selected; // Recommended by the search; does not imply installation in production.
  bool at_bound; // Whether the coefficient reaches either bound within roundoff tolerance.
  enum xpt_optimize_reject_reason reject_reason; // Candidate acceptance or rejection category.
  int trial_failure_reason; // Trial-failure enum value, reduced by maximum across ranks.
  long sample_count; // Number of paired interface samples counted across all ranks.
  long expected_sample_count; // Number of samples required to cover the complete interface.
  bool zero_map_equivalent; // Zero coefficient reproduces baseline arrays; true for nonzero trials.
  bool
    fixed_interfaces_valid; // Fixed faces and X-point cut anchors retain their baseline R-Z positions.
  bool
    radial_ordering_valid; // Adjacent X-point cut nodes retain radial progress in the baseline direction.
  bool jacobian_valid; // Jacobian/tangent checks and pointwise baseline-ratio limits passed.
  bool pointwise_constraints_valid; // Complete interface exchange with valid paired geometry samples.
  double
    max_realized_displacement; // Largest reported X-point cut displacement across ranks, in metres.
  double min_cell_jacobian_margin; // Minimum |det| divided by the product of R-Z tangent norms.
  double min_jacobian_ratio; // Minimum pointwise trial-to-baseline Jacobian magnitude ratio.
  double max_jacobian_ratio; // Maximum pointwise trial-to-baseline Jacobian magnitude ratio.
  double max_fixed_position_difference; // Largest fixed-face R-Z displacement, in metres.
  double
    max_anchor_position_difference; // Largest radial X-point cut-endpoint R-Z displacement, in metres.
  double epsi_rz; // Mean normalized squared mismatch of radial tangents in the R-Z plane.
  double etheta_direction; // Mean poloidal-tangent direction mismatch, 2(1-cos(angle)).
  double etheta_log_magnitude; // Mean squared log ratio of poloidal-tangent R-Z magnitudes.
  double jacobian_log_magnitude; // Mean squared log ratio of Jacobian magnitudes.
  double objective; // Weighted sum of mismatch terms; DBL_MAX before measurement.
};

enum {
  XPT_OPTIMIZER_MAX_PAIRS = 64 // Capacity of the operation-local X-point cut-pair list.
};

// Verify that the partner's own connection record points back to (bid,
// dir=1, edge) with the same orientation.  gkyl_gk_block_geom_check_consistency
// checks this redundant data for the whole mesh during app preflight. The
// X-point cut optimizer also checks the specific interface it will use.
/**
 * Check that the partner endpoint declares the reciprocal X-point cut connection.
 *
 * @param app Borrowed parent multiblock app.
 * @param bid Global block ID.
 * @param edge Local X-point cut edge index.
 * @param partner_bid Partner global block ID.
 * @param partner_dir Partner face-normal direction.
 * @param partner_oriented_edge Partner topology edge and tangential orientation.
 * @return True when the partner points back with the same orientation.
 */
static bool
xpt_optimize_reciprocal_topology(
  const struct gkyl_gyrokinetic_multib_app *app, int bid, int edge, int partner_bid,
  int partner_dir, enum gkyl_oriented_edge partner_oriented_edge
)
{
  int theta = gkyl_gk_block_geom_ndim(app->gk_block_geom) - 1;
  int partner_edge = gk_geometry_interface_edge_index(partner_oriented_edge);
  if (partner_dir != theta || partner_edge < 0) {
    return false;
  }
  const struct gkyl_target_edge *back =
    &app->block_topo->conn[partner_bid].connections[theta][partner_edge];
  return back->bid == bid && back->dir == theta &&
         gk_geometry_interface_edge_index(back->edge) == edge &&
         gk_geometry_interface_orientation(back->edge) ==
           gk_geometry_interface_orientation(partner_oriented_edge);
}

/**
 * Compare equilibrium declarations used to construct paired physical maps.
 * Diagnostic and device preferences do not change the equilibrium.
 *
 * @param a First equilibrium input.
 * @param b Second equilibrium input.
 * @return Whether both declarations represent the same equilibrium and saddle search.
 */
static bool
xpt_optimize_same_equilibrium(const struct gkyl_efit_inp *a, const struct gkyl_efit_inp *b)
{
  int ac = a->eqdsk_cocos_index ? a->eqdsk_cocos_index : 3;
  int bc = b->eqdsk_cocos_index ? b->eqdsk_cocos_index : 3;
  if (strcmp(a->filepath, b->filepath) || ac != bc || a->rz_poly_order != b->rz_poly_order ||
      a->flux_poly_order != b->flux_poly_order || a->reflect != b->reflect ||
      a->xpt_bound_n != b->xpt_bound_n) {
    return false;
  }
  for (int i = 0; i < a->xpt_bound_n; ++i) {
    if (!a->xpt_bound_R || !a->xpt_bound_Z || !b->xpt_bound_R || !b->xpt_bound_Z ||
        a->xpt_bound_R[i] != b->xpt_bound_R[i] || a->xpt_bound_Z[i] != b->xpt_bound_Z[i]) {
      return false;
    }
  }
  return true;
}

// Build and fully validate the X-point cut pair owned by (bid, edge): every static
// topology/parameter requirement in the mission spec is checked here, with
// pair.reject_reason recording the first failure so it can still be
// reported even when the pair is not eligible for search.  Uses only
// globally replicated block-geometry/topology data (never app->local_blocks
// or any per-rank state), so every rank calls this with the same (bid,
// edge) sequence and reaches the identical conclusion.
/**
 * Validate an X-point cut pair using replicated topology and geometry declarations.
 *
 * @param app Borrowed parent multiblock app.
 * @param bid Global block ID.
 * @param edge Local X-point cut edge index.
 * @return Pair declaration with validity and rejection reason.
 */
static struct xpt_optimize_pair
xpt_optimize_make_pair(const struct gkyl_gyrokinetic_multib_app *app, int bid, int edge)
{
  int theta = gkyl_gk_block_geom_ndim(app->gk_block_geom) - 1;
  struct xpt_optimize_pair pair = {
    .bid = {bid, -1},
    .edge = {edge, -1},
    .connection = GKYL_PHYSICAL,
    .bound = 0.0,
    .valid = false,
    .reject_reason = XPT_OPT_INVALID_TOPOLOGY,
  };
  const struct gkyl_gk_block_geom_info *bgi = gkyl_gk_block_geom_get_block(app->gk_block_geom, bid);
  const struct gkyl_target_edge *target = &app->block_topo->conn[bid].connections[theta][edge];
  if (target->edge == GKYL_PHYSICAL) {
    return pair;
  }

  int partner_bid = target->bid, partner_dir = target->dir;
  int partner_edge = gk_geometry_interface_edge_index(target->edge);
  int orient_sign = gk_geometry_interface_orientation(target->edge);
  int num_blocks = gkyl_gk_block_geom_num_blocks(app->gk_block_geom);
  if (partner_bid == bid || partner_bid < 0 || partner_bid >= num_blocks || partner_edge < 0 ||
      orient_sign == 0) {
    return pair;
  }

  bool same_direction = partner_dir == theta;
  bool complementary_edge = partner_edge == 1 - edge;
  bool reciprocal =
    xpt_optimize_reciprocal_topology(app, bid, edge, partner_bid, partner_dir, target->edge);
  if (!same_direction || !complementary_edge || !reciprocal) {
    return pair;
  }

  pair.bid[1] = partner_bid;
  pair.edge[1] = partner_edge;
  pair.connection = target->edge;

  const struct gkyl_gk_block_geom_info *partner_bgi =
    gkyl_gk_block_geom_get_block(app->gk_block_geom, partner_bid);
  if (!gk_geometry_interface_xptcut_active(
        bgi, gyrokinetic_multib_tok_edge(app, bid, theta, edge)
      ) ||
      !gk_geometry_interface_xptcut_active(
        partner_bgi, gyrokinetic_multib_tok_edge(app, partner_bid, theta, partner_edge)
      )) {
    return pair;
  }
  if (!gk_geometry_interface_xptcut_pair(
        bgi->geometry.tok_grid_info.ftype, partner_bgi->geometry.tok_grid_info.ftype
      )) {
    return pair;
  }

  int cdim = gkyl_gk_block_geom_ndim(app->gk_block_geom);
  bool conforming = true;
  for (int td = 0; td < cdim; ++td) {
    if (td == theta) {
      continue;
    }
    conforming = conforming && bgi->cells[td] == partner_bgi->cells[td];
  }
  // The radial-ordering guard needs complete radial rows. The solver currently
  // supports parallel partitions only; physical X-point cut owners pack/measure it.
  bool supported_decomp = bgi->cuts[0] == 1 && partner_bgi->cuts[0] == 1;
  for (int d = 1; d < theta; ++d) {
    supported_decomp = supported_decomp && bgi->cuts[d] == 1 && partner_bgi->cuts[d] == 1;
  }
  // Gyrokinetic interfaces preserve transverse axis orientation.
  bool compatible_equilibrium =
    xpt_optimize_same_equilibrium(&bgi->geometry.efit_info, &partner_bgi->geometry.efit_info) &&
    bgi->geometry.tok_grid_info.use_cubics == partner_bgi->geometry.tok_grid_info.use_cubics;
  for (int d = 0; d < theta; ++d) {
    conforming = conforming && bgi->lower[d] == partner_bgi->lower[d] &&
                 bgi->upper[d] == partner_bgi->upper[d];
  }
  if ((cdim != 2 && cdim != 3) || !conforming || !supported_decomp || !compatible_equilibrium ||
      orient_sign < 0) {
    pair.reject_reason = XPT_OPT_UNSUPPORTED_CONFIGURATION;
    return pair;
  }

  const struct gkyl_tok_geo_grid_inp *local_inp = &bgi->geometry.tok_grid_info;
  const struct gkyl_tok_geo_grid_inp *partner_inp = &partner_bgi->geometry.tok_grid_info;
  bool both_request_optimize = local_inp->relaxed_xptcut_optimize &&
                               partner_inp->relaxed_xptcut_optimize;
  // half_domain is deliberately not required here: the relaxed_xptcut
  // displacement is wired into both the half-domain and full-domain
  // (extended) construction paths in tok_geo.c (see
  // tok_relax_xptcut_point), so this workflow now applies regardless of
  // which domain-splitting mode a block uses.
  bool both_present = local_inp->straight_xpt_ray && partner_inp->straight_xpt_ray &&
                      local_inp->relaxed_xptcut && partner_inp->relaxed_xptcut;
  if (!both_request_optimize || !both_present) {
    pair.reject_reason = XPT_OPT_UNSUPPORTED_CONFIGURATION;
    return pair;
  }

  double bound_scale = fmax(
    fabs(local_inp->relaxed_xptcut_delta_s_bound), fabs(partner_inp->relaxed_xptcut_delta_s_bound)
  );
  bool bound_matches =
    gkyl_is_dfinite(local_inp->relaxed_xptcut_delta_s_bound) &&
    gkyl_is_dfinite(partner_inp->relaxed_xptcut_delta_s_bound) &&
    local_inp->relaxed_xptcut_delta_s_bound > 0.0 &&
    partner_inp->relaxed_xptcut_delta_s_bound > 0.0 &&
    fabs(local_inp->relaxed_xptcut_delta_s_bound - partner_inp->relaxed_xptcut_delta_s_bound) <=
      64.0 * DBL_EPSILON * bound_scale;
  bool baseline_zero = local_inp->relaxed_xptcut_delta_s_coeff == 0.0 &&
                       partner_inp->relaxed_xptcut_delta_s_coeff == 0.0 &&
                       !local_inp->relaxed_xptcut_sweep && !partner_inp->relaxed_xptcut_sweep;
  if (!bound_matches || !baseline_zero) {
    pair.reject_reason = XPT_OPT_INVALID_PARAMETERS;
    return pair;
  }

  pair.bound = local_inp->relaxed_xptcut_delta_s_bound;
  pair.valid = true;
  pair.reject_reason = XPT_OPT_ACCEPTED;
  return pair;
}

// Discover every X-point cut pair in the (globally replicated) block
// topology, in ascending (bid, edge) order.  Every rank calls this with the
// same gk_block_geom/block_topo regardless of its own local block
// assignment, so every rank produces the identical ordered pair list --
// required because candidate evaluation below is a collective operation
// over app->comm.
/**
 * Collect requested X-point cut pairs in deterministic order without overlapping claimed blocks.
 *
 * @param app Borrowed parent multiblock app.
 * @param pairs Output storage for up to XPT_OPTIMIZER_MAX_PAIRS pairs.
 * @return Number of recorded pairs.
 */
static int
xpt_optimize_discover_pairs(
  const struct gkyl_gyrokinetic_multib_app *app,
  struct xpt_optimize_pair pairs[XPT_OPTIMIZER_MAX_PAIRS]
)
{
  int theta = gkyl_gk_block_geom_ndim(app->gk_block_geom) - 1;
  int num_blocks = gkyl_gk_block_geom_num_blocks(app->gk_block_geom);
  int num_pairs = 0;

  for (int bid = 0; bid < num_blocks; ++bid) {
    const struct gkyl_gk_block_geom_info *bgi =
      gkyl_gk_block_geom_get_block(app->gk_block_geom, bid);
    // Discover both edges before rejecting any overlapping requests.
    for (int xptcut_edge = 0; xptcut_edge < 2; ++xptcut_edge) {
      if (!gk_geometry_interface_xptcut_active(
            bgi, gyrokinetic_multib_tok_edge(app, bid, theta, xptcut_edge)
          )) {
        continue;
      }
      const struct gkyl_target_edge *target =
        &app->block_topo->conn[bid].connections[theta][xptcut_edge];
      if (target->edge == GKYL_PHYSICAL) {
        continue;
      }
      int partner_edge = gk_geometry_interface_edge_index(target->edge);
      if (!gk_geometry_interface_is_owner(
            bid, theta, xptcut_edge, target->bid, target->dir, partner_edge
          )) {
        continue;
      }
      if (target->bid < 0 || target->bid >= num_blocks) {
        gkyl_exit("Invalid target block in X-point cut optimization request.");
      }
      const struct gkyl_gk_block_geom_info *partner =
        gkyl_gk_block_geom_get_block(app->gk_block_geom, target->bid);
      if (!bgi->geometry.tok_grid_info.relaxed_xptcut_optimize &&
          !partner->geometry.tok_grid_info.relaxed_xptcut_optimize) {
        continue;
      }
      if (num_pairs >= XPT_OPTIMIZER_MAX_PAIRS) {
        gkyl_exit("Too many requested X-point cut optimization pairs.");
      }

      struct xpt_optimize_pair pair = xpt_optimize_make_pair(app, bid, xptcut_edge);
      pairs[num_pairs++] = pair;
    }
  }
  // Reject the entire ambiguous request rather than modifying the first pair only.
  for (int p = 0; p < num_pairs; ++p) {
    if (!pairs[p].valid) {
      gkyl_exit(
        "Unsupported X-point cut optimization pair: check topology, equilibrium, decomposition and parameters."
      );
    }
    for (int q = 0; q < p; ++q) {
      for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
          if (pairs[p].bid[i] == pairs[q].bid[j]) {
            gkyl_exit("Overlapping X-point cut optimization pairs are not supported.");
          }
        }
      }
    }
  }
  for (int bid = 0; bid < num_blocks; ++bid) {
    const struct gkyl_gk_block_geom_info *bgi =
      gkyl_gk_block_geom_get_block(app->gk_block_geom, bid);
    if (!bgi->geometry.tok_grid_info.relaxed_xptcut_optimize) {
      continue;
    }
    bool found = false;
    for (int p = 0; p < num_pairs; ++p) {
      found = found || pairs[p].bid[0] == bid || pairs[p].bid[1] == bid;
    }
    if (!found) {
      gkyl_exit("Requested X-point cut optimization has no compatible connected pair.");
    }
  }
  return num_pairs;
}

/**
 * Initialize the status owned by a disposable geometry trial.
 *
 * @return Initial status with all mapping checks tentatively valid.
 */
static struct gkyl_tok_geo_xptcut_trial_status
xpt_optimize_trial_status_init(void)
{
  return (struct gkyl_tok_geo_xptcut_trial_status){
    .contour_valid = true,
    .branch_valid = true,
    .trace_ordering_valid = true,
    .finite_map_valid = true,
    .cell_jacobian_valid = true,
    .jacobian_valid = true,
    .jacobian_sign = 0,
    .first_failure_reason = GKYL_XPTCUT_TRIAL_OK,
    .max_realized_displacement = 0.0,
    .min_cell_jacobian_margin = DBL_MAX,
  };
}

/**
 * Find a global block ID among this rank's local apps.
 *
 * @param app Borrowed parent multiblock app.
 * @param bid Global block ID.
 * @return Rank-local index, or -1 when this rank does not own the block.
 */
static int
xpt_optimize_local_block_index(const gkyl_gyrokinetic_multib_app *app, int bid)
{
  for (int b = 0; b < app->num_local_blocks; ++b) {
    if (app->local_blocks[b] == bid) {
      return b;
    }
  }
  return -1;
}

/**
 * Compare the existing zero-displacement array representation byte for byte.
 *
 * @param left Left host array.
 * @param right Right host array.
 * @return True when shapes and every stored byte agree.
 */
static bool
xpt_optimize_array_equal(const struct gkyl_array *left, const struct gkyl_array *right)
{
  if (left->size != right->size || left->ncomp != right->ncomp) {
    return false;
  }
  for (long i = 0; i < left->size; ++i) {
    const double *lv = gkyl_array_cfetch(left, i);
    const double *rv = gkyl_array_cfetch(right, i);
    if (memcmp(lv, rv, left->ncomp * sizeof(double)) != 0) {
      return false;
    }
  }
  return true;
}

/**
 * Compare R-Z positions at the existing roundoff tolerance.
 *
 * @param baseline Baseline R-Z position.
 * @param trial Trial R-Z position.
 * @param max_difference Updated maximum R-Z distance in metres.
 * @return True when the R-Z distance is finite and within tolerance.
 */
static bool
xpt_optimize_same_position(const double *baseline, const double *trial, double *max_difference)
{
  double difference = hypot(trial[0] - baseline[0], trial[1] - baseline[1]);
  double scale = fmax(1.0, fmax(hypot(baseline[0], baseline[1]), hypot(trial[0], trial[1])));
  *max_difference = fmax(*max_difference, difference);
  return gkyl_is_dfinite(difference) && difference <= 64.0 * DBL_EPSILON * scale;
}

/**
 * Check every component against the existing interface finite-value bound.
 *
 * @param array Host array to inspect.
 * @return True when every stored value passes the existing finite-value bound.
 */
static bool
xpt_optimize_array_finite(const struct gkyl_array *array)
{
  for (long i = 0; i < array->size; ++i) {
    const double *values = gkyl_array_cfetch(array, i);
    for (int c = 0; c < array->ncomp; ++c) {
      if (!gk_geometry_interface_value_is_set(values[c])) {
        return false;
      }
    }
  }
  return true;
}

// Reject a candidate whose Jacobian magnitude drifts by more than this
// factor, at any single node, relative to the corresponding baseline node.
// This is a pointwise ratio, not a comparison of global minima: a small
// bound displacement should only ever perturb the local Jacobian modestly,
// so a factor of 10 in either direction is already generous headroom while
// still catching an incipient local fold long before jacobian_valid would
// otherwise be tripped by a sign change or nonfinite value.
static const double XPT_OPTIMIZER_MIN_JACOBIAN_RATIO = 0.1;
static const double XPT_OPTIMIZER_MAX_JACOBIAN_RATIO = 10.0;

struct xpt_optimize_local_guard {
  bool zero_map_equivalent; // Zero coefficient matches baseline arrays; true for nonzero trials.
  bool
    fixed_interfaces_valid; // Locally checked fixed-face and X-point cut-anchor positions are unchanged.
  bool radial_ordering_valid; // Locally checked X-point cut nodes preserve radial progress.
  bool jacobian_valid; // Local Jacobian/tangent values and baseline ratios pass all guards.
  int baseline_jacobian_sign; // Sign of the first baseline surface Jacobian checked; initially zero.
  int trial_jacobian_sign; // Sign of the first trial surface Jacobian checked; initially zero.
  double baseline_min_jacobian; // Minimum baseline Jacobian magnitude over checked local nodes.
  double trial_min_jacobian; // Minimum trial Jacobian magnitude over checked local nodes.
  double min_jacobian_ratio; // Minimum local pointwise trial-to-baseline Jacobian ratio.
  double max_jacobian_ratio; // Maximum local pointwise trial-to-baseline Jacobian ratio.
  double max_fixed_position_difference; // Largest local fixed-face R-Z displacement, in metres.
  double
    max_anchor_position_difference; // Largest local X-point cut-anchor R-Z displacement, in metres.
};

/**
 * Evaluate one component of the p1 corner map at a reference-cell position.
 *
 * @param app Borrowed single-block app with host geometry.
 * @param cell_idx Configuration-cell index.
 * @param eta Reference-cell coordinates.
 * @param component Physical position component.
 * @return Interpolated position component.
 */
static double
xpt_optimize_eval_corner_component(
  const struct gkyl_gyrokinetic_app *app, const int *cell_idx, const double *eta, int component
)
{
  long loc = gkyl_range_idx(&app->local_ext, cell_idx);
  const double *coeff = gkyl_array_cfetch(app->gk_geom->geo_corn.mc2p, loc);
  return app->basis.eval_expand(eta, &coeff[component * app->basis.num_basis]);
}

/**
 * Measure local zero-map, fixed-boundary, radial-order and Jacobian guards.
 *
 * @param baseline Borrowed baseline single-block app.
 * @param trial Borrowed disposable single-block app.
 * @param xptcut_edge Movable theta edge, zero or one.
 * @param coefficient Requested X-point cut-displacement coefficient in metres.
 * @return Local validity flags and extrema, before collective agreement.
 */
static struct xpt_optimize_local_guard
xpt_optimize_check_local_block(
  const struct gkyl_gyrokinetic_app *baseline, const struct gkyl_gyrokinetic_app *trial,
  int xptcut_edge, double coefficient
)
{
  int theta = baseline->cdim - 1;
  struct xpt_optimize_local_guard guard = {
    .zero_map_equivalent = true,
    .fixed_interfaces_valid = true,
    .radial_ordering_valid = true,
    .jacobian_valid = true,
    .baseline_min_jacobian = DBL_MAX,
    .trial_min_jacobian = DBL_MAX,
    .min_jacobian_ratio = DBL_MAX,
    .max_jacobian_ratio = 0.0,
  };
  if (coefficient == 0.0) {
    guard.zero_map_equivalent =
      xpt_optimize_array_equal(baseline->gk_geom->geo_corn.mc2p, trial->gk_geom->geo_corn.mc2p) &&
      xpt_optimize_array_equal(baseline->gk_geom->geo_int.mc2p, trial->gk_geom->geo_int.mc2p);
    for (int d = 0; d < baseline->cdim; ++d) {
      guard.zero_map_equivalent =
        guard.zero_map_equivalent &&
        xpt_optimize_array_equal(
          baseline->gk_geom->geo_surf[d].mc2p_nodal_fd, trial->gk_geom->geo_surf[d].mc2p_nodal_fd
        );
    }
  }

  // Every radial face and the theta edge opposite the X-point cut are
  // fixed.  Compare central physical R-Z positions at all their surface
  // quadrature nodes.
  for (int d = 0; d < baseline->cdim; ++d) {
    const struct gkyl_range *range = &baseline->gk_geom->nrange_surf[d];
    for (int edge = 0; edge < 2; ++edge) {
      if ((d != 0 && d != theta) || (d == theta && edge == xptcut_edge)) {
        continue;
      }
      bool physical_edge = edge == 0 ? baseline->local.lower[d] == baseline->global.lower[d] :
                                       baseline->local.upper[d] == baseline->global.upper[d];
      if (!physical_edge) {
        continue;
      }
      int edge_idx = edge == 0 ? range->lower[d] : range->upper[d];
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, range);
      while (gkyl_range_iter_next(&iter)) {
        if (iter.idx[d] != edge_idx) {
          continue;
        }
        long loc = gkyl_range_idx(range, iter.idx);
        const double *base_position =
          gkyl_array_cfetch(baseline->gk_geom->geo_surf[d].mc2p_nodal_fd, loc);
        const double *trial_position =
          gkyl_array_cfetch(trial->gk_geom->geo_surf[d].mc2p_nodal_fd, loc);
        guard.fixed_interfaces_valid =
          guard.fixed_interfaces_valid &&
          xpt_optimize_same_position(
            base_position, trial_position, &guard.max_fixed_position_difference
          );
      }
    }
  }

  // The two radial endpoints of the X-point cut are cell vertices, not surface
  // quadrature nodes.  Evaluate the p1 corner expansion there explicitly.
  struct gkyl_range_iter cell_iter;
  gkyl_range_iter_init(&cell_iter, &baseline->local);
  while (gkyl_range_iter_next(&cell_iter)) {
    bool on_theta_cell = xptcut_edge == 0 ? cell_iter.idx[theta] == baseline->global.lower[theta] :
                                            cell_iter.idx[theta] == baseline->global.upper[theta];
    if (!on_theta_cell) {
      continue;
    }
    for (int radial_edge = 0; radial_edge < 2; ++radial_edge) {
      bool on_radial_cell = radial_edge == 0 ? cell_iter.idx[0] == baseline->global.lower[0] :
                                               cell_iter.idx[0] == baseline->global.upper[0];
      if (!on_radial_cell) {
        continue;
      }
      double eta[GKYL_MAX_CDIM] = {0.0};
      eta[0] = radial_edge == 0 ? -1.0 : 1.0;
      eta[theta] = xptcut_edge == 0 ? -1.0 : 1.0;
      // In 3x the fixed radial endpoint is a line: check both binormal vertices.
      for (int node = 0; node < (baseline->cdim == 3 ? 2 : 1); ++node) {
        if (baseline->cdim == 3) {
          eta[1] = node == 0 ? -1.0 : 1.0;
        }
        double base_position[2], trial_position[2];
        for (int c = 0; c < 2; ++c) {
          base_position[c] = xpt_optimize_eval_corner_component(baseline, cell_iter.idx, eta, c);
          trial_position[c] = xpt_optimize_eval_corner_component(trial, cell_iter.idx, eta, c);
        }
        guard.fixed_interfaces_valid =
          guard.fixed_interfaces_valid &&
          xpt_optimize_same_position(
            base_position, trial_position, &guard.max_anchor_position_difference
          );
      }
    }
  }

  // Strict radial progress on the X-point cut, measured against the established
  // straight-map direction at every adjacent p1 surface node.
  const struct gkyl_range *xptcut_range = &baseline->gk_geom->nrange_surf[theta];
  int theta_idx = xptcut_edge == 0 ? xptcut_range->lower[theta] : xptcut_range->upper[theta];
  bool owns_xptcut = xptcut_edge == 0 ?
                       baseline->local.lower[theta] == baseline->global.lower[theta] :
                       baseline->local.upper[theta] == baseline->global.upper[theta];
  struct gkyl_range_iter node_iter;
  gkyl_range_iter_init(&node_iter, xptcut_range);
  while (owns_xptcut && gkyl_range_iter_next(&node_iter)) {
    if (node_iter.idx[theta] != theta_idx || node_iter.idx[0] == xptcut_range->upper[0]) {
      continue;
    }
    int idx0[GKYL_MAX_CDIM], idx1[GKYL_MAX_CDIM];
    for (int d = 0; d < baseline->cdim; ++d) {
      idx0[d] = idx1[d] = node_iter.idx[d];
    }
    idx1[0] += 1;
    const double *b0 = gkyl_array_cfetch(
      baseline->gk_geom->geo_surf[theta].mc2p_nodal_fd, gkyl_range_idx(xptcut_range, idx0)
    );
    const double *b1 = gkyl_array_cfetch(
      baseline->gk_geom->geo_surf[theta].mc2p_nodal_fd, gkyl_range_idx(xptcut_range, idx1)
    );
    const double *t0 = gkyl_array_cfetch(
      trial->gk_geom->geo_surf[theta].mc2p_nodal_fd, gkyl_range_idx(xptcut_range, idx0)
    );
    const double *t1 = gkyl_array_cfetch(
      trial->gk_geom->geo_surf[theta].mc2p_nodal_fd, gkyl_range_idx(xptcut_range, idx1)
    );
    double bdr = b1[0] - b0[0], bdz = b1[1] - b0[1];
    double tdr = t1[0] - t0[0], tdz = t1[1] - t0[1];
    double base_distance = hypot(bdr, bdz);
    double trial_distance = hypot(tdr, tdz);
    double dot = bdr * tdr + bdz * tdz;
    double position_scale = fmax(1.0, fmax(hypot(t0[0], t0[1]), hypot(t1[0], t1[1])));
    bool ordered = gkyl_is_dfinite(base_distance) && gkyl_is_dfinite(trial_distance) &&
                   trial_distance > 256.0 * DBL_EPSILON * position_scale &&
                   dot > 256.0 * DBL_EPSILON * base_distance * trial_distance;
    guard.radial_ordering_valid = guard.radial_ordering_valid && ordered;
  }

  // Compare every node against its own baseline counterpart (a pointwise
  // ratio), rather than comparing the global minima of the two maps: a
  // single node collapsing locally would not necessarily move the global
  // minimum, especially when the baseline map already has small Jacobian
  // elsewhere (e.g. near a compressed far surface).
  const struct gkyl_array *base_j = baseline->gk_geom->geo_int.jacobgeo_nodal;
  const struct gkyl_array *trial_j = trial->gk_geom->geo_int.jacobgeo_nodal;
  if (base_j->size != trial_j->size) {
    guard.jacobian_valid = false;
  } else {
    for (long i = 0; i < base_j->size; ++i) {
      const double *base_values = gkyl_array_cfetch(base_j, i);
      const double *trial_values = gkyl_array_cfetch(trial_j, i);
      double bj = base_values[0];
      double tj = trial_values[0];
      bool node_valid = gkyl_is_dfinite(bj) && bj > 0.0 && gkyl_is_dfinite(tj) && tj > 0.0;
      guard.jacobian_valid = guard.jacobian_valid && node_valid;
      guard.baseline_min_jacobian = fmin(guard.baseline_min_jacobian, bj);
      guard.trial_min_jacobian = fmin(guard.trial_min_jacobian, tj);
      if (node_valid) {
        double ratio = tj / bj;
        guard.min_jacobian_ratio = fmin(guard.min_jacobian_ratio, ratio);
        guard.max_jacobian_ratio = fmax(guard.max_jacobian_ratio, ratio);
      }
    }
  }
  for (int d = 0; d < baseline->cdim; ++d) {
    const struct gkyl_array *base_signed = baseline->gk_geom->geo_surf[d].jacobgeo_signed_nodal;
    const struct gkyl_array *trial_signed = trial->gk_geom->geo_surf[d].jacobgeo_signed_nodal;
    if (base_signed->size != trial_signed->size) {
      guard.jacobian_valid = false;
      continue;
    }
    for (long i = 0; i < base_signed->size; ++i) {
      const double *base_values = gkyl_array_cfetch(base_signed, i);
      const double *trial_values = gkyl_array_cfetch(trial_signed, i);
      double bj = base_values[0];
      double tj = trial_values[0];
      int bsign = bj < 0.0 ? -1 : 1;
      int tsign = tj < 0.0 ? -1 : 1;
      if (guard.baseline_jacobian_sign == 0) {
        guard.baseline_jacobian_sign = bsign;
      }
      if (guard.trial_jacobian_sign == 0) {
        guard.trial_jacobian_sign = tsign;
      }
      bool node_valid = gkyl_is_dfinite(bj) && bj > 0.0 && gkyl_is_dfinite(tj) && tj > 0.0 &&
                        bsign == guard.baseline_jacobian_sign && tsign == guard.trial_jacobian_sign;
      guard.jacobian_valid = guard.jacobian_valid && node_valid;
      guard.baseline_min_jacobian = fmin(guard.baseline_min_jacobian, fabs(bj));
      guard.trial_min_jacobian = fmin(guard.trial_min_jacobian, fabs(tj));
      if (node_valid) {
        // Same-signed ratio: fabs(J_trial)/fabs(J_baseline) at this node.
        double ratio = tj / bj;
        guard.min_jacobian_ratio = fmin(guard.min_jacobian_ratio, ratio);
        guard.max_jacobian_ratio = fmax(guard.max_jacobian_ratio, ratio);
      }
    }
    guard.jacobian_valid = guard.jacobian_valid &&
                           xpt_optimize_array_finite(trial->gk_geom->geo_surf[d].dxdz_nodal);
  }
  guard.jacobian_valid = guard.jacobian_valid && guard.baseline_jacobian_sign != 0 &&
                         guard.trial_jacobian_sign == guard.baseline_jacobian_sign &&
                         gkyl_is_dfinite(guard.min_jacobian_ratio) &&
                         gkyl_is_dfinite(guard.max_jacobian_ratio) &&
                         guard.min_jacobian_ratio >= XPT_OPTIMIZER_MIN_JACOBIAN_RATIO &&
                         guard.max_jacobian_ratio <= XPT_OPTIMIZER_MAX_JACOBIAN_RATIO &&
                         xpt_optimize_array_finite(trial->gk_geom->geo_int.dxdz_nodal);
  return guard;
}

/**
 * Exchange paired face samples and reduce the in-memory objective and constraints.
 *
 * @param app Borrowed parent multiblock app.
 * @param trial_apps Borrowed rank-local apps, including disposable replacements.
 * @param pair Borrowed X-point cut pair.
 * @param efit Borrowed rank-local equilibrium pointers.
 * @param candidate Candidate measurements updated by this operation.
 * @param side Operation-owned reusable exchange buffers, allocated lazily.
 */
static void
xpt_optimize_measure_pair(
  gkyl_gyrokinetic_multib_app *app, struct gkyl_gyrokinetic_app **trial_apps,
  const struct xpt_optimize_pair *pair, struct gkyl_efit **efit,
  struct xpt_optimize_candidate *candidate, struct gkyl_array **side
)
{
  enum { NUM_QUAD = 2 };
  int cdim = gkyl_gk_block_geom_ndim(app->gk_block_geom), theta = cdim - 1;
  int nodes_per_face = 1 << theta;
  int packed_ncomp = 2 * nodes_per_face * POINTWISE_NUM_FIELDS;
  for (int b = 0; b < app->num_local_blocks; ++b) {
    struct gkyl_gyrokinetic_app *sbapp = trial_apps[b];
    if (!side[b]) {
      side[b] = mkarr(false, packed_ncomp, sbapp->local_ext.volume);
    }
    assert(side[b]->ncomp == packed_ncomp && side[b]->size == sbapp->local_ext.volume);
    gkyl_array_clear(side[b], 0.0);
    int bid = app->local_blocks[b];
    if ((bid != pair->bid[0] && bid != pair->bid[1]) || !efit[b]) {
      continue;
    }
    const struct gkyl_gk_block_geom_info *bgi =
      gkyl_gk_block_geom_get_block(app->gk_block_geom, bid);
    const struct gk_geom_surf *surf = &sbapp->gk_geom->geo_surf[theta];
    for (int edge = 0; edge < 2; ++edge) {
      bool on_block_edge = edge == 0 ? sbapp->local.lower[theta] == sbapp->global.lower[theta] :
                                       sbapp->local.upper[theta] == sbapp->global.upper[theta];
      if (!on_block_edge) {
        continue;
      }
      const struct gkyl_range *skin = edge == 0 ? &sbapp->local_lower_skin[theta] :
                                                  &sbapp->local_upper_skin[theta];
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, skin);
      while (gkyl_range_iter_next(&iter)) {
        long cell_loc = gkyl_range_idx(&sbapp->local_ext, iter.idx);
        double *packed = gkyl_array_fetch(side[b], cell_loc);
        for (int n = 0; n < nodes_per_face; ++n) {
          int surf_idx[GKYL_MAX_CDIM];
          for (int d = 0; d < theta; ++d) {
            surf_idx[d] = sbapp->gk_geom->nrange_surf[theta].lower[d] +
                          (iter.idx[d] - sbapp->local.lower[d]) * NUM_QUAD + ((n >> d) & 1);
          }
          surf_idx[theta] = edge == 0 ? sbapp->gk_geom->nrange_surf[theta].lower[theta] :
                                        sbapp->gk_geom->nrange_surf[theta].upper[theta];
          gk_geometry_interface_fill_record(
            sbapp, efit[b], bgi->geometry.tok_grid_info.use_cubics, theta, surf_idx,
            surf->mc2p_nodal_fd, surf->dxdz_nodal, surf->jacobgeo_signed_nodal,
            surf->jacobgeo_nodal, &packed[(edge * nodes_per_face + n) * POINTWISE_NUM_FIELDS]
          );
        }
      }
    }
  }

  int transfer_status = gkyl_multib_comm_conn_array_transfer(
    app->comm, app->num_local_blocks, app->local_blocks, app->mbcc_sync_conf->send,
    app->mbcc_sync_conf->recv, side, side
  );
  int64_t transfer_failed_local = transfer_status != 0;
  int64_t transfer_failed = 0;
  gkyl_comm_allreduce_host(
    app->comm, GKYL_INT_64, GKYL_MAX, 1, &transfer_failed_local, &transfer_failed
  );

  double local_sum[4] = {0.0}, global_sum[4] = {0.0};
  int64_t local_count = 0, global_count = 0;
  int64_t local_invalid = 0, global_invalid = 0;
  int owner_local = xpt_optimize_local_block_index(app, pair->bid[0]);
  if (owner_local >= 0) {
    struct gkyl_gyrokinetic_app *sbapp = trial_apps[owner_local];
    int edge = pair->edge[0], partner_edge = pair->edge[1];
    const struct gkyl_range *ghost = edge == 0 ? &sbapp->local_lower_ghost[theta] :
                                                 &sbapp->local_upper_ghost[theta];
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, ghost);
    bool owns_xptcut = edge == 0 ? sbapp->local.lower[theta] == sbapp->global.lower[theta] :
                                   sbapp->local.upper[theta] == sbapp->global.upper[theta];
    while (owns_xptcut && gkyl_range_iter_next(&iter)) {
      int skin_idx[GKYL_MAX_CDIM];
      for (int d = 0; d < cdim; ++d) {
        skin_idx[d] = iter.idx[d];
      }
      skin_idx[theta] += edge == 0 ? 1 : -1;
      const double *local_packed =
        gkyl_array_cfetch(side[owner_local], gkyl_range_idx(&sbapp->local_ext, skin_idx));
      // Discovery admits only positive parallel connections, so partner cells,
      // quadrature nodes and tangent orientations already use the same ordering.
      const double *partner_packed =
        gkyl_array_cfetch(side[owner_local], gkyl_range_idx(&sbapp->local_ext, iter.idx));
      for (int n = 0; n < nodes_per_face; ++n) {
        const double *local_record =
          &local_packed[(edge * nodes_per_face + n) * POINTWISE_NUM_FIELDS];
        const double *partner_record =
          &partner_packed[(partner_edge * nodes_per_face + n) * POINTWISE_NUM_FIELDS];
        struct gk_geometry_interface_mismatch mismatch =
          gk_geometry_interface_measure(local_record, partner_record);
        local_count += 1;
        bool valid = mismatch.objective_sample_valid && mismatch.geometry_constraints_valid;
        local_invalid = local_invalid || !valid;
        if (mismatch.objective_sample_valid) {
          local_sum[0] += mismatch.epsi_rz;
          local_sum[1] += mismatch.etheta_direction;
          local_sum[2] += mismatch.etheta_magnitude;
          local_sum[3] += mismatch.jacobian_magnitude;
        }
      }
    }
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 4, local_sum, global_sum);
  gkyl_comm_allreduce_host(app->comm, GKYL_INT_64, GKYL_SUM, 1, &local_count, &global_count);
  gkyl_comm_allreduce_host(app->comm, GKYL_INT_64, GKYL_MAX, 1, &local_invalid, &global_invalid);
  const struct gkyl_gk_block_geom_info *owner_bgi =
    gkyl_gk_block_geom_get_block(app->gk_block_geom, pair->bid[0]);
  candidate->expected_sample_count = nodes_per_face;
  for (int d = 0; d < theta; ++d) {
    candidate->expected_sample_count *= owner_bgi->cells[d];
  }
  candidate->sample_count = global_count;
  candidate->pointwise_constraints_valid = !transfer_failed && !global_invalid &&
                                           global_count == candidate->expected_sample_count;
  if (global_count > 0) {
    candidate->epsi_rz = global_sum[0] / global_count;
    candidate->etheta_direction = global_sum[1] / global_count;
    candidate->etheta_log_magnitude = global_sum[2] / global_count;
    candidate->jacobian_log_magnitude = global_sum[3] / global_count;
    candidate->objective =
      candidate->epsi_rz + candidate->etheta_direction +
      0.5 * (candidate->etheta_log_magnitude + candidate->jacobian_log_magnitude);
  }
  if (transfer_failed) {
    candidate->reject_reason = XPT_OPT_TRANSFER_FAILED;
  } else if (global_count != candidate->expected_sample_count) {
    candidate->reject_reason = XPT_OPT_INCOMPLETE_INTERFACE;
  } else if (global_invalid) {
    candidate->reject_reason = XPT_OPT_POINTWISE_CONSTRAINT_FAILED;
  } else if (!gkyl_is_dfinite(candidate->objective)) {
    candidate->reject_reason = XPT_OPT_OBJECTIVE_INVALID;
  }
}

/**
 * Check the mapping and metric status returned by a disposable trial.
 *
 * @param status Borrowed mapping and metric trial status.
 * @return True when mapping/metric checks and displacement measurements are valid.
 */
static bool
xpt_optimize_status_valid(const struct gkyl_tok_geo_xptcut_trial_status *status)
{
  return status->first_failure_reason == GKYL_XPTCUT_TRIAL_OK && status->contour_valid &&
         status->branch_valid && status->trace_ordering_valid && status->finite_map_valid &&
         status->cell_jacobian_valid && status->jacobian_valid && status->jacobian_sign != 0 &&
         gkyl_is_dfinite(status->min_cell_jacobian_margin) &&
         status->min_cell_jacobian_margin > 256.0 * DBL_EPSILON &&
         gkyl_is_dfinite(status->max_realized_displacement);
}

/**
 * Prepare a borrowed-status input for one disposable X-point cut candidate.
 *
 * @param base Baseline block declaration, left unchanged.
 * @param coefficient Requested displacement coefficient [m].
 * @param bound Maximum displacement magnitude [m].
 * @param status Caller-owned status, alive until construction and checks finish.
 * @return Independent block input with trial flags enabled and file output disabled.
 */
static struct gkyl_gk_block_geom_info
xpt_optimize_trial_input(
  const struct gkyl_gk_block_geom_info *base, double coefficient, double bound,
  struct gkyl_tok_geo_xptcut_trial_status *status
)
{
  struct gkyl_gk_block_geom_info input = *base;
  struct gkyl_tok_geo_grid_inp *grid = &input.geometry.tok_grid_info;
  grid->relaxed_xptcut = true;
  grid->relaxed_xptcut_sweep = true;
  grid->relaxed_xptcut_delta_s_coeff = coefficient;
  grid->relaxed_xptcut_delta_s_bound = bound;
  grid->relaxed_xptcut_optimize = false;
  grid->relaxed_xptcut_optimizer_trial = true;
  grid->relaxed_xptcut_trial_status = status;
  input.geometry.write_diagnostics = false;
  return input;
}

/**
 * Construct, validate and release disposable apps for one X-point cut coefficient.
 *
 * @param mbinp Borrowed multiblock input.
 * @param app Borrowed parent multiblock app.
 * @param pair Borrowed X-point cut pair.
 * @param coefficient Requested X-point cut-displacement coefficient in metres.
 * @param candidate_index Index of this candidate in the search history.
 * @param refinement_round Zero for coarse samples or a positive refinement round.
 * @param efit Borrowed rank-local equilibrium pointers.
 * @param prepared Optional output retaining valid prepared apps; NULL releases every trial.
 * @param side Borrowed operation-owned exchange buffers.
 * @return Candidate result; failed construction is represented by rejection flags.
 */
static struct xpt_optimize_candidate
xpt_optimize_evaluate_candidate(
  const struct gkyl_gyrokinetic_multib *mbinp, gkyl_gyrokinetic_multib_app *app,
  const struct xpt_optimize_pair *pair, double coefficient, int candidate_index,
  int refinement_round, struct gkyl_efit **efit, struct gkyl_gyrokinetic_app ***prepared,
  struct gkyl_array **side
)
{
  struct xpt_optimize_candidate result = {
    .candidate_index = candidate_index,
    .refinement_round = refinement_round,
    .coefficient = coefficient,
    .bound = pair->bound,
    .zero_map_equivalent = true,
    .fixed_interfaces_valid = true,
    .radial_ordering_valid = true,
    .jacobian_valid = true,
    .pointwise_constraints_valid = false,
    .min_cell_jacobian_margin = DBL_MAX,
    .min_jacobian_ratio = DBL_MAX,
    .max_jacobian_ratio = 0.0,
    .objective = DBL_MAX,
    .reject_reason = XPT_OPT_ACCEPTED,
  };
  result.at_bound = fabs(fabs(coefficient) - pair->bound) <=
                    64.0 * DBL_EPSILON * fmax(1.0, pair->bound);
  if (!gkyl_is_dfinite(coefficient) ||
      fabs(coefficient) > pair->bound + 64.0 * DBL_EPSILON * fmax(1.0, pair->bound)) {
    result.reject_reason = XPT_OPT_INVALID_PARAMETERS;
    return result;
  }

  if (gkyl_gk_block_geom_is_verbose(app->gk_block_geom)) {
    fprintf(stdout, "TOK_GEO_OPTIMIZER_SCOPE kind=candidate event=begin\n");
    fflush(stdout);
  }
  struct gkyl_gyrokinetic_app **trial_apps =
    gkyl_malloc(sizeof(*trial_apps) * app->num_local_blocks);
  bool *owned = gkyl_calloc(app->num_local_blocks, sizeof(bool));
  struct gkyl_tok_geo_xptcut_trial_status status[2] = {
    xpt_optimize_trial_status_init(), xpt_optimize_trial_status_init()
  };
  int64_t local_mapping_failed = 0, local_zero_failed = 0;
  int64_t local_fixed_failed = 0, local_ordering_failed = 0;
  int64_t local_jacobian_failed = 0, local_failure_reason = 0;
  double local_max_displacement = 0.0;
  double local_min_margin = DBL_MAX;
  double local_min_jacobian_ratio = DBL_MAX, local_max_jacobian_ratio = 0.0;
  double local_max_fixed_position_difference = 0.0;
  double local_max_anchor_position_difference = 0.0;

  for (int b = 0; b < app->num_local_blocks; ++b) {
    int bid = app->local_blocks[b];
    int pair_side = bid == pair->bid[0] ? 0 : bid == pair->bid[1] ? 1 : -1;
    if (pair_side < 0) {
      trial_apps[b] = app->singleb_apps[b];
      continue;
    }
    const struct gkyl_gk_block_geom_info *base_bgi =
      gkyl_gk_block_geom_get_block(app->gk_block_geom, bid);
    struct gkyl_gk_block_geom_info trial_bgi =
      xpt_optimize_trial_input(base_bgi, coefficient, pair->bound, &status[pair_side]);
    // Retain final diagnostic arrays without publishing files or callbacks.
    if (prepared) {
      trial_bgi.geometry.write_diagnostics = base_bgi->geometry.write_diagnostics;
    }
    trial_apps[b] = gyrokinetic_multib_app_new_geom_host(mbinp, bid, app, &trial_bgi);
    owned[b] = true;

    bool status_valid = trial_apps[b] && xpt_optimize_status_valid(&status[pair_side]);
    local_mapping_failed = local_mapping_failed || !status_valid;
    local_failure_reason = GKYL_MAX2(local_failure_reason, status[pair_side].first_failure_reason);
    local_max_displacement =
      fmax(local_max_displacement, status[pair_side].max_realized_displacement);
    local_min_margin = fmin(local_min_margin, status[pair_side].min_cell_jacobian_margin);

    // Never inspect the geometry of a rejected or incomplete disposable construction.
    if (!status_valid) {
      continue;
    }
    struct xpt_optimize_local_guard guard = xpt_optimize_check_local_block(
      app->singleb_apps[b], trial_apps[b], pair->edge[pair_side], coefficient
    );
    local_zero_failed = local_zero_failed || !guard.zero_map_equivalent;
    local_fixed_failed = local_fixed_failed || !guard.fixed_interfaces_valid;
    local_ordering_failed = local_ordering_failed || !guard.radial_ordering_valid;
    local_jacobian_failed =
      local_jacobian_failed || !guard.jacobian_valid ||
      (status_valid && status[pair_side].jacobian_sign != guard.baseline_jacobian_sign);
    local_min_jacobian_ratio = fmin(local_min_jacobian_ratio, guard.min_jacobian_ratio);
    local_max_jacobian_ratio = fmax(local_max_jacobian_ratio, guard.max_jacobian_ratio);
    local_max_fixed_position_difference =
      fmax(local_max_fixed_position_difference, guard.max_fixed_position_difference);
    local_max_anchor_position_difference =
      fmax(local_max_anchor_position_difference, guard.max_anchor_position_difference);
  }

  int64_t local_flags[5] = {
    local_mapping_failed, local_zero_failed, local_fixed_failed, local_ordering_failed,
    local_jacobian_failed
  };
  int64_t global_flags[5] = {0};
  int64_t global_failure_reason = 0;
  gkyl_comm_allreduce_host(app->comm, GKYL_INT_64, GKYL_MAX, 5, local_flags, global_flags);
  gkyl_comm_allreduce_host(
    app->comm, GKYL_INT_64, GKYL_MAX, 1, &local_failure_reason, &global_failure_reason
  );
  gkyl_comm_allreduce_host(
    app->comm, GKYL_DOUBLE, GKYL_MAX, 1, &local_max_displacement, &result.max_realized_displacement
  );
  gkyl_comm_allreduce_host(
    app->comm, GKYL_DOUBLE, GKYL_MIN, 1, &local_min_margin, &result.min_cell_jacobian_margin
  );
  gkyl_comm_allreduce_host(
    app->comm, GKYL_DOUBLE, GKYL_MIN, 1, &local_min_jacobian_ratio, &result.min_jacobian_ratio
  );
  gkyl_comm_allreduce_host(
    app->comm, GKYL_DOUBLE, GKYL_MAX, 1, &local_max_jacobian_ratio, &result.max_jacobian_ratio
  );
  gkyl_comm_allreduce_host(
    app->comm, GKYL_DOUBLE, GKYL_MAX, 1, &local_max_fixed_position_difference,
    &result.max_fixed_position_difference
  );
  gkyl_comm_allreduce_host(
    app->comm, GKYL_DOUBLE, GKYL_MAX, 1, &local_max_anchor_position_difference,
    &result.max_anchor_position_difference
  );
  result.trial_failure_reason = global_failure_reason;
  result.zero_map_equivalent = !global_flags[1];
  result.fixed_interfaces_valid = !global_flags[2];
  result.radial_ordering_valid = !global_flags[3];
  result.jacobian_valid = !global_flags[4];
  double displacement_tolerance = 64.0 * DBL_EPSILON * fmax(1.0, pair->bound);
  if (result.max_realized_displacement > pair->bound + displacement_tolerance) {
    global_flags[0] = 1;
  }

  if (global_flags[0]) {
    result.reject_reason = XPT_OPT_TRIAL_MAPPING_FAILED;
  } else if (global_flags[1] || global_flags[2]) {
    result.reject_reason = XPT_OPT_FIXED_INTERFACE_CHANGED;
  } else if (global_flags[3]) {
    result.reject_reason = XPT_OPT_RADIAL_ORDERING_FAILED;
  } else if (global_flags[4]) {
    result.reject_reason = XPT_OPT_JACOBIAN_GUARD_FAILED;
  } else {
    xpt_optimize_measure_pair(app, trial_apps, pair, efit, &result, side);
  }

  result.valid = result.reject_reason == XPT_OPT_ACCEPTED && result.pointwise_constraints_valid &&
                 gkyl_is_dfinite(result.objective);
  for (int b = 0; b < app->num_local_blocks; ++b) {
    if (owned[b] && !(prepared && result.valid)) {
      gkyl_gyrokinetic_app_release_geom(trial_apps[b]);
    }
  }
  gkyl_free(owned);
  if (prepared && result.valid) {
    *prepared = trial_apps;
  } else {
    if (prepared) {
      *prepared = NULL;
    }
    gkyl_free(trial_apps);
  }
  if (gkyl_gk_block_geom_is_verbose(app->gk_block_geom)) {
    fprintf(stdout, "TOK_GEO_OPTIMIZER_SCOPE kind=candidate event=end accepted=0\n");
    fflush(stdout);
  }
  return result;
}

struct xpt_optimize_search {
  int count; // Number of evaluated candidates.
  struct xpt_optimize_candidate candidates[GKYL_XPT_OPTIMIZE_MAX_CANDIDATES]; // Full trial history.
  int zero_index; // Index of the zero baseline, or -1.
  int best_valid_index; // Preferred valid trial, or -1.
  int recommended_index; // Improving trial with a valid zero baseline, or -1.
  double zero_objective; // Valid baseline objective, or NaN when unavailable.
};

/**
 * Prefer smaller objectives, then smaller displacements and signed coefficients.
 *
 * @param a First valid sample.
 * @param b Second valid sample.
 * @return Whether a precedes b.
 */
static bool
xpt_optimize_sample_better(
  const struct gkyl_xpt_optimize_sample *a, const struct gkyl_xpt_optimize_sample *b
)
{
  double tol = 1e-12 * fmax(1.0, fmax(fabs(a->objective), fabs(b->objective)));
  if (fabs(a->objective - b->objective) > tol) {
    return a->objective < b->objective;
  }
  if (fabs(a->coefficient) != fabs(b->coefficient)) {
    return fabs(a->coefficient) < fabs(b->coefficient);
  }
  return a->coefficient < b->coefficient;
}

/**
 * Clip and evaluate a previously unvisited coefficient.
 *
 * @param search Mutable scalar history.
 * @param bound Positive displacement bound.
 * @param coefficient Requested displacement.
 * @param round Refinement round, or zero for coarse samples.
 * @param evaluate Trial callback.
 * @param ctx Borrowed callback context.
 */
static void
xpt_optimize_sample(
  struct gkyl_xpt_optimize_search *search, double bound, double coefficient, int round,
  bool (*evaluate)(double, int, int, void *, double *), void *ctx
)
{
  double clipped = fmax(-bound, fmin(bound, coefficient));
  for (int i = 0; i < search->count; ++i) {
    if (fabs(search->samples[i].coefficient - clipped) <= 64.0 * DBL_EPSILON * bound) {
      return;
    }
  }
  if (search->count == GKYL_XPT_OPTIMIZE_MAX_CANDIDATES) {
    return;
  }

  int i = search->count++;
  struct gkyl_xpt_optimize_sample *sample = &search->samples[i];
  *sample = (struct gkyl_xpt_optimize_sample){
    .coefficient = clipped,
    .round = round,
    .objective = gkyl_get_dnan(),
  };
  sample->valid = evaluate(clipped, i, round, ctx, &sample->objective);
  sample->valid = sample->valid && gkyl_is_dfinite(sample->objective) && sample->objective >= 0.0;
  if (clipped == 0.0) {
    search->zero_index = i;
  }
  if (sample->valid && (search->best_index < 0 ||
                        xpt_optimize_sample_better(sample, &search->samples[search->best_index]))) {
    search->best_index = i;
  }
}

struct gkyl_xpt_optimize_search
gkyl_gyrokinetic_xptcut_search(
  double bound, bool (*evaluate)(double, int, int, void *, double *), void *ctx
)
{
  struct gkyl_xpt_optimize_search search = {
    .zero_index = -1,
    .best_index = -1,
    .recommended_index = -1,
  };
  if (!gkyl_is_dfinite(bound) || bound <= 0.0 || !evaluate) {
    return search;
  }

  for (int k = -4; k <= 4; ++k) {
    xpt_optimize_sample(&search, bound, (k / 4.0) * bound, 0, evaluate, ctx);
  }

  // Coarse rejection does not prove that smaller displacements are invalid.
  // Likewise a plateau at one scale does not exclude improvement at the next.
  for (int round = 1; round <= 3 && search.best_index >= 0; ++round) {
    double center = search.samples[search.best_index].coefficient;
    double step = bound / (4 * (1 << round));
    xpt_optimize_sample(&search, bound, center - step, round, evaluate, ctx);
    xpt_optimize_sample(&search, bound, center + step, round, evaluate, ctx);
  }

  if (search.zero_index >= 0 && search.samples[search.zero_index].valid && search.best_index >= 0 &&
      search.best_index != search.zero_index &&
      search.samples[search.best_index].objective < search.samples[search.zero_index].objective) {
    search.recommended_index = search.best_index;
  }
  return search;
}

struct xpt_optimize_search_ctx {
  const struct gkyl_gyrokinetic_multib *input; // Borrowed initialization input.
  struct gkyl_gyrokinetic_multib_app *app; // Live baseline geometry.
  const struct xpt_optimize_pair *pair; // Compatible interface declaration.
  struct gkyl_efit **efit; // Rank-local equilibrium pointers.
  struct xpt_optimize_search *search; // Full candidate history to populate.
  struct gkyl_array **side; // Borrowed operation-owned face exchange buffers, including spectators.
};

/**
 * Adapt a full geometry trial to the scalar search callback.
 *
 * @param coefficient Bounded displacement in metres.
 * @param index Candidate history index.
 * @param round Refinement round.
 * @param ctx Borrowed geometry search context.
 * @param objective Output trial objective.
 * @return Whether the trial passed its guards.
 */
static bool
xpt_optimize_evaluate_sample(double coefficient, int index, int round, void *ctx, double *objective)
{
  struct xpt_optimize_search_ctx *c = ctx;
  struct xpt_optimize_candidate *candidate = &c->search->candidates[index];
  *candidate = xpt_optimize_evaluate_candidate(
    c->input, c->app, c->pair, coefficient, index, round, c->efit, NULL, c->side
  );
  *objective = candidate->objective;
  return candidate->valid;
}

/**
 * Search a compatible pair with the shared bounded scalar policy.
 *
 * @param mbinp Borrowed multiblock input.
 * @param app Live baseline application.
 * @param pair Compatible pair declaration.
 * @param efit Rank-local equilibrium pointers.
 * @param side Borrowed operation-owned exchange buffers.
 * @return Full trial history and recommendation.
 */
static struct xpt_optimize_search
xpt_optimize_run_search(
  const struct gkyl_gyrokinetic_multib *mbinp, struct gkyl_gyrokinetic_multib_app *app,
  const struct xpt_optimize_pair *pair, struct gkyl_efit **efit, struct gkyl_array **side
)
{
  struct xpt_optimize_search search = {.zero_objective = gkyl_get_dnan()};
  struct xpt_optimize_search_ctx ctx = {mbinp, app, pair, efit, &search, side};
  struct gkyl_xpt_optimize_search policy =
    gkyl_gyrokinetic_xptcut_search(pair->bound, xpt_optimize_evaluate_sample, &ctx);
  search.count = policy.count;
  search.zero_index = policy.zero_index;
  search.best_valid_index = policy.best_index;
  search.recommended_index = policy.recommended_index;
  if (policy.zero_index >= 0 && policy.samples[policy.zero_index].valid) {
    search.zero_objective = policy.samples[policy.zero_index].objective;
  }
  if (search.recommended_index >= 0) {
    search.candidates[search.recommended_index].selected = true;
  }
  return search;
}

// Serialize a candidate after evaluation; file availability never controls the search.
/**
 * Serialize an evaluated candidate without changing its acceptance state.
 *
 * @param fp Open diagnostic stream.
 * @param c Evaluated candidate.
 * @param baseline Zero-displacement objective used to report relative improvement.
 */
static void
xpt_optimize_write_candidate(FILE *fp, const struct xpt_optimize_candidate *c, double baseline)
{
  double improvement = gkyl_is_dfinite(baseline) && baseline > 0 && gkyl_is_dfinite(c->objective) ?
                         (baseline - c->objective) / baseline :
                         0.;
  double values[] = {
    c->candidate_index,
    c->refinement_round,
    c->coefficient,
    c->at_bound,
    c->trial_failure_reason,
    c->zero_map_equivalent,
    c->fixed_interfaces_valid,
    c->radial_ordering_valid,
    c->jacobian_valid,
    c->pointwise_constraints_valid,
    c->sample_count,
    c->expected_sample_count,
    c->epsi_rz,
    c->etheta_direction,
    c->etheta_log_magnitude,
    c->jacobian_log_magnitude,
    c->objective,
    c->max_realized_displacement,
    c->min_cell_jacobian_margin,
    c->min_jacobian_ratio,
    c->max_jacobian_ratio,
    c->max_fixed_position_difference,
    c->max_anchor_position_difference,
    c->valid,
    c->coefficient == 0,
    c->selected,
    improvement
  };
  fputc('{', fp);
  gk_geometry_diag_numbers(
    fp,
    "candidate_index,refinement_round,coefficient,at_bound,trial_failure_reason,zero_map_equivalent,fixed_interfaces_valid,radial_ordering_valid,jacobian_valid,pointwise_constraints_valid,sample_count,expected_sample_count,epsi_rz,etheta_direction,etheta_log_magnitude,jacobian_log_magnitude,objective,max_realized_displacement,min_cell_jacobian_margin,min_jacobian_ratio,max_jacobian_ratio,max_fixed_position_difference,max_anchor_position_difference,candidate_valid,is_zero_candidate,selected,relative_improvement_vs_zero",
    values, sizeof values / sizeof values[0]
  );
  fputs(",\"reject_reason\":", fp);
  gk_geometry_diag_string(fp, xpt_optimize_reject_name(c->reject_reason));
  fputc('}', fp);
}

// Minimum relative reduction in the primary mismatch objective (against the
// zero-coefficient baseline) required before a recommended coefficient is
// actually applied to production geometry. Below this, a displacement is
// reported as diagnostic-only and the straight map is kept: a small or
// possibly noise-level "improvement" is not worth deviating from the
// well-understood straight-ray construction.
static const double XPT_APPLY_MIN_RELATIVE_IMPROVEMENT = 0.05;

enum xpt_apply_status {
  XPT_APPLY_NOT_USEFUL = 0, // Recommended improvement is below the usefulness threshold.
  XPT_APPLY_NO_VALID_CANDIDATE, // No improving candidate was recommended by the search.
  XPT_APPLY_APPLIED, // The selected coefficient was installed in the paired block geometry.
  XPT_APPLY_INVALID_BASELINE, // Zero-displacement trial failed validation.
  XPT_APPLY_REVALIDATION_FAILED // Fresh validation refused the recommended coefficient.
};

/**
 * Describe the final application decision for diagnostic output.
 *
 * @param status Final application decision.
 * @return Static string; the caller must not free it.
 */
static const char *
xpt_apply_status_name(enum xpt_apply_status status)
{
  switch (status) {
    case XPT_APPLY_NOT_USEFUL:
      return "not_useful";
    case XPT_APPLY_NO_VALID_CANDIDATE:
      return "no_valid_candidate";
    case XPT_APPLY_APPLIED:
      return "applied";
    case XPT_APPLY_INVALID_BASELINE:
      return "invalid_baseline";
    case XPT_APPLY_REVALIDATION_FAILED:
      return "revalidation_failed";
  }
  return "unknown";
}

/**
 * Prepare and remeasure both maps before committing the complete pair.
 * Prepared apps use the production numerical path with recoverable failure guards;
 * installing those exact objects avoids an unchecked second numerical construction.
 *
 * @param mbinp Borrowed multiblock input.
 * @param app Live host-stage application.
 * @param pair Compatible pair declaration.
 * @param selected Selected search result to reproduce.
 * @param zero_objective Valid zero-displacement reference objective.
 * @param efit Borrowed rank-local equilibria for independent interface remeasurement.
 * @param side Borrowed operation-owned exchange buffers.
 * @return Applied or revalidation-failed status; failure leaves live state unchanged.
 */
static enum xpt_apply_status
xpt_optimize_apply_selection(
  const struct gkyl_gyrokinetic_multib *mbinp, gkyl_gyrokinetic_multib_app *app,
  const struct xpt_optimize_pair *pair, const struct xpt_optimize_candidate *selected,
  double zero_objective, struct gkyl_efit **efit, struct gkyl_array **side
)
{
  struct gkyl_gyrokinetic_app **prepared = NULL;
  struct xpt_optimize_candidate measured = xpt_optimize_evaluate_candidate(
    mbinp, app, pair, selected->coefficient, selected->candidate_index, selected->refinement_round,
    efit, &prepared, side
  );

  // Compare each measured term, not just a potentially compensating total.
  double expected[] = {
    selected->epsi_rz, selected->etheta_direction, selected->etheta_log_magnitude,
    selected->jacobian_log_magnitude
  };
  double actual[] = {
    measured.epsi_rz, measured.etheta_direction, measured.etheta_log_magnitude,
    measured.jacobian_log_magnitude
  };
  int64_t failed = !measured.valid || (!prepared && app->num_local_blocks > 0) ||
                   !(zero_objective > 0.0);
  for (int k = 0; k < 4; ++k) {
    failed |= !gkyl_is_dfinite(actual[k]) ||
              fabs(actual[k] - expected[k]) > 128.0 * DBL_EPSILON * fmax(1.0, fabs(expected[k]));
  }
  if (zero_objective > 0.0) {
    failed |= (zero_objective - measured.objective) / zero_objective <
              XPT_APPLY_MIN_RELATIVE_IMPROVEMENT;
  }
  int64_t any_failed = 0;
  gkyl_comm_allreduce_host(app->comm, GKYL_INT_64, GKYL_MAX, 1, &failed, &any_failed);

  // No construction, callbacks or output occurs during this commit section.
  for (int b = 0; prepared && b < app->num_local_blocks; ++b) {
    int bid = app->local_blocks[b];
    if (bid != pair->bid[0] && bid != pair->bid[1]) {
      continue;
    }
    if (!any_failed) {
      struct gkyl_gyrokinetic_app *original = app->singleb_apps[b];
      app->singleb_apps[b] = prepared[b];
      gkyl_gyrokinetic_app_release_geom(original);
    } else {
      gkyl_gyrokinetic_app_release_geom(prepared[b]);
    }
  }
  gkyl_free(prepared);
  if (any_failed) {
    return XPT_APPLY_REVALIDATION_FAILED;
  }

  for (int side = 0; side < 2; ++side) {
    gkyl_gk_block_geom_apply_xptcut_selection(
      app->gk_block_geom, pair->bid[side], selected->coefficient, pair->bound
    );
  }
  return XPT_APPLY_APPLIED;
}

// Keep the final application result with the candidate history, distinguishing
// a recommendation from the coefficient installed in the accepted geometry.
/**
 * Serialize pair history and distinguish recommendation from final application.
 *
 * @param fp Open diagnostic stream.
 * @param first Updated flag indicating whether the next record is first.
 * @param index Pair index in the report.
 * @param pair Borrowed X-point cut pair.
 * @param search Borrowed completed history; NULL if the pair was not evaluated.
 * @param useful Whether the recommendation clears the usefulness threshold.
 * @param applied Whether the recommendation was installed.
 * @param status Final application decision.
 */
static void
xpt_optimize_write_pair(
  FILE *fp, bool *first, int index, const struct xpt_optimize_pair *pair,
  const struct xpt_optimize_search *search, bool useful, bool applied, enum xpt_apply_status status
)
{
  if (!*first) {
    fputc(',', fp);
  }
  *first = false;
  fprintf(
    fp,
    "{\"pair_index\":%d,\"bid0\":%d,\"bid1\":%d,\"edge0\":%d,\"edge1\":%d,\"orientation\":%d,\"pair_valid\":%s,\"pair_reject_reason\":",
    index, pair->bid[0], pair->bid[1], pair->edge[0], pair->edge[1], pair->connection,
    pair->valid ? "true" : "false"
  );
  gk_geometry_diag_string(fp, xpt_optimize_reject_name(pair->reject_reason));
  fputs(",\"candidates\":[", fp);
  if (search) {
    for (int c = 0; c < search->count; ++c) {
      if (c) {
        fputc(',', fp);
      }
      xpt_optimize_write_candidate(fp, &search->candidates[c], search->zero_objective);
    }
  }
  fputs("],\"decision\":{", fp);
  const struct xpt_optimize_candidate *best = search && search->recommended_index >= 0 ?
                                                &search->candidates[search->recommended_index] :
                                                NULL;
  double baseline = search ? search->zero_objective : gkyl_get_dnan();
  double objective = best ? best->objective : baseline, coefficient = best ? best->coefficient : 0.;
  double values[] = {
    pair->bound,
    XPT_APPLY_MIN_RELATIVE_IMPROVEMENT,
    baseline,
    coefficient,
    objective,
    best && baseline > 0 ? (baseline - objective) / baseline : 0.,
    useful,
    applied,
    applied ? coefficient : 0.
  };
  gk_geometry_diag_numbers(
    fp,
    "bound,useful_threshold,zero_objective,recommended_coefficient,recommended_objective,relative_improvement,useful,applied,applied_coefficient",
    values, sizeof values / sizeof values[0]
  );
  fputs(",\"apply_status\":", fp);
  gk_geometry_diag_string(fp, search ? xpt_apply_status_name(status) : "not_evaluated");
  fputs("}}", fp);
}

// Evaluates a deterministic, bounded set of delta-s candidates per X-point
// X-point cut pair and records the result (including every rejected candidate and
// reason) to optional JSON.  A recommendation that clears
// XPT_APPLY_MIN_RELATIVE_IMPROVEMENT is then re-validated against a fresh,
// production-equivalent, no-write preparation and, only if that passes every hard
// guard, swapped into mbapp->singleb_apps for that pair's blocks; otherwise
// (not useful, no valid candidate, or the production re-validation itself
// fails) the straight map already in mbapp->singleb_apps is left completely
// untouched -- the guarded fallback requires no explicit action.  The
// coefficient is always identical on both blocks sharing an X-point cut, since a
// single search produces one coefficient per pair.
/**
 * Run optional X-point cut optimization during multiblock geometry initialization.
 *
 * @param mbinp Borrowed multiblock input.
 * @param mbapp Parent multiblock app whose paired geometry may be replaced.
 */
static void
xpt_optimize_host_run(
  const struct gkyl_gyrokinetic_multib *mbinp, struct gkyl_gyrokinetic_multib_app *mbapp
)
{
  int rank;
  gkyl_comm_get_rank(mbapp->comm, &rank);
  int num_blocks = gkyl_gk_block_geom_num_blocks(mbapp->gk_block_geom);
  int cdim = gkyl_gk_block_geom_ndim(mbapp->gk_block_geom);

  // Any block that asks for optimization but hits an unsupported build
  // configuration must fail visibly, never silently.  The host-side array
  // inspection throughout this optimizer is not GPU safe, and only
  // CPU cdim=2/3, poly_order=1 tokamak geometry is supported here.
  bool any_requests_optimize = false;
  for (int bid = 0; bid < num_blocks; ++bid) {
    const struct gkyl_gk_block_geom_info *bgi =
      gkyl_gk_block_geom_get_block(mbapp->gk_block_geom, bid);
    if (bgi->geometry.geometry_id == GKYL_GEOMETRY_TOKAMAK &&
        bgi->geometry.tok_grid_info.relaxed_xptcut_optimize) {
      any_requests_optimize = true;
    }
  }
  if (!any_requests_optimize) {
    return;
  }
  if ((cdim != 2 && cdim != 3) || mbinp->poly_order != 1) {
    gkyl_exit("X-point cut optimization requires 2x or 3x, poly_order=1.");
  }

  struct xpt_optimize_pair pairs[XPT_OPTIMIZER_MAX_PAIRS];
  int num_pairs = xpt_optimize_discover_pairs(mbapp, pairs);
  if (num_pairs == 0) {
    return;
  }

  struct gkyl_efit *efit[mbapp->num_local_blocks];
  for (int b = 0; b < mbapp->num_local_blocks; ++b) {
    int bid = mbapp->local_blocks[b];
    const struct gkyl_gk_block_geom_info *bgi =
      gkyl_gk_block_geom_get_block(mbapp->gk_block_geom, bid);
    efit[b] = 0;
    if (bgi->geometry.geometry_id == GKYL_GEOMETRY_TOKAMAK) {
      struct gkyl_efit_inp efit_inp = bgi->geometry.efit_info;
      efit_inp.use_gpu = false;
      efit[b] = gkyl_efit_new(&efit_inp);
    }
  }

  int64_t failed = 0, any_failed = 0;
  for (int b = 0; b < mbapp->num_local_blocks; ++b) {
    const struct gkyl_gk_block_geom_info *bgi =
      gkyl_gk_block_geom_get_block(mbapp->gk_block_geom, mbapp->local_blocks[b]);
    failed |= bgi->geometry.geometry_id == GKYL_GEOMETRY_TOKAMAK && !efit[b];
  }
  gkyl_comm_allreduce_host(mbapp->comm, GKYL_INT_64, GKYL_MAX, 1, &failed, &any_failed);
  if (any_failed) {
    for (int b = 0; b < mbapp->num_local_blocks; ++b) {
      if (efit[b]) {
        gkyl_efit_release(efit[b]);
      }
    }
    gkyl_exit("X-point cut optimization could not construct an equilibrium.");
  }

  // Lazily allocate each rank-local buffer on the first valid measurement. Reuse
  // across candidates and final validation; spectator blocks still exchange zeros.
  struct gkyl_array **side = gkyl_calloc(mbapp->num_local_blocks + 1, sizeof(*side));

  bool diagnostics = gyrokinetic_multib_diag_any(mbapp), first_pair = true;
  cstr file_name = cstr_from_fmt("%s-geometry_xptcut_optimization.json", mbapp->name);
  FILE *fp = diagnostics ? gk_geometry_diag_open(mbapp->comm, file_name.str, rank == 0) : NULL;
  if (fp) {
    fputs(
      "{\"Description\":\"X-point cut search and final application decisions.\",\"pairs\":[", fp
    );
  }
  cstr_drop(&file_name);

  for (int p = 0; p < num_pairs; ++p) {
    const struct xpt_optimize_pair *pair = &pairs[p];
    const struct gkyl_gk_block_geom_info *bgi0 =
      gkyl_gk_block_geom_get_block(mbapp->gk_block_geom, pair->bid[0]);
    const struct gkyl_gk_block_geom_info *bgi1 =
      pair->bid[1] >= 0 ? gkyl_gk_block_geom_get_block(mbapp->gk_block_geom, pair->bid[1]) : 0;

    bool report_pair =
      fp && (bgi0->geometry.write_diagnostics || (bgi1 && bgi1->geometry.write_diagnostics));
    struct xpt_optimize_search search = xpt_optimize_run_search(mbinp, mbapp, pair, efit, side);

    bool has_recommendation = search.recommended_index >= 0;
    const struct xpt_optimize_candidate *best =
      has_recommendation ? &search.candidates[search.recommended_index] : 0;
    double relative_improvement =
      has_recommendation && search.zero_objective > 0.0 ?
        (search.zero_objective - best->objective) / search.zero_objective :
        0.0;
    bool useful = has_recommendation && relative_improvement >= XPT_APPLY_MIN_RELATIVE_IMPROVEMENT;

    enum xpt_apply_status apply_status;
    bool applied = false;
    if (!gkyl_is_dfinite(search.zero_objective)) {
      apply_status = XPT_APPLY_INVALID_BASELINE;
    } else if (!has_recommendation) {
      apply_status = XPT_APPLY_NOT_USEFUL;
    } else if (!useful) {
      apply_status = XPT_APPLY_NOT_USEFUL;
    } else {
      apply_status =
        xpt_optimize_apply_selection(mbinp, mbapp, pair, best, search.zero_objective, efit, side);
      applied = apply_status == XPT_APPLY_APPLIED;
    }

    if (report_pair) {
      xpt_optimize_write_pair(fp, &first_pair, p, pair, &search, useful, applied, apply_status);
    }

    if (rank == 0 && gkyl_gk_block_geom_is_verbose(mbapp->gk_block_geom)) {
      if (applied) {
        fprintf(
          stdout,
          "X-point cut optimizer: pair (block %d edge %d)-"
          "(block %d edge %d) APPLIED delta_s = %.6e m to production "
          "geometry (objective %.6e -> %.6e, %.2f%% reduction).\n",
          pair->bid[0], pair->edge[0], pair->bid[1], pair->edge[1], best->coefficient,
          search.zero_objective, best->objective, 100.0 * relative_improvement
        );
      } else if (has_recommendation) {
        fprintf(
          stdout,
          "X-point cut optimizer: pair (block %d edge %d)-"
          "(block %d edge %d) found delta_s = %.6e m (objective %.6e -> "
          "%.6e, %.2f%% reduction) but %s; keeping the straight map.\n",
          pair->bid[0], pair->edge[0], pair->bid[1], pair->edge[1], best->coefficient,
          search.zero_objective, best->objective, 100.0 * relative_improvement,
          apply_status == XPT_APPLY_NOT_USEFUL ? "this did not clear the usefulness threshold" :
                                                 "the production re-validation failed"
        );
      }
    }
  }

  if (fp) {
    fputs("]}\n", fp);
  }
  if (diagnostics) {
    gk_geometry_diag_close(mbapp->comm, fp, "X-point cut optimization");
  }
  for (int b = 0; b < mbapp->num_local_blocks; ++b) {
    if (efit[b]) {
      gkyl_efit_release(efit[b]);
    }
    if (side[b]) {
      gkyl_array_release(side[b]);
    }
  }
  gkyl_free(side);
}

bool
gyrokinetic_xptcut_requested(const struct gkyl_gyrokinetic_multib_app *app)
{
  int count = gkyl_gk_block_geom_num_blocks(app->gk_block_geom);
  for (int bid = 0; bid < count; ++bid) {
    const struct gkyl_gk_block_geom_info *bgi =
      gkyl_gk_block_geom_get_block(app->gk_block_geom, bid);
    if (bgi->geometry.geometry_id == GKYL_GEOMETRY_TOKAMAK &&
        bgi->geometry.tok_grid_info.relaxed_xptcut_optimize) {
      return true;
    }
  }
  return false;
}

void
gyrokinetic_xptcut_optimize(
  const struct gkyl_gyrokinetic_multib *input, struct gkyl_gyrokinetic_multib_app *app
)
{
  if (!gyrokinetic_xptcut_requested(app)) {
    return;
  }

  // A host-stage view borrows ownership and topology; it never changes the live
  // communicator or requested backend. All search arrays are genuine CPU arrays.
  struct gkyl_gyrokinetic_multib_app *host = gkyl_malloc(sizeof(*host));
  *host = *app;
  host->comm = gkyl_comm_acquire_host(app->comm);
  xpt_optimize_host_run(input, host);
  gkyl_comm_release(host->comm);
  gkyl_free(host);

  if (app->use_gpu) {
    // Prepare all device apps before replacing any host app. Numerical mapping
    // is already complete; this uses the ordinary device-copy initialization.
    struct gkyl_gyrokinetic_app **device = gkyl_calloc(app->num_local_blocks, sizeof(*device));
    int64_t failed = 0, any_failed = 0;
    for (int b = 0; b < app->num_local_blocks; ++b) {
      device[b] = gyrokinetic_multib_app_new_geom_from_host(
        input, app->local_blocks[b], app, app->singleb_apps[b]
      );
      failed |= device[b] == NULL;
    }
    gkyl_comm_allreduce_host(app->comm, GKYL_INT_64, GKYL_MAX, 1, &failed, &any_failed);
    if (any_failed) {
      for (int b = 0; b < app->num_local_blocks; ++b) {
        gkyl_gyrokinetic_app_release_geom(device[b]);
      }
      gkyl_free(device);
      gkyl_exit("Could not initialize device geometry from the accepted host maps.");
    }
    for (int b = 0; b < app->num_local_blocks; ++b) {
      gkyl_gyrokinetic_app_release_geom(app->singleb_apps[b]);
      app->singleb_apps[b] = device[b];
    }
    gkyl_free(device);
  }

  // Publish callbacks only after every block has its final accepted geometry.
  for (int b = 0; b < app->num_local_blocks; ++b) {
    const struct gkyl_gk_block_geom_info *bgi =
      gkyl_gk_block_geom_get_block(app->gk_block_geom, app->local_blocks[b]);
    struct gkyl_gyrokinetic_app *block = app->singleb_apps[b];
    if (bgi->geometry.set_gk_geometry) {
      if (!block->gk_geom_ho) {
        block->gk_geom_ho = gkyl_gk_geometry_acquire(block->gk_geom);
      }
      bgi->geometry.set_gk_geometry(block->gk_geom_ho, bgi->geometry.set_gk_geometry_ctx);
    }
  }
}

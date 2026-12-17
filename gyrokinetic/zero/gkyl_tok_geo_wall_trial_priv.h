#pragma once
#include <stdbool.h>
#include <assert.h>

// Caller-owned results for one disposable geometry trial. Never attached to
// an exposed production geometry; final construction retains its hard guards.
struct tok_wall_trial {
  bool active; // Whether this disposable trial is collecting failures.
  long failures; // Number of failed containment checks.
  int movable_edge; // Movable computational radial edge (0/1), or -1 for a fixed block.
  bool fixed_violation; // A containment failure touched a fixed radial boundary.
  bool fixed_node_outside; // A node on a fixed radial boundary lay outside the vessel.
  bool outside_movable_side; // A failure occurred away from the movable half of the block.
  bool row_rule_refused; // The requested row correspondence could not be constructed.
  bool jacobian_invalid; // A production determinant or metric check failed.
  bool plate_invalid; // A declared plate supplied invalid coordinates.
  bool capture; // Whether to report the requested radial boundary contour.
  int block; // Block identifier for requested-contour diagnostics.
  double rho; // Requested normalized radius for diagnostics.
};

/**
 * Initialize an inactive trial context for a new disposable construction.
 *
 * @param trial Caller-owned, zero-initialized or previously ended context.
 * @param movable_radial_edge Movable radial edge (0/1), or -1 when neither edge may move.
 */
static inline void
tok_wall_trial_begin(struct tok_wall_trial *trial, int movable_radial_edge)
{
  assert(trial && !trial->active);
  *trial = (struct tok_wall_trial){.active = true, .movable_edge = movable_radial_edge};
}

/**
 * Test whether a trial context is collecting failures.
 *
 * @param trial Borrowed context; NULL selects ordinary hard-guarded construction.
 * @return True only while the supplied trial is active.
 */
static inline bool
tok_wall_trial_is_active(const struct tok_wall_trial *trial)
{
  return trial && trial->active;
}

/**
 * Enable requested-boundary diagnostics for this trial.
 *
 * @param trial Active caller-owned context.
 * @param block Block identifier for diagnostics.
 * @param rho Requested normalized radius.
 */
static inline void
tok_wall_trial_capture_requested(struct tok_wall_trial *trial, int block, double rho)
{
  assert(tok_wall_trial_is_active(trial));
  trial->capture = true;
  trial->block = block;
  trial->rho = rho;
}

/**
 * End collection while retaining the trial results for its owner.
 *
 * @param trial Active caller-owned context.
 * @return Number of failed containment checks.
 */
static inline long
tok_wall_trial_end(struct tok_wall_trial *trial)
{
  assert(tok_wall_trial_is_active(trial));
  trial->active = false;
  return trial->failures;
}

/**
 * Record a containment failure and its physical location.
 *
 * @param trial Borrowed context; NULL retains fatal production behavior.
 * @param fixed_radial_boundary Whether the failure touches a fixed radial boundary.
 * @param node_outside Whether a node itself lies outside, rather than an intervening edge.
 * @param on_movable_side Whether the failure lies in the half nearest the movable radial edge.
 * @return True if collected; false if the caller must retain normal failure handling.
 */
static inline bool
tok_wall_trial_record_where(
  struct tok_wall_trial *trial, bool fixed_radial_boundary, bool node_outside, bool on_movable_side
)
{
  if (!tok_wall_trial_is_active(trial)) {
    return false;
  }
  ++trial->failures;
  trial->fixed_violation |= fixed_radial_boundary;
  trial->fixed_node_outside |= fixed_radial_boundary && node_outside;
  trial->outside_movable_side |= !on_movable_side;
  return true;
}

/**
 * Record a containment failure whose movable-side location is unknown.
 *
 * @param trial Borrowed context; NULL retains fatal production behavior.
 * @param fixed_radial_boundary Whether the failure touches a fixed radial boundary.
 * @param node_outside Whether a node itself lies outside the vessel.
 * @return True if an active trial collected the failure.
 */
static inline bool
tok_wall_trial_record_scope(
  struct tok_wall_trial *trial, bool fixed_radial_boundary, bool node_outside
)
{
  return tok_wall_trial_record_where(trial, fixed_radial_boundary, node_outside, false);
}

/**
 * Record a containment failure whose movable-side location is unknown.
 *
 * @param trial Borrowed context; NULL retains fatal production behavior.
 * @param fixed_radial_boundary Whether the failure touches a fixed radial boundary.
 * @return True if an active trial collected the failure.
 */
static inline bool
tok_wall_trial_record(struct tok_wall_trial *trial, bool fixed_radial_boundary)
{
  return tok_wall_trial_record_where(trial, fixed_radial_boundary, false, false);
}

/**
 * Check whether a containment failure touched a fixed radial boundary.
 *
 * @param trial Borrowed active or ended context; NULL has no recorded failure.
 * @return Whether this condition was recorded.
 */
static inline bool
tok_wall_trial_has_fixed_violation(const struct tok_wall_trial *trial)
{
  return trial && trial->fixed_violation;
}

/**
 * Check whether a node on a fixed radial boundary lies outside the vessel.
 *
 * @param trial Borrowed active or ended context; NULL has no recorded failure.
 * @return Whether this condition was recorded.
 */
static inline bool
tok_wall_trial_has_fixed_node_outside(const struct tok_wall_trial *trial)
{
  return trial && trial->fixed_node_outside;
}

/**
 * Check whether a declared plate supplied invalid coordinates.
 *
 * @param trial Borrowed active or ended context; NULL has no recorded failure.
 * @return Whether this condition was recorded.
 */
static inline bool
tok_wall_trial_plate_invalid(const struct tok_wall_trial *trial)
{
  return trial && trial->plate_invalid;
}

/**
 * Check whether row correspondence failed during construction.
 *
 * @param trial Borrowed active or ended context; NULL has no recorded failure.
 * @return Whether this condition was recorded.
 */
static inline bool
tok_wall_trial_row_rule_refused(const struct tok_wall_trial *trial)
{
  return trial && trial->row_rule_refused;
}

/**
 * Check whether a metric or determinant guard failed.
 *
 * @param trial Borrowed active or ended context; NULL has no recorded failure.
 * @return Whether this condition was recorded.
 */
static inline bool
tok_wall_trial_jacobian_invalid(const struct tok_wall_trial *trial)
{
  return trial && trial->jacobian_invalid;
}

/**
 * Check whether every recorded containment failure was on the movable side.
 *
 * @param trial Borrowed active or ended context; NULL has no recorded failure.
 * @return True if there are failures and all have known movable-side locations.
 */
static inline bool
tok_wall_trial_only_movable_side(const struct tok_wall_trial *trial)
{
  return trial && trial->failures > 0 && !trial->outside_movable_side;
}

/**
 * Record invalid declared-plate coordinates in an active trial.
 *
 * @param trial Borrowed context; NULL leaves production failure handling unchanged.
 */
static inline void
tok_wall_trial_note_plate_invalid(struct tok_wall_trial *trial)
{
  if (!tok_wall_trial_is_active(trial)) {
    return;
  }
  trial->plate_invalid = true;
}

/**
 * Record a row-correspondence refusal in an active trial.
 *
 * @param trial Borrowed context; NULL leaves production failure handling unchanged.
 */
static inline void
tok_wall_trial_note_row_rule_refused(struct tok_wall_trial *trial)
{
  if (!tok_wall_trial_is_active(trial)) {
    return;
  }
  trial->row_rule_refused = true;
}

/**
 * Record a metric or determinant failure in an active trial.
 *
 * @param trial Borrowed context; NULL leaves production failure handling unchanged.
 * @return True if the failure was collected.
 */
static inline bool
tok_wall_trial_note_jacobian_invalid(struct tok_wall_trial *trial)
{
  if (!tok_wall_trial_is_active(trial)) {
    return false;
  }
  trial->jacobian_invalid = true;
  return true;
}

struct gkyl_gk_geometry_inp;
struct gk_geometry;

/**
 * Construct disposable tokamak geometry with an explicit wall-trial context.
 *
 * @param geometry_inp Geometry inputs, using the ordinary dimensional augmentation.
 * @param trial Borrowed active context; NULL requests ordinary construction.
 * @return Owned geometry; trial geometry must be discarded after reading the results.
 */
struct gk_geometry *tok_geometry_new_trial(
  struct gkyl_gk_geometry_inp *geometry_inp, struct tok_wall_trial *trial
);

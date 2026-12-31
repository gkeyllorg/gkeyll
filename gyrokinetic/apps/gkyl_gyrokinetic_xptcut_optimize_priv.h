#pragma once

#include <stdbool.h>

struct gkyl_gyrokinetic_multib;
struct gkyl_gyrokinetic_multib_app;

/**
 * Run the optional initialization-only X-point cut search and apply accepted selections.
 * Every parent-communicator rank calls this after block geometry and connection
 * construction. Disabled optimization returns before allocating search state.
 * Temporary equilibria and candidate apps are owned/released by this operation;
 * an installed replacement is owned by app. Search uses CPU p1 maps in 2x/3x; final GPU copies reuse accepted host geometry.
 *
 * @param mbinp Borrowed immutable multiblock input.
 * @param app Live multiblock geometry; accepted selections replace paired blocks.
 */
void gyrokinetic_xptcut_optimize(
  const struct gkyl_gyrokinetic_multib *mbinp, struct gkyl_gyrokinetic_multib_app *app
);

// Nine coarse samples and at most two samples in each of three refinement rounds.
enum { GKYL_XPT_OPTIMIZE_MAX_CANDIDATES = 15 };

struct gkyl_xpt_optimize_sample {
  double coefficient; // Bounded displacement in metres.
  double objective; // Finite, nonnegative objective when valid.
  bool valid; // Whether evaluation passed all constraints.
  int round; // Zero for coarse sampling; 1 through 3 for refinement.
};

struct gkyl_xpt_optimize_search {
  int count; // Number of distinct evaluated coefficients.
  struct gkyl_xpt_optimize_sample samples[GKYL_XPT_OPTIMIZE_MAX_CANDIDATES]; // Ordered history.
  int zero_index; // Zero baseline index, or -1 if absent.
  int best_index; // Preferred valid sample, or -1 if none.
  int recommended_index; // Improving sample with a valid zero baseline, or -1.
};

/**
 * Evaluate a bounded scalar search independently of geometry construction.
 * Invalid coarse samples and objective plateaus do not exclude finer samples.
 *
 * @param bound Positive finite displacement bound in metres.
 * @param evaluate Callback receiving coefficient, history index, round, context and objective output.
 * @param ctx Borrowed callback context.
 * @return Deterministic history; invalid bounds produce an empty search.
 */
struct gkyl_xpt_optimize_search gkyl_gyrokinetic_xptcut_search(
  double bound, bool (*evaluate)(double, int, int, void *, double *), void *ctx
);

/**
 * Determine whether replicated block declarations request host-stage optimization.
 *
 * @param app Parent with initialized block declarations.
 * @return True if any tokamak block requests optimization.
 */
bool gyrokinetic_xptcut_requested(const struct gkyl_gyrokinetic_multib_app *app);

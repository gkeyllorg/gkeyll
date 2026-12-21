#pragma once

struct gkyl_gyrokinetic_multib;
struct gkyl_gyrokinetic_multib_app;

/**
 * Run the optional initialization-only X-point cut search and apply accepted selections.
 * Every parent-communicator rank calls this after block geometry and connection
 * construction. Disabled optimization returns before allocating search state.
 * Temporary equilibria and candidate apps are owned/released by this operation;
 * an installed replacement is owned by app. Current support is CPU, 2x, p1.
 *
 * @param mbinp Borrowed immutable multiblock input.
 * @param app Live multiblock geometry; accepted selections replace paired blocks.
 */
void gyrokinetic_xptcut_optimize(
  const struct gkyl_gyrokinetic_multib *mbinp, struct gkyl_gyrokinetic_multib_app *app
);

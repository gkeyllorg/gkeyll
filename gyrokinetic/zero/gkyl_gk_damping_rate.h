#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>

typedef struct gkyl_gk_damping_rate gkyl_gk_damping_rate;

/**
 * Create a quadrature projector for R/max(n,density_floor).
 *
 * @param basis Configuration-space modal Legendre basis.
 * @param num_quad Gauss points per direction, at least poly_order+1.
 * @param density_floor Positive physical number-density floor.
 * @param use_gpu Whether arrays and updates reside on the GPU.
 * @return New updater, owned by the caller.
 */
gkyl_gk_damping_rate *gkyl_gk_damping_rate_new(
  const struct gkyl_basis *basis, int num_quad, double density_floor, bool use_gpu
);

/**
 * Project the signed rate R/max(Jn/J,density_floor) onto the configuration basis.
 * Arrays must have the updater's backend and basis, and must not alias.
 *
 * @param up Updater.
 * @param conf_range Configuration-space update subrange.
 * @param input Physical particle-removal rate R, in density/time units.
 * @param Jn Jacobian-weighted density from the current distribution.
 * @param jacobgeo Positive configuration-space Jacobian J.
 * @param rate Output DG relaxation rate, in inverse-time units.
 */
void gkyl_gk_damping_rate_advance(
  const gkyl_gk_damping_rate *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *input, const struct gkyl_array *Jn, const struct gkyl_array *jacobgeo,
  struct gkyl_array *rate
);

/**
 * Add a nonnegative upper bound on |rate| to each phase cell's CFL frequency.
 *
 * @param up Updater.
 * @param conf_range Configuration subrange indexing rate.
 * @param phase_range Phase-space update subrange.
 * @param rate Configuration-space DG relaxation rate.
 * @param cflrate Phase-space scalar CFL frequency, incremented in place.
 */
void gkyl_gk_damping_rate_cfl(
  const gkyl_gk_damping_rate *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *rate, struct gkyl_array *cflrate
);

/**
 * Release a damping-rate updater.
 *
 * @param up Updater to release.
 */
void gkyl_gk_damping_rate_release(gkyl_gk_damping_rate *up);

#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>

// Object type
typedef struct gkyl_pkpm_bgk_collisions gkyl_pkpm_bgk_collisions;

// Input packaged as a struct
struct gkyl_pkpm_bgk_collisions_inp {
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions (p=1 serendipity).
  const struct gkyl_basis *phase_basis; // Phase-space basis functions (p=1 x p=2 hybrid).
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create an updater for the PKPM BGK operator: all 8 blocks relax to [f_t, f_t, 0, 0], with a
 * rate (or an implicit shape factor) given at the 2^cdim interior Gauss-Legendre nodes of
 * configuration space. The target f_t is one velocity-space function, the unit Maxwellian in w,
 * the same in every cell, so the operator is a factor times (J f_t - f): it is applied as the
 * weak product of the expansion of the factor with each block of the distributions. At p=1 that
 * equals the product at the nodes, and no nodal copy of the distributions is needed.
 *
 * @param inp Input parameters defined in gkyl_pkpm_bgk_collisions_inp struct.
 * @return New updater pointer.
 */
struct gkyl_pkpm_bgk_collisions *gkyl_pkpm_bgk_collisions_inew(
  const struct gkyl_pkpm_bgk_collisions_inp *inp
);

/**
 * Accumulate the explicit BGK term onto the right-hand side, rate (J f_t - f), and the largest
 * node rate of each cell onto cflrate.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param vel_range Velocity-space range indexing f_lte.
 * @param phase_range Phase-space range to update.
 * @param rate Relaxation rate at the nodes.
 * @param jacob Position-map Jacobian (first component, constant in a cell).
 * @param f_lte Target: 3 coefficients per velocity cell.
 * @param f Distributions (8 blocks of expansions).
 * @param rhs Right-hand side to accumulate onto (8 blocks of expansions).
 * @param cflrate CFL rate to accumulate onto.
 */
void gkyl_pkpm_bgk_collisions_advance(
  const struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *vel_range, const struct gkyl_range *phase_range,
  const struct gkyl_array *rate, const struct gkyl_array *jacob, const struct gkyl_array *f_lte,
  const struct gkyl_array *f, struct gkyl_array *rhs, struct gkyl_array *cflrate
);

/**
 * Implicit relaxation of the distributions, in place: f <- S f + (1 - S) J f_target, with the
 * shape factor S given at the nodes (S = 1/(1 + nu dt) for a backward-Euler step), F and G
 * relaxing to the Maxwellian and the first-harmonic blocks to zero.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param vel_range Velocity-space range indexing f_lte.
 * @param phase_range Phase-space range to update.
 * @param shape Shape factor S at the nodes.
 * @param jacob Position-map Jacobian (first component, constant in a cell).
 * @param f_lte Target: 3 coefficients per velocity cell.
 * @param f Distributions (8 blocks of expansions), updated in place.
 */
void gkyl_pkpm_bgk_collisions_implicit_advance(
  const struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *vel_range, const struct gkyl_range *phase_range,
  const struct gkyl_array *shape, const struct gkyl_array *jacob, const struct gkyl_array *f_lte,
  struct gkyl_array *f
);

/**
 * Shape factor of an implicit BGK step at the nodes,
 *
 *   S = min(1, temp_ratio temp_ratio_other / (1 + (rate + rate_other) dt)),
 *
 * with each temp_ratio the temperature before an implicit step of the same stage over that after
 * it (the cross-species exchange, a temperature source): every pressure component, the product of
 * the temperature and a normalized moment, then takes the backward-Euler step at the total
 * frequency. Without a temperature change S = 1/(1 + rate dt), the backward-Euler step of the
 * operator.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param dt Time step.
 * @param rate Frequency of the operator at the nodes.
 * @param rate_other Frequency of a second operator of the same step at the nodes, or NULL.
 * @param temp_ratio Temperature before an implicit step over that after it at the nodes, or NULL.
 * @param temp_ratio_other The same ratio of a second implicit step, or NULL.
 * @param shape Output shape factor at the nodes.
 */
void gkyl_pkpm_bgk_collisions_shape(
  const struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *rate, const struct gkyl_array *rate_other,
  const struct gkyl_array *temp_ratio, const struct gkyl_array *temp_ratio_other,
  struct gkyl_array *shape
);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_pkpm_bgk_collisions_release(struct gkyl_pkpm_bgk_collisions *up);

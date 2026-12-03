// Private header: not for direct use
#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_dg_bin_ops_priv.h>
#include <gkyl_dg_conf_nodal_priv.h>
#include <gkyl_pkpm_bgk_collisions.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

struct gkyl_pkpm_bgk_collisions {
  int cdim; // configuration-space dimensions
  int vdim; // velocity-space dimensions
  int num_nodes; // nodes per configuration-space cell
  int num_phase_basis; // values per block of a phase-space cell
  dg_conf_nodal_kern_t conf_to_modal; // node values of a configuration field to its expansion
  dg_conf_nodal_kern_t phase_to_modal; // nodal form of a block to its expansion (accumulated)
  mul_op_t conf_phase_mul; // weak product of a configuration field and a block
  mul_accumulate_op_t conf_phase_mul_accumulate; // the same, scaled and accumulated

  uint32_t flags;
  struct gkyl_pkpm_bgk_collisions *on_dev; // pointer to itself or device data
};

// The expansion of factor_q jacob f_lte, the target times a factor given at the nodes, accumulated
// onto one block of a phase-space cell (a p=1 weak product equals the product at the nodes).
GKYL_CU_DH static inline void
pkpm_bgk_collisions_target(
  const struct gkyl_pkpm_bgk_collisions *up, const double *factor, double jacob,
  const double *f_lte, double *GKYL_RESTRICT out
)
{
  double target_nodal[PKPM_MAX_PHASE_BASIS];
  for (int q = 0; q < up->num_nodes; ++q) {
    for (int j = 0; j < PKPM_NUM_VEL_MODES; ++j) {
      target_nodal[q * PKPM_NUM_VEL_MODES + j] = factor[q] * jacob * f_lte[j];
    }
  }
  up->phase_to_modal(target_nodal, out);
}

// The explicit operator of one phase-space cell, rate (jacob f_lte - f), accumulated onto rhs,
// and the largest node rate onto cflrate.
GKYL_CU_DH static inline void
pkpm_bgk_collisions_advance_cell(
  const struct gkyl_pkpm_bgk_collisions *up, const double *rate, double jacob, const double *f_lte,
  const double *f, double *GKYL_RESTRICT rhs, double *GKYL_RESTRICT cflrate
)
{
  int num_nodes = up->num_nodes, num_phase_basis = up->num_phase_basis;
  double rate_modal[PKPM_MAX_CONF_BASIS], target[PKPM_MAX_PHASE_BASIS];
  up->conf_to_modal(rate, rate_modal);
  for (int k = 0; k < num_phase_basis; ++k) {
    target[k] = 0.0;
  }
  pkpm_bgk_collisions_target(up, rate, jacob, f_lte, target);

  // F and G relax to the Maxwellian, the first-harmonic blocks to zero
  for (int b = 0; b < PKPM_DIST_NUM_BLOCKS; ++b) {
    double *rhs_b = &rhs[b * num_phase_basis];
    up->conf_phase_mul_accumulate(-1.0, rate_modal, &f[b * num_phase_basis], rhs_b);
    double target_fac = b < PKPM_DIST_M0 ? 1.0 : 0.0;
    for (int k = 0; k < num_phase_basis; ++k) {
      rhs_b[k] += target_fac * target[k];
    }
  }

  double rate_max = 0.0;
  for (int q = 0; q < num_nodes; ++q) {
    rate_max = fmax(rate_max, rate[q]);
  }
  cflrate[0] += rate_max;
}

// The implicit relaxation of one phase-space cell in place, f <- S f + (1 - S) jacob f_lte.
GKYL_CU_DH static inline void
pkpm_bgk_collisions_implicit_advance_cell(
  const struct gkyl_pkpm_bgk_collisions *up, const double *shape, double jacob, const double *f_lte,
  double *GKYL_RESTRICT f
)
{
  int num_nodes = up->num_nodes, num_phase_basis = up->num_phase_basis;
  // expansions of S and of (1 - S) J f_t
  double shape_modal[PKPM_MAX_CONF_BASIS], relax[PKPM_MAX_CONF_BASIS];
  double target[PKPM_MAX_PHASE_BASIS];
  up->conf_to_modal(shape, shape_modal);
  for (int q = 0; q < num_nodes; ++q) {
    relax[q] = 1.0 - shape[q];
  }
  for (int k = 0; k < num_phase_basis; ++k) {
    target[k] = 0.0;
  }
  pkpm_bgk_collisions_target(up, relax, jacob, f_lte, target);

  // F and G relax to the Maxwellian, the first-harmonic blocks to zero
  for (int b = 0; b < PKPM_DIST_NUM_BLOCKS; ++b) {
    double *f_b = &f[b * num_phase_basis];
    double prod[PKPM_MAX_PHASE_BASIS];
    up->conf_phase_mul(shape_modal, f_b, prod);
    double target_fac = b < PKPM_DIST_M0 ? 1.0 : 0.0;
    for (int k = 0; k < num_phase_basis; ++k) {
      f_b[k] = prod[k] + target_fac * target[k];
    }
  }
}

// The shape factor of an implicit step at the nodes of one cell. rate_other and the two
// temperature ratios may be NULL (no second operator, no temperature change).
GKYL_CU_DH static inline void
pkpm_bgk_collisions_shape_cell(
  int num_nodes, double dt, const double *rate, const double *rate_other, const double *temp_ratio,
  const double *temp_ratio_other, double *GKYL_RESTRICT shape
)
{
  for (int q = 0; q < num_nodes; ++q) {
    double rate_tot = rate[q] + (rate_other ? rate_other[q] : 0.0);
    double ratio =
      (temp_ratio ? temp_ratio[q] : 1.0) * (temp_ratio_other ? temp_ratio_other[q] : 1.0);
    shape[q] = fmin(1.0, ratio / (1.0 + rate_tot * dt));
  }
}

/**
 * Sizes of the updater (shared by the host and device constructors); the kernels are not set.
 *
 * @param up Updater to fill.
 * @param inp Input parameters.
 */
void pkpm_bgk_collisions_setup(
  struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_pkpm_bgk_collisions_inp *inp
);

/**
 * Create the updater with its kernels on the device.
 *
 * @param inp Input parameters defined in gkyl_pkpm_bgk_collisions_inp struct.
 * @return New updater pointer.
 */
struct gkyl_pkpm_bgk_collisions *gkyl_pkpm_bgk_collisions_cu_dev_inew(
  const struct gkyl_pkpm_bgk_collisions_inp *inp
);

/**
 * Device version of gkyl_pkpm_bgk_collisions_advance: the arrays are on the device.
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
void gkyl_pkpm_bgk_collisions_advance_cu(
  const struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *vel_range, const struct gkyl_range *phase_range,
  const struct gkyl_array *rate, const struct gkyl_array *jacob, const struct gkyl_array *f_lte,
  const struct gkyl_array *f, struct gkyl_array *rhs, struct gkyl_array *cflrate
);

/**
 * Device version of gkyl_pkpm_bgk_collisions_implicit_advance: the arrays are on the device.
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
void gkyl_pkpm_bgk_collisions_implicit_advance_cu(
  const struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *vel_range, const struct gkyl_range *phase_range,
  const struct gkyl_array *shape, const struct gkyl_array *jacob, const struct gkyl_array *f_lte,
  struct gkyl_array *f
);

/**
 * Device version of gkyl_pkpm_bgk_collisions_shape: the arrays are on the device.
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
void gkyl_pkpm_bgk_collisions_shape_cu(
  const struct gkyl_pkpm_bgk_collisions *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *rate, const struct gkyl_array *rate_other,
  const struct gkyl_array *temp_ratio, const struct gkyl_array *temp_ratio_other,
  struct gkyl_array *shape
);

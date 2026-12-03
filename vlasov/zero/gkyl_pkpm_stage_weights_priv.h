// Private header: not for direct use
#pragma once

#include <gkyl_array.h>
#include <gkyl_dg_bin_ops_priv.h>
#include <gkyl_dg_conf_nodal_priv.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_pkpm_stage_weights.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

struct gkyl_pkpm_stage_weights {
  int cdim; // configuration-space dimensions
  int vdim; // velocity-space dimensions
  int num_nodes; // nodes per configuration-space cell
  int num_phase_basis; // values per block of a phase-space cell
  dg_conf_nodal_kern_t conf_to_modal; // node values of a configuration field to its expansion
  mul_accumulate_op_t conf_phase_mul_accumulate; // weak product, scaled and accumulated

  uint32_t flags;
  struct gkyl_pkpm_stage_weights *on_dev; // pointer to itself or device data
};

// The weighted combination of one phase-space cell from the SSP-RK3 one in place,
// f += (w_Y - c_Y) (f_fe - f_old) on each of the num_blocks blocks, with the temperature factor
// lam of the state behind f_fe at the nodes.
GKYL_CU_DH static inline void
pkpm_stage_weights_advance_cell(
  const struct gkyl_pkpm_stage_weights *up, int num_blocks, double coef_fe, const double *lam,
  const double *f_old, const double *f_fe, double *GKYL_RESTRICT f
)
{
  int num_nodes = up->num_nodes, num_phase_basis = up->num_phase_basis;
  double coef_old = 1.0 - coef_fe;

  // w_Y - c_Y at the nodes, as an expansion
  double dweight[PKPM_MAX_CONF_BASIS], dweight_modal[PKPM_MAX_CONF_BASIS];
  for (int q = 0; q < num_nodes; ++q) {
    dweight[q] = coef_fe * lam[q] / (coef_old + coef_fe * lam[q]) - coef_fe;
  }
  up->conf_to_modal(dweight, dweight_modal);

  for (int b = 0; b < num_blocks; ++b) {
    double *f_b = &f[b * num_phase_basis];
    up->conf_phase_mul_accumulate(1.0, dweight_modal, &f_fe[b * num_phase_basis], f_b);
    up->conf_phase_mul_accumulate(-1.0, dweight_modal, &f_old[b * num_phase_basis], f_b);
  }
}

/**
 * Sizes of the updater (shared by the host and device constructors); the kernels are not set.
 *
 * @param up Updater to fill.
 * @param inp Input parameters.
 */
void pkpm_stage_weights_setup(
  struct gkyl_pkpm_stage_weights *up, const struct gkyl_pkpm_stage_weights_inp *inp
);

/**
 * Create the updater with its kernels on the device.
 *
 * @param inp Input parameters defined in gkyl_pkpm_stage_weights_inp struct.
 * @return New updater pointer.
 */
struct gkyl_pkpm_stage_weights *gkyl_pkpm_stage_weights_cu_dev_inew(
  const struct gkyl_pkpm_stage_weights_inp *inp
);

/**
 * Device version of gkyl_pkpm_stage_weights_advance: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param phase_range Phase-space range to update.
 * @param coef_fe SSP-RK3 weight c_Y of the forward-Euler output (c_M = 1 - c_Y).
 * @param f_old State at the start of the step.
 * @param f_fe Forward-Euler output of the stage.
 * @param lam Temperature factor of the state behind f_fe at the nodes; on output, that of the
 *   combined state.
 * @param f The SSP-RK3 combination on input, the weighted combination on output.
 */
void gkyl_pkpm_stage_weights_advance_cu(
  const struct gkyl_pkpm_stage_weights *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, double coef_fe, const struct gkyl_array *f_old,
  const struct gkyl_array *f_fe, struct gkyl_array *lam, struct gkyl_array *f
);

/**
 * Device version of gkyl_pkpm_stage_weights_scale: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param temp_ratio Temperature before the implicit step over that after it, at the nodes.
 * @param lam Temperature factor at the nodes, updated in place.
 */
void gkyl_pkpm_stage_weights_scale_cu(
  const struct gkyl_pkpm_stage_weights *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *temp_ratio, struct gkyl_array *lam
);

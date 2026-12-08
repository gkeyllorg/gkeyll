#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_lbo_pkpm_nodal.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

// Object type
typedef struct gkyl_dg_updater_lbo_pkpm_nodal gkyl_dg_updater_lbo_pkpm_nodal;

// Input packaged as a struct
struct gkyl_dg_updater_lbo_pkpm_nodal_inp {
  const struct gkyl_rect_grid *phase_grid; // Phase-space grid.
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions (p=1 serendipity).
  const struct gkyl_basis *phase_basis; // Phase-space basis functions (p=1 x p=2 hybrid).
  const struct gkyl_range *conf_range; // Configuration-space range for indexing nu and prim_moms.
  const struct gkyl_range *vel_range; // Velocity-space range of the velocity map.
  const struct gkyl_vlasov_velocity_map
    *vel_map; // Velocity map of the normalized velocity (the identity map on a uniform grid).
  const struct gkyl_array *nu; // Collision frequency at the configuration-space nodes.
  const struct gkyl_array *prim_moms; // Nodal drift and thermal speed squared [u, vtsq] in w units.
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create a new updater for the Lenard-Bernstein (Dougherty) operator of the PKPM distributions,
 * the equation object gkyl_dg_lbo_pkpm_nodal (zero flux at the ends of the velocity grid). The
 * operator acts in the configuration-nodal, velocity-modal form (gkyl_dg_conf_nodal): the updater
 * converts the expansions of each cell and of its velocity neighbors to that form, applies the
 * terms of the equation object to them as gkyl_hyper_dg would, and converts the increment back,
 * so that no nodal copy of the distributions is stored.
 *
 * @param inp Input parameters defined in gkyl_dg_updater_lbo_pkpm_nodal_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_updater_lbo_pkpm_nodal *gkyl_dg_updater_lbo_pkpm_nodal_inew(
  const struct gkyl_dg_updater_lbo_pkpm_nodal_inp *inp
);

/**
 * Accumulate the operator onto rhs and its rate onto cflrate.
 *
 * @param up Updater.
 * @param update_rng Phase-space range on which to compute the update (its velocity extent is the
 *   velocity grid, with zero flux at its ends).
 * @param fin Input distributions (expansions in the phase basis, 8 blocks).
 * @param cflrate CFL rate in each cell, incremented.
 * @param rhs Right-hand side (expansions in the phase basis), incremented.
 */
void gkyl_dg_updater_lbo_pkpm_nodal_advance(
  struct gkyl_dg_updater_lbo_pkpm_nodal *up, const struct gkyl_range *update_rng,
  const struct gkyl_array *GKYL_RESTRICT fin, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
);

/**
 * Accumulate the operator onto rhs and its rate onto cflrate on NV-GPU. See the advance method
 * for documentation.
 *
 * @param up Updater.
 * @param update_rng Phase-space range on which to compute the update.
 * @param fin Input distributions (on the device).
 * @param cflrate CFL rate in each cell, incremented (on the device).
 * @param rhs Right-hand side, incremented (on the device).
 */
void gkyl_dg_updater_lbo_pkpm_nodal_advance_cu(
  struct gkyl_dg_updater_lbo_pkpm_nodal *up, const struct gkyl_range *update_rng,
  const struct gkyl_array *GKYL_RESTRICT fin, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_updater_lbo_pkpm_nodal_release(struct gkyl_dg_updater_lbo_pkpm_nodal *up);

#pragma once

#include <gkyl_hyper_dg.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_updater_gyrokinetic.h>

struct gkyl_dg_updater_gyrokinetic;

// Computes the RHS and CFL rate of the collisionless terms on update_rng (the contract of
// gkyl_dg_updater_gyrokinetic_advance).
typedef void (*dg_updater_gyrokinetic_advance_t)(
  const struct gkyl_dg_updater_gyrokinetic *up, const struct gkyl_range *update_rng,
  const struct gkyl_array *fin, struct gkyl_array *cflrate, struct gkyl_array *rhs
);

struct gkyl_dg_updater_gyrokinetic {
  bool use_gpu; // Boolean for if the update is performed on GPUs
  struct gkyl_dg_eqn *eqn_gyrokinetic; // Equation object
  struct gkyl_hyper_dg *up_gyrokinetic; // solvers for specific gyrokinetic equation
  struct gkyl_rect_grid grid; // Phase-space grid.
  // Zero-flux faces given to the hyper-DG solver: lower face of direction d at d, upper at d + pdim.
  int zero_flux_flags[2 * GKYL_MAX_DIM];
  dg_updater_gyrokinetic_advance_t advance; // The hyper-DG solver or a specialized device kernel.
  double gyrokinetic_tm; // total time spent in computing gyrokinetic equation
};

#ifdef GKYL_HAVE_CUDA
/**
 * Select the device RHS specialized for 3x2v p1 (serendipity configuration basis, hybrid phase
 * basis) of the electrostatic models with and without a toroidal field component: the hyper-DG
 * kernel (volume term, then the surface terms in x, y, z and vpar, with the zero-flux faces of
 * zero_flux_flags) with the generated kernels called directly and inlined, so no array lives in
 * local memory. The RHS agrees with the hyper-DG one to rounding (relative L2 below 1e-12 in the
 * unit test); whether it is bit for bit is checked by the GPU sweep. Returns NULL (use the hyper-DG
 * solver) for any other dimensionality, basis or collisionless type.
 *
 * @param cbasis Configuration-space basis
 * @param pbasis Phase-space basis
 * @param collless_type Type of collisionless terms
 * @return Specialized advance, or NULL
 */
dg_updater_gyrokinetic_advance_t gkyl_dg_updater_gyrokinetic_3x2v_select_cu(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis,
  enum gkyl_gk_collisionless_type collless_type
);
#endif

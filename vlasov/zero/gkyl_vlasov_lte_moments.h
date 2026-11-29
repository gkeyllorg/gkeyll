#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_eqn_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_velocity_map.h>

// Object type
typedef struct gkyl_vlasov_lte_moments gkyl_vlasov_lte_moments;

// input packaged as a struct
struct gkyl_vlasov_lte_moments_inp {
  const struct gkyl_rect_grid *phase_grid; // Phase-space grid on which to compute moments
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions
  const struct gkyl_basis *phase_basis; // Phase-space basis functions
  const struct gkyl_range *conf_range; // Configuration-space range
  const struct gkyl_range
    *conf_range_ext; // Extended configuration-space range (for internal memory allocations)
  const struct gkyl_range *vel_range; // Velocity-space range
  const struct gkyl_range *phase_range; // Phase-space range
  const struct gkyl_vlasov_velocity_map
    *vel_map; // Velocity-space mapping object. NULL => uniform velocity grid.
  enum gkyl_model_id
    model_id; // enum to determine what type of Vlasov model (e.g., non-relativistic vs. relativistic).
  enum gkyl_hamil_id
    hamil_id; // enum for the Hamiltonian representation (sparse/dense velocity-space or phase-space expansion).
  const struct gkyl_range *
    hamil_range; // Range for indexing Hamiltonian (either velocity-space range or full phase-space range).
  const struct gkyl_array *hamil; // Hamiltonian of the moments (the energy moment int H f).
  const struct gkyl_array
    *h_ij_inv; // Can-pb quantity: Inverse metric tensor (contravaraint components)
  bool
    use_extended_hamil_def; // bool to determine if we are using the extended canonical-pb hamiltonian
  const struct gkyl_array *
    background_flows; // Can-pb quantity: background flows A_i (covariant) of an extended Hamiltonian
  const struct gkyl_array *effective_potential; // Can-pb quantity: specified effective potential
  bool use_gpu; // bool for gpu useage
};

/**
 * Create new updater to compute the moments for the equivalent LTE (local thermodynamic equlibrium) 
 * distribution function (Maxwellian for non-relativistic/Maxwell-Juttner for relativistic)
 * Updater always returns (n, V_drift, T/m) where n and T/m are the stationary frame 
 * density and temperature/mass (the frame moving at velocity V_drift). The LTE distribution has
 * the five moments {int f, int p f, int H f} of f (p the velocity coordinate, H the Hamiltonian of
 * the moments); in relativity V_drift is the spatial four-velocity of the Landau frame. At
 * polynomial order 1 the moments are formed at each configuration-space Gauss-Legendre node.
 * 
 * @param inp Input parameters defined in gkyl_vlasov_lte_moments_inp struct.
 * @return New updater pointer.
 */
struct gkyl_vlasov_lte_moments *gkyl_vlasov_lte_moments_inew(
  const struct gkyl_vlasov_lte_moments_inp *inp
);

/**
 * Rescale a distribution function so that the stationary-frame density of its equivalent LTE
 * distribution matches the density of target LTE moments: f is multiplied by the ratio of the
 * target density to its own, formed at each configuration-space Gauss-Legendre node at polynomial
 * order 1 and by weak division at higher orders.
 *
 * @param lte_moms LTE moments updater
 * @param phase_local Phase-space range on which to rescale.
 * @param conf_local Configuration-space range on which to rescale.
 * @param moms_target Target LTE moments (n, V_drift, T/m); only n is used.
 * @param f Distribution function, rescaled in place.
 */
void gkyl_vlasov_lte_correct_density(
  struct gkyl_vlasov_lte_moments *lte_moms, const struct gkyl_range *phase_local,
  const struct gkyl_range *conf_local, const struct gkyl_array *moms_target, struct gkyl_array *f
);

/**
 * Compute the moments of an arbitrary distribution function for the equivalent 
 * LTE (local thermodynamic equlibrium) distribution function.
 * (Maxwellian for non-relativistic/Maxwell-Juttner for relativistic)
 * Computes (n, V_drift, T/m) where n and T/m are the stationary frame 
 * density and temperature/mass (the frame moving at velocity V_drift).
 *
 * @param lte_moms LTE moments updater
 * @param phase_local Phase-space range on which to compute moments.
 * @param conf_local Configuration-space range on which to compute moments.
 * @param fin Input distribution function
 * @param moms Output LTE moments (n, V_drift, T/m)
 */
void gkyl_vlasov_lte_moments_advance(
  struct gkyl_vlasov_lte_moments *lte_moms, const struct gkyl_range *phase_local,
  const struct gkyl_range *conf_local, const struct gkyl_array *fin, struct gkyl_array *moms
);

/**
 * Delete updater.
 *
 * @param lte_moms Updater to delete.
 */
void gkyl_vlasov_lte_moments_release(gkyl_vlasov_lte_moments *lte_moms);

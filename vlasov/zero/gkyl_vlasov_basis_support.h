#pragma once

#include <gkyl_basis.h>
#include <gkyl_eqn_type.h>

// The bases the kinetic species and the fields of the Vlasov solver have kernels for: one table
// per kind, by model or field, basis family and dimensions. An app checks its input against these
// once, before it builds a basis; the updaters select their kernels without a check of their own.

/**
 * Largest polynomial order of the phase-space basis of a kinetic species: every order from 1 to
 * it is supported (order 1 is the hybrid basis of the family: polynomial order 1 in
 * configuration space and 2 in velocity space).
 *
 * @param model_id Model of the species.
 * @param b_type Basis family, GKYL_BASIS_MODAL_SERENDIPITY or GKYL_BASIS_MODAL_TENSOR.
 * @param cdim Configuration-space dimensions.
 * @param vdim Velocity-space dimensions.
 * @return Largest supported polynomial order, 0 if the model has no basis of the family in these
 *   dimensions.
 */
int gkyl_vlasov_basis_support_species_max_order(
  enum gkyl_model_id model_id, enum gkyl_basis_type b_type, int cdim, int vdim
);

/**
 * Largest polynomial order of the configuration-space basis of a field: every order from 1 to it
 * is supported.
 *
 * @param field_id Field: Maxwell (GKYL_FIELD_E_B), GR Maxwell (GKYL_FIELD_GR_D_B) or Poisson
 *   (GKYL_FIELD_PHI).
 * @param b_type Basis family, GKYL_BASIS_MODAL_SERENDIPITY or GKYL_BASIS_MODAL_TENSOR.
 * @param cdim Configuration-space dimensions.
 * @return Largest supported polynomial order, 0 if the field has no basis of the family in these
 *   dimensions.
 */
int gkyl_vlasov_basis_support_field_max_order(
  enum gkyl_field_id field_id, enum gkyl_basis_type b_type, int cdim
);

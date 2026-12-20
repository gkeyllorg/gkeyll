#include <acutest.h>

#include <gkyl_basis.h>
#include <gkyl_vlasov_basis_support.h>

static const enum gkyl_model_id models[] = {GKYL_MODEL_DEFAULT,      GKYL_MODEL_SR,
                                            GKYL_MODEL_CANONICAL_PB, GKYL_MODEL_CANONICAL_PB_GR,
                                            GKYL_MODEL_TRIAD,        GKYL_MODEL_TRIAD_GR};
static const enum gkyl_basis_type families[] = {
  GKYL_BASIS_MODAL_SERENDIPITY, GKYL_BASIS_MODAL_TENSOR
};

static int
species_max(enum gkyl_model_id model_id, enum gkyl_basis_type b_type, int cdim, int vdim)
{
  return gkyl_vlasov_basis_support_species_max_order(model_id, b_type, cdim, vdim);
}

// The rules of the table of the kinetic species.
void
test_species_rules(void)
{
  enum gkyl_basis_type ser = GKYL_BASIS_MODAL_SERENDIPITY, ten = GKYL_BASIS_MODAL_TENSOR;
  for (int m = 0; m < 6; ++m) {
    enum gkyl_model_id model_id = models[m];
    bool is_flat = model_id == GKYL_MODEL_DEFAULT || model_id == GKYL_MODEL_SR;
    for (int f = 0; f < 2; ++f) {
      // Every model has the hybrid basis of both families in 1x1v to 1x3v, 2x2v, 2x3v and 3x3v.
      TEST_CHECK(species_max(model_id, families[f], 1, 1) >= 1);
      TEST_CHECK(species_max(model_id, families[f], 1, 2) >= 1);
      TEST_CHECK(species_max(model_id, families[f], 1, 3) >= 1);
      TEST_CHECK(species_max(model_id, families[f], 2, 2) >= 1);
      TEST_CHECK(species_max(model_id, families[f], 2, 3) >= 1);
      // 3x3v takes the hybrid bases only.
      TEST_CHECK(species_max(model_id, families[f], 3, 3) == 1);
      // 2x1v is a flat-space pair.
      TEST_CHECK((species_max(model_id, families[f], 2, 1) > 0) == is_flat);
      // No kernels for the other pairs, nor outside 1 to 3 dimensions.
      TEST_CHECK(species_max(model_id, families[f], 3, 1) == 0);
      TEST_CHECK(species_max(model_id, families[f], 3, 2) == 0);
      TEST_CHECK(species_max(model_id, families[f], 0, 1) == 0);
      TEST_CHECK(species_max(model_id, families[f], 1, 0) == 0);
      TEST_CHECK(species_max(model_id, families[f], 1, 4) == 0);
      TEST_CHECK(species_max(model_id, families[f], 4, 3) == 0);
    }
    // The models with a Hamiltonian of phase space or a triad take the tensor hybrid only.
    if (!is_flat) {
      for (int cdim = 1; cdim <= 3; ++cdim) {
        for (int vdim = 1; vdim <= 3; ++vdim) {
          TEST_CHECK(species_max(model_id, ten, cdim, vdim) <= 1);
          TEST_CHECK(species_max(model_id, ser, cdim, vdim) <= 2);
        }
      }
    }
    // Another family than the two of the table has no entry.
    TEST_CHECK(species_max(model_id, GKYL_BASIS_MODAL_GKHYBRID, 1, 1) == 0);
  }
  // Polynomial order 3 in the pairs with one velocity dimension, flat-space models.
  TEST_CHECK(species_max(GKYL_MODEL_DEFAULT, ser, 1, 1) == 3);
  TEST_CHECK(species_max(GKYL_MODEL_SR, ten, 2, 1) == 3);
  TEST_CHECK(species_max(GKYL_MODEL_DEFAULT, ser, 1, 2) == 2);
  TEST_CHECK(species_max(GKYL_MODEL_SR, ser, 2, 3) == 2);
  // In 2x3v the serendipity basis of order 2 is that of the velocity-space Hamiltonians.
  TEST_CHECK(species_max(GKYL_MODEL_TRIAD, ser, 2, 3) == 2);
  TEST_CHECK(species_max(GKYL_MODEL_TRIAD_GR, ser, 2, 3) == 1);
  TEST_CHECK(species_max(GKYL_MODEL_CANONICAL_PB, ser, 2, 3) == 1);
  TEST_CHECK(species_max(GKYL_MODEL_CANONICAL_PB_GR, ser, 2, 2) == 2);
}

// Every basis the table of the kinetic species supports can be built.
void
test_species_bases(void)
{
  for (int m = 0; m < 6; ++m) {
    for (int f = 0; f < 2; ++f) {
      bool is_ten = families[f] == GKYL_BASIS_MODAL_TENSOR;
      for (int cdim = 1; cdim <= 3; ++cdim) {
        for (int vdim = 1; vdim <= 3; ++vdim) {
          int max_order = species_max(models[m], families[f], cdim, vdim);
          for (int poly_order = 1; poly_order <= max_order; ++poly_order) {
            struct gkyl_basis conf_basis, phase_basis;
            if (is_ten) {
              gkyl_cart_modal_tensor(&conf_basis, cdim, poly_order);
            } else {
              gkyl_cart_modal_serendip(&conf_basis, cdim, poly_order);
            }
            if (poly_order == 1 && is_ten) {
              gkyl_cart_modal_tensor_hybrid(&phase_basis, cdim, vdim);
            } else if (poly_order == 1) {
              gkyl_cart_modal_ser_hybrid(&phase_basis, cdim, vdim);
            } else if (is_ten) {
              gkyl_cart_modal_tensor(&phase_basis, cdim + vdim, poly_order);
            } else {
              gkyl_cart_modal_serendip(&phase_basis, cdim + vdim, poly_order);
            }
            TEST_CHECK(conf_basis.num_basis > 0);
            TEST_CHECK(phase_basis.num_basis > conf_basis.num_basis);
            TEST_CHECK(phase_basis.ndim == cdim + vdim);
          }
        }
      }
    }
  }
}

// The rules of the table of the fields.
void
test_field_rules(void)
{
  enum gkyl_basis_type ser = GKYL_BASIS_MODAL_SERENDIPITY, ten = GKYL_BASIS_MODAL_TENSOR;
  for (int f = 0; f < 2; ++f) {
    // Maxwell, Newtonian and GR: polynomial order 1 to 3 in 1x and 2x, 1 and 2 in 3x.
    TEST_CHECK(gkyl_vlasov_basis_support_field_max_order(GKYL_FIELD_E_B, families[f], 1) == 3);
    TEST_CHECK(gkyl_vlasov_basis_support_field_max_order(GKYL_FIELD_E_B, families[f], 2) == 3);
    TEST_CHECK(gkyl_vlasov_basis_support_field_max_order(GKYL_FIELD_E_B, families[f], 3) == 2);
    TEST_CHECK(gkyl_vlasov_basis_support_field_max_order(GKYL_FIELD_GR_D_B, families[f], 2) == 3);
    TEST_CHECK(gkyl_vlasov_basis_support_field_max_order(GKYL_FIELD_GR_D_B, families[f], 3) == 2);
    // Poisson: 1x and 2x.
    TEST_CHECK(gkyl_vlasov_basis_support_field_max_order(GKYL_FIELD_PHI, families[f], 1) == 2);
    TEST_CHECK(gkyl_vlasov_basis_support_field_max_order(GKYL_FIELD_PHI, families[f], 3) == 0);
    // No field, no dimension.
    TEST_CHECK(gkyl_vlasov_basis_support_field_max_order(GKYL_FIELD_NULL, families[f], 1) == 0);
    TEST_CHECK(gkyl_vlasov_basis_support_field_max_order(GKYL_FIELD_E_B, families[f], 0) == 0);
    TEST_CHECK(gkyl_vlasov_basis_support_field_max_order(GKYL_FIELD_E_B, families[f], 4) == 0);
  }
  TEST_CHECK(gkyl_vlasov_basis_support_field_max_order(GKYL_FIELD_PHI, ser, 2) == 2);
  TEST_CHECK(gkyl_vlasov_basis_support_field_max_order(GKYL_FIELD_PHI, ten, 2) == 1);
  TEST_CHECK(
    gkyl_vlasov_basis_support_field_max_order(GKYL_FIELD_E_B, GKYL_BASIS_MODAL_GKHYBRID, 1) == 0
  );
}

TEST_LIST = {
  {"species_rules", test_species_rules},
  {"species_bases", test_species_bases},
  {"field_rules", test_field_rules},
  {NULL, NULL}
};

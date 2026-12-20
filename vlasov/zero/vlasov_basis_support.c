#include <gkyl_vlasov_basis_support.h>

// Number of dimension pairs with kernels, and the index of (cdim, vdim) among them (-1: none):
// 1x1v, 1x2v, 1x3v, 2x1v, 2x2v, 2x3v, 3x3v.
enum { VLASOV_BASIS_SUPPORT_NUM_DIMS = 7 };

static const int vlasov_basis_support_dims_index[4][4] =
  {{-1, -1, -1, -1}, {-1, 0, 1, 2}, {-1, 3, 4, 5}, {-1, -1, -1, 6}};

// The 2x3v tensor kernels of polynomial order 2 are an optional build set (./configure --help).
#ifdef GKYL_BUILD_VLASOV_TEN_2X3V_P2
#define VLASOV_BASIS_SUPPORT_TEN_2X3V 2
#else
#define VLASOV_BASIS_SUPPORT_TEN_2X3V 1
#endif

// Largest polynomial order per dimension pair, serendipity family then tensor family.
struct vlasov_basis_support_row {
  int ser[VLASOV_BASIS_SUPPORT_NUM_DIMS];
  int ten[VLASOV_BASIS_SUPPORT_NUM_DIMS];
};

// Flat-space models: GKYL_MODEL_DEFAULT and GKYL_MODEL_SR.
static const struct vlasov_basis_support_row vlasov_basis_support_flat = {
  .ser = {3, 2, 2, 3, 2, 2, 1},
  .ten = {3, 2, 2, 3, 2, VLASOV_BASIS_SUPPORT_TEN_2X3V, 1},
};

// Canonical Poisson-bracket models: GKYL_MODEL_CANONICAL_PB and GKYL_MODEL_CANONICAL_PB_GR, and
// the triad model of a spacetime, GKYL_MODEL_TRIAD_GR.
static const struct vlasov_basis_support_row vlasov_basis_support_phase_hamil = {
  .ser = {2, 2, 2, 0, 2, 1, 1},
  .ten = {1, 1, 1, 0, 1, 1, 1},
};

// Triad model with a velocity-space Hamiltonian: GKYL_MODEL_TRIAD.
static const struct vlasov_basis_support_row vlasov_basis_support_triad = {
  .ser = {2, 2, 2, 0, 2, 2, 1},
  .ten = {1, 1, 1, 0, 1, 1, 1},
};

int
gkyl_vlasov_basis_support_species_max_order(
  enum gkyl_model_id model_id, enum gkyl_basis_type b_type, int cdim, int vdim
)
{
  if (cdim < 1 || cdim > 3 || vdim < 1 || vdim > 3) {
    return 0;
  }
  int dims_index = vlasov_basis_support_dims_index[cdim][vdim];
  if (dims_index < 0) {
    return 0;
  }
  const struct vlasov_basis_support_row *row = 0;
  switch (model_id) {
    case GKYL_MODEL_DEFAULT:
    case GKYL_MODEL_SR:
      row = &vlasov_basis_support_flat;
      break;
    case GKYL_MODEL_CANONICAL_PB:
    case GKYL_MODEL_CANONICAL_PB_GR:
    case GKYL_MODEL_TRIAD_GR:
      row = &vlasov_basis_support_phase_hamil;
      break;
    case GKYL_MODEL_TRIAD:
      row = &vlasov_basis_support_triad;
      break;
  }
  if (!row) {
    return 0;
  }
  if (b_type == GKYL_BASIS_MODAL_SERENDIPITY) {
    return row->ser[dims_index];
  }
  if (b_type == GKYL_BASIS_MODAL_TENSOR) {
    return row->ten[dims_index];
  }
  return 0;
}

int
gkyl_vlasov_basis_support_field_max_order(
  enum gkyl_field_id field_id, enum gkyl_basis_type b_type, int cdim
)
{
  if (cdim < 1 || cdim > 3) {
    return 0;
  }
  bool is_ser = b_type == GKYL_BASIS_MODAL_SERENDIPITY, is_ten = b_type == GKYL_BASIS_MODAL_TENSOR;
  if (!is_ser && !is_ten) {
    return 0;
  }
  switch (field_id) {
    case GKYL_FIELD_E_B:
    case GKYL_FIELD_GR_D_B:
      return cdim == 3 ? 2 : 3;
    case GKYL_FIELD_PHI:
      // The finite-element Poisson solver: 1x and 2x; its tensor basis of order 2 in 1x only.
      if (cdim == 3) {
        return 0;
      }
      return (is_ten && cdim == 2) ? 1 : 2;
    case GKYL_FIELD_NULL:
      break;
  }
  return 0;
}

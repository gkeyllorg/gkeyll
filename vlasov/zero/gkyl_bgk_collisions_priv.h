#include <gkyl_bgk_collisions.h>

// Host-side conf*phase multiply kernel type and selector. Kept out of this header so a CPU-only
// syntax check of bgk_collisions.c does not need the generated kernel include directories.
typedef void (*bgk_mul_op_t)(const double *f, const double *g, double *fg);

bgk_mul_op_t gkyl_bgk_collisions_mul_op(
  enum gkyl_basis_type b_type, int cdim, int vdim, int poly_order
);

struct gkyl_bgk_collisions {
  unsigned cdim; // Configuration-space dimension.
  unsigned vdim; // Velocity-space dimension.
  unsigned cnum_basis; // Number of conf-space basis functions.
  unsigned pnum_basis; // Number of phase-space basis functions.
  unsigned poly_order; // Polynomial order of the basis.
  enum gkyl_basis_type pb_type; // Phase basis type.

  double cellav_fac; // Multiply 0-th DG coeff by this to get the cell avg.

  bgk_mul_op_t mul_op; // Conf*phase bin_op multiplication kernel.

  bool use_gpu;
};

void gkyl_bgk_collisions_correct_nu_cu(
  const gkyl_bgk_collisions *up, const struct gkyl_range *crange, const struct gkyl_array *marr,
  const struct gkyl_array *nu_input, struct gkyl_array *actual_nu
);

void gkyl_bgk_collisions_advance_cu(
  const gkyl_bgk_collisions *up, const struct gkyl_range *crange, const struct gkyl_range *prange,
  const struct gkyl_array *nu, const struct gkyl_array *nufM, const struct gkyl_array *fin,
  bool implicit_step, double dt, struct gkyl_array *out, struct gkyl_array *cflfreq
);

// Non-RDC fast path (vlasov/zero/bgk_collisions_fast_cu.cu). Covers non-aliased outputs for
// hybrid p=1 (cdim+vdim<=5), serendipity p=1 (all) / p=2 (1x3v, 2x3v), and GK hybrid p=1
// (1x1v, 1x2v, 2x2v, 3x2v); all other GPU configurations use the generic device kernel above.
bool gkyl_bgk_collisions_fast_supported(
  enum gkyl_basis_type b_type, unsigned cdim, unsigned vdim, unsigned poly_order
);

void gkyl_bgk_collisions_advance_fast_cu(
  enum gkyl_basis_type b_type, unsigned cdim, unsigned vdim, double cellav_fac,
  const struct gkyl_range *crange, const struct gkyl_range *prange, const struct gkyl_array *nu,
  const struct gkyl_array *nufM, const struct gkyl_array *fin, bool implicit_step, double dt,
  struct gkyl_array *out, struct gkyl_array *cflfreq
);

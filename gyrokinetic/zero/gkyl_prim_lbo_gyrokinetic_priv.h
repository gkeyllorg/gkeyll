// Private header: not for direct use
#pragma once

#include <gkyl_prim_lbo_type.h>
#include <gkyl_prim_lbo_gyrokinetic_kernels.h>
#include <gkyl_mat.h>
#include <gkyl_util.h>

typedef void (*gyrokinetic_self_prim_t)(
  struct gkyl_mat *A, struct gkyl_mat *rhs, const double *moms, const double *boundary_corrections,
  const double *nu
);

typedef void (*gyrokinetic_cross_prim_t)(
  struct gkyl_mat *A, struct gkyl_mat *rhs, const double *alpha_E, const double m_self,
  const double *moms_self, const double *prim_moms_self, const double m_other,
  const double *moms_other, const double *prim_moms_other, const double *boundary_corrections,
  const double *nu
);

// for use in kernel tables
typedef struct {
  gyrokinetic_self_prim_t kernels[3];
} gkyl_prim_lbo_gyrokinetic_kern_list;
typedef struct {
  gyrokinetic_cross_prim_t kernels[3];
} gkyl_prim_lbo_gyrokinetic_cross_kern_list;

//
// Serendipity basis kernels
//

// self primitive moment kernel list
GKYL_CU_D static const gkyl_prim_lbo_gyrokinetic_kern_list ser_self_prim_kernels[] = {
  // 1x kernels
  {NULL, gyrokinetic_self_prim_moments_1x1v_ser_p1, gyrokinetic_self_prim_moments_1x1v_ser_p2}, // 0
  {NULL, gyrokinetic_self_prim_moments_1x2v_ser_p1, gyrokinetic_self_prim_moments_1x2v_ser_p2}, // 1
  // 2x kernels
  {NULL, gyrokinetic_self_prim_moments_2x2v_ser_p1, gyrokinetic_self_prim_moments_2x2v_ser_p2}, // 2
  // 3x kernels
  {NULL, gyrokinetic_self_prim_moments_3x2v_ser_p1, gyrokinetic_self_prim_moments_3x2v_ser_p2} // 3
};

// cross primitive moment kernel list
GKYL_CU_D static const gkyl_prim_lbo_gyrokinetic_cross_kern_list ser_cross_prim_kernels[] = {
  // 1x kernels
  {NULL, gyrokinetic_cross_prim_moments_1x1v_ser_p1, gyrokinetic_cross_prim_moments_1x1v_ser_p2
  }, // 0
  {NULL, gyrokinetic_cross_prim_moments_1x2v_ser_p1, gyrokinetic_cross_prim_moments_1x2v_ser_p2
  }, // 1
  // 2x kernels
  {NULL, gyrokinetic_cross_prim_moments_2x2v_ser_p1, gyrokinetic_cross_prim_moments_2x2v_ser_p2
  }, // 2
  // 3x kernels
  {NULL, gyrokinetic_cross_prim_moments_3x2v_ser_p1, gyrokinetic_cross_prim_moments_3x2v_ser_p2
  } // 3
};

struct prim_lbo_type_gyrokinetic {
  struct gkyl_prim_lbo_type prim; // Base object
  gyrokinetic_self_prim_t self_prim; // Self-primitive moments kernel
  gyrokinetic_cross_prim_t cross_prim; // Cross-primitive moments kernels
};

/**
 * Free primitive moment object.
 *
 * @param ref Reference counter for primitive moment to free
 */
void prim_lbo_gyrokinetic_free(const struct gkyl_ref_count *ref);

GKYL_CU_D static void
self_prim(
  const struct gkyl_prim_lbo_type *prim, struct gkyl_mat *A, struct gkyl_mat *rhs, const int *idx,
  const double *moms, const double *boundary_corrections, const double *nu
)
{
  struct prim_lbo_type_gyrokinetic *prim_gyrokinetic =
    container_of(prim, struct prim_lbo_type_gyrokinetic, prim);

  return prim_gyrokinetic->self_prim(A, rhs, moms, boundary_corrections, nu);
}

GKYL_CU_D static void
cross_prim(
  const struct gkyl_prim_lbo_type *prim, struct gkyl_mat *A, struct gkyl_mat *rhs, const int *idx,
  const double *alpha_E, const double m_self, const double *moms_self, const double *prim_moms_self,
  const double m_other, const double *moms_other, const double *prim_moms_other,
  const double *boundary_corrections, const double *nu
)
{
  struct prim_lbo_type_gyrokinetic *prim_gyrokinetic =
    container_of(prim, struct prim_lbo_type_gyrokinetic, prim);

  return prim_gyrokinetic->cross_prim(
    A, rhs, alpha_E, m_self, moms_self, prim_moms_self, m_other, moms_other, prim_moms_other,
    boundary_corrections, nu
  );
}

#ifdef GKYL_HAVE_CUDA

/**
 * Create a gyrokinetic Lenard-Bernstein collision primitive moment object
 * for self- and cross-species calculations on the GPU.
 *
 * @param cbasis Configuration-space basis object.
 * @param pbasis Phase-space basis object.
 * @return Host-side primitive moment object with a device counterpart;
 *   release with gkyl_prim_lbo_type_release.
 */
struct gkyl_prim_lbo_type *gkyl_prim_lbo_gyrokinetic_cu_dev_new(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis
);

/**
 * Create a gyrokinetic Lenard-Bernstein collision primitive moment object
 * on the GPU without a phase-space basis, allowing fluid collision partners.
 *
 * @param cbasis Configuration-space basis object.
 * @param vdim Number of gyrokinetic velocity coordinates (1 for v_parallel,
 *   2 for v_parallel and mu).
 * @param num_phase Number of phase-space basis functions; use 0 for fluid species.
 * @return Host-side primitive moment object with a device counterpart;
 *   release with gkyl_prim_lbo_type_release.
 */
struct gkyl_prim_lbo_type *gkyl_prim_lbo_gyrokinetic_cu_dev_new_with_vdim(
  const struct gkyl_basis *cbasis, int vdim, int num_phase
);

struct gkyl_prim_lbo_calc;
struct gkyl_prim_lbo_cross_calc;

/**
 * Give a GPU self-primitive-moment updater of a gyrokinetic type the single-warp LU advance of its
 * basis (serendipity, N = 2 * num_config <= 32: 1x1v-2x2v p1/p2 and 3x2v p1); other bases keep the
 * generic advance.
 *
 * @param calc Updater from gkyl_prim_lbo_calc_new with a gyrokinetic type and use_gpu
 */
void prim_lbo_gyrokinetic_calc_set_advance_cu(struct gkyl_prim_lbo_calc *calc);

/**
 * Same as prim_lbo_gyrokinetic_calc_set_advance_cu, for a cross-primitive-moment updater.
 *
 * @param calc Updater from gkyl_prim_lbo_cross_calc_new with a gyrokinetic type and use_gpu
 */
void prim_lbo_gyrokinetic_cross_calc_set_advance_cu(struct gkyl_prim_lbo_cross_calc *calc);

EXTERN_C_BEG

/**
 * Positive activation probes for the zero-spill GPU gyrokinetic primitive-moment paths:
 * - self_has_fast_cu: true for 1x1v, 1x2v, 2x2v and 3x2v serendipity/gkhyb p=1,2 (1x1v..3x2v p1
 *   and 1x1v..2x2v p2 via single-warp LU; 3x2v p2 via 4-part non-RDC batched LU with 0 B stack
 *   and 0 B spill).
 * - cross_has_fast_cu: true for 1x1v, 1x2v, 2x2v p=1,2 and 3x2v p=1; false for 3x2v p=2 because
 *   even a single energy-RHS entry of gyrokinetic_cross_prim_moments_3x2v_ser_p2.c requires >255
 *   registers (168 B spill on sm_80, 200 B on sm_120) and stays on the stock generic fallback.
 * - has_fast_cu: true iff both self and cross run on zero-spill direct paths.
 */
bool gkyl_prim_lbo_gyrokinetic_has_fast_cu(int cdim, int vdim, int poly_order);
bool gkyl_prim_lbo_gyrokinetic_self_has_fast_cu(int cdim, int vdim, int poly_order);
bool gkyl_prim_lbo_gyrokinetic_cross_has_fast_cu(int cdim, int vdim, int poly_order);

/**
 * Direct 3x2v p=2 self primitive moments (N = 40, too wide for the single-warp LU): 5-part
 * canonical set kernels (0 B stack / 0 B spill), batched LU, solution copy. Installed by
 * prim_lbo_gyrokinetic_calc_set_advance_cu.
 */
void gkyl_prim_lbo_gyrokinetic_self_3x2v_p2_advance_cu(
  struct gkyl_prim_lbo_calc *calc, const struct gkyl_range *conf_rng, const struct gkyl_array *moms,
  const struct gkyl_array *boundary_corrections, const struct gkyl_array *nu,
  struct gkyl_array *prim_moms_out
);

EXTERN_C_END
#endif

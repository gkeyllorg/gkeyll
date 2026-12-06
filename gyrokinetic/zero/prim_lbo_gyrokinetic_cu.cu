/* -*- c++ -*- */

#include <assert.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_prim_lbo_calc_priv.h>
#include <gkyl_prim_lbo_cross_calc_priv.h>
#include <gkyl_prim_lbo_gyrokinetic.h>
#include <gkyl_prim_lbo_gyrokinetic_priv.h>
#include <gkyl_util.h>
}

// The generated self- and cross-primitive-moment kernels of the gyrokinetic types with
// N = 2 * num_config <= 32 that are inlined whole, compiled into this translation unit so that the
// warp-LU kernels inline them (a call into their own translation unit is an ABI call with a stack
// frame). GKYL_CU_DH is redefined only around the includes. The headers the generated files include
// (gkyl_prim_lbo_gyrokinetic_kernels.h, gkyl_mat.h) must already be included at global scope
// (above, through gkyl_prim_lbo_gyrokinetic_priv.h), so that #pragma once keeps them out of the
// namespaces.
namespace prim_lbo_gyrokinetic_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/lbo_gyrokinetic/gyrokinetic_self_prim_moments_1x1v_ser_p1.c"
#include "../ker/lbo_gyrokinetic/gyrokinetic_self_prim_moments_1x1v_ser_p2.c"
#include "../ker/lbo_gyrokinetic/gyrokinetic_self_prim_moments_1x2v_ser_p1.c"
#include "../ker/lbo_gyrokinetic/gyrokinetic_self_prim_moments_1x2v_ser_p2.c"
#include "../ker/lbo_gyrokinetic/gyrokinetic_self_prim_moments_2x2v_ser_p1.c"
#include "../ker/lbo_gyrokinetic/gyrokinetic_self_prim_moments_2x2v_ser_p2.c"
#include "../ker/lbo_gyrokinetic/gyrokinetic_self_prim_moments_3x2v_ser_p1.c"
#include "../ker/lbo_gyrokinetic/gyrokinetic_cross_prim_moments_1x1v_ser_p1.c"
#include "../ker/lbo_gyrokinetic/gyrokinetic_cross_prim_moments_1x1v_ser_p2.c"
#include "../ker/lbo_gyrokinetic/gyrokinetic_cross_prim_moments_1x2v_ser_p1.c"
#include "../ker/lbo_gyrokinetic/gyrokinetic_cross_prim_moments_1x2v_ser_p2.c"
#include "../ker/lbo_gyrokinetic/gyrokinetic_cross_prim_moments_2x2v_ser_p1.c"
#include "../ker/lbo_gyrokinetic/gyrokinetic_cross_prim_moments_3x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace prim_lbo_gyrokinetic_inl

// The 2x2v ser p2 cross kernel spills when inlined whole (88 bytes of stack on sm_120), so it is
// inlined in PRIM_LBO_CROSS_CALC_CU_PARTS(1) = 4 parts (see gkyl_prim_lbo_cross_calc_priv.h). Its
// two loops over the velocity component have one trip, which the compiler unrolls, so the row and
// column of every gkyl_mat_set are constants. The macros are defined only around each include.
namespace prim_lbo_gyrokinetic_cross_2x2v_p2_part0
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#define gkyl_mat_set(mat, r, c, val) \
  prim_lbo_cross_calc_cu_part_set<8, 1, 0>(PRIM_LBO_CROSS_CALC_CU_TAG_##mat, mat, r, c, val)
#include "../ker/lbo_gyrokinetic/gyrokinetic_cross_prim_moments_2x2v_ser_p2.c"
#undef gkyl_mat_set
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace prim_lbo_gyrokinetic_cross_2x2v_p2_part0

namespace prim_lbo_gyrokinetic_cross_2x2v_p2_part1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#define gkyl_mat_set(mat, r, c, val) \
  prim_lbo_cross_calc_cu_part_set<8, 1, 1>(PRIM_LBO_CROSS_CALC_CU_TAG_##mat, mat, r, c, val)
#include "../ker/lbo_gyrokinetic/gyrokinetic_cross_prim_moments_2x2v_ser_p2.c"
#undef gkyl_mat_set
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace prim_lbo_gyrokinetic_cross_2x2v_p2_part1

namespace prim_lbo_gyrokinetic_cross_2x2v_p2_part2
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#define gkyl_mat_set(mat, r, c, val) \
  prim_lbo_cross_calc_cu_part_set<8, 1, 2>(PRIM_LBO_CROSS_CALC_CU_TAG_##mat, mat, r, c, val)
#include "../ker/lbo_gyrokinetic/gyrokinetic_cross_prim_moments_2x2v_ser_p2.c"
#undef gkyl_mat_set
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace prim_lbo_gyrokinetic_cross_2x2v_p2_part2

namespace prim_lbo_gyrokinetic_cross_2x2v_p2_part3
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#define gkyl_mat_set(mat, r, c, val) \
  prim_lbo_cross_calc_cu_part_set<8, 1, 3>(PRIM_LBO_CROSS_CALC_CU_TAG_##mat, mat, r, c, val)
#include "../ker/lbo_gyrokinetic/gyrokinetic_cross_prim_moments_2x2v_ser_p2.c"
#undef gkyl_mat_set
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace prim_lbo_gyrokinetic_cross_2x2v_p2_part3

// Part `part` (0 to 3) of the 2x2v ser p2 cross set.
__device__ __forceinline__ static void
prim_lbo_gyrokinetic_cross_2x2v_ser_p2_parts(
  int part, struct gkyl_mat *A, struct gkyl_mat *rhs, const double *alpha_E, double self_m,
  const double *self_moms, const double *self_prim_moms, double other_m, const double *other_moms,
  const double *other_prim_moms, const double *boundary_corrections, const double *nu
)
{
  switch (part) {
    case 0:
      prim_lbo_gyrokinetic_cross_2x2v_p2_part0::gyrokinetic_cross_prim_moments_2x2v_ser_p2(
        A, rhs, alpha_E, self_m, self_moms, self_prim_moms, other_m, other_moms, other_prim_moms,
        boundary_corrections, nu
      );
      break;
    case 1:
      prim_lbo_gyrokinetic_cross_2x2v_p2_part1::gyrokinetic_cross_prim_moments_2x2v_ser_p2(
        A, rhs, alpha_E, self_m, self_moms, self_prim_moms, other_m, other_moms, other_prim_moms,
        boundary_corrections, nu
      );
      break;
    case 2:
      prim_lbo_gyrokinetic_cross_2x2v_p2_part2::gyrokinetic_cross_prim_moments_2x2v_ser_p2(
        A, rhs, alpha_E, self_m, self_moms, self_prim_moms, other_m, other_moms, other_prim_moms,
        boundary_corrections, nu
      );
      break;
    case 3:
      prim_lbo_gyrokinetic_cross_2x2v_p2_part3::gyrokinetic_cross_prim_moments_2x2v_ser_p2(
        A, rhs, alpha_E, self_m, self_moms, self_prim_moms, other_m, other_moms, other_prim_moms,
        boundary_corrections, nu
      );
      break;
  }
}

__global__ static void
gkyl_prim_lbo_gyrokinetic_set_cu_dev_ptrs(
  struct prim_lbo_type_gyrokinetic *prim_gyrokinetic, int cdim, int vdim, int poly_order,
  enum gkyl_basis_type b_type
)
{
  int pdim = cdim + vdim;

  prim_gyrokinetic->prim.self_prim = self_prim;
  prim_gyrokinetic->prim.cross_prim = cross_prim;

  // choose kernel tables based on basis-function type
  const gkyl_prim_lbo_gyrokinetic_kern_list *self_prim_kernels;
  const gkyl_prim_lbo_gyrokinetic_cross_kern_list *cross_prim_kernels;

  switch (b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      self_prim_kernels = ser_self_prim_kernels;
      cross_prim_kernels = ser_cross_prim_kernels;
      break;

    default:
      assert(false);
      break;
  }

  prim_gyrokinetic->self_prim = self_prim_kernels[pdim - 2].kernels[poly_order];
  prim_gyrokinetic->cross_prim = cross_prim_kernels[pdim - 2].kernels[poly_order];
}

struct gkyl_prim_lbo_type *
gkyl_prim_lbo_gyrokinetic_cu_dev_new_with_vdim(
  const struct gkyl_basis *cbasis, int vdim, int num_phase
)
{
  struct prim_lbo_type_gyrokinetic *prim_gyrokinetic =
    (struct prim_lbo_type_gyrokinetic *)gkyl_malloc(sizeof(struct prim_lbo_type_gyrokinetic));

  int cdim = prim_gyrokinetic->prim.cdim = cbasis->ndim;
  int pdim = prim_gyrokinetic->prim.pdim = cdim + vdim;
  int poly_order = prim_gyrokinetic->prim.poly_order = cbasis->poly_order;
  prim_gyrokinetic->prim.num_config = cbasis->num_basis;
  prim_gyrokinetic->prim.num_phase = num_phase;
  prim_gyrokinetic->prim.udim = 1;

  prim_gyrokinetic->prim.flag = 0;
  GKYL_SET_CU_ALLOC(prim_gyrokinetic->prim.flag);
  prim_gyrokinetic->prim.ref_count = gkyl_ref_count_init(prim_lbo_gyrokinetic_free);

  // copy the host struct to device struct
  struct prim_lbo_type_gyrokinetic *prim_gyrokinetic_cu =
    (struct prim_lbo_type_gyrokinetic *)gkyl_cu_malloc(sizeof(struct prim_lbo_type_gyrokinetic));
  gkyl_cu_memcpy(
    prim_gyrokinetic_cu, prim_gyrokinetic, sizeof(struct prim_lbo_type_gyrokinetic),
    GKYL_CU_MEMCPY_H2D
  );

  gkyl_prim_lbo_gyrokinetic_set_cu_dev_ptrs<<<1, 1, 0, gkyl_cu_active_stream()>>>(
    prim_gyrokinetic_cu, cdim, vdim, poly_order, cbasis->b_type
  );

  prim_gyrokinetic->prim.on_dev = &prim_gyrokinetic_cu->prim;

  return &prim_gyrokinetic->prim;
}

struct gkyl_prim_lbo_type *
gkyl_prim_lbo_gyrokinetic_cu_dev_new(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis
)
{
  assert(cbasis->poly_order == pbasis->poly_order);
  return gkyl_prim_lbo_gyrokinetic_cu_dev_new_with_vdim(
    cbasis, pbasis->ndim - cbasis->ndim, pbasis->num_basis
  );
}

// Single-warp LU advances of the gyrokinetic types of each serendipity basis with N <= 32.
static const struct {
  int cdim, vdim, poly_order;
  prim_lbo_calc_advance_cu_t advance_cu;
} prim_lbo_gyrokinetic_calc_warp_lu_advance[] = {
  {1, 1, 1,
   prim_lbo_calc_advance_warp_lu_cu<
     1, 4, 1,
     prim_lbo_calc_cu_self_whole<
       prim_lbo_gyrokinetic_inl::gyrokinetic_self_prim_moments_1x1v_ser_p1>>},
  {1, 1, 2,
   prim_lbo_calc_advance_warp_lu_cu<
     1, 6, 1,
     prim_lbo_calc_cu_self_whole<
       prim_lbo_gyrokinetic_inl::gyrokinetic_self_prim_moments_1x1v_ser_p2>>},
  {1, 2, 1,
   prim_lbo_calc_advance_warp_lu_cu<
     1, 4, 1,
     prim_lbo_calc_cu_self_whole<
       prim_lbo_gyrokinetic_inl::gyrokinetic_self_prim_moments_1x2v_ser_p1>>},
  {1, 2, 2,
   prim_lbo_calc_advance_warp_lu_cu<
     1, 6, 1,
     prim_lbo_calc_cu_self_whole<
       prim_lbo_gyrokinetic_inl::gyrokinetic_self_prim_moments_1x2v_ser_p2>>},
  {2, 2, 1,
   prim_lbo_calc_advance_warp_lu_cu<
     2, 8, 1,
     prim_lbo_calc_cu_self_whole<
       prim_lbo_gyrokinetic_inl::gyrokinetic_self_prim_moments_2x2v_ser_p1>>},
  {2, 2, 2,
   prim_lbo_calc_advance_warp_lu_cu<
     2, 16, 1,
     prim_lbo_calc_cu_self_whole<
       prim_lbo_gyrokinetic_inl::gyrokinetic_self_prim_moments_2x2v_ser_p2>>},
  {3, 2, 1,
   prim_lbo_calc_advance_warp_lu_cu<
     3, 16, 1,
     prim_lbo_calc_cu_self_whole<prim_lbo_gyrokinetic_inl::gyrokinetic_self_prim_moments_3x2v_ser_p1>>}
};

static const struct {
  int cdim, vdim, poly_order;
  prim_lbo_cross_calc_advance_cu_t advance_cu;
} prim_lbo_gyrokinetic_cross_calc_warp_lu_advance[] = {
  {1, 1, 1,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     1, 4, 1,
     prim_lbo_cross_calc_cu_whole<
       prim_lbo_gyrokinetic_inl::gyrokinetic_cross_prim_moments_1x1v_ser_p1>>},
  {1, 1, 2,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     1, 6, 1,
     prim_lbo_cross_calc_cu_whole<
       prim_lbo_gyrokinetic_inl::gyrokinetic_cross_prim_moments_1x1v_ser_p2>>},
  {1, 2, 1,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     1, 4, 1,
     prim_lbo_cross_calc_cu_whole<
       prim_lbo_gyrokinetic_inl::gyrokinetic_cross_prim_moments_1x2v_ser_p1>>},
  {1, 2, 2,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     1, 6, 1,
     prim_lbo_cross_calc_cu_whole<
       prim_lbo_gyrokinetic_inl::gyrokinetic_cross_prim_moments_1x2v_ser_p2>>},
  {2, 2, 1,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     2, 8, 1,
     prim_lbo_cross_calc_cu_whole<
       prim_lbo_gyrokinetic_inl::gyrokinetic_cross_prim_moments_2x2v_ser_p1>>},
  {2, 2, 2,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     2, 16, PRIM_LBO_CROSS_CALC_CU_PARTS(1), prim_lbo_gyrokinetic_cross_2x2v_ser_p2_parts>},
  {3, 2, 1,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     3, 16, 1,
     prim_lbo_cross_calc_cu_whole<
       prim_lbo_gyrokinetic_inl::gyrokinetic_cross_prim_moments_3x2v_ser_p1>>}
};

void
prim_lbo_gyrokinetic_calc_set_advance_cu(struct gkyl_prim_lbo_calc *calc)
{
  const struct gkyl_prim_lbo_type *prim = calc->prim;
  for (size_t i = 0; i < sizeof(prim_lbo_gyrokinetic_calc_warp_lu_advance) /
                           sizeof(prim_lbo_gyrokinetic_calc_warp_lu_advance[0]);
       ++i) {
    if (prim_lbo_gyrokinetic_calc_warp_lu_advance[i].cdim == prim->cdim &&
        prim_lbo_gyrokinetic_calc_warp_lu_advance[i].vdim == prim->pdim - prim->cdim &&
        prim_lbo_gyrokinetic_calc_warp_lu_advance[i].poly_order == prim->poly_order) {
      calc->advance_cu = prim_lbo_gyrokinetic_calc_warp_lu_advance[i].advance_cu;
    }
  }
  // 3x2v p=2 is N=40, too wide for one warp; it uses the 5-part direct batched-LU path in
  // gk_p2_deflate_fast_cu.cu (0 B stack / 0 B spill).
  if (prim->cdim == 3 && prim->pdim - prim->cdim == 2 && prim->poly_order == 2 &&
      prim->num_config == 20) {
    calc->advance_cu = gkyl_prim_lbo_gyrokinetic_self_3x2v_p2_advance_cu;
  }
}

void
prim_lbo_gyrokinetic_cross_calc_set_advance_cu(struct gkyl_prim_lbo_cross_calc *calc)
{
  const struct gkyl_prim_lbo_type *prim = calc->prim;
  for (size_t i = 0; i < sizeof(prim_lbo_gyrokinetic_cross_calc_warp_lu_advance) /
                           sizeof(prim_lbo_gyrokinetic_cross_calc_warp_lu_advance[0]);
       ++i) {
    if (prim_lbo_gyrokinetic_cross_calc_warp_lu_advance[i].cdim == prim->cdim &&
        prim_lbo_gyrokinetic_cross_calc_warp_lu_advance[i].vdim == prim->pdim - prim->cdim &&
        prim_lbo_gyrokinetic_cross_calc_warp_lu_advance[i].poly_order == prim->poly_order) {
      calc->advance_cu = prim_lbo_gyrokinetic_cross_calc_warp_lu_advance[i].advance_cu;
    }
  }
  // 3x2v p=2 cross stays on the generic batched-LU fallback: even a single enRHS entry of
  // gyrokinetic_cross_prim_moments_3x2v_ser_p2.c exceeds 255 registers and spills (168 B sm_80,
  // 200 B sm_120).
}

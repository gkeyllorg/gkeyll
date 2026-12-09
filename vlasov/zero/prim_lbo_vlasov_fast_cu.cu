/* -*- c++ -*- */

// Self-contained non-RDC CUDA fast path for the Vlasov LBO primitive moments
// (gkyl_prim_lbo_calc / gkyl_prim_lbo_cross_calc).
//
// This translation unit is compiled with -rdc=false. The stock CUDA advance
// assembles each cell's system through up->prim->self_prim(...), an indirect
// device call, and solves it with a batched LU. ptxas has to give every
// possible callee an ABI frame, which is where the 20,664 B (self) and 7,896 B
// (cross) stack jumps come from. Here the generated p=1 (1x1v..3x3v) and
// serendipity p=2 (1x1v..1x3v) Vlasov kernels with N = num_config * (udim + 1)
// <= 32 are inlined whole, and each cell's system is assembled and solved by
// one warp with the single-launch warp-LU machinery of
// gkyl_prim_lbo_calc_priv.h / gkyl_prim_lbo_cross_calc_priv.h. No device
// function pointer is called, so STACK:0 LOCAL:0 holds on sm_80 and sm_120.

#include <assert.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_prim_lbo_calc_priv.h>
#include <gkyl_prim_lbo_cross_calc_priv.h>
#include <gkyl_prim_lbo_type.h>
#include <gkyl_prim_lbo_vlasov.h>
#include <gkyl_prim_lbo_vlasov_kernels.h>
#include <gkyl_util.h>
}

namespace prim_lbo_vlasov_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/lbo_vlasov/vlasov_self_prim_moments_1x1v_tensor_p1.c"
#include "../ker/lbo_vlasov/vlasov_self_prim_moments_1x2v_tensor_p1.c"
#include "../ker/lbo_vlasov/vlasov_self_prim_moments_1x3v_tensor_p1.c"
#include "../ker/lbo_vlasov/vlasov_self_prim_moments_2x1v_tensor_p1.c"
#include "../ker/lbo_vlasov/vlasov_self_prim_moments_2x2v_tensor_p1.c"
#include "../ker/lbo_vlasov/vlasov_self_prim_moments_2x3v_tensor_p1.c"
#include "../ker/lbo_vlasov/vlasov_self_prim_moments_3x3v_tensor_p1.c"
#include "../ker/lbo_vlasov/vlasov_self_prim_moments_1x1v_ser_p2.c"
#include "../ker/lbo_vlasov/vlasov_self_prim_moments_1x2v_ser_p2.c"
#include "../ker/lbo_vlasov/vlasov_self_prim_moments_1x3v_ser_p2.c"
#include "../ker/lbo_vlasov/vlasov_cross_prim_moments_1x1v_tensor_p1.c"
#include "../ker/lbo_vlasov/vlasov_cross_prim_moments_1x2v_tensor_p1.c"
#include "../ker/lbo_vlasov/vlasov_cross_prim_moments_1x3v_tensor_p1.c"
#include "../ker/lbo_vlasov/vlasov_cross_prim_moments_2x1v_tensor_p1.c"
#include "../ker/lbo_vlasov/vlasov_cross_prim_moments_2x2v_tensor_p1.c"
#include "../ker/lbo_vlasov/vlasov_cross_prim_moments_2x3v_tensor_p1.c"
#include "../ker/lbo_vlasov/vlasov_cross_prim_moments_3x3v_tensor_p1.c"
#include "../ker/lbo_vlasov/vlasov_cross_prim_moments_1x1v_ser_p2.c"
#include "../ker/lbo_vlasov/vlasov_cross_prim_moments_1x2v_ser_p2.c"
#include "../ker/lbo_vlasov/vlasov_cross_prim_moments_1x3v_ser_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace prim_lbo_vlasov_inl

// Self-primitive moments of Vlasov p=1 (1x1v..3x3v, tensor==ser) and serendipity p=2 (1x1v..1x3v),
// with exact system size N = num_config * (udim + 1) <= 32.
// req_num_phase == 0 means any phase basis (p=1 ser, tensor, and hybrid share tensor_p1 conf-space
// kernels); req_num_phase > 0 pins serendipity p=2 so tensor p=2 stays on the generic path.
static const struct {
  int cdim, vdim, poly_order, num_config, req_num_phase;
  prim_lbo_calc_advance_cu_t advance_cu;
} prim_lbo_vlasov_calc_advance[] = {
  {1, 1, 1, 2, 0,
   prim_lbo_calc_advance_warp_lu_cu<
     1, 4, 1,
     prim_lbo_calc_cu_self_whole<prim_lbo_vlasov_inl::vlasov_self_prim_moments_1x1v_tensor_p1>>},
  {1, 2, 1, 2, 0,
   prim_lbo_calc_advance_warp_lu_cu<
     1, 6, 1,
     prim_lbo_calc_cu_self_whole<prim_lbo_vlasov_inl::vlasov_self_prim_moments_1x2v_tensor_p1>>},
  {1, 3, 1, 2, 0,
   prim_lbo_calc_advance_warp_lu_cu<
     1, 8, 1,
     prim_lbo_calc_cu_self_whole<prim_lbo_vlasov_inl::vlasov_self_prim_moments_1x3v_tensor_p1>>},
  {2, 1, 1, 4, 0,
   prim_lbo_calc_advance_warp_lu_cu<
     2, 8, 1,
     prim_lbo_calc_cu_self_whole<prim_lbo_vlasov_inl::vlasov_self_prim_moments_2x1v_tensor_p1>>},
  {2, 2, 1, 4, 0,
   prim_lbo_calc_advance_warp_lu_cu<
     2, 12, 1,
     prim_lbo_calc_cu_self_whole<prim_lbo_vlasov_inl::vlasov_self_prim_moments_2x2v_tensor_p1>>},
  {2, 3, 1, 4, 0,
   prim_lbo_calc_advance_warp_lu_cu<
     2, 16, 1,
     prim_lbo_calc_cu_self_whole<prim_lbo_vlasov_inl::vlasov_self_prim_moments_2x3v_tensor_p1>>},
  {3, 3, 1, 8, 0,
   prim_lbo_calc_advance_warp_lu_cu<
     3, 32, 1,
     prim_lbo_calc_cu_self_whole<prim_lbo_vlasov_inl::vlasov_self_prim_moments_3x3v_tensor_p1>>},
  {1, 1, 2, 3, 8,
   prim_lbo_calc_advance_warp_lu_cu<
     1, 6, 1,
     prim_lbo_calc_cu_self_whole<prim_lbo_vlasov_inl::vlasov_self_prim_moments_1x1v_ser_p2>>},
  {1, 2, 2, 3, 20,
   prim_lbo_calc_advance_warp_lu_cu<
     1, 9, 1,
     prim_lbo_calc_cu_self_whole<prim_lbo_vlasov_inl::vlasov_self_prim_moments_1x2v_ser_p2>>},
  {1, 3, 2, 3, 48,
   prim_lbo_calc_advance_warp_lu_cu<
     1, 12, 1,
     prim_lbo_calc_cu_self_whole<prim_lbo_vlasov_inl::vlasov_self_prim_moments_1x3v_ser_p2>>}
};

// Cross-primitive moments of Vlasov p=1 (1x1v..3x3v) and serendipity p=2 (1x1v..1x3v).
static const struct {
  int cdim, vdim, poly_order, num_config, req_num_phase;
  prim_lbo_cross_calc_advance_cu_t advance_cu;
} prim_lbo_vlasov_cross_calc_advance[] = {
  {1, 1, 1, 2, 0,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     1, 4, 1,
     prim_lbo_cross_calc_cu_whole<prim_lbo_vlasov_inl::vlasov_cross_prim_moments_1x1v_tensor_p1>>},
  {1, 2, 1, 2, 0,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     1, 6, 1,
     prim_lbo_cross_calc_cu_whole<prim_lbo_vlasov_inl::vlasov_cross_prim_moments_1x2v_tensor_p1>>},
  {1, 3, 1, 2, 0,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     1, 8, 1,
     prim_lbo_cross_calc_cu_whole<prim_lbo_vlasov_inl::vlasov_cross_prim_moments_1x3v_tensor_p1>>},
  {2, 1, 1, 4, 0,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     2, 8, 1,
     prim_lbo_cross_calc_cu_whole<prim_lbo_vlasov_inl::vlasov_cross_prim_moments_2x1v_tensor_p1>>},
  {2, 2, 1, 4, 0,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     2, 12, 1,
     prim_lbo_cross_calc_cu_whole<prim_lbo_vlasov_inl::vlasov_cross_prim_moments_2x2v_tensor_p1>>},
  {2, 3, 1, 4, 0,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     2, 16, 1,
     prim_lbo_cross_calc_cu_whole<prim_lbo_vlasov_inl::vlasov_cross_prim_moments_2x3v_tensor_p1>>},
  {3, 3, 1, 8, 0,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     3, 32, 1,
     prim_lbo_cross_calc_cu_whole<prim_lbo_vlasov_inl::vlasov_cross_prim_moments_3x3v_tensor_p1>>},
  {1, 1, 2, 3, 8,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     1, 6, 1,
     prim_lbo_cross_calc_cu_whole<prim_lbo_vlasov_inl::vlasov_cross_prim_moments_1x1v_ser_p2>>},
  {1, 2, 2, 3, 20,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     1, 9, 1,
     prim_lbo_cross_calc_cu_whole<prim_lbo_vlasov_inl::vlasov_cross_prim_moments_1x2v_ser_p2>>},
  {1, 3, 2, 3, 48,
   prim_lbo_cross_calc_advance_warp_lu_cu<
     1, 12, 1,
     prim_lbo_cross_calc_cu_whole<prim_lbo_vlasov_inl::vlasov_cross_prim_moments_1x3v_ser_p2>>}
};

extern "C" void
prim_lbo_vlasov_calc_set_advance_cu(struct gkyl_prim_lbo_calc *calc)
{
  const struct gkyl_prim_lbo_type *prim = calc->prim;
  const int vdim = prim->pdim - prim->cdim;
  if (prim->udim != vdim) {
    return;
  }
  for (size_t i = 0;
       i < sizeof(prim_lbo_vlasov_calc_advance) / sizeof(prim_lbo_vlasov_calc_advance[0]); ++i) {
    if (prim_lbo_vlasov_calc_advance[i].cdim == prim->cdim &&
        prim_lbo_vlasov_calc_advance[i].vdim == vdim &&
        prim_lbo_vlasov_calc_advance[i].poly_order == prim->poly_order &&
        prim_lbo_vlasov_calc_advance[i].num_config == prim->num_config &&
        (prim_lbo_vlasov_calc_advance[i].req_num_phase == 0 ||
         prim_lbo_vlasov_calc_advance[i].req_num_phase == prim->num_phase)) {
      calc->advance_cu = prim_lbo_vlasov_calc_advance[i].advance_cu;
      return;
    }
  }
}

extern "C" void
prim_lbo_vlasov_cross_calc_set_advance_cu(struct gkyl_prim_lbo_cross_calc *calc)
{
  const struct gkyl_prim_lbo_type *prim = calc->prim;
  const int vdim = prim->pdim - prim->cdim;
  if (prim->udim != vdim) {
    return;
  }
  for (size_t i = 0; i < sizeof(prim_lbo_vlasov_cross_calc_advance) /
                           sizeof(prim_lbo_vlasov_cross_calc_advance[0]);
       ++i) {
    if (prim_lbo_vlasov_cross_calc_advance[i].cdim == prim->cdim &&
        prim_lbo_vlasov_cross_calc_advance[i].vdim == vdim &&
        prim_lbo_vlasov_cross_calc_advance[i].poly_order == prim->poly_order &&
        prim_lbo_vlasov_cross_calc_advance[i].num_config == prim->num_config &&
        (prim_lbo_vlasov_cross_calc_advance[i].req_num_phase == 0 ||
         prim_lbo_vlasov_cross_calc_advance[i].req_num_phase == prim->num_phase)) {
      calc->advance_cu = prim_lbo_vlasov_cross_calc_advance[i].advance_cu;
      return;
    }
  }
}

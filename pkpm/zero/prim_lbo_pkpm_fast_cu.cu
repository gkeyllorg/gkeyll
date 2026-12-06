/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) warp-LU fast path for the PKPM LBO
// primitive moments (gkyl_prim_lbo_pkpm_calc). The stock CUDA advance
// assembles each cell's system through prim->self_prim, an indirect device
// call (7,896 B stack in rt_pkpm_alf_wave_1x_p1). The canonical p=1
// (1x1v..3x1v) generated kernels with exact system size
// N = num_config * (udim + 1) = {4,8,16} are inlined below and solved by the
// single-warp LU machinery of gkyl_prim_lbo_calc_priv.h, so no device function
// pointer is called and STACK:0 LOCAL:0 holds on sm_80 and sm_120.
//
// Installed by gkyl_prim_lbo_pkpm_calc_new (prim_lbo_calc_pkpm.c) through
// gkyl_prim_lbo_pkpm_calc_set_advance_cu().

#include <assert.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_prim_lbo_calc.h>
#include <gkyl_prim_lbo_calc_priv.h>
#include <gkyl_prim_lbo_pkpm.h>
#include <gkyl_util.h>
#include <gkyl_prim_lbo_pkpm_kernels.h>
}

namespace prim_lbo_pkpm_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/pkpm/pkpm_self_prim_moments_1x1v_ser_p1.c"
#include "../ker/pkpm/pkpm_self_prim_moments_2x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace prim_lbo_pkpm_inl

extern "C" void prim_lbo_pkpm_free(const struct gkyl_ref_count *ref);

namespace
{

static const struct {
  int cdim, num_config;
  prim_lbo_calc_advance_cu_t advance_cu;
} prim_lbo_pkpm_advance[] = {
  {1, 2,
   prim_lbo_calc_advance_warp_lu_cu<
     1, 4, 1, prim_lbo_calc_cu_self_whole<prim_lbo_pkpm_inl::pkpm_self_prim_moments_1x1v_ser_p1>>},
  {2, 4,
   prim_lbo_calc_advance_warp_lu_cu<
     2, 8, 1, prim_lbo_calc_cu_self_whole<prim_lbo_pkpm_inl::pkpm_self_prim_moments_2x1v_ser_p1>>}
};

} // namespace

extern "C" void
gkyl_prim_lbo_pkpm_calc_set_advance_cu(struct gkyl_prim_lbo_calc *calc)
{
  if (calc == nullptr || calc->prim == nullptr) {
    return;
  }
  const struct gkyl_prim_lbo_type *prim = calc->prim;
  if (prim->ref_count.free != prim_lbo_pkpm_free) {
    return;
  }
  const int cdim = prim->cdim, pdim = prim->pdim;
  // The 3x1v (N=16) warp set spills on sm_120 at ptxas -O3; keep it on the
  // generic path (the production PKPM stack target is 1x1v).
  if (cdim < 1 || cdim > 2 || pdim != cdim + 1 || prim->udim != 1) {
    return;
  }
  if (prim->poly_order != 1 || prim->num_config != (1 << cdim) ||
      prim->num_phase != 3 * (1 << cdim)) {
    return;
  }
  for (size_t i = 0; i < sizeof(prim_lbo_pkpm_advance) / sizeof(prim_lbo_pkpm_advance[0]); ++i) {
    if (prim_lbo_pkpm_advance[i].cdim == cdim &&
        prim_lbo_pkpm_advance[i].num_config == prim->num_config) {
      calc->advance_cu = prim_lbo_pkpm_advance[i].advance_cu;
      return;
    }
  }
}

extern "C" bool
gkyl_prim_lbo_pkpm_is_fast_cu(const struct gkyl_prim_lbo_calc *calc)
{
  if (calc == nullptr || calc->advance_cu == nullptr) {
    return false;
  }
  for (size_t i = 0; i < sizeof(prim_lbo_pkpm_advance) / sizeof(prim_lbo_pkpm_advance[0]); ++i) {
    if (calc->advance_cu == prim_lbo_pkpm_advance[i].advance_cu) {
      return true;
    }
  }
  return false;
}

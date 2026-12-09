/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) mom_calc fast path for the PKPM
// coupling moments (gkyl_mom_pkpm, regular and is_integrated/diag). The
// stock path calls momt->kernel through a device function pointer, which
// gives every possible callee an ABI frame (22,072 B in
// rt_pkpm_alf_wave_1x_p1). The canonical p=1 (1x..3x) generated kernels are
// inlined below, so each __global__ calls exactly one kernel body and keeps
// its temporaries in registers (STACK:0 LOCAL:0).
//
// Installed by dg_updater_moment_pkpm.c: up->up_moment->advance_cu is set to
// the matching launcher from gkyl_mom_pkpm_select_fast_cu().

#include <assert.h>
#include <stddef.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_mom_calc_priv.h>
#include <gkyl_mom_pkpm.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_mom_pkpm_kernels.h>
}

#ifndef GKYL_DETERMINISTIC_REDUCTIONS_GPU
#undef GKYL_CU_D
#define GKYL_CU_D
namespace mp_priv
{
#include <gkyl_mom_pkpm_priv.h>
}
#undef GKYL_CU_D
#define GKYL_CU_D __device__

namespace mom_pkpm_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/pkpm/mom_pkpm_1x1v_ser_p1.c"
#include "../ker/pkpm/mom_pkpm_2x1v_ser_p1.c"
#include "../ker/pkpm/mom_pkpm_3x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace mom_pkpm_inl

namespace
{

constexpr int PKPM_MOM_FAST_THREADS = 64;
constexpr int PKPM_MOM_FAST_MAXCOMP = 64;

template <int ND>
__device__ __forceinline__ void
mp_decode(const struct gkyl_range *r, unsigned long loc, int *idx)
{
  long n = (long)loc;
#pragma unroll
  for (int i = 1; i <= ND; ++i) {
    long q = n / r->iac[i];
    n = n % r->iac[i];
    idx[i - 1] = (int)(q + r->lower[i - 1]);
  }
}

template <int ND>
__device__ __forceinline__ long
mp_ridx(const struct gkyl_range *r, const int *idx)
{
  long lin = r->ac[0];
#pragma unroll
  for (int d = 0; d < ND; ++d) {
    lin += r->ac[d + 1] * (long)idx[d];
  }
  return lin;
}

// NC_OUT * (1 << ND) coefficients are written by one cell's moment kernel.
template <int ND, int NC_OUT, bool DIAG>
__global__ static void
mom_pkpm_ker(
  const struct gkyl_mom_calc *mcalc, struct gkyl_range phase_range, struct gkyl_range conf_range,
  const struct gkyl_array *fin, struct gkyl_array *mout
)
{
  __shared__ double s_mom[PKPM_MOM_FAST_THREADS * PKPM_MOM_FAST_MAXCOMP];
  double *momLocal = &s_mom[threadIdx.x * PKPM_MOM_FAST_MAXCOMP];
  const mp_priv::mom_type_pkpm *mpp = (const mp_priv::mom_type_pkpm *)mcalc->momt;
  const double mass = mpp->mass;

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < phase_range.volume; tid += (unsigned long)blockDim.x * gridDim.x) {
    int idx[ND + 1];
    mp_decode<ND + 1>(&phase_range, tid, idx);
    long lincP = mp_ridx<ND + 1>(&phase_range, idx);
    double xc[ND + 1];
#pragma unroll
    for (int d = 0; d < ND + 1; ++d) {
      xc[d] = mcalc->grid.lower[d] + ((double)idx[d] - 0.5) * mcalc->grid.dx[d];
    }
    const double *fptr = (const double *)gkyl_array_cfetch(fin, lincP);
    for (int k = 0; k < PKPM_MOM_FAST_MAXCOMP; ++k) {
      momLocal[k] = 0.0;
    }
    if constexpr (ND == 1 && DIAG) {
      mom_pkpm_inl::mom_pkpm_diag_1x1v_ser_p1(xc, mcalc->grid.dx, idx, mass, fptr, momLocal);
    } else if constexpr (ND == 1) {
      mom_pkpm_inl::mom_pkpm_1x1v_ser_p1(xc, mcalc->grid.dx, idx, mass, fptr, momLocal);
    } else if constexpr (ND == 2 && DIAG) {
      mom_pkpm_inl::mom_pkpm_diag_2x1v_ser_p1(xc, mcalc->grid.dx, idx, mass, fptr, momLocal);
    } else if constexpr (ND == 2) {
      mom_pkpm_inl::mom_pkpm_2x1v_ser_p1(xc, mcalc->grid.dx, idx, mass, fptr, momLocal);
    } else if constexpr (DIAG) {
      mom_pkpm_inl::mom_pkpm_diag_3x1v_ser_p1(xc, mcalc->grid.dx, idx, mass, fptr, momLocal);
    } else {
      mom_pkpm_inl::mom_pkpm_3x1v_ser_p1(xc, mcalc->grid.dx, idx, mass, fptr, momLocal);
    }
    int cidx[3];
#pragma unroll
    for (int d = 0; d < ND; ++d) {
      cidx[d] = idx[d];
    }
    long lincC = mp_ridx<ND>(&conf_range, cidx);
    double *mptr = (double *)gkyl_array_fetch(mout, lincC);
    constexpr int NOUT = NC_OUT * (1 << ND);
#pragma unroll
    for (int k = 0; k < NOUT; ++k) {
      atomicAdd(&mptr[k], momLocal[k]);
    }
  }
}

template <int ND, int NC_OUT, bool DIAG>
void
mp_launch(
  const struct gkyl_mom_calc *mcalc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *fin, struct gkyl_array *mout
)
{
  if (!mcalc || !conf_range || !mout) {
    return;
  }
  gkyl_array_clear_range(mout, 0.0, conf_range);
  if (!phase_range || !fin || phase_range->volume <= 0) {
    return;
  }
  assert(conf_range->ndim == ND && phase_range->ndim == ND + 1);
  int nblocks = gkyl_cu_nblocks_capped(phase_range->volume, PKPM_MOM_FAST_THREADS, 65535);
  if (nblocks <= 0) {
    return;
  }
  mom_pkpm_ker<ND, NC_OUT, DIAG><<<nblocks, PKPM_MOM_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
    mcalc->on_dev, *phase_range, *conf_range, fin->on_dev, mout->on_dev
  );
}

} // namespace

extern "C" void gkyl_mom_pkpm_free(const struct gkyl_ref_count *ref);
#endif

extern "C" mom_calc_advance_cu_t
gkyl_mom_pkpm_select_fast_cu(const struct gkyl_mom_type *momt)
{
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  (void)momt;
  return nullptr;
#else
  if (momt == nullptr || momt->ref_count.free != gkyl_mom_pkpm_free) {
    return nullptr;
  }
  const int cdim = momt->cdim, pdim = momt->pdim;
  if (cdim < 1 || cdim > 3 || pdim != cdim + 1 || momt->poly_order != 1) {
    return nullptr;
  }
  if (momt->num_config != (1 << cdim) || momt->num_phase != 3 * (1 << cdim)) {
    return nullptr;
  }
  const bool diag = (momt->num_mom == 8);
  if (!diag && momt->num_mom != 4) {
    return nullptr;
  }
  if (cdim == 1) {
    return diag ? mp_launch<1, 8, true> : mp_launch<1, 4, false>;
  } else if (cdim == 2) {
    return diag ? mp_launch<2, 8, true> : mp_launch<2, 4, false>;
  }
  return diag ? mp_launch<3, 8, true> : mp_launch<3, 4, false>;
#endif
}

extern "C" bool
gkyl_mom_pkpm_is_fast_cu(const struct gkyl_mom_calc *calc)
{
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  (void)calc;
  return false;
#else
  if (calc == nullptr || calc->advance_cu == nullptr) {
    return false;
  }
  return calc->advance_cu == mp_launch<1, 4, false> || calc->advance_cu == mp_launch<1, 8, true> ||
         calc->advance_cu == mp_launch<2, 4, false> || calc->advance_cu == mp_launch<2, 8, true> ||
         calc->advance_cu == mp_launch<3, 4, false> || calc->advance_cu == mp_launch<3, 8, true>;
#endif
}

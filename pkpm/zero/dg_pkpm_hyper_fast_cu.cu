/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) hyper_dg fast paths for the PKPM
// equations: dg_vlasov_pkpm, dg_euler_pkpm and the LBO PKPM drag/diff
// collision operators. The stock hyper_dg kernel reaches vol_term/surf_term
// through device function pointers, whose ABI frame is sized by every
// address-taken kernel of the library (the 32,272 B stack ceiling in
// rt_pkpm_alf_wave_1x_p1). Here each __global__ below inlines the canonical
// generated kernels directly; there is no indirect device call and ptxas
// keeps the fixed-size temporaries in registers (STACK:0 LOCAL:0).
//
// Installed on the host by dg_updater_pkpm.c / dg_updater_lbo_pkpm.c through
// gkyl_hyper_dg_set_fast_cu(). The callback returns false for every basis or
// configuration it does not specialize, so the stock generic path runs.

#include <stddef.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_euler_pkpm.h>
#include <gkyl_dg_lbo_pkpm_diff.h>
#include <gkyl_dg_lbo_pkpm_drag.h>
#include <gkyl_dg_vlasov_pkpm.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_euler_pkpm_kernels.h>
#include <gkyl_vlasov_pkpm_kernels.h>
#include <gkyl_lbo_pkpm_kernels.h>
}

// The private headers define static host helper `surf`/`boundary_surf` in
// every family; include each in its own namespace so the type definitions can
// coexist. GKYL_CU_D is emptied so the (unused) kernel tables are host data
// and no device function pointer is emitted by this TU.
#undef GKYL_CU_D
#define GKYL_CU_D
namespace vp_priv
{
#include <gkyl_dg_vlasov_pkpm_priv.h>
}
namespace ep_priv
{
#include <gkyl_dg_euler_pkpm_priv.h>
}
namespace ld_priv
{
#include <gkyl_dg_lbo_pkpm_drag_priv.h>
}
namespace lf_priv
{
#include <gkyl_dg_lbo_pkpm_diff_priv.h>
}
#undef GKYL_CU_D
#define GKYL_CU_D __device__

// One namespace per generated kernel: the basis helper headers have no include
// guards, so kernels sharing a helper header must not share a namespace.
namespace k_vlasov_pkpm_vol_1x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/vlasov_pkpm_vol_1x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_vlasov_pkpm_surfx_1x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/vlasov_pkpm_surfx_1x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_vlasov_pkpm_surfvpar_1x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/vlasov_pkpm_surfvpar_1x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_vlasov_pkpm_boundary_surfvpar_1x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/vlasov_pkpm_boundary_surfvpar_1x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_vlasov_pkpm_vol_2x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/vlasov_pkpm_vol_2x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_vlasov_pkpm_surfx_2x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/vlasov_pkpm_surfx_2x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_vlasov_pkpm_surfy_2x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/vlasov_pkpm_surfy_2x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_vlasov_pkpm_surfvpar_2x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/vlasov_pkpm_surfvpar_2x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_vlasov_pkpm_boundary_surfvpar_2x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/vlasov_pkpm_boundary_surfvpar_2x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_vlasov_pkpm_vol_3x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/vlasov_pkpm_vol_3x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_vlasov_pkpm_surfx_3x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/vlasov_pkpm_surfx_3x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_vlasov_pkpm_surfy_3x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/vlasov_pkpm_surfy_3x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_vlasov_pkpm_surfz_3x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/vlasov_pkpm_surfz_3x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_vlasov_pkpm_surfvpar_3x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/vlasov_pkpm_surfvpar_3x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_vlasov_pkpm_boundary_surfvpar_3x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/vlasov_pkpm_boundary_surfvpar_3x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_euler_pkpm_vol_1x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/euler_pkpm_vol_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_euler_pkpm_surfx_1x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/euler_pkpm_surfx_1x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_euler_pkpm_vol_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/euler_pkpm_vol_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_euler_pkpm_surfx_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/euler_pkpm_surfx_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_euler_pkpm_surfy_2x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/euler_pkpm_surfy_2x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_euler_pkpm_vol_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/euler_pkpm_vol_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_euler_pkpm_surfx_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/euler_pkpm_surfx_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_euler_pkpm_surfy_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/euler_pkpm_surfy_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_euler_pkpm_surfz_3x_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/euler_pkpm_surfz_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_drag_vol_1x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_drag_vol_1x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_drag_surfvpar_1x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_drag_surfvpar_1x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_drag_boundary_surfvpar_1x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_drag_boundary_surfvpar_1x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_drag_vol_2x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_drag_vol_2x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_drag_surfvpar_2x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_drag_surfvpar_2x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_drag_boundary_surfvpar_2x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_drag_boundary_surfvpar_2x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_drag_vol_3x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_drag_vol_3x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_drag_surfvpar_3x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_drag_surfvpar_3x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_drag_boundary_surfvpar_3x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_drag_boundary_surfvpar_3x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_diff_vol_1x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_diff_vol_1x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_diff_surfvpar_1x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_diff_surfvpar_1x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_diff_boundary_surfvpar_1x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_diff_boundary_surfvpar_1x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_diff_vol_2x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_diff_vol_2x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_diff_surfvpar_2x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_diff_surfvpar_2x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_diff_boundary_surfvpar_2x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_diff_boundary_surfvpar_2x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_diff_vol_3x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_diff_vol_3x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_diff_surfvpar_3x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_diff_surfvpar_3x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}
namespace k_lbo_pkpm_diff_boundary_surfvpar_3x1v_ser_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
#include "../ker/pkpm/lbo_pkpm_diff_boundary_surfvpar_3x1v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
}

namespace
{

constexpr int PKPM_HYPER_FAST_THREADS = 128;

enum PkpmHyperKind {
  PKPM_HYPER_VLASOV = 0,
  PKPM_HYPER_EULER = 1,
  PKPM_HYPER_LBO_DRAG = 2,
  PKPM_HYPER_LBO_DIFF = 3
};

template <int ND>
__device__ __forceinline__ void
ph_decode(const struct gkyl_range *r, unsigned long loc, int *idx)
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
ph_ridx(const struct gkyl_range *r, const int *idx)
{
  long lin = r->ac[0];
#pragma unroll
  for (int d = 0; d < ND; ++d) {
    lin += r->ac[d + 1] * (long)idx[d];
  }
  return lin;
}

template <int ND>
__device__ __forceinline__ void
ph_center(const struct gkyl_rect_grid *g, const int *idx, double *xc)
{
#pragma unroll
  for (int d = 0; d < ND; ++d) {
    xc[d] = g->lower[d] + ((double)idx[d] - 0.5) * g->dx[d];
  }
}

// ---------------------------------------------------------------------------
// dg_vlasov_pkpm
// ---------------------------------------------------------------------------
template <int ND>
__device__ __forceinline__ double
vp_vol(
  const void *eqn, const double *xc, const double *dx, const int *idx, const double *qin,
  double *out
)
{
  const vp_priv::dg_vlasov_pkpm *e = (const vp_priv::dg_vlasov_pkpm *)eqn;
  long c = gkyl_range_idx(&e->conf_range, idx);
  long p = gkyl_range_idx(&e->phase_range, idx);
  const double *bvar = (const double *)gkyl_array_cfetch(e->auxfields.bvar, c);
  const double *prim = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_prim, c);
  const double *divb = (const double *)gkyl_array_cfetch(e->auxfields.div_b, c);
  const double *acc = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_accel_vars, c);
  const double *src = (const double *)gkyl_array_cfetch(e->auxfields.g_dist_source, p);
  if constexpr (ND == 1) {
    return k_vlasov_pkpm_vol_1x1v_ser_p1::vlasov_pkpm_vol_1x1v_ser_p1(
      xc, dx, bvar, prim, divb, acc, src, qin, out
    );
  } else if constexpr (ND == 2) {
    return k_vlasov_pkpm_vol_2x1v_ser_p1::vlasov_pkpm_vol_2x1v_ser_p1(
      xc, dx, bvar, prim, divb, acc, src, qin, out
    );
  } else {
    return k_vlasov_pkpm_vol_3x1v_ser_p1::vlasov_pkpm_vol_3x1v_ser_p1(
      xc, dx, bvar, prim, divb, acc, src, qin, out
    );
  }
}

template <int CDIM, int DIR>
__device__ __forceinline__ double
vp_surf(
  const void *eqn, const double *xc, const double *dx, const int *idxl, const int *idxg,
  const int *idxr, const double *ql, const double *qc, const double *qr, double *out
)
{
  const vp_priv::dg_vlasov_pkpm *e = (const vp_priv::dg_vlasov_pkpm *)eqn;
  if constexpr (DIR < CDIM) {
    long cl = gkyl_range_idx(&e->conf_range, idxl);
    long cc = gkyl_range_idx(&e->conf_range, idxg);
    long cr = gkyl_range_idx(&e->conf_range, idxr);
    const double *bsl = (const double *)gkyl_array_cfetch(e->auxfields.bvar_surf, cl);
    const double *bsc = (const double *)gkyl_array_cfetch(e->auxfields.bvar_surf, cc);
    const double *bsr = (const double *)gkyl_array_cfetch(e->auxfields.bvar_surf, cr);
    const double *psl = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_prim_surf, cl);
    const double *psc = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_prim_surf, cc);
    const double *psr = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_prim_surf, cr);
    const double *maxb = (const double *)gkyl_array_cfetch(e->auxfields.max_b, cc);
    const double *laxc = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_lax, cc);
    const double *laxr = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_lax, cr);
    if constexpr (CDIM == 1 && DIR == 0) {
      return k_vlasov_pkpm_surfx_1x1v_ser_p1::vlasov_pkpm_surfx_1x1v_ser_p1(
        xc, dx, bsl, bsc, bsr, psl, psc, psr, ql, qc, qr, maxb, laxc, laxr, out
      );
    } else if constexpr (CDIM == 2 && DIR == 0) {
      return k_vlasov_pkpm_surfx_2x1v_ser_p1::vlasov_pkpm_surfx_2x1v_ser_p1(
        xc, dx, bsl, bsc, bsr, psl, psc, psr, ql, qc, qr, maxb, laxc, laxr, out
      );
    } else if constexpr (CDIM == 2 && DIR == 1) {
      return k_vlasov_pkpm_surfy_2x1v_ser_p1::vlasov_pkpm_surfy_2x1v_ser_p1(
        xc, dx, bsl, bsc, bsr, psl, psc, psr, ql, qc, qr, maxb, laxc, laxr, out
      );
    } else if constexpr (CDIM == 3 && DIR == 0) {
      return k_vlasov_pkpm_surfx_3x1v_ser_p1::vlasov_pkpm_surfx_3x1v_ser_p1(
        xc, dx, bsl, bsc, bsr, psl, psc, psr, ql, qc, qr, maxb, laxc, laxr, out
      );
    } else if constexpr (CDIM == 3 && DIR == 1) {
      return k_vlasov_pkpm_surfy_3x1v_ser_p1::vlasov_pkpm_surfy_3x1v_ser_p1(
        xc, dx, bsl, bsc, bsr, psl, psc, psr, ql, qc, qr, maxb, laxc, laxr, out
      );
    } else {
      return k_vlasov_pkpm_surfz_3x1v_ser_p1::vlasov_pkpm_surfz_3x1v_ser_p1(
        xc, dx, bsl, bsc, bsr, psl, psc, psr, ql, qc, qr, maxb, laxc, laxr, out
      );
    }
  } else {
    // velocity-space (vpar) acceleration surface
    long cc = gkyl_range_idx(&e->conf_range, idxg);
    long pl = gkyl_range_idx(&e->phase_range, idxl);
    long pc = gkyl_range_idx(&e->phase_range, idxg);
    long pr = gkyl_range_idx(&e->phase_range, idxr);
    const double *divb = (const double *)gkyl_array_cfetch(e->auxfields.div_b, cc);
    const double *acc = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_accel_vars, cc);
    const double *sl = (const double *)gkyl_array_cfetch(e->auxfields.g_dist_source, pl);
    const double *sc = (const double *)gkyl_array_cfetch(e->auxfields.g_dist_source, pc);
    const double *sr = (const double *)gkyl_array_cfetch(e->auxfields.g_dist_source, pr);
    if constexpr (CDIM == 1) {
      return k_vlasov_pkpm_surfvpar_1x1v_ser_p1::vlasov_pkpm_surfvpar_1x1v_ser_p1(
        xc, dx, divb, acc, sl, sc, sr, ql, qc, qr, out
      );
    } else if constexpr (CDIM == 2) {
      return k_vlasov_pkpm_surfvpar_2x1v_ser_p1::vlasov_pkpm_surfvpar_2x1v_ser_p1(
        xc, dx, divb, acc, sl, sc, sr, ql, qc, qr, out
      );
    } else {
      return k_vlasov_pkpm_surfvpar_3x1v_ser_p1::vlasov_pkpm_surfvpar_3x1v_ser_p1(
        xc, dx, divb, acc, sl, sc, sr, ql, qc, qr, out
      );
    }
  }
}

template <int ND>
__device__ __forceinline__ double
vp_bnd(
  const void *eqn, const double *xc, const double *dx, const int *idxskin, const int *idxedge,
  int edge, const double *qe, const double *qs, double *out
)
{
  const vp_priv::dg_vlasov_pkpm *e = (const vp_priv::dg_vlasov_pkpm *)eqn;
  long c = gkyl_range_idx(&e->conf_range, idxskin);
  long pe = gkyl_range_idx(&e->phase_range, idxedge);
  long ps = gkyl_range_idx(&e->phase_range, idxskin);
  const double *divb = (const double *)gkyl_array_cfetch(e->auxfields.div_b, c);
  const double *acc = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_accel_vars, c);
  const double *se = (const double *)gkyl_array_cfetch(e->auxfields.g_dist_source, pe);
  const double *ss = (const double *)gkyl_array_cfetch(e->auxfields.g_dist_source, ps);
  if constexpr (ND == 1) {
    return k_vlasov_pkpm_boundary_surfvpar_1x1v_ser_p1::vlasov_pkpm_boundary_surfvpar_1x1v_ser_p1(
      xc, dx, divb, acc, se, ss, edge, qe, qs, out
    );
  } else if constexpr (ND == 2) {
    return k_vlasov_pkpm_boundary_surfvpar_2x1v_ser_p1::vlasov_pkpm_boundary_surfvpar_2x1v_ser_p1(
      xc, dx, divb, acc, se, ss, edge, qe, qs, out
    );
  } else {
    return k_vlasov_pkpm_boundary_surfvpar_3x1v_ser_p1::vlasov_pkpm_boundary_surfvpar_3x1v_ser_p1(
      xc, dx, divb, acc, se, ss, edge, qe, qs, out
    );
  }
}

// ---------------------------------------------------------------------------
// dg_euler_pkpm
// ---------------------------------------------------------------------------
template <int ND>
__device__ __forceinline__ double
ep_vol(
  const void *eqn, const double *xc, const double *dx, const int *idx, const double *qin,
  double *out
)
{
  const ep_priv::dg_euler_pkpm *e = (const ep_priv::dg_euler_pkpm *)eqn;
  long c = gkyl_range_idx(&e->conf_range, idx);
  const double *prim = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_prim, c);
  const double *pij = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_p_ij, c);
  if constexpr (ND == 1) {
    return k_euler_pkpm_vol_1x_ser_p1::euler_pkpm_vol_1x_ser_p1(xc, dx, prim, pij, qin, out);
  } else if constexpr (ND == 2) {
    return k_euler_pkpm_vol_2x_ser_p1::euler_pkpm_vol_2x_ser_p1(xc, dx, prim, pij, qin, out);
  } else {
    return k_euler_pkpm_vol_3x_ser_p1::euler_pkpm_vol_3x_ser_p1(xc, dx, prim, pij, qin, out);
  }
}

template <int CDIM, int DIR>
__device__ __forceinline__ double
ep_surf(
  const void *eqn, const double *xc, const double *dx, const int *idxl, const int *idxg,
  const int *idxr, const double *ql, const double *qc, const double *qr, double *out
)
{
  const ep_priv::dg_euler_pkpm *e = (const ep_priv::dg_euler_pkpm *)eqn;
  long cl = gkyl_range_idx(&e->conf_range, idxl);
  long cc = gkyl_range_idx(&e->conf_range, idxg);
  long cr = gkyl_range_idx(&e->conf_range, idxr);
  const double *ml = (const double *)gkyl_array_cfetch(e->auxfields.vlasov_pkpm_moms, cl);
  const double *mc = (const double *)gkyl_array_cfetch(e->auxfields.vlasov_pkpm_moms, cc);
  const double *mr = (const double *)gkyl_array_cfetch(e->auxfields.vlasov_pkpm_moms, cr);
  const double *pl = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_prim_surf, cl);
  const double *pc = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_prim_surf, cc);
  const double *pr = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_prim_surf, cr);
  const double *tl = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_p_ij, cl);
  const double *tc = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_p_ij, cc);
  const double *tr = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_p_ij, cr);
  const double *laxc = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_lax, cc);
  const double *laxr = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_lax, cr);
  const double *pnc = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_penalization, cc);
  const double *pnr = (const double *)gkyl_array_cfetch(e->auxfields.pkpm_penalization, cr);
  if constexpr (CDIM == 1) {
    return k_euler_pkpm_surfx_1x_ser_p1::euler_pkpm_surfx_1x_ser_p1(
      xc, dx, ml, mc, mr, pl, pc, pr, tl, tc, tr, ql, qc, qr, laxc, laxr, pnc, pnr, out
    );
  } else if constexpr (CDIM == 2 && DIR == 0) {
    return k_euler_pkpm_surfx_2x_ser_p1::euler_pkpm_surfx_2x_ser_p1(
      xc, dx, ml, mc, mr, pl, pc, pr, tl, tc, tr, ql, qc, qr, laxc, laxr, pnc, pnr, out
    );
  } else if constexpr (CDIM == 2 && DIR == 1) {
    return k_euler_pkpm_surfy_2x_ser_p1::euler_pkpm_surfy_2x_ser_p1(
      xc, dx, ml, mc, mr, pl, pc, pr, tl, tc, tr, ql, qc, qr, laxc, laxr, pnc, pnr, out
    );
  } else if constexpr (CDIM == 3 && DIR == 0) {
    return k_euler_pkpm_surfx_3x_ser_p1::euler_pkpm_surfx_3x_ser_p1(
      xc, dx, ml, mc, mr, pl, pc, pr, tl, tc, tr, ql, qc, qr, laxc, laxr, pnc, pnr, out
    );
  } else if constexpr (CDIM == 3 && DIR == 1) {
    return k_euler_pkpm_surfy_3x_ser_p1::euler_pkpm_surfy_3x_ser_p1(
      xc, dx, ml, mc, mr, pl, pc, pr, tl, tc, tr, ql, qc, qr, laxc, laxr, pnc, pnr, out
    );
  } else {
    return k_euler_pkpm_surfz_3x_ser_p1::euler_pkpm_surfz_3x_ser_p1(
      xc, dx, ml, mc, mr, pl, pc, pr, tl, tc, tr, ql, qc, qr, laxc, laxr, pnc, pnr, out
    );
  }
}

// ---------------------------------------------------------------------------
// LBO PKPM drag / diff
// ---------------------------------------------------------------------------
template <int ND, bool DIFF>
__device__ __forceinline__ bool
lbo_check(const void *eqn, const int *idx)
{
  if constexpr (DIFF) {
    const lf_priv::dg_lbo_pkpm_diff *e = (const lf_priv::dg_lbo_pkpm_diff *)eqn;
    long c = gkyl_range_idx(&e->conf_range, idx);
    const double *ns = (const double *)gkyl_array_cfetch(e->auxfields.nuSum, c);
    const double *nm = (const double *)gkyl_array_cfetch(e->auxfields.nuPrimMomsSum, c);
    const double *vt = &nm[e->num_cbasis];
    return (vt[0] > 0.) && (vt[0] / ns[0] < e->vMaxSq);
  } else {
    const ld_priv::dg_lbo_pkpm_drag *e = (const ld_priv::dg_lbo_pkpm_drag *)eqn;
    long c = gkyl_range_idx(&e->conf_range, idx);
    const double *ns = (const double *)gkyl_array_cfetch(e->auxfields.nuSum, c);
    const double *nm = (const double *)gkyl_array_cfetch(e->auxfields.nuPrimMomsSum, c);
    const double *vt = &nm[e->num_cbasis];
    return (vt[0] > 0.) && (vt[0] / ns[0] < e->vMaxSq);
  }
}

template <int ND, bool DIFF>
__device__ __forceinline__ double
lbo_vol(
  const void *eqn, const double *xc, const double *dx, const int *idx, const double *qin,
  double *out
)
{
  if (!lbo_check<ND, DIFF>(eqn, idx)) {
    return 0.;
  }
  long c;
  const double *ns;
  const double *nm;
  if constexpr (DIFF) {
    const lf_priv::dg_lbo_pkpm_diff *e = (const lf_priv::dg_lbo_pkpm_diff *)eqn;
    c = gkyl_range_idx(&e->conf_range, idx);
    ns = (const double *)gkyl_array_cfetch(e->auxfields.nuSum, c);
    nm = (const double *)gkyl_array_cfetch(e->auxfields.nuPrimMomsSum, c);
    if constexpr (ND == 1) {
      return k_lbo_pkpm_diff_vol_1x1v_ser_p1::lbo_pkpm_diff_vol_1x1v_ser_p1(
        xc, dx, ns, nm, qin, out
      );
    } else if constexpr (ND == 2) {
      return k_lbo_pkpm_diff_vol_2x1v_ser_p1::lbo_pkpm_diff_vol_2x1v_ser_p1(
        xc, dx, ns, nm, qin, out
      );
    } else {
      return k_lbo_pkpm_diff_vol_3x1v_ser_p1::lbo_pkpm_diff_vol_3x1v_ser_p1(
        xc, dx, ns, nm, qin, out
      );
    }
  } else {
    const ld_priv::dg_lbo_pkpm_drag *e = (const ld_priv::dg_lbo_pkpm_drag *)eqn;
    c = gkyl_range_idx(&e->conf_range, idx);
    ns = (const double *)gkyl_array_cfetch(e->auxfields.nuSum, c);
    nm = (const double *)gkyl_array_cfetch(e->auxfields.nuPrimMomsSum, c);
    if constexpr (ND == 1) {
      return k_lbo_pkpm_drag_vol_1x1v_ser_p1::lbo_pkpm_drag_vol_1x1v_ser_p1(
        xc, dx, ns, nm, qin, out
      );
    } else if constexpr (ND == 2) {
      return k_lbo_pkpm_drag_vol_2x1v_ser_p1::lbo_pkpm_drag_vol_2x1v_ser_p1(
        xc, dx, ns, nm, qin, out
      );
    } else {
      return k_lbo_pkpm_drag_vol_3x1v_ser_p1::lbo_pkpm_drag_vol_3x1v_ser_p1(
        xc, dx, ns, nm, qin, out
      );
    }
  }
}

template <int ND, bool DIFF>
__device__ __forceinline__ double
lbo_surf(
  const void *eqn, const double *xc, const double *dx, const int *idxg, const double *ql,
  const double *qc, const double *qr, double *out
)
{
  if (!lbo_check<ND, DIFF>(eqn, idxg)) {
    return 0.;
  }
  long c;
  const double *ns;
  const double *nm;
  if constexpr (DIFF) {
    const lf_priv::dg_lbo_pkpm_diff *e = (const lf_priv::dg_lbo_pkpm_diff *)eqn;
    c = gkyl_range_idx(&e->conf_range, idxg);
    ns = (const double *)gkyl_array_cfetch(e->auxfields.nuSum, c);
    nm = (const double *)gkyl_array_cfetch(e->auxfields.nuPrimMomsSum, c);
    if constexpr (ND == 1) {
      return k_lbo_pkpm_diff_surfvpar_1x1v_ser_p1::lbo_pkpm_diff_surfvpar_1x1v_ser_p1(
        xc, dx, ns, nm, ql, qc, qr, out
      );
    } else if constexpr (ND == 2) {
      return k_lbo_pkpm_diff_surfvpar_2x1v_ser_p1::lbo_pkpm_diff_surfvpar_2x1v_ser_p1(
        xc, dx, ns, nm, ql, qc, qr, out
      );
    } else {
      return k_lbo_pkpm_diff_surfvpar_3x1v_ser_p1::lbo_pkpm_diff_surfvpar_3x1v_ser_p1(
        xc, dx, ns, nm, ql, qc, qr, out
      );
    }
  } else {
    const ld_priv::dg_lbo_pkpm_drag *e = (const ld_priv::dg_lbo_pkpm_drag *)eqn;
    c = gkyl_range_idx(&e->conf_range, idxg);
    ns = (const double *)gkyl_array_cfetch(e->auxfields.nuSum, c);
    nm = (const double *)gkyl_array_cfetch(e->auxfields.nuPrimMomsSum, c);
    if constexpr (ND == 1) {
      return k_lbo_pkpm_drag_surfvpar_1x1v_ser_p1::lbo_pkpm_drag_surfvpar_1x1v_ser_p1(
        xc, dx, ns, nm, ql, qc, qr, out
      );
    } else if constexpr (ND == 2) {
      return k_lbo_pkpm_drag_surfvpar_2x1v_ser_p1::lbo_pkpm_drag_surfvpar_2x1v_ser_p1(
        xc, dx, ns, nm, ql, qc, qr, out
      );
    } else {
      return k_lbo_pkpm_drag_surfvpar_3x1v_ser_p1::lbo_pkpm_drag_surfvpar_3x1v_ser_p1(
        xc, dx, ns, nm, ql, qc, qr, out
      );
    }
  }
}

template <int ND, bool DIFF>
__device__ __forceinline__ double
lbo_bnd(
  const void *eqn, const double *xc, const double *dx, const int *idxg, int edge, const double *qe,
  const double *qs, double *out
)
{
  if (!lbo_check<ND, DIFF>(eqn, idxg)) {
    return 0.;
  }
  long c;
  const double *ns;
  const double *nm;
  if constexpr (DIFF) {
    const lf_priv::dg_lbo_pkpm_diff *e = (const lf_priv::dg_lbo_pkpm_diff *)eqn;
    c = gkyl_range_idx(&e->conf_range, idxg);
    ns = (const double *)gkyl_array_cfetch(e->auxfields.nuSum, c);
    nm = (const double *)gkyl_array_cfetch(e->auxfields.nuPrimMomsSum, c);
    if constexpr (ND == 1) {
      return k_lbo_pkpm_diff_boundary_surfvpar_1x1v_ser_p1::
        lbo_pkpm_diff_boundary_surfvpar_1x1v_ser_p1(xc, dx, ns, nm, edge, qs, qe, out);
    } else if constexpr (ND == 2) {
      return k_lbo_pkpm_diff_boundary_surfvpar_2x1v_ser_p1::
        lbo_pkpm_diff_boundary_surfvpar_2x1v_ser_p1(xc, dx, ns, nm, edge, qs, qe, out);
    } else {
      return k_lbo_pkpm_diff_boundary_surfvpar_3x1v_ser_p1::
        lbo_pkpm_diff_boundary_surfvpar_3x1v_ser_p1(xc, dx, ns, nm, edge, qs, qe, out);
    }
  } else {
    const ld_priv::dg_lbo_pkpm_drag *e = (const ld_priv::dg_lbo_pkpm_drag *)eqn;
    c = gkyl_range_idx(&e->conf_range, idxg);
    ns = (const double *)gkyl_array_cfetch(e->auxfields.nuSum, c);
    nm = (const double *)gkyl_array_cfetch(e->auxfields.nuPrimMomsSum, c);
    if constexpr (ND == 1) {
      return k_lbo_pkpm_drag_boundary_surfvpar_1x1v_ser_p1::
        lbo_pkpm_drag_boundary_surfvpar_1x1v_ser_p1(xc, dx, ns, nm, edge, qs, qe, out);
    } else if constexpr (ND == 2) {
      return k_lbo_pkpm_drag_boundary_surfvpar_2x1v_ser_p1::
        lbo_pkpm_drag_boundary_surfvpar_2x1v_ser_p1(xc, dx, ns, nm, edge, qs, qe, out);
    } else {
      return k_lbo_pkpm_drag_boundary_surfvpar_3x1v_ser_p1::
        lbo_pkpm_drag_boundary_surfvpar_3x1v_ser_p1(xc, dx, ns, nm, edge, qs, qe, out);
    }
  }
}

template <int CDIM, int PDIM, int KIND>
__global__ static void
pkpm_hyper_vol_ker(
  const struct gkyl_hyper_dg *up, const void *eqn, struct gkyl_range urange,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  __shared__ int s_idxc[PKPM_HYPER_FAST_THREADS * 4];
  __shared__ double s_xcc[PKPM_HYPER_FAST_THREADS * 4];
  int *idxc = &s_idxc[threadIdx.x * 4];
  double *xcc = &s_xcc[threadIdx.x * 4];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < urange.volume; linc1 += (unsigned long)blockDim.x * gridDim.x) {
    ph_decode<PDIM>(&urange, linc1, idxc);
    ph_center<PDIM>(&up->grid, idxc, xcc);
    long linc = ph_ridx<PDIM>(&urange, idxc);
    double cflr;
    if constexpr (KIND == PKPM_HYPER_VLASOV) {
      cflr = vp_vol<CDIM>(
        eqn, xcc, up->grid.dx, idxc, (const double *)gkyl_array_cfetch(fIn, linc),
        (double *)gkyl_array_fetch(rhs, linc)
      );
    } else if constexpr (KIND == PKPM_HYPER_EULER) {
      cflr = ep_vol<CDIM>(
        eqn, xcc, up->grid.dx, idxc, (const double *)gkyl_array_cfetch(fIn, linc),
        (double *)gkyl_array_fetch(rhs, linc)
      );
    } else if constexpr (KIND == PKPM_HYPER_LBO_DRAG) {
      cflr = lbo_vol<CDIM, false>(
        eqn, xcc, up->grid.dx, idxc, (const double *)gkyl_array_cfetch(fIn, linc),
        (double *)gkyl_array_fetch(rhs, linc)
      );
    } else {
      cflr = lbo_vol<CDIM, true>(
        eqn, xcc, up->grid.dx, idxc, (const double *)gkyl_array_cfetch(fIn, linc),
        (double *)gkyl_array_fetch(rhs, linc)
      );
    }
    ((double *)gkyl_array_fetch(cflrate, linc))[0] += cflr;
  }
}

template <int CDIM, int PDIM, int KIND, int DIR>
__global__ static void
pkpm_hyper_surf_ker(
  const struct gkyl_hyper_dg *up, const void *eqn, struct gkyl_range urange,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  __shared__ int s_idxc[PKPM_HYPER_FAST_THREADS * 4];
  __shared__ int s_idxl[PKPM_HYPER_FAST_THREADS * 4];
  __shared__ int s_idxr[PKPM_HYPER_FAST_THREADS * 4];
  __shared__ double s_xcc[PKPM_HYPER_FAST_THREADS * 4];
  int *idxc = &s_idxc[threadIdx.x * 4];
  int *idxl = &s_idxl[threadIdx.x * 4];
  int *idxr = &s_idxr[threadIdx.x * 4];
  double *xcc = &s_xcc[threadIdx.x * 4];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < urange.volume; linc1 += (unsigned long)blockDim.x * gridDim.x) {
    ph_decode<PDIM>(&urange, linc1, idxc);
    ph_center<PDIM>(&up->grid, idxc, xcc);
    long linc = ph_ridx<PDIM>(&urange, idxc);
#pragma unroll
    for (int e = 0; e < PDIM; ++e) {
      idxl[e] = idxc[e];
      idxr[e] = idxc[e];
    }
    bool is_lo = up->zero_flux_flags[DIR] && idxc[DIR] == urange.lower[DIR];
    bool is_up = up->zero_flux_flags[DIR + PDIM] && idxc[DIR] == urange.upper[DIR];
    double cfls = 0.0;
    if (is_lo && is_up) {
      // Pure zero-flux advection/drag faces cancel on a singleton cell; LBO-PKPM diffusion
      // and Euler-PKPM both-ZF singletons delegate to stock hyper_dg_cu at host dispatch.
      continue;
    } else if (is_lo || is_up) {
      int edge = is_lo ? -1 : 1;
      idxl[DIR] = idxc[DIR] - edge;
      long linl = ph_ridx<PDIM>(&urange, idxl);
      const double *qe = (const double *)gkyl_array_cfetch(fIn, linl);
      const double *qs = (const double *)gkyl_array_cfetch(fIn, linc);
      double *out = (double *)gkyl_array_fetch(rhs, linc);
      if constexpr (KIND == PKPM_HYPER_VLASOV) {
        if constexpr (DIR == CDIM) {
          cfls = vp_bnd<CDIM>(eqn, xcc, up->grid.dx, idxc, idxl, edge, qe, qs, out);
        }
      } else if constexpr (KIND == PKPM_HYPER_EULER) {
        // euler_pkpm boundary_surf_term is an exact no-op
      } else {
        if constexpr (DIR == CDIM) {
          cfls = lbo_bnd<CDIM, KIND == PKPM_HYPER_LBO_DIFF>(
            eqn, xcc, up->grid.dx, idxc, edge, qe, qs, out
          );
        }
      }
    } else {
      idxl[DIR] = idxc[DIR] - 1;
      idxr[DIR] = idxc[DIR] + 1;
      long linl = ph_ridx<PDIM>(&urange, idxl);
      long linr = ph_ridx<PDIM>(&urange, idxr);
      const double *ql = (const double *)gkyl_array_cfetch(fIn, linl);
      const double *qc = (const double *)gkyl_array_cfetch(fIn, linc);
      const double *qr = (const double *)gkyl_array_cfetch(fIn, linr);
      double *out = (double *)gkyl_array_fetch(rhs, linc);
      if constexpr (KIND == PKPM_HYPER_VLASOV) {
        cfls = vp_surf<CDIM, DIR>(eqn, xcc, up->grid.dx, idxl, idxc, idxr, ql, qc, qr, out);
      } else if constexpr (KIND == PKPM_HYPER_EULER) {
        cfls = ep_surf<CDIM, DIR>(eqn, xcc, up->grid.dx, idxl, idxc, idxr, ql, qc, qr, out);
      } else {
        if constexpr (DIR == CDIM) {
          cfls = lbo_surf<CDIM, KIND == PKPM_HYPER_LBO_DIFF>(
            eqn, xcc, up->grid.dx, idxc, ql, qc, qr, out
          );
        }
      }
    }
    ((double *)gkyl_array_fetch(cflrate, linc))[0] += cfls;
  }
}

template <int CDIM, int PDIM, int KIND, int DIR>
void
ph_launch_surf(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *r, const struct gkyl_array *fIn,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (r->volume <= 0) {
    return;
  }
  int nblocks = gkyl_cu_nblocks_capped(r->volume, PKPM_HYPER_FAST_THREADS, 65535);
  if (nblocks <= 0) {
    return;
  }
  pkpm_hyper_surf_ker<CDIM, PDIM, KIND, DIR>
    <<<nblocks, PKPM_HYPER_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, (const void *)up->equation->on_dev, *r, fIn->on_dev, cflrate->on_dev, rhs->on_dev
    );
}

template <int CDIM, int PDIM, int KIND>
void
ph_launch(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *r, const struct gkyl_array *fIn,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (r->volume <= 0) {
    return;
  }
  int nblocks = gkyl_cu_nblocks_capped(r->volume, PKPM_HYPER_FAST_THREADS, 65535);
  if (nblocks <= 0) {
    return;
  }
  if (up->update_vol_term) {
    pkpm_hyper_vol_ker<CDIM, PDIM, KIND>
      <<<nblocks, PKPM_HYPER_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
        up->on_dev, (const void *)up->equation->on_dev, *r, fIn->on_dev, cflrate->on_dev,
        rhs->on_dev
      );
  }
  for (int d = 0; d < up->num_up_dirs; ++d) {
    int dir = up->update_dirs[d];
    if constexpr (KIND == PKPM_HYPER_LBO_DRAG || KIND == PKPM_HYPER_LBO_DIFF) {
      if (dir != CDIM) {
        continue;
      }
      ph_launch_surf<CDIM, PDIM, KIND, CDIM>(up, r, fIn, cflrate, rhs);
    } else {
      if (dir == 0) {
        ph_launch_surf<CDIM, PDIM, KIND, 0>(up, r, fIn, cflrate, rhs);
      } else if constexpr (PDIM > 1) {
        if (dir == 1) {
          ph_launch_surf<CDIM, PDIM, KIND, 1>(up, r, fIn, cflrate, rhs);
        } else if constexpr (PDIM > 2) {
          if (dir == 2) {
            ph_launch_surf<CDIM, PDIM, KIND, 2>(up, r, fIn, cflrate, rhs);
          } else if constexpr (PDIM > 3) {
            ph_launch_surf<CDIM, PDIM, KIND, 3>(up, r, fIn, cflrate, rhs);
          }
        }
      }
    }
  }
}

bool
basis_conf_p1(int cdim, int num_basis)
{
  return cdim >= 1 && cdim <= 3 && num_basis == (1 << cdim);
}

bool
basis_phase_hybrid_p1(int cdim, int num_basis)
{
  return cdim >= 1 && cdim <= 3 && num_basis == 3 * (1 << cdim);
}

bool
dirs_in_bounds(const struct gkyl_hyper_dg *up, int ndim)
{
  for (int d = 0; d < up->num_up_dirs; ++d) {
    if (up->update_dirs[d] < 0 || up->update_dirs[d] >= ndim) {
      return false;
    }
  }
  return true;
}

} // namespace

extern "C" void gkyl_vlasov_pkpm_free(const struct gkyl_ref_count *ref);
extern "C" void gkyl_euler_pkpm_free(const struct gkyl_ref_count *ref);
extern "C" void gkyl_lbo_pkpm_drag_free(const struct gkyl_ref_count *ref);
extern "C" void gkyl_lbo_pkpm_diff_free(const struct gkyl_ref_count *ref);

extern "C" bool
gkyl_dg_vlasov_pkpm_hyper_fast_supported(const struct gkyl_hyper_dg *up)
{
  if (!up || !up->on_dev || !up->equation || !up->equation->on_dev) {
    return false;
  }
  if (up->equation->ref_count.free != gkyl_vlasov_pkpm_free) {
    return false;
  }
  const vp_priv::dg_vlasov_pkpm *e = (const vp_priv::dg_vlasov_pkpm *)up->equation;
  int cdim = e->cdim, pdim = e->pdim;
  // The 3x1v direct kernels spill at ptxas -O3; keep them on the stock path.
  if ((cdim != 1 && cdim != 2) || pdim != cdim + 1) {
    return false;
  }
  return basis_phase_hybrid_p1(cdim, up->num_basis) && up->ndim == pdim && dirs_in_bounds(up, pdim);
}

extern "C" bool
gkyl_dg_euler_pkpm_hyper_fast_supported(const struct gkyl_hyper_dg *up)
{
  if (!up || !up->on_dev || !up->equation || !up->equation->on_dev) {
    return false;
  }
  if (up->equation->ref_count.free != gkyl_euler_pkpm_free) {
    return false;
  }
  int cdim = up->ndim;
  return cdim >= 1 && cdim <= 3 && basis_conf_p1(cdim, up->num_basis) && dirs_in_bounds(up, cdim);
}

template <bool DIFF>
static bool
lbo_fast_supported(const struct gkyl_hyper_dg *up)
{
  if (!up || !up->on_dev || !up->equation || !up->equation->on_dev) {
    return false;
  }
  if (up->equation->ref_count.free != (DIFF ? gkyl_lbo_pkpm_diff_free : gkyl_lbo_pkpm_drag_free)) {
    return false;
  }
  int pdim, cdim, nb;
  if constexpr (DIFF) {
    const lf_priv::dg_lbo_pkpm_diff *e = (const lf_priv::dg_lbo_pkpm_diff *)up->equation;
    pdim = e->pdim;
    cdim = e->cdim;
    nb = e->num_cbasis;
  } else {
    const ld_priv::dg_lbo_pkpm_drag *e = (const ld_priv::dg_lbo_pkpm_drag *)up->equation;
    pdim = e->pdim;
    cdim = e->cdim;
    nb = e->num_cbasis;
  }
  if (cdim < 1 || cdim > 3 || pdim != cdim + 1 || !basis_conf_p1(cdim, nb)) {
    return false;
  }
  if constexpr (DIFF) {
    if (cdim == 3) {
      return false;
    }
  }
  return basis_phase_hybrid_p1(cdim, up->num_basis) && up->ndim == pdim && dirs_in_bounds(up, pdim);
}

extern "C" bool
gkyl_dg_lbo_pkpm_drag_hyper_fast_supported(const struct gkyl_hyper_dg *up)
{
  return lbo_fast_supported<false>(up);
}

extern "C" bool
gkyl_dg_lbo_pkpm_diff_hyper_fast_supported(const struct gkyl_hyper_dg *up)
{
  return lbo_fast_supported<true>(up);
}

extern "C" bool
gkyl_dg_vlasov_pkpm_hyper_fast_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (!gkyl_dg_vlasov_pkpm_hyper_fast_supported(up)) {
    return false;
  }
  const vp_priv::dg_vlasov_pkpm *e = (const vp_priv::dg_vlasov_pkpm *)up->equation;
  int cdim = e->cdim;
  if (e->auxfields.bvar == 0 || e->auxfields.bvar_surf == 0 || e->auxfields.pkpm_prim == 0 ||
      e->auxfields.pkpm_prim_surf == 0 || e->auxfields.max_b == 0 || e->auxfields.pkpm_lax == 0 ||
      e->auxfields.div_b == 0 || e->auxfields.pkpm_accel_vars == 0 ||
      e->auxfields.g_dist_source == 0) {
    return false;
  }
  if (!update_range || update_range->ndim != up->ndim || !fIn || !cflrate || !rhs) {
    return false;
  }
  if (update_range->volume <= 0) {
    return true;
  }
  for (int d = 0; d < up->num_up_dirs; ++d) {
    int dir = up->update_dirs[d];
    if (dir < cdim && up->zero_flux_flags[dir] && up->zero_flux_flags[dir + up->ndim] &&
        update_range->lower[dir] == update_range->upper[dir]) {
      return false;
    }
  }
  if (cdim == 1) {
    ph_launch<1, 2, PKPM_HYPER_VLASOV>(up, update_range, fIn, cflrate, rhs);
  } else {
    ph_launch<2, 3, PKPM_HYPER_VLASOV>(up, update_range, fIn, cflrate, rhs);
  }
  return true;
}

extern "C" bool
gkyl_dg_euler_pkpm_hyper_fast_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (!gkyl_dg_euler_pkpm_hyper_fast_supported(up)) {
    return false;
  }
  int cdim = up->ndim;
  const ep_priv::dg_euler_pkpm *e = (const ep_priv::dg_euler_pkpm *)up->equation;
  if (e->auxfields.vlasov_pkpm_moms == 0 || e->auxfields.pkpm_prim == 0 ||
      e->auxfields.pkpm_prim_surf == 0 || e->auxfields.pkpm_p_ij == 0 ||
      e->auxfields.pkpm_lax == 0 || e->auxfields.pkpm_penalization == 0) {
    return false;
  }
  if (!update_range || update_range->ndim != up->ndim || !fIn || !cflrate || !rhs) {
    return false;
  }
  if (update_range->volume <= 0) {
    return true;
  }
  for (int d = 0; d < up->num_up_dirs; ++d) {
    int dir = up->update_dirs[d];
    if (up->zero_flux_flags[dir] && up->zero_flux_flags[dir + cdim] &&
        update_range->lower[dir] == update_range->upper[dir]) {
      return false;
    }
  }
  if (cdim == 1) {
    ph_launch<1, 1, PKPM_HYPER_EULER>(up, update_range, fIn, cflrate, rhs);
  } else if (cdim == 2) {
    ph_launch<2, 2, PKPM_HYPER_EULER>(up, update_range, fIn, cflrate, rhs);
  } else {
    ph_launch<3, 3, PKPM_HYPER_EULER>(up, update_range, fIn, cflrate, rhs);
  }
  return true;
}

template <bool DIFF>
static bool
lbo_fast(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (!lbo_fast_supported<DIFF>(up)) {
    return false;
  }
  int cdim;
  const void *a1;
  const void *a2;
  if constexpr (DIFF) {
    const lf_priv::dg_lbo_pkpm_diff *e = (const lf_priv::dg_lbo_pkpm_diff *)up->equation;
    cdim = e->cdim;
    a1 = e->auxfields.nuSum;
    a2 = e->auxfields.nuPrimMomsSum;
  } else {
    const ld_priv::dg_lbo_pkpm_drag *e = (const ld_priv::dg_lbo_pkpm_drag *)up->equation;
    cdim = e->cdim;
    a1 = e->auxfields.nuSum;
    a2 = e->auxfields.nuPrimMomsSum;
  }
  if (a1 == 0 || a2 == 0) {
    return false;
  }
  if (!update_range || update_range->ndim != up->ndim || !fIn || !cflrate || !rhs) {
    return false;
  }
  if (update_range->volume <= 0) {
    return true;
  }
  if constexpr (DIFF) {
    // LBO-PKPM diffusion boundary kernels carry non-flux skin-cell stiffness terms
    // (temp_F_0_edge / temp_G_1_edge) that do not cancel on a both-zero-flux singleton;
    // delegate that single-cell case to stock hyper_dg_cu inclusion-exclusion B(-1)+B(+1)-S.
    if (update_range->lower[cdim] == update_range->upper[cdim] && up->zero_flux_flags[cdim] &&
        up->zero_flux_flags[cdim + cdim + 1]) {
      return false;
    }
  }
  if (cdim == 1) {
    if constexpr (DIFF) {
      ph_launch<1, 2, PKPM_HYPER_LBO_DIFF>(up, update_range, fIn, cflrate, rhs);
    } else {
      ph_launch<1, 2, PKPM_HYPER_LBO_DRAG>(up, update_range, fIn, cflrate, rhs);
    }
  } else if (cdim == 2) {
    if constexpr (DIFF) {
      ph_launch<2, 3, PKPM_HYPER_LBO_DIFF>(up, update_range, fIn, cflrate, rhs);
    } else {
      ph_launch<2, 3, PKPM_HYPER_LBO_DRAG>(up, update_range, fIn, cflrate, rhs);
    }
  } else {
    ph_launch<3, 4, PKPM_HYPER_LBO_DRAG>(up, update_range, fIn, cflrate, rhs);
  }
  return true;
}

extern "C" bool
gkyl_dg_lbo_pkpm_drag_hyper_fast_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  return lbo_fast<false>(up, update_range, fIn, cflrate, rhs);
}

extern "C" bool
gkyl_dg_lbo_pkpm_diff_hyper_fast_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  return lbo_fast<true>(up, update_range, fIn, cflrate, rhs);
}

extern "C" bool
gkyl_dg_pkpm_hyper_fast_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (gkyl_dg_vlasov_pkpm_hyper_fast_cu(up, update_range, fIn, cflrate, rhs)) {
    return true;
  }
  if (gkyl_dg_euler_pkpm_hyper_fast_cu(up, update_range, fIn, cflrate, rhs)) {
    return true;
  }
  if (gkyl_dg_lbo_pkpm_drag_hyper_fast_cu(up, update_range, fIn, cflrate, rhs)) {
    return true;
  }
  return gkyl_dg_lbo_pkpm_diff_hyper_fast_cu(up, update_range, fIn, cflrate, rhs);
}

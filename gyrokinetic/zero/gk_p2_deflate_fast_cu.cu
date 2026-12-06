/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) fast paths for the remaining gyrokinetic stack-floor
// operations:
//   - deflate_zsurf (2x/3x serendipity p=1,2, lower/upper edge)
//   - prim_lbo_gyrokinetic 3x2v serendipity p=2 self primitive moments (N = 40, too wide for the
//     single-warp LU path; assembled via 5 disjoint if-constexpr part kernels into gkyl_nmat and
//     solved with batched LU, achieving 0 B stack and 0 B spill on sm_80 and sm_120).
//     3x2v p=2 cross stays on the stock fallback: even a single energy-RHS entry of the generated
//     cross kernel exceeds 255 registers and spills (168 B sm_80, 200 B sm_120).
//   - dg_diffusion_gyrokinetic order-2 hyper_dg update via per-term (vol / surf_dir / bnd_dir)
//     kernels for all zero-spill regimes: 1x1v p=1,2 (const/var), 1x2v p=1,2 (const/var),
//     2x2v p=1 (const/var), 2x2v p=2 (const), and 3x2v p=1 (const). High-register varcoeff/3x2v-p2
//     subcases that spill in unmodified Maxima code stay on stock fallback.
//
// Canonical generated kernels are included inside private namespaces and called directly so there
// are zero indirect device function-pointer calls and zero symbol collisions with RDC objects.

#include <stdint.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_deflate_surf_kernels.h>
#include <gkyl_deflate_zsurf.h>
#include <gkyl_dg_diffusion_gyrokinetic.h>
#include <gkyl_dg_diffusion_gyrokinetic_kernels.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_mat.h>
#include <gkyl_prim_lbo_gyrokinetic_kernels.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
}

// The primitive-moment system helpers (batched LU types, gkyl_nmat resize) are header-only C++ and
// are shared with the stock advances.
extern "C++" {
#include <gkyl_prim_lbo_calc_priv.h>
#include <gkyl_prim_lbo_cross_calc_priv.h>
}

#include <gkyl_hyper_dg_priv.h>

// The diffusion equation struct and its dispatch metadata, without the kernel tables (whose
// device function pointers belong to the RDC objects).
#define GKYL_DG_DIFFUSION_GYROKINETIC_NO_KERN_TABLES
#include <gkyl_dg_diffusion_gyrokinetic_priv.h>
#undef GKYL_DG_DIFFUSION_GYROKINETIC_NO_KERN_TABLES

// ---------------------------------------------------------------------------------------------
// Canonical generated kernels, one private namespace per source family.
// ---------------------------------------------------------------------------------------------

namespace gk_deflate_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/deflate_surf/deflate_surf_2x_ser_p1.c"
#include "../ker/deflate_surf/deflate_surf_2x_ser_p2.c"
#include "../ker/deflate_surf/deflate_surf_3x_ser_p1.c"
#include "../ker/deflate_surf/deflate_surf_3x_ser_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gk_deflate_inl

#pragma nv_diag_suppress 177
namespace gk_dgk_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_vol_1x_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_vol_1x_ser_p2.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_vol_2x_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_vol_2x_ser_p2.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_vol_3x_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_surfx_1x1v_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_surfx_1x1v_ser_p2.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_surfx_1x2v_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_surfx_1x2v_ser_p2.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_surfx_2x2v_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_surfx_2x2v_ser_p2.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_surfx_3x2v_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_surfy_2x2v_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_surfy_2x2v_ser_p2.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_surfy_3x2v_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_surfz_3x2v_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_boundary_surfx_1x1v_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_boundary_surfx_1x1v_ser_p2.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_boundary_surfx_1x2v_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_boundary_surfx_1x2v_ser_p2.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_boundary_surfx_2x2v_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_boundary_surfx_2x2v_ser_p2.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_boundary_surfx_3x2v_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_boundary_surfy_2x2v_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_boundary_surfy_2x2v_ser_p2.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_boundary_surfy_3x2v_ser_p1.c"
#include "../ker/dg_diffusion_gyrokinetic/dg_diffusion_gyrokinetic_order2_boundary_surfz_3x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gk_dgk_inl
#pragma nv_diag_default 177

// Compile-time partition for gyrokinetic_self_prim_moments_3x2v_ser_p2 (N = 40).
// Every (tag, r, c) in the generated kernel is a compile-time constant, so if-constexpr discards
// the untaken branches at front-end time: each of the 5 disjoint parts compiles in < 0.5s with
// 0 B stack and 0 B spill on both sm_80 and sm_120.
namespace
{

template <int PART>
__host__ __device__ constexpr bool
gk_lbo_self_take(int tag, size_t r, size_t c)
{
  if constexpr (PART == 0) {
    return r < 20;
  } else if constexpr (PART == 1) {
    return r >= 20 && tag == PRIM_LBO_CROSS_CALC_CU_TAG_A && c < 20;
  } else if constexpr (PART == 2) {
    return r >= 20 && r < 30 && tag == PRIM_LBO_CROSS_CALC_CU_TAG_A && c >= 20;
  } else if constexpr (PART == 3) {
    return r >= 30 && tag == PRIM_LBO_CROSS_CALC_CU_TAG_A && c >= 20;
  } else {
    return r >= 20 && tag == PRIM_LBO_CROSS_CALC_CU_TAG_rhs;
  }
}

template <int ND>
__device__ __forceinline__ void
gk_inv_idx(const struct gkyl_range *range, unsigned long loc, int *idx)
{
  unsigned long n = loc;
#pragma unroll
  for (int d = 0; d < ND; ++d) {
    const unsigned long iac = (unsigned long)range->iac[d + 1];
    const unsigned long quot = n / iac;
    n -= quot * iac;
    idx[d] = (int)quot + range->lower[d];
  }
}

template <int ND>
__device__ __forceinline__ long
gk_range_idx(const struct gkyl_range *range, const int *idx)
{
  long lin = range->ac[0];
#pragma unroll
  for (int d = 0; d < ND; ++d) {
    lin += (long)range->ac[d + 1] * (long)idx[d];
  }
  return lin;
}

} // namespace

#define GK_LBO_SELF_MAT_SET(PART, mat, r, c, val)                              \
  do {                                                                         \
    if constexpr (gk_lbo_self_take<PART>(                                      \
                    PRIM_LBO_CROSS_CALC_CU_TAG_##mat, (size_t)(r), (size_t)(c) \
                  )) {                                                         \
      (mat)->data[(size_t)(c) * (mat)->nr + (size_t)(r)] = (val);              \
    }                                                                          \
  } while (0)

namespace gk_lbo_self_p0
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#define gkyl_mat_set(mat, r, c, val) GK_LBO_SELF_MAT_SET(0, mat, r, c, val)
#include "../ker/lbo_gyrokinetic/gyrokinetic_self_prim_moments_3x2v_ser_p2.c"
#undef gkyl_mat_set
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gk_lbo_self_p0

namespace gk_lbo_self_p1
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#define gkyl_mat_set(mat, r, c, val) GK_LBO_SELF_MAT_SET(1, mat, r, c, val)
#include "../ker/lbo_gyrokinetic/gyrokinetic_self_prim_moments_3x2v_ser_p2.c"
#undef gkyl_mat_set
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gk_lbo_self_p1

namespace gk_lbo_self_p2
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#define gkyl_mat_set(mat, r, c, val) GK_LBO_SELF_MAT_SET(2, mat, r, c, val)
#include "../ker/lbo_gyrokinetic/gyrokinetic_self_prim_moments_3x2v_ser_p2.c"
#undef gkyl_mat_set
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gk_lbo_self_p2

namespace gk_lbo_self_p3
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#define gkyl_mat_set(mat, r, c, val) GK_LBO_SELF_MAT_SET(3, mat, r, c, val)
#include "../ker/lbo_gyrokinetic/gyrokinetic_self_prim_moments_3x2v_ser_p2.c"
#undef gkyl_mat_set
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gk_lbo_self_p3

namespace gk_lbo_self_p4
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#define gkyl_mat_set(mat, r, c, val) GK_LBO_SELF_MAT_SET(4, mat, r, c, val)
#include "../ker/lbo_gyrokinetic/gyrokinetic_self_prim_moments_3x2v_ser_p2.c"
#undef gkyl_mat_set
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gk_lbo_self_p4

#undef GK_LBO_SELF_MAT_SET

namespace
{

// ---------------------------------------------------------------------------------------------
// deflate_zsurf fast path.
// ---------------------------------------------------------------------------------------------

template <int CDIM, int EDGE, int P>
__device__ __forceinline__ void
gk_deflate_call(const double *fld, double *fld_deflated)
{
  if constexpr (CDIM == 2 && EDGE == 0 && P == 1) {
    gk_deflate_inl::deflate_surfy_lower_2x_ser_p1(fld, fld_deflated);
  } else if constexpr (CDIM == 2 && EDGE == 1 && P == 1) {
    gk_deflate_inl::deflate_surfy_upper_2x_ser_p1(fld, fld_deflated);
  } else if constexpr (CDIM == 2 && EDGE == 0 && P == 2) {
    gk_deflate_inl::deflate_surfy_lower_2x_ser_p2(fld, fld_deflated);
  } else if constexpr (CDIM == 2 && EDGE == 1 && P == 2) {
    gk_deflate_inl::deflate_surfy_upper_2x_ser_p2(fld, fld_deflated);
  } else if constexpr (CDIM == 3 && EDGE == 0 && P == 1) {
    gk_deflate_inl::deflate_surfz_lower_3x_ser_p1(fld, fld_deflated);
  } else if constexpr (CDIM == 3 && EDGE == 1 && P == 1) {
    gk_deflate_inl::deflate_surfz_upper_3x_ser_p1(fld, fld_deflated);
  } else if constexpr (CDIM == 3 && EDGE == 0 && P == 2) {
    gk_deflate_inl::deflate_surfz_lower_3x_ser_p2(fld, fld_deflated);
  } else if constexpr (CDIM == 3 && EDGE == 1 && P == 2) {
    gk_deflate_inl::deflate_surfz_upper_3x_ser_p2(fld, fld_deflated);
  }
}

template <int CDIM, int EDGE, int P>
__global__ static void
gk_deflate_fast_ker(
  int num_basis, int num_deflated_basis, int zidx, struct gkyl_range range,
  struct gkyl_range deflated_range, const struct gkyl_array *field,
  struct gkyl_array *deflated_field, int ncomp
)
{
  constexpr int NDD = CDIM - 1;
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)deflated_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    unsigned long rem = linc1;
    long linc_deflated = deflated_range.ac[0];
    long linc = range.ac[0];
#pragma unroll
    for (int d = 0; d < NDD; ++d) {
      const unsigned long iac = (unsigned long)deflated_range.iac[d + 1];
      const unsigned long quot = rem / iac;
      rem -= quot * iac;
      const int i = (int)quot + deflated_range.lower[d];
      linc_deflated += (long)deflated_range.ac[d + 1] * (long)i;
      linc += (long)range.ac[d + 1] * (long)i;
    }
    linc += (long)range.ac[CDIM] * (long)zidx;

    const double *fld = (const double *)gkyl_array_cfetch(field, linc);
    double *fld_deflated = (double *)gkyl_array_fetch(deflated_field, linc_deflated);
    for (int c = 0; c < ncomp; c++) {
      gk_deflate_call<CDIM, EDGE, P>(
        &fld[(size_t)c * (size_t)num_basis], &fld_deflated[(size_t)c * (size_t)num_deflated_basis]
      );
    }
  }
}

// ---------------------------------------------------------------------------------------------
// prim_lbo_gyrokinetic 3x2v p2 self (N = 2 * 20 = 40) 5-part direct batched-LU path.
// ---------------------------------------------------------------------------------------------

constexpr int GK_LBO_3X2V_P2_NC = 20;
constexpr int GK_LBO_3X2V_P2_N = 2 * GK_LBO_3X2V_P2_NC;

__global__ static void
gk_lbo_clear_ker(struct gkyl_nmat *As, struct gkyl_nmat *xs, struct gkyl_range conf_rng)
{
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_rng.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    struct gkyl_mat lhs = gkyl_nmat_get(As, (size_t)linc1);
    struct gkyl_mat rhs = gkyl_nmat_get(xs, (size_t)linc1);
    for (size_t i = 0; i < (size_t)GK_LBO_3X2V_P2_N * (size_t)GK_LBO_3X2V_P2_N; ++i) {
      lhs.data[i] = 0.0;
    }
    for (size_t i = 0; i < (size_t)GK_LBO_3X2V_P2_N; ++i) {
      rhs.data[i] = 0.0;
    }
  }
}

template <int PART>
__global__ static void
gk_lbo_self_set_part_ker(
  struct gkyl_nmat *As, struct gkyl_nmat *xs, struct gkyl_range conf_rng,
  const struct gkyl_array *moms, const struct gkyl_array *boundary_corrections,
  const struct gkyl_array *nu
)
{
  int idx[3];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_rng.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gk_inv_idx<3>(&conf_rng, linc1, idx);
    long start = gk_range_idx<3>(&conf_rng, idx);
    struct gkyl_mat lhs = gkyl_nmat_get(As, (size_t)linc1);
    struct gkyl_mat rhs = gkyl_nmat_get(xs, (size_t)linc1);
    const double *m = (const double *)gkyl_array_cfetch(moms, start);
    const double *bc = (const double *)gkyl_array_cfetch(boundary_corrections, start);
    const double *nuc = (const double *)gkyl_array_cfetch(nu, start);
    if constexpr (PART == 0) {
      gk_lbo_self_p0::gyrokinetic_self_prim_moments_3x2v_ser_p2(&lhs, &rhs, m, bc, nuc);
    } else if constexpr (PART == 1) {
      gk_lbo_self_p1::gyrokinetic_self_prim_moments_3x2v_ser_p2(&lhs, &rhs, m, bc, nuc);
    } else if constexpr (PART == 2) {
      gk_lbo_self_p2::gyrokinetic_self_prim_moments_3x2v_ser_p2(&lhs, &rhs, m, bc, nuc);
    } else if constexpr (PART == 3) {
      gk_lbo_self_p3::gyrokinetic_self_prim_moments_3x2v_ser_p2(&lhs, &rhs, m, bc, nuc);
    } else {
      gk_lbo_self_p4::gyrokinetic_self_prim_moments_3x2v_ser_p2(&lhs, &rhs, m, bc, nuc);
    }
  }
}

__global__ static void
gk_lbo_copy_ker(
  struct gkyl_nmat *xs, struct gkyl_range conf_rng, int nc, int udim,
  struct gkyl_array *prim_moms_out
)
{
  int idx[3];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_rng.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gk_inv_idx<3>(&conf_rng, linc1, idx);
    long start = gk_range_idx<3>(&conf_rng, idx);
    struct gkyl_mat x = gkyl_nmat_get(xs, (size_t)linc1);
    double *out = (double *)gkyl_array_fetch(prim_moms_out, start);
    for (size_t i = 0; i < (size_t)(udim + 1) * (size_t)nc; ++i) {
      out[i] = x.data[i];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// dg_diffusion_gyrokinetic order-2 per-term hyper_dg fast path.
// ---------------------------------------------------------------------------------------------

template <int CDIM>
__device__ __forceinline__ const double *
gk_dgk_coeff(const struct dg_diffusion_gyrokinetic *d, const int *idx)
{
  if (d->const_coeff) {
    return (const double *)gkyl_array_cfetch(d->auxfields.D, 0);
  }
  return (const double *)gkyl_array_cfetch(d->auxfields.D, gk_range_idx<CDIM>(&d->diff_range, idx));
}

template <int CDIM>
__device__ __forceinline__ const double *
gk_dgk_jacinv(const struct dg_diffusion_gyrokinetic *d, const int *idx)
{
  return (const double *)gkyl_array_cfetch(
    d->auxfields.jacobgeo_inv, gk_range_idx<CDIM>(&d->diff_range, idx)
  );
}

template <int CDIM, int P, bool CONST>
__device__ __forceinline__ double
gk_dgk_vol(
  int dirs_idx, const double *w, const double *dx, const double *coeff, const double *jac,
  const double *q, double *out
)
{
  if constexpr (CDIM == 1 && P == 1 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_1x_ser_p1_constcoeff_diffdirsx(
      w, dx, coeff, jac, q, out
    );
  } else if constexpr (CDIM == 1 && P == 1 && !CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_1x_ser_p1_varcoeff_diffdirsx(
      w, dx, coeff, jac, q, out
    );
  } else if constexpr (CDIM == 1 && P == 2 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_1x_ser_p2_constcoeff_diffdirsx(
      w, dx, coeff, jac, q, out
    );
  } else if constexpr (CDIM == 1 && P == 2 && !CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_1x_ser_p2_varcoeff_diffdirsx(
      w, dx, coeff, jac, q, out
    );
  } else if constexpr (CDIM == 2 && P == 1 && CONST) {
    if (dirs_idx == 0) {
      return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_2x_ser_p1_constcoeff_diffdirsx(
        w, dx, coeff, jac, q, out
      );
    }
    if (dirs_idx == 1) {
      return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_2x_ser_p1_constcoeff_diffdirsy(
        w, dx, coeff, jac, q, out
      );
    }
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_2x_ser_p1_constcoeff_diffdirsxy(
      w, dx, coeff, jac, q, out
    );
  } else if constexpr (CDIM == 2 && P == 1 && !CONST) {
    if (dirs_idx == 0) {
      return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_2x_ser_p1_varcoeff_diffdirsx(
        w, dx, coeff, jac, q, out
      );
    }
    if (dirs_idx == 1) {
      return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_2x_ser_p1_varcoeff_diffdirsy(
        w, dx, coeff, jac, q, out
      );
    }
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_2x_ser_p1_varcoeff_diffdirsxy(
      w, dx, coeff, jac, q, out
    );
  } else if constexpr (CDIM == 2 && P == 2 && CONST) {
    if (dirs_idx == 0) {
      return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_2x_ser_p2_constcoeff_diffdirsx(
        w, dx, coeff, jac, q, out
      );
    }
    if (dirs_idx == 1) {
      return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_2x_ser_p2_constcoeff_diffdirsy(
        w, dx, coeff, jac, q, out
      );
    }
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_2x_ser_p2_constcoeff_diffdirsxy(
      w, dx, coeff, jac, q, out
    );
  } else if constexpr (CDIM == 3 && P == 1 && CONST) {
    if (dirs_idx == 0) {
      return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_3x_ser_p1_constcoeff_diffdirsx(
        w, dx, coeff, jac, q, out
      );
    }
    if (dirs_idx == 1) {
      return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_3x_ser_p1_constcoeff_diffdirsy(
        w, dx, coeff, jac, q, out
      );
    }
    if (dirs_idx == 2) {
      return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_3x_ser_p1_constcoeff_diffdirsxy(
        w, dx, coeff, jac, q, out
      );
    }
    if (dirs_idx == 3) {
      return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_3x_ser_p1_constcoeff_diffdirsz(
        w, dx, coeff, jac, q, out
      );
    }
    if (dirs_idx == 4) {
      return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_3x_ser_p1_constcoeff_diffdirsxz(
        w, dx, coeff, jac, q, out
      );
    }
    if (dirs_idx == 5) {
      return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_3x_ser_p1_constcoeff_diffdirsyz(
        w, dx, coeff, jac, q, out
      );
    }
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_vol_3x_ser_p1_constcoeff_diffdirsxyz(
      w, dx, coeff, jac, q, out
    );
  }
  return 0.0;
}

template <int CDIM, int VDIM, int DIR, int P, bool CONST>
__device__ __forceinline__ double
gk_dgk_surf(
  const double *w, const double *dx, const double *coeff, const double *jac, const double *ql,
  const double *qc, const double *qr, double *out
)
{
  if constexpr (CDIM == 1 && VDIM == 1 && DIR == 0 && P == 1 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfx_1x1v_ser_p1_constcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 1 && VDIM == 1 && DIR == 0 && P == 1 && !CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfx_1x1v_ser_p1_varcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 1 && VDIM == 1 && DIR == 0 && P == 2 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfx_1x1v_ser_p2_constcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 1 && VDIM == 1 && DIR == 0 && P == 2 && !CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfx_1x1v_ser_p2_varcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 1 && VDIM == 2 && DIR == 0 && P == 1 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfx_1x2v_ser_p1_constcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 1 && VDIM == 2 && DIR == 0 && P == 1 && !CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfx_1x2v_ser_p1_varcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 1 && VDIM == 2 && DIR == 0 && P == 2 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfx_1x2v_ser_p2_constcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 1 && VDIM == 2 && DIR == 0 && P == 2 && !CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfx_1x2v_ser_p2_varcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 2 && VDIM == 2 && DIR == 0 && P == 1 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfx_2x2v_ser_p1_constcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 2 && VDIM == 2 && DIR == 0 && P == 1 && !CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfx_2x2v_ser_p1_varcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 2 && VDIM == 2 && DIR == 1 && P == 1 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfy_2x2v_ser_p1_constcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 2 && VDIM == 2 && DIR == 1 && P == 1 && !CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfy_2x2v_ser_p1_varcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 2 && VDIM == 2 && DIR == 0 && P == 2 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfx_2x2v_ser_p2_constcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 2 && VDIM == 2 && DIR == 1 && P == 2 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfy_2x2v_ser_p2_constcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 3 && VDIM == 2 && DIR == 0 && P == 1 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfx_3x2v_ser_p1_constcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 3 && VDIM == 2 && DIR == 1 && P == 1 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfy_3x2v_ser_p1_constcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  } else if constexpr (CDIM == 3 && VDIM == 2 && DIR == 2 && P == 1 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_surfz_3x2v_ser_p1_constcoeff(
      w, dx, coeff, jac, ql, qc, qr, out
    );
  }
  return 0.0;
}

template <int CDIM, int VDIM, int DIR, int P, bool CONST>
__device__ __forceinline__ double
gk_dgk_bnd(
  const double *w, const double *dx, const double *coeff, const double *jac, int edge,
  const double *q_edge, const double *q_skin, double *out
)
{
  if constexpr (CDIM == 1 && VDIM == 1 && DIR == 0 && P == 1 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfx_1x1v_ser_p1_constcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 1 && VDIM == 1 && DIR == 0 && P == 1 && !CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfx_1x1v_ser_p1_varcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 1 && VDIM == 1 && DIR == 0 && P == 2 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfx_1x1v_ser_p2_constcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 1 && VDIM == 1 && DIR == 0 && P == 2 && !CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfx_1x1v_ser_p2_varcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 1 && VDIM == 2 && DIR == 0 && P == 1 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfx_1x2v_ser_p1_constcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 1 && VDIM == 2 && DIR == 0 && P == 1 && !CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfx_1x2v_ser_p1_varcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 1 && VDIM == 2 && DIR == 0 && P == 2 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfx_1x2v_ser_p2_constcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 1 && VDIM == 2 && DIR == 0 && P == 2 && !CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfx_1x2v_ser_p2_varcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 2 && VDIM == 2 && DIR == 0 && P == 1 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfx_2x2v_ser_p1_constcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 2 && VDIM == 2 && DIR == 0 && P == 1 && !CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfx_2x2v_ser_p1_varcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 2 && VDIM == 2 && DIR == 1 && P == 1 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfy_2x2v_ser_p1_constcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 2 && VDIM == 2 && DIR == 1 && P == 1 && !CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfy_2x2v_ser_p1_varcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 2 && VDIM == 2 && DIR == 0 && P == 2 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfx_2x2v_ser_p2_constcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 2 && VDIM == 2 && DIR == 1 && P == 2 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfy_2x2v_ser_p2_constcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 3 && VDIM == 2 && DIR == 0 && P == 1 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfx_3x2v_ser_p1_constcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 3 && VDIM == 2 && DIR == 1 && P == 1 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfy_3x2v_ser_p1_constcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  } else if constexpr (CDIM == 3 && VDIM == 2 && DIR == 2 && P == 1 && CONST) {
    return gk_dgk_inl::dg_diffusion_gyrokinetic_order2_boundary_surfz_3x2v_ser_p1_constcoeff(
      w, dx, coeff, jac, edge, q_edge, q_skin, out
    );
  }
  return 0.0;
}

template <int CDIM, int VDIM, int P, bool CONST>
__global__ static void
gk_dgk_vol_ker(
  const struct dg_diffusion_gyrokinetic *d, struct gkyl_rect_grid grid,
  struct gkyl_range update_range, const struct gkyl_array *fIn, struct gkyl_array *cflrate,
  struct gkyl_array *rhs, int dirs_idx
)
{
  constexpr int ND = CDIM + VDIM;
  int idxc[ND];
  double xcc[ND];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)update_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    unsigned long rem = linc1;
    long linc = update_range.ac[0];
#pragma unroll
    for (int dd = 0; dd < ND; ++dd) {
      const unsigned long iac = (unsigned long)update_range.iac[dd + 1];
      const unsigned long quot = rem / iac;
      rem -= quot * iac;
      const int i = (int)quot + update_range.lower[dd];
      idxc[dd] = i;
      linc += (long)update_range.ac[dd + 1] * (long)i;
      xcc[dd] = grid.lower[dd] + ((double)i - 0.5) * grid.dx[dd];
    }
    const double *coeff = gk_dgk_coeff<CDIM>(d, idxc);
    const double *jac = gk_dgk_jacinv<CDIM>(d, idxc);
    const double cflr = gk_dgk_vol<CDIM, P, CONST>(
      dirs_idx, xcc, grid.dx, coeff, jac, (const double *)gkyl_array_cfetch(fIn, linc),
      (double *)gkyl_array_fetch(rhs, linc)
    );
    ((double *)gkyl_array_fetch(cflrate, linc))[0] += cflr;
  }
}

template <int CDIM, int VDIM, int DIR, int P, bool CONST>
__global__ static void
gk_dgk_surf_dir_ker(
  const struct dg_diffusion_gyrokinetic *d, struct gkyl_rect_grid grid,
  struct gkyl_range update_range, const struct gkyl_array *fIn, struct gkyl_array *rhs, bool zf_lo,
  bool zf_up, int stride_scale
)
{
  constexpr int ND = CDIM + VDIM;
  const long stride = (long)update_range.ac[DIR + 1] * (long)stride_scale;
  int idxc[ND];
  double xcc[ND];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)update_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    unsigned long rem = linc1;
    long linc = update_range.ac[0];
#pragma unroll
    for (int dd = 0; dd < ND; ++dd) {
      const unsigned long iac = (unsigned long)update_range.iac[dd + 1];
      const unsigned long quot = rem / iac;
      rem -= quot * iac;
      const int i = (int)quot + update_range.lower[dd];
      idxc[dd] = i;
      linc += (long)update_range.ac[dd + 1] * (long)i;
      xcc[dd] = grid.lower[dd] + ((double)i - 0.5) * grid.dx[dd];
    }
    if ((zf_lo && idxc[DIR] == update_range.lower[DIR]) ||
        (zf_up && idxc[DIR] == update_range.upper[DIR])) {
      continue;
    }
    const double *coeff = gk_dgk_coeff<CDIM>(d, idxc);
    const double *jac = gk_dgk_jacinv<CDIM>(d, idxc);
    gk_dgk_surf<CDIM, VDIM, DIR, P, CONST>(
      xcc, grid.dx, coeff, jac, (const double *)gkyl_array_cfetch(fIn, linc - stride),
      (const double *)gkyl_array_cfetch(fIn, linc),
      (const double *)gkyl_array_cfetch(fIn, linc + stride), (double *)gkyl_array_fetch(rhs, linc)
    );
  }
}

template <int CDIM, int VDIM, int DIR, int P, bool CONST>
__global__ static void
gk_dgk_bnd_dir_ker(
  const struct dg_diffusion_gyrokinetic *d, struct gkyl_rect_grid grid,
  struct gkyl_range update_range, const struct gkyl_array *fIn, struct gkyl_array *rhs, bool zf_lo,
  bool zf_up, int stride_scale
)
{
  constexpr int ND = CDIM + VDIM;
  const long stride = (long)update_range.ac[DIR + 1] * (long)stride_scale;
  int idxc[ND];
  double xcc[ND];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)update_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    unsigned long rem = linc1;
    long linc = update_range.ac[0];
#pragma unroll
    for (int dd = 0; dd < ND; ++dd) {
      const unsigned long iac = (unsigned long)update_range.iac[dd + 1];
      const unsigned long quot = rem / iac;
      rem -= quot * iac;
      const int i = (int)quot + update_range.lower[dd];
      idxc[dd] = i;
      linc += (long)update_range.ac[dd + 1] * (long)i;
      xcc[dd] = grid.lower[dd] + ((double)i - 0.5) * grid.dx[dd];
    }
    const bool is_lo = zf_lo && idxc[DIR] == update_range.lower[DIR];
    const bool is_up = zf_up && idxc[DIR] == update_range.upper[DIR];
    if (!is_lo && !is_up) {
      continue;
    }
    const int edge = is_lo ? -1 : 1;
    const long line = linc - (long)edge * stride;
    const double *coeff = gk_dgk_coeff<CDIM>(d, idxc);
    const double *jac = gk_dgk_jacinv<CDIM>(d, idxc);
    gk_dgk_bnd<CDIM, VDIM, DIR, P, CONST>(
      xcc, grid.dx, coeff, jac, edge, (const double *)gkyl_array_cfetch(fIn, line),
      (const double *)gkyl_array_cfetch(fIn, linc), (double *)gkyl_array_fetch(rhs, linc)
    );
  }
}

__global__ static void
gk_dgk_negate_rhs_ker(struct gkyl_range update_range, struct gkyl_array *rhs, int num_basis)
{
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)update_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    unsigned long rem = linc1;
    long linc = update_range.ac[0];
    for (int dd = 0; dd < update_range.ndim; ++dd) {
      const unsigned long iac = (unsigned long)update_range.iac[dd + 1];
      const unsigned long quot = rem / iac;
      rem -= quot * iac;
      const int i = (int)quot + update_range.lower[dd];
      linc += (long)update_range.ac[dd + 1] * (long)i;
    }
    double *rhs_d = (double *)gkyl_array_fetch(rhs, linc);
    for (int k = 0; k < num_basis; ++k) {
      rhs_d[k] = -rhs_d[k];
    }
  }
}

template <int CDIM, int VDIM, int DIR, int P, bool CONST>
static inline void
gk_dgk_launch_dir(
  const struct gkyl_hyper_dg *up, const struct dg_diffusion_gyrokinetic *d_ho,
  const struct dg_diffusion_gyrokinetic *d_dev, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *rhs, bool zf_lo, bool zf_up, int nblocks,
  int nthreads
)
{
  const bool both_singleton = zf_lo && zf_up &&
                              (update_range->lower[DIR] == update_range->upper[DIR]);
  if (!both_singleton) {
    gk_dgk_surf_dir_ker<CDIM, VDIM, DIR, P, CONST>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        d_dev, up->grid, *update_range, fIn->on_dev, rhs->on_dev, zf_lo, zf_up, 1
      );
    if (zf_lo || zf_up) {
      gk_dgk_bnd_dir_ker<CDIM, VDIM, DIR, P, CONST>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
          d_dev, up->grid, *update_range, fIn->on_dev, rhs->on_dev, zf_lo, zf_up, 1
        );
    }
  } else {
    // Exact canonical both-zero-flux singleton diffusion update:
    // B(-1, skin, skin) + B(+1, skin, skin) - S(skin, skin, skin) with stride_scale = 0
    // (no ghost reads and zero extra stack/register pressure in the directional kernels).
    gk_dgk_negate_rhs_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      *update_range, rhs->on_dev, d_ho->num_basis
    );
    gk_dgk_surf_dir_ker<CDIM, VDIM, DIR, P, CONST>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        d_dev, up->grid, *update_range, fIn->on_dev, rhs->on_dev, false, false, 0
      );
    gk_dgk_negate_rhs_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      *update_range, rhs->on_dev, d_ho->num_basis
    );
    gk_dgk_bnd_dir_ker<CDIM, VDIM, DIR, P, CONST>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        d_dev, up->grid, *update_range, fIn->on_dev, rhs->on_dev, true, false, 0
      );
    gk_dgk_bnd_dir_ker<CDIM, VDIM, DIR, P, CONST>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
        d_dev, up->grid, *update_range, fIn->on_dev, rhs->on_dev, false, true, 0
      );
  }
}

template <int CDIM, int VDIM, int P, bool CONST>
void
gk_dgk_launch(
  const struct gkyl_hyper_dg *up, const struct dg_diffusion_gyrokinetic *d_ho,
  const struct dg_diffusion_gyrokinetic *d_dev, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs, int dirs_idx,
  int nblocks, int nthreads
)
{
  if (up->update_vol_term) {
    gk_dgk_vol_ker<CDIM, VDIM, P, CONST><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      d_dev, up->grid, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev, dirs_idx
    );
  }
  for (int ddir = 0; ddir < up->num_up_dirs; ++ddir) {
    const int dir = up->update_dirs[ddir];
    if (dir < 0 || dir >= CDIM || !d_ho->diff_in_dir[dir]) {
      continue;
    }
    const bool zf_lo = up->zero_flux_flags[dir] != 0;
    const bool zf_up = up->zero_flux_flags[dir + up->ndim] != 0;
    if (dir == 0) {
      gk_dgk_launch_dir<CDIM, VDIM, 0, P, CONST>(
        up, d_ho, d_dev, update_range, fIn, rhs, zf_lo, zf_up, nblocks, nthreads
      );
    } else if constexpr (CDIM >= 2) {
      if (dir == 1) {
        gk_dgk_launch_dir<CDIM, VDIM, 1, P, CONST>(
          up, d_ho, d_dev, update_range, fIn, rhs, zf_lo, zf_up, nblocks, nthreads
        );
      } else if constexpr (CDIM >= 3) {
        if (dir == 2) {
          gk_dgk_launch_dir<CDIM, VDIM, 2, P, CONST>(
            up, d_ho, d_dev, update_range, fIn, rhs, zf_lo, zf_up, nblocks, nthreads
          );
        }
      }
    }
  }
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Host entry points (C linkage).
// ---------------------------------------------------------------------------------------------

extern "C" {

bool
gkyl_deflate_zsurf_has_fast_cu(enum gkyl_basis_type b_type, int cdim, int edge, int poly_order)
{
  return b_type == GKYL_BASIS_MODAL_SERENDIPITY && (cdim == 2 || cdim == 3) &&
         (edge == 0 || edge == 1) && (poly_order == 1 || poly_order == 2);
}

bool
gkyl_deflate_zsurf_advance_fast_cu(
  enum gkyl_basis_type b_type, int cdim, int edge, int poly_order, int num_basis,
  int num_deflated_basis, int zidx, const struct gkyl_range *range,
  const struct gkyl_range *deflated_range, const struct gkyl_array *field,
  struct gkyl_array *deflated_field, int ncomp
)
{
  if (!range || !deflated_range || range->volume <= 0 || deflated_range->volume <= 0) {
    return true;
  }
  if (!field || !deflated_field) {
    return false;
  }
  if (!gkyl_deflate_zsurf_has_fast_cu(b_type, cdim, edge, poly_order)) {
    return false;
  }
  if (range->ndim != cdim || deflated_range->ndim != cdim - 1) {
    return false;
  }
  const int nthreads = (deflated_range->nthreads > 0 && deflated_range->nthreads <= 1024) ?
                         deflated_range->nthreads :
                         GKYL_DEFAULT_NUM_THREADS;
  const int nblocks = gkyl_cu_nblocks_capped(deflated_range->volume, nthreads, 65535);

#define GK_DEFLATE_CASE(CDIM, EDGE, P)                                                     \
  if (cdim == (CDIM) && edge == (EDGE) && poly_order == (P)) {                             \
    gk_deflate_fast_ker<CDIM, EDGE, P><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>( \
      num_basis, num_deflated_basis, zidx, *range, *deflated_range, field->on_dev,         \
      deflated_field->on_dev, ncomp                                                        \
    );                                                                                     \
    return true;                                                                           \
  }

  GK_DEFLATE_CASE(2, 0, 1);
  GK_DEFLATE_CASE(2, 1, 1);
  GK_DEFLATE_CASE(2, 0, 2);
  GK_DEFLATE_CASE(2, 1, 2);
  GK_DEFLATE_CASE(3, 0, 1);
  GK_DEFLATE_CASE(3, 1, 1);
  GK_DEFLATE_CASE(3, 0, 2);
  GK_DEFLATE_CASE(3, 1, 2);
#undef GK_DEFLATE_CASE
  return false;
}

bool
gkyl_prim_lbo_gyrokinetic_self_has_fast_cu(int cdim, int vdim, int poly_order)
{
  if (poly_order != 1 && poly_order != 2) {
    return false;
  }
  return (cdim == 1 && (vdim == 1 || vdim == 2)) || (cdim == 2 && vdim == 2) ||
         (cdim == 3 && vdim == 2);
}

bool
gkyl_prim_lbo_gyrokinetic_cross_has_fast_cu(int cdim, int vdim, int poly_order)
{
  if (poly_order == 1) {
    return (cdim == 1 && (vdim == 1 || vdim == 2)) || (cdim == 2 && vdim == 2) ||
           (cdim == 3 && vdim == 2);
  }
  if (poly_order == 2) {
    // 3x2v p=2 cross is excluded (stock fallback): even a single energy-RHS entry of
    // gyrokinetic_cross_prim_moments_3x2v_ser_p2.c exceeds 255 registers and spills (168 B sm_80,
    // 200 B sm_120).
    return (cdim == 1 && (vdim == 1 || vdim == 2)) || (cdim == 2 && vdim == 2);
  }
  return false;
}

bool
gkyl_prim_lbo_gyrokinetic_has_fast_cu(int cdim, int vdim, int poly_order)
{
  return gkyl_prim_lbo_gyrokinetic_self_has_fast_cu(cdim, vdim, poly_order) &&
         gkyl_prim_lbo_gyrokinetic_cross_has_fast_cu(cdim, vdim, poly_order);
}

void
gkyl_prim_lbo_gyrokinetic_self_3x2v_p2_advance_cu(
  struct gkyl_prim_lbo_calc *calc, const struct gkyl_range *conf_rng, const struct gkyl_array *moms,
  const struct gkyl_array *boundary_corrections, const struct gkyl_array *nu,
  struct gkyl_array *prim_moms_out
)
{
  if (!calc || !conf_rng || !moms || !boundary_corrections || !nu || !prim_moms_out ||
      conf_rng->volume <= 0) {
    return;
  }
  prim_lbo_calc_cu_resize_batched_systems(
    conf_rng->volume, GK_LBO_3X2V_P2_N, &calc->As, &calc->xs, &calc->mem
  );
  const int nthreads = 128;
  const int nblocks = gkyl_cu_nblocks_capped(conf_rng->volume, nthreads, 65535);
  gk_lbo_clear_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    calc->As->on_dev, calc->xs->on_dev, *conf_rng
  );
  gk_lbo_self_set_part_ker<0><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    calc->As->on_dev, calc->xs->on_dev, *conf_rng, moms->on_dev, boundary_corrections->on_dev,
    nu->on_dev
  );
  gk_lbo_self_set_part_ker<1><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    calc->As->on_dev, calc->xs->on_dev, *conf_rng, moms->on_dev, boundary_corrections->on_dev,
    nu->on_dev
  );
  gk_lbo_self_set_part_ker<2><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    calc->As->on_dev, calc->xs->on_dev, *conf_rng, moms->on_dev, boundary_corrections->on_dev,
    nu->on_dev
  );
  gk_lbo_self_set_part_ker<3><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    calc->As->on_dev, calc->xs->on_dev, *conf_rng, moms->on_dev, boundary_corrections->on_dev,
    nu->on_dev
  );
  gk_lbo_self_set_part_ker<4><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    calc->As->on_dev, calc->xs->on_dev, *conf_rng, moms->on_dev, boundary_corrections->on_dev,
    nu->on_dev
  );
  gkyl_nmat_linsolve_lu_pa(calc->mem, calc->As, calc->xs);
  gk_lbo_copy_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    calc->xs->on_dev, *conf_rng, GK_LBO_3X2V_P2_NC, 1, prim_moms_out->on_dev
  );
}

bool
gkyl_dg_diffusion_gyrokinetic_is_fast_cu(const struct gkyl_dg_eqn *eqn)
{
  if (!eqn || eqn->ref_count.free != gkyl_dg_diffusion_gyrokinetic_free ||
      !gkyl_dg_eqn_is_cu_dev(eqn)) {
    return false;
  }
  const struct dg_diffusion_gyrokinetic *d =
    container_of(eqn, struct dg_diffusion_gyrokinetic, eqn);
  if (d->fast_magic != GKYL_DG_DIFFUSION_GYROKINETIC_FAST_MAGIC) {
    return false;
  }
  if (d->b_type != GKYL_BASIS_MODAL_SERENDIPITY || d->diff_order != 2) {
    return false;
  }
  // Exact zero-spill, zero-stack coverage matrix (verified on sm_80 and sm_120).
  // Excluded (stock fallback): 3x2v p=1 var (spills 752/632 B), 2x2v p=2 var (spills 1760/3016 B),
  // 3x2v p=2 const (bnd spills 896/792 B), 3x2v p=2 var (stack 23584/38688 B > 4096 B).
  if (d->cdim == 1 && d->vdim == 1) {
    return (d->poly_order == 1 && d->num_basis == 6) || (d->poly_order == 2 && d->num_basis == 8);
  }
  if (d->cdim == 1 && d->vdim == 2) {
    return (d->poly_order == 1 && d->num_basis == 12) || (d->poly_order == 2 && d->num_basis == 20);
  }
  if (d->cdim == 2 && d->vdim == 2) {
    if (d->poly_order == 1 && d->num_basis == 24) {
      return true;
    }
    if (d->poly_order == 2 && d->num_basis == 48 && d->const_coeff) {
      return true;
    }
    return false;
  }
  if (d->cdim == 3 && d->vdim == 2) {
    return d->poly_order == 1 && d->num_basis == 48 && d->const_coeff;
  }
  return false;
}

bool
gkyl_dg_diffusion_gyrokinetic_try_fast_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (!update_range || update_range->volume <= 0) {
    return true;
  }
  if (!up || !fIn || !cflrate || !rhs || !gkyl_dg_diffusion_gyrokinetic_is_fast_cu(up->equation)) {
    return false;
  }
  const struct dg_diffusion_gyrokinetic *d =
    container_of(up->equation, struct dg_diffusion_gyrokinetic, eqn);
  if (up->ndim != d->cdim + d->vdim || up->num_basis != d->num_basis ||
      update_range->ndim != up->ndim) {
    return false;
  }
  const int dirs_idx = diffdirs_linidx(d->diff_in_dir, d->cdim);
  if (dirs_idx < 0) {
    return false;
  }
  const struct dg_diffusion_gyrokinetic *d_dev =
    (const struct dg_diffusion_gyrokinetic *)up->equation->on_dev;
  const int nthreads = (update_range->nthreads > 0 && update_range->nthreads <= 1024) ?
                         update_range->nthreads :
                         GKYL_DEFAULT_NUM_THREADS;
  const int nblocks = gkyl_cu_nblocks_capped(update_range->volume, nthreads, 65535);

#define GK_DGK_CASE(CDIM, VDIM, P, CONST)                                        \
  if (d->cdim == (CDIM) && d->vdim == (VDIM) && d->poly_order == (P) &&          \
      d->const_coeff == (CONST)) {                                               \
    gk_dgk_launch<CDIM, VDIM, P, CONST>(                                         \
      up, d, d_dev, update_range, fIn, cflrate, rhs, dirs_idx, nblocks, nthreads \
    );                                                                           \
    return true;                                                                 \
  }

  GK_DGK_CASE(1, 1, 1, true);
  GK_DGK_CASE(1, 1, 1, false);
  GK_DGK_CASE(1, 1, 2, true);
  GK_DGK_CASE(1, 1, 2, false);
  GK_DGK_CASE(1, 2, 1, true);
  GK_DGK_CASE(1, 2, 1, false);
  GK_DGK_CASE(1, 2, 2, true);
  GK_DGK_CASE(1, 2, 2, false);
  GK_DGK_CASE(2, 2, 1, true);
  GK_DGK_CASE(2, 2, 1, false);
  GK_DGK_CASE(2, 2, 2, true);
  GK_DGK_CASE(3, 2, 1, true);
#undef GK_DGK_CASE
  return false;
}

} // extern "C"

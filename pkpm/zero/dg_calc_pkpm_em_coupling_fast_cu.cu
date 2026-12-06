/* -*- c++ -*- */

// Self-contained non-RDC CUDA fast path for the PKPM fluid-EM coupling source
// solve (gkyl_dg_calc_pkpm_em_coupling).
//
// This translation unit is compiled with -rdc=false (PKPM_NORDC_OBJS in
// pkpm/Makefile-pkpm). The stock implementation reaches the generated set/copy
// kernels through up->pkpm_em_coupling_set(...) and up->pkpm_em_coupling_copy
// (...), indirect device calls that cost STACK=10376 B each on sm_80.
//
// Here the generated bodies for the supported bases are inlined whole, one
// __global__ per (basis, operation, NUM_SPECIES), and the host wrapper picks
// the entry point. NUM_SPECIES is a literal in every inlined body, so the
// `for (int s = 0; s < num_species; ++s)` loops unroll and the small
// per-species arrays stay in registers (STACK:0 LOCAL:0 on sm_80 and sm_120).
// The copy kernels use the weak-multiplication generated kernel bodies, which
// are also embedded here (the library versions live in other TUs and cannot be
// called from a -rdc=false translation unit).

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_dg_calc_pkpm_em_coupling.h>
// The private header's kernel tables hold __device__ function pointers of
// kernels that live in other TUs; with -rdc=false those extern symbols cannot
// be resolved (and this TU never uses the tables: it dispatches on the host).
// Build the tables as ordinary host data, which the compiler drops as unused.
#undef GKYL_CU_D
#define GKYL_CU_D
#include <gkyl_dg_calc_pkpm_em_coupling_priv.h>
#undef GKYL_CU_D
#define GKYL_CU_D __device__
#include <gkyl_binop_mul_ser.h>
#include <gkyl_euler_pkpm_kernels.h>
#include <gkyl_mat.h>
#include <gkyl_util.h>
}

// Exact bodies of the weak-multiplication kernels used by the EM coupling copy
// kernels, force-inlined under private names (a -rdc=false TU cannot call the
// cross-TU library versions). The op_count helpers are renamed so they cannot
// collide with the library symbols; they are otherwise unused.
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#define binop_mul_1d_ser_p1 pkpm_em_fast_binop_mul_1d_ser_p1
#define binop_mul_1d_ser_p2 pkpm_em_fast_binop_mul_1d_ser_p2
#define binop_mul_2d_ser_p1 pkpm_em_fast_binop_mul_2d_ser_p1
#define binop_mul_3d_ser_p1 pkpm_em_fast_binop_mul_3d_ser_p1
#define op_count_binop_mul_1d_ser_p1 pkpm_em_fast_op_count_binop_mul_1d_ser_p1
#define op_count_binop_mul_1d_ser_p2 pkpm_em_fast_op_count_binop_mul_1d_ser_p2
#define op_count_binop_mul_2d_ser_p1 pkpm_em_fast_op_count_binop_mul_2d_ser_p1
#define op_count_binop_mul_3d_ser_p1 pkpm_em_fast_op_count_binop_mul_3d_ser_p1
#include "../../core/ker/bin_op/binop_mul_1d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_1d_ser_p2.c"
#include "../../core/ker/bin_op/binop_mul_2d_ser_p1.c"
#include "../../core/ker/bin_op/binop_mul_3d_ser_p1.c"
#undef op_count_binop_mul_1d_ser_p1
#undef op_count_binop_mul_1d_ser_p2
#undef op_count_binop_mul_2d_ser_p1
#undef op_count_binop_mul_3d_ser_p1

// The generated kernels size their per-species temporary buffers by
// GKYL_MAX_SPECIES. Shrink it to 2 for the inlined bodies so ptxas does not
// reserve 16 rows per buffer (which spills on the 3x p1 two-species
// set kernel); every specialized body loops only over NUM_SPECIES <= 2. The
// structs and prototypes above were already parsed with the real value.
#pragma push_macro("GKYL_MAX_SPECIES")
#undef GKYL_MAX_SPECIES
#define GKYL_MAX_SPECIES 2

// The generated set/copy kernels include <gkyl_euler_pkpm_kernels.h> and
// <gkyl_binop_mul_ser.h>; both were parsed above with their normal
// __host__ __device__ qualifiers (the #pragma once guards then skip them), so
// only the kernel bodies below get GKYL_CU_DH as a force-inlined device
// function. Their calls to the binop helpers are redirected to the private
// force-inlined versions.
// Row-filtered matrix setters for the split 3x p1 two-species set kernel.
// That generated body is a 72x72 implicit system and spills 255 registers when
// inlined whole. Splitting it into three launches over disjoint row ranges
// (species 0 rows 0..23, species 1 rows 24..47, Ampere rows 48..71) lets the
// compiler drop the stores of the other blocks. The first pass clears the whole
// matrix/RHS; the other passes must not clear it again. All passes are launched
// on the same stream, so ordering is guaranteed.
__device__ __forceinline__ void
pkpm_em_fast_mat_set_rows_lt_24(struct gkyl_mat *mat, size_t r, size_t c, double val)
{
  if (r < 24) {
    mat->data[c * mat->nr + r] = val;
  }
}
__device__ __forceinline__ void
pkpm_em_fast_mat_set_rows_24_47(struct gkyl_mat *mat, size_t r, size_t c, double val)
{
  if (r >= 24 && r < 48) {
    mat->data[c * mat->nr + r] = val;
  }
}
__device__ __forceinline__ void
pkpm_em_fast_mat_set_rows_ge_48(struct gkyl_mat *mat, size_t r, size_t c, double val)
{
  if (r >= 48) {
    mat->data[c * mat->nr + r] = val;
  }
}
__device__ __forceinline__ struct gkyl_mat *
pkpm_em_fast_mat_clear_none(struct gkyl_mat *mat, double val)
{
  (void)val;
  return mat;
}

// The generated kernels include <gkyl_euler_pkpm_kernels.h> and
// <gkyl_binop_mul_ser.h>; both were parsed above with their normal
// __host__ __device__ qualifiers (the #pragma once guards then skip them), so
// only the kernel bodies below get GKYL_CU_DH as a force-inlined device
// function. Their calls to the binop helpers are redirected to the private
// force-inlined versions. The `for` redefinition adds an unroll hint to the
// small constant-trip loops in the generated bodies.
#define for(...) _Pragma("unroll") for (__VA_ARGS__)
namespace pkpm_em_coupling_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/pkpm/euler_pkpm_em_coupling_set_1x_ser_p1.c"
#include "../ker/pkpm/euler_pkpm_em_coupling_set_1x_ser_p2.c"
#include "../ker/pkpm/euler_pkpm_em_coupling_set_2x_ser_p1.c"
#include "../ker/pkpm/euler_pkpm_em_coupling_copy_1x_ser_p1.c"
#include "../ker/pkpm/euler_pkpm_em_coupling_copy_1x_ser_p2.c"
#include "../ker/pkpm/euler_pkpm_em_coupling_copy_2x_ser_p1.c"
#include "../ker/pkpm/euler_pkpm_em_coupling_copy_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace pkpm_em_coupling_inl

namespace pkpm_em_set3x_low
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#define gkyl_mat_set pkpm_em_fast_mat_set_rows_lt_24
#include "../ker/pkpm/euler_pkpm_em_coupling_set_3x_ser_p1.c"
#undef gkyl_mat_set
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace pkpm_em_set3x_low

namespace pkpm_em_set3x_mid
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#define gkyl_mat_set pkpm_em_fast_mat_set_rows_24_47
#define gkyl_mat_clear pkpm_em_fast_mat_clear_none
#include "../ker/pkpm/euler_pkpm_em_coupling_set_3x_ser_p1.c"
#undef gkyl_mat_clear
#undef gkyl_mat_set
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace pkpm_em_set3x_mid

namespace pkpm_em_set3x_high
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#define gkyl_mat_set pkpm_em_fast_mat_set_rows_ge_48
#define gkyl_mat_clear pkpm_em_fast_mat_clear_none
#include "../ker/pkpm/euler_pkpm_em_coupling_set_3x_ser_p1.c"
#undef gkyl_mat_clear
#undef gkyl_mat_set
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace pkpm_em_set3x_high

namespace pkpm_em_set3x_single
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/pkpm/euler_pkpm_em_coupling_set_3x_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace pkpm_em_set3x_single
#undef for

#undef binop_mul_1d_ser_p1
#undef binop_mul_1d_ser_p2
#undef binop_mul_2d_ser_p1
#undef binop_mul_3d_ser_p1

namespace
{

template <int DIM>
__device__ __forceinline__ void
em_coupling_inv_idx(const struct gkyl_range *range, unsigned long loc, int *idx)
{
  unsigned n = (unsigned)loc;
#pragma unroll
  for (int i = 1; i <= DIM; ++i) {
    unsigned stride = (unsigned)range->iac[i];
    unsigned quot = n / stride;
    unsigned rem = n % stride;
    idx[i - 1] = (int)(quot + (unsigned)range->lower[i - 1]);
    n = rem;
  }
}

template <int DIM>
__device__ __forceinline__ long
em_coupling_range_idx(const struct gkyl_range *range, const int *idx)
{
  if (DIM == 1) {
    return gkyl_ridx1(*range, idx[0]);
  } else if (DIM == 2) {
    return gkyl_ridx2(*range, idx[0], idx[1]);
  } else {
    return gkyl_ridx3(*range, idx[0], idx[1], idx[2]);
  }
}

} // namespace

// One __global__ per (basis, operation, NUM_SPECIES). The pointer arrays are
// indexed only by compile-time constants after NS is folded into the inlined
// body, so they scalarize into registers.
#define GKYL_PKPM_EM_SET_KERN(KERN, CDIM, NS, FN)                                                 \
  __global__ static void KERN(                                                                    \
    struct gkyl_dg_calc_pkpm_em_coupling *up, struct gkyl_nmat *As, struct gkyl_nmat *xs,         \
    struct gkyl_range conf_range, double dt, const struct gkyl_array *app_accel_0,                \
    const struct gkyl_array *app_accel_1, const struct gkyl_array *ext_em,                        \
    const struct gkyl_array *app_current, const struct gkyl_array *moms_0,                        \
    const struct gkyl_array *moms_1, const struct gkyl_array *u_0, const struct gkyl_array *u_1,  \
    struct gkyl_array *em                                                                         \
  )                                                                                               \
  {                                                                                               \
    int idx[GKYL_MAX_DIM];                                                                        \
    const double *app_accels[GKYL_MAX_SPECIES] = {0};                                             \
    const double *pkpm_moms[GKYL_MAX_SPECIES] = {0};                                              \
    const double *pkpm_flows[GKYL_MAX_SPECIES] = {0};                                             \
    for (unsigned long linc1 =                                                                    \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;    \
         linc1 < (unsigned long)conf_range.volume;                                                \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                         \
      /* linc1=0 maps to idx={1,1,...}: conf_range is a sub-range */                              \
      em_coupling_inv_idx<CDIM>(&conf_range, linc1, idx);                                         \
      /* loc jumps over ghost cells and maps back to the super-range */                           \
      long loc = em_coupling_range_idx<CDIM>(&conf_range, idx);                                   \
      app_accels[0] = (const double *)gkyl_array_cfetch(app_accel_0, loc);                        \
      pkpm_moms[0] = (const double *)gkyl_array_cfetch(moms_0, loc);                              \
      pkpm_flows[0] = (const double *)gkyl_array_cfetch(u_0, loc);                                \
      if (NS > 1) {                                                                               \
        app_accels[1] = (const double *)gkyl_array_cfetch(app_accel_1, loc);                      \
        pkpm_moms[1] = (const double *)gkyl_array_cfetch(moms_1, loc);                            \
        pkpm_flows[1] = (const double *)gkyl_array_cfetch(u_1, loc);                              \
      }                                                                                           \
      const double *ext_em_d = (const double *)gkyl_array_cfetch(ext_em, loc);                    \
      const double *app_current_d = (const double *)gkyl_array_cfetch(app_current, loc);          \
      double *em_d = (double *)gkyl_array_fetch(em, loc);                                         \
      struct gkyl_nmat As_cell = gkyl_nmat_view_at(As, (size_t)linc1);                            \
      struct gkyl_nmat xs_cell = gkyl_nmat_view_at(xs, (size_t)linc1);                            \
      FN(                                                                                         \
        0, NS, up->qbym, up->epsilon0, up->pkpm_field_static, dt, &As_cell, &xs_cell, app_accels, \
        ext_em_d, app_current_d, pkpm_moms, pkpm_flows, em_d                                      \
      );                                                                                          \
    }                                                                                             \
  }

#define GKYL_PKPM_EM_COPY_KERN(KERN, CDIM, NS, FN)                                                \
  __global__ static void KERN(                                                                    \
    struct gkyl_dg_calc_pkpm_em_coupling *up, struct gkyl_nmat *xs, struct gkyl_range conf_range, \
    const struct gkyl_array *moms_0, const struct gkyl_array *moms_1,                             \
    const struct gkyl_array *u_0, const struct gkyl_array *u_1, struct gkyl_array *euler_0,       \
    struct gkyl_array *euler_1, struct gkyl_array *em                                             \
  )                                                                                               \
  {                                                                                               \
    int idx[GKYL_MAX_DIM];                                                                        \
    const double *pkpm_moms[GKYL_MAX_SPECIES] = {0};                                              \
    const double *pkpm_flows[GKYL_MAX_SPECIES] = {0};                                             \
    double *fluids[GKYL_MAX_SPECIES] = {0};                                                       \
    for (unsigned long linc1 =                                                                    \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;    \
         linc1 < (unsigned long)conf_range.volume;                                                \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                         \
      em_coupling_inv_idx<CDIM>(&conf_range, linc1, idx);                                         \
      long loc = em_coupling_range_idx<CDIM>(&conf_range, idx);                                   \
      pkpm_moms[0] = (const double *)gkyl_array_cfetch(moms_0, loc);                              \
      pkpm_flows[0] = (const double *)gkyl_array_cfetch(u_0, loc);                                \
      fluids[0] = (double *)gkyl_array_fetch(euler_0, loc);                                       \
      if (NS > 1) {                                                                               \
        pkpm_moms[1] = (const double *)gkyl_array_cfetch(moms_1, loc);                            \
        pkpm_flows[1] = (const double *)gkyl_array_cfetch(u_1, loc);                              \
        fluids[1] = (double *)gkyl_array_fetch(euler_1, loc);                                     \
      }                                                                                           \
      double *em_d = (double *)gkyl_array_fetch(em, loc);                                         \
      struct gkyl_nmat xs_cell = gkyl_nmat_view_at(xs, (size_t)linc1);                            \
      FN(0, NS, up->qbym, up->epsilon0, &xs_cell, pkpm_moms, pkpm_flows, fluids, em_d);           \
    }                                                                                             \
  }

#define GKYL_PKPM_EM_SET_1X_P1(KERN, NS) \
  GKYL_PKPM_EM_SET_KERN(KERN, 1, NS, pkpm_em_coupling_inl::euler_pkpm_em_coupling_set_1x_ser_p1)
#define GKYL_PKPM_EM_SET_1X_P2(KERN, NS) \
  GKYL_PKPM_EM_SET_KERN(KERN, 1, NS, pkpm_em_coupling_inl::euler_pkpm_em_coupling_set_1x_ser_p2)
#define GKYL_PKPM_EM_SET_2X_P1(KERN, NS) \
  GKYL_PKPM_EM_SET_KERN(KERN, 2, NS, pkpm_em_coupling_inl::euler_pkpm_em_coupling_set_2x_ser_p1)
#define GKYL_PKPM_EM_SET_3X_P1_NS1(KERN) \
  GKYL_PKPM_EM_SET_KERN(KERN, 3, 1, pkpm_em_set3x_single::euler_pkpm_em_coupling_set_3x_ser_p1)
#define GKYL_PKPM_EM_SET_3X_P1_NS2_LOW(KERN) \
  GKYL_PKPM_EM_SET_KERN(KERN, 3, 2, pkpm_em_set3x_low::euler_pkpm_em_coupling_set_3x_ser_p1)
#define GKYL_PKPM_EM_SET_3X_P1_NS2_MID(KERN) \
  GKYL_PKPM_EM_SET_KERN(KERN, 3, 2, pkpm_em_set3x_mid::euler_pkpm_em_coupling_set_3x_ser_p1)
#define GKYL_PKPM_EM_SET_3X_P1_NS2_HIGH(KERN) \
  GKYL_PKPM_EM_SET_KERN(KERN, 3, 2, pkpm_em_set3x_high::euler_pkpm_em_coupling_set_3x_ser_p1)
#define GKYL_PKPM_EM_COPY_1X_P1(KERN, NS) \
  GKYL_PKPM_EM_COPY_KERN(KERN, 1, NS, pkpm_em_coupling_inl::euler_pkpm_em_coupling_copy_1x_ser_p1)
#define GKYL_PKPM_EM_COPY_1X_P2(KERN, NS) \
  GKYL_PKPM_EM_COPY_KERN(KERN, 1, NS, pkpm_em_coupling_inl::euler_pkpm_em_coupling_copy_1x_ser_p2)
#define GKYL_PKPM_EM_COPY_2X_P1(KERN, NS) \
  GKYL_PKPM_EM_COPY_KERN(KERN, 2, NS, pkpm_em_coupling_inl::euler_pkpm_em_coupling_copy_2x_ser_p1)
#define GKYL_PKPM_EM_COPY_3X_P1(KERN, NS) \
  GKYL_PKPM_EM_COPY_KERN(KERN, 3, NS, pkpm_em_coupling_inl::euler_pkpm_em_coupling_copy_3x_ser_p1)

GKYL_PKPM_EM_SET_1X_P1(em_set_1x_p1_ns1_kernel, 1)
GKYL_PKPM_EM_SET_1X_P1(em_set_1x_p1_ns2_kernel, 2)
GKYL_PKPM_EM_SET_1X_P2(em_set_1x_p2_ns1_kernel, 1)
GKYL_PKPM_EM_SET_1X_P2(em_set_1x_p2_ns2_kernel, 2)
GKYL_PKPM_EM_SET_2X_P1(em_set_2x_p1_ns1_kernel, 1)
GKYL_PKPM_EM_SET_2X_P1(em_set_2x_p1_ns2_kernel, 2)
GKYL_PKPM_EM_SET_3X_P1_NS1(em_set_3x_p1_ns1_kernel)
GKYL_PKPM_EM_SET_3X_P1_NS2_LOW(em_set_3x_p1_ns2_low_kernel)
GKYL_PKPM_EM_SET_3X_P1_NS2_MID(em_set_3x_p1_ns2_mid_kernel)
GKYL_PKPM_EM_SET_3X_P1_NS2_HIGH(em_set_3x_p1_ns2_high_kernel)

GKYL_PKPM_EM_COPY_1X_P1(em_copy_1x_p1_ns1_kernel, 1)
GKYL_PKPM_EM_COPY_1X_P1(em_copy_1x_p1_ns2_kernel, 2)
GKYL_PKPM_EM_COPY_1X_P2(em_copy_1x_p2_ns1_kernel, 1)
GKYL_PKPM_EM_COPY_1X_P2(em_copy_1x_p2_ns2_kernel, 2)
GKYL_PKPM_EM_COPY_2X_P1(em_copy_2x_p1_ns1_kernel, 1)
GKYL_PKPM_EM_COPY_2X_P1(em_copy_2x_p1_ns2_kernel, 2)
GKYL_PKPM_EM_COPY_3X_P1(em_copy_3x_p1_ns1_kernel, 1)
GKYL_PKPM_EM_COPY_3X_P1(em_copy_3x_p1_ns2_kernel, 2)

#pragma pop_macro("GKYL_MAX_SPECIES")

// Never read the second input slots for the one-species variants: callers are
// only required to fill the first GKYL_MAX_SPECIES entries they use.
#define GKYL_PKPM_EM_SET_LAUNCH_NS1(KERN)                                                         \
  KERN<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(                                        \
    up->on_dev, up->As->on_dev, up->xs->on_dev, up->mem_range, dt, app_accel[0]->on_dev, nullptr, \
    ext_em->on_dev, app_current->on_dev, vlasov_pkpm_moms[0]->on_dev, nullptr, pkpm_u[0]->on_dev, \
    nullptr, em->on_dev                                                                           \
  )
#define GKYL_PKPM_EM_SET_LAUNCH_NS2(KERN)                                                   \
  KERN<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(                                  \
    up->on_dev, up->As->on_dev, up->xs->on_dev, up->mem_range, dt, app_accel[0]->on_dev,    \
    app_accel[1]->on_dev, ext_em->on_dev, app_current->on_dev, vlasov_pkpm_moms[0]->on_dev, \
    vlasov_pkpm_moms[1]->on_dev, pkpm_u[0]->on_dev, pkpm_u[1]->on_dev, em->on_dev           \
  )

#define GKYL_PKPM_EM_COPY_LAUNCH_NS1(KERN)                                           \
  KERN<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(                           \
    up->on_dev, up->xs->on_dev, up->mem_range, vlasov_pkpm_moms[0]->on_dev, nullptr, \
    pkpm_u[0]->on_dev, nullptr, euler_pkpm[0]->on_dev, nullptr, em->on_dev           \
  )
#define GKYL_PKPM_EM_COPY_LAUNCH_NS2(KERN)                                                    \
  KERN<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(                                    \
    up->on_dev, up->xs->on_dev, up->mem_range, vlasov_pkpm_moms[0]->on_dev,                   \
    vlasov_pkpm_moms[1]->on_dev, pkpm_u[0]->on_dev, pkpm_u[1]->on_dev, euler_pkpm[0]->on_dev, \
    euler_pkpm[1]->on_dev, em->on_dev                                                         \
  )

extern "C" bool
gkyl_dg_calc_pkpm_em_coupling_set_fast_cu(
  struct gkyl_dg_calc_pkpm_em_coupling *up, double dt,
  const struct gkyl_array *app_accel[GKYL_MAX_SPECIES], const struct gkyl_array *ext_em,
  const struct gkyl_array *app_current, const struct gkyl_array *vlasov_pkpm_moms[GKYL_MAX_SPECIES],
  const struct gkyl_array *pkpm_u[GKYL_MAX_SPECIES], struct gkyl_array *em
)
{
  if (!up || !up->use_fast_cu || !up->As || !up->xs || !ext_em || !app_current || !em ||
      !app_accel || !vlasov_pkpm_moms || !pkpm_u) {
    return false;
  }
  if (up->num_species != 1 && up->num_species != 2) {
    return false;
  }
  for (int s = 0; s < up->num_species; ++s) {
    if (!app_accel[s] || !vlasov_pkpm_moms[s] || !pkpm_u[s]) {
      return false;
    }
  }
  if (up->mem_range.volume <= 0) {
    return true;
  }
  if (up->mem_range.ndim != up->cdim || up->mem_range.volume >= (1L << 31)) {
    return false;
  }
  int nthreads = (up->mem_range.nthreads > 0 && up->mem_range.nthreads <= 1024) ?
                   up->mem_range.nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(up->mem_range.volume, nthreads, 65535);
  if (nblocks <= 0) {
    return false;
  }
  int cdim = up->cdim;
  int poly_order = up->poly_order;
  int num_species = up->num_species;

  if (cdim == 1 && poly_order == 1) {
    if (num_species == 1) {
      GKYL_PKPM_EM_SET_LAUNCH_NS1(em_set_1x_p1_ns1_kernel);
    } else {
      GKYL_PKPM_EM_SET_LAUNCH_NS2(em_set_1x_p1_ns2_kernel);
    }
    return true;
  } else if (cdim == 1 && poly_order == 2) {
    if (num_species == 1) {
      GKYL_PKPM_EM_SET_LAUNCH_NS1(em_set_1x_p2_ns1_kernel);
    } else {
      GKYL_PKPM_EM_SET_LAUNCH_NS2(em_set_1x_p2_ns2_kernel);
    }
    return true;
  } else if (cdim == 2 && poly_order == 1) {
    if (num_species == 1) {
      GKYL_PKPM_EM_SET_LAUNCH_NS1(em_set_2x_p1_ns1_kernel);
    } else {
      GKYL_PKPM_EM_SET_LAUNCH_NS2(em_set_2x_p1_ns2_kernel);
    }
    return true;
  } else if (cdim == 3 && poly_order == 1) {
    if (num_species == 1) {
      GKYL_PKPM_EM_SET_LAUNCH_NS1(em_set_3x_p1_ns1_kernel);
    } else {
      GKYL_PKPM_EM_SET_LAUNCH_NS2(em_set_3x_p1_ns2_low_kernel);
      GKYL_PKPM_EM_SET_LAUNCH_NS2(em_set_3x_p1_ns2_mid_kernel);
      GKYL_PKPM_EM_SET_LAUNCH_NS2(em_set_3x_p1_ns2_high_kernel);
    }
    return true;
  }
  return false;
}

extern "C" bool
gkyl_dg_calc_pkpm_em_coupling_copy_fast_cu(
  struct gkyl_dg_calc_pkpm_em_coupling *up,
  const struct gkyl_array *vlasov_pkpm_moms[GKYL_MAX_SPECIES],
  const struct gkyl_array *pkpm_u[GKYL_MAX_SPECIES],
  struct gkyl_array *euler_pkpm[GKYL_MAX_SPECIES], struct gkyl_array *em
)
{
  if (!up || !up->use_fast_cu || !up->xs || !em || !vlasov_pkpm_moms || !pkpm_u || !euler_pkpm) {
    return false;
  }
  if (up->num_species != 1 && up->num_species != 2) {
    return false;
  }
  for (int s = 0; s < up->num_species; ++s) {
    if (!vlasov_pkpm_moms[s] || !pkpm_u[s] || !euler_pkpm[s]) {
      return false;
    }
  }
  if (up->mem_range.volume <= 0) {
    return true;
  }
  if (up->mem_range.ndim != up->cdim || up->mem_range.volume >= (1L << 31)) {
    return false;
  }
  int nthreads = (up->mem_range.nthreads > 0 && up->mem_range.nthreads <= 1024) ?
                   up->mem_range.nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(up->mem_range.volume, nthreads, 65535);
  if (nblocks <= 0) {
    return false;
  }
  int cdim = up->cdim;
  int poly_order = up->poly_order;
  int num_species = up->num_species;

  if (cdim == 1 && poly_order == 1) {
    if (num_species == 1) {
      GKYL_PKPM_EM_COPY_LAUNCH_NS1(em_copy_1x_p1_ns1_kernel);
    } else {
      GKYL_PKPM_EM_COPY_LAUNCH_NS2(em_copy_1x_p1_ns2_kernel);
    }
    return true;
  } else if (cdim == 1 && poly_order == 2) {
    if (num_species == 1) {
      GKYL_PKPM_EM_COPY_LAUNCH_NS1(em_copy_1x_p2_ns1_kernel);
    } else {
      GKYL_PKPM_EM_COPY_LAUNCH_NS2(em_copy_1x_p2_ns2_kernel);
    }
    return true;
  } else if (cdim == 2 && poly_order == 1) {
    if (num_species == 1) {
      GKYL_PKPM_EM_COPY_LAUNCH_NS1(em_copy_2x_p1_ns1_kernel);
    } else {
      GKYL_PKPM_EM_COPY_LAUNCH_NS2(em_copy_2x_p1_ns2_kernel);
    }
    return true;
  } else if (cdim == 3 && poly_order == 1) {
    if (num_species == 1) {
      GKYL_PKPM_EM_COPY_LAUNCH_NS1(em_copy_3x_p1_ns1_kernel);
    } else {
      GKYL_PKPM_EM_COPY_LAUNCH_NS2(em_copy_3x_p1_ns2_kernel);
    }
    return true;
  }
  return false;
}

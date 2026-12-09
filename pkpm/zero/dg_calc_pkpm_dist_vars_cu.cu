/* -*- c++ -*- */

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_calc_pkpm_dist_vars.h>
// The private header's kernel tables hold __device__ function pointers of kernels
// that live in other TUs; with -rdc=false those extern symbols cannot be resolved
// (and this TU never uses the tables: it picks kernels on the host). Build the
// tables as ordinary host data, which the compiler then drops as unused.
#undef GKYL_CU_D
#define GKYL_CU_D
#include <gkyl_dg_calc_pkpm_dist_vars_priv.h>
#undef GKYL_CU_D
#define GKYL_CU_D __device__
#include <gkyl_util.h>
}

// This translation unit is built with -rdc=false (PKPM_NORDC_OBJS in
// pkpm/Makefile-pkpm). The generated kernels it dispatches to used to be reached
// through up->pkpm_dist_mirror_force and up->pkpm_dist_div_ppar, i.e. an indirect
// device call: ptxas has to give every callee an ABI frame and the caller cannot
// keep the callee's arguments/temporaries in registers, which is what produced
// STACK:1600 LOCAL:0 on sm_80. The kernel bodies are inlined whole here and each
// __global__ below calls exactly one of them directly; the (b_type, cdim,
// poly_order) switch lives on the host, so no __global__ ever sees the union of
// all kernel variants. One __global__ per (cdim, dir) also keeps the div(p_par b)
// kernels from carrying all directions' temporaries at once. Result: STACK:0
// LOCAL:0.
namespace pkpm_dist_vars_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/pkpm/pkpm_dist_mirror_force_1x1v_ser_p1.c"
#include "../ker/pkpm/pkpm_dist_mirror_force_1x1v_ser_p2.c"
#include "../ker/pkpm/pkpm_dist_mirror_force_1x1v_tensor_p2.c"
#include "../ker/pkpm/pkpm_dist_mirror_force_2x1v_ser_p1.c"
#include "../ker/pkpm/pkpm_dist_mirror_force_3x1v_ser_p1.c"
#include "../ker/pkpm/pkpm_dist_div_ppar_x_1x1v_ser_p1.c"
#include "../ker/pkpm/pkpm_dist_div_ppar_x_1x1v_ser_p2.c"
#include "../ker/pkpm/pkpm_dist_div_ppar_x_1x1v_tensor_p2.c"
#include "../ker/pkpm/pkpm_dist_div_ppar_x_2x1v_ser_p1.c"
#include "../ker/pkpm/pkpm_dist_div_ppar_x_2x1v_tensor_p2.c"
#include "../ker/pkpm/pkpm_dist_div_ppar_y_2x1v_ser_p1.c"
#include "../ker/pkpm/pkpm_dist_div_ppar_y_2x1v_tensor_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace pkpm_dist_vars_inl

// Large PKPM kernels (2x tensor p2 mirror force, 3x ser p1 div(p_par b)) live in
// dg_calc_pkpm_dist_vars_heavy_cu.cu (also compiled -rdc=false, STACK:0 LOCAL:0
// on sm_80 and sm_120 via multi-pass term splitting) and are launched through
// these host helpers.
void gkyl_pkpm_dist_vars_mirror_force_2x_tensor_p2_cu(
  int nblocks, int nthreads, struct gkyl_dg_calc_pkpm_dist_vars *up,
  const struct gkyl_range *conf_range, const struct gkyl_range *phase_range,
  const struct gkyl_array *pkpm_prim, const struct gkyl_array *nu_prim_moms_sum,
  const struct gkyl_array *div_b, const struct gkyl_array *pkpm_accel, const struct gkyl_array *fIn,
  const struct gkyl_array *F_k_p_1, struct gkyl_array *g_dist_source, struct gkyl_array *F_k_m_1
);
void gkyl_pkpm_dist_vars_div_ppar_3x_ser_p1_cu(
  int dir, int nblocks, int nthreads, struct gkyl_dg_calc_pkpm_dist_vars *up,
  const struct gkyl_range *conf_range, const struct gkyl_range *phase_range,
  const struct gkyl_array *bvar_surf, const struct gkyl_array *bvar, const struct gkyl_array *fIn,
  const struct gkyl_array *max_b, struct gkyl_array *pkpm_div_ppar
);

// Local, compile-time-shape equivalents of the gkyl_range/gkyl_rect_grid helpers.
// The library versions branch on range->ndim and divide 64-bit integers: at -O3
// ptxas emits a call for the division ($__cuda_sm20_div_s64), and every call costs
// an 88-byte ABI frame (STACK:88). These take the dimension as a template argument,
// divide in 32 bits (block-decomposed update ranges have volume < 2^31, checked on
// the host) and are always inlined.
template <int DIM>
GKYL_CU_DH static __forceinline__ void
pkpm_dist_vars_inv_idx(const struct gkyl_range *range, unsigned long loc, int *idx)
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
GKYL_CU_DH static __forceinline__ void
pkpm_dist_vars_cell_center(const struct gkyl_rect_grid *grid, const int *idx, double *xc)
{
#pragma unroll
  for (int i = 0; i < DIM; ++i) {
    xc[i] = grid->lower[i] + (idx[i] - 0.5) * grid->dx[i];
  }
}

// DIM is the range's dimensionality: CDIM for conf_range, CDIM+1 (including
// vpar) for phase_range. Using the wrong one silently drops the last index.
template <int DIM>
GKYL_CU_DH static __forceinline__ long
pkpm_dist_vars_range_idx(const struct gkyl_range *range, const int *idx)
{
  if (DIM == 1) {
    return gkyl_ridx1(*range, idx[0]);
  } else if (DIM == 2) {
    return gkyl_ridx2(*range, idx[0], idx[1]);
  } else if (DIM == 3) {
    return gkyl_ridx3(*range, idx[0], idx[1], idx[2]);
  } else {
    return gkyl_ridx4(*range, idx[0], idx[1], idx[2], idx[3]);
  }
}

// Detect the unsupported-dispatch cases that used to turn into assert(false)
// (a no-op under -DNDEBUG). Report the problem and stop; never launch nothing.
static void
pkpm_dist_vars_dispatch_error(const char *fn, enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  fprintf(
    stderr,
    "%s: unsupported basis dispatch (b_type=%d, cdim=%d, poly_order=%d). Supported: "
    "serendipity p=1 cdim=1..3, serendipity p=2 cdim=1, tensor p=2 cdim=1..2.\n",
    fn, (int)b_type, cdim, poly_order
  );
  abort();
}

// Mirror force source: one __global__ per (cdim, poly_order, basis), each calling
// its single static inline kernel body directly. phase_range has CDIM+1
// dimensions (configuration + vpar); conf_range has CDIM.
#define GKYL_PKPM_DIST_MIRROR_FORCE_KERN(KERN, CDIM, FN)                                           \
  __global__ static void KERN(                                                                     \
    struct gkyl_dg_calc_pkpm_dist_vars *up, struct gkyl_range conf_range,                          \
    struct gkyl_range phase_range, const struct gkyl_array *pkpm_prim,                             \
    const struct gkyl_array *nu_prim_moms_sum, const struct gkyl_array *div_b,                     \
    const struct gkyl_array *pkpm_accel, const struct gkyl_array *fIn,                             \
    const struct gkyl_array *F_k_p_1, struct gkyl_array *g_dist_source, struct gkyl_array *F_k_m_1 \
  )                                                                                                \
  {                                                                                                \
    double xc[GKYL_MAX_DIM];                                                                       \
    int idx[GKYL_MAX_DIM];                                                                         \
    for (unsigned long linc1 =                                                                     \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;     \
         linc1 < (unsigned long)phase_range.volume;                                                \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                          \
      /* linc1=0 maps to idx={1,1,...}: update_range is a sub-range */                             \
      pkpm_dist_vars_inv_idx<CDIM + 1>(&phase_range, linc1, idx);                                  \
      pkpm_dist_vars_cell_center<CDIM + 1>(&up->phase_grid, idx, xc);                              \
      /* linc jumps over ghost cells and maps back to the super-range */                           \
      long loc_conf = pkpm_dist_vars_range_idx<CDIM>(&conf_range, idx);                            \
      long loc_phase = pkpm_dist_vars_range_idx<CDIM + 1>(&phase_range, idx);                      \
      const double *pkpm_prim_d = (const double *)gkyl_array_cfetch(pkpm_prim, loc_conf);          \
      const double *nu_prim_moms_sum_d =                                                           \
        (const double *)gkyl_array_cfetch(nu_prim_moms_sum, loc_conf);                             \
      const double *div_b_d = (const double *)gkyl_array_cfetch(div_b, loc_conf);                  \
      const double *pkpm_accel_d = (const double *)gkyl_array_cfetch(pkpm_accel, loc_conf);        \
      const double *fIn_d = (const double *)gkyl_array_cfetch(fIn, loc_phase);                     \
      const double *F_k_p_1_d = (const double *)gkyl_array_cfetch(F_k_p_1, loc_phase);             \
      double *g_dist_source_d = (double *)gkyl_array_fetch(g_dist_source, loc_phase);              \
      double *F_k_m_1_d = (double *)gkyl_array_fetch(F_k_m_1, loc_phase);                          \
      FN(                                                                                          \
        xc, up->phase_grid.dx, pkpm_prim_d, nu_prim_moms_sum_d, div_b_d, pkpm_accel_d, fIn_d,      \
        F_k_p_1_d, g_dist_source_d, F_k_m_1_d                                                      \
      );                                                                                           \
    }                                                                                              \
  }

GKYL_PKPM_DIST_MIRROR_FORCE_KERN(
  mirror_force_1x_ser_p1_kernel, 1, pkpm_dist_vars_inl::pkpm_dist_mirror_force_1x1v_ser_p1
)
GKYL_PKPM_DIST_MIRROR_FORCE_KERN(
  mirror_force_1x_ser_p2_kernel, 1, pkpm_dist_vars_inl::pkpm_dist_mirror_force_1x1v_ser_p2
)
GKYL_PKPM_DIST_MIRROR_FORCE_KERN(
  mirror_force_1x_tensor_p2_kernel, 1, pkpm_dist_vars_inl::pkpm_dist_mirror_force_1x1v_tensor_p2
)
GKYL_PKPM_DIST_MIRROR_FORCE_KERN(
  mirror_force_2x_ser_p1_kernel, 2, pkpm_dist_vars_inl::pkpm_dist_mirror_force_2x1v_ser_p1
)
GKYL_PKPM_DIST_MIRROR_FORCE_KERN(
  mirror_force_3x_ser_p1_kernel, 3, pkpm_dist_vars_inl::pkpm_dist_mirror_force_3x1v_ser_p1
)

// Consistent div(p_par b): one __global__ per (cdim, poly_order, basis,
// direction). CDIM and NCONF (= num_conf_basis) are compile-time here, so
// momLocal is a fixed-size, fully unrolled array that ptxas keeps in registers
// instead of in a 768-byte local frame. Directions are separate launches that
// atomically accumulate into the same output (as the original per-direction loop
// did). phase_range has CDIM+1 dimensions (configuration + vpar); conf_range and
// the pkpm_div_ppar output have CDIM.
#define GKYL_PKPM_DIST_DIV_PPAR_KERN(KERN, CDIM, NCONF, DIR, FNX)                                \
  __global__ static void KERN(                                                                   \
    struct gkyl_dg_calc_pkpm_dist_vars *up, struct gkyl_range conf_range,                        \
    struct gkyl_range phase_range, const struct gkyl_array *bvar_surf,                           \
    const struct gkyl_array *bvar, const struct gkyl_array *fIn, const struct gkyl_array *max_b, \
    struct gkyl_array *pkpm_div_ppar                                                             \
  )                                                                                              \
  {                                                                                              \
    double xc[GKYL_MAX_DIM];                                                                     \
    int idxc[GKYL_MAX_DIM];                                                                      \
    for (unsigned long linc1 =                                                                   \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;   \
         linc1 < (unsigned long)phase_range.volume;                                              \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                        \
      pkpm_dist_vars_inv_idx<CDIM + 1>(&phase_range, linc1, idxc);                               \
      pkpm_dist_vars_cell_center<CDIM + 1>(&up->phase_grid, idxc, xc);                           \
      long linc_conf = pkpm_dist_vars_range_idx<CDIM>(&conf_range, idxc);                        \
      long linc_phase = pkpm_dist_vars_range_idx<CDIM + 1>(&phase_range, idxc);                  \
      const double *bvar_surf_c = (const double *)gkyl_array_cfetch(bvar_surf, linc_conf);       \
      const double *bvar_c = (const double *)gkyl_array_cfetch(bvar, linc_conf);                 \
      const double *f_c = (const double *)gkyl_array_cfetch(fIn, linc_phase);                    \
      const double *max_b_c = (const double *)gkyl_array_cfetch(max_b, linc_conf);               \
      double momLocal[NCONF];                                                                    \
      for (int k = 0; k < NCONF; ++k) {                                                          \
        momLocal[k] = 0.0;                                                                       \
      }                                                                                          \
      /* Only DIR changes between the center and its neighbors. */                               \
      long linl_conf = linc_conf - conf_range.ac[DIR + 1];                                       \
      long linr_conf = linc_conf + conf_range.ac[DIR + 1];                                       \
      long linl_phase = linc_phase - phase_range.ac[DIR + 1];                                    \
      long linr_phase = linc_phase + phase_range.ac[DIR + 1];                                    \
      const double *bvar_surf_l = (const double *)gkyl_array_cfetch(bvar_surf, linl_conf);       \
      const double *f_l = (const double *)gkyl_array_cfetch(fIn, linl_phase);                    \
      const double *bvar_surf_r = (const double *)gkyl_array_cfetch(bvar_surf, linr_conf);       \
      const double *f_r = (const double *)gkyl_array_cfetch(fIn, linr_phase);                    \
      FNX(                                                                                       \
        xc, up->phase_grid.dx, bvar_surf_l, bvar_surf_c, bvar_surf_r, f_l, f_c, f_r, bvar_c,     \
        max_b_c, &momLocal[0]                                                                    \
      );                                                                                         \
      /* accumulate atomically: cells write the same output from either side */                  \
      double *pkpm_div_ppar_d = (double *)gkyl_array_fetch(pkpm_div_ppar, linc_conf);            \
      for (int k = 0; k < NCONF; ++k) {                                                          \
        atomicAdd(&pkpm_div_ppar_d[k], momLocal[k]);                                             \
      }                                                                                          \
    }                                                                                            \
  }

GKYL_PKPM_DIST_DIV_PPAR_KERN(
  div_ppar_x_1x_ser_p1_kernel, 1, 2, 0, pkpm_dist_vars_inl::pkpm_dist_div_ppar_x_1x1v_ser_p1
)
GKYL_PKPM_DIST_DIV_PPAR_KERN(
  div_ppar_x_1x_ser_p2_kernel, 1, 3, 0, pkpm_dist_vars_inl::pkpm_dist_div_ppar_x_1x1v_ser_p2
)
GKYL_PKPM_DIST_DIV_PPAR_KERN(
  div_ppar_x_1x_tensor_p2_kernel, 1, 3, 0, pkpm_dist_vars_inl::pkpm_dist_div_ppar_x_1x1v_tensor_p2
)
GKYL_PKPM_DIST_DIV_PPAR_KERN(
  div_ppar_x_2x_ser_p1_kernel, 2, 4, 0, pkpm_dist_vars_inl::pkpm_dist_div_ppar_x_2x1v_ser_p1
)
GKYL_PKPM_DIST_DIV_PPAR_KERN(
  div_ppar_y_2x_ser_p1_kernel, 2, 4, 1, pkpm_dist_vars_inl::pkpm_dist_div_ppar_y_2x1v_ser_p1
)
GKYL_PKPM_DIST_DIV_PPAR_KERN(
  div_ppar_x_2x_tensor_p2_kernel, 2, 9, 0, pkpm_dist_vars_inl::pkpm_dist_div_ppar_x_2x1v_tensor_p2
)
GKYL_PKPM_DIST_DIV_PPAR_KERN(
  div_ppar_y_2x_tensor_p2_kernel, 2, 9, 1, pkpm_dist_vars_inl::pkpm_dist_div_ppar_y_2x1v_tensor_p2
)

#define GKYL_PKPM_LAUNCH_MIRROR_FORCE(KERN)                                                 \
  KERN<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(                                  \
    up->on_dev, *conf_range, *phase_range, pkpm_prim->on_dev, nu_prim_moms_sum->on_dev,     \
    div_b->on_dev, pkpm_accel->on_dev, fIn->on_dev, F_k_p_1->on_dev, g_dist_source->on_dev, \
    F_k_m_1->on_dev                                                                         \
  )

// Host-side wrapper for pkpm mirror force source distribution function calculation
void
gkyl_dg_calc_pkpm_dist_vars_mirror_force_cu(
  struct gkyl_dg_calc_pkpm_dist_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *pkpm_prim,
  const struct gkyl_array *nu_prim_moms_sum, const struct gkyl_array *div_b,
  const struct gkyl_array *pkpm_accel, const struct gkyl_array *fIn,
  const struct gkyl_array *F_k_p_1, struct gkyl_array *g_dist_source, struct gkyl_array *F_k_m_1
)
{
  if (!up || !conf_range || !phase_range || !pkpm_prim || !nu_prim_moms_sum || !div_b ||
      !pkpm_accel || !fIn || !F_k_p_1 || !g_dist_source || !F_k_m_1 || phase_range->volume <= 0) {
    return;
  }
  assert(conf_range->ndim == up->cdim && phase_range->ndim == up->cdim + 1);
  // The inlined index helpers divide in 32 bits.
  if (phase_range->volume >= (1L << 31)) {
    fprintf(
      stderr, "gkyl_dg_calc_pkpm_dist_vars_mirror_force_cu: phase_range volume %ld >= 2^31\n",
      phase_range->volume
    );
    abort();
  }
  int nthreads = (phase_range->nthreads > 0 && phase_range->nthreads <= 1024) ?
                   phase_range->nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(phase_range->volume, nthreads, 65535);
  if (nblocks <= 0) {
    return;
  }

  int cdim = up->cdim, poly_order = up->poly_order;
  enum gkyl_basis_type b_type = up->b_type;

  if (b_type == GKYL_BASIS_MODAL_SERENDIPITY) {
    if (poly_order == 1) {
      if (cdim == 1) {
        GKYL_PKPM_LAUNCH_MIRROR_FORCE(mirror_force_1x_ser_p1_kernel);
      } else if (cdim == 2) {
        GKYL_PKPM_LAUNCH_MIRROR_FORCE(mirror_force_2x_ser_p1_kernel);
      } else if (cdim == 3) {
        GKYL_PKPM_LAUNCH_MIRROR_FORCE(mirror_force_3x_ser_p1_kernel);
      } else {
        pkpm_dist_vars_dispatch_error(
          "gkyl_dg_calc_pkpm_dist_vars_mirror_force_cu", b_type, cdim, poly_order
        );
      }
    } else if (poly_order == 2 && cdim == 1) {
      GKYL_PKPM_LAUNCH_MIRROR_FORCE(mirror_force_1x_ser_p2_kernel);
    } else {
      pkpm_dist_vars_dispatch_error(
        "gkyl_dg_calc_pkpm_dist_vars_mirror_force_cu", b_type, cdim, poly_order
      );
    }
  } else if (b_type == GKYL_BASIS_MODAL_TENSOR) {
    if (poly_order == 1) {
      // The tensor p=1 table entries are the serendipity kernels.
      if (cdim == 1) {
        GKYL_PKPM_LAUNCH_MIRROR_FORCE(mirror_force_1x_ser_p1_kernel);
      } else if (cdim == 2) {
        GKYL_PKPM_LAUNCH_MIRROR_FORCE(mirror_force_2x_ser_p1_kernel);
      } else if (cdim == 3) {
        GKYL_PKPM_LAUNCH_MIRROR_FORCE(mirror_force_3x_ser_p1_kernel);
      } else {
        pkpm_dist_vars_dispatch_error(
          "gkyl_dg_calc_pkpm_dist_vars_mirror_force_cu", b_type, cdim, poly_order
        );
      }
    } else if (poly_order == 2 && cdim == 1) {
      GKYL_PKPM_LAUNCH_MIRROR_FORCE(mirror_force_1x_tensor_p2_kernel);
    } else if (poly_order == 2 && cdim == 2) {
      gkyl_pkpm_dist_vars_mirror_force_2x_tensor_p2_cu(
        nblocks, nthreads, up, conf_range, phase_range, pkpm_prim, nu_prim_moms_sum, div_b,
        pkpm_accel, fIn, F_k_p_1, g_dist_source, F_k_m_1
      );
    } else {
      pkpm_dist_vars_dispatch_error(
        "gkyl_dg_calc_pkpm_dist_vars_mirror_force_cu", b_type, cdim, poly_order
      );
    }
  } else {
    pkpm_dist_vars_dispatch_error(
      "gkyl_dg_calc_pkpm_dist_vars_mirror_force_cu", b_type, cdim, poly_order
    );
  }
}

#define GKYL_PKPM_LAUNCH_DIV_PPAR(KERN)                                                  \
  KERN<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(                               \
    up->on_dev, *conf_range, *phase_range, bvar_surf->on_dev, bvar->on_dev, fIn->on_dev, \
    max_b->on_dev, pkpm_div_ppar->on_dev                                                 \
  )

// Host-side wrapper for pkpm div(p_parallel b_hat) calculation
void
gkyl_dg_calc_pkpm_dist_vars_div_ppar_cu(
  struct gkyl_dg_calc_pkpm_dist_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *bvar_surf,
  const struct gkyl_array *bvar, const struct gkyl_array *fIn, const struct gkyl_array *max_b,
  struct gkyl_array *pkpm_div_ppar
)
{
  if (!up || !conf_range || !phase_range || !bvar_surf || !bvar || !fIn || !max_b ||
      !pkpm_div_ppar || phase_range->volume <= 0) {
    return;
  }
  assert(conf_range->ndim == up->cdim && phase_range->ndim == up->cdim + 1);
  // The inlined index helpers divide in 32 bits.
  if (phase_range->volume >= (1L << 31)) {
    fprintf(
      stderr, "gkyl_dg_calc_pkpm_dist_vars_div_ppar_cu: phase_range volume %ld >= 2^31\n",
      phase_range->volume
    );
    abort();
  }
  int nthreads = (phase_range->nthreads > 0 && phase_range->nthreads <= 1024) ?
                   phase_range->nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(phase_range->volume, nthreads, 65535);
  if (nblocks <= 0) {
    return;
  }

  int cdim = up->cdim, poly_order = up->poly_order;
  enum gkyl_basis_type b_type = up->b_type;

  for (int dir = 0; dir < cdim; ++dir) {
    if (b_type == GKYL_BASIS_MODAL_SERENDIPITY) {
      if (poly_order == 1) {
        if (cdim == 1) {
          assert(pkpm_div_ppar->ncomp == 2);
          GKYL_PKPM_LAUNCH_DIV_PPAR(div_ppar_x_1x_ser_p1_kernel);
        } else if (cdim == 2) {
          assert(pkpm_div_ppar->ncomp == 4);
          if (dir == 0) {
            GKYL_PKPM_LAUNCH_DIV_PPAR(div_ppar_x_2x_ser_p1_kernel);
          } else {
            GKYL_PKPM_LAUNCH_DIV_PPAR(div_ppar_y_2x_ser_p1_kernel);
          }
        } else if (cdim == 3) {
          assert(pkpm_div_ppar->ncomp == 8);
          gkyl_pkpm_dist_vars_div_ppar_3x_ser_p1_cu(
            dir, nblocks, nthreads, up, conf_range, phase_range, bvar_surf, bvar, fIn, max_b,
            pkpm_div_ppar
          );
        } else {
          pkpm_dist_vars_dispatch_error(
            "gkyl_dg_calc_pkpm_dist_vars_div_ppar_cu", b_type, cdim, poly_order
          );
        }
      } else if (poly_order == 2 && cdim == 1) {
        assert(pkpm_div_ppar->ncomp == 3);
        GKYL_PKPM_LAUNCH_DIV_PPAR(div_ppar_x_1x_ser_p2_kernel);
      } else {
        pkpm_dist_vars_dispatch_error(
          "gkyl_dg_calc_pkpm_dist_vars_div_ppar_cu", b_type, cdim, poly_order
        );
      }
    } else if (b_type == GKYL_BASIS_MODAL_TENSOR) {
      if (poly_order == 1) {
        // The tensor p=1 table entries are the serendipity kernels.
        if (cdim == 1) {
          assert(pkpm_div_ppar->ncomp == 2);
          GKYL_PKPM_LAUNCH_DIV_PPAR(div_ppar_x_1x_ser_p1_kernel);
        } else if (cdim == 2) {
          assert(pkpm_div_ppar->ncomp == 4);
          if (dir == 0) {
            GKYL_PKPM_LAUNCH_DIV_PPAR(div_ppar_x_2x_ser_p1_kernel);
          } else {
            GKYL_PKPM_LAUNCH_DIV_PPAR(div_ppar_y_2x_ser_p1_kernel);
          }
        } else if (cdim == 3) {
          assert(pkpm_div_ppar->ncomp == 8);
          gkyl_pkpm_dist_vars_div_ppar_3x_ser_p1_cu(
            dir, nblocks, nthreads, up, conf_range, phase_range, bvar_surf, bvar, fIn, max_b,
            pkpm_div_ppar
          );
        } else {
          pkpm_dist_vars_dispatch_error(
            "gkyl_dg_calc_pkpm_dist_vars_div_ppar_cu", b_type, cdim, poly_order
          );
        }
      } else if (poly_order == 2 && cdim == 1) {
        assert(pkpm_div_ppar->ncomp == 3);
        GKYL_PKPM_LAUNCH_DIV_PPAR(div_ppar_x_1x_tensor_p2_kernel);
      } else if (poly_order == 2 && cdim == 2) {
        assert(pkpm_div_ppar->ncomp == 9);
        if (dir == 0) {
          GKYL_PKPM_LAUNCH_DIV_PPAR(div_ppar_x_2x_tensor_p2_kernel);
        } else {
          GKYL_PKPM_LAUNCH_DIV_PPAR(div_ppar_y_2x_tensor_p2_kernel);
        }
      } else {
        pkpm_dist_vars_dispatch_error(
          "gkyl_dg_calc_pkpm_dist_vars_div_ppar_cu", b_type, cdim, poly_order
        );
      }
    } else {
      pkpm_dist_vars_dispatch_error(
        "gkyl_dg_calc_pkpm_dist_vars_div_ppar_cu", b_type, cdim, poly_order
      );
    }
  }
}

gkyl_dg_calc_pkpm_dist_vars *
gkyl_dg_calc_pkpm_dist_vars_cu_dev_new(
  const struct gkyl_rect_grid *phase_grid, const struct gkyl_basis *cbasis
)
{
  struct gkyl_dg_calc_pkpm_dist_vars *up = (struct gkyl_dg_calc_pkpm_dist_vars *)gkyl_calloc(
    1, sizeof(struct gkyl_dg_calc_pkpm_dist_vars)
  );

  up->phase_grid = *phase_grid;
  enum gkyl_basis_type b_type = cbasis->b_type;
  int cdim = cbasis->ndim;
  up->cdim = cdim;
  int poly_order = cbasis->poly_order;
  // Dispatch key for the host-side kernel specialization switch.
  up->b_type = b_type;
  up->poly_order = poly_order;

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  struct gkyl_dg_calc_pkpm_dist_vars *up_cu =
    (struct gkyl_dg_calc_pkpm_dist_vars *)gkyl_cu_malloc(sizeof(gkyl_dg_calc_pkpm_dist_vars));
  gkyl_cu_memcpy(up_cu, up, sizeof(gkyl_dg_calc_pkpm_dist_vars), GKYL_CU_MEMCPY_H2D);

  // set parent on_dev pointer
  up->on_dev = up_cu;

  return up;
}

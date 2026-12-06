/* -*- c++ -*- */

// Self-contained non-RDC CUDA fast path for the FEM Poisson solution transfer
// (gkyl_fem_poisson get_sol) in 1x and 2x serendipity p1.
//
// The generic implementation reaches the generated solution stencil through
// the function-pointer table in up->kernels_cu (an indirect device call). This
// translation unit is compiled with -rdc=false (NVCC_NORDC_FLAGS in
// moments/Makefile-moments) and embeds the canonical generated kernels
// (fem_poisson_local_to_global.c and fem_poisson_sol_stencil.c) inside a
// private namespace so every boundary/periodicity node-numbering convention
// matches stock Gkeyll bit-for-bit with STACK:0 LOCAL:0 on sm_80 and sm_120.

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_fem_poisson.h>
#include <gkyl_fem_poisson_kernels.h>
#undef GKYL_CU_D
#define GKYL_CU_D
#include <gkyl_fem_poisson_priv.h>
#undef GKYL_CU_D
#define GKYL_CU_D __host__ __device__
#include <gkyl_range.h>
#include <gkyl_util.h>
}

namespace fem_poisson_fast_inl
{

#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__

#include "../ker/fem_poisson/fem_poisson_local_to_global.c"
#include "../ker/fem_poisson/fem_poisson_sol_stencil.c"

#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__

} // namespace fem_poisson_fast_inl

namespace
{

__device__ __forceinline__ void
fem_inv_idx1(const struct gkyl_range *range, unsigned long loc, int *idx)
{
  unsigned long stride = (unsigned long)range->iac[1];
  idx[0] = (int)(loc / stride) + range->lower[0];
}

__device__ __forceinline__ void
fem_inv_idx2(const struct gkyl_range *range, unsigned long loc, int *idx)
{
  unsigned long stride = (unsigned long)range->iac[1];
  unsigned long q0 = loc / stride;
  unsigned long rem = loc - q0 * stride;
  idx[0] = (int)q0 + range->lower[0];
  stride = (unsigned long)range->iac[2];
  idx[1] = (int)(rem / stride) + range->lower[1];
}

template <bool PERIODIC>
__global__ static void
fem_poisson_get_sol_1x_p1_kernel(
  struct gkyl_array *x_local, const double *x_global, struct gkyl_range range
)
{
  namespace inl = fem_poisson_fast_inl;
  int idx[GKYL_MAX_CDIM];
  int idx0[GKYL_MAX_CDIM];
  int num_cells[GKYL_MAX_CDIM];
  long globalidx[2];
  num_cells[0] = range.upper[0] - range.lower[0] + 1;

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume; linc1 += (unsigned long)gridDim.x * blockDim.x) {
    fem_inv_idx1(&range, linc1, idx);
    long start = gkyl_ridx1(range, idx[0]);
    double *xl = (double *)gkyl_array_fetch(x_local, start);
    idx0[0] = idx[0] - range.lower[0];
    bool is_upx = (idx[0] == range.upper[0]);
    if (PERIODIC) {
      if (is_upx) {
        inl::fem_poisson_local_to_global_1x_ser_p1_upx_periodicx(num_cells, idx0, globalidx);
      } else {
        inl::fem_poisson_local_to_global_1x_ser_p1_inx_periodicx(num_cells, idx0, globalidx);
      }
    } else {
      if (is_upx) {
        inl::fem_poisson_local_to_global_1x_ser_p1_upx_nonperiodicx(num_cells, idx0, globalidx);
      } else {
        inl::fem_poisson_local_to_global_1x_ser_p1_inx_nonperiodicx(num_cells, idx0, globalidx);
      }
    }
    inl::fem_poisson_sol_stencil_1x_ser_p1(x_global, globalidx, xl);
  }
}

template <bool PERIODIC_X, bool PERIODIC_Y>
__global__ static void
fem_poisson_get_sol_2x_p1_kernel(
  struct gkyl_array *x_local, const double *x_global, struct gkyl_range range
)
{
  namespace inl = fem_poisson_fast_inl;
  int idx[GKYL_MAX_CDIM];
  int idx0[GKYL_MAX_CDIM];
  int num_cells[GKYL_MAX_CDIM];
  long globalidx[4];
  num_cells[0] = range.upper[0] - range.lower[0] + 1;
  num_cells[1] = range.upper[1] - range.lower[1] + 1;

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)range.volume; linc1 += (unsigned long)gridDim.x * blockDim.x) {
    fem_inv_idx2(&range, linc1, idx);
    long start = gkyl_ridx2(range, idx[0], idx[1]);
    double *xl = (double *)gkyl_array_fetch(x_local, start);
    idx0[0] = idx[0] - range.lower[0];
    idx0[1] = idx[1] - range.lower[1];
    int keri = (idx[0] == range.upper[0] ? 1 : 0) + (idx[1] == range.upper[1] ? 2 : 0);
    if (PERIODIC_X && PERIODIC_Y) {
      if (keri == 0) {
        inl::fem_poisson_local_to_global_2x_ser_p1_inx_periodicx_iny_periodicy(
          num_cells, idx0, globalidx
        );
      } else if (keri == 1) {
        inl::fem_poisson_local_to_global_2x_ser_p1_upx_periodicx_iny_periodicy(
          num_cells, idx0, globalidx
        );
      } else if (keri == 2) {
        inl::fem_poisson_local_to_global_2x_ser_p1_inx_periodicx_upy_periodicy(
          num_cells, idx0, globalidx
        );
      } else {
        inl::fem_poisson_local_to_global_2x_ser_p1_upx_periodicx_upy_periodicy(
          num_cells, idx0, globalidx
        );
      }
    } else if (PERIODIC_X && !PERIODIC_Y) {
      if (keri == 0) {
        inl::fem_poisson_local_to_global_2x_ser_p1_inx_periodicx_iny_nonperiodicy(
          num_cells, idx0, globalidx
        );
      } else if (keri == 1) {
        inl::fem_poisson_local_to_global_2x_ser_p1_upx_periodicx_iny_nonperiodicy(
          num_cells, idx0, globalidx
        );
      } else if (keri == 2) {
        inl::fem_poisson_local_to_global_2x_ser_p1_inx_periodicx_upy_nonperiodicy(
          num_cells, idx0, globalidx
        );
      } else {
        inl::fem_poisson_local_to_global_2x_ser_p1_upx_periodicx_upy_nonperiodicy(
          num_cells, idx0, globalidx
        );
      }
    } else if (!PERIODIC_X && PERIODIC_Y) {
      if (keri == 0) {
        inl::fem_poisson_local_to_global_2x_ser_p1_inx_nonperiodicx_iny_periodicy(
          num_cells, idx0, globalidx
        );
      } else if (keri == 1) {
        inl::fem_poisson_local_to_global_2x_ser_p1_upx_nonperiodicx_iny_periodicy(
          num_cells, idx0, globalidx
        );
      } else if (keri == 2) {
        inl::fem_poisson_local_to_global_2x_ser_p1_inx_nonperiodicx_upy_periodicy(
          num_cells, idx0, globalidx
        );
      } else {
        inl::fem_poisson_local_to_global_2x_ser_p1_upx_nonperiodicx_upy_periodicy(
          num_cells, idx0, globalidx
        );
      }
    } else {
      if (keri == 0) {
        inl::fem_poisson_local_to_global_2x_ser_p1_inx_nonperiodicx_iny_nonperiodicy(
          num_cells, idx0, globalidx
        );
      } else if (keri == 1) {
        inl::fem_poisson_local_to_global_2x_ser_p1_upx_nonperiodicx_iny_nonperiodicy(
          num_cells, idx0, globalidx
        );
      } else if (keri == 2) {
        inl::fem_poisson_local_to_global_2x_ser_p1_inx_nonperiodicx_upy_nonperiodicy(
          num_cells, idx0, globalidx
        );
      } else {
        inl::fem_poisson_local_to_global_2x_ser_p1_upx_nonperiodicx_upy_nonperiodicy(
          num_cells, idx0, globalidx
        );
      }
    }
    inl::fem_poisson_sol_stencil_2x_ser_p1(x_global, globalidx, xl);
  }
}

} // namespace

extern "C" bool
gkyl_fem_poisson_has_fast_sol_cu(int dim, int poly_order, enum gkyl_basis_type b_type)
{
  return b_type == GKYL_BASIS_MODAL_SERENDIPITY && poly_order == 1 && (dim == 1 || dim == 2);
}

extern "C" bool
gkyl_fem_poisson_get_sol_fast_cu(
  struct gkyl_fem_poisson *up, struct gkyl_array *phiout, double *x_cu
)
{
  if (!up || !up->solve_range || !phiout || !x_cu) {
    return false;
  }
  if (up->solve_range->volume <= 0) {
    return true;
  }
  if (up->solve_range->ndim != up->ndim) {
    return false;
  }
  if (!gkyl_fem_poisson_has_fast_sol_cu(up->ndim, up->poly_order, up->basis_type)) {
    return false;
  }
  const int nthreads = (phiout->nthreads > 0 && phiout->nthreads <= 1024) ?
                         phiout->nthreads :
                         GKYL_DEFAULT_NUM_THREADS;
  const int nblocks = gkyl_cu_nblocks_capped(up->solve_range->volume, nthreads, 65535);
  if (nthreads <= 0 || nblocks <= 0) {
    return false;
  }
  if (up->ndim == 1) {
    if (up->isdirperiodic[0]) {
      fem_poisson_get_sol_1x_p1_kernel<true>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(phiout->on_dev, x_cu, *up->solve_range);
    } else {
      fem_poisson_get_sol_1x_p1_kernel<false>
        <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(phiout->on_dev, x_cu, *up->solve_range);
    }
    return true;
  }
  if (up->isdirperiodic[0] && up->isdirperiodic[1]) {
    fem_poisson_get_sol_2x_p1_kernel<true, true>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(phiout->on_dev, x_cu, *up->solve_range);
  } else if (up->isdirperiodic[0] && !up->isdirperiodic[1]) {
    fem_poisson_get_sol_2x_p1_kernel<true, false>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(phiout->on_dev, x_cu, *up->solve_range);
  } else if (!up->isdirperiodic[0] && up->isdirperiodic[1]) {
    fem_poisson_get_sol_2x_p1_kernel<false, true>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(phiout->on_dev, x_cu, *up->solve_range);
  } else {
    fem_poisson_get_sol_2x_p1_kernel<false, false>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(phiout->on_dev, x_cu, *up->solve_range);
  }
  return true;
}

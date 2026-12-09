/* -*- c++ -*- */
#include <cublas_v2.h>
#include <cuda_runtime.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_cu_capture_check_priv.h>
#include <gkyl_mat.h>
#include <gkyl_mat_priv.h>
#include <gkyl_util.h>
}

#include <gkyl_gpu_arch_priv.h>

#include <assert.h>
#include <utility>

// Systems below which the batched solve launches one-warp CTAs (so small batches spread over the
// SMs), and warps per CTA otherwise.
#define MAT_CU_SMALL_BATCH 4096
#define MAT_CU_WARPS_PER_BLOCK 4

// Solves the num systems of size N stored back to back in a_all (N x N each) and x_all (N x nrhs
// each), one warp per system: each warp copies its matrix into its shared-memory tile, factors it,
// writes the factors, 1-based pivots and info back, then solves the right-hand sides of a system
// with info == 0 one at a time and overwrites them. A system with an exactly zero pivot (info > 0)
// keeps its right-hand sides and increments *nfail. A system that met a NaN or an infinity
// (MAT_WARP_LU_NOT_FINITE) is not a failure, as cuBLAS getrf reported info = 0 for it: its info is
// 0 and every one of its right-hand sides is overwritten with NaN.
template <int N>
__global__ void __launch_bounds__(32 * MAT_CU_WARPS_PER_BLOCK) mat_cu_nmat_linsolve_lu_warp_ker(
  size_t num, size_t nrhs, double *a_all, double *x_all, int *ipiv, int *infos, int *nfail
)
{
  constexpr int LD = mat_warp_lu_ld(N), TILE = mat_warp_lu_tile_size(N);
  extern __shared__ double mat_cu_tiles[];
  const int lane = mat_warp_lu_lane(), warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
  double *mat_tile = mat_cu_tiles + warp * TILE, *rhs_tile = mat_tile + LD * N;

  for (size_t sys = (size_t)blockIdx.x * nwarps + warp; sys < num;
       sys += (size_t)gridDim.x * nwarps) {
    double *a_sys = a_all + sys * N * N;
    if (lane < N) {
      for (int j = 0; j < N; ++j) {
        mat_tile[j * LD + lane] = a_sys[j * N + lane];
      }
    }
    __syncwarp();

    int pivot, row;
    const int info = mat_warp_lu_factor<N, LD>(mat_tile, &pivot, &row);
    if (lane < N) {
      for (int j = 0; j < N; ++j) {
        a_sys[j * N + lane] = mat_tile[j * LD + lane];
      }
      ipiv[sys * N + lane] = pivot + 1;
    }
    if (lane == 0) {
      const bool failed = info > 0;
      infos[sys] = failed ? info : 0;
      if (failed) {
        atomicAdd(nfail, 1);
      }
    }

    double *x_sys = x_all + sys * N * nrhs;
    if (info == MAT_WARP_LU_NOT_FINITE && lane < N) {
      for (size_t r = 0; r < nrhs; ++r) {
        x_sys[r * N + lane] = mat_warp_lu_nan();
      }
    }
    if (info == 0) {
      for (size_t r = 0; r < nrhs; ++r) {
        if (lane < N) {
          rhs_tile[lane] = x_sys[r * N + lane];
        }
        __syncwarp();
        const double x = mat_warp_lu_solve_factored<N, LD>(mat_tile, rhs_tile, row);
        __syncwarp();
        if (lane < N) {
          x_sys[r * N + lane] = x;
        }
      }
    }
    __syncwarp();
  }
}

// Launches mat_cu_nmat_linsolve_lu_warp_ker<N> over the systems of A and x; exits through
// checkCuda if the device cannot give a CTA its warps' tiles.
template <int N>
static void
mat_cu_nmat_linsolve_lu_warp_launch(gkyl_nmat_mem *mem, struct gkyl_nmat *A, struct gkyl_nmat *x)
{
  const int warps = A->num < MAT_CU_SMALL_BATCH ? 1 : MAT_CU_WARPS_PER_BLOCK;
  const size_t nblocks = (A->num + warps - 1) / warps;
  const size_t shared = warps * mat_warp_lu_tile_size(N) * sizeof(double);
  gkyl_cu_check_capture(gpu_arch_admit_dynamic_smem(mat_cu_nmat_linsolve_lu_warp_ker<N>, shared));
  mat_cu_nmat_linsolve_lu_warp_ker<N><<<nblocks, 32 * warps, shared, gkyl_cu_active_stream()>>>(
    A->num, x->nc, A->data, x->data, mem->ipiv_cu, mem->infos_cu, mem->nfail_cu
  );
}

typedef void (*mat_cu_nmat_linsolve_lu_warp_launch_t)(
  gkyl_nmat_mem *mem, struct gkyl_nmat *A, struct gkyl_nmat *x
);

template <int... I>
static constexpr mat_cu_nmat_linsolve_lu_warp_launch_t
mat_cu_nmat_linsolve_lu_warp_launcher(int n, std::integer_sequence<int, I...>)
{
  constexpr mat_cu_nmat_linsolve_lu_warp_launch_t launchers[] = {
    mat_cu_nmat_linsolve_lu_warp_launch<I + 1>...
  };
  return launchers[n - 1];
}

extern "C" bool
mat_cu_nmat_linsolve_lu_warp(gkyl_nmat_mem *mem, struct gkyl_nmat *A, struct gkyl_nmat *x)
{
  assert(mem->on_gpu);
  assert(mem->num == A->num);
  assert(mem->nrows == A->nr);
  assert(A->num <= x->num);
  assert(A->nr == A->nc && x->nr == A->nr);
  assert(A->nr >= 1 && A->nr <= MAT_WARP_LU_MAX_N);

  if (A->num == 0) {
    return true;
  }

  gkyl_cu_check_capture(cudaMemsetAsync(mem->nfail_cu, 0, sizeof(int), gkyl_cu_active_stream()));
  mat_cu_nmat_linsolve_lu_warp_launcher((int)A->nr, std::make_integer_sequence<int, MAT_WARP_LU_MAX_N>{})(
    mem, A, x
  );

  int nfail = 0;
  gkyl_cu_memcpy(&nfail, mem->nfail_cu, sizeof(int), GKYL_CU_MEMCPY_D2H);
  return nfail == 0;
}

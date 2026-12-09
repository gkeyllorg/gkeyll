#pragma once

#include <gkyl_prim_lbo_type.h>
#include <gkyl_rect_grid.h>

struct gkyl_array;
struct gkyl_range;

struct gkyl_prim_lbo_calc;

// CUDA advance of a gkyl_prim_lbo_calc (see gkyl_prim_lbo_calc_advance_cu).
typedef void (*prim_lbo_calc_advance_cu_t)(
  struct gkyl_prim_lbo_calc *calc, const struct gkyl_range *conf_rng, const struct gkyl_array *moms,
  const struct gkyl_array *boundary_corrections, const struct gkyl_array *nu,
  struct gkyl_array *prim_moms_out
);

struct gkyl_prim_lbo_calc {
  struct gkyl_rect_grid grid;
  const struct gkyl_prim_lbo_type *prim;

  bool is_first; // flag to indicate first call to update
  // Matrices for LHS and RHS, and memory for use in batched linear solve. On the GPU these are
  // host-managed handles, (re)allocated by the advances for their range (prim_lbo_calc_cu_reserve_systems,
  // prim_lbo_calc_cu_resize_batched_systems): kernels receive their ->on_dev pointers as arguments,
  // never through the device copy of this struct (on_dev, copied once at construction with these
  // null), which therefore must not be overwritten with the host struct (gkyl_cu_memcpy).
  struct gkyl_nmat *As, *xs;
  gkyl_nmat_mem *mem;

  uint32_t flags;
  struct gkyl_prim_lbo_calc *on_dev; // pointer to itself or device data
#ifdef GKYL_HAVE_CUDA
  // Host-only CUDA advance selection; null in the device copy.
  prim_lbo_calc_advance_cu_t advance_cu;
#endif
};

#ifdef GKYL_HAVE_CUDA
/**
 * Create new updater to compute primitive moments of distribution function on
 * NV-GPU. See new() method for documentation.
 */
struct gkyl_prim_lbo_calc *gkyl_prim_lbo_calc_cu_dev_new(
  const struct gkyl_rect_grid *grid, struct gkyl_prim_lbo_type *prim
);

/**
 * Compute primitive moments of distribution function. The phase_rng and conf_rng
 * MUST be a sub-ranges of the range on which the distribution
 * function and the moments are defined. These ranges must be
 * on_dev-consistently constructed.
 *
 * @param calc Primitive moment calculator updater to run
 * @param conf_rng Config-space range
 * @param moms Moments of distribution function (Zeroth, First, and Second)
 * @param boundary_corrections Momentum and Energy boundary corrections
 * @param prim_moms_out Output drift velocity and thermal speed squared.
 */
void gkyl_prim_lbo_calc_advance_cu(
  struct gkyl_prim_lbo_calc *calc, const struct gkyl_range *conf_rng, const struct gkyl_array *moms,
  const struct gkyl_array *boundary_corrections, const struct gkyl_array *nu,
  struct gkyl_array *prim_moms_out
);

/**
 * Generic CUDA advance (prim_lbo_calc_advance_cu_t) of any primitive-moment type: its set kernel
 * through the device function pointer, the batched LU solve of gkyl_nmat_linsolve_lu_pa and a copy
 * of the solutions. The advance of every type without a single-launch warp-LU advance (every Vlasov
 * type, and the gyrokinetic types prim_lbo_gyrokinetic_calc_set_advance_cu does not list).
 */
void prim_lbo_calc_advance_generic_cu(
  struct gkyl_prim_lbo_calc *calc, const struct gkyl_range *conf_rng, const struct gkyl_array *moms,
  const struct gkyl_array *boundary_corrections, const struct gkyl_array *nu,
  struct gkyl_array *prim_moms_out
);
#endif

#ifdef __CUDACC__

#include <assert.h>
#include <gkyl_array.h>
#include <gkyl_cu_capture_check_priv.h>
#include <gkyl_gpu_arch_priv.h>
#include <gkyl_mat.h>
#include <gkyl_mat_warp_lu_priv.h>
#include <gkyl_range.h>

// C++ linkage, so that the header can also be included from an extern "C" block.
extern "C++" {

// Single-warp LU solves of the primitive-moment systems (N = num_config * (udim + 1) <= 32) in one
// launch: each configuration cell's system is assembled in a shared-memory tile by the generated
// set kernel, solved by one warp with gkyl_mat_warp_lu_priv.h, and its N solution coefficients are
// written to the output cell (prim_lbo_copy_sol layout). A cell whose system has an exactly zero
// pivot receives its unsolved right-hand side, as the batched cuBLAS path left it, without a
// division by zero; a cell whose system holds a NaN or an infinity receives NaN, so that the
// blow-up propagates.
//
// Below PRIM_LBO_CALC_CU_SMALL_VOLUME cells a CTA is one warp holding one cell, so that small grids
// spread over the SMs. Larger grids use CTAs of PRIM_LBO_CALC_CU_WARPS_PER_BLOCK warps holding 32
// cells, so that the scalar set kernels run on one lane per cell across whole warps. The layout is
// chosen at launch from what the device admits (prim_lbo_calc_cu_launch_choose): the 32 systems are
// assembled in shared-memory tiles when these fit PRIM_LBO_CALC_CU_SHARED_BUDGET bytes and the
// device's per-CTA limit, else in a global staging buffer from which each warp copies the system it
// solves into its own tile; a device that admits neither runs the generic advance.
#define PRIM_LBO_CALC_CU_SMALL_VOLUME 4096
#define PRIM_LBO_CALC_CU_WARPS_PER_BLOCK 8
#define PRIM_LBO_CALC_CU_CELLS_PER_BLOCK 32
#define PRIM_LBO_CALC_CU_SHARED_BUDGET (96 * 1024)

// Set of one part of a cell's self-primitive-moment system: stores the entries of A and rhs that part
// `part` of the generated kernel owns (entries no part stores stay zero). A kernel inlined whole has
// one part.
typedef void (*prim_lbo_calc_cu_self_set_t)(
  int part, struct gkyl_mat *A, struct gkyl_mat *rhs, const double *moms,
  const double *boundary_corrections, const double *nu
);

// The generated self-primitive-moment kernel SET (Vlasov and gyrokinetic share its signature) as a
// one-part set.
template <void (*SET)(
  struct gkyl_mat *A, struct gkyl_mat *rhs, const double *moms, const double *boundary_corrections,
  const double *nu
)>
__device__ __forceinline__ static void
prim_lbo_calc_cu_self_whole(
  int part, struct gkyl_mat *A, struct gkyl_mat *rhs, const double *moms,
  const double *boundary_corrections, const double *nu
)
{
  SET(A, rhs, moms, boundary_corrections, nu);
}

// Offset in the super-range of cell `cell` (from 0, in gkyl_sub_range_inv_idx order) of the
// CDIM-dimensional range rng, as gkyl_range_idx of gkyl_sub_range_inv_idx with a constant dimension.
template <int CDIM>
__device__ __forceinline__ static long
prim_lbo_calc_cu_cell_offset(const struct gkyl_range *rng, unsigned long cell)
{
  long offset = rng->ac[0];
  unsigned long rem = cell;
#pragma unroll
  for (int d = 1; d <= CDIM; ++d) {
    unsigned long iac = (unsigned long)rng->iac[d];
    unsigned long q = rem / iac;
    rem -= q * iac;
    offset += ((long)q + rng->lower[d - 1]) * rng->ac[d];
  }
  return offset;
}

// Doubles between consecutive cell tiles in shared memory: an odd count, so that the lanes setting
// different cells' tiles at the same offset hit different banks.
__host__ __device__ constexpr int
prim_lbo_calc_cu_tile_stride(int n)
{
  return mat_warp_lu_tile_size(n) | 1;
}

// Bytes of dynamic shared memory of a CTA holding `tiles` tiles of N x N systems.
__host__ __device__ constexpr size_t
prim_lbo_calc_cu_tiles_bytes(int tiles, int n)
{
  return (size_t)tiles * prim_lbo_calc_cu_tile_stride(n) * sizeof(double);
}

// The cells of conf_rng in groups of `cells` per CTA: 1 with one-warp CTAs,
// PRIM_LBO_CALC_CU_CELLS_PER_BLOCK with PRIM_LBO_CALC_CU_WARPS_PER_BLOCK warps. For every group the
// systems are cleared, set_cell(part, cell, start, &A, &rhs) stores part `part` (< PARTS) of the
// system of each cell (cell: its position in conf_rng from 0, in gkyl_sub_range_inv_idx order;
// start: its offset in the arrays), then the warps solve the systems in turn (warp w: w, w + warps,
// ...) and write each solution (see mat_warp_lu_solve for a singular or non-finite system) to its
// cell of out. With one warp lane p sets part p; with several, lane c of warp p sets part p of cell
// c. The systems are assembled in shared-memory tiles, except with STAGED (several warps only):
// then in As and xs (global staging, at least conf_rng->volume N x N and N x 1 matrices, otherwise
// unused) and copied to the solving warp's tile. STAGED is a template parameter so that each kernel
// compiles only its own branch. Dynamic shared memory: prim_lbo_calc_cu_tile_stride(N) doubles per
// tile (cells tiles, or one per warp with global staging).
template <int CDIM, int N, int PARTS, bool STAGED, typename SET_CELL>
__device__ __forceinline__ static void
prim_lbo_calc_cu_warp_lu_cells(
  const struct gkyl_range *conf_rng, struct gkyl_nmat *As, struct gkyl_nmat *xs,
  struct gkyl_array *out, const SET_CELL &set_cell
)
{
  static_assert(PARTS >= 1 && PARTS <= PRIM_LBO_CALC_CU_WARPS_PER_BLOCK, "parts per set");
  constexpr int LD = mat_warp_lu_ld(N), STRIDE = prim_lbo_calc_cu_tile_stride(N);
  extern __shared__ double prim_lbo_calc_cu_tiles[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  const int cells = warps == 1 ? 1 : PRIM_LBO_CALC_CU_CELLS_PER_BLOCK;
  // The system this thread sets, and the part of it.
  const int set_slot = warps == 1 ? 0 : lane, set_part = warps == 1 ? lane : warp;
  const bool sets = set_part < PARTS;

  const unsigned long volume = conf_rng->volume;
  for (unsigned long first = (unsigned long)blockIdx.x * cells; first < volume;
       first += (unsigned long)gridDim.x * cells) {
    const unsigned long group = volume - first < (unsigned long)cells ? volume - first : cells;
    if (STAGED) {
      double *lhs0 = gkyl_nmat_get(As, first).data, *rhs0 = gkyl_nmat_get(xs, first).data;
      for (unsigned long t = threadIdx.x; t < group * N * N; t += blockDim.x) {
        lhs0[t] = 0.0;
      }
      for (unsigned long t = threadIdx.x; t < group * N; t += blockDim.x) {
        rhs0[t] = 0.0;
      }
    } else {
      for (int t = threadIdx.x; t < cells * STRIDE; t += blockDim.x) {
        prim_lbo_calc_cu_tiles[t] = 0.0;
      }
    }
    __syncthreads();
    if (sets && set_slot < group) {
      const unsigned long cell = first + set_slot;
      struct gkyl_mat lhs, rhs;
      if (STAGED) {
        lhs = gkyl_nmat_get(As, cell);
        rhs = gkyl_nmat_get(xs, cell);
      } else {
        lhs.nr = LD;
        lhs.nc = N;
        lhs.data = prim_lbo_calc_cu_tiles + set_slot * STRIDE;
        rhs.nr = N;
        rhs.nc = 1;
        rhs.data = lhs.data + LD * N;
      }
      set_cell(set_part, cell, prim_lbo_calc_cu_cell_offset<CDIM>(conf_rng, cell), &lhs, &rhs);
    }
    __syncthreads();

    for (int slot = warp; slot < group; slot += warps) {
      double *tile = prim_lbo_calc_cu_tiles + (STAGED ? warp : slot) * STRIDE;
      if (STAGED) {
        if (lane < N) {
          struct gkyl_mat lhs = gkyl_nmat_get(As, first + slot),
                          rhs = gkyl_nmat_get(xs, first + slot);
          for (int c = 0; c < N; ++c) {
            tile[c * LD + lane] = gkyl_mat_get(&lhs, lane, c);
          }
          tile[LD * N + lane] = gkyl_mat_get(&rhs, lane, 0);
        }
        __syncwarp();
      }
      double x;
      mat_warp_lu_solve<N, LD>(tile, tile + LD * N, &x);
      if (lane < N) {
        long start = prim_lbo_calc_cu_cell_offset<CDIM>(conf_rng, first + slot);
        ((double *)gkyl_array_fetch(out, start))[lane] = x;
      }
      __syncwarp();
    }
    __syncthreads();
  }
}

// Type of the self-primitive-moment warp-LU kernels.
typedef void (*prim_lbo_calc_self_warp_lu_cu_ker_t)(
  struct gkyl_range conf_rng, struct gkyl_nmat *As, struct gkyl_nmat *xs,
  const struct gkyl_array *moms, const struct gkyl_array *boundary_corrections,
  const struct gkyl_array *nu, struct gkyl_array *prim_moms_out
);

// Self-primitive moments of the cells of conf_rng with the PARTS-part set SET (STAGED, As and xs:
// see prim_lbo_calc_cu_warp_lu_cells).
template <int CDIM, int N, int PARTS, bool STAGED, prim_lbo_calc_cu_self_set_t SET>
__global__ static void __launch_bounds__(32 * PRIM_LBO_CALC_CU_WARPS_PER_BLOCK)
  prim_lbo_calc_self_warp_lu_cu_ker(
    struct gkyl_range conf_rng, struct gkyl_nmat *As, struct gkyl_nmat *xs,
    const struct gkyl_array *moms, const struct gkyl_array *boundary_corrections,
    const struct gkyl_array *nu, struct gkyl_array *prim_moms_out
  )
{
  prim_lbo_calc_cu_warp_lu_cells<CDIM, N, PARTS, STAGED>(
    &conf_rng, As, xs, prim_moms_out,
    [=](int part, unsigned long cell, long start, struct gkyl_mat *A, struct gkyl_mat *rhs) {
      SET(
        part, A, rhs, (const double *)gkyl_array_cfetch(moms, start),
        (const double *)gkyl_array_cfetch(boundary_corrections, start),
        (const double *)gkyl_array_cfetch(nu, start)
      );
    }
  );
}

// Launch shape of a warp-LU kernel on a configuration range of the given volume.
struct prim_lbo_calc_cu_launch {
  unsigned int nblocks, nthreads;
  size_t shared; // bytes of dynamic shared memory
  bool staged; // systems assembled in the global staging buffers (As and xs), not in shared memory
};

// True if the device admits a launch of kernel with `bytes` of dynamic shared memory
// (gpu_arch_admit_dynamic_smem, which opts in above the default 48 KiB), false if they exceed its
// per-CTA limit; exits through checkCuda on any other error.
static inline bool
prim_lbo_calc_cu_admits(const void *kernel, size_t bytes)
{
  const cudaError_t err = gpu_arch_admit_dynamic_smem(kernel, bytes);
  if (err == cudaErrorInvalidValue) {
    return false;
  }
  gkyl_cu_check_capture(err);
  return true;
}

// Chooses and admits the launch shape of a warp-LU advance for volume N x N systems, whose kernel
// is tiles_kernel (STAGED false) or staged_kernel (STAGED true): one tile per one-warp CTA below
// PRIM_LBO_CALC_CU_SMALL_VOLUME cells; above, the first that the device admits of
// PRIM_LBO_CALC_CU_CELLS_PER_BLOCK shared-memory tiles (when within PRIM_LBO_CALC_CU_SHARED_BUDGET)
// and global staging (one tile per warp). Returns false when the device admits none, so that the
// caller runs the generic advance (as upstream's, with no dynamic shared memory) rather than end
// the run.
static inline bool
prim_lbo_calc_cu_launch_choose(
  long volume, int n, const void *tiles_kernel, const void *staged_kernel,
  struct prim_lbo_calc_cu_launch *launch
)
{
  const bool small = volume < PRIM_LBO_CALC_CU_SMALL_VOLUME;
  const int cells = small ? 1 : PRIM_LBO_CALC_CU_CELLS_PER_BLOCK;
  launch->nblocks = (unsigned int)((volume + cells - 1) / cells);
  launch->nthreads = small ? 32 : 32 * PRIM_LBO_CALC_CU_WARPS_PER_BLOCK;
  launch->staged = false;
  launch->shared = prim_lbo_calc_cu_tiles_bytes(cells, n);
  const bool within_budget = small || launch->shared <= (size_t)PRIM_LBO_CALC_CU_SHARED_BUDGET;
  if (within_budget && prim_lbo_calc_cu_admits(tiles_kernel, launch->shared)) {
    return true;
  }
  if (small) {
    return false;
  }
  launch->staged = true;
  launch->shared = prim_lbo_calc_cu_tiles_bytes(PRIM_LBO_CALC_CU_WARPS_PER_BLOCK, n);
  return prim_lbo_calc_cu_admits(staged_kernel, launch->shared);
}

// Ensures that As and xs hold at least volume N x N systems and N x 1 right-hand sides, released and
// allocated again for volume cells when they hold fewer (so that an updater reused on a larger range
// never writes past them), together with any batched LU memory *mem sized for the old ones (the
// generic advance allocates it again). For the advances whose kernels touch only the first volume
// systems. As, xs and *mem are host-managed handles (see struct gkyl_prim_lbo_calc).
static inline void
prim_lbo_calc_cu_reserve_systems(
  long volume, int n, struct gkyl_nmat **As, struct gkyl_nmat **xs, gkyl_nmat_mem **mem
)
{
  if (*As == 0 || (size_t)volume > (*As)->num) {
    gkyl_nmat_release(*As);
    gkyl_nmat_release(*xs);
    if (*mem) {
      gkyl_nmat_linsolve_lu_release(*mem);
      *mem = 0;
    }
    *As = gkyl_nmat_cu_dev_new(volume, n, n);
    *xs = gkyl_nmat_cu_dev_new(volume, n, 1);
  }
}

// Ensures that As, xs and the batched LU memory *mem hold exactly volume systems, allocated again
// for any other volume (or when the staging of a warp-LU advance left As and xs without *mem):
// gkyl_nmat_linsolve_lu_pa solves every system of As, so a larger buffer left from an earlier range
// would solve its stale systems again (and may report them singular).
static inline void
prim_lbo_calc_cu_resize_batched_systems(
  long volume, int n, struct gkyl_nmat **As, struct gkyl_nmat **xs, gkyl_nmat_mem **mem
)
{
  if (*As == 0 || *mem == 0 || (size_t)volume != (*As)->num) {
    gkyl_nmat_release(*As);
    gkyl_nmat_release(*xs);
    if (*mem) {
      gkyl_nmat_linsolve_lu_release(*mem);
    }
    *As = gkyl_nmat_cu_dev_new(volume, n, n);
    *xs = gkyl_nmat_cu_dev_new(volume, n, 1);
    *mem = gkyl_nmat_linsolve_lu_cu_dev_new(volume, n);
  }
}

// The device pointers of the global staging buffers of a warp-LU launch on conf_rng (holding at
// least its volume systems; released with the updater), or null when the launch does not stage
// globally.
static inline void
prim_lbo_calc_cu_staging(
  const struct prim_lbo_calc_cu_launch *launch, const struct gkyl_range *conf_rng, int n,
  struct gkyl_nmat **As, struct gkyl_nmat **xs, gkyl_nmat_mem **mem, struct gkyl_nmat **As_dev,
  struct gkyl_nmat **xs_dev
)
{
  if (!launch->staged) {
    *As_dev = *xs_dev = 0;
    return;
  }
  prim_lbo_calc_cu_reserve_systems(conf_rng->volume, n, As, xs, mem);
  *As_dev = (*As)->on_dev;
  *xs_dev = (*xs)->on_dev;
}

// Self-primitive moments on the GPU in one launch: an advance_cu of gkyl_prim_lbo_calc for a
// primitive-moment type with CDIM configuration dimensions, N = num_config * (udim + 1) and the
// PARTS-part set SET; the generic advance on a device that admits no warp-LU launch shape.
template <int CDIM, int N, int PARTS, prim_lbo_calc_cu_self_set_t SET>
static void
prim_lbo_calc_advance_warp_lu_cu(
  struct gkyl_prim_lbo_calc *calc, const struct gkyl_range *conf_rng, const struct gkyl_array *moms,
  const struct gkyl_array *boundary_corrections, const struct gkyl_array *nu,
  struct gkyl_array *prim_moms_out
)
{
  if (conf_rng->volume == 0) {
    return;
  }
  // The kernel with shared-memory tiles [0] and with global staging [1].
  const prim_lbo_calc_self_warp_lu_cu_ker_t kernels[2] =
    {prim_lbo_calc_self_warp_lu_cu_ker<CDIM, N, PARTS, false, SET>,
     prim_lbo_calc_self_warp_lu_cu_ker<CDIM, N, PARTS, true, SET>};
  struct prim_lbo_calc_cu_launch launch;
  if (!prim_lbo_calc_cu_launch_choose(
        conf_rng->volume, N, (const void *)kernels[0], (const void *)kernels[1], &launch
      )) {
    prim_lbo_calc_advance_generic_cu(calc, conf_rng, moms, boundary_corrections, nu, prim_moms_out);
    return;
  }
  struct gkyl_nmat *As_dev, *xs_dev;
  prim_lbo_calc_cu_staging(&launch, conf_rng, N, &calc->As, &calc->xs, &calc->mem, &As_dev, &xs_dev);
  kernels[launch.staged]<<<launch.nblocks, launch.nthreads, launch.shared, gkyl_cu_active_stream()>>>(
    *conf_rng, As_dev, xs_dev, moms->on_dev, boundary_corrections->on_dev, nu->on_dev,
    prim_moms_out->on_dev
  );
}

} // extern "C++"

#endif

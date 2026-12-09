#pragma once

#include <gkyl_prim_lbo_type.h>
#include <gkyl_rect_grid.h>

struct gkyl_array;
struct gkyl_range;

struct gkyl_prim_lbo_cross_calc;

// CUDA advance of a gkyl_prim_lbo_cross_calc (see gkyl_prim_lbo_cross_calc_advance_cu).
typedef void (*prim_lbo_cross_calc_advance_cu_t)(
  struct gkyl_prim_lbo_cross_calc *calc, const struct gkyl_range *conf_rng,
  const struct gkyl_array *alpha_E, double self_m, const struct gkyl_array *self_moms,
  const struct gkyl_array *self_prim_moms, double other_m, const struct gkyl_array *other_moms,
  const struct gkyl_array *other_prim_moms, const struct gkyl_array *boundary_corrections,
  const struct gkyl_array *nu, struct gkyl_array *prim_moms_out
);

struct gkyl_prim_lbo_cross_calc {
  struct gkyl_rect_grid grid;
  const struct gkyl_prim_lbo_type *prim;

  bool is_first; // flag to indicate first call to update
  struct gkyl_nmat *As, *xs; // matrices for LHS and RHS
  gkyl_nmat_mem *mem; // memory for use in batched linear solve
  int nspecies; // number of species to cross-collide with

  uint32_t flags;
  struct gkyl_prim_lbo_cross_calc *on_dev; // pointer to itself or device data
#ifdef GKYL_HAVE_CUDA
  // Host-only CUDA advance selection; null in the device copy.
  prim_lbo_cross_calc_advance_cu_t advance_cu;
#endif
};

#ifdef GKYL_HAVE_CUDA
/**
 * Create new updater to compute cross-primitive moments of 
 * distribution function on NV-GPU. See new() method for documentation.
 */
struct gkyl_prim_lbo_cross_calc *gkyl_prim_lbo_cross_calc_cu_dev_new(
  const struct gkyl_rect_grid *grid, struct gkyl_prim_lbo_type *prim
);

/**
 * Compute cross-primitive moments of distribution function. The conf_rng
 * MUST be a sub-range of the range on which the distribution
 * function and the moments are defined. These ranges must be
 * on_dev-consistently constructed.
 *
 * @param calc Primitive moment calculator updater to run.
 * @param conf_rng Config-space range.
 * @param alpha_E Morse's alpha_E factor.
 * @param self_m Mass of the species.
 * @param self_moms Moments of distribution function (Zeroth, First, and Second).
 * @param self_prim_moms Drift velocity & thermal speed squared of this species.
 * @param other_m Mass of the colliding species.
 * @param other_moms Moments of distribution function (Zeroth, First, and Second).
 * @param other_prim_moms Drift velocity & thermal speed squared of the colliding species.
 * @param boundary_corrections Momentum and Energy boundary corrections.
 * @param nu Collision frequency.
 * @param prim_moms_out Output drift velocity and thermal speed squared.
 */
void gkyl_prim_lbo_cross_calc_advance_cu(
  struct gkyl_prim_lbo_cross_calc *calc, const struct gkyl_range *conf_rng,
  const struct gkyl_array *alpha_E, double self_m, const struct gkyl_array *self_moms,
  const struct gkyl_array *self_prim_moms, double other_m, const struct gkyl_array *other_moms,
  const struct gkyl_array *other_prim_moms, const struct gkyl_array *boundary_corrections,
  const struct gkyl_array *nu, struct gkyl_array *prim_moms_out
);

/**
 * Generic CUDA cross advance (prim_lbo_cross_calc_advance_cu_t) of any primitive-moment type: its
 * set kernel through the device function pointer, the batched LU solve and a copy of the solutions.
 * The advance of every type without a single-launch warp-LU advance (every Vlasov type, and the
 * gyrokinetic types prim_lbo_gyrokinetic_cross_calc_set_advance_cu does not list).
 */
void prim_lbo_cross_calc_advance_generic_cu(
  struct gkyl_prim_lbo_cross_calc *calc, const struct gkyl_range *conf_rng,
  const struct gkyl_array *alpha_E, double self_m, const struct gkyl_array *self_moms,
  const struct gkyl_array *self_prim_moms, double other_m, const struct gkyl_array *other_moms,
  const struct gkyl_array *other_prim_moms, const struct gkyl_array *boundary_corrections,
  const struct gkyl_array *nu, struct gkyl_array *prim_moms_out
);
#endif

#ifdef __CUDACC__

#include <gkyl_prim_lbo_calc_priv.h>

// C++ linkage, so that the header can also be included from an extern "C" block.
extern "C++" {

// Set of one part of a cell's cross-primitive-moment system (see prim_lbo_calc_cu_self_set_t).
typedef void (*prim_lbo_cross_calc_cu_set_t)(
  int part, struct gkyl_mat *A, struct gkyl_mat *rhs, const double *alpha_E, double self_m,
  const double *self_moms, const double *self_prim_moms, double other_m, const double *other_moms,
  const double *other_prim_moms, const double *boundary_corrections, const double *nu
);

// The generated cross-primitive-moment kernel SET (Vlasov and gyrokinetic share its signature) as a
// one-part set.
template <void (*SET)(
  struct gkyl_mat *A, struct gkyl_mat *rhs, const double *alpha_E, const double self_m,
  const double *self_moms, const double *self_prim_moms, const double other_m,
  const double *other_moms, const double *other_prim_moms, const double *boundary_corrections,
  const double *nu
)>
__device__ __forceinline__ static void
prim_lbo_cross_calc_cu_whole(
  int part, struct gkyl_mat *A, struct gkyl_mat *rhs, const double *alpha_E, double self_m,
  const double *self_moms, const double *self_prim_moms, double other_m, const double *other_moms,
  const double *other_prim_moms, const double *boundary_corrections, const double *nu
)
{
  SET(
    A, rhs, alpha_E, self_m, self_moms, self_prim_moms, other_m, other_moms, other_prim_moms,
    boundary_corrections, nu
  );
}

// Some generated cross kernels spill when inlined whole: they load all of their inputs before they
// store any entry of A and rhs. They are inlined in PRIM_LBO_CROSS_CALC_CU_PARTS(UDIM) parts
// instead, each run by its own thread and storing only the entries of A and rhs that
// prim_lbo_cross_calc_cu_part assigns to it: the generated file is included once per part with
// gkyl_mat_set defined as prim_lbo_cross_calc_cu_part_set (and its loops unrolled). The matrix,
// row and column of every gkyl_mat_set in the generated code are constants, so in each part the
// other parts' stores, and the inputs and arithmetic that only feed them, are dead code.

// Number of parts of a cross kernel with UDIM velocity components.
#define PRIM_LBO_CROSS_CALC_CU_PARTS(UDIM) ((UDIM) + 3)

// Tags of the generated code's matrices: the first argument of its gkyl_mat_set calls is A or rhs.
#define PRIM_LBO_CROSS_CALC_CU_TAG_A 0
#define PRIM_LBO_CROSS_CALC_CU_TAG_rhs 1

// The part that stores entry (r, c) of A or rhs (tag) for NC configuration modes and UDIM velocity
// components: the momentum rows of each velocity component (parts 0 to UDIM - 1), the energy rows
// of A in the velocity columns (UDIM) and in the vtSq columns (UDIM + 1), and the energy rows of
// rhs (UDIM + 2).
template <int NC, int UDIM>
__device__ __forceinline__ static int
prim_lbo_cross_calc_cu_part(int tag, size_t r, size_t c)
{
  if (r < UDIM * NC) {
    return (int)(r / NC);
  }
  return tag == PRIM_LBO_CROSS_CALC_CU_TAG_rhs ? UDIM + 2 : (c < UDIM * NC ? UDIM : UDIM + 1);
}

template <int NC, int UDIM, int PART>
__device__ __forceinline__ static void
prim_lbo_cross_calc_cu_part_set(int tag, struct gkyl_mat *mat, size_t r, size_t c, double val)
{
  if (prim_lbo_cross_calc_cu_part<NC, UDIM>(tag, r, c) == PART) {
    gkyl_mat_set(mat, r, c, val);
  }
}

// Type of the cross-primitive-moment warp-LU kernels.
typedef void (*prim_lbo_cross_calc_warp_lu_cu_ker_t)(
  struct gkyl_range conf_rng, struct gkyl_nmat *As, struct gkyl_nmat *xs,
  const struct gkyl_array *alpha_E, double self_m, const struct gkyl_array *self_moms,
  const struct gkyl_array *self_prim_moms, double other_m, const struct gkyl_array *other_moms,
  const struct gkyl_array *other_prim_moms, const struct gkyl_array *boundary_corrections,
  const struct gkyl_array *nu, struct gkyl_array *prim_moms_out
);

// Cross-primitive moments of the cells of conf_rng with the PARTS-part set SET (STAGED, As and xs:
// see prim_lbo_calc_cu_warp_lu_cells).
template <int CDIM, int N, int PARTS, bool STAGED, prim_lbo_cross_calc_cu_set_t SET>
__global__ static void __launch_bounds__(32 * PRIM_LBO_CALC_CU_WARPS_PER_BLOCK)
  prim_lbo_cross_calc_warp_lu_cu_ker(
    struct gkyl_range conf_rng, struct gkyl_nmat *As, struct gkyl_nmat *xs,
    const struct gkyl_array *alpha_E, double self_m, const struct gkyl_array *self_moms,
    const struct gkyl_array *self_prim_moms, double other_m, const struct gkyl_array *other_moms,
    const struct gkyl_array *other_prim_moms, const struct gkyl_array *boundary_corrections,
    const struct gkyl_array *nu, struct gkyl_array *prim_moms_out
  )
{
  prim_lbo_calc_cu_warp_lu_cells<CDIM, N, PARTS, STAGED>(
    &conf_rng, As, xs, prim_moms_out,
    [=](int part, unsigned long cell, long start, struct gkyl_mat *A, struct gkyl_mat *rhs) {
      SET(
        part, A, rhs, (const double *)gkyl_array_cfetch(alpha_E, start), self_m,
        (const double *)gkyl_array_cfetch(self_moms, start),
        (const double *)gkyl_array_cfetch(self_prim_moms, start), other_m,
        (const double *)gkyl_array_cfetch(other_moms, start),
        (const double *)gkyl_array_cfetch(other_prim_moms, start),
        (const double *)gkyl_array_cfetch(boundary_corrections, start),
        (const double *)gkyl_array_cfetch(nu, start)
      );
    }
  );
}

// Cross-primitive moments on the GPU in one launch: an advance_cu of gkyl_prim_lbo_cross_calc for a
// primitive-moment type with CDIM configuration dimensions, N = num_config * (udim + 1) and the
// PARTS-part set SET; the generic advance on a device that admits no warp-LU launch shape.
template <int CDIM, int N, int PARTS, prim_lbo_cross_calc_cu_set_t SET>
static void
prim_lbo_cross_calc_advance_warp_lu_cu(
  struct gkyl_prim_lbo_cross_calc *calc, const struct gkyl_range *conf_rng,
  const struct gkyl_array *alpha_E, double self_m, const struct gkyl_array *self_moms,
  const struct gkyl_array *self_prim_moms, double other_m, const struct gkyl_array *other_moms,
  const struct gkyl_array *other_prim_moms, const struct gkyl_array *boundary_corrections,
  const struct gkyl_array *nu, struct gkyl_array *prim_moms_out
)
{
  if (conf_rng->volume == 0) {
    return;
  }
  // The kernel with shared-memory tiles [0] and with global staging [1].
  const prim_lbo_cross_calc_warp_lu_cu_ker_t kernels[2] =
    {prim_lbo_cross_calc_warp_lu_cu_ker<CDIM, N, PARTS, false, SET>,
     prim_lbo_cross_calc_warp_lu_cu_ker<CDIM, N, PARTS, true, SET>};
  struct prim_lbo_calc_cu_launch launch;
  if (!prim_lbo_calc_cu_launch_choose(
        conf_rng->volume, N, (const void *)kernels[0], (const void *)kernels[1], &launch
      )) {
    prim_lbo_cross_calc_advance_generic_cu(
      calc, conf_rng, alpha_E, self_m, self_moms, self_prim_moms, other_m, other_moms,
      other_prim_moms, boundary_corrections, nu, prim_moms_out
    );
    return;
  }
  struct gkyl_nmat *As_dev, *xs_dev;
  prim_lbo_calc_cu_staging(&launch, conf_rng, N, &calc->As, &calc->xs, &calc->mem, &As_dev, &xs_dev);
  kernels[launch.staged]<<<launch.nblocks, launch.nthreads, launch.shared, gkyl_cu_active_stream()>>>(
    *conf_rng, As_dev, xs_dev, alpha_E->on_dev, self_m, self_moms->on_dev, self_prim_moms->on_dev,
    other_m, other_moms->on_dev, other_prim_moms->on_dev, boundary_corrections->on_dev, nu->on_dev,
    prim_moms_out->on_dev
  );
}

} // extern "C++"

#endif

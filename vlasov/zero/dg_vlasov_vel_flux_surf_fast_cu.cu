/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) GPU fast path for the Vlasov
// velocity-space surface-flux updater (gkyl_dg_vlasov_vel_flux_surf).
//
// Supported configuration (the one used by the gyrokinetic kinetic-neutral
// path): tensor p=1 hybrid phase basis (p=1 configuration x p=2 velocity),
// GKYL_MODEL_TRIAD, GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_NULL, 2x3v, no lo-order
// surfaces. The canonical generated nodal Lax-flux/force kernels are embedded
// verbatim below under private names so this translation unit has no indirect
// device calls and its kernels use zero local memory (STACK:0 LOCAL:0).
// Every other configuration returns false from the try-fast entry point and
// keeps the stock RDC implementation.

#include <stddef.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#define GKYL_VFS_STRUCT_ONLY
#include <gkyl_dg_vlasov_vel_flux_surf.h>
#include <gkyl_dg_vlasov_vel_flux_surf_priv.h>
#include <gkyl_flux_vlasov_kernels.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_surf_node_kernels.h>
#include <gkyl_vlasov_triad_nodal_kernels.h>
}

// Include the header-static 2x3v tensor p=1 mod2nod and nod2mod tables directly
// so -rdc=false uses initialized TU-local device tables with zero cross-TU linkage.
#include <gkyl_vlasov_flux_surf_mod2nod_tables_2x3v_tensor_p1.h>
#include <gkyl_vlasov_surf_nod2mod_tables_2x3v_tensor_p1.h>

#define ho_lax_flux_nodal_vx_2x3v_tensor_p1 vlasov_vfs_fast_ho_lax_flux_nodal_vx_2x3v_tensor_p1
#define ho_lax_flux_nodal_vx_2x3v_tensor_p1_cfl \
  vlasov_vfs_fast_ho_lax_flux_nodal_vx_2x3v_tensor_p1_cfl
#define ho_lax_flux_nodal_vx_2x3v_tensor_p1_g vlasov_vfs_fast_ho_lax_flux_nodal_vx_2x3v_tensor_p1_g
#define ho_lax_flux_nodal_vx_2x3v_tensor_p1_node \
  vlasov_vfs_fast_ho_lax_flux_nodal_vx_2x3v_tensor_p1_node
#define ho_lax_flux_nodal_vx_2x3v_tensor_p1_prj \
  vlasov_vfs_fast_ho_lax_flux_nodal_vx_2x3v_tensor_p1_prj
#define ho_lax_flux_nodal_vy_2x3v_tensor_p1 vlasov_vfs_fast_ho_lax_flux_nodal_vy_2x3v_tensor_p1
#define ho_lax_flux_nodal_vy_2x3v_tensor_p1_cfl \
  vlasov_vfs_fast_ho_lax_flux_nodal_vy_2x3v_tensor_p1_cfl
#define ho_lax_flux_nodal_vy_2x3v_tensor_p1_g vlasov_vfs_fast_ho_lax_flux_nodal_vy_2x3v_tensor_p1_g
#define ho_lax_flux_nodal_vy_2x3v_tensor_p1_node \
  vlasov_vfs_fast_ho_lax_flux_nodal_vy_2x3v_tensor_p1_node
#define ho_lax_flux_nodal_vy_2x3v_tensor_p1_prj \
  vlasov_vfs_fast_ho_lax_flux_nodal_vy_2x3v_tensor_p1_prj
#define ho_lax_flux_nodal_vz_2x3v_tensor_p1 vlasov_vfs_fast_ho_lax_flux_nodal_vz_2x3v_tensor_p1
#define ho_lax_flux_nodal_vz_2x3v_tensor_p1_cfl \
  vlasov_vfs_fast_ho_lax_flux_nodal_vz_2x3v_tensor_p1_cfl
#define ho_lax_flux_nodal_vz_2x3v_tensor_p1_g vlasov_vfs_fast_ho_lax_flux_nodal_vz_2x3v_tensor_p1_g
#define ho_lax_flux_nodal_vz_2x3v_tensor_p1_node \
  vlasov_vfs_fast_ho_lax_flux_nodal_vz_2x3v_tensor_p1_node
#define ho_lax_flux_nodal_vz_2x3v_tensor_p1_prj \
  vlasov_vfs_fast_ho_lax_flux_nodal_vz_2x3v_tensor_p1_prj
#define triad_nodal_hamil_vel_sparse_ho_alpha_quad_vx_2x3v_tensor_p1 \
  vlasov_vfs_fast_triad_nodal_hamil_vel_sparse_ho_alpha_quad_vx_2x3v_tensor_p1
#define triad_nodal_hamil_vel_sparse_ho_alpha_quad_vx_2x3v_tensor_p1_shared \
  vlasov_vfs_fast_triad_nodal_hamil_vel_sparse_ho_alpha_quad_vx_2x3v_tensor_p1_shared
#define triad_nodal_hamil_vel_sparse_ho_alpha_quad_vy_2x3v_tensor_p1 \
  vlasov_vfs_fast_triad_nodal_hamil_vel_sparse_ho_alpha_quad_vy_2x3v_tensor_p1
#define triad_nodal_hamil_vel_sparse_ho_alpha_quad_vy_2x3v_tensor_p1_shared \
  vlasov_vfs_fast_triad_nodal_hamil_vel_sparse_ho_alpha_quad_vy_2x3v_tensor_p1_shared
#define triad_nodal_hamil_vel_sparse_ho_alpha_quad_vz_2x3v_tensor_p1 \
  vlasov_vfs_fast_triad_nodal_hamil_vel_sparse_ho_alpha_quad_vz_2x3v_tensor_p1
#define triad_nodal_hamil_vel_sparse_ho_alpha_quad_vz_2x3v_tensor_p1_shared \
  vlasov_vfs_fast_triad_nodal_hamil_vel_sparse_ho_alpha_quad_vz_2x3v_tensor_p1_shared

#undef GKYL_CU_DH
#define GKYL_CU_DH static __device__ __forceinline__
#include "flux_vlasov/ho_lax_flux_nodal_vx_2x3v_tensor_p1.c"
#include "flux_vlasov/ho_lax_flux_nodal_vy_2x3v_tensor_p1.c"
#include "flux_vlasov/ho_lax_flux_nodal_vz_2x3v_tensor_p1.c"
#include "flux_vlasov/triad_nodal_hamil_vel_sparse_ho_alpha_quad_vx_2x3v_tensor_p1.c"
#include "flux_vlasov/triad_nodal_hamil_vel_sparse_ho_alpha_quad_vy_2x3v_tensor_p1.c"
#include "flux_vlasov/triad_nodal_hamil_vel_sparse_ho_alpha_quad_vz_2x3v_tensor_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__

#undef ho_lax_flux_nodal_vx_2x3v_tensor_p1
#undef ho_lax_flux_nodal_vx_2x3v_tensor_p1_cfl
#undef ho_lax_flux_nodal_vx_2x3v_tensor_p1_g
#undef ho_lax_flux_nodal_vx_2x3v_tensor_p1_node
#undef ho_lax_flux_nodal_vx_2x3v_tensor_p1_prj
#undef ho_lax_flux_nodal_vy_2x3v_tensor_p1
#undef ho_lax_flux_nodal_vy_2x3v_tensor_p1_cfl
#undef ho_lax_flux_nodal_vy_2x3v_tensor_p1_g
#undef ho_lax_flux_nodal_vy_2x3v_tensor_p1_node
#undef ho_lax_flux_nodal_vy_2x3v_tensor_p1_prj
#undef ho_lax_flux_nodal_vz_2x3v_tensor_p1
#undef ho_lax_flux_nodal_vz_2x3v_tensor_p1_cfl
#undef ho_lax_flux_nodal_vz_2x3v_tensor_p1_g
#undef ho_lax_flux_nodal_vz_2x3v_tensor_p1_node
#undef ho_lax_flux_nodal_vz_2x3v_tensor_p1_prj
#undef triad_nodal_hamil_vel_sparse_ho_alpha_quad_vx_2x3v_tensor_p1
#undef triad_nodal_hamil_vel_sparse_ho_alpha_quad_vy_2x3v_tensor_p1
#undef triad_nodal_hamil_vel_sparse_ho_alpha_quad_vz_2x3v_tensor_p1

namespace
{

template <int CDIR>
__device__ __forceinline__ int vlasov_vfs_fast_hamil_alpha_one(
  int tid, int off, const double *w, const double *dxv, const double *vmap, const double *jacob_pos,
  const double *jacob_vel_surf, const double *poisson_tensor_conf, const double *hamil,
  double *GKYL_RESTRICT O, double *GKYL_RESTRICT I
);

template <>
__device__ __forceinline__ int
vlasov_vfs_fast_hamil_alpha_one<0>(
  int tid, int off, const double *w, const double *dxv, const double *vmap, const double *jacob_pos,
  const double *jacob_vel_surf, const double *poisson_tensor_conf, const double *hamil,
  double *GKYL_RESTRICT O, double *GKYL_RESTRICT I
)
{
  return vlasov_vfs_fast_triad_nodal_hamil_vel_sparse_ho_alpha_quad_vx_2x3v_tensor_p1_shared(
    tid, off, w, dxv, vmap, jacob_pos, jacob_vel_surf, poisson_tensor_conf, hamil, O, I
  );
}
template <>
__device__ __forceinline__ int
vlasov_vfs_fast_hamil_alpha_one<1>(
  int tid, int off, const double *w, const double *dxv, const double *vmap, const double *jacob_pos,
  const double *jacob_vel_surf, const double *poisson_tensor_conf, const double *hamil,
  double *GKYL_RESTRICT O, double *GKYL_RESTRICT I
)
{
  return vlasov_vfs_fast_triad_nodal_hamil_vel_sparse_ho_alpha_quad_vy_2x3v_tensor_p1_shared(
    tid, off, w, dxv, vmap, jacob_pos, jacob_vel_surf, poisson_tensor_conf, hamil, O, I
  );
}
template <>
__device__ __forceinline__ int
vlasov_vfs_fast_hamil_alpha_one<2>(
  int tid, int off, const double *w, const double *dxv, const double *vmap, const double *jacob_pos,
  const double *jacob_vel_surf, const double *poisson_tensor_conf, const double *hamil,
  double *GKYL_RESTRICT O, double *GKYL_RESTRICT I
)
{
  return vlasov_vfs_fast_triad_nodal_hamil_vel_sparse_ho_alpha_quad_vz_2x3v_tensor_p1_shared(
    tid, off, w, dxv, vmap, jacob_pos, jacob_vel_surf, poisson_tensor_conf, hamil, O, I
  );
}

__device__ __forceinline__ int
vlasov_vfs_fast_hamil_alpha(
  int dir, int tid, int off, const double *w, const double *dxv, const double *vmap,
  const double *jacob_pos, const double *jacob_vel_surf, const double *poisson_tensor_conf,
  const double *hamil, double *GKYL_RESTRICT O, double *GKYL_RESTRICT I
)
{
  if (dir == 0) {
    return vlasov_vfs_fast_hamil_alpha_one<0>(
      tid, off, w, dxv, vmap, jacob_pos, jacob_vel_surf, poisson_tensor_conf, hamil, O, I
    );
  }
  if (dir == 1) {
    return vlasov_vfs_fast_hamil_alpha_one<1>(
      tid, off, w, dxv, vmap, jacob_pos, jacob_vel_surf, poisson_tensor_conf, hamil, O, I
    );
  }
  return vlasov_vfs_fast_hamil_alpha_one<2>(
    tid, off, w, dxv, vmap, jacob_pos, jacob_vel_surf, poisson_tensor_conf, hamil, O, I
  );
}

__device__ __forceinline__ void
vlasov_vfs_fast_lax_g(
  int dir, int tid, const double *f_l, const double *f_c, double *GKYL_RESTRICT G_l,
  double *GKYL_RESTRICT G_r
)
{
  if (dir == 0) {
    vlasov_vfs_fast_ho_lax_flux_nodal_vx_2x3v_tensor_p1_g(tid, f_l, f_c, G_l, G_r);
  } else if (dir == 1) {
    vlasov_vfs_fast_ho_lax_flux_nodal_vy_2x3v_tensor_p1_g(tid, f_l, f_c, G_l, G_r);
  } else {
    vlasov_vfs_fast_ho_lax_flux_nodal_vz_2x3v_tensor_p1_g(tid, f_l, f_c, G_l, G_r);
  }
}

__device__ __forceinline__ double
vlasov_vfs_fast_lax_node(
  int dir, int i, int j, const double *jacob_vel, double alpha, const double *G_l,
  const double *G_r, double *GKYL_RESTRICT F
)
{
  if (dir == 0) {
    return vlasov_vfs_fast_ho_lax_flux_nodal_vx_2x3v_tensor_p1_node(
      i, j, jacob_vel, alpha, G_l, G_r, F
    );
  }
  if (dir == 1) {
    return vlasov_vfs_fast_ho_lax_flux_nodal_vy_2x3v_tensor_p1_node(
      i, j, jacob_vel, alpha, G_l, G_r, F
    );
  }
  return vlasov_vfs_fast_ho_lax_flux_nodal_vz_2x3v_tensor_p1_node(
    i, j, jacob_vel, alpha, G_l, G_r, F
  );
}

__device__ __forceinline__ void
vlasov_vfs_fast_lax_prj(int dir, int tid, const double *F, double *GKYL_RESTRICT flux)
{
  if (dir == 0) {
    vlasov_vfs_fast_ho_lax_flux_nodal_vx_2x3v_tensor_p1_prj(tid, F, flux);
  } else if (dir == 1) {
    vlasov_vfs_fast_ho_lax_flux_nodal_vy_2x3v_tensor_p1_prj(tid, F, flux);
  } else {
    vlasov_vfs_fast_ho_lax_flux_nodal_vz_2x3v_tensor_p1_prj(tid, F, flux);
  }
}

__device__ __forceinline__ double
vlasov_vfs_fast_lax_cfl(
  int dir, const double *dxv, const double *jv_l, const double *jv, double alpha_max
)
{
  if (dir == 0) {
    return vlasov_vfs_fast_ho_lax_flux_nodal_vx_2x3v_tensor_p1_cfl(dxv, jv_l, jv, alpha_max);
  }
  if (dir == 1) {
    return vlasov_vfs_fast_ho_lax_flux_nodal_vy_2x3v_tensor_p1_cfl(dxv, jv_l, jv, alpha_max);
  }
  return vlasov_vfs_fast_ho_lax_flux_nodal_vz_2x3v_tensor_p1_cfl(dxv, jv_l, jv, alpha_max);
}

__global__ void
vlasov_vfs_fast_advance_2x3v_cu_ker(
  struct gkyl_dg_vlasov_vel_flux_surf *up, struct gkyl_range conf_range,
  struct gkyl_range phase_range, const struct gkyl_array *vmap, const struct gkyl_array *jacob_pos,
  const struct gkyl_array *jacob_vel_surf, const struct gkyl_array *poisson_tensor_conf,
  const struct gkyl_array *hamil, const struct gkyl_array *qmem, const struct gkyl_array *pot_tot,
  const struct gkyl_array *rad, const struct gkyl_array *fin, struct gkyl_array *cflrate,
  struct gkyl_array *vel_flux_surf
)
{
  // Per-node |alpha| values of the block, reduced to alpha_max per (cell, dir)
  // in two levels: the last GKYL_FLUX_SURF_CFL_REDUCERS node threads of each
  // cell each fold every GKYL_FLUX_SURF_CFL_REDUCERS-th node into a partial
  // (alongside the projection, which runs in the first node threads), and the
  // last node thread folds the partials after the barrier. fmax is exact, so
  // the result equals the CPU dispatch's serial reduction.
  __shared__ double alpha_smem[GKYL_DEFAULT_NUM_THREADS];
  __shared__ double alpha_part_smem[GKYL_DEFAULT_NUM_THREADS];
  // Stage-1 arrays of the sum-factorized nodal f evaluation, G[j*NA + a] per
  // side, filled cooperatively by the cell's node threads (one (outer shape,
  // inner node) item each; each cell owns a block of num_nodes entries per
  // side, which bounds the items); every node thread of the cell then reads
  // its stage-2 dot product from shared memory.
  __shared__ double G_smem[2 * GKYL_DEFAULT_NUM_THREADS];
  // This direction's nodal Lax flux, one entry per surface node of each cell
  // of the block; projected onto the surface modal basis by the lax_prj stage
  // (one thread per surface mode) and only then written to the flux array.
  __shared__ double F_smem[GKYL_DEFAULT_NUM_THREADS];
  // Shared factors of the force producers (dynamic shared memory, sized by the
  // launcher): per cell, the outer factors O[t*NO + i] of every term t of every
  // producer, then the inner factors I[t*NI + j]. The force at a node is the
  // dot product of the two over all terms.
  extern __shared__ double alpha_factors_smem[];

  constexpr int pdim = 5;
  constexpr int cdim = 2;
  constexpr int vdim = 3;
  (void)up;

  // One thread per surface node of each cell: threadIdx.x is the cell within
  // the block, (threadIdx.y, threadIdx.z) = (i_node, j_node) the
  // configuration-space and transverse velocity-space node the thread owns.
  //
  // The thread has two indices because the stages of the per-cell algorithm
  // divide their work differently:
  //  - the per-node stage (force dot product, Lax flux) works on the thread's
  //    own node and takes (i_node, j_node);
  //  - the cooperative stages (force-producer rows, stage 1 of the nodal f
  //    evaluation, the projection) have fewer work items than node threads
  //    and take tid, the thread's index among the cell's num_nodes node
  //    threads in the block's thread order: item tid goes to thread tid, so
  //    each stage's items occupy the fewest warps. Indexing those stages by
  //    the node instead spreads their items across warps, which slows the
  //    stage down: a warp runs a stage's code for all its lanes whether one
  //    or thirty-two of them have work. Which (shape, node) or mode item tid
  //    is, is decided inside the kernels; the launcher does not know.
  constexpr int NO = 4, NI = 16;
  const int num_nodes = NO * NI;
  const int i_node = threadIdx.y;
  const int j_node = threadIdx.z;
  const int tid = threadIdx.y + NO * threadIdx.z;
  const int num_red = GKYL_MIN2(GKYL_FLUX_SURF_CFL_REDUCERS, num_nodes);
  double *G_l = &G_smem[2 * num_nodes * threadIdx.x];
  double *G_c = G_l + num_nodes;
  double *F_cell = &F_smem[num_nodes * threadIdx.x];
  double *O = &alpha_factors_smem[threadIdx.x * up->alpha_nterms_max * (NO + NI)];
  double *I = O + up->alpha_nterms_max * NO;

  // CTA-uniform 64-bit block-stride loop so every thread in the block executes
  // the exact same number of iterations and reaches every __syncthreads()
  // barrier uniformly, while supporting arbitrary 64-bit phase_range.volume.
  const unsigned long total_blks =
    ((unsigned long)phase_range.volume - 1UL) / (unsigned long)blockDim.x + 1UL;
  for (unsigned long blk = (unsigned long)blockIdx.x; blk < total_blks;
       blk += (unsigned long)gridDim.x) {
    unsigned long linc1 = (unsigned long)threadIdx.x + blk * (unsigned long)blockDim.x;
    bool valid = linc1 < (unsigned long)phase_range.volume;

    int idx[6], idx_l[6], idx_vel[3], idx_hamil[3];
    double xcC[6];
    long vidx = 0;
    const double *poisson_tensor_conf_d = 0, *hamil_d = 0, *qmem_d = 0, *pot_tot_d = 0, *rad_d = 0;
    const double *jacob_pos_d = 0, *vmap_d = 0, *f_c = 0;
    double *cflrate_d = 0, *flux = 0;
    if (valid) {
      // inverse index from linc1 to idx
      // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
      // since update_range is a subrange
      gkyl_sub_range_inv_idx(&phase_range, linc1, idx);
      long cidx = gkyl_range_idx(&conf_range, idx);
      long pidx = gkyl_range_idx(&phase_range, idx);

#pragma unroll
      for (int i = 0; i < vdim; ++i) {
        idx_vel[i] = idx[cdim + i];
      }
      vidx = gkyl_range_idx(&up->vel_range, idx_vel);

#pragma unroll
      for (int i = 0; i < vdim; ++i) {
        idx_hamil[i] = idx[cdim + i];
      }
      long hidx = gkyl_range_idx(&up->hamil_range, idx_hamil);

      // Grab the cell center location for NC bracket calculation
      gkyl_rect_grid_cell_center(&up->phase_grid, idx, xcC);

      poisson_tensor_conf_d = (const double *)gkyl_array_cfetch(poisson_tensor_conf, cidx);
      hamil_d = (const double *)gkyl_array_cfetch(hamil, hidx);
      qmem_d = qmem ? (const double *)gkyl_array_cfetch(qmem, cidx) : 0;
      pot_tot_d = pot_tot ? (const double *)gkyl_array_cfetch(pot_tot, cidx) : 0;
      rad_d = rad ? (const double *)gkyl_array_cfetch(rad, vidx) : 0;
      jacob_pos_d = jacob_pos ? (const double *)gkyl_array_cfetch(jacob_pos, cidx) : 0;
      vmap_d = (const double *)gkyl_array_cfetch(vmap, vidx);
      f_c = (const double *)gkyl_array_cfetch(fin, pidx);
      cflrate_d = (double *)gkyl_array_fetch(cflrate, pidx);
      flux = (double *)gkyl_array_fetch(vel_flux_surf, pidx);
    }

    // Each cell owns *lower* fluxes in each velocity-space direction.
    // So we need the distribution function in our current cell, and the cell
    // one index lower in each direction. If we are at the lower velocity-space
    // edge, we call special kernels because we have *no* ghost cells in velocity
    // space, so we cannot index the distribution function in the lower direction
    // along that velocity-space edge.
#pragma unroll
    for (int dir = 0; dir < vdim; ++dir) {
      bool edge = valid && (idx[cdim + dir] == phase_range.lower[cdim + dir]);
      const double *f_l = 0, *jacob_vel_l_d = 0, *jacob_vel_d = 0;
      double node_alpha = 0.0;
      int nt = 0;
      if (valid && !edge) {
        gkyl_copy_int_arr(pdim, idx, idx_l);
        idx_l[cdim + dir] = idx_l[cdim + dir] - 1;
        long pidx_l = gkyl_range_idx(&phase_range, idx_l);
        f_l = (const double *)gkyl_array_cfetch(fin, pidx_l);
        // Velocity-space Jacobian of the lower neighbor in this direction, for
        // the minimum-Jacobian time-step estimate of the C^0 linear map.
        int idx_vel_l[GKYL_MAX_DIM];
#pragma unroll
        for (int i = 0; i < vdim; ++i) {
          idx_vel_l[i] = idx_l[cdim + i];
        }
        long vidx_l = gkyl_range_idx(&up->vel_range, idx_vel_l);
        jacob_vel_l_d = (const double *)gkyl_array_cfetch(jacob_vel_surf, vidx_l);
        jacob_vel_d = (const double *)gkyl_array_cfetch(jacob_vel_surf, vidx);

        // Shared work of the cell, one item per node thread: this thread's
        // row of the outer/inner factors of every force producer (each
        // producer's terms follow the previous one's) and its item of stage 1
        // of the nodal f evaluation.
        const double *dx = up->phase_grid.dx;
        nt += vlasov_vfs_fast_hamil_alpha(
          dir, tid, nt, xcC, dx, vmap_d, jacob_pos_d, jacob_vel_d, poisson_tensor_conf_d, hamil_d,
          O, I
        );
        vlasov_vfs_fast_lax_g(dir, tid, f_l, f_c, G_l, G_c);
      }
      __syncthreads();

      if (valid && !edge) {
        // Per-node work: the force at this thread's surface node is the dot
        // product of the shared outer and inner factors over all terms; nodal
        // Lax flux from the stage-1 arrays into the nodal buffer, keeping |alpha|
        // for the CFL reduction below.
        double alpha = 0.0;
        for (int t = 0; t < nt; ++t) {
          alpha += O[t * NO + i_node] * I[t * NI + j_node];
        }
        node_alpha =
          vlasov_vfs_fast_lax_node(dir, i_node, j_node, jacob_vel_d, alpha, G_l, G_c, F_cell);
      }
      alpha_smem[threadIdx.x + blockDim.x * tid] = node_alpha;
      __syncthreads();

      if (valid && !edge) {
        // Stage 3: projection of the cell's nodal flux onto the surface modal
        // basis, one inner surface mode per node thread.
        vlasov_vfs_fast_lax_prj(dir, tid, F_cell, flux);
        // First level of the alpha_max reduction, in the last node threads.
        if (tid >= num_nodes - num_red) {
          int r = tid - (num_nodes - num_red);
          double alpha_part = 0.0;
          for (int n = r; n < num_nodes; n += num_red) {
            alpha_part = fmax(alpha_part, alpha_smem[threadIdx.x + blockDim.x * n]);
          }
          alpha_part_smem[threadIdx.x + blockDim.x * r] = alpha_part;
        }
      }
      __syncthreads();

      if (valid && !edge && tid == num_nodes - 1) {
        // Second level of the reduction and the cell's CFL estimate (the next
        // direction's partials are only written after its two barriers).
        double alpha_max = 0.0;
        for (int r = 0; r < num_red; ++r) {
          alpha_max = fmax(alpha_max, alpha_part_smem[threadIdx.x + blockDim.x * r]);
        }
        double cfl =
          vlasov_vfs_fast_lax_cfl(dir, up->phase_grid.dx, jacob_vel_l_d, jacob_vel_d, alpha_max);
        // Always compute the flux, but if we are below threshold, ignore the stable time step estimate.
        if (fabs(f_l[0]) < up->skip_cell_thresh && fabs(f_c[0]) < up->skip_cell_thresh) {
          cfl = 0.0;
        }
        cflrate_d[0] += cfl;
      }
    }
    // Ensure all threads finish reading shared memory before the next block-stride iteration.
    __syncthreads();
  }
}

// Zero-force fast kernel for GKYL_MODEL_DEFAULT / GKYL_MODEL_SR when no E/B/phi/rad
// force is active: all force producers return 0 terms so alpha == 0, Fhat_nodal == 0,
// interior velocity-surface flux projections write 0.0, lower-edge cells are untouched
// (no_vel_flux_surf_edge), and cfl == 0.0.
__global__ static void
vlasov_vfs_fast_zero_noforce_cu_ker(
  struct gkyl_range phase_range, int cdim, int vdim, int nsurf,
  struct gkyl_array *GKYL_RESTRICT vel_flux_surf
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < phase_range.volume; linc1 += (unsigned long)blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, linc1, idx);
    long pidx = gkyl_range_idx(&phase_range, idx);
    double *flux = (double *)gkyl_array_fetch(vel_flux_surf, pidx);
    for (int dir = 0; dir < vdim; ++dir) {
      if (idx[cdim + dir] != phase_range.lower[cdim + dir]) {
        double *fdir = flux + dir * nsurf;
        for (int k = 0; k < nsurf; ++k) {
          fdir[k] = 0.0;
        }
      }
    }
  }
}

bool
vlasov_vfs_fast_is_noforce(const struct gkyl_dg_vlasov_vel_flux_surf *up)
{
  return up != nullptr && (up->model_id == GKYL_MODEL_DEFAULT || up->model_id == GKYL_MODEL_SR) &&
         !up->has_E && !up->has_phi && !up->has_B && !up->has_rad && up->pdim > up->cdim &&
         up->cdim >= 1 && up->pdim <= GKYL_MAX_DIM;
}

bool
vlasov_vfs_fast_is_2x3v_triad(const struct gkyl_dg_vlasov_vel_flux_surf *up)
{
  return up != nullptr && up->on_dev != nullptr && up->b_type == GKYL_BASIS_MODAL_TENSOR &&
         up->poly_order == 1 && up->cdim == 2 && up->pdim == 5 &&
         up->model_id == GKYL_MODEL_TRIAD && up->hamil_id == GKYL_HAMIL_VEL_SPARSE && !up->use_lo &&
         !up->has_E && !up->has_phi && !up->has_B && !up->has_rad && up->num_nodes_conf == 4 &&
         up->num_nodes_vel == 16;
}

} // namespace

extern "C" bool
gkyl_dg_vlasov_vel_flux_surf_is_fast_cu(const struct gkyl_dg_vlasov_vel_flux_surf *up)
{
  return vlasov_vfs_fast_is_2x3v_triad(up) || vlasov_vfs_fast_is_noforce(up);
}

extern "C" bool
gkyl_dg_vlasov_vel_flux_surf_try_fast_cu(
  struct gkyl_dg_vlasov_vel_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *poisson_tensor_conf,
  const struct gkyl_array *hamil, const struct gkyl_array *qmem, const struct gkyl_array *pot_tot,
  const struct gkyl_array *rad, const struct gkyl_array *fin, struct gkyl_array *cflrate,
  struct gkyl_array *vel_flux_surf
)
{
  if (!up || !phase_range || !conf_range) {
    return false;
  }
  if (phase_range->ndim != up->pdim || conf_range->ndim != up->cdim) {
    return false;
  }
  if (vlasov_vfs_fast_is_noforce(up)) {
    if (phase_range->volume <= 0) {
      return true;
    }
    int vdim = up->pdim - up->cdim;
    if (vdim <= 0 || vel_flux_surf == nullptr || (vel_flux_surf->ncomp % vdim) != 0) {
      return false;
    }
    int nsurf = (int)(vel_flux_surf->ncomp / vdim);
    int nblocks = gkyl_cu_nblocks_capped(phase_range->volume, 128, 65535);
    vlasov_vfs_fast_zero_noforce_cu_ker<<<nblocks, 128, 0, gkyl_cu_active_stream()>>>(
      *phase_range, up->cdim, vdim, nsurf, vel_flux_surf->on_dev
    );
    return true;
  }
  if (!vlasov_vfs_fast_is_2x3v_triad(up)) {
    return false;
  }
  if (phase_range->volume <= 0) {
    return true;
  }
  int num_nodes = up->num_nodes_conf * up->num_nodes_vel;
  if (num_nodes <= 0 || num_nodes > GKYL_DEFAULT_NUM_THREADS) {
    return false;
  }
  dim3 dimGrid, dimBlock;
  dimBlock.x = GKYL_DEFAULT_NUM_THREADS / num_nodes;
  dimBlock.y = up->num_nodes_conf;
  dimBlock.z = up->num_nodes_vel;
  dimGrid.x = gkyl_cu_nblocks_capped(phase_range->volume, (int)dimBlock.x, 65535);
  dimGrid.y = 1;
  dimGrid.z = 1;
  size_t alpha_smem =
    sizeof(double) * dimBlock.x * up->alpha_nterms_max * (up->num_nodes_conf + up->num_nodes_vel);
  if (alpha_smem + 5U * GKYL_DEFAULT_NUM_THREADS * sizeof(double) > 48U * 1024U) {
    return false;
  }
  vlasov_vfs_fast_advance_2x3v_cu_ker<<<dimGrid, dimBlock, alpha_smem, gkyl_cu_active_stream()>>>(
    up->on_dev, *conf_range, *phase_range, up->vmap->on_dev, up->jacob_pos->on_dev,
    up->jacob_vel_surf->on_dev, poisson_tensor_conf->on_dev, hamil->on_dev, qmem ? qmem->on_dev : 0,
    pot_tot ? pot_tot->on_dev : 0, rad ? rad->on_dev : 0, fin->on_dev, cflrate->on_dev,
    vel_flux_surf->on_dev
  );
  return true;
}

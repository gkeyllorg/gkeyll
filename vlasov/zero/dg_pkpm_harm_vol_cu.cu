/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_pkpm_harm_vol.h>
#include <gkyl_dg_pkpm_harm_vol_priv.h>
#include <gkyl_pkpm_block_launch_priv.h>
}

// The kernels take the generated kernels of their configuration-space dimension as template
// arguments and call them directly. Called through a table indexed by cdim, the device linker
// would size the stack of a 1x or 2x run for the 3x kernels (and for every address-taken function
// of the same parameter shape), and the driver reserves the largest stack of a launched kernel
// for every resident thread.

// One block per configuration cell (several in 1x, to fill a warp), a thread per node of each: the
// distinct coefficients at the nodes (and the raw w-flux node values), staged in shared memory a
// chunk of coefficients at a time, projected direction by direction by the threads together and
// copied to the entries of each cell, then the source rate of the column.
template <pkpm_harm_node_t node_kern>
__global__ static void
gkyl_dg_pkpm_harm_vol_coef_cu_kernel(
  const struct gkyl_dg_pkpm_harm_vol *up, struct gkyl_range conf_range,
  const struct gkyl_array *bvar, const struct gkyl_array *grad_b, const struct gkyl_array *u,
  const struct gkyl_array *grad_u, const struct gkyl_array *xi, const struct gkyl_array *grad_xi,
  const struct gkyl_array *grad_ln_n, const struct gkyl_array *theta, const struct gkyl_array *dtb,
  const struct gkyl_array *em, struct gkyl_array *coef, struct gkyl_array *wnode
)
{
  extern __shared__ double harm_vol_stage[]; // node values of a chunk, and the projections
  int num_nodes = up->num_nodes, nu = up->nu, chunk = up->chunk;
  int cells_per_block = up->cells_per_block;
  int cell = threadIdx.x / num_nodes, node = threadIdx.x % num_nodes;
  int idx[GKYL_MAX_DIM];
  double c[PKPM_HM_NU_MAX];
  for (unsigned long lin0 = blockIdx.x * cells_per_block; lin0 < conf_range.volume;
       lin0 += gridDim.x * cells_per_block) {
    int num_cells = (int)GKYL_MIN2((unsigned long)cells_per_block, conf_range.volume - lin0);
    bool active = cell < num_cells;
    long cidx = 0;
    if (active) {
      gkyl_sub_range_inv_idx(&conf_range, lin0 + cell, idx);
      cidx = gkyl_range_idx(&conf_range, idx);
      node_kern(
        up->qbym, (const double *)gkyl_array_cfetch(bvar, cidx),
        (const double *)gkyl_array_cfetch(grad_b, cidx), (const double *)gkyl_array_cfetch(u, cidx),
        (const double *)gkyl_array_cfetch(grad_u, cidx),
        (const double *)gkyl_array_cfetch(xi, cidx),
        (const double *)gkyl_array_cfetch(grad_xi, cidx),
        (const double *)gkyl_array_cfetch(grad_ln_n, cidx),
        (const double *)gkyl_array_cfetch(theta, cidx),
        (const double *)gkyl_array_cfetch(dtb, cidx), (const double *)gkyl_array_cfetch(em, cidx),
        node, c, (double *)gkyl_array_fetch(wnode, cidx)
      );
    }
    for (int k0 = 0; k0 < nu; k0 += chunk) {
      int num_k = GKYL_MIN2(chunk, nu - k0);
      double *nodal = harm_vol_stage, *buffer = nodal + num_cells * num_k * num_nodes;
      if (active) {
        for (int k = 0; k < num_k; ++k) {
          nodal[(cell * num_k + k) * num_nodes + node] = c[k0 + k];
        }
      }
      __syncthreads();
      const double *proj =
        pkpm_hm_project(up, threadIdx.x, blockDim.x, num_cells * num_k, nodal, buffer);
      for (int g = 0; g < num_cells; ++g) {
        gkyl_sub_range_inv_idx(&conf_range, lin0 + g, idx);
        double *ho = (double *)gkyl_array_fetch(coef, gkyl_range_idx(&conf_range, idx));
        pkpm_hm_copy_entries(
          up, threadIdx.x, blockDim.x, k0, num_k, num_cells * num_k, &proj[g * num_k], ho
        );
      }
      // the entries are in place, and the buffers free for the next chunk
      __syncthreads();
    }
    if (active && node == 0) {
      double *ho = (double *)gkyl_array_fetch(coef, cidx);
      ho[PKPM_HM_RATE(up)] = pkpm_hm_src_bound(up, ho);
    }
  }
}

// One block per configuration cell, its threads over the velocity cells: the threads form the
// matrices of the entries of the stored operator of the configuration cell together, in shared
// memory, then each adds the volume terms of its velocity cells.
template <pkpm_harm_mat_t mat_kern, pkpm_harm_vol_t vol_kern>
__global__ static void
gkyl_dg_pkpm_harm_vol_advance_cu_kernel(
  const struct gkyl_dg_pkpm_harm_vol *up, struct gkyl_range conf_range,
  struct gkyl_range phase_range, const struct gkyl_array *coef, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  extern __shared__ double harm_vol_mat[]; // nop matrices of nc x nc
  int cdim = up->cdim, nop = up->nop;
  int num_vel = phase_range.upper[cdim] - phase_range.lower[cdim] + 1;
  int idx[GKYL_MAX_DIM];
  double xc[GKYL_MAX_DIM];
  for (unsigned long linc = blockIdx.x; linc < conf_range.volume; linc += gridDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long cidx = gkyl_range_idx(&conf_range, idx);
    const double *ho = (const double *)gkyl_array_cfetch(coef, cidx);
    const double *jacob_pos = (const double *)gkyl_array_cfetch(up->jacob_pos, cidx);
    for (int e = threadIdx.x; e < nop; e += blockDim.x) {
      mat_kern(e, up->phase_grid.dx, jacob_pos, ho, harm_vol_mat);
    }
    __syncthreads();
    double rate = ho[PKPM_HM_RATE(up)];
    for (int iv = threadIdx.x; iv < num_vel; iv += blockDim.x) {
      int v = phase_range.lower[cdim] + iv;
      idx[cdim] = v;
      long pidx = gkyl_range_idx(&phase_range, idx);
      gkyl_rect_grid_cell_center(&up->phase_grid, idx, xc);
      vol_kern(
        xc, up->phase_grid.dx, pkpm_vel_map_vmap(&up->vel_map, v), harm_vol_mat,
        (const double *)gkyl_array_cfetch(fin, pidx), (double *)gkyl_array_fetch(rhs, pidx)
      );
      double *cfl = (double *)gkyl_array_fetch(cflrate, pidx);
      cfl[0] += rate;
    }
    // the matrices are not overwritten before every thread is done with them
    __syncthreads();
  }
}

typedef void (*harm_vol_coef_cu_kernel_t)(
  const struct gkyl_dg_pkpm_harm_vol *up, struct gkyl_range conf_range,
  const struct gkyl_array *bvar, const struct gkyl_array *grad_b, const struct gkyl_array *u,
  const struct gkyl_array *grad_u, const struct gkyl_array *xi, const struct gkyl_array *grad_xi,
  const struct gkyl_array *grad_ln_n, const struct gkyl_array *theta, const struct gkyl_array *dtb,
  const struct gkyl_array *em, struct gkyl_array *coef, struct gkyl_array *wnode
);
typedef void (*harm_vol_advance_cu_kernel_t)(
  const struct gkyl_dg_pkpm_harm_vol *up, struct gkyl_range conf_range,
  struct gkyl_range phase_range, const struct gkyl_array *coef, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
);

// The kernels of each configuration-space dimension (p=1 serendipity; indexed by cdim-1).
static const harm_vol_coef_cu_kernel_t harm_vol_coef_cu_kernels[] =
  {gkyl_dg_pkpm_harm_vol_coef_cu_kernel<pkpm_harm_node_1x_ser_p1>,
   gkyl_dg_pkpm_harm_vol_coef_cu_kernel<pkpm_harm_node_2x_ser_p1>,
   gkyl_dg_pkpm_harm_vol_coef_cu_kernel<pkpm_harm_node_3x_ser_p1>};
static const harm_vol_advance_cu_kernel_t harm_vol_advance_cu_kernels[] =
  {gkyl_dg_pkpm_harm_vol_advance_cu_kernel<pkpm_harm_mat_1x_ser_p1, pkpm_harm_vol_1x1v_ser_p1>,
   gkyl_dg_pkpm_harm_vol_advance_cu_kernel<pkpm_harm_mat_2x_ser_p1, pkpm_harm_vol_2x1v_ser_p1>,
   gkyl_dg_pkpm_harm_vol_advance_cu_kernel<pkpm_harm_mat_3x_ser_p1, pkpm_harm_vol_3x1v_ser_p1>};

// Bytes of the matrices of the stored operator of a configuration cell (shared memory of the
// advance kernel): nop matrices of nc x nc, nc = 2^cdim.
static size_t
harm_vol_mat_bytes(const struct gkyl_dg_pkpm_harm_vol *up)
{
  size_t nc = 1 << up->cdim;
  return up->nop * nc * nc * sizeof(double);
}

void
gkyl_dg_pkpm_harm_vol_coef_cu(
  const struct gkyl_dg_pkpm_harm_vol *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *bvar, const struct gkyl_array *grad_b, const struct gkyl_array *u,
  const struct gkyl_array *grad_u, const struct gkyl_array *xi, const struct gkyl_array *grad_xi,
  const struct gkyl_array *grad_ln_n, const struct gkyl_array *theta,
  const struct gkyl_array *dtB_over_magB, const struct gkyl_array *em, struct gkyl_array *coef,
  struct gkyl_array *wnode
)
{
  // one block per cells_per_block cells (at least one block), a thread per node of each (whole
  // warps)
  int num_blocks =
    GKYL_MAX2(1, (conf_range->volume + up->cells_per_block - 1) / up->cells_per_block);
  int num_threads = (up->cells_per_block * up->num_nodes + 31) / 32 * 32;
  size_t stage_bytes = sizeof(double) * up->cells_per_block * up->chunk * pkpm_hm_stage_len(up);
  harm_vol_coef_cu_kernels[up->cdim - 1]<<<num_blocks, num_threads, stage_bytes>>>(
    up->on_dev, *conf_range, bvar->on_dev, grad_b->on_dev, u->on_dev, grad_u->on_dev, xi->on_dev,
    grad_xi->on_dev, grad_ln_n->on_dev, theta->on_dev, dtB_over_magB->on_dev, em->on_dev,
    coef->on_dev, wnode->on_dev
  );
}

void
gkyl_dg_pkpm_harm_vol_advance_cu(
  const struct gkyl_dg_pkpm_harm_vol *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *coef, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  int num_vel = phase_range->upper[up->cdim] - phase_range->lower[up->cdim] + 1;
  harm_vol_advance_cu_kernels
    [up->cdim -
     1]<<<conf_range->volume, pkpm_block_launch_threads(num_vel), harm_vol_mat_bytes(up)>>>(
      up->on_dev, *conf_range, *phase_range, coef->on_dev, fin->on_dev, cflrate->on_dev, rhs->on_dev
    );
}

struct gkyl_dg_pkpm_harm_vol *
gkyl_dg_pkpm_harm_vol_cu_dev_inew(const struct gkyl_dg_pkpm_harm_vol_inp *inp)
{
  struct gkyl_dg_pkpm_harm_vol *up = (struct gkyl_dg_pkpm_harm_vol *)gkyl_malloc(sizeof(*up));
  gkyl_dg_pkpm_harm_vol_setup(up, inp);
  up->node_kern = 0;
  up->mat_kern = 0;
  up->vol_kern = 0;
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);
  pkpm_block_launch_set_shared(
    (const void *)harm_vol_advance_cu_kernels[up->cdim - 1], harm_vol_mat_bytes(up)
  );
  // The device copy needs the device pointer of the Jacobian array; the host object keeps the
  // acquired map for its own lifetime management.
  up->jacob_pos = inp->pos_map->jacob_pos->on_dev;
  up->vel_map = pkpm_vel_map_dev(inp->vel_range, inp->vel_map);
  struct gkyl_dg_pkpm_harm_vol *up_cu =
    (struct gkyl_dg_pkpm_harm_vol *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, up, sizeof(*up), GKYL_CU_MEMCPY_H2D);
  up->on_dev = up_cu;
  up->pos_map = gkyl_vlasov_position_map_acquire(inp->pos_map);
  up->jacob_pos = inp->pos_map->jacob_pos;
  up->vel_map = pkpm_vel_map_host(inp->vel_range, inp->vel_map);
  return up;
}

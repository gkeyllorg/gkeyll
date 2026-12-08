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

// One thread per configuration cell: its stored operator, the source rate of its column and the
// raw w-flux node values.
template <pkpm_harm_build_t build_kern>
__global__ static void
gkyl_dg_pkpm_harm_vol_coef_cu_kernel(
  const struct gkyl_dg_pkpm_harm_vol *up, struct gkyl_range conf_range,
  const struct gkyl_array *bvar, const struct gkyl_array *grad_b, const struct gkyl_array *u,
  const struct gkyl_array *grad_u, const struct gkyl_array *xi, const struct gkyl_array *grad_xi,
  const struct gkyl_array *grad_ln_n, const struct gkyl_array *theta, const struct gkyl_array *dtb,
  const struct gkyl_array *em, struct gkyl_array *coef, struct gkyl_array *wnode
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long cidx = gkyl_range_idx(&conf_range, idx);
    double *ho = (double *)gkyl_array_fetch(coef, cidx);
    build_kern(
      up->qbym, (const double *)gkyl_array_cfetch(bvar, cidx),
      (const double *)gkyl_array_cfetch(grad_b, cidx), (const double *)gkyl_array_cfetch(u, cidx),
      (const double *)gkyl_array_cfetch(grad_u, cidx), (const double *)gkyl_array_cfetch(xi, cidx),
      (const double *)gkyl_array_cfetch(grad_xi, cidx),
      (const double *)gkyl_array_cfetch(grad_ln_n, cidx),
      (const double *)gkyl_array_cfetch(theta, cidx), (const double *)gkyl_array_cfetch(dtb, cidx),
      (const double *)gkyl_array_cfetch(em, cidx), ho, (double *)gkyl_array_fetch(wnode, cidx)
    );
    ho[PKPM_HM_RATE(up)] = pkpm_hm_src_bound(up, ho);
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
  {gkyl_dg_pkpm_harm_vol_coef_cu_kernel<pkpm_harm_build_1x_ser_p1>,
   gkyl_dg_pkpm_harm_vol_coef_cu_kernel<pkpm_harm_build_2x_ser_p1>,
   gkyl_dg_pkpm_harm_vol_coef_cu_kernel<pkpm_harm_build_3x_ser_p1>};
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
  harm_vol_coef_cu_kernels[up->cdim - 1]<<<conf_range->nblocks, conf_range->nthreads>>>(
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
  up->build_kern = 0;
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

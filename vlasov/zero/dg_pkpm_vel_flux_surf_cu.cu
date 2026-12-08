/* -*- c++ -*- */

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_pkpm_vel_flux_surf.h>
#include <gkyl_dg_pkpm_vel_flux_surf_priv.h>
#include <gkyl_pkpm_block_launch_priv.h>
#include <gkyl_util.h>
}

// One block per configuration cell, its threads over the velocity faces: the block forms the node
// values of the configuration cell in shared memory, then each thread forms the flux of its lower
// v_par faces of the velocity cells but the lowest (the lower velocity domain edge, set by the
// closure). The generated kernels are template arguments, called directly (see
// dg_pkpm_harm_vol_cu.cu).
template <pkpm_vel_flux_nodes_t vel_nodes, pkpm_vel_flux_t vel_flux>
__global__ static void
gkyl_dg_pkpm_vel_flux_surf_advance_cu_kernel(
  const struct gkyl_dg_pkpm_vel_flux_surf *up, struct gkyl_range conf_range,
  struct gkyl_range phase_range, const struct gkyl_array *wnode, const struct gkyl_array *theta,
  const struct gkyl_array *bvar, const struct gkyl_array *alpha_0, const struct gkyl_array *c_h,
  const struct gkyl_array *fin, struct gkyl_array *vel_flux_surf
)
{
  extern __shared__ double vel_flux_nv[]; // [node][PKPM_HS_NODE_NV]
  int cdim = up->cdim;
  int num_face = phase_range.upper[cdim] - phase_range.lower[cdim];
  int idx[GKYL_MAX_DIM], idx_l[GKYL_MAX_DIM];
  double xc[GKYL_MAX_DIM];
  for (unsigned long linc = blockIdx.x; linc < conf_range.volume; linc += gridDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long cidx = gkyl_range_idx(&conf_range, idx);
    if (threadIdx.x == 0) {
      vel_nodes(
        (const double *)gkyl_array_cfetch(wnode, cidx),
        (const double *)gkyl_array_cfetch(theta, cidx),
        (const double *)gkyl_array_cfetch(bvar, cidx),
        (const double *)gkyl_array_cfetch(alpha_0, cidx),
        (const double *)gkyl_array_cfetch(c_h, cidx), vel_flux_nv
      );
    }
    __syncthreads();
    gkyl_copy_int_arr(cdim, idx, idx_l);
    for (int iv = threadIdx.x; iv < num_face; iv += blockDim.x) {
      int v = phase_range.lower[cdim] + 1 + iv;
      idx[cdim] = v;
      idx_l[cdim] = v - 1;
      long pidx = gkyl_range_idx(&phase_range, idx), pidx_l = gkyl_range_idx(&phase_range, idx_l);
      gkyl_rect_grid_cell_center(&up->phase_grid, idx, xc);
      // each trace is divided by the Jacobian of its own velocity cell
      vel_flux(
        xc, up->phase_grid.dx, pkpm_vel_map_vmap(&up->vel_map, v),
        pkpm_vel_map_jacob(&up->vel_map, v - 1), pkpm_vel_map_jacob(&up->vel_map, v), vel_flux_nv,
        (const double *)gkyl_array_cfetch(fin, pidx_l),
        (const double *)gkyl_array_cfetch(fin, pidx),
        (double *)gkyl_array_fetch(vel_flux_surf, pidx)
      );
    }
    // the node values are not overwritten before every thread is done with them
    __syncthreads();
  }
}

typedef void (*vel_flux_surf_cu_kernel_t)(
  const struct gkyl_dg_pkpm_vel_flux_surf *up, struct gkyl_range conf_range,
  struct gkyl_range phase_range, const struct gkyl_array *wnode, const struct gkyl_array *theta,
  const struct gkyl_array *bvar, const struct gkyl_array *alpha_0, const struct gkyl_array *c_h,
  const struct gkyl_array *fin, struct gkyl_array *vel_flux_surf
);

// The kernels of each configuration-space dimension (p=1 serendipity and tensor, which coincide;
// indexed by cdim-1).
static const vel_flux_surf_cu_kernel_t vel_flux_surf_cu_kernels[] =
  {gkyl_dg_pkpm_vel_flux_surf_advance_cu_kernel<
     pkpm_vel_flux_nodes_1x_ser_p1, pkpm_vel_flux_vpar_1x1v_ser_p1>,
   gkyl_dg_pkpm_vel_flux_surf_advance_cu_kernel<
     pkpm_vel_flux_nodes_2x_ser_p1, pkpm_vel_flux_vpar_2x1v_ser_p1>,
   gkyl_dg_pkpm_vel_flux_surf_advance_cu_kernel<
     pkpm_vel_flux_nodes_3x_ser_p1, pkpm_vel_flux_vpar_3x1v_ser_p1>};

// Bytes of the node values of a configuration cell (shared memory of the kernel): 5^cdim nodes.
static size_t
vel_flux_surf_nv_bytes(int cdim)
{
  size_t nn = 1;
  for (int d = 0; d < cdim; ++d) {
    nn *= 5;
  }
  return nn * PKPM_HS_NODE_NV * sizeof(double);
}

void
gkyl_dg_pkpm_vel_flux_surf_advance_cu(
  struct gkyl_dg_pkpm_vel_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *wnode,
  const struct gkyl_array *theta, const struct gkyl_array *bvar, const struct gkyl_array *alpha_0,
  const struct gkyl_array *c_h, const struct gkyl_array *fin, struct gkyl_array *vel_flux_surf
)
{
  int num_face = phase_range->upper[up->cdim] - phase_range->lower[up->cdim];
  vel_flux_surf_cu_kernels[up->cdim - 1]<<<
    conf_range->volume, pkpm_block_launch_threads(num_face), vel_flux_surf_nv_bytes(up->cdim)>>>(
    up->on_dev, *conf_range, *phase_range, wnode->on_dev, theta->on_dev, bvar->on_dev,
    alpha_0->on_dev, c_h->on_dev, fin->on_dev, vel_flux_surf->on_dev
  );
}

struct gkyl_dg_pkpm_vel_flux_surf *
gkyl_dg_pkpm_vel_flux_surf_cu_dev_inew(const struct gkyl_dg_pkpm_vel_flux_surf_inp *inp)
{
  struct gkyl_dg_pkpm_vel_flux_surf *up =
    (struct gkyl_dg_pkpm_vel_flux_surf *)gkyl_malloc(sizeof(*up));
  gkyl_dg_pkpm_vel_flux_surf_setup(up, inp);
  // The device copy holds the device pointers of the velocity map; the host copy the object.
  up->vel_map = pkpm_vel_map_dev(inp->vel_range, inp->vel_map);

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  up->vel_nodes = 0;
  up->vel_flux = 0;
  pkpm_block_launch_set_shared(
    (const void *)vel_flux_surf_cu_kernels[up->cdim - 1], vel_flux_surf_nv_bytes(up->cdim)
  );

  struct gkyl_dg_pkpm_vel_flux_surf *up_cu =
    (struct gkyl_dg_pkpm_vel_flux_surf *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, up, sizeof(*up), GKYL_CU_MEMCPY_H2D);

  up->on_dev = up_cu;
  up->vel_map = pkpm_vel_map_host(inp->vel_range, inp->vel_map);
  return up;
}

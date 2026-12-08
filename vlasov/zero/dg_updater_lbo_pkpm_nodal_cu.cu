/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_dg_updater_lbo_pkpm_nodal.h>
#include <gkyl_dg_updater_lbo_pkpm_nodal_priv.h>
#include <gkyl_util.h>
}

// Threads of a block per node of a configuration cell: a tile of 128 / (number of nodes)
// velocity cells (at most the number of velocity cells), so that a block has about 128 threads
// and its shared memory stays near 28 KB in 1x, 2x and 3x.
static int
lbo_pkpm_nodal_tile(int num_nodes, int num_vel)
{
  int tile = 128 / num_nodes;
  return num_vel < tile ? num_vel : tile;
}

// Bytes of the shared memory of a block: the nodal forms of a tile of velocity cells and of its
// two neighbors, and the rates of the nodes of the tile.
static size_t
lbo_pkpm_nodal_shared_bytes(int num_nodes, int stride, int tile)
{
  return ((tile + 2) * PKPM_DIST_NUM_BLOCKS * stride + tile * num_nodes) * sizeof(double);
}

// One block per configuration cell, its threads over the velocity cells of its column, a tile of
// them at a time, one thread per (node, velocity cell) of the tile. The threads convert the
// expansions of the tile and of its two velocity neighbors, one block of one cell each, into
// their nodal forms in shared memory (node-major: [cell][node][block][mode]), so that each cell is
// converted once; each thread applies the terms of its node of its cell (the volume term, then
// the surface term, or the zero-flux boundary term at an end of the velocity range, as
// gkyl_hyper_dg) to them; the increments replace the nodal forms of the tile, and the threads
// convert them back onto rhs and add the rate of each cell, the largest of its nodes, to cflrate.
__global__ static void
gkyl_dg_updater_lbo_pkpm_nodal_advance_cu_kernel(
  const struct gkyl_dg_eqn *eqn, struct gkyl_rect_grid grid, struct gkyl_range conf_range,
  struct gkyl_range update_range, int tile, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT cflrate, struct gkyl_array *GKYL_RESTRICT rhs
)
{
  extern __shared__ double lbo_pkpm_nodal_sh[];
  const struct dg_lbo_pkpm_nodal *lbo = container_of(eqn, struct dg_lbo_pkpm_nodal, eqn);
  int cdim = lbo->cdim, num_nodes = lbo->num_nodes, num_vel_basis = lbo->num_vel_basis;
  int stride = lbo->stride;
  int node_size = PKPM_DIST_NUM_BLOCKS * num_vel_basis; // values of a node of a cell
  int cell_size = num_nodes * node_size; // values of a cell
  double *nodal = lbo_pkpm_nodal_sh; // tile + 2 cells, the lower neighbor first
  double *rate_sh = &lbo_pkpm_nodal_sh[(tile + 2) * cell_size]; // [tile cell][node]
  int vlo = update_range.lower[cdim], vup = update_range.upper[cdim];
  int q = threadIdx.x % num_nodes, t = threadIdx.x / num_nodes; // node and tile cell of the thread

  int idx[GKYL_MAX_DIM];
  double xc[GKYL_MAX_DIM];
  double tmp[PKPM_MAX_PHASE_BASIS]; // one block of one cell (block layout)
  double rhs_q[PKPM_DIST_NUM_BLOCKS * PKPM_NUM_VEL_MODES]; // increment of the node of the thread
  for (unsigned long lc = blockIdx.x; lc < conf_range.volume; lc += gridDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, lc, idx);
    long cidx = gkyl_range_idx(&lbo->conf_range, idx);
    const double *nu_p = (const double *)gkyl_array_cfetch(lbo->nu, cidx);
    const double *prim_moms_p = (const double *)gkyl_array_cfetch(lbo->prim_moms, cidx);

    for (int v0 = vlo; v0 <= vup; v0 += tile) {
      int num_tile = min(tile, vup - v0 + 1); // cells v0, ..., v0 + num_tile - 1
      // the nodal forms of the cells v0 - 1, ..., v0 + num_tile (slots 0, ..., num_tile + 1)
      for (int i = threadIdx.x; i < (num_tile + 2) * PKPM_DIST_NUM_BLOCKS; i += blockDim.x) {
        int s = i / PKPM_DIST_NUM_BLOCKS, b = i % PKPM_DIST_NUM_BLOCKS, v = v0 - 1 + s;
        if (v >= vlo && v <= vup) {
          idx[cdim] = v;
          const double *f =
            (const double *)gkyl_array_cfetch(fin, gkyl_range_idx(&update_range, idx));
          lbo->phase_to_nodal(&f[b * stride], tmp);
          double *dst = &nodal[s * cell_size + b * num_vel_basis];
          for (int n = 0; n < num_nodes; ++n) {
            for (int k = 0; k < num_vel_basis; ++k) {
              dst[n * node_size + k] = tmp[n * num_vel_basis + k];
            }
          }
        }
      }
      __syncthreads();

      // the terms at the node q of the cell v (slot s)
      int v = v0 + t, s = t + 1;
      bool active = t < num_tile;
      double rate = 0.0;
      if (active) {
        for (int k = 0; k < node_size; ++k) {
          rhs_q[k] = 0.0;
        }
        idx[cdim] = v;
        gkyl_rect_grid_cell_center(&grid, idx, xc);
        const double *w = &xc[cdim], *dxv = &grid.dx[cdim];
        const double *fc = &nodal[s * cell_size + q * node_size];
        rate =
          lbo_pkpm_nodal_vol_node(lbo, q, nu_p, prim_moms_p, w, dxv, v, num_vel_basis, fc, rhs_q);
        if (v == vlo || v == vup) {
          int edge = (v == vlo) ? -1 : 1;
          // the interior neighbor of the edge cell
          const double *fe = &nodal[(s - edge) * cell_size + q * node_size];
          lbo_pkpm_nodal_boundary_surf_node(
            lbo, q, nu_p, prim_moms_p, w, dxv, v - edge, v, edge, num_vel_basis, fe, fc, rhs_q
          );
        } else {
          const double *fl = &nodal[(s - 1) * cell_size + q * node_size];
          const double *fr = &nodal[(s + 1) * cell_size + q * node_size];
          lbo_pkpm_nodal_surf_node(
            lbo, q, nu_p, prim_moms_p, w, dxv, v - 1, v, v + 1, num_vel_basis, fl, fc, fr, rhs_q
          );
        }
      }
      // every thread is done with the nodal forms before the increments replace them
      __syncthreads();
      if (active) {
        double *dst = &nodal[s * cell_size + q * node_size];
        for (int k = 0; k < node_size; ++k) {
          dst[k] = rhs_q[k];
        }
        rate_sh[t * num_nodes + q] = rate;
      }
      __syncthreads();

      // the increments of the tile onto rhs, one block of one cell per thread, and the rates
      for (int i = threadIdx.x; i < num_tile * PKPM_DIST_NUM_BLOCKS; i += blockDim.x) {
        int tc = i / PKPM_DIST_NUM_BLOCKS, b = i % PKPM_DIST_NUM_BLOCKS;
        const double *src = &nodal[(tc + 1) * cell_size + b * num_vel_basis];
        for (int n = 0; n < num_nodes; ++n) {
          for (int k = 0; k < num_vel_basis; ++k) {
            tmp[n * num_vel_basis + k] = src[n * node_size + k];
          }
        }
        idx[cdim] = v0 + tc;
        long pidx = gkyl_range_idx(&update_range, idx);
        lbo->phase_to_modal(tmp, &((double *)gkyl_array_fetch(rhs, pidx))[b * stride]);
        if (b == 0) {
          double rate_max = 0.0;
          for (int n = 0; n < num_nodes; ++n) {
            rate_max = fmax(rate_max, rate_sh[tc * num_nodes + n]);
          }
          double *cflrate_d = (double *)gkyl_array_fetch(cflrate, pidx);
          cflrate_d[0] += rate_max; // frequencies are additive
        }
      }
      // the next tile overwrites the shared memory
      __syncthreads();
    }
  }
}

void
gkyl_dg_updater_lbo_pkpm_nodal_advance_cu(
  struct gkyl_dg_updater_lbo_pkpm_nodal *up, const struct gkyl_range *update_rng,
  const struct gkyl_array *GKYL_RESTRICT fin, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
)
{
  const struct dg_lbo_pkpm_nodal *lbo = container_of(up->eqn, struct dg_lbo_pkpm_nodal, eqn);
  int cdim = lbo->cdim;
  struct gkyl_range conf_rng; // the configuration cells of the update range
  gkyl_range_init(&conf_rng, cdim, update_rng->lower, update_rng->upper);
  int num_vel = update_rng->upper[cdim] - update_rng->lower[cdim] + 1;
  int tile = lbo_pkpm_nodal_tile(lbo->num_nodes, num_vel);
  gkyl_dg_updater_lbo_pkpm_nodal_advance_cu_kernel<<<
    conf_rng.volume, tile * lbo->num_nodes,
    lbo_pkpm_nodal_shared_bytes(lbo->num_nodes, lbo->stride, tile)>>>(
    up->eqn->on_dev, up->grid, conf_rng, *update_rng, tile, fin->on_dev, cflrate->on_dev,
    rhs->on_dev
  );
}

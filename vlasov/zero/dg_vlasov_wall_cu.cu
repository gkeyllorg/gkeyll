/* -*- c++ -*- */

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_dg_vlasov_wall.h>
#include <gkyl_dg_vlasov_wall_priv.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

// The flux that leaves through a wall, in every boundary cell of the wall.
__global__ static void
gkyl_dg_vlasov_wall_out_modes_cu_kernel(
  const struct gkyl_dg_vlasov_wall *up, int dir, int e, struct gkyl_range skin,
  const struct gkyl_array *GKYL_RESTRICT fin
)
{
  const struct dg_vlasov_wall_edge *edge = &up->edges[dir][e];
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < skin.volume;
       linc1 += blockDim.x * gridDim.x) {
    // The skin is a sub-range: linc1 = 0 is its first cell, loc the index of the cell in the
    // arrays of the species.
    gkyl_sub_range_inv_idx(&skin, linc1, idx);
    long loc = gkyl_range_idx(&skin, idx);
    long cell = dg_vlasov_wall_cell(up->pdim, edge->stride, skin.lower, idx);
    dg_vlasov_wall_out_modes(
      up, edge, idx, (const double *)gkyl_array_cfetch(fin, loc),
      (double *)gkyl_array_fetch(edge->out_modes, cell)
    );
  }
}

// The flux that returns from a wall, into every boundary cell of the wall.
__global__ static void
gkyl_dg_vlasov_wall_push_cu_kernel(
  const struct gkyl_dg_vlasov_wall *up, int dir, int e, struct gkyl_range skin,
  struct gkyl_array *GKYL_RESTRICT rhs
)
{
  const struct dg_vlasov_wall_edge *edge = &up->edges[dir][e];
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < skin.volume;
       linc1 += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&skin, linc1, idx);
    long loc = gkyl_range_idx(&skin, idx);
    dg_vlasov_wall_push_cell(up, edge, idx, (double *)gkyl_array_fetch(rhs, loc));
  }
}

void
gkyl_dg_vlasov_wall_advance_cu(
  struct gkyl_dg_vlasov_wall *up, const struct gkyl_array *fin, struct gkyl_array *rhs
)
{
  for (int d = 0; d < up->cdim; ++d) {
    for (int e = 0; e < 2; ++e) {
      struct dg_vlasov_wall_edge *edge = &up->edges[d][e];
      if (!edge->is_active) {
        continue;
      }
      int nblocks = edge->skin.nblocks, nthreads = edge->skin.nthreads;
      // The second kernel reads what the first wrote in every boundary cell of the wall; the
      // launches run in order.
      gkyl_dg_vlasov_wall_out_modes_cu_kernel<<<nblocks, nthreads>>>(
        up->on_dev, d, e, edge->skin, fin->on_dev
      );
      gkyl_dg_vlasov_wall_push_cu_kernel<<<nblocks, nthreads>>>(
        up->on_dev, d, e, edge->skin, rhs->on_dev
      );
    }
  }
}

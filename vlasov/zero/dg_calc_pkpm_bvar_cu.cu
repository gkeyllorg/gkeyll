/* -*- c++ -*- */

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_calc_pkpm_bvar.h>
#include <gkyl_dg_calc_pkpm_bvar_priv.h>
#include <gkyl_util.h>
}

__global__ void
gkyl_dg_calc_pkpm_bvar_advance_cu_kernel(
  struct gkyl_dg_calc_pkpm_bvar *up, struct gkyl_range conf_range, const struct gkyl_array *em,
  struct gkyl_array *bvar, int *num_null_b
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);

    int null_b = up->pkpm_bvar(
      (const double *)gkyl_array_cfetch(em, loc), (double *)gkyl_array_fetch(bvar, loc)
    );
    if (null_b > 0) {
      atomicAdd(num_null_b, null_b);
    }
  }
}

// Host-side wrapper for the magnetic field unit vector calculation
void
gkyl_dg_calc_pkpm_bvar_advance_cu(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, struct gkyl_array *bvar
)
{
  gkyl_cu_memset(up->num_null_b_dev, 0, sizeof(int));
  gkyl_dg_calc_pkpm_bvar_advance_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, em->on_dev, bvar->on_dev, up->num_null_b_dev
  );
  gkyl_cu_memcpy(&up->num_null_b, up->num_null_b_dev, sizeof(int), GKYL_CU_MEMCPY_D2H);
}

__global__ void
gkyl_dg_calc_pkpm_bvar_dtB_over_magB_cu_kernel(
  struct gkyl_dg_calc_pkpm_bvar *up, struct gkyl_range conf_range, const struct gkyl_array *em,
  const struct gkyl_array *dt_em, struct gkyl_array *out, int *num_null
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    int null = up->pkpm_dtB_over_magB(
      (const double *)gkyl_array_cfetch(em, loc), (const double *)gkyl_array_cfetch(dt_em, loc),
      (double *)gkyl_array_fetch(out, loc)
    );
    if (null > 0) {
      atomicAdd(num_null, null);
    }
  }
}

// Host-side wrapper for d_t B/|B| (reuses the null-node counter of b)
int
gkyl_dg_calc_pkpm_bvar_dtB_over_magB_cu(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, const struct gkyl_array *dt_em, struct gkyl_array *dtB_over_magB
)
{
  gkyl_cu_memset(up->num_null_b_dev, 0, sizeof(int));
  gkyl_dg_calc_pkpm_bvar_dtB_over_magB_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, em->on_dev, dt_em->on_dev, dtB_over_magB->on_dev, up->num_null_b_dev
  );
  int num_null = 0;
  gkyl_cu_memcpy(&num_null, up->num_null_b_dev, sizeof(int), GKYL_CU_MEMCPY_D2H);
  return num_null;
}

// One thread per interior cell: the weak gradient of b along every direction of the grid, then
// along the Cartesian directions with the dual vectors of the grid.
__global__ void
gkyl_dg_calc_pkpm_bvar_grad_cu_kernel(
  struct gkyl_dg_calc_pkpm_bvar *up, struct gkyl_range conf_range, const struct gkyl_array *bvar,
  const struct gkyl_array *bvar_edge, struct gkyl_array *grad_b
)
{
  int cdim = up->cdim;
  int idx[GKYL_MAX_DIM], idx_side[2][GKYL_MAX_DIM];
  // Gradients along the directions of the grid: [direction][component][mode].
  double grad_grid[3 * 3 * PKPM_MAX_CONF_BASIS];
  // The side beyond an edge with an exterior field direction, [lower, upper].
  double b_ext[2][3 * PKPM_MAX_CONF_BASIS];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    const double *b_c = (const double *)gkyl_array_cfetch(bvar, loc);
    for (int d = 0; d < cdim; ++d) {
      const double *b_side[2];
      for (int s = 0; s < 2; ++s) {
        gkyl_copy_int_arr(cdim, idx, idx_side[s]);
        idx_side[s][d] = idx_side[s][d] + 2 * s - 1;
        long loc_side = gkyl_range_idx(&conf_range, idx_side[s]);
        b_side[s] = (const double *)gkyl_array_cfetch(bvar, loc_side);
        int idx_edge = s == 0 ? conf_range.lower[d] : conf_range.upper[d];
        if (idx[d] == idx_edge && up->edge_type[d + s * cdim] != GKYL_DG_PKPM_BVAR_EDGE_NONE) {
          dg_pkpm_map_grad_ext_cell(
            up->num_nodes, up->faces.cell_mode[d],
            (const double *)gkyl_array_cfetch(bvar_edge, loc_side), b_ext[s]
          );
          b_side[s] = b_ext[s];
        }
      }
      up->pkpm_grad[d](up->dx, 1.0, 1.0, b_side[0], b_c, b_side[1], grad_grid);
    }
    dg_pkpm_map_grad_cell(
      cdim, up->num_nodes, up->conf_to_nodal, up->conf_to_modal,
      (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      grad_grid, (double *)gkyl_array_fetch(grad_b, loc)
    );
  }
}

void
gkyl_dg_calc_pkpm_bvar_grad_cu(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *bvar, const struct gkyl_array *bvar_edge, struct gkyl_array *grad_b
)
{
  gkyl_dg_calc_pkpm_bvar_grad_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, bvar->on_dev, bvar_edge ? bvar_edge->on_dev : 0, grad_b->on_dev
  );
}

__global__ void
gkyl_dg_calc_pkpm_bvar_edge_cu_kernel(
  const struct gkyl_dg_calc_pkpm_bvar *up, struct gkyl_range conf_range,
  const struct gkyl_array *em, const struct gkyl_array *tot_em, const struct gkyl_array *bvar,
  struct gkyl_array *bvar_edge
)
{
  int cdim = up->cdim;
  int idx[GKYL_MAX_DIM], idx_ghost[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    for (int d = 0; d < cdim; ++d) {
      for (int edge = -1; edge <= 1; edge += 2) {
        int e = edge < 0 ? d : d + cdim;
        int idx_edge = edge < 0 ? conf_range.lower[d] : conf_range.upper[d];
        if (idx[d] != idx_edge || up->edge_type[e] == GKYL_DG_PKPM_BVAR_EDGE_NONE) {
          continue;
        }
        gkyl_copy_int_arr(cdim, idx, idx_ghost);
        idx_ghost[d] = idx_ghost[d] + edge;
        long loc_ghost = gkyl_range_idx(&conf_range, idx_ghost);
        // The face is the lower face of the upper one of the two cells.
        long loc_face = edge < 0 ? loc : loc_ghost;
        dg_calc_pkpm_bvar_edge_face(
          up, d, edge, (const double *)gkyl_array_cfetch(em, loc),
          (const double *)gkyl_array_cfetch(tot_em, loc),
          (const double *)gkyl_array_cfetch(bvar, loc),
          (const double *)gkyl_array_cfetch(bvar, loc_ghost),
          gkyl_dg_node_geom_face_frames(
            up->face_frames, up->frame_stride, up->faces.num_nodes, d, loc_face
          ),
          (double *)gkyl_array_fetch(bvar_edge, loc_ghost)
        );
      }
    }
  }
}

void
gkyl_dg_calc_pkpm_bvar_edge_cu(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, const struct gkyl_array *tot_em, const struct gkyl_array *bvar,
  struct gkyl_array *bvar_edge
)
{
  gkyl_dg_calc_pkpm_bvar_edge_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, em->on_dev, tot_em->on_dev, bvar->on_dev, bvar_edge->on_dev
  );
}

// CUDA kernel to set device function pointers
__global__ static void
dg_calc_pkpm_bvar_set_cu_dev_ptrs(
  struct gkyl_dg_calc_pkpm_bvar *up, enum gkyl_basis_type b_type, int cdim, int poly_order
)
{
  up->pkpm_bvar = choose_pkpm_bvar_kern(b_type, cdim, poly_order);
  up->pkpm_dtB_over_magB = choose_pkpm_dtB_over_magB_kern(b_type, cdim, poly_order);
  for (int d = 0; d < cdim; ++d) {
    up->pkpm_grad[d] = choose_pkpm_in_cell_grad_kern(b_type, cdim, poly_order, d);
  }
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[cdim - 1];
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[cdim - 1];
  up->faces.to_modal = dg_pkpm_map_grad_choose_face_to_modal(cdim);
}

gkyl_dg_calc_pkpm_bvar *
gkyl_dg_calc_pkpm_bvar_cu_dev_inew(const struct gkyl_dg_calc_pkpm_bvar_inp *inp)
{
  struct gkyl_dg_calc_pkpm_bvar *up =
    (struct gkyl_dg_calc_pkpm_bvar *)gkyl_malloc(sizeof(gkyl_dg_calc_pkpm_bvar));

  up->cdim = inp->conf_basis->ndim;
  for (int d = 0; d < inp->conf_basis->ndim; ++d) {
    up->dx[d] = inp->conf_grid->dx[d];
  }
  up->num_null_b = 0;
  up->num_null_b_dev = (int *)gkyl_cu_malloc(sizeof(int));
  // The device copy takes the device array of the terms of the map and no node geometry.
  dg_calc_pkpm_bvar_set_geom(up, inp);
  dg_calc_pkpm_bvar_set_edges(up, inp);
  const struct gkyl_dg_node_geom *node_geom = up->node_geom;
  up->node_geom = 0;
  up->vol_map = inp->node_geom->vol_map->on_dev;
  up->face_frames = inp->node_geom->face->on_dev;

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  struct gkyl_dg_calc_pkpm_bvar *up_cu =
    (struct gkyl_dg_calc_pkpm_bvar *)gkyl_cu_malloc(sizeof(gkyl_dg_calc_pkpm_bvar));
  gkyl_cu_memcpy(up_cu, up, sizeof(gkyl_dg_calc_pkpm_bvar), GKYL_CU_MEMCPY_H2D);

  dg_calc_pkpm_bvar_set_cu_dev_ptrs<<<1, 1>>>(
    up_cu, inp->conf_basis->b_type, inp->conf_basis->ndim, inp->conf_basis->poly_order
  );

  // set parent on_dev pointer
  up->on_dev = up_cu;
  up->node_geom = node_geom;
  up->vol_map = inp->node_geom->vol_map;
  up->face_frames = inp->node_geom->face;

  return up;
}

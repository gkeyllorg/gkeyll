/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_conf_flux_surf_priv.h>
#include <gkyl_util.h>
}

#include <cassert>

__global__ static void
gkyl_dg_conf_flux_surf_advance_cu_kernel(
  const struct gkyl_dg_conf_flux_surf *up, const struct gkyl_range conf_range,
  const struct gkyl_array *q, struct gkyl_array *rate_surf, struct gkyl_array *conf_flux_surf
)
{
  const struct gkyl_dg_eqn *eqn = up->equation;
  int cdim = up->cdim;
  int num_face_flux = eqn->num_face_flux;
  long offset_up[GKYL_MAX_DIM]; // Offset of the upper neighbor in each direction.
  for (int dir = 0; dir < cdim; ++dir) {
    int unit[GKYL_MAX_DIM] = {0};
    unit[dir] = 1;
    offset_up[dir] = gkyl_range_offset(&conf_range, unit);
  }
  int idx[GKYL_MAX_DIM], idx_l[GKYL_MAX_DIM], idx_r[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    long loc = gkyl_range_idx(&conf_range, idx);
    const double *q_c = (const double *)gkyl_array_cfetch(q, loc);
    double *rate_c = (double *)gkyl_array_fetch(rate_surf, loc);
    double *flux_c = (double *)gkyl_array_fetch(conf_flux_surf, loc);
    bool is_live_c = gkyl_dg_array_mask_eval_idx_ker(up->mask, idx);

    for (int dir = 0; dir < cdim; ++dir) {
      // Each cell owns the flux and the CFL rate of its lower face in each direction: the
      // interface flux with the cell one index lower (a ghost cell on the lower edge), or the flux
      // of the flux boundary condition of the lower edge.
      long loc_l = loc - offset_up[dir];
      if (eqn->boundary_face_flux_term[dir] && idx[dir] == conf_range.lower[dir]) {
        rate_c[dir] = dg_conf_flux_surf_edge_face(
          up, dir, -1, idx, loc, loc_l, is_live_c, q_c, &flux_c[dir * num_face_flux]
        );
      } else {
        for (int d = 0; d < cdim; ++d) {
          idx_l[d] = idx[d];
        }
        idx_l[dir] = idx_l[dir] - 1;
        bool is_live_l = gkyl_dg_array_mask_eval_idx_ker(up->mask, idx_l);
        const double *q_l = (const double *)gkyl_array_cfetch(q, loc_l);
        rate_c[dir] = dg_conf_flux_surf_face(
          up, dir, idx, loc_l, loc, is_live_l, is_live_c, q_l, q_c, &flux_c[dir * num_face_flux]
        );
      }

      // The flux and the rate of the upper face of the last cell of a direction are owned by the
      // ghost cell beyond it.
      if (idx[dir] == conf_range.upper[dir]) {
        for (int d = 0; d < cdim; ++d) {
          idx_r[d] = idx[d];
        }
        idx_r[dir] = idx_r[dir] + 1;
        long loc_r = loc + offset_up[dir];
        double *rate_r = (double *)gkyl_array_fetch(rate_surf, loc_r);
        double *flux_r = (double *)gkyl_array_fetch(conf_flux_surf, loc_r);
        if (eqn->boundary_face_flux_term[dir + cdim]) {
          rate_r[dir] = dg_conf_flux_surf_edge_face(
            up, dir, 1, idx_r, loc, loc_r, is_live_c, q_c, &flux_r[dir * num_face_flux]
          );
        } else {
          bool is_live_r = gkyl_dg_array_mask_eval_idx_ker(up->mask, idx_r);
          const double *q_r = (const double *)gkyl_array_cfetch(q, loc_r);
          rate_r[dir] = dg_conf_flux_surf_face(
            up, dir, idx_r, loc, loc_r, is_live_c, is_live_r, q_c, q_r,
            &flux_r[dir * num_face_flux]
          );
        }
      }
    }
  }
}

// A live cell takes, in each direction, the larger of the rates of its two faces (its own lower
// face and that of its upper neighbor); the rates of the directions add. One thread per cell.
__global__ static void
gkyl_dg_conf_flux_surf_rate_cu_kernel(
  int cdim, struct gkyl_dg_array_mask *mask, const struct gkyl_range conf_range,
  const struct gkyl_array *rate_surf, struct gkyl_array *cflrate
)
{
  long offset_up[GKYL_MAX_DIM]; // Offset of the upper neighbor in each direction.
  for (int dir = 0; dir < cdim; ++dir) {
    int unit[GKYL_MAX_DIM] = {0};
    unit[dir] = 1;
    offset_up[dir] = gkyl_range_offset(&conf_range, unit);
  }
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    if (!gkyl_dg_array_mask_eval_idx_ker(mask, idx)) {
      continue;
    }
    long loc = gkyl_range_idx(&conf_range, idx);
    const double *rate_lo = (const double *)gkyl_array_cfetch(rate_surf, loc);
    double *cflrate_c = (double *)gkyl_array_fetch(cflrate, loc);
    for (int dir = 0; dir < cdim; ++dir) {
      const double *rate_up = (const double *)gkyl_array_cfetch(rate_surf, loc + offset_up[dir]);
      cflrate_c[0] += fmax(rate_lo[dir], rate_up[dir]);
    }
  }
}

// Host-side wrapper for computing the numerical fluxes and the CFL rates on device
void
gkyl_dg_conf_flux_surf_advance_cu(
  struct gkyl_dg_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *q, struct gkyl_array *rate_surf, struct gkyl_array *cflrate,
  struct gkyl_array *conf_flux_surf
)
{
  int nblocks = conf_range->nblocks, nthreads = conf_range->nthreads;
  gkyl_dg_conf_flux_surf_advance_cu_kernel<<<nblocks, nthreads>>>(
    up->on_dev, *conf_range, q->on_dev, rate_surf->on_dev, conf_flux_surf->on_dev
  );
  gkyl_dg_conf_flux_surf_rate_cu_kernel<<<nblocks, nthreads>>>(
    up->cdim, up->mask->on_dev, *conf_range, rate_surf->on_dev, cflrate->on_dev
  );
}

gkyl_dg_conf_flux_surf *
gkyl_dg_conf_flux_surf_cu_dev_inew(const struct gkyl_dg_conf_flux_surf_inp *inp)
{
  const struct gkyl_rect_grid *conf_grid = inp->conf_grid;
  const struct gkyl_dg_eqn *equation = inp->equation;
  struct gkyl_dg_conf_flux_surf *up = (struct gkyl_dg_conf_flux_surf *)gkyl_malloc(sizeof(*up));

  up->cdim = conf_grid->ndim;
  for (int d = 0; d < up->cdim; ++d) {
    up->dx[d] = conf_grid->dx[d];
  }

  // acquire pointer to equation object
  struct gkyl_dg_eqn *eqn = gkyl_dg_eqn_acquire(equation);
  up->equation = eqn->on_dev; // this is so the memcpy below has eqn on_dev
  struct gkyl_dg_array_mask *mask = gkyl_dg_array_mask_acquire(inp->mask);
  up->mask = mask->on_dev; // likewise for the mask

  up->use_gpu = true;
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // copy the host struct to device struct
  struct gkyl_dg_conf_flux_surf *up_cu =
    (struct gkyl_dg_conf_flux_surf *)gkyl_cu_malloc(sizeof(*up));
  gkyl_cu_memcpy(up_cu, up, sizeof(*up), GKYL_CU_MEMCPY_H2D);

  // set parent on_dev pointer
  up->on_dev = up_cu;

  up->equation = eqn; // updater should store host pointer
  up->mask = mask;

  return up;
}

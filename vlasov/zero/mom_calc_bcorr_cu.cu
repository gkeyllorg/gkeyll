/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_mom_calc_bcorr.h>
#include <gkyl_mom_calc_bcorr_priv.h>
#include <gkyl_mom_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
}

#include <gkyl_segmented_reduce_cu_priv.h>

// Largest number of boundary-correction coefficients.
enum { MOM_CALC_BCORR_MAX_NACC = 96 };

// The boundary-correction moment of f on one velocity-space edge, in each conf-space cell
// (segment), summed over the velocity cells on that edge and added to the output.
struct mom_calc_bcorr_op {
  const struct gkyl_mom_calc_bcorr *bcorr; // Device copy of the updater.
  struct gkyl_range conf_rng, vel_rng; // vel_rng: phase-space cells on the edge.
  enum gkyl_vel_edge edge;
  const struct gkyl_array *fin;
  struct gkyl_array *out;

  struct seg_ctx {
    int cidx[GKYL_MAX_CDIM]; // Conf-space index.
    long clin; // Conf-space linear index.
  };

  __device__ seg_ctx segment(long seg) const
  {
    seg_ctx ctx;
    gkyl_sub_range_inv_idx(&conf_rng, seg, ctx.cidx);
    ctx.clin = gkyl_range_idx(&conf_rng, ctx.cidx);
    return ctx;
  }

  __device__ void accumulate(const seg_ctx &ctx, long vel, double *acc) const
  {
    int pidx[GKYL_MAX_DIM];
    double xc[GKYL_MAX_DIM];
    seg_reduce_phase_idx(&vel_rng, conf_rng.ndim, ctx.cidx, vel, pidx);
    gkyl_rect_grid_cell_center(&bcorr->grid, pidx, xc);
    const double *fptr = (const double *)gkyl_array_cfetch(fin, gkyl_range_idx(&vel_rng, pidx));
    bcorr->momt->kernel(bcorr->momt, xc, bcorr->grid.dx, pidx, fptr, acc, edge);
  }

  __device__ void write(const seg_ctx &ctx, int comp, double value) const
  {
    ((double *)gkyl_array_fetch(out, ctx.clin))[comp] += value;
  }
};

void
gkyl_mom_calc_bcorr_advance_cu(
  const struct gkyl_mom_calc_bcorr *bcorr, const struct gkyl_range *phase_rng,
  const struct gkyl_range *conf_rng, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT out
)
{
  int cdim = conf_rng->ndim;
  int vlower_idx[GKYL_MAX_DIM], vupper_idx[GKYL_MAX_DIM] = {0};
  for (int dim = 0; dim < phase_rng->ndim; ++dim) {
    vlower_idx[dim] = phase_rng->lower[dim];
    vupper_idx[dim] = phase_rng->upper[dim];
  }

  gkyl_array_clear_range(out, 0.0, conf_rng);

  // Add the upper then the lower edge of each velocity dimension, in a fixed order.
  struct mom_calc_bcorr_op op = {bcorr->on_dev, *conf_rng,   *conf_rng,
                                 GKYL_VX_LOWER, fin->on_dev, out->on_dev};
  for (int d = 0; d < phase_rng->ndim - cdim; ++d) {
    for (int upper = 1; upper >= 0; --upper) {
      int edge_idx = upper ? phase_rng->upper[cdim + d] : phase_rng->lower[cdim + d];
      vlower_idx[cdim + d] = vupper_idx[cdim + d] = edge_idx;
      gkyl_sub_range_init(&op.vel_rng, phase_rng, vlower_idx, vupper_idx);
      op.edge = gkyl_vel_edge(upper ? d + GKYL_MAX_CDIM : d);
      seg_reduce_sum<MOM_CALC_BCORR_MAX_NACC>(
        bcorr->red, op, conf_rng->volume, seg_reduce_num_vel(&op.vel_rng, cdim), out->ncomp
      );
    }
    // Reset the indices of this velocity dimension.
    vlower_idx[cdim + d] = phase_rng->lower[cdim + d];
    vupper_idx[cdim + d] = phase_rng->upper[cdim + d];
  }
}

gkyl_mom_calc_bcorr *
gkyl_mom_calc_bcorr_cu_dev_new(const struct gkyl_rect_grid *grid, const struct gkyl_mom_type *momt)
{
  gkyl_mom_calc_bcorr *up = (gkyl_mom_calc_bcorr *)gkyl_malloc(sizeof(gkyl_mom_calc_bcorr));
  up->grid = *grid;

  struct gkyl_mom_type *mt = gkyl_mom_type_acquire(momt);
  up->momt = mt->on_dev;

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);
  int max_nacc = momt->num_mom * momt->num_config;
  assert(max_nacc <= MOM_CALC_BCORR_MAX_NACC);
  up->red = gkyl_segmented_reduce_new(max_nacc);

  gkyl_mom_calc_bcorr *up_cu = (gkyl_mom_calc_bcorr *)gkyl_cu_malloc(sizeof(gkyl_mom_calc_bcorr));
  gkyl_cu_memcpy(up_cu, up, sizeof(gkyl_mom_calc_bcorr), GKYL_CU_MEMCPY_H2D);

  up->momt = mt;
  up->on_dev = up_cu;

  return up;
}

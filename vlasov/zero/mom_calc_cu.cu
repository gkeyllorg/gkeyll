/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_calc_priv.h>
#include <gkyl_mom_type.h>
#include <gkyl_util.h>
}

#include <gkyl_segmented_reduce_cu_priv.h>

// Largest number of moment coefficients (3 x the conf-space basis of 3x p=3 serendipity).
enum { MOM_CALC_MAX_NACC = 96 };

// A moment of f in each conf-space cell (segment), summed over its velocity-space cells.
struct mom_calc_op {
  const struct gkyl_mom_calc *mcalc; // Device copy of the updater.
  struct gkyl_range phase_range, conf_range;
  const struct gkyl_array *fin;
  struct gkyl_array *mout;

  struct seg_ctx {
    int cidx[GKYL_MAX_CDIM]; // Conf-space index.
    long clin; // Conf-space linear index.
  };

  __device__ seg_ctx segment(long seg) const
  {
    seg_ctx ctx;
    gkyl_sub_range_inv_idx(&conf_range, seg, ctx.cidx);
    ctx.clin = gkyl_range_idx(&conf_range, ctx.cidx);
    return ctx;
  }

  __device__ void accumulate(const seg_ctx &ctx, long vel, double *acc) const
  {
    int pidx[GKYL_MAX_DIM];
    double xc[GKYL_MAX_DIM];
    seg_reduce_phase_idx(&phase_range, conf_range.ndim, ctx.cidx, vel, pidx);
    gkyl_rect_grid_cell_center(&mcalc->grid, pidx, xc);
    const double *fptr = (const double *)gkyl_array_cfetch(fin, gkyl_range_idx(&phase_range, pidx));
    mcalc->momt->kernel(mcalc->momt, xc, mcalc->grid.dx, pidx, fptr, acc, GKYL_VEL_EDGE_NONE);
  }

  __device__ void write(const seg_ctx &ctx, int comp, double value) const
  {
    ((double *)gkyl_array_fetch(mout, ctx.clin))[comp] = value;
  }
};

void
gkyl_mom_calc_advance_cu(
  const gkyl_mom_calc *mcalc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT mout
)
{
  struct mom_calc_op op = {mcalc->on_dev, *phase_range, *conf_range, fin->on_dev, mout->on_dev};
  seg_reduce_sum<MOM_CALC_MAX_NACC>(
    mcalc->red, op, conf_range->volume, seg_reduce_num_vel(phase_range, conf_range->ndim),
    mout->ncomp
  );
}

gkyl_mom_calc *
gkyl_mom_calc_cu_dev_new(const struct gkyl_rect_grid *grid, const struct gkyl_mom_type *momt)
{
  gkyl_mom_calc *up = (gkyl_mom_calc *)gkyl_malloc(sizeof(gkyl_mom_calc));
  up->grid = *grid;

  struct gkyl_mom_type *mt = gkyl_mom_type_acquire(momt);
  up->momt = mt->on_dev; // so memcpy below gets dev copy

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);
  int max_nacc = momt->num_mom * momt->num_config;
  assert(max_nacc <= MOM_CALC_MAX_NACC);
  up->red = gkyl_segmented_reduce_new(max_nacc);

  gkyl_mom_calc *up_cu = (gkyl_mom_calc *)gkyl_cu_malloc(sizeof(gkyl_mom_calc));
  gkyl_cu_memcpy(up_cu, up, sizeof(gkyl_mom_calc), GKYL_CU_MEMCPY_H2D);

  up->momt = mt; // host portion of struct should have host copy
  up->on_dev = up_cu; // host pointer
  up->use_gpu = true;

  return up;
}

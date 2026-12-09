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

#ifndef GKYL_DETERMINISTIC_REDUCTIONS_GPU
__global__ static void
gkyl_mom_calc_bcorr_advance_cu_ker(
  const struct gkyl_mom_calc_bcorr *bcorr, const struct gkyl_range conf_rng,
  struct gkyl_range vel_rng, enum gkyl_vel_edge edge, const struct gkyl_array *fin,
  struct gkyl_array *out
)
{
  double xc[GKYL_MAX_DIM];
  int pidx[GKYL_MAX_DIM], cidx[GKYL_MAX_CDIM];

  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < vel_rng.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&vel_rng, tid, pidx);
    gkyl_rect_grid_cell_center(&bcorr->grid, pidx, xc);

    long lincP = gkyl_range_idx(&vel_rng, pidx);
    const double *fptr = (const double *)gkyl_array_cfetch(fin, lincP);
    double momLocal[96]; // hard-coded to max confBasis.num_basis (3x p=3 Ser) for now.
    for (unsigned int k = 0; k < 96; ++k) {
      momLocal[k] = 0.0;
    }

    // reduce local f to local mom
    bcorr->momt->kernel(bcorr->momt, xc, bcorr->grid.dx, pidx, fptr, &momLocal[0], edge);

    // get conf-space linear index.
    for (unsigned int k = 0; k < conf_rng.ndim; k++) {
      cidx[k] = pidx[k];
    }
    long lincC = gkyl_range_idx(&conf_rng, cidx);

    double *mptr = (double *)gkyl_array_fetch(out, lincC);
    for (unsigned int k = 0; k < out->ncomp; ++k) {
      atomicAdd(&mptr[k], momLocal[k]);
    }
  }
}
#endif

#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
#include <gkyl_mom_calc_bcorr_deterministic_priv.h>
#endif

#ifndef GKYL_DETERMINISTIC_REDUCTIONS_GPU
// The generic edge launch: one thread per face cell, each adding its corrections to its
// configuration cell with atomicAdd.
static void
mom_calc_bcorr_edge_advance_generic_cu(
  const struct gkyl_mom_calc_bcorr *bcorr, enum gkyl_vel_edge edge,
  const struct gkyl_range *conf_rng, const struct gkyl_range *vel_rng, const struct gkyl_array *fin,
  struct gkyl_array *out
)
{
  gkyl_mom_calc_bcorr_advance_cu_ker<<<
    vel_rng->nblocks, vel_rng->nthreads, 0, gkyl_cu_active_stream()>>>(
    bcorr->on_dev, *conf_rng, *vel_rng, edge, fin->on_dev, out->on_dev
  );
}
#endif

void
gkyl_mom_calc_bcorr_advance_cu(
  const struct gkyl_mom_calc_bcorr *bcorr, const struct gkyl_range *phase_rng,
  const struct gkyl_range *conf_rng, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT out
)
{
  struct gkyl_range vel_rng;
  int vlower_idx[GKYL_MAX_DIM], vupper_idx[GKYL_MAX_DIM] = {0};
  for (int dim = 0; dim < phase_rng->ndim; ++dim) {
    vlower_idx[dim] = phase_rng->lower[dim];
    vupper_idx[dim] = phase_rng->upper[dim];
  }
  enum gkyl_vel_edge edge;

  gkyl_array_clear_range(out, 0.0, conf_rng);

  for (int d = 0; d < phase_rng->ndim - conf_rng->ndim; ++d) {
    edge = gkyl_vel_edge(d + GKYL_MAX_CDIM);
    vlower_idx[conf_rng->ndim + d] = phase_rng->upper[conf_rng->ndim + d];
    vupper_idx[conf_rng->ndim + d] = phase_rng->upper[conf_rng->ndim + d];
    gkyl_sub_range_init(&vel_rng, phase_rng, vlower_idx, vupper_idx);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
    mom_calc_bcorr_advance_edge_cu(bcorr, conf_rng, &vel_rng, edge, fin, out);
#else
    bcorr->edge_advance_cu(bcorr, edge, conf_rng, &vel_rng, fin, out);
#endif

    edge = gkyl_vel_edge(d);
    vlower_idx[conf_rng->ndim + d] = phase_rng->lower[conf_rng->ndim + d];
    vupper_idx[conf_rng->ndim + d] = phase_rng->lower[conf_rng->ndim + d];
    gkyl_sub_range_init(&vel_rng, phase_rng, vlower_idx, vupper_idx);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
    mom_calc_bcorr_advance_edge_cu(bcorr, conf_rng, &vel_rng, edge, fin, out);
#else
    bcorr->edge_advance_cu(bcorr, edge, conf_rng, &vel_rng, fin, out);
#endif

    // Reset indices for loop over each velocity dimension
    vlower_idx[conf_rng->ndim + d] = phase_rng->lower[conf_rng->ndim + d];
    vupper_idx[conf_rng->ndim + d] = phase_rng->upper[conf_rng->ndim + d];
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
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  up->buffer = (gkyl_mom_calc_bcorr_buffer *)gkyl_malloc(sizeof(gkyl_mom_calc_bcorr_buffer));
  *up->buffer = {};
#else
  up->buffer = 0;
#endif

  up->edge_advance_cu = 0; // host callbacks must not be copied to the device

  gkyl_mom_calc_bcorr *up_cu = (gkyl_mom_calc_bcorr *)gkyl_cu_malloc(sizeof(gkyl_mom_calc_bcorr));
  gkyl_cu_memcpy(up_cu, up, sizeof(gkyl_mom_calc_bcorr), GKYL_CU_MEMCPY_H2D);

  up->momt = mt;
  up->on_dev = up_cu;
#ifndef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  up->edge_advance_cu = mom_calc_bcorr_edge_advance_generic_cu;
#endif

  return up;
}

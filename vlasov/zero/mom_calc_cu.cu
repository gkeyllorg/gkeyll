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

#ifndef GKYL_DETERMINISTIC_REDUCTIONS_GPU
__global__ static void
gkyl_mom_calc_advance_cu_ker(
  const gkyl_mom_calc *mcalc, const struct gkyl_range phase_range,
  const struct gkyl_range conf_range, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT mout
)
{
  double xc[GKYL_MAX_DIM];
  int pidx[GKYL_MAX_DIM], cidx[GKYL_MAX_CDIM];

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < phase_range.volume; tid += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, tid, pidx);
    gkyl_rect_grid_cell_center(&mcalc->grid, pidx, xc);

    long lincP = gkyl_range_idx(&phase_range, pidx);
    const double *fptr = (const double *)gkyl_array_cfetch(fin, lincP);
    double momLocal[96]; // hard-coded to 3 * max confBasis.num_basis (3x p=3 Ser) for now.
    for (unsigned int k = 0; k < 96; ++k) {
      momLocal[k] = 0.0;
    }

    // reduce local f to local mom
    mcalc->momt->kernel(
      mcalc->momt, xc, mcalc->grid.dx, pidx, fptr, &momLocal[0], GKYL_VEL_EDGE_NONE
    );

    // get conf-space linear index.
    for (unsigned int k = 0; k < conf_range.ndim; k++) {
      cidx[k] = pidx[k];
    }
    long lincC = gkyl_range_idx(&conf_range, cidx);

    double *mptr = (double *)gkyl_array_fetch(mout, lincC);
    for (unsigned int k = 0; k < mout->ncomp; ++k) {
      atomicAdd(&mptr[k], momLocal[k]);
    }
  }
}
#endif

#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
#include <gkyl_mom_calc_deterministic_priv.h>
#endif

static void
mom_calc_advance_generic_cu(
  const gkyl_mom_calc *mcalc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT mout
)
{
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  long num_vel = 1;
  for (int d = conf_range->ndim; d < phase_range->ndim; ++d) {
    num_vel *= phase_range->upper[d] - phase_range->lower[d] + 1;
  }
  long num_tiles = (num_vel + MOM_CALC_TILE_SIZE - 1) / MOM_CALC_TILE_SIZE;
  unsigned int ncomp = mout->ncomp;
  if (conf_range->volume == 0 || num_vel == 0) {
    return;
  }
  const long max_partial_values = (64L * 1024 * 1024) / sizeof(double);
  long batch_conf = max_partial_values / (num_tiles * ncomp);
  if (batch_conf < 1) {
    batch_conf = 1;
  }
  if (batch_conf > conf_range->volume) {
    batch_conf = conf_range->volume;
  }
  gkyl_mom_calc_buffer *buffer = mcalc->buffer;
  mom_calc_reserve(
    &buffer->partial_dev, &buffer->partial_bytes, batch_conf * num_tiles * ncomp * sizeof(double)
  );
  gkyl_array_clear_range(mout, 0.0, conf_range);
  for (long start = 0; start < conf_range->volume; start += batch_conf) {
    long count = conf_range->volume - start < batch_conf ? conf_range->volume - start : batch_conf;
    long segments = count * ncomp;
    mom_calc_partial_cu_ker<<<count * num_tiles, MOM_CALC_TILE_SIZE, 0, gkyl_cu_active_stream()>>>(
      mcalc->on_dev, *phase_range, *conf_range, fin->on_dev, buffer->partial_dev, start, num_tiles,
      num_vel, ncomp
    );
    mom_calc_finish_cu_ker<<<segments, MOM_CALC_TILE_SIZE, 0, gkyl_cu_active_stream()>>>(
      *conf_range, mout->on_dev, buffer->partial_dev, start, num_tiles, ncomp
    );
  }
#else
  int nblocks = phase_range->nblocks, nthreads = phase_range->nthreads;
  gkyl_array_clear_range(mout, 0.0, conf_range);
  if (phase_range->volume == 0) {
    return;
  }
  gkyl_mom_calc_advance_cu_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    mcalc->on_dev, *phase_range, *conf_range, fin->on_dev, mout->on_dev
  );
#endif
}

void
gkyl_mom_calc_advance_cu(
  const gkyl_mom_calc *mcalc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT mout
)
{
#ifndef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  if (mcalc->advance_cu) {
    mcalc->advance_cu(mcalc, phase_range, conf_range, fin, mout);
    return;
  }
#endif
  mom_calc_advance_generic_cu(mcalc, phase_range, conf_range, fin, mout);
}

bool
gkyl_mom_calc_is_fast_cu(const struct gkyl_mom_calc *calc)
{
  return calc != nullptr && calc->advance_cu != nullptr &&
         calc->advance_cu != mom_calc_advance_generic_cu;
}

gkyl_mom_calc *
gkyl_mom_calc_cu_dev_new(const struct gkyl_rect_grid *grid, const struct gkyl_mom_type *momt)
{
  gkyl_mom_calc *up = (gkyl_mom_calc *)gkyl_calloc(1, sizeof(gkyl_mom_calc));
  up->grid = *grid;

  struct gkyl_mom_type *mt = gkyl_mom_type_acquire(momt);
  up->momt = mt->on_dev; // so memcpy below gets dev copy

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  up->buffer = (gkyl_mom_calc_buffer *)gkyl_malloc(sizeof(gkyl_mom_calc_buffer));
  *up->buffer = {};
#endif
  up->advance_cu = 0; // host callback must not be copied to device

  gkyl_mom_calc *up_cu = (gkyl_mom_calc *)gkyl_cu_malloc(sizeof(gkyl_mom_calc));
  gkyl_cu_memcpy(up_cu, up, sizeof(gkyl_mom_calc), GKYL_CU_MEMCPY_H2D);

  up->momt = mt; // host portion of struct should have host copy
  up->on_dev = up_cu; // host pointer
  up->use_gpu = true;
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  up->advance_cu = mom_calc_advance_generic_cu;
#else
  mom_calc_advance_cu_t fast = gkyl_mom_calc_select_fast_cu(mt);
  up->advance_cu = fast ? fast : mom_calc_advance_generic_cu;
#endif

  return up;
}

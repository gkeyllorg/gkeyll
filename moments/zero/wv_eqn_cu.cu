/* -*- c++ -*- */

extern "C" {
#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
}

/**
 * Compute the diagnostic variables of the cells of a range, weighted by the volume of each cell.
 *
 * @param eqn Equation object on the device.
 * @param vol Volume of a cell in computational space.
 * @param geom Geometry on the device.
 * @param update_rng Range of the cells.
 * @param q Conserved variables.
 * @param diag On output, weighted diagnostics of each cell.
 */
__global__ static void
gkyl_wv_eqn_cons_to_diag_cu_ker(
  const struct gkyl_wv_eqn *eqn, double vol, const struct gkyl_wave_geom *geom,
  struct gkyl_range update_rng, const struct gkyl_array *q, struct gkyl_array *diag
)
{
  int num_diag = eqn->num_diag;
  int idx[GKYL_MAX_DIM];
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < update_rng.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&update_rng, tid, idx);
    long loc = gkyl_range_idx(&update_rng, idx);

    // The geometry along each direction holds the volume factor of the cell.
    double kappa = gkyl_wave_geom_dir_get(geom, 0, idx)->kappa;
    double *diag_d = (double *)gkyl_array_fetch(diag, loc);
    eqn->cons_to_diag(eqn, (const double *)gkyl_array_cfetch(q, loc), diag_d);
    for (int i = 0; i < num_diag; ++i) {
      diag_d[i] *= vol * kappa;
    }
  }
}

void
gkyl_wv_eqn_cons_to_diag_cu(
  const struct gkyl_wv_eqn *eqn, double vol, const struct gkyl_wave_geom *geom,
  const struct gkyl_range *update_rng, const struct gkyl_array *q, struct gkyl_array *diag
)
{
  gkyl_wv_eqn_cons_to_diag_cu_ker<<<update_rng->nblocks, update_rng->nthreads>>>(
    eqn->on_dev, vol, geom->on_dev, *update_rng, q->on_dev, diag->on_dev
  );
}

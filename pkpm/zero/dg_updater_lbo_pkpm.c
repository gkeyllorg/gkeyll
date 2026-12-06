#include <assert.h>
#include <math.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_updater_lbo_pkpm.h>
#include <gkyl_dg_updater_collisions_priv.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_util.h>

struct gkyl_dg_updater_collisions *
gkyl_dg_updater_lbo_pkpm_new(
  const struct gkyl_rect_grid *phase_grid, const struct gkyl_basis *conf_basis,
  const struct gkyl_basis *phase_basis, const struct gkyl_range *conf_range,
  struct gkyl_dg_lbo_pkpm_drag_auxfields *drag_inp,
  struct gkyl_dg_lbo_pkpm_diff_auxfields *diff_inp, bool use_gpu
)
{
  struct gkyl_dg_updater_collisions *up = gkyl_malloc(sizeof(gkyl_dg_updater_collisions));
  up->use_gpu = use_gpu;

  up->coll_drag =
    gkyl_dg_lbo_pkpm_drag_new(conf_basis, phase_basis, conf_range, phase_grid, use_gpu);
  gkyl_lbo_pkpm_drag_set_auxfields(up->coll_drag, *drag_inp);
  up->coll_diff =
    gkyl_dg_lbo_pkpm_diff_new(conf_basis, phase_basis, conf_range, phase_grid, use_gpu);
  gkyl_lbo_pkpm_diff_set_auxfields(up->coll_diff, *diff_inp);

  int cdim = conf_basis->ndim, pdim = phase_basis->ndim;
  int vdim = pdim - cdim;
  int num_up_dirs = vdim;
  int up_dirs[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < vdim; ++d) {
    up_dirs[d] = d + phase_basis->ndim - vdim;
  }

  int zero_flux_flags[2 * GKYL_MAX_DIM] = {0};
  for (int d = cdim; d < pdim; ++d) {
    zero_flux_flags[d] = zero_flux_flags[d + pdim] = 1;
  }

  up->drag = gkyl_hyper_dg_new(
    phase_grid, phase_basis, up->coll_drag, num_up_dirs, up_dirs, zero_flux_flags, 1, use_gpu
  );
  up->diff = gkyl_hyper_dg_new(
    phase_grid, phase_basis, up->coll_diff, num_up_dirs, up_dirs, zero_flux_flags, 1, use_gpu
  );

#ifdef GKYL_HAVE_CUDA
  if (use_gpu && conf_basis->poly_order == 1 &&
      (conf_basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
       conf_basis->b_type == GKYL_BASIS_MODAL_TENSOR) &&
      phase_basis->b_type == GKYL_BASIS_MODAL_HYBRID && phase_basis->poly_order == 1) {
    extern bool gkyl_dg_lbo_pkpm_drag_hyper_fast_supported(const struct gkyl_hyper_dg *);
    extern bool gkyl_dg_lbo_pkpm_diff_hyper_fast_supported(const struct gkyl_hyper_dg *);
    extern bool
    gkyl_dg_lbo_pkpm_drag_hyper_fast_cu(const struct gkyl_hyper_dg *, const struct gkyl_range *, const struct gkyl_array *, struct gkyl_array *, struct gkyl_array *);
    extern bool
    gkyl_dg_lbo_pkpm_diff_hyper_fast_cu(const struct gkyl_hyper_dg *, const struct gkyl_range *, const struct gkyl_array *, struct gkyl_array *, struct gkyl_array *);
    if (gkyl_dg_lbo_pkpm_drag_hyper_fast_supported(up->drag)) {
      gkyl_hyper_dg_set_fast_cu(up->drag, gkyl_dg_lbo_pkpm_drag_hyper_fast_cu);
    }
    if (gkyl_dg_lbo_pkpm_diff_hyper_fast_supported(up->diff)) {
      gkyl_hyper_dg_set_fast_cu(up->diff, gkyl_dg_lbo_pkpm_diff_hyper_fast_cu);
    }
  }
#endif

  up->diff_tm = 0.0;
  up->drag_tm = 0.0;

  return up;
}

void
gkyl_dg_updater_lbo_pkpm_advance(
  struct gkyl_dg_updater_collisions *lbo, const struct gkyl_range *update_rng,
  const struct gkyl_array *GKYL_RESTRICT fIn, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
)
{
  struct timespec wst = gkyl_wall_clock();
  gkyl_hyper_dg_advance(lbo->drag, update_rng, fIn, cflrate, rhs);
  lbo->drag_tm += gkyl_time_diff_now_sec(wst);

  wst = gkyl_wall_clock();
  gkyl_hyper_dg_advance(lbo->diff, update_rng, fIn, cflrate, rhs);
  lbo->diff_tm += gkyl_time_diff_now_sec(wst);
}

struct gkyl_dg_updater_lbo_pkpm_tm
gkyl_dg_updater_lbo_pkpm_get_tm(const gkyl_dg_updater_collisions *coll)
{
  return (struct gkyl_dg_updater_lbo_pkpm_tm){.drag_tm = coll->drag_tm, .diff_tm = coll->diff_tm};
}

void
gkyl_dg_updater_lbo_pkpm_release(gkyl_dg_updater_collisions *coll)
{
  gkyl_dg_eqn_release(coll->coll_drag);
  gkyl_dg_eqn_release(coll->coll_diff);
  gkyl_hyper_dg_release(coll->drag);
  gkyl_hyper_dg_release(coll->diff);
  gkyl_free(coll);
}

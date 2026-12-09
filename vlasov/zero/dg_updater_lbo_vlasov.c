#include <assert.h>
#include <math.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_lbo_vlasov_2x3v_p2_priv.h>
#include <gkyl_dg_updater_collisions_priv.h>
#include <gkyl_dg_updater_lbo_vlasov.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_util.h>

// The LBO Vlasov updater: the collisions object handed to callers, the inputs of the fused 2x3v p2
// device path, and the advance method chosen at creation.
struct dg_updater_lbo_vlasov {
  struct gkyl_dg_updater_collisions coll; // Callers hold a pointer to this member.
  struct gkyl_rect_grid phase_grid; // Phase-space grid.
  struct gkyl_range conf_range; // Configuration-space range of the collision inputs.
  struct gkyl_dg_lbo_vlasov_drag_auxfields drag_inp; // Inputs set on coll.coll_drag.
  struct gkyl_dg_lbo_vlasov_diff_auxfields diff_inp; // Inputs set on coll.coll_diff.
  // Adds the LBO terms: the drag and diffusion hyper-DG passes, or the fused 2x3v p2 kernel.
  void (*advance)(
    struct dg_updater_lbo_vlasov *up, const struct gkyl_range *update_rng,
    const struct gkyl_array *GKYL_RESTRICT fIn, struct gkyl_array *GKYL_RESTRICT cflrate,
    struct gkyl_array *GKYL_RESTRICT rhs
  );
};

// Drag pass, then diffusion pass, each timed.
static void
dg_updater_lbo_vlasov_advance_hyper_dg(
  struct dg_updater_lbo_vlasov *up, const struct gkyl_range *update_rng,
  const struct gkyl_array *GKYL_RESTRICT fIn, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
)
{
  struct timespec wst = gkyl_wall_clock();
  gkyl_hyper_dg_advance(up->coll.drag, update_rng, fIn, cflrate, rhs);
  up->coll.drag_tm += gkyl_time_diff_now_sec(wst);

  wst = gkyl_wall_clock();
  gkyl_hyper_dg_advance(up->coll.diff, update_rng, fIn, cflrate, rhs);
  up->coll.diff_tm += gkyl_time_diff_now_sec(wst);
}

#if defined(GKYL_HAVE_CUDA) && defined(GKYL_LBO_FUSED_2X3V_P2)
// Drag and diffusion in one device launch. One launch cannot be split between the two terms, so
// its whole time is booked to drag_tm and diff_tm stays 0: on this path
// gkyl_dg_updater_lbo_vlasov_get_tm's drag_tm is the drag plus diffusion time.
static void
dg_updater_lbo_vlasov_advance_fused_2x3v_p2(
  struct dg_updater_lbo_vlasov *up, const struct gkyl_range *update_rng,
  const struct gkyl_array *GKYL_RESTRICT fIn, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
)
{
  struct timespec wst = gkyl_wall_clock();
  gkyl_dg_lbo_vlasov_2x3v_p2_advance_cu(
    &up->phase_grid, &up->conf_range, up->drag_inp, up->diff_inp, update_rng, fIn, cflrate, rhs
  );
  up->coll.drag_tm += gkyl_time_diff_now_sec(wst);
}
#endif

struct gkyl_dg_updater_collisions *
gkyl_dg_updater_lbo_vlasov_new(
  const struct gkyl_rect_grid *phase_grid, const struct gkyl_basis *conf_basis,
  const struct gkyl_basis *phase_basis, const struct gkyl_range *conf_range,
  struct gkyl_dg_lbo_vlasov_drag_auxfields *drag_inp,
  struct gkyl_dg_lbo_vlasov_diff_auxfields *diff_inp, bool use_gpu
)
{
  struct dg_updater_lbo_vlasov *up = gkyl_malloc(sizeof(struct dg_updater_lbo_vlasov));
  struct gkyl_dg_updater_collisions *coll = &up->coll;
  coll->use_gpu = use_gpu;

  coll->coll_drag =
    gkyl_dg_lbo_vlasov_drag_new(conf_basis, phase_basis, conf_range, phase_grid, use_gpu);
  gkyl_lbo_vlasov_drag_set_auxfields(coll->coll_drag, *drag_inp);
  coll->coll_diff =
    gkyl_dg_lbo_vlasov_diff_new(conf_basis, phase_basis, conf_range, phase_grid, use_gpu);
  gkyl_lbo_vlasov_diff_set_auxfields(coll->coll_diff, *diff_inp);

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

  coll->drag = gkyl_hyper_dg_new(
    phase_grid, phase_basis, coll->coll_drag, num_up_dirs, up_dirs, zero_flux_flags, 1, use_gpu
  );
  coll->diff = gkyl_hyper_dg_new(
    phase_grid, phase_basis, coll->coll_diff, num_up_dirs, up_dirs, zero_flux_flags, 1, use_gpu
  );

  coll->diff_tm = 0.0;
  coll->drag_tm = 0.0;

  up->phase_grid = *phase_grid;
  up->conf_range = *conf_range;
  up->drag_inp = *drag_inp;
  up->diff_inp = *diff_inp;
  up->advance = dg_updater_lbo_vlasov_advance_hyper_dg;
#if defined(GKYL_HAVE_CUDA) && defined(GKYL_LBO_FUSED_2X3V_P2)
  // Opt-in (build with -DGKYL_LBO_FUSED_2X3V_P2): at a configuration node where a drag face speed
  // is zero to round-off, the fused kernel takes the strict-IEEE upwind choice of the generated
  // source and the hyper-DG device path the choice of its FMA-contracted build, so the two can
  // differ there by more than round-off (ctest_dg_lbo_vlasov_2x3v_p2, node-tie tests).
  if (use_gpu && gkyl_dg_lbo_vlasov_2x3v_p2_supported(conf_basis, phase_basis)) {
    up->advance = dg_updater_lbo_vlasov_advance_fused_2x3v_p2;
  }
#endif

  return coll;
}

void
gkyl_dg_updater_lbo_vlasov_advance(
  struct gkyl_dg_updater_collisions *lbo, const struct gkyl_range *update_rng,
  const struct gkyl_array *GKYL_RESTRICT fIn, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
)
{
  struct dg_updater_lbo_vlasov *up = container_of(lbo, struct dg_updater_lbo_vlasov, coll);
  up->advance(up, update_rng, fIn, cflrate, rhs);
}

struct gkyl_dg_updater_lbo_vlasov_tm
gkyl_dg_updater_lbo_vlasov_get_tm(const gkyl_dg_updater_collisions *coll)
{
  return (struct gkyl_dg_updater_lbo_vlasov_tm){.diff_tm = coll->diff_tm, .drag_tm = coll->drag_tm};
}

void
gkyl_dg_updater_lbo_vlasov_release(gkyl_dg_updater_collisions *coll)
{
  struct dg_updater_lbo_vlasov *up = container_of(coll, struct dg_updater_lbo_vlasov, coll);
  gkyl_dg_eqn_release(coll->coll_drag);
  gkyl_dg_eqn_release(coll->coll_diff);
  gkyl_hyper_dg_release(coll->drag);
  gkyl_hyper_dg_release(coll->diff);
  gkyl_free(up);
}

#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_pkpm_stage_weights.h>
#include <gkyl_pkpm_stage_weights_priv.h>

void
pkpm_stage_weights_setup(
  struct gkyl_pkpm_stage_weights *up, const struct gkyl_pkpm_stage_weights_inp *inp
)
{
  assert(
    (inp->conf_basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
     inp->conf_basis->b_type == GKYL_BASIS_MODAL_TENSOR) &&
    inp->conf_basis->poly_order == 1
  );
  assert(inp->phase_basis->b_type == GKYL_BASIS_MODAL_SER_HYBRID);
  assert(inp->phase_basis->num_basis == PKPM_NUM_VEL_MODES * inp->conf_basis->num_basis);

  up->cdim = inp->conf_basis->ndim;
  up->vdim = inp->phase_basis->ndim - up->cdim;
  up->num_nodes = inp->conf_basis->num_basis;
  up->num_phase_basis = inp->phase_basis->num_basis;
}

struct gkyl_pkpm_stage_weights *
gkyl_pkpm_stage_weights_inew(const struct gkyl_pkpm_stage_weights_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_pkpm_stage_weights_cu_dev_inew(inp);
  }
#endif
  struct gkyl_pkpm_stage_weights *up = gkyl_malloc(sizeof(*up));
  pkpm_stage_weights_setup(up, inp);
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[up->cdim - 1];
  up->conf_phase_mul_accumulate =
    choose_mul_conf_phase_accumulate_kern(GKYL_BASIS_MODAL_SER_HYBRID, up->cdim, up->vdim, 1);
  assert(up->conf_phase_mul_accumulate);
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_pkpm_stage_weights_advance(
  const struct gkyl_pkpm_stage_weights *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, double coef_fe, const struct gkyl_array *f_old,
  const struct gkyl_array *f_fe, struct gkyl_array *lam, struct gkyl_array *f
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(f)) {
    return gkyl_pkpm_stage_weights_advance_cu(
      up, conf_range, phase_range, coef_fe, f_old, f_fe, lam, f
    );
  }
#endif
  int num_nodes = up->num_nodes;
  int num_blocks = f->ncomp / up->num_phase_basis;
  double coef_old = 1.0 - coef_fe;

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, phase_range);
  while (gkyl_range_iter_next(&iter)) {
    long ploc = gkyl_range_idx(phase_range, iter.idx);
    pkpm_stage_weights_advance_cell(
      up, num_blocks, coef_fe, gkyl_array_cfetch(lam, gkyl_range_idx(conf_range, iter.idx)),
      gkyl_array_cfetch(f_old, ploc), gkyl_array_cfetch(f_fe, ploc), gkyl_array_fetch(f, ploc)
    );
  }

  // temperature factor of the combined state
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    double *lam_d = gkyl_array_fetch(lam, gkyl_range_idx(conf_range, iter.idx));
    for (int q = 0; q < num_nodes; ++q) {
      lam_d[q] = coef_old + coef_fe * lam_d[q];
    }
  }
}

void
gkyl_pkpm_stage_weights_scale(
  const struct gkyl_pkpm_stage_weights *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *temp_ratio, struct gkyl_array *lam
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(lam)) {
    return gkyl_pkpm_stage_weights_scale_cu(up, conf_range, temp_ratio, lam);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *ratio_d = gkyl_array_cfetch(temp_ratio, loc);
    double *lam_d = gkyl_array_fetch(lam, loc);
    for (int q = 0; q < up->num_nodes; ++q) {
      lam_d[q] /= ratio_d[q];
    }
  }
}

void
gkyl_pkpm_stage_weights_release(struct gkyl_pkpm_stage_weights *up)
{
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_pkpm_stage_weights *
gkyl_pkpm_stage_weights_cu_dev_inew(const struct gkyl_pkpm_stage_weights_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_pkpm_stage_weights_advance_cu(
  const struct gkyl_pkpm_stage_weights *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, double coef_fe, const struct gkyl_array *f_old,
  const struct gkyl_array *f_fe, struct gkyl_array *lam, struct gkyl_array *f
)
{
  assert(false);
}

void
gkyl_pkpm_stage_weights_scale_cu(
  const struct gkyl_pkpm_stage_weights *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *temp_ratio, struct gkyl_array *lam
)
{
  assert(false);
}

#endif

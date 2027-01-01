#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_conf_nodal.h>
#include <gkyl_dg_conf_nodal_priv.h>

// Apply a conversion to every block of every cell of the range.
static void
dg_conf_nodal_apply(
  const struct gkyl_dg_conf_nodal *up, enum dg_conf_nodal_op op, const struct gkyl_range *range,
  const struct gkyl_array *fin, struct gkyl_array *fout
)
{
  dg_conf_nodal_kern_t kernel = dg_conf_nodal_op_kernel(up, op);
  int num_basis = dg_conf_nodal_op_num_basis(up, op);
  assert(kernel);
  assert(fin->ncomp == fout->ncomp && fin->ncomp % num_basis == 0);
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fout)) {
    return dg_conf_nodal_apply_cu(up, op, range, fin, fout);
  }
#endif
  int num_blocks = fin->ncomp / num_basis;

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const double *fin_d = gkyl_array_cfetch(fin, loc);
    double *fout_d = gkyl_array_fetch(fout, loc);
    for (int b = 0; b < num_blocks; ++b) {
      kernel(&fin_d[b * num_basis], &fout_d[b * num_basis]);
    }
  }
}

void
dg_conf_nodal_setup(struct gkyl_dg_conf_nodal *up, const struct gkyl_dg_conf_nodal_inp *inp)
{
  assert(
    (inp->conf_basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
     inp->conf_basis->b_type == GKYL_BASIS_MODAL_TENSOR) &&
    inp->conf_basis->poly_order == 1
  );
  up->cdim = inp->conf_basis->ndim;
  up->vdim = 0;
  up->num_conf_basis = inp->conf_basis->num_basis;
  up->num_phase_basis = 0;
  if (inp->phase_basis) {
    assert(
      inp->phase_basis->b_type == GKYL_BASIS_MODAL_SER_HYBRID && inp->phase_basis->poly_order == 1
    );
    up->vdim = inp->phase_basis->ndim - up->cdim;
    up->num_phase_basis = inp->phase_basis->num_basis;
  }
  assert(up->num_conf_basis <= DG_CONF_NODAL_MAX_NODES);
  assert(up->num_phase_basis <= DG_CONF_NODAL_MAX_PHASE_BASIS);
  dg_conf_nodal_choose_kernels(up);
  assert(up->vdim == 0 || (up->phase_to_nodal && up->phase_to_modal));
}

struct gkyl_dg_conf_nodal *
gkyl_dg_conf_nodal_inew(const struct gkyl_dg_conf_nodal_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_conf_nodal_cu_dev_inew(inp);
  }
#endif
  struct gkyl_dg_conf_nodal *up = gkyl_malloc(sizeof(*up));
  dg_conf_nodal_setup(up, inp);
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_dg_conf_nodal_conf_to_nodal(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fmodal, struct gkyl_array *fnodal
)
{
  dg_conf_nodal_apply(up, DG_CONF_NODAL_CONF_TO_NODAL, conf_range, fmodal, fnodal);
}

void
gkyl_dg_conf_nodal_conf_to_modal(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fnodal, struct gkyl_array *fmodal
)
{
  dg_conf_nodal_apply(up, DG_CONF_NODAL_CONF_TO_MODAL, conf_range, fnodal, fmodal);
}

void
gkyl_dg_conf_nodal_phase_to_nodal(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *phase_range,
  const struct gkyl_array *fmodal, struct gkyl_array *fnodal
)
{
  dg_conf_nodal_apply(up, DG_CONF_NODAL_PHASE_TO_NODAL, phase_range, fmodal, fnodal);
}

void
gkyl_dg_conf_nodal_phase_to_modal_accumulate(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *phase_range,
  const struct gkyl_array *fnodal, struct gkyl_array *fmodal
)
{
  dg_conf_nodal_apply(up, DG_CONF_NODAL_PHASE_TO_MODAL, phase_range, fnodal, fmodal);
}

void
gkyl_dg_conf_nodal_conf_scale(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *factor, const struct gkyl_array *fin, struct gkyl_array *fout
)
{
  int num_basis = up->num_conf_basis;
  assert(fin->ncomp == fout->ncomp && fin->ncomp % num_basis == 0);
  assert(factor->ncomp == num_basis);
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fout)) {
    return dg_conf_nodal_conf_scale_cu(up, conf_range, factor, fin, fout);
  }
#endif
  int num_blocks = fin->ncomp / num_basis;
  double diff[DG_CONF_NODAL_MAX_NODES];

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    double mean = dg_conf_nodal_factor_mean(num_basis, gkyl_array_cfetch(factor, loc), diff);
    const double *fin_d = gkyl_array_cfetch(fin, loc);
    double *fout_d = gkyl_array_fetch(fout, loc);
    for (int b = 0; b < num_blocks; ++b) {
      dg_conf_nodal_conf_scale_block(up, mean, diff, &fin_d[b * num_basis], &fout_d[b * num_basis]);
    }
  }
}

void
gkyl_dg_conf_nodal_phase_scale(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *factor,
  const struct gkyl_array *fin, struct gkyl_array *fout
)
{
  int num_basis = up->num_phase_basis;
  assert(up->phase_to_nodal && up->phase_to_modal);
  assert(fin->ncomp == fout->ncomp && fin->ncomp % num_basis == 0);
  assert(factor->ncomp == up->num_conf_basis);
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fout)) {
    return dg_conf_nodal_phase_scale_cu(up, conf_range, phase_range, factor, fin, fout);
  }
#endif
  int num_blocks = fin->ncomp / num_basis;
  double diff[DG_CONF_NODAL_MAX_NODES];

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, phase_range);
  while (gkyl_range_iter_next(&iter)) {
    long conf_loc = gkyl_range_idx(conf_range, iter.idx);
    long loc = gkyl_range_idx(phase_range, iter.idx);
    double mean =
      dg_conf_nodal_factor_mean(up->num_conf_basis, gkyl_array_cfetch(factor, conf_loc), diff);
    const double *fin_d = gkyl_array_cfetch(fin, loc);
    double *fout_d = gkyl_array_fetch(fout, loc);
    for (int b = 0; b < num_blocks; ++b) {
      dg_conf_nodal_phase_scale_block(up, mean, diff, &fin_d[b * num_basis], &fout_d[b * num_basis]);
    }
  }
}

void
gkyl_dg_conf_nodal_release(struct gkyl_dg_conf_nodal *up)
{
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_conf_nodal *
gkyl_dg_conf_nodal_cu_dev_inew(const struct gkyl_dg_conf_nodal_inp *inp)
{
  assert(false);
  return 0;
}

void
dg_conf_nodal_apply_cu(
  const struct gkyl_dg_conf_nodal *up, enum dg_conf_nodal_op op, const struct gkyl_range *range,
  const struct gkyl_array *fin, struct gkyl_array *fout
)
{
  assert(false);
}

void
dg_conf_nodal_conf_scale_cu(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *factor, const struct gkyl_array *fin, struct gkyl_array *fout
)
{
  assert(false);
}

void
dg_conf_nodal_phase_scale_cu(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *factor,
  const struct gkyl_array *fin, struct gkyl_array *fout
)
{
  assert(false);
}

#endif

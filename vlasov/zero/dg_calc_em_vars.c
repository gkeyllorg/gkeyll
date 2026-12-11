#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_calc_em_vars.h>
#include <gkyl_dg_calc_em_vars_priv.h>
#include <gkyl_util.h>

gkyl_dg_calc_em_vars *
gkyl_dg_calc_em_vars_inew(const struct gkyl_dg_calc_em_vars_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_calc_em_vars_cu_dev_inew(inp);
  }
#endif
  const struct gkyl_basis *cbasis = inp->cbasis;
  const struct gkyl_range *mem_range = inp->mem_range;
  double limiter_fac = inp->limiter_fac;
  gkyl_dg_calc_em_vars *up = gkyl_malloc(sizeof(gkyl_dg_calc_em_vars));

  int nc = cbasis->num_basis;
  int cdim = cbasis->ndim;
  assert(cbasis->poly_order == 1 && inp->center_frame);
  assert(8 * nc <= DG_CALC_EM_VARS_LIMITER_MAX_NCOMP);
  up->cdim = cdim;
  up->mem_range = *mem_range;

  up->c = inp->c;
  up->center_frame = gkyl_array_acquire(inp->center_frame);
  for (int d = 0; d < cdim; ++d) {
    up->em_limiter[d] = em_limiter_kernels[d][cdim - 1];
  }
  up->vol_nodal = 0;
  up->q = 0;
  if (inp->vol_nodal) {
    assert(inp->vol_nodal->ncomp == 1 << cdim);
    up->vol_nodal = gkyl_array_acquire(inp->vol_nodal);
    up->q = gkyl_array_new(GKYL_DOUBLE, 8 * nc, mem_range->volume);
    up->to_nodal = em_to_nodal_kernels[cdim - 1];
    up->to_modal = em_to_modal_kernels[cdim - 1];
  }

  // Limiter factor for relationship between slopes and cell average differences
  // By default, this factor is 1/sqrt(3) because cell_avg(f) = f0/sqrt(2^cdim)
  // and a cell slope estimate from two adjacent cells is (for the x variation):
  // integral(psi_1 [cell_avg(f_{i+1}) - cell_avg(f_{i})]*x) = sqrt(2^cdim)/sqrt(3)*[cell_avg(f_{i+1}) - cell_avg(f_{i})]
  // where psi_1 is the x cell slope basis in our orthonormal expansion psi_1 = sqrt(3)/sqrt(2^cdim)*x
  // This factor can be made smaller (larger) to increase (decrease) the diffusion from the slope limiter
  if (limiter_fac == 0.0) {
    up->limiter_fac = 0.5773502691896258;
  } else {
    up->limiter_fac = limiter_fac;
  }

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host

  return up;
}

void
gkyl_dg_calc_em_vars_flat_center_frame(
  const struct gkyl_wave_geom *geom, const struct gkyl_range *range, int cdim,
  struct gkyl_array *center_frame
)
{
  assert(center_frame->esznc == cdim * sizeof(struct gkyl_gr_face_frame));
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_wave_cell_geom *flat = gkyl_wave_geom_get(geom, iter.idx);
    struct gkyl_gr_face_frame *frame =
      gkyl_array_fetch(center_frame, gkyl_range_idx(range, iter.idx));
    for (int d = 0; d < cdim; ++d) {
      for (int i = 0; i < 3; ++i) {
        frame[d].norm[i] = flat->norm[d][i];
        frame[d].tau1[i] = flat->tau1[d][i];
        frame[d].tau2[i] = flat->tau2[d][i];
        frame[d].shift[i] = 0.0;
      }
      frame[d].lapse = 1.0;
      frame[d].lenr = 1.0;
    }
  }
}

void
gkyl_dg_calc_em_vars_limiter(
  struct gkyl_dg_calc_em_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *em
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(em)) {
    return gkyl_dg_calc_em_vars_limiter_cu(up, conf_range, em);
  }
#endif
  struct gkyl_range_iter iter;
  if (up->vol_nodal) {
    // The field divided by the volume element, in the cells of the limiter and their neighbors.
    assert(em->ncomp == up->q->ncomp);
    gkyl_range_iter_init(&iter, &up->mem_range);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&up->mem_range, iter.idx);
      em_vars_divide_vol_cell(
        up, gkyl_array_cfetch(up->vol_nodal, loc), gkyl_array_cfetch(em, loc),
        gkyl_array_fetch(up->q, loc)
      );
    }
    gkyl_range_iter_init(&iter, conf_range);
    while (gkyl_range_iter_next(&iter)) {
      em_vars_limiter_vol_cell(up, conf_range, iter.idx, em);
    }
    return;
  }
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    em_vars_limiter_cell(up, conf_range, iter.idx, em);
  }
}

void
gkyl_dg_calc_em_vars_release(gkyl_dg_calc_em_vars *up)
{
  gkyl_array_release(up->center_frame);
  if (up->vol_nodal) {
    gkyl_array_release(up->vol_nodal);
    gkyl_array_release(up->q);
  }

  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

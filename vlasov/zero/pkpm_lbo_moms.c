#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_pkpm_lbo_moms.h>
#include <gkyl_pkpm_lbo_moms_priv.h>

void
pkpm_lbo_moms_setup(struct gkyl_pkpm_lbo_moms *up, const struct gkyl_pkpm_lbo_moms_inp *inp)
{
  assert(
    (inp->conf_basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
     inp->conf_basis->b_type == GKYL_BASIS_MODAL_TENSOR) &&
    inp->conf_basis->poly_order == 1
  );
  assert(inp->phase_basis->b_type == GKYL_BASIS_MODAL_SER_HYBRID);
  assert(inp->phase_basis->ndim == inp->conf_basis->ndim + 1);
  assert(inp->phase_basis->num_basis == PKPM_NUM_VEL_MODES * inp->conf_basis->num_basis);

  up->cdim = inp->conf_basis->ndim;
  up->vdim = inp->phase_basis->ndim - inp->conf_basis->ndim;
  up->num_nodes = inp->conf_basis->num_basis;
  pkpm_vel_map_bounds(inp->vel_map, &up->vel_bounds[0], &up->vel_bounds[1]);
  struct pkpm_vel_map vel_map = pkpm_vel_map_borrow(inp->vel_map);
  up->edge_jacob_inv[0] = 1.0 / pkpm_vel_map_jacob(&vel_map, vel_map.vel_range.lower[0])[0];
  up->edge_jacob_inv[1] = 1.0 / pkpm_vel_map_jacob(&vel_map, vel_map.vel_range.upper[0])[0];

  // The velocity modes of the basis (p=2 Legendre) at the lower and upper edge of a cell.
  struct gkyl_basis vel_basis;
  gkyl_cart_modal_serendip(&vel_basis, 1, 2);
  assert(vel_basis.num_basis == PKPM_NUM_VEL_MODES);
  double edge_coord[2] = {-1.0, 1.0};
  for (int e = 0; e < 2; ++e) {
    vel_basis.eval(&edge_coord[e], up->edge_modes[e]);
  }
}

struct gkyl_pkpm_lbo_moms *
gkyl_pkpm_lbo_moms_inew(const struct gkyl_pkpm_lbo_moms_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_pkpm_lbo_moms_cu_dev_inew(inp);
  }
#endif
  struct gkyl_pkpm_lbo_moms *up = gkyl_malloc(sizeof(*up));
  pkpm_lbo_moms_setup(up, inp);
  pkpm_lbo_moms_choose_kernels(up);
  assert(up->phase_to_nodal);
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_pkpm_lbo_moms_advance(
  const struct gkyl_pkpm_lbo_moms *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *moms, const struct gkyl_array *fin,
  struct gkyl_array *prim_moms
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(prim_moms)) {
    return gkyl_pkpm_lbo_moms_advance_cu(up, conf_range, phase_range, moms, fin, prim_moms);
  }
#endif
  int cdim = up->cdim;
  int pidx[GKYL_MAX_DIM];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    // the lowest and the highest velocity cell of the column
    for (int d = 0; d < cdim; ++d) {
      pidx[d] = iter.idx[d];
    }
    pidx[cdim] = phase_range->lower[cdim];
    long ploc_lower = gkyl_range_idx(phase_range, pidx);
    pidx[cdim] = phase_range->upper[cdim];
    long ploc_upper = gkyl_range_idx(phase_range, pidx);
    pkpm_lbo_moms_cell(
      up, gkyl_array_cfetch(moms, loc), gkyl_array_cfetch(fin, ploc_lower),
      gkyl_array_cfetch(fin, ploc_upper), gkyl_array_fetch(prim_moms, loc)
    );
  }
}

void
gkyl_pkpm_lbo_moms_release(struct gkyl_pkpm_lbo_moms *up)
{
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_pkpm_lbo_moms *
gkyl_pkpm_lbo_moms_cu_dev_inew(const struct gkyl_pkpm_lbo_moms_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_pkpm_lbo_moms_advance_cu(
  const struct gkyl_pkpm_lbo_moms *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *moms, const struct gkyl_array *fin,
  struct gkyl_array *prim_moms
)
{
  assert(false);
}

#endif

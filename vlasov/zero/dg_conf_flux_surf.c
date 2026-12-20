#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_conf_flux_surf_priv.h>
#include <gkyl_util.h>

int
gkyl_dg_conf_flux_surf_num_surf_basis(const struct gkyl_basis *conf_basis)
{
  if (conf_basis->ndim == 1) {
    return 1;
  }
  struct gkyl_basis surf_basis;
  switch (conf_basis->b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      gkyl_cart_modal_serendip(&surf_basis, conf_basis->ndim - 1, conf_basis->poly_order);
      break;

    case GKYL_BASIS_MODAL_TENSOR:
      gkyl_cart_modal_tensor(&surf_basis, conf_basis->ndim - 1, conf_basis->poly_order);
      break;

    default:
      assert(false);
      break;
  }
  return surf_basis.num_basis;
}

int
gkyl_dg_conf_flux_surf_num_comp(const struct gkyl_basis *conf_basis, int num_equations)
{
  return conf_basis->ndim * num_equations * gkyl_dg_conf_flux_surf_num_surf_basis(conf_basis);
}

gkyl_dg_conf_flux_surf *
gkyl_dg_conf_flux_surf_inew(const struct gkyl_dg_conf_flux_surf_inp *inp)
{
  const struct gkyl_rect_grid *conf_grid = inp->conf_grid;
  const struct gkyl_dg_eqn *equation = inp->equation;
  // Without a mask every cell is live: a mask of no type, true everywhere.
  struct gkyl_dg_array_mask *mask = inp->mask ?
                                      gkyl_dg_array_mask_acquire(inp->mask) :
                                      gkyl_dg_array_mask_new((struct gkyl_dg_array_mask_inp){
                                        .type = GKYL_DG_ARRAY_MASK_NONE,
                                        .default_value = true,
                                        .use_gpu = inp->use_gpu,
                                      });
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    struct gkyl_dg_conf_flux_surf_inp inp_dev = *inp;
    inp_dev.mask = mask;
    struct gkyl_dg_conf_flux_surf *up_dev = gkyl_dg_conf_flux_surf_cu_dev_inew(&inp_dev);
    gkyl_dg_array_mask_release(mask);
    return up_dev;
  }
#endif
  struct gkyl_dg_conf_flux_surf *up = gkyl_malloc(sizeof(*up));

  up->cdim = conf_grid->ndim;
  for (int d = 0; d < up->cdim; ++d) {
    up->dx[d] = conf_grid->dx[d];
  }
  assert(equation->face_flux_term);
  assert(!inp->mask || equation->excision_face_flux_term);
  up->equation = gkyl_dg_eqn_acquire(equation);
  up->mask = mask;

  up->use_gpu = false;
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host

  return up;
}

gkyl_dg_conf_flux_surf *
gkyl_dg_conf_flux_surf_new(
  const struct gkyl_rect_grid *conf_grid, const struct gkyl_dg_eqn *equation, bool use_gpu
)
{
  return gkyl_dg_conf_flux_surf_inew(&(struct gkyl_dg_conf_flux_surf_inp){
    .conf_grid = conf_grid,
    .equation = equation,
    .use_gpu = use_gpu,
  });
}

void
gkyl_dg_conf_flux_surf_advance(
  struct gkyl_dg_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *q, struct gkyl_array *rate_surf, struct gkyl_array *cflrate,
  struct gkyl_array *conf_flux_surf
)
{
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    return gkyl_dg_conf_flux_surf_advance_cu(up, conf_range, q, rate_surf, cflrate, conf_flux_surf);
  }
#endif
  const struct gkyl_dg_eqn *eqn = up->equation;
  int cdim = up->cdim;
  int num_face_flux = eqn->num_face_flux;
  long offset_up[GKYL_MAX_DIM]; // Offset of the upper neighbor in each direction.
  for (int dir = 0; dir < cdim; ++dir) {
    int unit[GKYL_MAX_DIM] = {0};
    unit[dir] = 1;
    offset_up[dir] = gkyl_range_offset(conf_range, unit);
  }
  int idx_l[GKYL_MAX_DIM], idx_r[GKYL_MAX_DIM];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);

  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *q_c = gkyl_array_cfetch(q, loc);
    double *rate_c = gkyl_array_fetch(rate_surf, loc);
    double *flux_c = gkyl_array_fetch(conf_flux_surf, loc);
    bool is_live_c = gkyl_dg_array_mask_eval_idx_ker(up->mask, iter.idx);

    for (int dir = 0; dir < cdim; ++dir) {
      // Each cell owns the flux and the CFL rate of its lower face in each direction: the
      // interface flux with the cell one index lower (a ghost cell on the lower edge), or the flux
      // of the flux boundary condition of the lower edge.
      long loc_l = loc - offset_up[dir];
      if (eqn->boundary_face_flux_term[dir] && iter.idx[dir] == conf_range->lower[dir]) {
        rate_c[dir] = dg_conf_flux_surf_edge_face(
          up, dir, -1, iter.idx, loc, loc_l, is_live_c, q_c, &flux_c[dir * num_face_flux]
        );
      } else {
        gkyl_copy_int_arr(cdim, iter.idx, idx_l);
        idx_l[dir] = idx_l[dir] - 1;
        bool is_live_l = gkyl_dg_array_mask_eval_idx_ker(up->mask, idx_l);
        const double *q_l = gkyl_array_cfetch(q, loc_l);
        rate_c[dir] = dg_conf_flux_surf_face(
          up, dir, iter.idx, loc_l, loc, is_live_l, is_live_c, q_l, q_c,
          &flux_c[dir * num_face_flux]
        );
      }

      // The flux and the rate of the upper face of the last cell of a direction are owned by the
      // ghost cell beyond it.
      if (iter.idx[dir] == conf_range->upper[dir]) {
        gkyl_copy_int_arr(cdim, iter.idx, idx_r);
        idx_r[dir] = idx_r[dir] + 1;
        long loc_r = loc + offset_up[dir];
        double *rate_r = gkyl_array_fetch(rate_surf, loc_r);
        double *flux_r = gkyl_array_fetch(conf_flux_surf, loc_r);
        if (eqn->boundary_face_flux_term[dir + cdim]) {
          rate_r[dir] = dg_conf_flux_surf_edge_face(
            up, dir, 1, idx_r, loc, loc_r, is_live_c, q_c, &flux_r[dir * num_face_flux]
          );
        } else {
          bool is_live_r = gkyl_dg_array_mask_eval_idx_ker(up->mask, idx_r);
          const double *q_r = gkyl_array_cfetch(q, loc_r);
          rate_r[dir] = dg_conf_flux_surf_face(
            up, dir, idx_r, loc, loc_r, is_live_c, is_live_r, q_c, q_r, &flux_r[dir * num_face_flux]
          );
        }
      }
    }
  }

  // A live cell takes, in each direction, the larger of the rates of its two faces (its own
  // lower face and that of its upper neighbor); the rates of the directions add.
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    if (!gkyl_dg_array_mask_eval_idx_ker(up->mask, iter.idx)) {
      continue;
    }
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *rate_lo = gkyl_array_cfetch(rate_surf, loc);
    double *cflrate_c = gkyl_array_fetch(cflrate, loc);
    for (int dir = 0; dir < cdim; ++dir) {
      const double *rate_up = gkyl_array_cfetch(rate_surf, loc + offset_up[dir]);
      cflrate_c[0] += fmax(rate_lo[dir], rate_up[dir]);
    }
  }
}

void
gkyl_dg_conf_flux_surf_release(struct gkyl_dg_conf_flux_surf *up)
{
  gkyl_dg_eqn_release(up->equation);
  gkyl_dg_array_mask_release(up->mask);
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_conf_flux_surf *
gkyl_dg_conf_flux_surf_cu_dev_inew(const struct gkyl_dg_conf_flux_surf_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_dg_conf_flux_surf_advance_cu(
  struct gkyl_dg_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *q, struct gkyl_array *rate_surf, struct gkyl_array *cflrate,
  struct gkyl_array *conf_flux_surf
)
{
  assert(false);
}

#endif

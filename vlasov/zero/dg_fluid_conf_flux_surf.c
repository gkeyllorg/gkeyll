#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_fluid_conf_flux_surf.h>
#include <gkyl_dg_fluid_conf_flux_surf_priv.h>
#include <gkyl_util.h>

// Number of functions of the surface basis of a configuration-space basis (1 in 1x: the faces
// are points).
static int
fluid_conf_flux_surf_num_surf_basis(const struct gkyl_basis *conf_basis)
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
gkyl_dg_fluid_conf_flux_surf_num_comp(const struct gkyl_basis *conf_basis, int num_equations)
{
  return conf_basis->ndim * num_equations * fluid_conf_flux_surf_num_surf_basis(conf_basis);
}

gkyl_dg_fluid_conf_flux_surf *
gkyl_dg_fluid_conf_flux_surf_inew(const struct gkyl_dg_fluid_conf_flux_surf_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_fluid_conf_flux_surf_cu_dev_inew(inp);
  }
#endif
  struct gkyl_dg_fluid_conf_flux_surf *up = gkyl_malloc(sizeof(*up));

  enum gkyl_eqn_type eqn_type = inp->wv_eqn->type;
  up->cdim = inp->conf_basis->ndim;
  up->num_equations = inp->wv_eqn->num_equations;
  up->num_surf_basis = fluid_conf_flux_surf_num_surf_basis(inp->conf_basis);
  for (int d = 0; d < up->cdim; ++d) {
    up->dx[d] = inp->conf_grid->dx[d];
  }
  up->use_gpu = inp->use_gpu;

  fluid_conf_flux_surf_set_kernels(
    up, eqn_type, inp->conf_basis->b_type, inp->conf_basis->poly_order
  );

  // Objects and arrays of the flux of the equation.
  up->wv_eqn = gkyl_wv_eqn_acquire(inp->wv_eqn);
  up->geom = 0;
  up->jacob_pos = 0;
  up->face_frame = 0;
  fluid_conf_flux_surf_set_params(up, inp->wv_eqn, inp->conf_basis, false);
  up->u_i = 0;
  up->alpha_surf = 0;
  up->sgn_alpha_surf = 0;
  up->const_sgn_alpha = 0;
  if (up->face_flux == fluid_face_flux_euler || up->face_flux == fluid_face_flux_iso_euler ||
      up->face_flux == fluid_face_flux_sr_euler ||
      up->face_flux == fluid_face_flux_sr_ultra_rel_euler) {
    assert(inp->geom && inp->jacob_pos);
    up->geom = gkyl_wave_geom_acquire(inp->geom);
    up->jacob_pos = gkyl_array_acquire(inp->jacob_pos);
  } else if (up->face_flux == fluid_face_flux_gr_euler ||
             up->face_flux == fluid_face_flux_gr_ultra_rel_euler) {
    assert(inp->records->stride == 1 && inp->jacob_pos);
    up->face_frame = gkyl_array_acquire(inp->records->face);
    up->jacob_pos = gkyl_array_acquire(inp->jacob_pos);
  } else if (up->face_flux == fluid_face_flux_advection) {
    assert(inp->u_i);
    up->u_i = gkyl_array_acquire(inp->u_i);
  } else {
    assert(inp->alpha_surf && inp->sgn_alpha_surf && inp->const_sgn_alpha);
    up->alpha_surf = gkyl_array_acquire(inp->alpha_surf);
    up->sgn_alpha_surf = gkyl_array_acquire(inp->sgn_alpha_surf);
    up->const_sgn_alpha = gkyl_array_acquire(inp->const_sgn_alpha);
  }

  // Only the equations with a wall flux take the flux boundary condition.
  for (int e = 0; e < 2 * up->cdim; ++e) {
    up->bc_flux[e] = inp->bc[e] == GKYL_DG_FLUID_FLUX_BC_ABSORB;
    assert(up->wall_face_flux || !up->bc_flux[e]);
  }

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host

  return up;
}

void
gkyl_dg_fluid_conf_flux_surf_advance(
  struct gkyl_dg_fluid_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *rate_surf, struct gkyl_array *cflrate,
  struct gkyl_array *conf_flux_surf
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(conf_flux_surf)) {
    return gkyl_dg_fluid_conf_flux_surf_advance_cu(
      up, conf_range, fluid, rate_surf, cflrate, conf_flux_surf
    );
  }
#endif
  int cdim = up->cdim;
  int num_comp_dir = up->num_equations * up->num_surf_basis;
  long offset_up[GKYL_MAX_DIM]; // Offset of the upper neighbor in each direction.
  for (int dir = 0; dir < cdim; ++dir) {
    int unit[GKYL_MAX_DIM] = {0};
    unit[dir] = 1;
    offset_up[dir] = gkyl_range_offset(conf_range, unit);
  }
  int idx_r[GKYL_MAX_DIM];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);

  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *fluid_c = gkyl_array_cfetch(fluid, loc);
    double *rate_c = gkyl_array_fetch(rate_surf, loc);
    double *flux_c = gkyl_array_fetch(conf_flux_surf, loc);

    for (int dir = 0; dir < cdim; ++dir) {
      // Each cell owns the flux and the CFL rate of its lower face in each direction: the
      // interface flux with the cell one index lower (a ghost cell on the lower edge), or the flux
      // of a flux boundary condition, which is a function of this cell alone.
      if (up->bc_flux[dir] && iter.idx[dir] == conf_range->lower[dir]) {
        rate_c[dir] =
          up->wall_face_flux(up, dir, -1, iter.idx, loc, fluid_c, &flux_c[dir * num_comp_dir]);
      } else {
        long loc_l = loc - offset_up[dir];
        const double *fluid_l = gkyl_array_cfetch(fluid, loc_l);
        rate_c[dir] = up->face_flux(
          up, dir, iter.idx, loc_l, loc, fluid_l, fluid_c, &flux_c[dir * num_comp_dir]
        );
      }

      // The flux and the rate of the upper face of the last cell of a direction are owned by the
      // ghost cell beyond it (whose index the wave geometry of the face takes).
      if (iter.idx[dir] == conf_range->upper[dir]) {
        gkyl_copy_int_arr(cdim, iter.idx, idx_r);
        idx_r[dir] = idx_r[dir] + 1;
        long loc_r = loc + offset_up[dir];
        double *rate_r = gkyl_array_fetch(rate_surf, loc_r);
        double *flux_r = gkyl_array_fetch(conf_flux_surf, loc_r);
        if (up->bc_flux[dir + cdim]) {
          rate_r[dir] =
            up->wall_face_flux(up, dir, 1, idx_r, loc, fluid_c, &flux_r[dir * num_comp_dir]);
        } else {
          const double *fluid_r = gkyl_array_cfetch(fluid, loc_r);
          rate_r[dir] = up->face_flux(
            up, dir, idx_r, loc, loc_r, fluid_c, fluid_r, &flux_r[dir * num_comp_dir]
          );
        }
      }
    }
  }

  // A cell takes, in each direction, the larger of the rates of its two faces (its own lower
  // face and that of its upper neighbor); the rates of the directions add.
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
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
gkyl_dg_fluid_conf_flux_surf_release(struct gkyl_dg_fluid_conf_flux_surf *up)
{
  gkyl_wv_eqn_release(up->wv_eqn);
  if (up->geom) {
    gkyl_wave_geom_release(up->geom);
  }
  if (up->jacob_pos) {
    gkyl_array_release(up->jacob_pos);
  }
  if (up->face_frame) {
    gkyl_array_release(up->face_frame);
  }
  if (up->u_i) {
    gkyl_array_release(up->u_i);
  }
  if (up->alpha_surf) {
    gkyl_array_release(up->alpha_surf);
    gkyl_array_release(up->sgn_alpha_surf);
    gkyl_array_release(up->const_sgn_alpha);
  }
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_fluid_conf_flux_surf *
gkyl_dg_fluid_conf_flux_surf_cu_dev_inew(const struct gkyl_dg_fluid_conf_flux_surf_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_dg_fluid_conf_flux_surf_advance_cu(
  struct gkyl_dg_fluid_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *rate_surf, struct gkyl_array *cflrate,
  struct gkyl_array *conf_flux_surf
)
{
  assert(false);
}

#endif

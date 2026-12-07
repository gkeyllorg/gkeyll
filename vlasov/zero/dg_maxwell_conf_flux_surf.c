#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_maxwell_conf_flux_surf.h>
#include <gkyl_dg_maxwell_conf_flux_surf_priv.h>
#include <gkyl_util.h>

// Number of functions of the surface basis of a configuration-space basis (1 in 1x: the faces
// are points).
static int
maxwell_conf_flux_surf_num_surf_basis(const struct gkyl_basis *conf_basis)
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
gkyl_dg_maxwell_conf_flux_surf_num_comp(const struct gkyl_basis *conf_basis)
{
  return conf_basis->ndim * 8 * maxwell_conf_flux_surf_num_surf_basis(conf_basis);
}

// Set the members that do not depend on where the updater lives (declared in the private header).
void
maxwell_conf_flux_surf_setup(
  struct gkyl_dg_maxwell_conf_flux_surf *up, const struct gkyl_dg_maxwell_conf_flux_surf_inp *inp
)
{
  int cdim = inp->conf_basis->ndim;
  up->cdim = cdim;
  up->num_basis = inp->conf_basis->num_basis;
  up->num_surf_basis = maxwell_conf_flux_surf_num_surf_basis(inp->conf_basis);
  up->conf_range = *inp->conf_range;
  up->tau = inp->tau;
  assert(up->num_basis <= MAXWELL_FLUX_MAX_CONF_BASIS);
  assert(inp->wv_eqn->type == GKYL_EQN_MAXWELL);

  bool has_open = false;
  up->num_relax = 0;
  for (int e = 0; e < 2 * cdim; ++e) {
    int dir = e % cdim;
    enum gkyl_dg_maxwell_flux_bc bc = inp->bc[e];
    up->bc_flux[e] = bc != GKYL_DG_MAXWELL_FLUX_BC_NONE;
    for (int c = 0; c < 8; ++c) {
      up->ext_mirror[e][c] = 0.0;
      up->ext_held[e][c] = 0.0;
    }
    if (bc == GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX) {
      int r = up->num_relax;
      up->relax_dir[r] = dir;
      up->relax_sign[r] = e < cdim ? -1 : 1;
      if (e < cdim) {
        gkyl_range_shorten_from_above(&up->relax_skin[r], &up->conf_range, dir, 1);
      } else {
        gkyl_range_shorten_from_below(&up->relax_skin[r], &up->conf_range, dir, 1);
      }
      up->num_relax += 1;
    }
    if (bc == GKYL_DG_MAXWELL_FLUX_BC_OPEN || bc == GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX) {
      has_open = true;
      // Normal E, phi and normal B of the boundary cell; tangential E and B held; no psi.
      up->ext_mirror[e][dir] = 1.0;
      up->ext_mirror[e][6] = 1.0;
      up->ext_mirror[e][3 + dir] = 1.0;
      for (int t = 1; t < 3; ++t) {
        up->ext_held[e][(dir + t) % 3] = 1.0;
        up->ext_held[e][3 + (dir + t) % 3] = 1.0;
      }
    }
  }
  assert(!has_open || inp->held);

  double ones[MAXWELL_FLUX_MAX_CONF_BASIS];
  for (int k = 0; k < up->num_basis; ++k) {
    ones[k] = 1.0;
  }
  for (int d = 0; d < cdim; ++d) {
    inp->conf_basis->flip_odd_sign(d, ones, up->mirror_sign[d]);
  }
}

gkyl_dg_maxwell_conf_flux_surf *
gkyl_dg_maxwell_conf_flux_surf_inew(const struct gkyl_dg_maxwell_conf_flux_surf_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_maxwell_conf_flux_surf_cu_dev_inew(inp);
  }
#endif
  struct gkyl_dg_maxwell_conf_flux_surf *up = gkyl_malloc(sizeof(*up));

  maxwell_conf_flux_surf_setup(up, inp);
  up->use_gpu = false;
  maxwell_conf_flux_surf_set_kernels(up, inp->conf_basis->b_type, inp->conf_basis->poly_order);

  up->wv_eqn = gkyl_wv_eqn_acquire(inp->wv_eqn);
  up->geom = gkyl_wave_geom_acquire(inp->geom);
  up->jacob_pos = gkyl_array_acquire(inp->jacob_pos);
  up->held = inp->held ? gkyl_array_acquire(inp->held) : 0;

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host

  return up;
}

void
gkyl_dg_maxwell_conf_flux_surf_advance(
  struct gkyl_dg_maxwell_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, struct gkyl_array *conf_flux_surf
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(conf_flux_surf)) {
    return gkyl_dg_maxwell_conf_flux_surf_advance_cu(up, conf_range, em, conf_flux_surf);
  }
#endif
  int cdim = up->cdim;
  int num_comp_dir = 8 * up->num_surf_basis;
  int idx_l[GKYL_MAX_DIM], idx_r[GKYL_MAX_DIM];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);

  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *em_c = gkyl_array_cfetch(em, loc);
    const double *jacob_c = gkyl_array_cfetch(up->jacob_pos, loc);
    double *flux_c = gkyl_array_fetch(conf_flux_surf, loc);

    for (int dir = 0; dir < cdim; ++dir) {
      // Each cell owns the flux of its lower face in each direction: the interface flux with the
      // cell one index lower (a ghost cell on the lower edge), or the flux of a flux boundary
      // condition.
      gkyl_copy_int_arr(cdim, iter.idx, idx_l);
      idx_l[dir] = idx_l[dir] - 1;
      if (up->bc_flux[dir] && iter.idx[dir] == conf_range->lower[dir]) {
        maxwell_conf_flux_surf_boundary_face(
          up, dir, dir, -1, iter.idx, idx_l, em_c, &flux_c[dir * num_comp_dir]
        );
      } else {
        long loc_l = gkyl_range_idx(conf_range, idx_l);
        up->flux_surf[dir](
          up->wv_eqn, gkyl_wave_geom_get(up->geom, iter.idx), up->tau,
          gkyl_array_cfetch(up->jacob_pos, loc_l), jacob_c, gkyl_array_cfetch(em, loc_l), em_c,
          &flux_c[dir * num_comp_dir]
        );
      }

      // The flux of the upper face of the last cell of a direction is owned by the ghost cell
      // beyond it.
      if (iter.idx[dir] == conf_range->upper[dir]) {
        gkyl_copy_int_arr(cdim, iter.idx, idx_r);
        idx_r[dir] = idx_r[dir] + 1;
        long loc_r = gkyl_range_idx(conf_range, idx_r);
        double *flux_r = gkyl_array_fetch(conf_flux_surf, loc_r);
        if (up->bc_flux[dir + cdim]) {
          maxwell_conf_flux_surf_boundary_face(
            up, dir, dir + cdim, 1, iter.idx, idx_r, em_c, &flux_r[dir * num_comp_dir]
          );
        } else {
          up->flux_surf[dir](
            up->wv_eqn, gkyl_wave_geom_get(up->geom, idx_r), up->tau, jacob_c,
            gkyl_array_cfetch(up->jacob_pos, loc_r), em_c, gkyl_array_cfetch(em, loc_r),
            &flux_r[dir * num_comp_dir]
          );
        }
      }
    }
  }
}

void
gkyl_dg_maxwell_conf_flux_surf_relax_held(
  const struct gkyl_dg_maxwell_conf_flux_surf *up, double frac, const struct gkyl_array *em
)
{
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    return gkyl_dg_maxwell_conf_flux_surf_relax_held_cu(up, frac, em);
  }
#endif
  for (int r = 0; r < up->num_relax; ++r) {
    int dir = up->relax_dir[r];
    const struct gkyl_range *skin_range = &up->relax_skin[r];
    int idx_ghost[GKYL_MAX_DIM];
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, skin_range);
    while (gkyl_range_iter_next(&iter)) {
      gkyl_copy_int_arr(up->cdim, iter.idx, idx_ghost);
      idx_ghost[dir] += up->relax_sign[r];
      maxwell_conf_flux_surf_relax_cell(
        up, dir, frac, gkyl_array_cfetch(em, gkyl_range_idx(skin_range, iter.idx)),
        gkyl_array_fetch(up->held, gkyl_range_idx(skin_range, idx_ghost))
      );
    }
  }
}

void
gkyl_dg_maxwell_conf_flux_surf_release(struct gkyl_dg_maxwell_conf_flux_surf *up)
{
  gkyl_wv_eqn_release(up->wv_eqn);
  gkyl_wave_geom_release(up->geom);
  gkyl_array_release(up->jacob_pos);
  if (up->held) {
    gkyl_array_release(up->held);
  }
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_maxwell_conf_flux_surf *
gkyl_dg_maxwell_conf_flux_surf_cu_dev_inew(const struct gkyl_dg_maxwell_conf_flux_surf_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_dg_maxwell_conf_flux_surf_advance_cu(
  struct gkyl_dg_maxwell_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, struct gkyl_array *conf_flux_surf
)
{
  assert(false);
}

void
gkyl_dg_maxwell_conf_flux_surf_relax_held_cu(
  const struct gkyl_dg_maxwell_conf_flux_surf *up, double frac, const struct gkyl_array *em
)
{
  assert(false);
}

#endif

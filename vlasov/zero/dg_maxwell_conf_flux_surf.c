#include <assert.h>
#include <math.h>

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

struct gkyl_array *
maxwell_conf_flux_surf_faces_new(const struct gkyl_dg_maxwell_conf_flux_surf_inp *inp)
{
  const struct gkyl_dg_metric_records *rec = inp->records;
  const struct gkyl_array *frames = rec->face;
  int num_rec = inp->conf_basis->ndim * rec->num_face_rec;
  size_t esz = num_rec * sizeof(struct gkyl_maxwell_frame_face);
  if (inp->use_gpu) {
    struct gkyl_array *faces = gkyl_array_cu_dev_new(GKYL_USER, esz, frames->size);
    maxwell_conf_flux_surf_prepare_faces_cu(inp->chi, inp->gamma, rec, faces);
    return faces;
  }
  struct gkyl_array *faces = gkyl_array_new(GKYL_USER, esz, frames->size);
  for (long loc = 0; loc < frames->size; ++loc) {
    for (int r = 0; r < num_rec; ++r) {
      maxwell_conf_flux_surf_prepare_face(
        inp->chi, inp->gamma, frames, rec->face_map, rec->num_face_rec, rec->map_stride,
        rec->num_face_map_rec, faces, loc, r
      );
    }
  }
  return faces;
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
  for (int d = 0; d < cdim; ++d) {
    up->dx[d] = inp->conf_grid->dx[d];
  }
  assert(up->num_basis <= MAXWELL_FLUX_MAX_CONF_BASIS);

  // The default Riemann solver is the Roe flux; the flux boundary conditions take the Roe flux
  // with tau = 1.
  enum gkyl_maxwell_frame_rp rp_type =
    inp->rp_type == GKYL_MAXWELL_FRAME_RP_DEFAULT ? GKYL_MAXWELL_FRAME_RP_ROE : inp->rp_type;
  gkyl_maxwell_inp params = {
    .rp_type = rp_type,
    .tau = inp->tau,
    .c = inp->c,
    .chi = inp->chi,
    .gamma = inp->gamma,
  };
  up->params = params;
  up->params_bc = up->params;
  up->params_bc.rp_type = GKYL_MAXWELL_FRAME_RP_ROE;
  up->params_bc.tau = 1.0;

  assert(inp->records->cdim == cdim);
  up->stride = inp->records->stride;
  up->num_face_rec = inp->records->num_face_rec;
  up->map_stride = inp->records->map_stride;
  up->num_face_map_rec = inp->records->num_face_map_rec;

  bool has_open = false;
  up->has_pole = false;
  up->num_relax = 0;
  // Signs of the components of the reflection of a wall in the frame of the face, [D^(n), D^(1),
  // D^(2), B^(n), B^(1), B^(2), phi, psi]: those of the mirror image of the ghost-cell walls
  // (gkyl_bc_basic).
  const double pec_sign[8] = {1.0, -1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0};
  const double sym_sign[8] = {-1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0};
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    up->pole[e] = false;
    up->wall[e] = false;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    int dir = e % cdim;
    enum gkyl_dg_maxwell_flux_bc bc = inp->bc[e];
    up->bc_flux[e] = bc != GKYL_DG_MAXWELL_FLUX_BC_NONE;
    up->pole[e] = bc == GKYL_DG_MAXWELL_FLUX_BC_THETA_POLE;
    up->has_pole = up->has_pole || up->pole[e];
    bool is_pec = bc == GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL;
    up->wall[e] = is_pec || bc == GKYL_DG_MAXWELL_FLUX_BC_SYM_WALL;
    for (int c = 0; c < 8; ++c) {
      up->ext_mirror[e][c] = 0.0;
      up->ext_held[e][c] = 0.0;
      up->wall_sign[e][c] = is_pec ? pec_sign[c] : sym_sign[c];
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

  // Parameters and geometry of the theta-pole faces.
  gkyl_dg_gr_maxwell_inp pole_params = {
    .chi = inp->chi,
    .gamma = inp->gamma,
    .K_phi = 0.0,
    .K_psi = 0.0,
  };
  up->pole_params = pole_params;
  const struct gkyl_surf_and_vol_node_arrays *pole_geom[5] = {
    inp->lapse, inp->shift, inp->h_ij, inp->h_ij_inv, inp->det_h
  };
  for (int d = 0; d < GKYL_MAX_CDIM; ++d) {
    for (int g = 0; g < 5; ++g) {
      up->pole_surf[d][g] = 0;
    }
  }
  up->pole_det_h_vol = 0;
  if (up->has_pole) {
    for (int g = 0; g < 5; ++g) {
      assert(pole_geom[g]);
      const struct gkyl_array *surf[3] = {
        pole_geom[g]->nodal_arr_surf_x, pole_geom[g]->nodal_arr_surf_y,
        pole_geom[g]->nodal_arr_surf_z
      };
      for (int d = 0; d < cdim; ++d) {
        up->pole_surf[d][g] = gkyl_array_acquire(surf[d]);
      }
    }
    up->pole_det_h_vol = gkyl_array_acquire(inp->det_h->nodal_arr_vol);
  }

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

  up->face = maxwell_conf_flux_surf_faces_new(inp);
  up->face_map = gkyl_array_acquire(inp->records->face_map);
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
  const struct gkyl_array *em, struct gkyl_array *rate_surf, struct gkyl_array *cflrate,
  struct gkyl_array *conf_flux_surf
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(conf_flux_surf)) {
    return gkyl_dg_maxwell_conf_flux_surf_advance_cu(
      up, conf_range, em, rate_surf, cflrate, conf_flux_surf
    );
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
    double *rate_c = gkyl_array_fetch(rate_surf, loc);
    double *flux_c = gkyl_array_fetch(conf_flux_surf, loc);

    for (int dir = 0; dir < cdim; ++dir) {
      // Each cell owns the flux of its lower face in each direction: the interface flux with the
      // cell one index lower (a ghost cell on the lower edge), or the flux of a flux boundary
      // condition.
      gkyl_copy_int_arr(cdim, iter.idx, idx_l);
      idx_l[dir] = idx_l[dir] - 1;
      if (up->bc_flux[dir] && iter.idx[dir] == conf_range->lower[dir]) {
        rate_c[dir] = maxwell_conf_flux_surf_boundary_face(
          up, dir, dir, -1, iter.idx, idx_l, em_c, &flux_c[dir * num_comp_dir]
        );
      } else {
        long loc_l = gkyl_range_idx(conf_range, idx_l);
        rate_c[dir] = up->flux_surf[dir](
          &up->params, up->dx, gkyl_array_cfetch(up->jacob_pos, loc_l), jacob_c,
          maxwell_conf_flux_surf_faces(up, dir, loc), up->stride,
          maxwell_conf_flux_surf_face_map(up, dir, loc), up->map_stride,
          gkyl_array_cfetch(em, loc_l), em_c, &flux_c[dir * num_comp_dir]
        );
      }

      // The flux of the upper face of the last cell of a direction is owned by the ghost cell
      // beyond it.
      if (iter.idx[dir] == conf_range->upper[dir]) {
        gkyl_copy_int_arr(cdim, iter.idx, idx_r);
        idx_r[dir] = idx_r[dir] + 1;
        long loc_r = gkyl_range_idx(conf_range, idx_r);
        double *rate_r = gkyl_array_fetch(rate_surf, loc_r);
        double *flux_r = gkyl_array_fetch(conf_flux_surf, loc_r);
        if (up->bc_flux[dir + cdim]) {
          rate_r[dir] = maxwell_conf_flux_surf_boundary_face(
            up, dir, dir + cdim, 1, iter.idx, idx_r, em_c, &flux_r[dir * num_comp_dir]
          );
        } else {
          rate_r[dir] = up->flux_surf[dir](
            &up->params, up->dx, jacob_c, gkyl_array_cfetch(up->jacob_pos, loc_r),
            maxwell_conf_flux_surf_faces(up, dir, loc_r), up->stride,
            maxwell_conf_flux_surf_face_map(up, dir, loc_r), up->map_stride, em_c,
            gkyl_array_cfetch(em, loc_r), &flux_r[dir * num_comp_dir]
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
      gkyl_copy_int_arr(cdim, iter.idx, idx_r);
      idx_r[dir] = idx_r[dir] + 1;
      const double *rate_up = gkyl_array_cfetch(rate_surf, gkyl_range_idx(conf_range, idx_r));
      cflrate_c[0] += fmax(rate_lo[dir], rate_up[dir]);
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
  gkyl_array_release(up->face);
  gkyl_array_release(up->face_map);
  gkyl_array_release(up->jacob_pos);
  if (up->held) {
    gkyl_array_release(up->held);
  }
  if (up->has_pole) {
    for (int d = 0; d < up->cdim; ++d) {
      for (int g = 0; g < 5; ++g) {
        gkyl_array_release(up->pole_surf[d][g]);
      }
    }
    gkyl_array_release(up->pole_det_h_vol);
  }
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

void
maxwell_conf_flux_surf_prepare_faces_cu(
  double e_fact, double b_fact, const struct gkyl_dg_metric_records *records,
  struct gkyl_array *faces
)
{
  assert(false);
}

struct gkyl_dg_maxwell_conf_flux_surf *
gkyl_dg_maxwell_conf_flux_surf_cu_dev_inew(const struct gkyl_dg_maxwell_conf_flux_surf_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_dg_maxwell_conf_flux_surf_advance_cu(
  struct gkyl_dg_maxwell_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, struct gkyl_array *rate_surf, struct gkyl_array *cflrate,
  struct gkyl_array *conf_flux_surf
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

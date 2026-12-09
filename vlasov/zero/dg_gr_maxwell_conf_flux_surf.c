#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_gr_maxwell_conf_flux_surf.h>
#include <gkyl_dg_gr_maxwell_conf_flux_surf_priv.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes_priv.h>
#include <gkyl_util.h>

// Host array of the values at the surface nodes of the faces of direction dir.
static const struct gkyl_array *
conf_flux_surf_nodes_host(const struct gkyl_surf_and_vol_node_arrays *arr, int dir)
{
  return dir == 0 ? arr->nodal_arr_surf_x_host :
                    (dir == 1 ? arr->nodal_arr_surf_y_host : arr->nodal_arr_surf_z_host);
}

void
conf_flux_surf_face_frames(
  int cdim, int num_surf_nodes, const struct gkyl_range *range,
  const struct gkyl_surf_and_vol_node_arrays *lapse,
  const struct gkyl_surf_and_vol_node_arrays *shift,
  const struct gkyl_surf_and_vol_node_arrays *h_ij, struct gkyl_array *face_frame
)
{
  // Flat unit normal and tangents of the faces of each direction (right-handed, cyclic).
  const double flat[3][3][3] = {
    {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
    {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}},
    {{0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}
  };
  // Components of the metric node arrays (upper triangle).
  const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    struct gkyl_gr_face_frame *frame = gkyl_array_fetch(face_frame, loc);
    for (int dir = 0; dir < cdim; ++dir) {
      const double *lapse_n = gkyl_array_cfetch(conf_flux_surf_nodes_host(lapse, dir), loc);
      const double *shift_n = gkyl_array_cfetch(conf_flux_surf_nodes_host(shift, dir), loc);
      const double *h_ij_n = gkyl_array_cfetch(conf_flux_surf_nodes_host(h_ij, dir), loc);
      for (int n = 0; n < num_surf_nodes; ++n) {
        struct gkyl_gr_metric_point mp = {0};
        mp.lapse = lapse_n[n];
        for (int i = 0; i < 3; ++i) {
          mp.shift[i] = shift_n[i * num_surf_nodes + n];
        }
        for (int c = 0; c < 6; ++c) {
          int i = comp[c][0], j = comp[c][1];
          mp.metric[i][j] = mp.metric[j][i] = h_ij_n[c * num_surf_nodes + n];
        }
        gkyl_gr_metric_point_face_frame(
          &mp, flat[dir][0], flat[dir][1], flat[dir][2], &frame[dir * num_surf_nodes + n]
        );
      }
    }
  }
}

gkyl_dg_gr_maxwell_conf_flux_surf *
gkyl_dg_gr_maxwell_conf_flux_surf_inew(const struct gkyl_dg_gr_maxwell_conf_flux_surf_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_gr_maxwell_conf_flux_surf_cu_dev_inew(inp);
  }
#endif
  struct gkyl_dg_gr_maxwell_conf_flux_surf *up = gkyl_malloc(sizeof(*up));

  int cdim = inp->conf_basis->ndim;
  int poly_order = inp->conf_basis->poly_order;

  up->cdim = cdim;
  // Position map: acquired for lifetime safety; jacob_pos borrowed (extended
  // conf range; per-cell constant blocks).
  assert(inp->pos_map);
  up->pos_map = gkyl_vlasov_position_map_acquire(inp->pos_map);
  up->jacob_pos = inp->pos_map->jacob_pos;
  up->use_gpu = inp->use_gpu;
  up->conf_grid = *inp->conf_grid;
  up->gr_maxwell_data.chi = inp->chi;
  up->gr_maxwell_data.gamma = inp->gamma;
  up->gr_maxwell_data.K_phi = 0.0;
  up->gr_maxwell_data.K_psi = 0.0;
  up->gr_maxwell_data.rp_type =
    inp->rp_type == GKYL_MAXWELL_FRAME_RP_DEFAULT ? GKYL_MAXWELL_FRAME_RP_LAX : inp->rp_type;

  switch (inp->conf_basis->b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      // Kernels of the numerical flux in the frame of the faces.
      up->flux_surf[0] = ser_gr_maxwell_flux_surf_x_kernels[cdim - 1].kernels[poly_order];
      up->flux_surf[1] = ser_gr_maxwell_flux_surf_y_kernels[cdim - 1].kernels[poly_order];
      up->flux_surf[2] = ser_gr_maxwell_flux_surf_z_kernels[cdim - 1].kernels[poly_order];
      // Kernels to compute the lax flux using the maximum eigenvalue and the left and right fluxes.
      up->lax_flux[0] = ser_lax_flux_x_kernels[cdim - 1].kernels[poly_order];
      up->lax_flux[1] = ser_lax_flux_y_kernels[cdim - 1].kernels[poly_order];
      up->lax_flux[2] = ser_lax_flux_z_kernels[cdim - 1].kernels[poly_order];

      // Kernels to compute the maximum of the eigenvalues and isolate the fluxes E^i, H^i.
      up->dg_gr_maxwell_alpha_quad[0] =
        ser_dg_gr_maxwell_alpha_quad_x_kernels[cdim - 1].kernels[poly_order];
      up->dg_gr_maxwell_alpha_quad[1] =
        ser_dg_gr_maxwell_alpha_quad_y_kernels[cdim - 1].kernels[poly_order];
      up->dg_gr_maxwell_alpha_quad[2] =
        ser_dg_gr_maxwell_alpha_quad_z_kernels[cdim - 1].kernels[poly_order];

      break;

    case GKYL_BASIS_MODAL_TENSOR:
      // Kernels of the numerical flux in the frame of the faces.
      up->flux_surf[0] = ten_gr_maxwell_flux_surf_x_kernels[cdim - 1].kernels[poly_order];
      up->flux_surf[1] = ten_gr_maxwell_flux_surf_y_kernels[cdim - 1].kernels[poly_order];
      up->flux_surf[2] = ten_gr_maxwell_flux_surf_z_kernels[cdim - 1].kernels[poly_order];
      // Kernels to compute the lax flux using the maximum eigenvalue and the left and right fluxes.
      up->lax_flux[0] = ten_lax_flux_x_kernels[cdim - 1].kernels[poly_order];
      up->lax_flux[1] = ten_lax_flux_y_kernels[cdim - 1].kernels[poly_order];
      up->lax_flux[2] = ten_lax_flux_z_kernels[cdim - 1].kernels[poly_order];

      // Kernels to compute the maximum of the eigenvalues and isolate the fluxes E^i, H^i.
      up->dg_gr_maxwell_alpha_quad[0] =
        ten_dg_gr_maxwell_alpha_quad_x_kernels[cdim - 1].kernels[poly_order];
      up->dg_gr_maxwell_alpha_quad[1] =
        ten_dg_gr_maxwell_alpha_quad_y_kernels[cdim - 1].kernels[poly_order];
      up->dg_gr_maxwell_alpha_quad[2] =
        ten_dg_gr_maxwell_alpha_quad_z_kernels[cdim - 1].kernels[poly_order];

      break;

    default:
      assert(false);
      break;
  }
  // Set assembly functions for computing fluxes.
  up->conf_flux_surf = conf_flux_surf_kernels[cdim - 1].kernels[poly_order];

  // Set the theta direction pole bc flags
  for (int i = 0; i < cdim; ++i) {
    up->theta_pole_lo[i] = inp->theta_pole_lo[i];
    up->theta_pole_up[i] = inp->theta_pole_up[i];
  }
  // Reflection signs of the basis functions, for the state beyond a theta-pole face.
  conf_flux_surf_set_mirror_sign(up, inp->conf_basis);

  // Frames of the faces.
  up->num_surf_nodes = (int)pow(poly_order + 1, cdim - 1);
  up->face_frame = gkyl_array_new(
    GKYL_USER, cdim * up->num_surf_nodes * sizeof(struct gkyl_gr_face_frame),
    inp->conf_range_ext->volume
  );
  conf_flux_surf_face_frames(
    cdim, up->num_surf_nodes, inp->conf_range_ext, inp->lapse, inp->shift, inp->h_ij, up->face_frame
  );

  // ensure non-NULL pointers
  for (int i = 0; i < cdim; ++i) {
    assert(up->flux_surf[i]);
    assert(up->lax_flux[i]);
    assert(up->dg_gr_maxwell_alpha_quad[i]);
  }

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host

  return up;
}

void
gkyl_dg_gr_maxwell_conf_flux_surf_advance(
  struct gkyl_dg_gr_maxwell_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *conf_range_ext, const struct gkyl_surf_and_vol_node_arrays *lapse,
  const struct gkyl_surf_and_vol_node_arrays *shift,
  const struct gkyl_surf_and_vol_node_arrays *h_ij,
  const struct gkyl_surf_and_vol_node_arrays *h_ij_inv,
  const struct gkyl_surf_and_vol_node_arrays *det_h, const struct gkyl_array *field_con,
  const struct gkyl_array *field_no_J_con, struct gkyl_array *rate_surf, struct gkyl_array *cflrate,
  struct gkyl_array *conf_flux_surf
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(conf_flux_surf)) {
    return gkyl_dg_gr_maxwell_conf_flux_surf_advance_cu(
      up, conf_range, conf_range_ext, lapse, shift, h_ij, h_ij_inv, det_h, field_con,
      field_no_J_con, rate_surf, cflrate, conf_flux_surf
    );
  }
#endif
  int cdim = up->cdim;
  int idx[GKYL_MAX_DIM], idx_l[GKYL_MAX_DIM], idx_r[GKYL_MAX_DIM];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);

  while (gkyl_range_iter_next(&iter)) {
    gkyl_copy_int_arr(cdim, iter.idx, idx);
    long cidx = gkyl_range_idx(conf_range, idx);

    // Grab the cell center location for NC bracket calculation
    double xcC[GKYL_MAX_DIM], xcR[GKYL_MAX_DIM];
    gkyl_rect_grid_cell_center(&up->conf_grid, idx, xcC);

    const double *field_no_J_con_c = gkyl_array_cfetch(field_no_J_con, cidx);
    const double *field_con_c = gkyl_array_cfetch(field_con, cidx);
    double *rate_surf_d = gkyl_array_fetch(rate_surf, cidx);
    double *flux = gkyl_array_fetch(conf_flux_surf, cidx);
    // Frames of the lower faces of this cell.
    const struct gkyl_gr_face_frame *frame_c = gkyl_array_cfetch(up->face_frame, cidx);

    // Each cell owns *lower* fluxes in each configuration-space direction.
    // So we need the field in our current cell, and the cell
    // one index lower in each direction. If we are at the lower configuration-space
    // edge, we call ghost cells
    for (int dir = 0; dir < cdim; ++dir) {
      // Select the geometry elements based on direction
      const double *lapse_d = 0;
      const double *shift_d = 0;
      const double *h_ij_d = 0;
      const double *h_ij_inv_d = 0;
      const double *det_h_d = 0;

      if (dir == 0) {
        lapse_d = gkyl_array_cfetch(lapse->nodal_arr_surf_x, cidx);
        shift_d = gkyl_array_cfetch(shift->nodal_arr_surf_x, cidx);
        h_ij_d = gkyl_array_cfetch(h_ij->nodal_arr_surf_x, cidx);
        h_ij_inv_d = gkyl_array_cfetch(h_ij_inv->nodal_arr_surf_x, cidx);
        det_h_d = gkyl_array_cfetch(det_h->nodal_arr_surf_x, cidx);
      } else if (dir == 1) {
        lapse_d = gkyl_array_cfetch(lapse->nodal_arr_surf_y, cidx);
        shift_d = gkyl_array_cfetch(shift->nodal_arr_surf_y, cidx);
        h_ij_d = gkyl_array_cfetch(h_ij->nodal_arr_surf_y, cidx);
        h_ij_inv_d = gkyl_array_cfetch(h_ij_inv->nodal_arr_surf_y, cidx);
        det_h_d = gkyl_array_cfetch(det_h->nodal_arr_surf_y, cidx);
      } else {
        lapse_d = gkyl_array_cfetch(lapse->nodal_arr_surf_z, cidx);
        shift_d = gkyl_array_cfetch(shift->nodal_arr_surf_z, cidx);
        h_ij_d = gkyl_array_cfetch(h_ij->nodal_arr_surf_z, cidx);
        h_ij_inv_d = gkyl_array_cfetch(h_ij_inv->nodal_arr_surf_z, cidx);
        det_h_d = gkyl_array_cfetch(det_h->nodal_arr_surf_z, cidx);
      }

      // Create an index for the left cell (which may be a ghost cell)
      gkyl_copy_int_arr(cdim, iter.idx, idx_l);
      idx_l[dir] = idx_l[dir] - 1;
      long cidx_l = gkyl_range_idx(conf_range, idx_l);
      const double *field_no_J_con_l = gkyl_array_cfetch(field_no_J_con, cidx_l);
      const double *field_con_l = gkyl_array_cfetch(field_con, cidx_l);
      // Per-side position-map Jacobians (cell constants; jump at the interface).
      const double *jacob_pos_l = gkyl_array_cfetch(up->jacob_pos, cidx_l);
      const double *jacob_pos_c = gkyl_array_cfetch(up->jacob_pos, cidx);

      // Lower-face flux; the face is a theta pole only on the global lower edge
      // (theta_pole_lo is already false for ranks not touching it). The flux through a pole is
      // a boundary flux: the state beyond the face is the reflection of this cell, built here,
      // and not the ghost cell.
      int theta_pole = idx[dir] == conf_range->lower[dir] && up->theta_pole_lo[dir];
      double field_con_m[8 * GR_MAXWELL_MAX_CONF_BASIS];
      double field_no_J_con_m[8 * GR_MAXWELL_MAX_CONF_BASIS];
      if (theta_pole) {
        conf_flux_surf_theta_pole_mirror(up, dir, field_con_c, field_con_m);
        conf_flux_surf_theta_pole_mirror(up, dir, field_no_J_con_c, field_no_J_con_m);
        field_con_l = field_con_m;
        field_no_J_con_l = field_no_J_con_m;
      }

      rate_surf_d[dir] = conf_flux_surf_face(
        up, dir, xcC, up->conf_grid.dx, theta_pole, jacob_pos_l, jacob_pos_c, lapse_d, shift_d,
        h_ij_d, h_ij_inv_d, det_h_d, frame_c + dir * up->num_surf_nodes, field_con_l, field_con_c,
        field_no_J_con_l, field_no_J_con_c, flux
      );

      // If at the right boundary compute flux owned by the point in the ghost cell
      if (idx[dir] == conf_range->upper[dir]) {
        // Index the right cell (ghost cell)
        gkyl_copy_int_arr(cdim, iter.idx, idx_r);
        idx_r[dir] = idx_r[dir] + 1;
        long cidx_r = gkyl_range_idx(conf_range_ext, idx_r);

        const double *field_no_J_con_r = gkyl_array_cfetch(field_no_J_con, cidx_r);
        const double *field_con_r = gkyl_array_cfetch(field_con, cidx_r);
        double *flux_r = gkyl_array_fetch(conf_flux_surf, cidx_r);
        double *rate_surf_r = gkyl_array_fetch(rate_surf, cidx_r);
        const struct gkyl_gr_face_frame *frame_r = gkyl_array_cfetch(up->face_frame, cidx_r);

        // Grab the geometry information at the right interface surface
        if (dir == 0) {
          lapse_d = gkyl_array_cfetch(lapse->nodal_arr_surf_x, cidx_r);
          shift_d = gkyl_array_cfetch(shift->nodal_arr_surf_x, cidx_r);
          h_ij_d = gkyl_array_cfetch(h_ij->nodal_arr_surf_x, cidx_r);
          h_ij_inv_d = gkyl_array_cfetch(h_ij_inv->nodal_arr_surf_x, cidx_r);
          det_h_d = gkyl_array_cfetch(det_h->nodal_arr_surf_x, cidx_r);
        } else if (dir == 1) {
          lapse_d = gkyl_array_cfetch(lapse->nodal_arr_surf_y, cidx_r);
          shift_d = gkyl_array_cfetch(shift->nodal_arr_surf_y, cidx_r);
          h_ij_d = gkyl_array_cfetch(h_ij->nodal_arr_surf_y, cidx_r);
          h_ij_inv_d = gkyl_array_cfetch(h_ij_inv->nodal_arr_surf_y, cidx_r);
          det_h_d = gkyl_array_cfetch(det_h->nodal_arr_surf_y, cidx_r);
        } else {
          lapse_d = gkyl_array_cfetch(lapse->nodal_arr_surf_z, cidx_r);
          shift_d = gkyl_array_cfetch(shift->nodal_arr_surf_z, cidx_r);
          h_ij_d = gkyl_array_cfetch(h_ij->nodal_arr_surf_z, cidx_r);
          h_ij_inv_d = gkyl_array_cfetch(h_ij_inv->nodal_arr_surf_z, cidx_r);
          det_h_d = gkyl_array_cfetch(det_h->nodal_arr_surf_z, cidx_r);
        }

        // Upper-face flux (owned by the ghost cell): a theta pole only on the
        // global upper edge, independent of whether the lower face was one. As on the lower
        // edge, the state beyond a pole is the reflection of this cell.
        theta_pole = up->theta_pole_up[dir];
        if (theta_pole) {
          conf_flux_surf_theta_pole_mirror(up, dir, field_con_c, field_con_m);
          conf_flux_surf_theta_pole_mirror(up, dir, field_no_J_con_c, field_no_J_con_m);
          field_con_r = field_con_m;
          field_no_J_con_r = field_no_J_con_m;
        }

        gkyl_rect_grid_cell_center(&up->conf_grid, idx_r, xcR);
        // Ghost-owned flux: the current cell is the l side, the ghost the r side.
        const double *jacob_pos_r = gkyl_array_cfetch(up->jacob_pos, cidx_r);
        rate_surf_r[dir] = conf_flux_surf_face(
          up, dir, xcR, up->conf_grid.dx, theta_pole, jacob_pos_c, jacob_pos_r, lapse_d, shift_d,
          h_ij_d, h_ij_inv_d, det_h_d, frame_r + dir * up->num_surf_nodes, field_con_c, field_con_r,
          field_no_J_con_c, field_no_J_con_r, flux_r
        );
      }
    }
  }

  // A cell takes, in each direction, the larger of the rates of its two faces (its own lower
  // face and that of its upper neighbor); the rates of the directions add.
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range_ext, iter.idx);
    const double *rate_lo = gkyl_array_cfetch(rate_surf, loc);
    double *cflrate_d = gkyl_array_fetch(cflrate, loc);
    for (int dir = 0; dir < cdim; ++dir) {
      gkyl_copy_int_arr(cdim, iter.idx, idx_r);
      idx_r[dir] = idx_r[dir] + 1;
      const double *rate_up = gkyl_array_cfetch(rate_surf, gkyl_range_idx(conf_range_ext, idx_r));
      cflrate_d[0] += fmax(rate_lo[dir], rate_up[dir]);
    }
  }
}

void
gkyl_dg_gr_maxwell_conf_flux_surf_release(struct gkyl_dg_gr_maxwell_conf_flux_surf *up)
{
  gkyl_vlasov_position_map_release(up->pos_map);
  gkyl_array_release(up->face_frame);
  // Release memory associated with this updater.
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    gkyl_cu_free(up->on_dev);
  }
#endif
  gkyl_free(up);
}

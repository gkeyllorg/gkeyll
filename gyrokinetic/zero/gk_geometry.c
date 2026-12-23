#include <gkyl_range.h>
#include <gkyl_alloc.h>
#include <gkyl_rect_grid.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_rio.h>
#include <gkyl_math.h>
#include <gkyl_basis.h>
#include <gkyl_deflate_geo.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gen_miller_eqdsk_priv.h>
#include <gkyl_util.h>
#include <gkyl_gk_geometry_priv.h>
#include <gkyl_nodal_ops.h>
#include <gkyl_alloc_flags_priv.h>
#include <assert.h>
#include <float.h>
#include <ctype.h>

void
gk_geometry_set_position_map_bmag(struct gkyl_gk_geometry_inp *inp, struct gk_geometry *geo_3d)
{
  // Gather on the simulation grid, including when it is a slice of the 3D geometry.
  struct gk_geometry *geo = inp->grid.ndim < 3 ? gkyl_gk_geometry_deflate(geo_3d, inp) :
                                                 gkyl_gk_geometry_acquire(geo_3d);
  // The numerical inverse needs a field continuous across cell faces.
  struct gkyl_array *bmag =
    inp->position_map->id == GKYL_PMAP_CONSTANT_DB_NUMERIC ? geo->geo_corn.bmag : geo->geo_int.bmag;
  gkyl_position_map_set_bmag(inp->position_map, inp->comm, bmag);
  gkyl_gk_geometry_release(geo);
}

struct gk_geometry *
gkyl_gk_geometry_new(
  struct gk_geometry *geo_host, struct gkyl_gk_geometry_inp *geometry_inp, bool use_gpu
)
{
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    return gkyl_gk_geometry_cu_dev_new(geo_host, geometry_inp);
  }
#endif

  struct gk_geometry *up = gkyl_malloc(sizeof(struct gk_geometry));
  up->world_dim = geometry_inp->grid.ndim;
  up->write_diagnostics = geometry_inp->write_diagnostics;
  // A CPU allocation is empty; geo_host is only used for a device copy.
  up->xpoint_diagnostic = NULL;
  up->theta_arc_diagnostic = NULL;
  up->geometry_id = geometry_inp->geometry_id;
  up->basis = geometry_inp->basis;
  up->local = geometry_inp->local;
  up->local_ext = geometry_inp->local_ext;
  up->global = geometry_inp->global;
  up->global_ext = geometry_inp->global_ext;
  up->grid = geometry_inp->grid;
  gk_geometry_set_nodal_ranges(up);
  up->has_dxdz_grad = false;

  for (int d = 0; d < 3; d++) {
    up->is_periodic[d] = geometry_inp->geo_is_periodic[d];
  }
  up->has_LCFS = geometry_inp->has_LCFS;
  if (up->has_LCFS) {
    up->x_LCFS = geometry_inp->x_LCFS;
    // Check that the split happens within the domain.
    assert((up->grid.lower[0] <= up->x_LCFS) && (up->x_LCFS <= up->grid.upper[0]));
    // Check that the split happens at a cell boundary;
    double needint = (up->x_LCFS - up->grid.lower[0]) / up->grid.dx[0];
    double rem_floor = fabs(needint - floor(needint));
    double rem_ceil = fabs(needint - ceil(needint));
    if (rem_floor < 1.0e-12) {
      up->idx_LCFS_lo = (int)floor(needint);
    } else if (rem_ceil < 1.0e-12) {
      up->idx_LCFS_lo = (int)ceil(needint);
    } else {
      fprintf(stderr, "x_LCFS = %.9e must be at a cell boundary.\n", up->x_LCFS);
      assert(false);
    }
  }

  if (up->grid.ndim > 1) {
    gkyl_cart_modal_serendip(&up->surf_basis, up->grid.ndim - 1, up->basis.poly_order);
  } else {
    gkyl_cart_modal_serendip(&up->surf_basis, 1, 0);
  }
  up->num_surf_basis = up->surf_basis.num_basis;

  gk_geometry_corn_alloc_expansions(up);
  gk_geometry_corn_alloc_nodal(up);
  gk_geometry_int_alloc_expansions(up);
  gk_geometry_int_alloc_nodal(up);
  for (int dir = 0; dir < up->grid.ndim; ++dir) {
    gk_geometry_surf_alloc_expansions(up, dir);
    gk_geometry_surf_alloc_nodal(up, dir);
  }

  // Store metadata for I/O.
  if (up->geometry_id == GKYL_GEOMETRY_TOKAMAK) {
    struct gkyl_msgpack_map_elem io_meta_basic[] = {
      {.key = "geometry_type", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = up->geometry_id},
      {
        .key = "geqdsk_sign_convention",
        .elem_type = GKYL_MP_UNSIGNED_INT,
        .uval = up->geqdsk_sign_convention,
      },
      {.key = "half_domain", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = up->half_domain},
    };
    up->io_meta_basic_len = sizeof(io_meta_basic) / sizeof(io_meta_basic[0]);
    up->io_meta_basic = gkyl_msgpack_map_elem_clone(up->io_meta_basic_len, io_meta_basic);
  } else if (up->geometry_id == GKYL_GEOMETRY_MIRROR) {
    struct gkyl_msgpack_map_elem io_meta_basic[] = {
      {.key = "geometry_type", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = up->geometry_id},
      {
        .key = "geqdsk_sign_convention",
        .elem_type = GKYL_MP_UNSIGNED_INT,
        .uval = up->geqdsk_sign_convention,
      },
    };
    up->io_meta_basic_len = sizeof(io_meta_basic) / sizeof(io_meta_basic[0]);
    up->io_meta_basic = gkyl_msgpack_map_elem_clone(up->io_meta_basic_len, io_meta_basic);
  } else {
    struct gkyl_msgpack_map_elem io_meta_basic[] = {
      {.key = "geometry_type", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = up->geometry_id},
    };
    up->io_meta_basic_len = sizeof(io_meta_basic) / sizeof(io_meta_basic[0]);
    up->io_meta_basic = gkyl_msgpack_map_elem_clone(up->io_meta_basic_len, io_meta_basic);
  }

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->ref_count = gkyl_ref_count_init(gkyl_gk_geometry_free);
  up->on_dev = up; // CPU eqn obj points to itself

  return up;
}

void
gkyl_gk_geometry_reset_io_meta(struct gk_geometry *up)
{
  gkyl_msgpack_map_elem_set_uint(
    up->io_meta_basic_len, up->io_meta_basic, "geometry_type", up->geometry_id
  );

  if (up->geometry_id == GKYL_GEOMETRY_TOKAMAK || up->geometry_id == GKYL_GEOMETRY_MIRROR) {
    if (gkyl_msgpack_map_elem_has_key(
          up->io_meta_basic_len, up->io_meta_basic, "geqdsk_sign_convention"
        )) {
      // Element list has this key. Update its value.
      gkyl_msgpack_map_elem_set_uint(
        up->io_meta_basic_len, up->io_meta_basic, "geqdsk_sign_convention",
        up->geqdsk_sign_convention
      );
    } else {
      // Element list doesn't have this key. Create a new list with it.
      struct gkyl_msgpack_map_elem io_meta_basic_new[] = {
        {
          .key = "geqdsk_sign_convention",
          .elem_type = GKYL_MP_UNSIGNED_INT,
          .uval = up->geqdsk_sign_convention,
        },
      };
      int io_meta_basic_new_len = sizeof(io_meta_basic_new) / sizeof(io_meta_basic_new[0]);

      struct gkyl_msgpack_map_elem *io_meta_basic_buffer =
        gkyl_msgpack_map_elem_clone(up->io_meta_basic_len, up->io_meta_basic);
      int io_meta_basic_buffer_len = up->io_meta_basic_len;
      gkyl_msgpack_map_elem_release(io_meta_basic_buffer_len, up->io_meta_basic);

      int io_meta_basic_list_len[] = {io_meta_basic_new_len, io_meta_basic_buffer_len};
      const struct gkyl_msgpack_map_elem *io_meta_basic_list[] = {
        io_meta_basic_new, io_meta_basic_buffer
      };
      up->io_meta_basic = gkyl_msgpack_map_elem_union(
        sizeof(io_meta_basic_list_len) / sizeof(int), io_meta_basic_list_len, io_meta_basic_list,
        &up->io_meta_basic_len
      );

      gkyl_msgpack_map_elem_release(io_meta_basic_buffer_len, io_meta_basic_buffer);
    }
  }

  if (up->geometry_id == GKYL_GEOMETRY_TOKAMAK) {
    if (gkyl_msgpack_map_elem_has_key(up->io_meta_basic_len, up->io_meta_basic, "half_domain")) {
      // Element list has this key. Update its value.
      gkyl_msgpack_map_elem_set_uint(
        up->io_meta_basic_len, up->io_meta_basic, "half_domain", up->half_domain
      );
    } else {
      // Element list doesn't have this key. Create a new list with it.
      struct gkyl_msgpack_map_elem io_meta_basic_new[] = {
        {.key = "half_domain", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = up->half_domain},
      };
      int io_meta_basic_new_len = sizeof(io_meta_basic_new) / sizeof(io_meta_basic_new[0]);

      struct gkyl_msgpack_map_elem *io_meta_basic_buffer =
        gkyl_msgpack_map_elem_clone(up->io_meta_basic_len, up->io_meta_basic);
      int io_meta_basic_buffer_len = up->io_meta_basic_len;
      gkyl_msgpack_map_elem_release(io_meta_basic_buffer_len, up->io_meta_basic);

      int io_meta_basic_list_len[] = {io_meta_basic_new_len, io_meta_basic_buffer_len};
      const struct gkyl_msgpack_map_elem *io_meta_basic_list[] = {
        io_meta_basic_new, io_meta_basic_buffer
      };
      up->io_meta_basic = gkyl_msgpack_map_elem_union(
        sizeof(io_meta_basic_list_len) / sizeof(int), io_meta_basic_list_len, io_meta_basic_list,
        &up->io_meta_basic_len
      );

      gkyl_msgpack_map_elem_release(io_meta_basic_buffer_len, io_meta_basic_buffer);
    }
  }
}

void
gkyl_gk_geometry_populate_nodal(struct gk_geometry *gk_geom)
{
  // Populate nodal arrays for vpar surface terms
  struct gkyl_nodal_ops *n2m = gkyl_nodal_ops_new(&gk_geom->basis, &gk_geom->grid, false);
  gkyl_nodal_ops_m2n(
    n2m, &gk_geom->basis, &gk_geom->grid, &gk_geom->nrange_int, &gk_geom->local, 1,
    gk_geom->geo_int.jacobgeo_nodal, gk_geom->geo_int.jacobgeo, true
  );
  gkyl_nodal_ops_m2n(
    n2m, &gk_geom->basis, &gk_geom->grid, &gk_geom->nrange_int, &gk_geom->local, 9,
    gk_geom->geo_int.dxdz_nodal, gk_geom->geo_int.dxdz, true
  );
  gkyl_nodal_ops_m2n(
    n2m, &gk_geom->basis, &gk_geom->grid, &gk_geom->nrange_int, &gk_geom->local, 27,
    gk_geom->geo_int.dxdz_grad_nodal, gk_geom->geo_int.dxdz_grad, true
  );
  gkyl_nodal_ops_m2n(
    n2m, &gk_geom->basis, &gk_geom->grid, &gk_geom->nrange_int, &gk_geom->local, 3,
    gk_geom->geo_int.bcart_nodal, gk_geom->geo_int.bcart, true
  );
  gkyl_nodal_ops_m2n(
    n2m, &gk_geom->basis, &gk_geom->grid, &gk_geom->nrange_int, &gk_geom->local, 9,
    gk_geom->geo_int.dzdx_nodal, gk_geom->geo_int.dzdx, true
  );
  gkyl_nodal_ops_m2n(
    n2m, &gk_geom->basis, &gk_geom->grid, &gk_geom->nrange_int, &gk_geom->local, 1,
    gk_geom->geo_int.bmag_nodal, gk_geom->geo_int.bmag, true
  );
  gkyl_nodal_ops_m2n(
    n2m, &gk_geom->basis, &gk_geom->grid, &gk_geom->nrange_int, &gk_geom->local, 1,
    gk_geom->geo_int.B3_nodal, gk_geom->geo_int.B3, true
  );
  gkyl_nodal_ops_m2n(
    n2m, &gk_geom->basis, &gk_geom->grid, &gk_geom->nrange_int, &gk_geom->local, 3,
    gk_geom->geo_int.dualcurlbhat_nodal, gk_geom->geo_int.dualcurlbhat, true
  );
  gkyl_nodal_ops_m2n(
    n2m, &gk_geom->basis, &gk_geom->grid, &gk_geom->nrange_int, &gk_geom->local, 3,
    gk_geom->geo_int.bioverJB_nodal, gk_geom->geo_int.bioverJB, true
  );

  // Populate nodal arrays for config space surface terms
  int lower[gk_geom->grid.ndim];
  int upper[gk_geom->grid.ndim];
  for (int dir = 0; dir < gk_geom->grid.ndim; dir++) {
    struct gk_geom_surf up_surf = gk_geom->geo_surf[dir];

    struct gkyl_range local_ext_in_dir;
    for (int i = 0; i < gk_geom->grid.ndim; i++) {
      lower[i] = gk_geom->local.lower[i];
      upper[i] = gk_geom->local.upper[i];
    }
    upper[dir] += 1;
    gkyl_sub_range_init(&local_ext_in_dir, &gk_geom->local_ext, lower, upper);

    gkyl_nodal_ops_m2n_surface(
      n2m, &gk_geom->surf_basis, &gk_geom->grid, &gk_geom->nrange_surf[dir], &local_ext_in_dir, 1,
      up_surf.bmag_nodal, up_surf.bmag, dir
    );
    gkyl_nodal_ops_m2n_surface(
      n2m, &gk_geom->surf_basis, &gk_geom->grid, &gk_geom->nrange_surf[dir], &local_ext_in_dir, 1,
      up_surf.jacobgeo_nodal, up_surf.jacobgeo, dir
    );
    gkyl_nodal_ops_m2n_surface(
      n2m, &gk_geom->surf_basis, &gk_geom->grid, &gk_geom->nrange_surf[dir], &local_ext_in_dir, 1,
      up_surf.jacobgeo_signed_nodal, up_surf.jacobgeo_signed, dir
    );
    gkyl_nodal_ops_m2n_surface(
      n2m, &gk_geom->surf_basis, &gk_geom->grid, &gk_geom->nrange_surf[dir], &local_ext_in_dir, 3,
      up_surf.b_i_nodal, up_surf.b_i, dir
    );
    gkyl_nodal_ops_m2n_surface(
      n2m, &gk_geom->surf_basis, &gk_geom->grid, &gk_geom->nrange_surf[dir], &local_ext_in_dir, 1,
      up_surf.cmag_nodal, up_surf.cmag, dir
    );
    gkyl_nodal_ops_m2n_surface(
      n2m, &gk_geom->surf_basis, &gk_geom->grid, &gk_geom->nrange_surf[dir], &local_ext_in_dir, 1,
      up_surf.jacobtot_inv_nodal, up_surf.jacobtot_inv, dir
    );
    gkyl_nodal_ops_m2n_surface(
      n2m, &gk_geom->surf_basis, &gk_geom->grid, &gk_geom->nrange_surf[dir], &local_ext_in_dir, 1,
      up_surf.B3_nodal, up_surf.B3, dir
    );
    gkyl_nodal_ops_m2n_surface(
      n2m, &gk_geom->surf_basis, &gk_geom->grid, &gk_geom->nrange_surf[dir], &local_ext_in_dir, 1,
      up_surf.normcurlbhat_nodal, up_surf.normcurlbhat, dir
    );
    gkyl_nodal_ops_m2n_surface(
      n2m, &gk_geom->surf_basis, &gk_geom->grid, &gk_geom->nrange_surf[dir], &local_ext_in_dir, 9,
      up_surf.dxdz_nodal, up_surf.dxdz, dir
    );
    gkyl_nodal_ops_m2n_surface(
      n2m, &gk_geom->surf_basis, &gk_geom->grid, &gk_geom->nrange_surf[dir], &local_ext_in_dir, 9,
      up_surf.normals_nodal, up_surf.normals, dir
    );
    gkyl_nodal_ops_m2n_surface(
      n2m, &gk_geom->surf_basis, &gk_geom->grid, &gk_geom->nrange_surf[dir], &local_ext_in_dir, 1,
      up_surf.lenr_nodal, up_surf.lenr, dir
    );
    gkyl_nodal_ops_m2n_surface(
      n2m, &gk_geom->surf_basis, &gk_geom->grid, &gk_geom->nrange_surf[dir], &local_ext_in_dir, 1,
      up_surf.deltats_nodal, up_surf.deltats, dir
    );
    gkyl_nodal_ops_m2n_surface(
      n2m, &gk_geom->surf_basis, &gk_geom->grid, &gk_geom->nrange_surf[dir], &local_ext_in_dir, 1,
      up_surf.bimpactangle_nodal, up_surf.bimpactangle, dir
    );
  }
  gkyl_nodal_ops_release(n2m);
}

bool
gkyl_gk_geometry_is_cu_dev(const struct gk_geometry *up)
{
  return GKYL_IS_CU_ALLOC(up->flags);
}

struct gkyl_rect_grid
gkyl_gk_geometry_augment_grid(struct gkyl_rect_grid grid, struct gkyl_gk_geometry_inp geometry)
{
  struct gkyl_rect_grid augmented_grid;
  int cells[3];
  double lower[3];
  double upper[3];

  if (grid.ndim == 1) {
    cells[0] = 1;
    cells[1] = 1;
    cells[2] = grid.cells[0];

    lower[0] =
      geometry.world[0] - (geometry.world[0] > 1e-14 ? fmin(1e-5, geometry.world[0] * 0.1) : 1e-5);
    lower[1] = geometry.world[1] - 1e-1;
    lower[2] = grid.lower[0];

    upper[0] =
      geometry.world[0] + (geometry.world[0] > 1e-14 ? fmin(1e-5, geometry.world[0] * 0.1) : 1e-5);
    upper[1] = geometry.world[1] + 1e-1;
    upper[2] = grid.upper[0];
  } else if (grid.ndim == 2) {
    cells[0] = grid.cells[0];
    cells[1] = 1;
    cells[2] = grid.cells[1];

    lower[0] = grid.lower[0];
    lower[1] = geometry.world[0] - 1e-5;
    lower[2] = grid.lower[1];

    upper[0] = grid.upper[0];
    upper[1] = geometry.world[0] + 1e-5;
    upper[2] = grid.upper[1];
  }

  gkyl_rect_grid_init(&augmented_grid, 3, lower, upper, cells);
  return augmented_grid;
}

void
gkyl_gk_geometry_augment_local(
  const struct gkyl_range *inrange, const int *nghost, struct gkyl_range *ext_range,
  struct gkyl_range *range
)
{
  if (inrange->ndim == 2) {
    int lower_ext[GKYL_MAX_DIM], upper_ext[GKYL_MAX_DIM];
    int lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];

    lower_ext[0] = inrange->lower[0] - nghost[0];
    upper_ext[0] = inrange->upper[0] + nghost[0];
    lower[0] = inrange->lower[0];
    upper[0] = inrange->upper[0];

    lower_ext[1] = 1 - 1;
    upper_ext[1] = 1 + 1;
    lower[1] = 1;
    upper[1] = 1;

    lower_ext[2] = inrange->lower[1] - nghost[1];
    upper_ext[2] = inrange->upper[1] + nghost[1];
    lower[2] = inrange->lower[1];
    upper[2] = inrange->upper[1];

    gkyl_range_init(ext_range, inrange->ndim + 1, lower_ext, upper_ext);
    gkyl_sub_range_init(range, ext_range, lower, upper);
  } else if (inrange->ndim == 1) {
    int lower_ext[GKYL_MAX_DIM], upper_ext[GKYL_MAX_DIM];
    int lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];

    lower_ext[0] = 1 - 1;
    upper_ext[0] = 1 + 1;
    lower[0] = 1;
    upper[0] = 1;

    lower_ext[1] = 1 - 1;
    upper_ext[1] = 1 + 1;
    lower[1] = 1;
    upper[1] = 1;

    lower_ext[2] = inrange->lower[0] - nghost[0];
    upper_ext[2] = inrange->upper[0] + nghost[0];
    lower[2] = inrange->lower[0];
    upper[2] = inrange->upper[0];

    gkyl_range_init(ext_range, inrange->ndim + 2, lower_ext, upper_ext);
    gkyl_sub_range_init(range, ext_range, lower, upper);
  }
}

double
gkyl_gk_geometry_reduce_bmag(struct gk_geometry *up, enum gkyl_array_op op)
{
  int cdim = up->grid.ndim;
  double b_m;
  if (op == GKYL_MIN) {
    b_m = DBL_MAX;
  } else if (op == GKYL_MAX) {
    b_m = -DBL_MAX;
  } else {
    assert(false);
  }

  struct gkyl_array *nodes = gkyl_array_new(GKYL_DOUBLE, cdim, up->basis.num_basis);
  up->basis.node_list(gkyl_array_fetch(nodes, 0));

  struct gkyl_array *bmag_ho =
    gkyl_array_new(GKYL_DOUBLE, up->geo_int.bmag->ncomp, up->geo_int.bmag->size);
  gkyl_array_copy(bmag_ho, up->geo_int.bmag);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->local);
  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(&up->local, iter.idx);
    double *b_d = gkyl_array_fetch(bmag_ho, linidx);
    double nod_log[cdim];
    for (int n = 0; n < up->basis.num_basis; n++) {
      const double *nod_log = gkyl_array_cfetch(nodes, n);
      double b = up->basis.eval_expand(nod_log, b_d);
      if (op == GKYL_MIN) {
        b_m = GKYL_MIN2(b_m, b);
      } else if (op == GKYL_MAX) {
        b_m = GKYL_MAX2(b_m, b);
      }
    }
  }

  gkyl_array_release(nodes);
  gkyl_array_release(bmag_ho);

  return b_m;
}

static inline void
log_to_comp(
  int ndim, const double *eta, const double *GKYL_RESTRICT dx, const double *GKYL_RESTRICT xc,
  double *GKYL_RESTRICT xout
)
{
  // Convert logical to computational coordinates.
  for (int d = 0; d < ndim; ++d) {
    xout[d] = 0.5 * dx[d] * eta[d] + xc[d];
  }
}

double
gkyl_gk_geometry_reduce_arg_bmag(struct gk_geometry *up, enum gkyl_array_op op, double *coord)
{
  int cdim = up->grid.ndim;
  for (int d = 0; d < cdim; d++) {
    coord[d] = DBL_MAX;
  }

  double b_m;
  if (op == GKYL_MIN) {
    b_m = DBL_MAX;
  } else if (op == GKYL_MAX) {
    b_m = -DBL_MAX;
  } else {
    assert(false);
  }

  struct gkyl_array *nodes = gkyl_array_new(GKYL_DOUBLE, cdim, up->basis.num_basis);
  up->basis.node_list(gkyl_array_fetch(nodes, 0));

  struct gkyl_array *bmag_ho =
    gkyl_array_new(GKYL_DOUBLE, up->geo_int.bmag->ncomp, up->geo_int.bmag->size);
  gkyl_array_copy(bmag_ho, up->geo_int.bmag);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->local);
  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(&up->local, iter.idx);
    double *b_d = gkyl_array_fetch(bmag_ho, linidx);

    double xc[cdim];
    gkyl_rect_grid_cell_center(&up->grid, iter.idx, xc);

    double nod_log[cdim], nod_phys[cdim];
    for (int n = 0; n < up->basis.num_basis; n++) {
      const double *nod_log = gkyl_array_cfetch(nodes, n);
      double b = up->basis.eval_expand(nod_log, b_d);

      log_to_comp(cdim, nod_log, up->grid.dx, xc, nod_phys);

      if (op == GKYL_MIN) {
        if (b < b_m) {
          b_m = b;
          for (int d = 0; d < cdim; d++) {
            coord[d] = nod_phys[d];
          }
        }
      } else if (op == GKYL_MAX) {
        if (b_m < b) {
          b_m = b;
          for (int d = 0; d < cdim; d++) {
            coord[d] = nod_phys[d];
          }
        }
      }
    }
  }

  gkyl_array_release(nodes);
  gkyl_array_release(bmag_ho);

  return b_m;
}

void
gkyl_gk_geometry_init_nodal_range(
  struct gkyl_range *nrange, struct gkyl_range *range, int poly_order
)
{
  int nodes[GKYL_MAX_DIM];
  for (int d = 0; d < range->ndim; ++d) {
    nodes[d] = gkyl_dg_nodes_per_dir(poly_order, gkyl_range_shape(range, d));
  }
  gkyl_range_init_from_shape(nrange, range->ndim, nodes);
}

void
gkyl_gk_geometry_init_nodal_grid(
  struct gkyl_rect_grid *ngrid, struct gkyl_rect_grid *grid, struct gkyl_range *nrange
)
{
  double lower[GKYL_MAX_DIM];
  double upper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM];
  for (int i = 0; i < nrange->ndim; ++i) {
    lower[i] = grid->lower[i];
    upper[i] = grid->upper[i];
    cells[i] = gkyl_range_shape(nrange, i);
  }
  gkyl_rect_grid_init(ngrid, nrange->ndim, lower, upper, cells);
}

/**
 * Evaluate tangents on a symmetric stencil about the simulation's world slice.
 * Its width controls differentiation independently of the augmented grid.
 *
 * @param inp Geometry inputs describing the physical simulation dimensions.
 * @param trial Borrowed trial context; NULL retains ordinary hard guards.
 * @return Owned geometry sampled in all three directions.
 */
static struct gk_geometry *
gk_geometry_derivative_samples(const struct gkyl_gk_geometry_inp *inp, struct tok_wall_trial *trial)
{
  struct gkyl_gk_geometry_inp sample = *inp;
  double lower[3], upper[3];
  for (int d = 0; d < 3; ++d) {
    lower[d] = inp->geo_grid.lower[d];
    upper[d] = inp->geo_grid.upper[d];
    if ((inp->grid.ndim == 1 && d < 2) || (inp->grid.ndim == 2 && d == 1)) {
      double center = lower[d] + 0.5 * (upper[d] - lower[d]);
      bool sqrt_psi = d == 0 && inp->geometry_id == GKYL_GEOMETRY_MIRROR &&
                      inp->mirror_grid_info.fl_coord ==
                        GKYL_GEOMETRY_MIRROR_GRID_GEN_SQRT_PSI_CART_Z;
      if (sqrt_psi) {
        center = sqrt(center);
      }
      // Tangents themselves involve finite differences: a fourth-root epsilon
      // step balances their roundoff against the centered stencil's O(h^2) error.
      double scale = d == 0 && center != 0.0 ? fabs(center) : fmax(1.0, fabs(center));
      double half_width = pow(DBL_EPSILON, 0.25) * scale;
      lower[d] = center - half_width;
      upper[d] = center + half_width;
      if (sqrt_psi) {
        // The mirror provider accepts psi bounds but samples in sqrt(psi).
        lower[d] *= lower[d];
        upper[d] *= upper[d];
      }
    }
  }
  gkyl_rect_grid_init(&sample.geo_grid, 3, lower, upper, inp->geo_grid.cells);
  sample.grid = sample.geo_grid; // Sample all three directions rather than the world slice.
  if (inp->grid.ndim == 1) {
    sample.mirror_grid_info.include_axis = false;
  }
  switch (sample.geometry_id) {
    case GKYL_GEOMETRY_TOKAMAK:
      // This widened derivative stencil is not the requested physical block, which
      // already passed O-point validation with its actual simulation dimension.
      sample.tok_grid_info.check_opoints = false;
      return gk_geometry_tok_init(&sample, false, trial);
    case GKYL_GEOMETRY_MIRROR:
      return gk_geometry_mirror_init(&sample, false);
    case GKYL_GEOMETRY_MAPC2P:
    case GKYL_GEOMETRY_NONE:
      return gk_geometry_mapc2p_init(&sample, false);
    default:
      gkyl_exit("Unsupported geometry provider for tangent derivatives.");
  }
  return NULL;
}

struct gk_geometry *
gk_geometry_deflate_trial(
  const struct gk_geometry *up_3d, struct gkyl_gk_geometry_inp *geometry_inp,
  struct tok_wall_trial *trial
)
{
  // Construct disposable derivative samples before allocating the deflated object.
  // A refused equilibrium must not be dereferenced or leave partial deflation arrays.
  struct gk_geometry *samples = gk_geometry_derivative_samples(geometry_inp, trial);
  if (!samples) {
    return NULL;
  }

  struct gk_geometry *up = gkyl_malloc(sizeof(struct gk_geometry));
  up->world_dim = geometry_inp->grid.ndim;
  up->write_diagnostics = geometry_inp->write_diagnostics;
  up->xpoint_diagnostic = up_3d->xpoint_diagnostic ? gkyl_array_acquire(up_3d->xpoint_diagnostic) :
                                                     NULL;
  up->theta_arc_diagnostic =
    up_3d->theta_arc_diagnostic ? gkyl_array_acquire(up_3d->theta_arc_diagnostic) : NULL;
  up->geometry_id = geometry_inp->geometry_id;
  up->basis = geometry_inp->basis;
  up->local = geometry_inp->local;
  up->local_ext = geometry_inp->local_ext;
  up->grid = geometry_inp->grid;
  up->global = geometry_inp->global;
  up->global_ext = geometry_inp->global_ext;
  gk_geometry_set_nodal_ranges(up);

  if (up->grid.ndim > 1) {
    gkyl_cart_modal_serendip(&up->surf_basis, up->grid.ndim - 1, up->basis.poly_order);
  } else {
    gkyl_cart_modal_serendip(&up->surf_basis, 1, 0);
  }
  up->num_surf_basis = up->surf_basis.num_basis;

  up->geqdsk_sign_convention = up_3d->geqdsk_sign_convention;
  up->half_domain = up_3d->half_domain;
  for (int d = 0; d < 3; d++) {
    up->is_periodic[d] = up_3d->is_periodic[d];
  }
  up->has_LCFS = up_3d->has_LCFS;
  up->x_LCFS = up_3d->x_LCFS;
  up->idx_LCFS_lo = up_3d->idx_LCFS_lo;
  up->has_dxdz_grad = true;

  gk_geometry_corn_alloc_expansions(up);
  gk_geometry_corn_alloc_nodal(up);
  gk_geometry_int_alloc_expansions(up);
  gk_geometry_int_alloc_nodal(up);
  for (int dir = 0; dir < up->grid.ndim; ++dir) {
    gk_geometry_surf_alloc_expansions(up, dir);
    gk_geometry_surf_alloc_nodal(up, dir);
  }

  // Now fill the arrays by deflation
  int rem_dirs[3] = {0};
  if (up->grid.ndim == 1) {
    rem_dirs[0] = 1;
    rem_dirs[1] = 1;
  } else if (up->grid.ndim == 2) {
    rem_dirs[1] = 1;
  }
  struct gkyl_deflate_geo *deflator =
    gkyl_deflate_geo_new(&up_3d->basis, &up->basis, &up_3d->grid, &up->grid, rem_dirs, false);

  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_corn.mc2p, up->geo_corn.mc2p, 3
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_corn.mc2nu_pos, up->geo_corn.mc2nu_pos, 3
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_corn.bmag, up->geo_corn.bmag, 1
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_corn.bmag_inv, up->geo_corn.bmag_inv, 1
  );

  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.mc2p, up->geo_int.mc2p, 3
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.bmag, up->geo_int.bmag, 1
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.g_ij, up->geo_int.g_ij, 6
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.g_ij_neut, up->geo_int.g_ij_neut, 6
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.dxdz, up->geo_int.dxdz, 9
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.dzdx, up->geo_int.dzdx, 9
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.dualmag, up->geo_int.dualmag, 3
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.normals, up->geo_int.normals, 9
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.jacobgeo, up->geo_int.jacobgeo, 1
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.jacobgeo_ghost, up->geo_int.jacobgeo_ghost,
    1
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.jacobgeo_inv, up->geo_int.jacobgeo_inv, 1
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.gij, up->geo_int.gij, 6
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.gij_neut, up->geo_int.gij_neut, 6
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.b_i, up->geo_int.b_i, 3
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.bcart, up->geo_int.bcart, 3
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.cmag, up->geo_int.cmag, 1
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.jacobtot, up->geo_int.jacobtot, 1
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.jacobtot_inv, up->geo_int.jacobtot_inv, 1
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.gxxj, up->geo_int.gxxj, 1
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.gxyj, up->geo_int.gxyj, 1
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.gyyj, up->geo_int.gyyj, 1
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.gxzj, up->geo_int.gxzj, 1
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.eps2, up->geo_int.eps2, 1
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.dualcurlbhat, up->geo_int.dualcurlbhat, 3
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.dualcurlbhatoverB,
    up->geo_int.dualcurlbhatoverB, 3
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.B3overB, up->geo_int.B3overB, 1
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.bioverJB, up->geo_int.bioverJB, 3
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.B3, up->geo_int.B3, 1
  );
  gkyl_deflate_geo_advance(
    deflator, &up_3d->local, &up->local, up_3d->geo_int.qprofile, up->geo_int.qprofile, 1
  );
  // Done deflating modal

  // Deflate nodal quantities
  gkyl_deflate_geo_advance_nodal(
    deflator, &up_3d->nrange_int, &up->nrange_int, up_3d->geo_int.jacobgeo_nodal,
    up->geo_int.jacobgeo_nodal, 1
  );
  gkyl_deflate_geo_advance_nodal(
    deflator, &up_3d->nrange_int, &up->nrange_int, up_3d->geo_int.g_ij_nodal,
    up->geo_int.g_ij_nodal, 6
  );
  gkyl_deflate_geo_advance_nodal(
    deflator, &up_3d->nrange_int, &up->nrange_int, up_3d->geo_int.dxdz_nodal,
    up->geo_int.dxdz_nodal, 9
  );
  gkyl_deflate_geo_advance_nodal(
    deflator, &up_3d->nrange_int, &up->nrange_int, up_3d->geo_int.bcart_nodal,
    up->geo_int.bcart_nodal, 3
  );
  // The geometry above is evaluated directly on the world slice. Sample a
  // separate symmetric grid for the missing derivatives, then restrict at its
  // center (not at either Gauss node).

  struct gkyl_array *dxdz_grad_nodal_3d =
    gkyl_array_new(GKYL_DOUBLE, 27, samples->nrange_int.volume);
  struct gkyl_rect_grid derivative_grid = samples->grid;
  if (geometry_inp->geometry_id == GKYL_GEOMETRY_MIRROR &&
      geometry_inp->mirror_grid_info.fl_coord == GKYL_GEOMETRY_MIRROR_GRID_GEN_SQRT_PSI_CART_Z) {
    derivative_grid.dx[0] =
      (sqrt(samples->grid.upper[0]) - sqrt(samples->grid.lower[0])) / samples->grid.cells[0];
  }
  gkyl_nodal_ops_grad_interior(
    &derivative_grid, &samples->nrange_int, 9, samples->geo_int.dxdz_nodal, dxdz_grad_nodal_3d
  );
  gkyl_deflate_geo_advance_nodal(
    deflator, &samples->nrange_int, &up->nrange_int, dxdz_grad_nodal_3d,
    up->geo_int.dxdz_grad_nodal, 27
  );
  gkyl_gk_geometry_release(samples);
  gkyl_array_release(dxdz_grad_nodal_3d);
  struct gkyl_nodal_ops *n2m_grad = gkyl_nodal_ops_new(&up->basis, &up->grid, false);
  gkyl_nodal_ops_n2m(
    n2m_grad, &up->basis, &up->grid, &up->nrange_int, &up->local, 27, up->geo_int.dxdz_grad_nodal,
    up->geo_int.dxdz_grad, true
  );
  gkyl_nodal_ops_release(n2m_grad);
  gkyl_deflate_geo_advance_nodal(
    deflator, &up_3d->nrange_int, &up->nrange_int, up_3d->geo_int.dzdx_nodal,
    up->geo_int.dzdx_nodal, 9
  );
  gkyl_deflate_geo_advance_nodal(
    deflator, &up_3d->nrange_int, &up->nrange_int, up_3d->geo_int.B3_nodal, up->geo_int.B3_nodal, 1
  );
  gkyl_deflate_geo_advance_nodal(
    deflator, &up_3d->nrange_int, &up->nrange_int, up_3d->geo_int.bmag_nodal,
    up->geo_int.bmag_nodal, 1
  );
  gkyl_deflate_geo_advance_nodal(
    deflator, &up_3d->nrange_int, &up->nrange_int, up_3d->geo_int.dualcurlbhat_nodal,
    up->geo_int.dualcurlbhat_nodal, 3
  );
  gkyl_deflate_geo_advance_nodal(
    deflator, &up_3d->nrange_int, &up->nrange_int, up_3d->geo_int.g_ij_nodal,
    up->geo_int.g_ij_nodal, 6
  );
  gkyl_deflate_geo_advance_nodal(
    deflator, &up_3d->nrange_int, &up->nrange_int, up_3d->geo_int.bioverJB_nodal,
    up->geo_int.bioverJB_nodal, 3
  );
  gkyl_deflate_geo_release(deflator);

  if (up->grid.ndim == 1) {
    // In 1D geometry, make mapc2p a function of only Z and mc2nu_pos only a function of length along field line
    gkyl_array_set_offset(
      up->geo_corn.mc2p_deflated, 1.0, up->geo_corn.mc2p, 1 * up->basis.num_basis
    );
    gkyl_array_set_offset(
      up->geo_corn.mc2nu_pos_deflated, 1.0, up->geo_corn.mc2nu_pos, 2 * up->basis.num_basis
    );
  } else if (up->grid.ndim == 2) {
    // In 2D geometry, make mapc2p a function of only R and Z
    // and mc2nu_pos only a function of psi and length along field line
    struct gkyl_array *temp =
      gkyl_array_new(GKYL_DOUBLE, up->basis.num_basis, up->local_ext.volume);
    gkyl_array_set_offset(
      up->geo_corn.mc2p_deflated, 1.0, up->geo_corn.mc2p, 0 * up->basis.num_basis
    );
    gkyl_array_set_offset(temp, 1.0, up->geo_corn.mc2p, 1 * up->basis.num_basis);
    gkyl_array_set_offset(up->geo_corn.mc2p_deflated, 1.0, temp, 1 * up->basis.num_basis);
    gkyl_array_set_offset(
      up->geo_corn.mc2nu_pos_deflated, 1.0, up->geo_corn.mc2nu_pos, 0 * up->basis.num_basis
    );
    gkyl_array_set_offset(temp, 1.0, up->geo_corn.mc2nu_pos, 2 * up->basis.num_basis);
    gkyl_array_set_offset(up->geo_corn.mc2nu_pos_deflated, 1.0, temp, 1 * up->basis.num_basis);
    gkyl_array_release(temp);
  } else if (up->grid.ndim == 3) {
    // In 3D geoemtry, these are identical
    gkyl_array_copy(up->geo_corn.mc2p_deflated, up->geo_corn.mc2p);
    gkyl_array_copy(up->geo_corn.mc2nu_pos_deflated, up->geo_corn.mc2nu_pos);
  }
  // Deflate surface geo
  int count = 0;
  for (int dir = 0; dir < 3; dir++) {
    if (rem_dirs[dir] == 0) {
      struct gkyl_range local_ext_in_dir_3d;
      int lower_3d[3] = {up_3d->local.lower[0], up_3d->local.lower[1], up_3d->local.lower[2]};
      int upper_3d[3] = {up_3d->local.upper[0], up_3d->local.upper[1], up_3d->local.upper[2]};
      upper_3d[dir] += 1;
      gkyl_sub_range_init(&local_ext_in_dir_3d, &up_3d->local_ext, lower_3d, upper_3d);

      struct gkyl_range local_ext_in_dir;
      int lower[up->grid.ndim];
      int upper[up->grid.ndim];
      for (int j = 0; j < up->grid.ndim; j++) {
        lower[j] = up->local.lower[j];
        upper[j] = up->local.upper[j];
      }
      upper[count] += 1;
      gkyl_sub_range_init(&local_ext_in_dir, &up->local_ext, lower, upper);

      struct gkyl_deflate_geo_surf *deflator_surf = gkyl_deflate_geo_surf_new(
        &up_3d->surf_basis, up->num_surf_basis, &up_3d->grid, &up->grid, rem_dirs, count, false
      );
      gkyl_deflate_geo_surf_advance(
        deflator_surf, &local_ext_in_dir_3d, &local_ext_in_dir, up_3d->geo_surf[dir].bmag,
        up->geo_surf[count].bmag, 1
      );
      gkyl_deflate_geo_surf_advance(
        deflator_surf, &local_ext_in_dir_3d, &local_ext_in_dir, up_3d->geo_surf[dir].jacobgeo,
        up->geo_surf[count].jacobgeo, 1
      );
      gkyl_deflate_geo_surf_advance(
        deflator_surf, &local_ext_in_dir_3d, &local_ext_in_dir,
        up_3d->geo_surf[dir].jacobgeo_signed, up->geo_surf[count].jacobgeo_signed, 1
      );
      gkyl_deflate_geo_surf_advance(
        deflator_surf, &local_ext_in_dir_3d, &local_ext_in_dir, up_3d->geo_surf[dir].jacobgeo_ratio,
        up->geo_surf[count].jacobgeo_ratio, 1
      );
      gkyl_deflate_geo_surf_advance(
        deflator_surf, &local_ext_in_dir_3d, &local_ext_in_dir, up_3d->geo_surf[dir].jacobtot_inv,
        up->geo_surf[count].jacobtot_inv, 1
      );
      gkyl_deflate_geo_surf_advance(
        deflator_surf, &local_ext_in_dir_3d, &local_ext_in_dir, up_3d->geo_surf[dir].b_i,
        up->geo_surf[count].b_i, 3
      );
      gkyl_deflate_geo_surf_advance(
        deflator_surf, &local_ext_in_dir_3d, &local_ext_in_dir, up_3d->geo_surf[dir].cmag,
        up->geo_surf[count].cmag, 1
      );
      gkyl_deflate_geo_surf_advance(
        deflator_surf, &local_ext_in_dir_3d, &local_ext_in_dir, up_3d->geo_surf[dir].B3,
        up->geo_surf[count].B3, 1
      );
      gkyl_deflate_geo_surf_advance(
        deflator_surf, &local_ext_in_dir_3d, &local_ext_in_dir, up_3d->geo_surf[dir].normcurlbhat,
        up->geo_surf[count].normcurlbhat, 1
      );
      gkyl_deflate_geo_surf_advance(
        deflator_surf, &local_ext_in_dir_3d, &local_ext_in_dir, up_3d->geo_surf[dir].dxdz,
        up->geo_surf[count].dxdz, 9
      );
      gkyl_deflate_geo_surf_advance(
        deflator_surf, &local_ext_in_dir_3d, &local_ext_in_dir, up_3d->geo_surf[dir].normals,
        up->geo_surf[count].normals, 9
      );
      gkyl_deflate_geo_surf_advance(
        deflator_surf, &local_ext_in_dir_3d, &local_ext_in_dir, up_3d->geo_surf[dir].lenr,
        up->geo_surf[count].lenr, 1
      );
      gkyl_deflate_geo_surf_advance(
        deflator_surf, &local_ext_in_dir_3d, &local_ext_in_dir, up_3d->geo_surf[dir].deltats,
        up->geo_surf[count].deltats, 1
      );
      gkyl_deflate_geo_surf_advance(
        deflator_surf, &local_ext_in_dir_3d, &local_ext_in_dir, up_3d->geo_surf[dir].bimpactangle,
        up->geo_surf[count].bimpactangle, 1
      );
      // deflate nodal quantities
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].bmag_nodal, up->geo_surf[count].bmag_nodal, 1
      );
      // Preserve ordinary positions for MAPC2P and MIRROR diagnostics.
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].mc2p_nodal, up->geo_surf[count].mc2p_nodal, 3
      );
      // Tokamak surface positions are stored in the base triplet of the
      // finite-difference array.  Preserve the full array so diagnostics can
      // read the surface position without relying on mc2p_nodal, which the
      // tokamak mapping does not populate.
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].mc2p_nodal_fd, up->geo_surf[count].mc2p_nodal_fd, 39
      );
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].jacobgeo_nodal, up->geo_surf[count].jacobgeo_nodal, 1
      );
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].jacobgeo_signed_nodal, up->geo_surf[count].jacobgeo_signed_nodal, 1
      );
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].cmag_nodal, up->geo_surf[count].cmag_nodal, 1
      );
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].jacobtot_inv_nodal, up->geo_surf[count].jacobtot_inv_nodal, 1
      );
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].g_ij_nodal, up->geo_surf[count].g_ij_nodal, 6
      );
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].dxdz_nodal, up->geo_surf[count].dxdz_nodal, 9
      );
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].B3_nodal, up->geo_surf[count].B3_nodal, 1
      );
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].normcurlbhat_nodal, up->geo_surf[count].normcurlbhat_nodal, 1
      );
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].b_i_nodal, up->geo_surf[count].b_i_nodal, 3
      );
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].normals_nodal, up->geo_surf[count].normals_nodal, 9
      );
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].lenr_nodal, up->geo_surf[count].lenr_nodal, 1
      );
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].deltats_nodal, up->geo_surf[count].deltats_nodal, 1
      );
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].bimpactangle_nodal, up->geo_surf[count].bimpactangle_nodal, 1
      );
      // Cartesian tangents and field direction at the face nodes (3D order), for
      // consumers that build frames on the faces (e.g. the kinetic-neutral triads).
      gkyl_deflate_geo_surf_advance_nodal(
        deflator_surf, &up_3d->nrange_surf[dir], &up->nrange_surf[count],
        up_3d->geo_surf[dir].bcart_nodal, up->geo_surf[count].bcart_nodal, 3
      );
      count += 1;
      gkyl_deflate_geo_surf_release(deflator_surf);
    }
  }

  // Copy metadata.
  up->io_meta_basic = gkyl_msgpack_map_elem_clone(up_3d->io_meta_basic_len, up_3d->io_meta_basic);
  up->io_meta_basic_len = up_3d->io_meta_basic_len;

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->ref_count = gkyl_ref_count_init(gkyl_gk_geometry_free);
  up->on_dev = up; // CPU eqn obj points to itself

  return up;
}

int
gkyl_gk_geometry_write_efit(
  struct gkyl_gk_geometry_inp *geometry_inp, struct gkyl_msgpack_map_elem *io_meta_basic_basic,
  int io_meta_basic_basic_len, const char *file_name
)
{
  struct gkyl_efit *efit = gkyl_efit_new(&geometry_inp->efit_info);

  // Set extra metadata
  char geqdsk_file_name[128];
  get_filename_from_path(efit->filepath, geqdsk_file_name, sizeof(geqdsk_file_name));
  struct gkyl_msgpack_map_elem io_meta_basic_rz[] = {
    {.key = "value_form", .elem_type = GKYL_MP_STRING, .cval = "modal"},
    {.key = "poly_order", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = efit->rzbasis.poly_order},
    {.key = "basis_type", .elem_type = GKYL_MP_STRING, .cval = efit->rzbasis.id},
    {.key = "geqdsk_file", .elem_type = GKYL_MP_STRING, .cval = geqdsk_file_name},
    {
      .key = "eqdsk_cocos_index",
      .elem_type = GKYL_MP_UNSIGNED_INT,
      .uval = efit->eqdsk_cocos_index,
    },
    {.key = "geometry_type", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = geometry_inp->geometry_id},
    {
      .key = "tokamak_geo_type",
      .elem_type = GKYL_MP_UNSIGNED_INT,
      .uval = geometry_inp->tok_grid_info.ftype,
    },
    {.key = "sibry", .elem_type = GKYL_MP_DOUBLE, .dval = efit->sibry},
    {.key = "simag", .elem_type = GKYL_MP_DOUBLE, .dval = efit->simag},
    {.key = "bcentr", .elem_type = GKYL_MP_DOUBLE, .dval = efit->bcentr},
    {.key = "current", .elem_type = GKYL_MP_DOUBLE, .dval = efit->current},
    {.key = "rmaxis", .elem_type = GKYL_MP_DOUBLE, .dval = efit->rmaxis},
    {.key = "rcentr", .elem_type = GKYL_MP_DOUBLE, .dval = efit->rcentr},
    {.key = "rleft", .elem_type = GKYL_MP_DOUBLE, .dval = efit->rleft},
    {.key = "rdim", .elem_type = GKYL_MP_DOUBLE, .dval = efit->rdim},
    {.key = "zmaxis", .elem_type = GKYL_MP_DOUBLE, .dval = efit->zmaxis},
    {.key = "zmid", .elem_type = GKYL_MP_DOUBLE, .dval = efit->zmid},
    {.key = "zdim", .elem_type = GKYL_MP_DOUBLE, .dval = efit->zdim},
  };
  const bool limited = geometry_inp->tok_grid_info.ftype == GKYL_GEOMETRY_TOKAMAK_IWL;
  struct gkyl_msgpack_map_elem boundary_flux = limited ?
                                                 (struct gkyl_msgpack_map_elem){
                                                   .key = "psi_lcfs",
                                                   .elem_type = GKYL_MP_DOUBLE,
                                                   .dval = efit->sibry,
                                                 } :
                                                 (struct gkyl_msgpack_map_elem){
                                                   .key = "psi_sep",
                                                   .elem_type = GKYL_MP_DOUBLE,
                                                   .dval = efit->psisep,
                                                 };
  const struct gkyl_gen_miller_eqdsk_inp *miller = &geometry_inp->miller_grid_info;
  struct gen_miller_shape shape = {0};
  if (miller->qsafety && !gen_miller_resolve_shape(miller, &shape)) {
    gkyl_exit("Invalid Miller shaping callbacks.");
  }
  struct gkyl_msgpack_map_elem miller_meta[] = {
    {.key = "geometry_generator", .elem_type = GKYL_MP_STRING, .cval = "miller"},
    {.key = "miller_R_axis", .elem_type = GKYL_MP_DOUBLE, .dval = miller->Rmajor_axis},
    {.key = "miller_Z_axis", .elem_type = GKYL_MP_DOUBLE, .dval = miller->Zvert_axis},
    {.key = "miller_B_axis", .elem_type = GKYL_MP_DOUBLE, .dval = miller->bmag_axis},
    {.key = "miller_R_lcfs", .elem_type = GKYL_MP_DOUBLE, .dval = miller->Rmajor_LCFS},
    {.key = "miller_kappa", .elem_type = GKYL_MP_DOUBLE, .dval = shape.kappa},
    {.key = "miller_delta", .elem_type = GKYL_MP_DOUBLE, .dval = shape.delta},
    {.key = "miller_a_shift", .elem_type = GKYL_MP_DOUBLE, .dval = shape.a_shift},
    {.key = "miller_psi_boundary", .elem_type = GKYL_MP_DOUBLE, .dval = efit->sibry},
    {
      .key = "miller_R_omp_lower",
      .elem_type = GKYL_MP_DOUBLE,
      .dval = miller->Rmajor_omp_bounds[0],
    },
    {
      .key = "miller_R_omp_upper",
      .elem_type = GKYL_MP_DOUBLE,
      .dval = miller->Rmajor_omp_bounds[1],
    },
  };
  int miller_meta_len = miller->qsafety ? sizeof(miller_meta) / sizeof(miller_meta[0]) : 0;
  int io_meta_basic_rz_len = sizeof(io_meta_basic_rz) / sizeof(io_meta_basic_rz[0]);
  int io_meta_basic_len[] = {io_meta_basic_basic_len, io_meta_basic_rz_len, 1, miller_meta_len};
  const struct gkyl_msgpack_map_elem *io_meta_basic[] = {
    io_meta_basic_basic, io_meta_basic_rz, &boundary_flux, miller_meta
  };
  struct gkyl_msgpack_data *mt = gkyl_msgpack_create_union(
    sizeof(io_meta_basic_len) / sizeof(int), io_meta_basic_len, io_meta_basic
  );
  int status = gkyl_grid_sub_array_write(&efit->rzgrid, &efit->rzlocal, mt, efit->psizr, file_name);

  gkyl_msgpack_data_release(mt);
  gkyl_efit_release(efit);
  return status;
}

void
gkyl_gk_geometry_free(const struct gkyl_ref_count *ref)
{
  struct gk_geometry *up = container_of(ref, struct gk_geometry, ref_count);
  if (up->xpoint_diagnostic) {
    gkyl_array_release(up->xpoint_diagnostic);
  }
  if (up->theta_arc_diagnostic) {
    gkyl_array_release(up->theta_arc_diagnostic);
  }
  gkyl_array_release(up->geo_corn.mc2p);
  gkyl_array_release(up->geo_corn.mc2nu_pos);
  gkyl_array_release(up->geo_corn.bmag);
  gkyl_array_release(up->geo_corn.bmag_inv);
  gkyl_array_release(up->geo_corn.mc2p_deflated);
  gkyl_array_release(up->geo_corn.mc2nu_pos_deflated);

  gkyl_array_release(up->geo_int.mc2p);
  gkyl_array_release(up->geo_int.bmag);
  gkyl_array_release(up->geo_int.g_ij);
  gkyl_array_release(up->geo_int.g_ij_neut);
  gkyl_array_release(up->geo_int.jacobgeo);
  gkyl_array_release(up->geo_int.jacobgeo_ghost);
  gkyl_array_release(up->geo_int.jacobgeo_inv);
  gkyl_array_release(up->geo_int.dxdz);
  gkyl_array_release(up->geo_int.dxdz_grad);
  gkyl_array_release(up->geo_int.dzdx);
  gkyl_array_release(up->geo_int.dualmag);
  gkyl_array_release(up->geo_int.normals);
  gkyl_array_release(up->geo_int.gij);
  gkyl_array_release(up->geo_int.gij_neut);
  gkyl_array_release(up->geo_int.b_i);
  gkyl_array_release(up->geo_int.bcart);
  gkyl_array_release(up->geo_int.cmag);
  gkyl_array_release(up->geo_int.jacobtot);
  gkyl_array_release(up->geo_int.jacobtot_inv);
  gkyl_array_release(up->geo_int.gxxj);
  gkyl_array_release(up->geo_int.gxyj);
  gkyl_array_release(up->geo_int.gyyj);
  gkyl_array_release(up->geo_int.gxzj);
  gkyl_array_release(up->geo_int.eps2);
  gkyl_array_release(up->geo_int.dualcurlbhat);
  gkyl_array_release(up->geo_int.dualcurlbhatoverB);
  gkyl_array_release(up->geo_int.B3overB);
  gkyl_array_release(up->geo_int.bioverJB);
  gkyl_array_release(up->geo_int.B3);
  gkyl_array_release(up->geo_int.qprofile);

  for (int dir = 0; dir < up->grid.ndim; dir++) {
    gkyl_array_release(up->geo_surf[dir].jacobgeo);
    gkyl_array_release(up->geo_surf[dir].jacobgeo_signed);
    gkyl_array_release(up->geo_surf[dir].jacobgeo_ratio);
    gkyl_array_release(up->geo_surf[dir].bmag);
    gkyl_array_release(up->geo_surf[dir].b_i);
    gkyl_array_release(up->geo_surf[dir].cmag);
    gkyl_array_release(up->geo_surf[dir].jacobtot_inv);
    gkyl_array_release(up->geo_surf[dir].B3);
    gkyl_array_release(up->geo_surf[dir].normcurlbhat);
    gkyl_array_release(up->geo_surf[dir].dxdz);
    gkyl_array_release(up->geo_surf[dir].normals);
    gkyl_array_release(up->geo_surf[dir].lenr);
    gkyl_array_release(up->geo_surf[dir].deltats);
    gkyl_array_release(up->geo_surf[dir].bimpactangle);
  }

  // Release nodal data
  gk_geometry_corn_release_nodal(up);
  gk_geometry_int_release_nodal(up);
  for (int dir = 0; dir < up->grid.ndim; ++dir) {
    gk_geometry_surf_release_nodal(up, dir);
  }

  gkyl_msgpack_map_elem_release(up->io_meta_basic_len, up->io_meta_basic);

  if (gkyl_gk_geometry_is_cu_dev(up)) {
    gkyl_cu_free(up->on_dev);
  }

  gkyl_free(up);
}

struct gk_geometry *
gkyl_gk_geometry_acquire(const struct gk_geometry *up)
{
  gkyl_ref_count_inc(&up->ref_count);
  return (struct gk_geometry *)up;
}

void
gkyl_gk_geometry_release(const struct gk_geometry *up)
{
  gkyl_ref_count_dec(&up->ref_count);
}

/**
 * Validate a host geometry query before accessing its arrays.
 *
 * @param geo Interior geometry; must not be NULL or device allocated.
 * @param xc Computational coordinates.
 * @param out Output buffer.
 */
static void
gk_geometry_query_check(const struct gk_geometry *geo, const double *xc, double *out)
{
  if (!geo || !xc || !out) {
    gkyl_exit(
      "geo_int query: NULL geometry, coordinates, or output; register set_gk_geometry before using profiles."
    );
  }
  if (gkyl_gk_geometry_is_cu_dev(geo)) {
    gkyl_exit("geo_int query: host geometry required (use set_gk_geometry).");
  }
  if (geo->grid.ndim < 1 || geo->grid.ndim > 3 || geo->basis.ndim != geo->grid.ndim ||
      !geo->basis.eval_expand) {
    gkyl_exit("geo_int query: incompatible grid or basis.");
  }
}

/**
 * Evaluate modal components on the local interior domain, with upper-cell
 * traces on internal faces and interior traces at local outer boundaries.
 *
 * @param geo Host geometry.
 * @param xc Computational coordinates.
 * @param field Modal array to evaluate.
 * @param ncomp Number of components.
 * @param out Output component values.
 */
static void
gk_geometry_query_eval(
  const struct gk_geometry *geo, const double *xc, const struct gkyl_array *field, int ncomp,
  double *out
)
{
  if (!field || gkyl_array_is_cu_dev(field) || field->ncomp != ncomp * geo->basis.num_basis) {
    gkyl_exit("geo_int query: missing or incompatible host modal array.");
  }
  int idx[3];
  double xref[3];
  for (int dir = 0; dir < geo->grid.ndim; ++dir) {
    double dx = geo->grid.dx[dir];
    double lower = geo->grid.lower[dir] + (geo->local.lower[dir] - 1) * dx;
    double upper = geo->grid.lower[dir] + geo->local.upper[dir] * dx;
    if (!gkyl_is_dfinite(xc[dir]) || xc[dir] < lower || xc[dir] > upper) {
      gkyl_exit("geo_int query: computational point outside local interior domain or nonfinite.");
    }
    double cell = (xc[dir] - geo->grid.lower[dir]) / dx;
    // Snap roundoff at exact grid faces before selecting the upper trace.
    double face = nearbyint(cell);
    if (fabs(cell - face) <= 8 * DBL_EPSILON * fmax(1.0, fabs(cell))) {
      cell = face;
    }
    idx[dir] = fmin(geo->local.upper[dir], fmax(geo->local.lower[dir], (int)floor(cell) + 1));
    xref[dir] = 2 * (xc[dir] - (geo->grid.lower[dir] + (idx[dir] - 0.5) * dx)) / dx;
  }
  const double *coeff = gkyl_array_cfetch(field, gkyl_range_idx(&geo->local, idx));
  for (int comp = 0; comp < ncomp; ++comp) {
    out[comp] = geo->basis.eval_expand(xref, coeff + comp * geo->basis.num_basis);
    if (!gkyl_is_dfinite(out[comp])) {
      gkyl_exit("geo_int query: nonfinite interpolated value.");
    }
  }
}

void
gkyl_gk_geometry_geo_int_bmag_at_comp_coord(
  const struct gk_geometry *geo, const double *xc, double *out
)
{
  gk_geometry_query_check(geo, xc, out);
  gk_geometry_query_eval(geo, xc, geo->geo_int.bmag, 1, out);
}

void
gkyl_gk_geometry_geo_int_bfieldcart_at_comp_coord(
  const struct gk_geometry *geo, const double *xc, double *out
)
{
  gk_geometry_query_check(geo, xc, out);
  double bmag;
  gk_geometry_query_eval(geo, xc, geo->geo_int.bmag, 1, &bmag);
  gk_geometry_query_eval(geo, xc, geo->geo_int.bcart, 3, out);
  for (int comp = 0; comp < 3; ++comp) {
    out[comp] *= bmag;
  }
}

void
gkyl_gk_geometry_geo_int_comp2cyl_coords(
  const struct gk_geometry *geo, const double *xc, double *out
)
{
  gk_geometry_query_check(geo, xc, out);
  double mapped[3];
  gk_geometry_query_eval(geo, xc, geo->geo_int.mc2p, 3, mapped);
  switch (geo->geometry_id) {
    case GKYL_GEOMETRY_TOKAMAK:
    case GKYL_GEOMETRY_MIRROR:
      out[0] = mapped[0];
      out[1] = mapped[2];
      out[2] = mapped[1];
      break;
    case GKYL_GEOMETRY_MAPC2P:
    case GKYL_GEOMETRY_NONE:
      out[0] = hypot(mapped[0], mapped[1]);
      out[1] = atan2(mapped[1], mapped[0]);
      out[2] = mapped[2];
      break;
    default:
      gkyl_exit("geo_int query: unsupported mapping; geometry must be resolved before evaluation.");
  }
  if (out[0] <= 0) {
    gkyl_exit("geo_int query: cylindrical angle undefined at nonpositive major radius.");
  }
}

void
gkyl_gk_geometry_geo_int_bfieldcyl_at_comp_coord(
  const struct gk_geometry *geo, const double *xc, double *out
)
{
  gk_geometry_query_check(geo, xc, out);
  double cyl[3], bcart[3];
  gkyl_gk_geometry_geo_int_comp2cyl_coords(geo, xc, cyl);
  gkyl_gk_geometry_geo_int_bfieldcart_at_comp_coord(geo, xc, bcart);
  double cosphi = cos(cyl[1]), sinphi = sin(cyl[1]);
  out[0] = cosphi * bcart[0] + sinphi * bcart[1];
  out[1] = -sinphi * bcart[0] + cosphi * bcart[1];
  out[2] = bcart[2];
}

void
gkyl_gk_geometry_geo_int_bfieldtor_at_comp_coord(
  const struct gk_geometry *geo, const double *xc, double *out
)
{
  gk_geometry_query_check(geo, xc, out);
  double bcyl[3];
  gkyl_gk_geometry_geo_int_bfieldcyl_at_comp_coord(geo, xc, bcyl);
  out[0] = bcyl[1];
  out[1] = hypot(bcyl[0], bcyl[2]);
}

void
gkyl_gk_geometry_geo_int_comp2tor_coords(
  const struct gk_geometry *geo, const double *xc, double Rmajor_axis, double Zvert_axis,
  double *out
)
{
  gk_geometry_query_check(geo, xc, out);
  if (!gkyl_is_dfinite(Rmajor_axis) || !gkyl_is_dfinite(Zvert_axis) || Rmajor_axis <= 0) {
    gkyl_exit("geo_int query: invalid reference axis.");
  }
  double cyl[3];
  gkyl_gk_geometry_geo_int_comp2cyl_coords(geo, xc, cyl);
  double horizontal = cyl[0] - Rmajor_axis, vertical = cyl[2] - Zvert_axis;
  out[0] = hypot(horizontal, vertical);
  if (out[0] <= 16 * DBL_EPSILON * fmax(Rmajor_axis, fabs(Zvert_axis))) {
    gkyl_exit("geo_int query: geometric poloidal angle undefined at reference axis.");
  }
  out[1] = atan2(vertical, horizontal);
  out[2] = cyl[1];
}

void
gkyl_gk_geometry_geo_int_comp2miller_coords(
  const struct gk_geometry *geo, const double *xc, const struct gkyl_gen_miller_eqdsk_inp *miller,
  double *out
)
{
  gk_geometry_query_check(geo, xc, out);
  if (!miller) {
    gkyl_exit("geo_int query: NULL Miller parameters.");
  }
  struct gen_miller_shape shape;
  if (!gen_miller_resolve_shape(miller, &shape)) {
    gkyl_exit("geo_int query: invalid Miller shaping callbacks.");
  }
  double params[] = {
    miller->Rmajor_axis, miller->Zvert_axis, shape.kappa, shape.delta, shape.a_shift
  };
  for (int j = 0; j < 5; ++j) {
    if (!gkyl_is_dfinite(params[j])) {
      gkyl_exit("geo_int query: nonfinite Miller parameter.");
    }
  }
  if (miller->Rmajor_axis <= 0 || shape.kappa <= 0 || fabs(shape.delta) >= 1) {
    gkyl_exit("geo_int query: invalid Miller axis or shaping parameters.");
  }
  double cyl[3];
  gkyl_gk_geometry_geo_int_comp2cyl_coords(geo, xc, cyl);
  double kappa = shape.kappa;
  double eta = asin(shape.delta);
  double v = (cyl[2] - miller->Zvert_axis) / kappa;
  double scale = hypot(cyl[0] - miller->Rmajor_axis, v);
  if (scale <= 16 * DBL_EPSILON * fmax(miller->Rmajor_axis, fabs(miller->Zvert_axis))) {
    gkyl_exit("geo_int query: Miller angle undefined at magnetic axis.");
  }
  // Concentric ellipses have an explicit inverse (including circular CBC).
  if (shape.a_shift == 0 && shape.delta == 0) {
    out[0] = scale;
    out[1] = atan2(v, cyl[0] - miller->Rmajor_axis);
    out[2] = cyl[1];
    return;
  }
  double derivative;
  double at_zero = gen_miller_R_uv(miller, &shape, eta, 0, v, &derivative);
  if (derivative <= 0) {
    gkyl_exit("geo_int query: folded Miller branch at inversion origin.");
  }
  double direction = at_zero < cyl[0] ? 1 : -1;
  double previous = 0, endpoint = 0;
  bool bracketed = at_zero == cyl[0];
  // Stop at the first crossing, without sampling past the desired root into
  // a possible fold.
  for (int expansion = 0; expansion < 64 && !bracketed; ++expansion) {
    double start = previous;
    for (int sample = 1; sample <= 32; ++sample) {
      endpoint = start + (direction * scale - start) * sample / 32.0;
      double Rmajor = gen_miller_R_uv(miller, &shape, eta, endpoint, v, &derivative);
      // A trial beyond a fold may still bracket a root on the valid side.
      // Approach the fold from the last monotone sample before rejecting it.
      for (int shrink = 0; derivative <= 0 && shrink < 64; ++shrink) {
        endpoint = 0.5 * (previous + endpoint);
        Rmajor = gen_miller_R_uv(miller, &shape, eta, endpoint, v, &derivative);
      }
      if (derivative <= 0 || endpoint == previous) {
        gkyl_exit("geo_int query: Miller inverse outside the nonfolding branch.");
      }
      if ((Rmajor - cyl[0]) * direction >= 0) {
        bracketed = true;
        break;
      }
      previous = endpoint;
    }
    scale *= 1.5;
  }
  if (!bracketed) {
    gkyl_exit("geo_int query: could not bracket Miller inverse.");
  }
  double lower = fmin(previous, endpoint), upper = fmax(previous, endpoint);
  for (int iter = 0; iter < 60; ++iter) {
    double middle = 0.5 * (lower + upper);
    double Rmajor = gen_miller_R_uv(miller, &shape, eta, middle, v, &derivative);
    if (derivative <= 0) {
      gkyl_exit("geo_int query: folded Miller inverse bracket.");
    }
    if (Rmajor < cyl[0]) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  double u = 0.5 * (lower + upper);
  if (fabs(gen_miller_R_uv(miller, &shape, eta, u, v, &derivative) - cyl[0]) >
      1e-12 * miller->Rmajor_axis) {
    gkyl_exit("geo_int query: Miller inverse residual exceeds tolerance.");
  }
  out[0] = hypot(u, v);
  out[1] = atan2(v, u);
  out[2] = cyl[1];
}

struct gk_geometry *
gkyl_gk_geometry_deflate(const struct gk_geometry *up_3d, struct gkyl_gk_geometry_inp *geometry_inp)
{
  return gk_geometry_deflate_trial(up_3d, geometry_inp, NULL);
}

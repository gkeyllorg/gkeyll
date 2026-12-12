#include <gkyl_cocos.h>
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_rio.h>
#include <gkyl_basis.h>
#include <gkyl_comm.h>
#include <gkyl_eval_on_nodes.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_priv.h>
#include <gkyl_gk_geometry_tok.h>
#include <gkyl_math.h>
#include <gkyl_nodal_ops.h>

#include <gkyl_tok_geo.h>
#include <gkyl_rz_calc_derived_geo.h>
#include <gkyl_calc_metric.h>
#include <gkyl_calc_bmag.h>
#include <assert.h>

struct gk_geometry *
gk_geometry_tok_init(struct gkyl_gk_geometry_inp *geometry_inp, bool optimize_map)
{
  struct gk_geometry *up = gkyl_calloc(1, sizeof(struct gk_geometry));
  up->world_dim = geometry_inp->grid.ndim;
  up->geometry_id = geometry_inp->geometry_id;
  up->basis = geometry_inp->geo_basis;
  up->local = geometry_inp->geo_local;
  up->local_ext = geometry_inp->geo_local_ext;
  up->global = geometry_inp->geo_global;
  up->global_ext = geometry_inp->geo_global_ext;
  up->grid = geometry_inp->geo_grid;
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

  gk_geometry_set_nodal_ranges(up);

  // Initialize surface basis
  gkyl_cart_modal_serendip(&up->surf_basis, up->grid.ndim - 1, up->basis.poly_order);
  up->num_surf_basis = up->surf_basis.num_basis;

  // Initialize tokamak geometry object from EFIT
  const struct gkyl_efit_inp inp = geometry_inp->efit_info;
  struct gkyl_tok_geo_grid_inp ginp = geometry_inp->tok_grid_info;
  ginp.cgrid = up->grid;
  ginp.cbasis = up->basis;
  struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&inp, &ginp);
  up->geqdsk_sign_convention = geo->efit->sibry > geo->efit->simag ? 0 : 1;
  up->half_domain = ginp.half_domain ? 1 : 0;

  // Allocate nodal and modal arrays for corner, interior, and surface geo
  gk_geometry_corn_alloc_nodal(up);
  gk_geometry_corn_alloc_expansions(up);
  gk_geometry_int_alloc_nodal(up);
  gk_geometry_int_alloc_expansions(up);
  for (int dir = 0; dir < up->grid.ndim; ++dir) {
    gk_geometry_surf_alloc_nodal(up, dir);
    gk_geometry_surf_alloc_expansions(up, dir);
  }

  if (optimize_map) {
    gkyl_position_map_optimize(geometry_inp->position_map, up->grid, up->global);
  }

  // Calculate bmag and mapc2p in cylindrical coords at corner nodes for
  // getting cell coordinates (used only for plotting).
  gkyl_tok_geo_calc(up, &up->nrange_corn, geo, &ginp, geometry_inp->position_map);
  // Calculate bmag and mapc2p in cylindrical coords at interior nodes for
  // calculating geo quantity volume expansions.
  gkyl_tok_geo_calc_interior(up, &up->nrange_int, up->dzc, geo, &ginp, geometry_inp->position_map);
  // Calculate bmag and mapc2p in cylindrical coords at surfaces.
  for (int dir = 0; dir < up->grid.ndim; dir++) {
    gkyl_tok_geo_calc_surface(
      up, dir, &up->nrange_surf[dir], up->dzc, geo, &ginp, geometry_inp->position_map
    );
  }

  // Now calculate the metrics at interior nodes.
  struct gkyl_calc_metric *mcalc = gkyl_calc_metric_new(
    &up->basis, &up->grid, &up->global, &up->global_ext, &up->local, &up->local_ext, true, false
  );
  gkyl_calc_metric_advance_rz_interior(mcalc, up);
  gkyl_array_copy(up->geo_int.jacobgeo_ghost, up->geo_int.jacobgeo);
  // Calculate neutral metrics at interior nodes.
  gkyl_calc_metric_advance_rz_neut_interior(mcalc, up);
  // Calculate the derived geometric quantities at interior nodes.
  gkyl_rz_calc_derived_geo *jcalculator =
    gkyl_rz_calc_derived_geo_new(&up->basis, &up->grid, 1, false);
  gkyl_rz_calc_derived_geo_advance(
    jcalculator, &up->local, up->geo_int.g_ij, up->geo_int.bmag, up->geo_int.jacobgeo,
    up->geo_int.jacobgeo_inv, up->geo_int.gij, up->geo_int.b_i, up->geo_int.cmag,
    up->geo_int.jacobtot, up->geo_int.jacobtot_inv, up->geo_int.gxxj, up->geo_int.gxyj,
    up->geo_int.gyyj, up->geo_int.gxzj, up->geo_int.eps2
  );
  gkyl_rz_calc_derived_geo_release(jcalculator);
  // Calculate metrics/derived geo quantities at surface.
  for (int dir = 0; dir < up->grid.ndim; dir++) {
    gkyl_calc_metric_advance_rz_surface(mcalc, dir, up);
  }
  gkyl_calc_metric_release(mcalc);
  // Calculate surface expansions.
  for (int dir = 0; dir < up->grid.ndim; dir++) {
    gk_geometry_surf_calc_expansions(up, dir, up->nrange_surf[dir]);
  }

  // Store metadata for I/O.
  char geqdsk_file_name[128];
  get_filename_from_path(geo->efit->filepath, geqdsk_file_name, sizeof(geqdsk_file_name));
  struct gkyl_msgpack_map_elem io_meta_basic[] = {
    {
      .key = "equilibrium_cocos",
      .elem_type = GKYL_MP_UNSIGNED_INT,
      .uval = gkyl_cocos_tokamak.index,
    },
    {.key = "parallel_coordinate", .elem_type = GKYL_MP_STRING, .cval = "field_aligned_theta"},
    {.key = "geometry_type", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = up->geometry_id},
    {.key = "tokamak_geo_type", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = ginp.ftype},
    {
      .key = "geqdsk_sign_convention",
      .elem_type = GKYL_MP_UNSIGNED_INT,
      .uval = up->geqdsk_sign_convention,
    },
    {.key = "geqdsk_file", .elem_type = GKYL_MP_STRING, .cval = geqdsk_file_name},
    {
      .key = "eqdsk_cocos_index",
      .elem_type = GKYL_MP_UNSIGNED_INT,
      .uval = geo->efit->eqdsk_cocos_index,
    },
    {.key = "half_domain", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = up->half_domain},
  };
  up->io_meta_basic_len = sizeof(io_meta_basic) / sizeof(io_meta_basic[0]);
  up->io_meta_basic = gkyl_msgpack_map_elem_clone(up->io_meta_basic_len, io_meta_basic);

  if (geometry_inp->miller_grid_info.qsafety) {
    struct gkyl_msgpack_map_elem miller_meta[] = {
      {.key = "geometry_generator", .elem_type = GKYL_MP_STRING, .cval = "miller"},
    };
    const struct gkyl_msgpack_map_elem *lists[] = {up->io_meta_basic, miller_meta};
    int lengths[] = {up->io_meta_basic_len, sizeof miller_meta / sizeof miller_meta[0]};
    struct gkyl_msgpack_map_elem *merged =
      gkyl_msgpack_map_elem_union(2, lengths, lists, &up->io_meta_basic_len);
    gkyl_msgpack_map_elem_release(lengths[0], up->io_meta_basic);
    up->io_meta_basic = merged;
  }

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->ref_count = gkyl_ref_count_init(gkyl_gk_geometry_free);
  up->on_dev = up; // CPU eqn obj points to itself.

  gkyl_tok_geo_release(geo);

  return up;
}

struct gk_geometry *
gkyl_gk_geometry_tok_new(struct gkyl_gk_geometry_inp *geometry_inp)
{
  struct gk_geometry *gk_geom_3d;

  if (geometry_inp->position_map->id == GKYL_PMAP_XPT_COMPRESSION) {
    struct gkyl_efit *efit = gkyl_efit_new(&geometry_inp->efit_info);
    const struct gkyl_tok_geo_grid_inp *block = &geometry_inp->tok_grid_info;
    // Compression acts on the complete block, including when the simulation grids only part of it.
    double lo = block->arc_frac_valid ? block->block_theta_lo : geometry_inp->geo_grid.lower[2];
    double up = block->arc_frac_valid ? block->block_theta_up : geometry_inp->geo_grid.upper[2];
    const double width = up - lo;
    // Reference theta runs from first to last when poloidal flux increases outward.
    // Reversing the field exchanges the computational ends of the same physical block.
    bool forward = efit->sibry > efit->simag;
    double first = forward ? lo : up, last = forward ? up : lo;
    double zcut = 0.5 * width, zcenter = lo + zcut; // Compress both ends by default.
    switch (block->ftype) {
      case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID:
      case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID:
        if (block->half_domain) {
          zcut = width;
          zcenter = block->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID ? last : first;
        }
        if (!block->arc_frac_valid) {
          zcenter = 0.0; // Midplane in the original global theta coordinates.
        }
        break;
      case GKYL_GEOMETRY_TOKAMAK_CORE_R:
      case GKYL_GEOMETRY_TOKAMAK_CORE:
      case GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID:
      case GKYL_GEOMETRY_TOKAMAK_CORE_L:
        if (block->half_domain) {
          zcut = width;
          zcenter = block->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_L ? first : last;
        }
        break;
      case GKYL_GEOMETRY_TOKAMAK_PF_LO_R:
      case GKYL_GEOMETRY_TOKAMAK_PF_UP_L:
      case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO:
      case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP:
      case GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO:
        if (!geometry_inp->position_map->xpt_ctx->compress_divertor) {
          zcut = width;
          zcenter = first; // Plate at the first end, X-point at the last.
        }
        break;
      case GKYL_GEOMETRY_TOKAMAK_PF_LO_L:
      case GKYL_GEOMETRY_TOKAMAK_PF_UP_R:
      case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP:
      case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO:
      case GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP:
        if (!geometry_inp->position_map->xpt_ctx->compress_divertor) {
          zcut = width;
          zcenter = last; // Plate at the last end, X-point at the first.
        }
        break;
      default:
        // Radial-only separatrix compression does not need a poloidal X-point location.
        if (geometry_inp->position_map->xpt_ctx->compression_factor != 0.0) {
          char msg[128];
          snprintf(
            msg, sizeof msg,
            "Poloidal X-point compression is unsupported for tokamak block type %d.", block->ftype
          );
          gkyl_efit_release(efit);
          gkyl_exit(msg);
        }
        break;
    }

    double w = geometry_inp->geo_grid.upper[0] - geometry_inp->geo_grid.lower[0];
    double psisep = geometry_inp->tok_grid_info.use_cubics ? efit->psisep_cubic : efit->psisep;
    gkyl_efit_release(efit);
    gkyl_position_map_set_compression(geometry_inp->position_map, zcut, zcenter, w, psisep);
  } else if (geometry_inp->position_map->id == GKYL_PMAP_CONSTANT_DB_POLYNOMIAL ||
             geometry_inp->position_map->id == GKYL_PMAP_CONSTANT_DB_NUMERIC) {
    // First construct the uniform 3d geometry
    gk_geom_3d = gk_geometry_tok_init(geometry_inp, true);
    gk_geometry_set_position_map_bmag(geometry_inp, gk_geom_3d);
    gkyl_gk_geometry_release(gk_geom_3d);
  }
  // Construct the non-uniform grid
  gk_geom_3d = gk_geometry_tok_init(geometry_inp, true);
  return gk_geom_3d;
}

void
gkyl_gk_geometry_tok_set_grid_extents(
  struct gkyl_efit_inp efit_info, struct gkyl_tok_geo_grid_inp *grid_info, double *theta_lo,
  double *theta_up
)
{
  struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&efit_info, grid_info);
  gkyl_tok_geo_set_extent(grid_info, geo, theta_lo, theta_up);
  gkyl_tok_geo_release(geo);
}

double
gkyl_gk_geometry_tok_separatrix_arc(
  struct gkyl_efit_inp efit_info, const struct gkyl_tok_geo_grid_inp *grid_info
)
{
  struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&efit_info, grid_info);
  double arc = gkyl_tok_geo_separatrix_arc(grid_info, geo);
  gkyl_tok_geo_release(geo);
  return arc;
}

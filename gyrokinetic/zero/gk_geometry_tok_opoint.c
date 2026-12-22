#include <gkyl_gk_geometry_tok_opoint_priv.h>
#include <gkyl_gk_geometry_priv.h>
#include <gkyl_efit_priv.h>
#include <gkyl_tok_geo_optional_priv.h>
#include <gkyl_array_ops.h>
#include <limits.h>
#include <float.h>
#include <math.h>

/**
 * Measure the distance from a point to a finite segment, including collapsed segments.
 *
 * @param r Query radius [m].
 * @param z Query height [m].
 * @param a First endpoint (R,Z) [m].
 * @param b Last endpoint (R,Z) [m].
 * @return Euclidean distance [m].
 */
static double
tok_point_segment_distance(double r, double z, const double a[2], const double b[2])
{
  double dr = b[0] - a[0], dz = b[1] - a[1], norm = dr * dr + dz * dz;
  double t = norm > 0 ? fmax(0.0, fmin(1.0, ((r - a[0]) * dr + (z - a[1]) * dz) / norm)) : 0.0;
  return hypot(r - a[0] - t * dr, z - a[1] - t * dz);
}

/**
 * Sample one physical edge using a thin strip of the production corner mapper.
 *
 * @param geo Equilibrium and contour state.
 * @param inp Block metadata with the sampling grid, preserving its physical bounds.
 * @param pmap Resolved position map.
 * @param world_dim Simulation dimension before grid augmentation.
 * @param edge Edge in counterclockwise computational order: theta-low, psi-high, theta-high, psi-low.
 * @param R Output radii [m], excluding the last vertex shared with the next edge.
 * @param Z Output heights [m].
 * @return True when all edge nodes are finite.
 */
static bool
tok_sample_block_edge(
  struct gkyl_tok_geo *geo, struct gkyl_tok_geo_grid_inp *inp, struct gkyl_position_map *pmap,
  int world_dim, int edge, double *R, double *Z
)
{
  struct gk_geometry up = {.world_dim = world_dim, .grid = inp->cgrid, .basis = inp->cbasis};
  int ghosts[3] = {0};
  gkyl_create_grid_ranges(&up.grid, ghosts, &up.global_ext, &up.global);
  int normal = edge % 2 == 0 ? 2 : 0, along = 2 - normal;
  bool upper = edge == 1 || edge == 2, reverse = edge >= 2;
  int lo[3] = {1, 1, 1}, hi[3] = {up.grid.cells[0], 1, up.grid.cells[2]};
  lo[normal] = hi[normal] = upper ? up.grid.cells[normal] : 1;
  gkyl_range_init(&up.local_ext, 3, lo, hi);
  gkyl_sub_range_init(&up.local, &up.local_ext, lo, hi);
  gk_geometry_set_nodal_ranges(&up);
  gk_geometry_corn_alloc_nodal(&up);
  gk_geometry_corn_alloc_expansions(&up);
  // Keep optional endpoint/trace selection, without running its containment stage.
  if (tok_optional_requested(inp)) {
    struct tok_optional_workspace *work = tok_optional_workspace_new(geo->wall_trial);
    tok_optional_calc_boundary(&up, &up.nrange_corn, geo, inp, pmap, work);
    tok_optional_workspace_release(work);
  } else {
    gkyl_tok_geo_calc(&up, &up.nrange_corn, geo, inp, pmap);
  }

  bool finite = true;
  int idx[3] = {0};
  idx[normal] = upper ? up.nrange_corn.upper[normal] : up.nrange_corn.lower[normal];
  for (int k = 0; k < up.grid.cells[along]; ++k) {
    idx[along] = reverse ? up.nrange_corn.upper[along] - k : up.nrange_corn.lower[along] + k;
    const double *point =
      gkyl_array_cfetch(up.geo_corn.mc2p_nodal, gkyl_range_idx(&up.nrange_corn, idx));
    R[k] = point[0];
    Z[k] = point[1];
    finite &= gkyl_is_dfinite(R[k]) && gkyl_is_dfinite(Z[k]);
  }
  gk_geometry_corn_release_nodal(&up);
  gkyl_array_release(up.geo_corn.mc2p);
  gkyl_array_release(up.geo_corn.mc2nu_pos);
  gkyl_array_release(up.geo_corn.bmag);
  gkyl_array_release(up.geo_corn.bmag_inv);
  gkyl_array_release(up.geo_corn.mc2p_deflated);
  gkyl_array_release(up.geo_corn.mc2nu_pos_deflated);
  return finite;
}

/**
 * Check sampled radial/theta maps before tracing a physical boundary.
 *
 * @param grid Augmented computational grid.
 * @param world_dim Simulation dimension before augmentation.
 * @param pmap Resolved separable position map.
 * @return False for nonfinite values, collapsed intervals or sampled folds.
 */
static bool
tok_opoint_map_resolved(
  const struct gkyl_rect_grid *grid, int world_dim, const struct gkyl_position_map *pmap
)
{
  // A 1x radial map is evaluated only at the requested slice, never across its auxiliary width.
  if (world_dim == 1) {
    double x = grid->lower[0] + 0.5 * (grid->upper[0] - grid->lower[0]), mapped;
    pmap->maps[0](0.0, &x, &mapped, pmap->ctxs[0]);
    if (!gkyl_is_dfinite(mapped)) {
      return false;
    }
  }
  for (int dir = world_dim == 1 ? 2 : 0; dir <= 2; dir += 2) {
    double previous = 0.0, direction = 0.0;
    for (int k = 0; k <= 256; ++k) {
      double x = grid->lower[dir] + (grid->upper[dir] - grid->lower[dir]) * k / 256.0;
      double mapped;
      pmap->maps[dir](0.0, &x, &mapped, pmap->ctxs[dir]);
      if (!gkyl_is_dfinite(mapped)) {
        return false;
      }
      if (k) {
        double step = mapped - previous;
        if (step == 0.0 || (direction != 0.0 && (step > 0.0) != (direction > 0.0))) {
          return false;
        }
        direction = step;
      }
      previous = mapped;
    }
  }
  return true;
}

bool
tok_geometry_classify_points(
  struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_position_map *pmap,
  int world_dim, int count, const double *R, const double *Z, enum tok_point_membership *result
)
{
  if (count == 0) {
    return true;
  }
  for (int k = 0; k < count; ++k) {
    result[k] = TOK_POINT_UNRESOLVED;
  }
  if (world_dim < 1 || world_dim > 3 || inp->cgrid.ndim != 3 || inp->cbasis.poly_order != 1 ||
      !tok_opoint_map_resolved(&inp->cgrid, world_dim, pmap)) {
    return false;
  }
  for (int k = 0; k < count; ++k) {
    if (!gkyl_is_dfinite(R[k]) || !gkyl_is_dfinite(Z[k])) {
      return false;
    }
  }
  struct gkyl_tok_geo_grid_inp sample = *inp;
  double scale =
    fmax(1.0, fmax(fabs(geo->efit->rmax), fmax(fabs(geo->efit->zmin), fabs(geo->efit->zmax))));
  double tolerance = fmax(64 * DBL_EPSILON * scale, 8 * geo->root_param.eps * scale);
  double *old_r = NULL, *old_z = NULL;
  int old_count = 0;
  bool complete = false;
  // Only boundary strips are built: refinement storage and work grow linearly, not quadratically.
  for (int level = 0; level < 7 && !complete; ++level) {
    int cells[3] = {world_dim == 1 ? 1 : 4 << level, 1, 16 << level};
    gkyl_rect_grid_init(&sample.cgrid, 3, inp->cgrid.lower, inp->cgrid.upper, cells);
    int n = 2 * ((world_dim == 1 ? 0 : cells[0]) + cells[2]);
    double *r = gkyl_malloc(n * sizeof(double)), *z = gkyl_malloc(n * sizeof(double));
    int offset = 0;
    bool finite = true;
    for (int edge = 0; edge < 4 && finite; ++edge) {
      // In 1x the radial edges collapse to points. Sample the curve forward and backward.
      if (world_dim == 1 && edge % 2 == 0) {
        continue;
      }
      finite = tok_sample_block_edge(geo, &sample, pmap, world_dim, edge, r + offset, z + offset);
      offset += cells[edge % 2 == 0 ? 0 : 2];
    }
    if (!finite) {
      gkyl_free(r);
      gkyl_free(z);
      break;
    }

    if (old_count) {
      double error = 0.0;
      for (int j = 0; j < old_count; ++j) {
        int next = (j + 1) % old_count;
        double a[2] = {old_r[j], old_z[j]}, b[2] = {old_r[next], old_z[next]};
        error = fmax(error, tok_point_segment_distance(r[2 * j + 1], z[2 * j + 1], a, b));
        error = fmax(error, hypot(r[2 * j] - old_r[j], z[2 * j] - old_z[j]));
      }
      complete = true;
      for (int k = 0; k < count; ++k) {
        double distance = DBL_MAX;
        for (int j = 0; j < n; ++j) {
          int next = (j + 1) % n;
          double a[2] = {r[j], z[j]}, b[2] = {r[next], z[next]};
          distance = fmin(distance, tok_point_segment_distance(R[k], Z[k], a, b));
        }
        // A 1x block is a curve, not the area enclosed by the auxiliary radial cells.
        bool inside = world_dim == 1 ?
                        distance <= tolerance :
                        efit_outline_contains(n, r, z, R[k], Z[k], tolerance, tolerance);
        bool previous =
          world_dim != 1 &&
          efit_outline_contains(old_count, old_r, old_z, R[k], Z[k], tolerance, tolerance);
        if ((inside == previous && distance > 4 * error + tolerance) ||
            (distance <= tolerance && error <= tolerance)) {
          result[k] = inside ? TOK_POINT_INSIDE : TOK_POINT_OUTSIDE;
        } else {
          result[k] = TOK_POINT_UNRESOLVED;
        }
        complete &= result[k] != TOK_POINT_UNRESOLVED;
      }
    }
    gkyl_free(old_r);
    gkyl_free(old_z);
    old_r = r;
    old_z = z;
    old_count = n;
  }
  gkyl_free(old_r);
  gkyl_free(old_z);
  return complete;
}

int
tok_geometry_axis_index(
  const struct gkyl_efit *efit, int count, const double *R, const double *Z, const int *is_o
)
{
  int axis = -1;
  double nearest = DBL_MAX;
  for (int k = 0; k < count; ++k) {
    double distance = hypot(
      (R[k] - efit->rmaxis) / efit->rzgrid_cubic.dx[0],
      (Z[k] - efit->zmaxis_source) / efit->rzgrid_cubic.dx[1]
    );
    if (is_o[k] && distance < nearest) {
      axis = k;
      nearest = distance;
    }
  }
  if (nearest > 2.0) {
    axis = -1;
  }

  return axis;
}

void
tok_geometry_critical_points_release(struct tok_critical_points *points)
{
  gkyl_free(points->R);
  gkyl_free(points->Z);
  gkyl_free(points->psi);
  gkyl_free(points->is_o);
  *points = (struct tok_critical_points){0};
}

bool
tok_geometry_critical_points(
  struct gkyl_efit *efit, int initial_capacity, struct tok_critical_points *points
)
{
  // Preserve integer headroom for both reflected copies and the scan's 25 seeds/cell.
  if (efit->rzlocal_cubic.volume <= 0 || efit->rzlocal_cubic.volume > INT_MAX / 50) {
    return false;
  }
  int limit = 25 * (int)efit->rzlocal_cubic.volume;
  int capacity = GKYL_MIN2(limit, GKYL_MAX2(1, initial_capacity));
  while (true) {
    points->R = gkyl_realloc(points->R, capacity * sizeof(double));
    points->Z = gkyl_realloc(points->Z, capacity * sizeof(double));
    points->psi = gkyl_realloc(points->psi, capacity * sizeof(double));
    points->is_o = gkyl_realloc(points->is_o, capacity * sizeof(int));
    points->capacity = capacity;
    points->count =
      gkyl_efit_critical_points(efit, capacity, points->R, points->Z, points->psi, points->is_o);
    if (points->count <= capacity) {
      return true;
    }
    // A truncated catalogue can overcount duplicates. Its count is an upper bound,
    // not a counting-pass oracle; rerun with storage for all returned candidates.
    capacity = GKYL_MIN2(limit, GKYL_MAX2(2 * capacity, points->count));
  }
}

bool
tok_geometry_check_opoints_catalogue(
  struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_position_map *pmap,
  int world_dim, bool set_extents, const struct tok_critical_points *points
)
{
  struct gkyl_efit *efit = geo->efit;
  int count = points->count;
  // Keep the shared catalogue immutable while compacting this block's extra O-points.
  double *R = gkyl_malloc(count * sizeof(double));
  double *Z = gkyl_malloc(count * sizeof(double));
  double *psi = gkyl_malloc(count * sizeof(double));
  const int *is_o = points->is_o;
  bool ok = true;
  int axis = tok_geometry_axis_index(efit, count, points->R, points->Z, is_o);

  int n = 0;
  // Compact into block-local storage. Arbitrary maps are never bounded by endpoint samples.
  for (int k = 0; k < count; ++k) {
    if (!is_o[k] || k == axis) {
      continue;
    }
    if (efit->limiter_xpt_filter &&
        !efit_outline_contains(
          efit->limiter_n, efit->limiter_R, efit->limiter_Z, points->R[k], points->Z[k],
          8 * DBL_EPSILON * fmax(fabs(efit->rmin), fabs(efit->rmax)),
          8 * DBL_EPSILON * fmax(fabs(efit->zmin), fabs(efit->zmax))
        )) {
      continue;
    }
    R[n] = points->R[k];
    Z[n] = points->Z[k];
    psi[n] = points->psi[k];
    ++n;
  }
  if (n > 0 && ok) {
    int total = efit->reflect ? 2 * n : n;
    double *qr = gkyl_malloc(total * sizeof(double)), *qz = gkyl_malloc(total * sizeof(double));
    enum tok_point_membership *membership = gkyl_malloc(total * sizeof(*membership));
    for (int k = 0; k < total; ++k) {
      qr[k] = R[k % n];
      qz[k] = k < n ? Z[k] : -Z[k - n];
    }
    struct gkyl_tok_geo_grid_inp block = *inp;
    if (set_extents) {
      double lower[3], upper[3];
      memcpy(lower, block.cgrid.lower, sizeof lower);
      memcpy(upper, block.cgrid.upper, sizeof upper);
      gkyl_tok_geo_set_extent(&block, geo, &lower[2], &upper[2]);
      gkyl_rect_grid_init(&block.cgrid, 3, lower, upper, inp->cgrid.cells);
    }
    ok = tok_geometry_classify_points(geo, &block, pmap, world_dim, total, qr, qz, membership);
    for (int k = 0; k < total; ++k) {
      if (membership[k] == TOK_POINT_UNRESOLVED) {
        fprintf(
          stderr,
          "GKYL_OPOINT_PREFLIGHT status=FAIL name=%s R=%.17g Z=%.17g reason=physical_region_unresolved\n",
          efit->name, qr[k], qz[k]
        );
      }
      if (membership[k] == TOK_POINT_INSIDE) {
        fprintf(
          stderr,
          "GKYL_OPOINT_PREFLIGHT status=FAIL name=%s R=%.17g Z=%.17g psi=%.17g reason=o_point_in_physical_block\n",
          efit->name, qr[k], qz[k], psi[k % n]
        );
        ok = false;
      }
    }
    if (!ok) {
      fprintf(stderr, "GKYL_OPOINT_PREFLIGHT name=%s physical_region_check=failed\n", efit->name);
    }
    gkyl_free(qr);
    gkyl_free(qz);
    gkyl_free(membership);
  }
  if (ok && inp->is_verbose) {
    fprintf(
      stdout, "GKYL_OPOINT_PREFLIGHT status=PASS name=%s candidates=%d scope=physical_block\n",
      efit->name, n
    );
  }
  gkyl_free(R);
  gkyl_free(Z);
  gkyl_free(psi);
  return ok;
}

bool
tok_geometry_check_opoints(
  struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_position_map *pmap,
  int world_dim, bool set_extents
)
{
  struct tok_critical_points points = {0};
  if (!tok_geometry_critical_points(geo->efit, 32, &points)) {
    return false;
  }
  bool ok = tok_geometry_check_opoints_catalogue(geo, inp, pmap, world_dim, set_extents, &points);
  tok_geometry_critical_points_release(&points);
  return ok;
}

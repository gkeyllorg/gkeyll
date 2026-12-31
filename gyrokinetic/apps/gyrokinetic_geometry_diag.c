#include <gkyl_gyrokinetic_geometry_diag_priv.h>
#include <gkyl_array_rio.h>
#include <errno.h>
#include <float.h>

/**
 * Copy an optional field to the host when its diagnostic is requested.
 *
 * @param source Array to copy, on either host or device.
 * @return Host copy owned by the caller.
 */
static struct gkyl_array *
gk_geometry_diag_host(const struct gkyl_array *source)
{
  struct gkyl_array *host = gkyl_array_new(source->type, source->ncomp, source->size);
  gkyl_array_copy(host, source);
  return host;
}

FILE *
gk_geometry_diag_open(struct gkyl_comm *comm, const char *path, bool write_here)
{
  FILE *stream = write_here ? fopen(path, "w") : NULL;
  int64_t failed = write_here && !stream, any_failed;
  if (failed) {
    fprintf(stderr, "Unable to open optional geometry diagnostic '%s': %s\n", path, strerror(errno));
  }

  // Skip the report collectively if any requested file could not be opened.
  gkyl_comm_allreduce_host(comm, GKYL_INT_64, GKYL_MAX, 1, &failed, &any_failed);
  if (any_failed) {
    if (stream) {
      fclose(stream);
      remove(path);
    }

    int rank;
    gkyl_comm_get_rank(comm, &rank);
    if (!rank) {
      fprintf(stderr, "Skipping optional geometry diagnostic on all participating ranks.\n");
    }
    return NULL;
  }

  return stream;
}

void
gk_geometry_diag_close(struct gkyl_comm *comm, FILE *stream, const char *label)
{
  // Preserve buffered write failures as well as failures reported at close.
  int64_t failed = stream && ferror(stream), any_failed;
  if (stream && fclose(stream)) {
    failed = 1;
  }

  // All participating ranks agree on failure; only rank zero prints the warning.
  gkyl_comm_allreduce_host(comm, GKYL_INT_64, GKYL_MAX, 1, &failed, &any_failed);
  int rank;
  gkyl_comm_get_rank(comm, &rank);
  if (any_failed && !rank) {
    fprintf(stderr, "Optional geometry diagnostic '%s' is incomplete: write/close failed.\n", label);
  }
}

void
gk_geometry_diag_string(FILE *stream, const char *value)
{
  // Escape JSON delimiters and control characters within the quoted string.
  fputc('"', stream);
  for (const unsigned char *cursor = (const unsigned char *)value; *cursor; ++cursor) {
    if (*cursor == '"' || *cursor == '\\') {
      fputc('\\', stream);
      fputc(*cursor, stream);
    } else if (*cursor < 32) {
      fprintf(stream, "\\u%04x", *cursor);
    } else {
      fputc(*cursor, stream);
    }
  }
  fputc('"', stream);
}

void
gk_geometry_diag_numbers(FILE *stream, const char *names, const double *values, int count)
{
  for (int k = 0; k < count; ++k) {
    const char *end = strchr(names, ',');
    if (k) {
      fputc(',', stream);
    }
    fprintf(stream, "\"%.*s\":", (int)(end ? end - names : strlen(names)), names);

    // JSON has no NaN or infinity; large sentinel values also mean unavailable.
    if (gkyl_is_dfinite(values[k]) && fabs(values[k]) < 1e300) {
      fprintf(stream, "%.17g", values[k]);
    } else {
      fputs("null", stream);
    }

    if (end) {
      names = end + 1;
    }
  }
}

int
gk_geometry_diag_records(
  const char *path, const char *description, const char *components, const char *sampling,
  const struct gkyl_gyrokinetic_app *app, const struct gkyl_array *records,
  const struct gkyl_msgpack_map_elem *extra, int extra_count
)
{
  if (!records->size) {
    return 0;
  }

  // Store one record per cell on a sample-index grid, not a physical-space grid.
  double lower[] = {0.}, upper[] = {(double)records->size};
  int cells[] = {(int)records->size};
  struct gkyl_rect_grid grid;
  struct gkyl_range range;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);
  gkyl_range_init_from_shape(&range, 1, cells);

  // Combine the common record description with any report-specific metadata.
  struct gkyl_msgpack_map_elem fields[] = {
    {.key = "Description", .elem_type = GKYL_MP_STRING, .cval = (char *)description},
    {.key = "value_form", .elem_type = GKYL_MP_STRING, .cval = "records"},
    {.key = "components", .elem_type = GKYL_MP_STRING, .cval = (char *)components},
    {.key = "sampling", .elem_type = GKYL_MP_STRING, .cval = (char *)sampling},
    {.key = "coordinate", .elem_type = GKYL_MP_STRING, .cval = "sample_index"},
  };
  int lengths[] = {app->io_meta_basic_len, sizeof fields / sizeof fields[0], extra_count};
  const struct gkyl_msgpack_map_elem *list[] = {app->io_meta_basic, fields, extra};
  struct gkyl_msgpack_data *meta = gkyl_msgpack_create_union(3, lengths, list);

  int status = gkyl_grid_sub_array_write(&grid, &range, meta, records, path);
  gkyl_msgpack_data_release(meta);
  return status;
}

// Rank-local extrema and validity counts for one nodal geometry array.
struct metric_diag_stats {
  long nodes; // Number of scanned nodes.
  long bad_jacobgeo; // Nonfinite or nonpositive volume factors.
  long bad_bmag; // Nonfinite or nonpositive magnetic-field magnitudes.
  long bad_gdiag; // Nodes with any invalid diagonal metric component.
  double min_jacobgeo, max_jacobgeo, min_abs_jacobgeo; // Valid volume-factor extrema.
  double min_bmag, max_bmag; // Valid magnetic-field extrema.
  double min_g11, min_g22, min_g33; // Valid diagonal metric minima.
  double max_g11, max_g22, max_g33; // Valid diagonal metric maxima.
  int min_abs_jacobgeo_idx[3]; // Local node index at minimum volume factor.
  int max_g11_idx[3]; // Local node index at maximum g11.
  int max_g22_idx[3]; // Local node index at maximum g22.
  int max_g33_idx[3]; // Local node index at maximum g33.
};

/**
 * Initialize empty valid sets; extrema are unavailable until a sample is accepted.
 *
 * @param s Statistics to initialize.
 */
static void
metric_diag_stats_init(struct metric_diag_stats *s)
{
  s->nodes = 0;
  s->bad_jacobgeo = 0;
  s->bad_bmag = 0;
  s->bad_gdiag = 0;

  // Seed extrema so the first valid sample replaces each bound.
  s->min_jacobgeo = DBL_MAX;
  s->max_jacobgeo = -DBL_MAX;
  s->min_abs_jacobgeo = DBL_MAX;
  s->min_bmag = DBL_MAX;
  s->max_bmag = -DBL_MAX;
  s->min_g11 = DBL_MAX;
  s->min_g22 = DBL_MAX;
  s->min_g33 = DBL_MAX;
  s->max_g11 = -DBL_MAX;
  s->max_g22 = -DBL_MAX;
  s->max_g33 = -DBL_MAX;

  // Locations remain placeholders until their corresponding extrema are found.
  for (int d = 0; d < 3; ++d) {
    s->min_abs_jacobgeo_idx[d] = 0;
    s->max_g11_idx[d] = 0;
    s->max_g22_idx[d] = 0;
    s->max_g33_idx[d] = 0;
  }
}

/**
 * Accumulate one finite sample into the requested extrema.
 *
 * @param v Valid sample value.
 * @param minv Minimum to update.
 * @param maxv Maximum to update.
 */
static void
metric_diag_update_minmax(double v, double *minv, double *maxv)
{
  if (v < *minv) {
    *minv = v;
  }
  if (v > *maxv) {
    *maxv = v;
  }
}

/**
 * Scan local nodes, keeping separate validity counts for each physical quantity.
 *
 * @param s Statistics to accumulate into.
 * @param range Local nodal range to scan.
 * @param jacobgeo Host array of nodal volume factors.
 * @param bmag Host array of nodal magnetic-field magnitudes.
 * @param g_ij Host array of nodal symmetric metric components.
 */
static void
metric_diag_scan(
  struct metric_diag_stats *s, const struct gkyl_range *range, const struct gkyl_array *jacobgeo,
  const struct gkyl_array *bmag, const struct gkyl_array *g_ij
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(range, iter.idx);
    const double *j_n = gkyl_array_cfetch(jacobgeo, linidx);
    const double *b_n = gkyl_array_cfetch(bmag, linidx);
    const double *g_n = gkyl_array_cfetch(g_ij, linidx);

    s->nodes++;

    // Accept positive volume factors and record the smallest one's location.
    if (!gkyl_is_dfinite(j_n[0]) || j_n[0] <= 0.0) {
      s->bad_jacobgeo++;
    } else {
      metric_diag_update_minmax(j_n[0], &s->min_jacobgeo, &s->max_jacobgeo);
      double abs_j = fabs(j_n[0]);
      if (abs_j < s->min_abs_jacobgeo) {
        s->min_abs_jacobgeo = abs_j;
        for (int d = 0; d < range->ndim; ++d) {
          s->min_abs_jacobgeo_idx[d] = iter.idx[d];
        }
      }
    }

    // Field validity is independent of the volume factor and metric checks.
    if (!gkyl_is_dfinite(b_n[0]) || b_n[0] <= 0.0) {
      s->bad_bmag++;
    } else {
      metric_diag_update_minmax(b_n[0], &s->min_bmag, &s->max_bmag);
    }

    // Accept metric extrema only when all three diagonal entries are valid.
    if (!gkyl_is_dfinite(g_n[0]) || !gkyl_is_dfinite(g_n[3]) || !gkyl_is_dfinite(g_n[5]) ||
        g_n[0] <= 0.0 || g_n[3] <= 0.0 || g_n[5] <= 0.0) {
      s->bad_gdiag++;
    } else {
      metric_diag_update_minmax(g_n[0], &s->min_g11, &s->max_g11);
      metric_diag_update_minmax(g_n[3], &s->min_g22, &s->max_g22);
      metric_diag_update_minmax(g_n[5], &s->min_g33, &s->max_g33);

      // Retain a local node index for each diagonal maximum, including ties.
      if (g_n[0] >= s->max_g11) {
        for (int d = 0; d < range->ndim; ++d) {
          s->max_g11_idx[d] = iter.idx[d];
        }
      }
      if (g_n[3] >= s->max_g22) {
        for (int d = 0; d < range->ndim; ++d) {
          s->max_g22_idx[d] = iter.idx[d];
        }
      }
      if (g_n[5] >= s->max_g33) {
        for (int d = 0; d < range->ndim; ++d) {
          s->max_g33_idx[d] = iter.idx[d];
        }
      }
    }
  }
}

/**
 * Serialize extrema with null rather than sentinel values for empty valid sets.
 *
 * @param stream Open JSON output stream.
 * @param range Local nodal range to summarize.
 * @param jacobian Nodal volume factors, on host or device.
 * @param bmag Nodal magnetic-field magnitudes, on host or device.
 * @param metric Nodal symmetric metric components, on host or device.
 */
static void
gk_geometry_diag_metric(
  FILE *stream, const struct gkyl_range *range, const struct gkyl_array *jacobian,
  const struct gkyl_array *bmag, const struct gkyl_array *metric
)
{
  // Scan host copies so the same reduction works for CPU and GPU geometry.
  struct gkyl_array *j_ho = gk_geometry_diag_host(jacobian), *b_ho = gk_geometry_diag_host(bmag),
                    *g_ho = gk_geometry_diag_host(metric);
  struct metric_diag_stats stats;
  metric_diag_stats_init(&stats);
  metric_diag_scan(&stats, range, j_ho, b_ho, g_ho);

  // Pack values in the same order as the JSON field names below.
  double values[] = {
    stats.nodes,
    stats.bad_jacobgeo,
    stats.bad_bmag,
    stats.bad_gdiag,
    stats.min_jacobgeo,
    stats.max_jacobgeo,
    stats.min_bmag,
    stats.max_bmag,
    stats.min_g11,
    stats.min_g22,
    stats.min_g33,
    stats.max_g11,
    stats.max_g22,
    stats.max_g33,
    stats.min_abs_jacobgeo_idx[0],
    stats.min_abs_jacobgeo_idx[1],
    stats.min_abs_jacobgeo_idx[2],
    stats.max_g11_idx[0],
    stats.max_g11_idx[1],
    stats.max_g11_idx[2],
    stats.max_g22_idx[0],
    stats.max_g22_idx[1],
    stats.max_g22_idx[2],
    stats.max_g33_idx[0],
    stats.max_g33_idx[1],
    stats.max_g33_idx[2]
  };

  // An empty valid set has no extremum location, even if node zero exists.
  for (int d = 0; d < 3; ++d) {
    if (stats.nodes == stats.bad_jacobgeo || d >= range->ndim) {
      values[14 + d] = gkyl_get_dnan();
    }
    if (stats.nodes == stats.bad_gdiag || d >= range->ndim) {
      values[17 + d] = values[20 + d] = values[23 + d] = gkyl_get_dnan();
    }
  }

  gk_geometry_diag_numbers(
    stream,
    "nodes,bad_jacobian,bad_bmag,bad_gdiag,min_jacobian,max_jacobian,min_bmag,max_bmag,min_g11,min_g22,min_g33,max_g11,max_g22,max_g33,min_j_idx0,min_j_idx1,min_j_idx2,max_g11_idx0,max_g11_idx1,max_g11_idx2,max_g22_idx0,max_g22_idx1,max_g22_idx2,max_g33_idx0,max_g33_idx1,max_g33_idx2",
    values, sizeof values / sizeof values[0]
  );

  gkyl_array_release(j_ho);
  gkyl_array_release(b_ho);
  gkyl_array_release(g_ho);
}

void
gyrokinetic_app_write_geometry_diagnostics(struct gkyl_gyrokinetic_app *app)
{
  const struct gk_geometry *geo = app->gk_geom;
  if (!geo->write_diagnostics) {
    return;
  }

  int rank;
  gkyl_comm_get_rank(app->comm, &rank);

  // Equilibrium selection is shared within the block, so only rank zero writes it.
  if (geo->xpoint_diagnostic) {
    cstr path = cstr_from_fmt("%sgeometry_xpoints.json", app->io_prefix);
    FILE *stream = gk_geometry_diag_open(app->comm, path.str, rank == 0);
    if (stream) {
      fputs("{\"Description\":\"Selected equilibrium X-points.\",\"app\":", stream);
      gk_geometry_diag_string(stream, app->name);

      // Include the source equilibrium name when the geometry metadata has one.
      for (int k = 0; k < geo->io_meta_basic_len; ++k) {
        const struct gkyl_msgpack_map_elem *field = &geo->io_meta_basic[k];
        if (!strcmp(field->key, "geqdsk_file")) {
          fputs(",\"equilibrium\":", stream);
          gk_geometry_diag_string(stream, field->cval);
        }
      }

      fputc(',', stream);
      gk_geometry_diag_numbers(
        stream,
        "reflect,cubic_n,cubic_psisep,cubic_R0,cubic_Z0,cubic_R1,cubic_Z1,quadratic_n,quadratic_psisep,quadratic_R0,quadratic_Z0,quadratic_R1,quadratic_Z1,raw_quadratic_found,raw_quadratic_R,raw_quadratic_Z,raw_quadratic_psi,raw_quadratic_distance_cells,fallback_to_cubic",
        gkyl_array_cfetch(geo->xpoint_diagnostic, 0), 19
      );
      fputs("}\n", stream);
    }

    gk_geometry_diag_close(app->comm, stream, "X-points");
    cstr_drop(&path);
  }

  // Each rank reports its own interior and surface metric statistics.
  cstr path = cstr_from_fmt("%sgeometry_metrics_rank%d.json", app->io_prefix, rank);
  FILE *stream = gk_geometry_diag_open(app->comm, path.str, true);
  if (stream) {
    fputs("{\"Description\":\"Nodal metric extrema and invalid counts.\",\"app\":", stream);
    gk_geometry_diag_string(stream, app->name);
    fprintf(stream, ",\"rank\":%d,\"records\":[{\"location\":\"interior\",", rank);
    gk_geometry_diag_metric(
      stream, &geo->nrange_int, geo->geo_int.jacobgeo_nodal, geo->geo_int.bmag_nodal,
      geo->geo_int.g_ij_nodal
    );
    fputc('}', stream);

    for (int d = 0; d < app->cdim; ++d) {
      fprintf(stream, ",{\"location\":\"surface\",\"direction\":%d,", d);
      gk_geometry_diag_metric(
        stream, &geo->nrange_surf[d], geo->geo_surf[d].jacobgeo_nodal, geo->geo_surf[d].bmag_nodal,
        geo->geo_surf[d].g_ij_nodal
      );
      fputc('}', stream);
    }
    fputs("]}\n", stream);
  }

  gk_geometry_diag_close(app->comm, stream, "metrics");
  cstr_drop(&path);

  // Optional tokamak maps retain cell-arc records for output at this stage.
  int64_t failed = 0, any_failed;
  if (geo->theta_arc_diagnostic) {
    path = cstr_from_fmt("%sgeometry_theta_arc_rank%d.gkyl", app->io_prefix, rank);
    failed = gk_geometry_diag_records(
      path.str, "Theta-cell poloidal arclength.",
      "radial_corner,theta_cell,psi,R0,Z0,R1,Z1,arc,valid",
      "radial corners; theta cells; first alpha slice; rank-local indices", app,
      geo->theta_arc_diagnostic, NULL, 0
    );
    cstr_drop(&path);
  }

  // Participate in failure agreement even when this rank has no arc records.
  gkyl_comm_allreduce_host(app->comm, GKYL_INT_64, GKYL_MAX, 1, &failed, &any_failed);
  if (any_failed && !rank) {
    fprintf(stderr, "Optional theta arc diagnostic write failed.\n");
  }
}

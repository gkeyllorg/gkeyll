#pragma once

#include <gkyl_gyrokinetic_priv.h>

/**
 * Open optional output collectively; a failure suppresses the report on all ranks.
 *
 * @param comm Participating communicator.
 * @param path Local output path.
 * @param write_here Whether this rank writes.
 * @return Local stream, or NULL on failure or non-writing ranks.
 */
FILE *gk_geometry_diag_open(struct gkyl_comm *comm, const char *path, bool write_here);

/**
 * Close optional output and report failures collectively.
 *
 * @param comm Participating communicator.
 * @param stream Local stream, possibly NULL.
 * @param label Report name.
 */
void gk_geometry_diag_close(struct gkyl_comm *comm, FILE *stream, const char *label);

/**
 * Write a JSON string, escaping control characters and quotes.
 *
 * @param stream Output stream.
 * @param value String to write.
 */
void gk_geometry_diag_string(FILE *stream, const char *value);

/**
 * Write named numerical members of a JSON object, using null for unavailable values.
 *
 * @param stream Output stream.
 * @param names Comma-separated member names (one per value).
 * @param values Values to write.
 * @param count Number of values; no leading/trailing object delimiter is written.
 */
void gk_geometry_diag_numbers(FILE *stream, const char *names, const double *values, int count);

/**
 * Write a rank-local record array on a sample-index grid.
 *
 * @param path Output filename.
 * @param description Short description.
 * @param components Comma-separated component names.
 * @param sampling Sampling convention; coordinates are carried in the records.
 * @param app Owning application, whose basic metadata is included.
 * @param records Host array with one sample per row.
 * @param extra Additional metadata, or NULL when extra_count is zero.
 * @param extra_count Number of additional metadata entries.
 * @return Nonzero on write failure.
 */
int gk_geometry_diag_records(
  const char *path, const char *description, const char *components, const char *sampling,
  const struct gkyl_gyrokinetic_app *app, const struct gkyl_array *records,
  const struct gkyl_msgpack_map_elem *extra, int extra_count
);

/**
 * Write optional block-local X-point, metric, and arclength diagnostics.
 *
 * @param app Constructed application, on all block ranks.
 */
void gyrokinetic_app_write_geometry_diagnostics(struct gkyl_gyrokinetic_app *app);

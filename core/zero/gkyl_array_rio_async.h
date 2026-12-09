#pragma once

#include <stddef.h>

#include <gkyl_array.h>
#include <gkyl_array_rio.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

EXTERN_C_BEG

/**
 * Asynchronous .gkyl array writer.
 *
 * A writer owns one background thread and a bounded queue of pending writes.
 * gkyl_array_rio_async_write snapshots the requested range (from host or
 * device memory, through reusable pinned staging memory) before returning, so
 * the caller may immediately reuse or overwrite the source array. The
 * background thread then writes each snapshot to an exclusive temporary file
 * in the destination directory and atomically renames it into place, so
 * readers never observe a partially written file.
 *
 * All CUDA calls (including pinned staging allocation and the device-to-host
 * copy) are made on the caller thread; the worker thread only touches host
 * memory. Distinct writers are independent.
 */
struct gkyl_array_rio_async;

/**
 * Create an asynchronous writer.
 *
 * @param max_pending Maximum number of writes staged, queued or in progress.
 *   Zero selects the default of 2 (double buffering).
 * @return New writer, or NULL if max_pending overflows size_t, memory is
 *   exhausted, or the worker thread could not be created.
 */
struct gkyl_array_rio_async *gkyl_array_rio_async_new(size_t max_pending);

/**
 * Snapshot and enqueue a write of the grid and the cells of 'range' of 'arr'
 * in the standard .gkyl format. The range may be a sub-range or a slice of
 * the array's layout (as created by gkyl_range_deflate); the bytes written
 * are identical to those of gkyl_grid_sub_array_write for the same arguments.
 *
 * The data, metadata, file name and grid are copied before this function
 * returns. If max_pending writes are already staged, queued or in progress the
 * call blocks until one finishes. Device snapshots are copied by a single
 * bulk device-to-host transfer on the calling thread's default CUDA stream
 * (callers producing data on a non-blocking stream must synchronize it first).
 *
 * @param writer Writer object.
 * @param grid Grid object to write.
 * @param range Range describing portion of the array to output.
 * @param meta Meta-data to write. Set to NULL or 0 if no metadata.
 * @param arr Array object to write (host or device).
 * @param fname Name of output file (include .gkyl extension).
 * @return GKYL_ARRAY_RIO_SUCCESS if the write was enqueued, or an error
 *   status if the snapshot could not be taken. Errors are sticky: after a
 *   failed write or flush every later write returns the first error.
 */
enum gkyl_array_rio_status gkyl_array_rio_async_write(
  struct gkyl_array_rio_async *writer, const struct gkyl_rect_grid *grid,
  const struct gkyl_range *range, const struct gkyl_msgpack_data *meta,
  const struct gkyl_array *arr, const char *fname
);

/**
 * Return the number of writes currently staged, queued or in progress. This
 * is intended for tests and diagnostics; it never exceeds max_pending.
 *
 * @param writer Writer object.
 * @return Number of writes in flight (0 for a NULL writer).
 */
size_t gkyl_array_rio_async_in_flight(struct gkyl_array_rio_async *writer);

/**
 * Wait until every enqueued write has completed. The first error encountered
 * by any write is sticky and is returned by this and all later calls.
 *
 * @param writer Writer object.
 * @return Status of the writer (GKYL_ARRAY_RIO_SUCCESS if all writes
 *   succeeded).
 */
enum gkyl_array_rio_status gkyl_array_rio_async_flush(struct gkyl_array_rio_async *writer);

/**
 * Flush all pending writes, stop and join the worker thread, and free all
 * resources owned by the writer. The writer pointer is invalid afterwards.
 *
 * The caller must be quiescent: no other thread may call write or flush on
 * this writer concurrently with release.
 *
 * Safe to call after an error and with no enqueued writes.
 *
 * @param writer Writer object (may be NULL).
 * @return Final status of the writer.
 */
enum gkyl_array_rio_status gkyl_array_rio_async_release(struct gkyl_array_rio_async *writer);

EXTERN_C_END

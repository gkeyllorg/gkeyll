#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <gkyl_array_rio_async.h>
#include <gkyl_array_rio_format_desc.h>
#include <gkyl_array_rio_priv.h>
#include <gkyl_elem_type_priv.h>

#ifdef GKYL_HAVE_CUDA
#include <cuda_runtime.h>
#endif

// Reusable staging buffer. Every slot is allocated, grown and freed on the
// caller thread; the worker thread only reads the bytes in it. Pinned slots use
// cudaHostAlloc so device-to-host copies go straight into host memory that the
// worker can read, and no CUDA call is ever made off the caller thread.
struct rio_async_slot {
  char *buf;
  size_t cap;
  bool pinned;
  bool busy;
};

// One pending write: a self-contained snapshot of everything the worker thread
// needs. Nothing in a job points back into caller-owned memory. The data field
// points into the slot reserved for this job and stays valid until the worker
// releases the slot.
struct rio_async_job {
  struct gkyl_rect_grid grid;
  struct gkyl_range range;
  enum gkyl_elem_type etype;
  size_t esznc;
  uint64_t tot_cells;
  char *meta;
  size_t meta_sz;
  char *fname;
  char *tmpfname; // mkstemp template, replaced in place by the actual name
  char *data; // slot buffer holding the bounding span of the array data
  size_t nbytes; // bytes in the file's data section
  size_t span_bytes; // bytes in data
  long first_lin; // array cell index of data[0]
  size_t slot;
};

struct gkyl_array_rio_async {
  pthread_mutex_t lock;
  pthread_cond_t cond; // queue space, idle and shutdown transitions
  pthread_t worker;
  bool worker_started;
  bool shutdown;

  size_t max_pending;
  struct rio_async_job *jobs;
  struct rio_async_slot *slots;
  size_t head, tail, count; // queued jobs (not yet picked up by the worker)
  size_t in_flight; // staging, queued or being written

  enum gkyl_array_rio_status status; // first error, sticky
};

// Directory containing fname, allocated with malloc. Returns NULL on failure.
static char *
rio_async_dirname(const char *fname)
{
  const char *slash = strrchr(fname, '/');
  if (!slash) {
    char *dir = malloc(2);
    if (dir) {
      memcpy(dir, ".", 2);
    }
    return dir;
  }
  size_t len = slash == fname ? 1 : (size_t)(slash - fname);
  char *dir = malloc(len + 1);
  if (dir) {
    memcpy(dir, fname, len);
    dir[len] = '\0';
  }
  return dir;
}

// Short, unpredictable temporary name in the destination directory. Using a
// fixed-length template keeps the basename well below NAME_MAX even when the
// final file name uses the full limit.
static char *
rio_async_tmp_template(const char *fname)
{
  char *dir = rio_async_dirname(fname);
  if (!dir) {
    return 0;
  }
  static const char suffix[] = "/.gkyltmp.XXXXXX";
  size_t dirlen = strlen(dir);
  char *tmp = malloc(dirlen + sizeof(suffix));
  if (tmp) {
    memcpy(tmp, dir, dirlen);
    memcpy(tmp + dirlen, suffix, sizeof(suffix));
  }
  free(dir);
  return tmp;
}

// Best-effort durability of the rename itself: ignore unsupported-filesystem
// errnos (EINVAL/EROFS/ENOTSUP/EOPNOTSUPP), but propagate real I/O errors.
static enum gkyl_array_rio_status
rio_async_sync_dir(const char *fname)
{
  char *dir = rio_async_dirname(fname);
  if (!dir) {
    return GKYL_ARRAY_RIO_FOPEN_FAILED;
  }
  int flags = O_RDONLY;
#ifdef O_DIRECTORY
  flags |= O_DIRECTORY;
#endif
  enum gkyl_array_rio_status status = GKYL_ARRAY_RIO_SUCCESS;
  int fd = open(dir, flags);
  if (fd < 0) {
    int err = errno;
    bool ignorable = (err == EINVAL || err == EROFS || err == ENOTSUP || err == EACCES);
#ifdef EOPNOTSUPP
    ignorable = ignorable || (err == EOPNOTSUPP);
#endif
    if (!ignorable) {
      status = GKYL_ARRAY_RIO_FOPEN_FAILED;
    }
  } else {
    if (0 != fsync(fd)) {
      int err = errno;
      bool ignorable = (err == EINVAL || err == EROFS || err == ENOTSUP);
#ifdef EOPNOTSUPP
      ignorable = ignorable || (err == EOPNOTSUPP);
#endif
      if (!ignorable) {
        status = GKYL_ARRAY_RIO_FREAD_FAILED;
      }
    }
    if (0 != close(fd) && status == GKYL_ARRAY_RIO_SUCCESS) {
      status = GKYL_ARRAY_RIO_FREAD_FAILED;
    }
  }
  free(dir);
  return status;
}

static void
rio_async_job_free(struct rio_async_job *job)
{
  free(job->meta);
  free(job->fname);
  free(job->tmpfname);
  *job = (struct rio_async_job){0};
}

// Copy the bounding span of range (in the array's layout) into the job's
// slot. For device arrays this is a single bulk D2H copy, performed here on
// the caller thread; the worker only walks the span on the host.
static enum gkyl_array_rio_status
rio_async_stage(
  struct gkyl_array_rio_async *writer, size_t slot_idx, struct rio_async_job *job,
  const struct gkyl_array *arr, const struct gkyl_range *range
)
{
  if (range->volume < 0) {
    return GKYL_ARRAY_RIO_DATA_MISMATCH;
  }
  if (range->volume > 0 && (arr->esznc == 0 || (uint64_t)range->volume > SIZE_MAX / arr->esznc)) {
    return GKYL_ARRAY_RIO_DATA_MISMATCH;
  }
  job->nbytes = range->volume > 0 ? (size_t)range->volume * arr->esznc : (size_t)0;
  job->span_bytes = 0;
  job->first_lin = 0;

  bool on_dev = gkyl_array_is_cu_dev(arr);
  if (range->volume > 0) {
    long first = gkyl_range_idx(range, range->lower);
    long last = gkyl_range_idx(range, range->upper);
    if (first < 0 || last < first || (size_t)last >= arr->size) {
      return GKYL_ARRAY_RIO_DATA_MISMATCH;
    }
    uint64_t span_cells = (uint64_t)(last - first) + 1;
    if (span_cells > SIZE_MAX / arr->esznc) {
      return GKYL_ARRAY_RIO_DATA_MISMATCH;
    }
    job->span_bytes = (size_t)span_cells * arr->esznc;
    job->first_lin = first;
  }

  struct rio_async_slot *slot = &writer->slots[slot_idx];
  if (slot->pinned != on_dev || slot->cap < job->span_bytes) {
    // Allocate the replacement first so a failure leaves the old slot intact.
    char *buf = 0;
    if (job->span_bytes > 0) {
      if (on_dev) {
#ifdef GKYL_HAVE_CUDA
        if (cudaHostAlloc((void **)&buf, job->span_bytes, cudaHostAllocDefault) != cudaSuccess) {
          return GKYL_ARRAY_RIO_FOPEN_FAILED;
        }
#else
        return GKYL_ARRAY_RIO_DATA_MISMATCH;
#endif
      } else {
        buf = malloc(job->span_bytes);
        if (!buf) {
          return GKYL_ARRAY_RIO_FOPEN_FAILED;
        }
      }
    }
    if (slot->buf) {
      if (slot->pinned) {
#ifdef GKYL_HAVE_CUDA
        cudaFreeHost(slot->buf);
#endif
      } else {
        free(slot->buf);
      }
    }
    slot->buf = buf;
    slot->cap = job->span_bytes;
    slot->pinned = on_dev;
  }
  job->data = slot->buf;
  job->slot = slot_idx;

  if (job->span_bytes == 0) {
    return GKYL_ARRAY_RIO_SUCCESS;
  }
  const char *src = (const char *)arr->data + (size_t)job->first_lin * arr->esznc;
  if (on_dev) {
#ifdef GKYL_HAVE_CUDA
    // Synchronous: the snapshot must be complete before the caller can reuse
    // or overwrite the array.
    if (cudaMemcpy(job->data, src, job->span_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
      return GKYL_ARRAY_RIO_FREAD_FAILED;
    }
#else
    return GKYL_ARRAY_RIO_DATA_MISMATCH;
#endif
  } else {
    memcpy(job->data, src, job->span_bytes);
  }
  return GKYL_ARRAY_RIO_SUCCESS;
}

// Write the data section of one job by walking the same skip iterator as the
// synchronous writer, gathering from the staged bounding span.
static enum gkyl_array_rio_status
rio_async_write_data(const struct rio_async_job *job, FILE *fp)
{
  if (job->nbytes == 0) {
    return GKYL_ARRAY_RIO_SUCCESS;
  }

  struct gkyl_range_skip_iter skip;
  gkyl_range_skip_iter_init(&skip, &job->range);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &skip.range);

  size_t off = 0;
  while (gkyl_range_iter_next(&iter)) {
    long start = gkyl_range_idx(&skip.range, iter.idx);
    size_t run = (size_t)skip.delta * job->esznc;
    long rel = start - job->first_lin;
    if (rel < 0 || off + run > job->nbytes || (uint64_t)rel * job->esznc + run > job->span_bytes) {
      return GKYL_ARRAY_RIO_DATA_MISMATCH;
    }
    if (1 != fwrite(job->data + (size_t)rel * job->esznc, run, 1, fp)) {
      return GKYL_ARRAY_RIO_FREAD_FAILED;
    }
    off += run;
  }

  return off == job->nbytes ? GKYL_ARRAY_RIO_SUCCESS : GKYL_ARRAY_RIO_DATA_MISMATCH;
}

// Atomically create an exclusive temporary file from a ".gkyltmp.XXXXXX" template
// using open(..., O_CREAT|O_EXCL|O_WRONLY, 0666) so the kernel applies the
// process umask and any inherited default ACL identically to fopen("wb"),
// without ever mutating process-wide umask or overriding ACLs with fchmod.
static int
rio_async_open_exclusive(char *tmpl)
{
  static unsigned long seq = 0;
  size_t len = strlen(tmpl);
  if (len < 6) {
    errno = EINVAL;
    return -1;
  }
  char *suffix = tmpl + len - 6;
  static const char alphabet[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
  unsigned long seed = (unsigned long)getpid() ^ ((unsigned long)(uintptr_t)tmpl >> 4);
  for (int attempt = 0; attempt < 128; ++attempt) {
    unsigned long n = __atomic_add_fetch(&seq, 1, __ATOMIC_RELAXED);
    unsigned long x = seed ^ (n * 0x9e3779b97f4a7c15UL) ^
                      ((unsigned long)attempt * 0x517cc1b727220a95UL);
    for (int i = 0; i < 6; ++i) {
      x ^= x >> 12;
      x ^= x << 25;
      x ^= x >> 27;
      suffix[i] = alphabet[x % (sizeof(alphabet) - 1)];
    }
    int fd = open(tmpl, O_CREAT | O_EXCL | O_WRONLY, 0666);
    if (fd >= 0) {
      return fd;
    }
    if (errno != EEXIST) {
      return -1;
    }
  }
  errno = EEXIST;
  return -1;
}

// Write one snapshot to an exclusive temporary file in the destination
// directory, make it durable, and atomically move it into place.
static enum gkyl_array_rio_status
rio_async_write_job(struct rio_async_job *job)
{
  int fd = rio_async_open_exclusive(job->tmpfname);
  if (fd < 0) {
    return GKYL_ARRAY_RIO_FOPEN_FAILED;
  }
  FILE *fp = fdopen(fd, "wb");
  if (!fp) {
    close(fd);
    unlink(job->tmpfname);
    return GKYL_ARRAY_RIO_FOPEN_FAILED;
  }

  struct gkyl_array_header_info hdr = {
    .file_type = gkyl_file_type_int[GKYL_FIELD_DATA_FILE],
    .etype = job->etype,
    .esznc = job->esznc,
    .tot_cells = job->tot_cells,
    .meta_size = job->meta_sz,
    .meta = job->meta,
  };
  enum gkyl_array_rio_status status = GKYL_ARRAY_RIO_SUCCESS;
  if (gkyl_grid_sub_array_header_write_fp(&job->grid, &hdr, fp) != GKYL_ARRAY_RIO_SUCCESS ||
      ferror(fp)) {
    status = GKYL_ARRAY_RIO_FREAD_FAILED;
  }
  if (status == GKYL_ARRAY_RIO_SUCCESS) {
    status = rio_async_write_data(job, fp);
  }
  if (status == GKYL_ARRAY_RIO_SUCCESS && (ferror(fp) || 0 != fflush(fp) || ferror(fp))) {
    status = GKYL_ARRAY_RIO_FREAD_FAILED;
  }
  if (status == GKYL_ARRAY_RIO_SUCCESS && 0 != fsync(fileno(fp))) {
    status = GKYL_ARRAY_RIO_FREAD_FAILED;
  }
  if (0 != fclose(fp) && status == GKYL_ARRAY_RIO_SUCCESS) {
    status = GKYL_ARRAY_RIO_FREAD_FAILED;
  }

  bool renamed = false;
  if (status == GKYL_ARRAY_RIO_SUCCESS) {
    if (0 != rename(job->tmpfname, job->fname)) {
      status = GKYL_ARRAY_RIO_FOPEN_FAILED;
    } else {
      renamed = true;
      status = rio_async_sync_dir(job->fname);
    }
  }
  if (!renamed && status != GKYL_ARRAY_RIO_SUCCESS) {
    // Never leave a partial file or a temporary sibling behind.
    unlink(job->tmpfname);
  }
  return status;
}

static void *
rio_async_worker(void *ctx)
{
  struct gkyl_array_rio_async *writer = ctx;

  for (;;) {
    pthread_mutex_lock(&writer->lock);
    while (!writer->shutdown && writer->count == 0) {
      pthread_cond_wait(&writer->cond, &writer->lock);
    }
    if (writer->shutdown && writer->count == 0) {
      pthread_mutex_unlock(&writer->lock);
      break;
    }
    struct rio_async_job job = writer->jobs[writer->head];
    writer->head = (writer->head + 1) % writer->max_pending;
    writer->count -= 1;
    pthread_cond_broadcast(&writer->cond);
    pthread_mutex_unlock(&writer->lock);

    size_t slot_idx = job.slot;
    enum gkyl_array_rio_status status = rio_async_write_job(&job);
    rio_async_job_free(&job);

    pthread_mutex_lock(&writer->lock);
    if (status != GKYL_ARRAY_RIO_SUCCESS && writer->status == GKYL_ARRAY_RIO_SUCCESS) {
      writer->status = status;
    }
    // The snapshot is gone: return the slot to the pool and let a producer
    // that is waiting for queue space stage its own snapshot.
    writer->slots[slot_idx].busy = false;
    writer->in_flight -= 1;
    pthread_cond_broadcast(&writer->cond);
    pthread_mutex_unlock(&writer->lock);
  }
  return 0;
}

struct gkyl_array_rio_async *
gkyl_array_rio_async_new(size_t max_pending)
{
  size_t nslots = max_pending > 0 ? max_pending : 2;
  if (nslots > SIZE_MAX / sizeof(struct rio_async_job) ||
      nslots > SIZE_MAX / sizeof(struct rio_async_slot)) {
    return 0;
  }

  struct gkyl_array_rio_async *writer = calloc(1, sizeof(struct gkyl_array_rio_async));
  if (!writer) {
    return 0;
  }
  writer->jobs = calloc(nslots, sizeof(struct rio_async_job));
  writer->slots = calloc(nslots, sizeof(struct rio_async_slot));
  if (!writer->jobs || !writer->slots) {
    free(writer->jobs);
    free(writer->slots);
    free(writer);
    return 0;
  }
  writer->max_pending = nslots;
  writer->status = GKYL_ARRAY_RIO_SUCCESS;

  if (0 != pthread_mutex_init(&writer->lock, 0)) {
    free(writer->jobs);
    free(writer->slots);
    free(writer);
    return 0;
  }
  if (0 != pthread_cond_init(&writer->cond, 0)) {
    pthread_mutex_destroy(&writer->lock);
    free(writer->jobs);
    free(writer->slots);
    free(writer);
    return 0;
  }
  if (0 != pthread_create(&writer->worker, 0, rio_async_worker, writer)) {
    pthread_cond_destroy(&writer->cond);
    pthread_mutex_destroy(&writer->lock);
    free(writer->jobs);
    free(writer->slots);
    free(writer);
    return 0;
  }
  writer->worker_started = true;
  return writer;
}

enum gkyl_array_rio_status
gkyl_array_rio_async_write(
  struct gkyl_array_rio_async *writer, const struct gkyl_rect_grid *grid,
  const struct gkyl_range *range, const struct gkyl_msgpack_data *meta,
  const struct gkyl_array *arr, const char *fname
)
{
  if (!writer) {
    return GKYL_ARRAY_RIO_DATA_MISMATCH;
  }

  pthread_mutex_lock(&writer->lock);
  if (writer->status != GKYL_ARRAY_RIO_SUCCESS || writer->shutdown) {
    // Sticky errors are reported by write as well as by flush and release.
    enum gkyl_array_rio_status status =
      writer->status != GKYL_ARRAY_RIO_SUCCESS ? writer->status : GKYL_ARRAY_RIO_FOPEN_FAILED;
    pthread_mutex_unlock(&writer->lock);
    return status;
  }
  pthread_mutex_unlock(&writer->lock);

  if (!grid || !range || !arr || !fname || range->volume < 0 || (range->volume > 0 && !arr->data)) {
    pthread_mutex_lock(&writer->lock);
    if (writer->status == GKYL_ARRAY_RIO_SUCCESS) {
      writer->status = GKYL_ARRAY_RIO_DATA_MISMATCH;
    }
    enum gkyl_array_rio_status status = writer->status;
    pthread_cond_broadcast(&writer->cond);
    pthread_mutex_unlock(&writer->lock);
    return status;
  }

  // Reserve queue space and a staging slot before allocating job metadata or
  // staging bytes: in_flight counts snapshots being prepared, staged, queued,
  // and written.
  pthread_mutex_lock(&writer->lock);
  while (!writer->shutdown && writer->status == GKYL_ARRAY_RIO_SUCCESS &&
         writer->in_flight >= writer->max_pending) {
    pthread_cond_wait(&writer->cond, &writer->lock);
  }
  if (writer->shutdown || writer->status != GKYL_ARRAY_RIO_SUCCESS) {
    enum gkyl_array_rio_status status =
      writer->status != GKYL_ARRAY_RIO_SUCCESS ? writer->status : GKYL_ARRAY_RIO_FOPEN_FAILED;
    pthread_mutex_unlock(&writer->lock);
    return status;
  }
  size_t slot_idx = writer->max_pending;
  for (size_t i = 0; i < writer->max_pending; ++i) {
    if (!writer->slots[i].busy) {
      slot_idx = i;
      writer->slots[i].busy = true;
      break;
    }
  }
  if (slot_idx == writer->max_pending) {
    if (writer->status == GKYL_ARRAY_RIO_SUCCESS) {
      writer->status = GKYL_ARRAY_RIO_FOPEN_FAILED;
    }
    enum gkyl_array_rio_status status = writer->status;
    pthread_cond_broadcast(&writer->cond);
    pthread_mutex_unlock(&writer->lock);
    return status;
  }
  writer->in_flight += 1;
  pthread_mutex_unlock(&writer->lock);

  struct rio_async_job job = {
    .grid = *grid,
    .range = *range,
    .etype = arr->type,
    .esznc = arr->esznc,
    .tot_cells = (uint64_t)range->volume,
    .slot = slot_idx,
  };

  enum gkyl_array_rio_status status = GKYL_ARRAY_RIO_SUCCESS;
  if (meta && meta->meta_sz > 0 && meta->meta) {
    job.meta = malloc(meta->meta_sz);
    if (!job.meta) {
      status = GKYL_ARRAY_RIO_FOPEN_FAILED;
    } else {
      memcpy(job.meta, meta->meta, meta->meta_sz);
      job.meta_sz = meta->meta_sz;
    }
  }

  if (status == GKYL_ARRAY_RIO_SUCCESS) {
    size_t fname_sz = strlen(fname) + 1;
    job.fname = malloc(fname_sz);
    job.tmpfname = rio_async_tmp_template(fname);
    if (!job.fname || !job.tmpfname) {
      status = GKYL_ARRAY_RIO_FOPEN_FAILED;
    } else {
      memcpy(job.fname, fname, fname_sz);
    }
  }

  if (status == GKYL_ARRAY_RIO_SUCCESS) {
    status = rio_async_stage(writer, slot_idx, &job, arr, range);
  }

  pthread_mutex_lock(&writer->lock);
  if (status == GKYL_ARRAY_RIO_SUCCESS &&
      (writer->shutdown || writer->status != GKYL_ARRAY_RIO_SUCCESS)) {
    status = writer->status != GKYL_ARRAY_RIO_SUCCESS ? writer->status :
                                                        GKYL_ARRAY_RIO_FOPEN_FAILED;
  }
  if (status != GKYL_ARRAY_RIO_SUCCESS) {
    writer->slots[slot_idx].busy = false;
    writer->in_flight -= 1;
    if (writer->status == GKYL_ARRAY_RIO_SUCCESS) {
      writer->status = status;
    }
    enum gkyl_array_rio_status ret = writer->status;
    pthread_cond_broadcast(&writer->cond);
    pthread_mutex_unlock(&writer->lock);
    rio_async_job_free(&job);
    return ret;
  }

  writer->jobs[writer->tail] = job;
  writer->tail = (writer->tail + 1) % writer->max_pending;
  writer->count += 1;
  pthread_cond_broadcast(&writer->cond);
  pthread_mutex_unlock(&writer->lock);

  return GKYL_ARRAY_RIO_SUCCESS;
}

size_t
gkyl_array_rio_async_in_flight(struct gkyl_array_rio_async *writer)
{
  if (!writer) {
    return 0;
  }
  pthread_mutex_lock(&writer->lock);
  size_t in_flight = writer->in_flight;
  pthread_mutex_unlock(&writer->lock);
  return in_flight;
}

enum gkyl_array_rio_status
gkyl_array_rio_async_flush(struct gkyl_array_rio_async *writer)
{
  if (!writer) {
    return GKYL_ARRAY_RIO_SUCCESS;
  }
  pthread_mutex_lock(&writer->lock);
  while (writer->in_flight > 0) {
    pthread_cond_wait(&writer->cond, &writer->lock);
  }
  enum gkyl_array_rio_status status = writer->status;
  pthread_mutex_unlock(&writer->lock);
  return status;
}

enum gkyl_array_rio_status
gkyl_array_rio_async_release(struct gkyl_array_rio_async *writer)
{
  if (!writer) {
    return GKYL_ARRAY_RIO_SUCCESS;
  }
  // Drain first so the worker cannot observe shutdown with queued jobs.
  enum gkyl_array_rio_status status = gkyl_array_rio_async_flush(writer);

  pthread_mutex_lock(&writer->lock);
  writer->shutdown = true;
  pthread_cond_broadcast(&writer->cond);
  pthread_mutex_unlock(&writer->lock);

  if (writer->worker_started) {
    pthread_join(writer->worker, 0);
  }

  // All slots are idle now (the worker has been joined), so free their CUDA
  // and host buffers on the caller thread.
  for (size_t i = 0; i < writer->max_pending; ++i) {
    if (writer->slots[i].buf) {
      if (writer->slots[i].pinned) {
#ifdef GKYL_HAVE_CUDA
        cudaFreeHost(writer->slots[i].buf);
#endif
      } else {
        free(writer->slots[i].buf);
      }
    }
  }

  pthread_mutex_destroy(&writer->lock);
  pthread_cond_destroy(&writer->cond);
  free(writer->jobs);
  free(writer->slots);
  free(writer);
  return status;
}

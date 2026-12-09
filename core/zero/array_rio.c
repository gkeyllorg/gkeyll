#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <gkyl_alloc.h>
#include <gkyl_array_rio.h>
#include <gkyl_array_rio_format_desc.h>
#include <gkyl_array_rio_priv.h>
#include <gkyl_elem_type_priv.h>

// Error message strings
static const char *array_rio_status_msg[] = {
  [GKYL_ARRAY_RIO_SUCCESS] = "Success",
  [GKYL_ARRAY_RIO_BAD_VERSION] = "Incorrect header version",
  [GKYL_ARRAY_RIO_FOPEN_FAILED] = "File open failed",
  [GKYL_ARRAY_RIO_FREAD_FAILED] = "Data read failed",
  [GKYL_ARRAY_RIO_DATA_MISMATCH] = "Data mismatch",
  [GKYL_ARRAY_RIO_META_FAILED] = "Metadata output failed",
};

const char *
gkyl_array_rio_status_msg(enum gkyl_array_rio_status status)
{
  return array_rio_status_msg[status];
}

static void
sub_array_write_priv(const struct gkyl_range *range, const struct gkyl_array *arr, FILE *fp)
{
#define _F(loc) gkyl_array_cfetch(arr, loc)

  // construct skip iterator to allow writing (potentially) in chunks
  // rather than element by element or requiring a copy of data
  struct gkyl_range_skip_iter skip;
  gkyl_range_skip_iter_init(&skip, range);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &skip.range);

  while (gkyl_range_iter_next(&iter)) {
    long start = gkyl_range_idx(&skip.range, iter.idx);
    fwrite(_F(start), arr->esznc * skip.delta, 1, fp);
  }
#undef _F
}

int
gkyl_header_meta_write_fp(const struct gkyl_array_header_info *hdr, FILE *fp)
{
  const char g0[5] = "gkyl0";

  // Version 1 header
  fwrite(g0, sizeof(char[5]), 1, fp);
  uint64_t version = 1;
  fwrite(&version, sizeof(uint64_t), 1, fp);
  fwrite(&hdr->file_type, sizeof(uint64_t), 1, fp);
  uint64_t meta_size = hdr->meta_size;
  fwrite(&meta_size, sizeof(uint64_t), 1, fp);
  if (meta_size > 0) {
    fwrite(hdr->meta, meta_size, 1, fp);
  }

  return GKYL_ARRAY_RIO_SUCCESS;
}

int
gkyl_grid_sub_array_header_write_fp(
  const struct gkyl_rect_grid *grid, const struct gkyl_array_header_info *hdr, FILE *fp
)
{
  gkyl_header_meta_write_fp(hdr, fp);

  // Version 0 format is used for rest of the header
  uint64_t real_type = gkyl_array_data_type[hdr->etype];
  fwrite(&real_type, sizeof(uint64_t), 1, fp);
  gkyl_rect_grid_write(grid, 0, fp);

  fwrite(&hdr->esznc, sizeof(uint64_t), 1, fp);
  fwrite(&hdr->tot_cells, sizeof(uint64_t), 1, fp);

  return GKYL_ARRAY_RIO_SUCCESS;
}

int
gkyl_header_meta_read_fp(struct gkyl_array_header_info *hdr, FILE *fp)
{
  size_t frr;
  hdr->meta_size = 0;

  char g0[6];
  frr = fread(g0, sizeof(char[5]), 1, fp); // no trailing '\0'
  g0[5] = '\0'; // add the NULL
  if (strcmp(g0, "gkyl0") != 0) {
    return GKYL_ARRAY_RIO_BAD_VERSION;
  }

  uint64_t version;
  frr = fread(&version, sizeof(uint64_t), 1, fp);
  if (version != 1) {
    return GKYL_ARRAY_RIO_BAD_VERSION;
  }

  uint64_t file_type;
  frr = fread(&file_type, sizeof(uint64_t), 1, fp);

  uint64_t meta_size;
  frr = fread(&meta_size, sizeof(uint64_t), 1, fp);
  if (1 != frr) {
    return GKYL_ARRAY_RIO_FREAD_FAILED;
  }

  hdr->meta = 0;
  if (meta_size > 0) {
    hdr->meta = gkyl_malloc(meta_size);
    if (1 != fread(hdr->meta, meta_size, 1, fp)) {
      gkyl_free(hdr->meta);
      return GKYL_ARRAY_RIO_FREAD_FAILED;
    }
  }

  hdr->file_type = file_type;
  hdr->esznc = 0;
  hdr->tot_cells = 0;
  hdr->meta_size = meta_size;

  return GKYL_ARRAY_RIO_SUCCESS;
}

static int
grid_sub_array_header_read_fp(
  struct gkyl_rect_grid *grid, struct gkyl_array_header_info *hdr, bool read_meta, FILE *fp
)
{
  size_t frr;
  hdr->meta_size = 0;

  char g0[6];
  frr = fread(g0, sizeof(char[5]), 1, fp); // no trailing '\0'
  g0[5] = '\0'; // add the NULL
  if (strcmp(g0, "gkyl0") != 0) {
    return GKYL_ARRAY_RIO_BAD_VERSION;
  }

  uint64_t version;
  frr = fread(&version, sizeof(uint64_t), 1, fp);
  if (version != 1) {
    return GKYL_ARRAY_RIO_BAD_VERSION;
  }

  uint64_t file_type;
  frr = fread(&file_type, sizeof(uint64_t), 1, fp);
  if (1 != frr) {
    return GKYL_ARRAY_RIO_FREAD_FAILED;
  }

  uint64_t meta_size;
  frr = fread(&meta_size, sizeof(uint64_t), 1, fp);
  if (1 != frr) {
    return GKYL_ARRAY_RIO_FREAD_FAILED;
  }

  if (meta_size > 0) {
    if (read_meta) {
      hdr->meta = gkyl_malloc(meta_size);
      if (1 != fread(hdr->meta, meta_size, 1, fp)) {
        gkyl_free(hdr->meta);
        return GKYL_ARRAY_RIO_FREAD_FAILED;
      }
    } else {
      fseek(fp, meta_size, SEEK_CUR);
    }
  }

  uint64_t real_type = 0;
  if (1 != fread(&real_type, sizeof(uint64_t), 1, fp)) {
    return GKYL_ARRAY_RIO_FREAD_FAILED;
  }

  gkyl_rect_grid_read(grid, fp);

  uint64_t esznc = 0;
  if (1 != fread(&esznc, sizeof(uint64_t), 1, fp)) {
    return GKYL_ARRAY_RIO_FREAD_FAILED;
  };

  uint64_t tot_cells = 0;
  if (1 != fread(&tot_cells, sizeof(uint64_t), 1, fp)) {
    return GKYL_ARRAY_RIO_FREAD_FAILED;
  };

  uint64_t nrange = 1;
  if (file_type == gkyl_file_type_int[GKYL_MULTI_RANGE_DATA_FILE]) {
    if (1 != fread(&nrange, sizeof(uint64_t), 1, fp)) {
      return GKYL_ARRAY_RIO_FREAD_FAILED;
    }
  }

  hdr->file_type = file_type;
  hdr->etype = gkyl_array_code_to_data_type[real_type];
  hdr->esznc = esznc;
  hdr->tot_cells = tot_cells;
  hdr->meta_size = meta_size;
  hdr->nrange = nrange;

  return GKYL_ARRAY_RIO_SUCCESS;
}

int
gkyl_grid_sub_array_header_read_fp(
  struct gkyl_rect_grid *grid, struct gkyl_array_header_info *hdr, FILE *fp
)
{
  return grid_sub_array_header_read_fp(grid, hdr, true, fp);
}

void
gkyl_grid_sub_array_header_release(struct gkyl_array_header_info *hdr)
{
  if (hdr->meta_size > 0) {
    gkyl_free(hdr->meta);
    hdr->meta_size = 0;
  }
}

enum gkyl_array_rio_status
gkyl_grid_sub_array_header_read(
  struct gkyl_rect_grid *grid, struct gkyl_array_header_info *hdr, const char *fname
)
{
  enum gkyl_array_rio_status status = GKYL_ARRAY_RIO_FOPEN_FAILED;
  FILE *fp = 0;
  with_file(fp, fname, "r")
  {
    status = gkyl_grid_sub_array_header_read_fp(grid, hdr, fp);
  }
  return status;
}

void
gkyl_array_header_info_release(struct gkyl_array_header_info *info)
{
  if (info->meta_size > 0) {
    gkyl_free(info->meta);
  }
}

// Size of the stdio buffer attached to array files: large enough that reading or
// writing a sub-range, which proceeds in runs of contiguous cells, issues few system
// calls, and never larger than the data itself (small files are common).
#define RIO_STDIO_BUFF_MAX ((size_t)4 << 20)
#define RIO_STDIO_BUFF_MIN ((size_t)64 << 10)

// Attach a fully buffered stdio buffer sized for nbytes of data (header included) to
// fp. Returns the buffer, to be freed (gkyl_free) only after fp is closed; NULL keeps
// the default buffer.
static char *
rio_setvbuf(FILE *fp, size_t nbytes)
{
  size_t sz = GKYL_MIN2(RIO_STDIO_BUFF_MAX, GKYL_MAX2(RIO_STDIO_BUFF_MIN, nbytes));
  char *buf = gkyl_malloc(sz);
  if (0 != setvbuf(fp, buf, _IOFBF, sz)) {
    gkyl_free(buf);
    buf = 0;
  }
  return buf;
}

enum gkyl_array_rio_status
gkyl_grid_sub_array_write(
  const struct gkyl_rect_grid *grid, const struct gkyl_range *range,
  const struct gkyl_msgpack_data *meta, const struct gkyl_array *arr, const char *fname
)
{
  enum gkyl_array_rio_status status = GKYL_ARRAY_RIO_FOPEN_FAILED;
  FILE *fp = 0;
  char *fbuf = 0;
  with_file(fp, fname, "w")
  {
    size_t meta_sz = meta ? meta->meta_sz : 0;
    fbuf = rio_setvbuf(
      fp, gkyl_base_hdr_size(meta_sz) + gkyl_file_type_1_hrd_size(grid->ndim) +
            range->volume * arr->esznc
    );
    status = gkyl_grid_sub_array_header_write_fp(
      grid,
      &(struct gkyl_array_header_info){
        .file_type = gkyl_file_type_int[GKYL_FIELD_DATA_FILE],
        .etype = arr->type,
        .esznc = arr->esznc,
        .tot_cells = range->volume,
        .meta_size = meta_sz,
        .meta = meta ? meta->meta : 0,
      },
      fp
    );

    if (status == GKYL_ARRAY_RIO_SUCCESS) {
      sub_array_write_priv(range, arr, fp);
    }
  }
  gkyl_free(fbuf);
  return status;
}

// Contiguous runs of cells shared by a block of a file and the range read into: the
// cells of the intersection 'inter' of the block range 'blk_rng' (laid out as stored in
// the file) and the target range 'range' (laid out as its parent, which the array is
// indexed with) are visited as runs of 'ncells' cells contiguous in both layouts. Each
// run starts at an index of 'outer'. The two layouts are walked independently: a run
// spans the innermost directions only as far as the intersection covers them fully in
// both layouts, since the target range usually excludes the ghost cells of its parent
// (and, in parallel, the file holds more cells than the local range).
struct rio_runs {
  struct gkyl_range outer; // start indices of the runs
  long ncells; // cells in each run
};

// Linear-index stride of direction dir in the layout of rng.
static long
rio_stride(const struct gkyl_range *rng, const int *idx, int dir)
{
  int nidx[GKYL_MAX_DIM];
  for (int d = 0; d < rng->ndim; ++d) {
    nidx[d] = idx[d];
  }
  nidx[dir] += 1;
  return gkyl_range_idx(rng, nidx) - gkyl_range_idx(rng, idx);
}

static void
rio_runs_init(
  struct rio_runs *runs, const struct gkyl_range *inter, const struct gkyl_range *blk_rng,
  const struct gkyl_range *range
)
{
  int ndim = inter->ndim;
  int lo[GKYL_MAX_DIM], up[GKYL_MAX_DIM];
  for (int d = 0; d < ndim; ++d) {
    lo[d] = inter->lower[d];
    up[d] = inter->upper[d];
  }

  int d = ndim - 1;
  // Adjacent cells of the innermost direction are adjacent in memory only when its
  // stride is one in both layouts. A range deflated from (or a sub-range of a higher
  // dimensional) parent may have a larger innermost stride: read such cells one at a
  // time, each into its own element, so that no element between them is written.
  if (rio_stride(blk_rng, lo, d) != 1 || rio_stride(range, lo, d) != 1) {
    runs->outer = *inter;
    runs->ncells = 1;
    return;
  }
  long ncells = gkyl_range_shape(inter, d);
  up[d] = lo[d];
  // Extend the run to direction d-1 when the run so far is exactly one stride of d-1 in
  // both layouts, that is, the intersection covers directions d.. fully in both (the
  // unit innermost stride, checked above, makes every run contiguous in both).
  while (d > 0) {
    bool spans = rio_stride(blk_rng, lo, d - 1) == ncells && rio_stride(range, lo, d - 1) == ncells;
    if (!spans) {
      break;
    }
    d -= 1;
    ncells *= gkyl_range_shape(inter, d);
    up[d] = lo[d];
  }
  gkyl_range_init(&runs->outer, ndim, lo, up);
  runs->ncells = ncells;
}

// Destination of the data read from a file: an array on the host, read into directly,
// or on the device, read through two pinned host staging buffers so that reading a
// buffer from the file overlaps the copy of the other to the device.
#define RIO_STAGE_MAX ((size_t)16 << 20) // bytes per staging buffer (two of them)

struct rio_sink {
  FILE *fp;
  long pos; // current offset in the file
  struct gkyl_array *arr;
  size_t file_esz; // bytes per cell in the file (at most arr->esznc)
  size_t size_hint; // bytes the read is expected to transfer (sizes the staging)
  bool on_dev;
#ifdef GKYL_HAVE_CUDA
  char *stage[2]; // pinned staging buffers, allocated on first use
  size_t stage_sz, fill; // size of each buffer, bytes used in the current one
  int cur; // buffer being filled
  cudaEvent_t ev[2]; // copies out of a buffer complete
  bool ev_pending[2];
#endif
};

static void
rio_sink_init(
  struct rio_sink *s, FILE *fp, struct gkyl_array *arr, size_t file_esz, size_t size_hint
)
{
  *s = (struct rio_sink){
    .fp = fp,
    .pos = ftell(fp),
    .arr = arr,
    .file_esz = file_esz,
    .size_hint = size_hint,
    .on_dev = gkyl_array_is_cu_dev(arr),
  };
}

// Wait for all copies to the device and free the staging buffers. Called on every
// exit path: the buffers must outlive the copies out of them.
static void
rio_sink_finish(struct rio_sink *s)
{
#ifdef GKYL_HAVE_CUDA
  if (s->stage[0]) {
    cudaStreamSynchronize(s->arr->iostream);
    for (int b = 0; b < 2; ++b) {
      cudaEventDestroy(s->ev[b]);
      gkyl_cu_free_host(s->stage[b]);
      s->stage[b] = 0;
    }
  }
#endif
}

// Read nbytes at file offset off into the host buffer dst, seeking only when the read
// does not continue the previous one.
static enum gkyl_array_rio_status
rio_read_at(struct rio_sink *s, long off, void *dst, size_t nbytes)
{
  if (s->pos != off) {
    if (0 != fseek(s->fp, off, SEEK_SET)) {
      s->pos = -1;
      return GKYL_ARRAY_RIO_FREAD_FAILED;
    }
    s->pos = off;
  }
  if (nbytes > 0 && 1 != fread(dst, nbytes, 1, s->fp)) {
    s->pos = -1;
    return GKYL_ARRAY_RIO_FREAD_FAILED;
  }
  s->pos += nbytes;
  return GKYL_ARRAY_RIO_SUCCESS;
}

#ifdef GKYL_HAVE_CUDA
// Read ncells cells at file offset off into the device array starting at cell dst_idx.
static enum gkyl_array_rio_status
rio_sink_run_dev(struct rio_sink *s, long off, long dst_idx, long ncells)
{
  size_t esz = s->file_esz;
  if (esz == 0 || ncells <= 0) {
    return GKYL_ARRAY_RIO_SUCCESS;
  }
  if (0 == s->stage[0]) {
    s->stage_sz = GKYL_MIN2(RIO_STAGE_MAX, GKYL_MAX2(s->size_hint, esz));
    s->stage_sz = GKYL_MAX2(s->stage_sz / esz, 1) * esz; // whole cells
    for (int b = 0; b < 2; ++b) {
      s->stage[b] = gkyl_cu_malloc_host(s->stage_sz);
      cudaEventCreateWithFlags(&s->ev[b], cudaEventDisableTiming);
      s->ev_pending[b] = false;
    }
    s->cur = 0;
    s->fill = 0;
  }

  long cells_per_stage = s->stage_sz / esz;
  long done = 0;
  while (done < ncells) {
    long n = GKYL_MIN2(ncells - done, cells_per_stage);
    size_t nbytes = n * esz;
    if (s->fill + nbytes > s->stage_sz) {
      // Hand the current buffer over to the copies issued from it and switch to the
      // other one once the copies out of it have completed.
      cudaEventRecord(s->ev[s->cur], s->arr->iostream);
      s->ev_pending[s->cur] = true;
      s->cur ^= 1;
      if (s->ev_pending[s->cur]) {
        cudaEventSynchronize(s->ev[s->cur]);
        s->ev_pending[s->cur] = false;
      }
      s->fill = 0;
    }
    char *src = s->stage[s->cur] + s->fill;
    enum gkyl_array_rio_status status = rio_read_at(s, off + done * esz, src, nbytes);
    if (status != GKYL_ARRAY_RIO_SUCCESS) {
      return status;
    }
    char *dst = gkyl_array_fetch(s->arr, dst_idx + done);
    cudaError_t err;
    if (esz == s->arr->esznc) {
      err = cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, s->arr->iostream);
    } else {
      err = cudaMemcpy2DAsync(
        dst, s->arr->esznc, src, esz, esz, n, cudaMemcpyHostToDevice, s->arr->iostream
      );
    }
    if (err != cudaSuccess) {
      return GKYL_ARRAY_RIO_FREAD_FAILED;
    }
    s->fill += nbytes;
    done += n;
  }
  return GKYL_ARRAY_RIO_SUCCESS;
}
#endif

// Read ncells cells at file offset off into the array starting at cell dst_idx.
static enum gkyl_array_rio_status
rio_sink_run(struct rio_sink *s, long off, long dst_idx, long ncells)
{
#ifdef GKYL_HAVE_CUDA
  if (s->on_dev) {
    return rio_sink_run_dev(s, off, dst_idx, ncells);
  }
#endif
  if (s->file_esz == s->arr->esznc) {
    return rio_read_at(s, off, gkyl_array_fetch(s->arr, dst_idx), ncells * s->file_esz);
  }
  // The file holds fewer components than the array: fill the leading ones.
  for (long c = 0; c < ncells; ++c) {
    enum gkyl_array_rio_status status =
      rio_read_at(s, off + c * s->file_esz, gkyl_array_fetch(s->arr, dst_idx + c), s->file_esz);
    if (status != GKYL_ARRAY_RIO_SUCCESS) {
      return status;
    }
  }
  return GKYL_ARRAY_RIO_SUCCESS;
}

// Read the cells of the target range stored in a file block of nstored cells laid out
// as blk_rng, whose data starts at file offset data_off.
static enum gkyl_array_rio_status
rio_read_block(
  struct rio_sink *s, long file_sz, size_t data_off, uint64_t nstored,
  const struct gkyl_range *blk_rng, const struct gkyl_range *range
)
{
  struct gkyl_range inter;
  if (!gkyl_range_intersect(&inter, blk_rng, range)) {
    return GKYL_ARRAY_RIO_SUCCESS;
  }
  // The whole block must be in the file (as when it was read in one go) and hold the
  // cells its range indexes.
  if (s->file_esz > 0 && nstored > SIZE_MAX / s->file_esz) {
    return GKYL_ARRAY_RIO_FREAD_FAILED;
  }
  size_t block_bytes = (size_t)nstored * s->file_esz;
  if (block_bytes > SIZE_MAX - data_off) {
    return GKYL_ARRAY_RIO_FREAD_FAILED;
  }
  if (file_sz >= 0 && (size_t)file_sz < data_off + block_bytes) {
    return GKYL_ARRAY_RIO_FREAD_FAILED;
  }
  // Each cell must fit in an element of the array (and fill its leading components).
  if (nstored < (uint64_t)blk_rng->volume || s->file_esz > s->arr->esznc) {
    return GKYL_ARRAY_RIO_DATA_MISMATCH;
  }

  struct rio_runs runs;
  rio_runs_init(&runs, &inter, blk_rng, range);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &runs.outer);
  while (gkyl_range_iter_next(&iter)) {
    long off = data_off + s->file_esz * gkyl_range_idx(blk_rng, iter.idx);
    enum gkyl_array_rio_status status =
      rio_sink_run(s, off, gkyl_range_idx(range, iter.idx), runs.ncells);
    if (status != GKYL_ARRAY_RIO_SUCCESS) {
      return status;
    }
  }
  return GKYL_ARRAY_RIO_SUCCESS;
}

// Size of the open file, or -1 if unknown.
static long
rio_file_size(FILE *fp)
{
  struct stat st;
  return 0 == fstat(fileno(fp), &st) ? (long)st.st_size : -1;
}

static enum gkyl_array_rio_status
grid_sub_array_read_ft_1(
  const struct gkyl_rect_grid *grid, struct gkyl_array_header_info *hdr,
  const struct gkyl_range *range, struct gkyl_array *arr, FILE *fp
)
{
  size_t loc = gkyl_base_hdr_size(hdr->meta_size) + gkyl_file_type_1_hrd_size(grid->ndim);

  struct gkyl_range blk_rng;
  gkyl_range_init_from_shape1(&blk_rng, grid->ndim, grid->cells);

  struct rio_sink sink;
  rio_sink_init(&sink, fp, arr, hdr->esznc, range->volume * hdr->esznc);
  enum gkyl_array_rio_status status =
    rio_read_block(&sink, rio_file_size(fp), loc, hdr->tot_cells, &blk_rng, range);
  rio_sink_finish(&sink);
  return status;
}

static enum gkyl_array_rio_status
grid_sub_array_read_ft_3(
  const struct gkyl_rect_grid *grid, struct gkyl_array_header_info *hdr,
  const struct gkyl_range *range, struct gkyl_array *arr, FILE *fp
)
{
  size_t rng_sz = gkyl_file_type_3_range_hrd_size(grid->ndim);
  size_t loc = gkyl_base_hdr_size(hdr->meta_size) + gkyl_file_type_3_hrd_size(grid->ndim);
  long file_sz = rio_file_size(fp);

  struct rio_sink sink;
  rio_sink_init(&sink, fp, arr, hdr->esznc, range->volume * hdr->esznc);
  enum gkyl_array_rio_status status = GKYL_ARRAY_RIO_SUCCESS;
  for (int r = 0; r < hdr->nrange && status == GKYL_ARRAY_RIO_SUCCESS; ++r) {
    // read lower, upper indices and number of elements stored
    uint64_t sz, loidx[GKYL_MAX_DIM], upidx[GKYL_MAX_DIM];
    status = rio_read_at(&sink, loc, loidx, sizeof(uint64_t[grid->ndim]));
    if (status == GKYL_ARRAY_RIO_SUCCESS) {
      status = rio_read_at(&sink, sink.pos, upidx, sizeof(uint64_t[grid->ndim]));
    }
    if (status == GKYL_ARRAY_RIO_SUCCESS) {
      status = rio_read_at(&sink, sink.pos, &sz, sizeof(uint64_t));
    }
    if (status != GKYL_ARRAY_RIO_SUCCESS) {
      break;
    }

    // construct range of indices corresponding to data in block
    int loidx_i[GKYL_MAX_DIM] = {0}, upidx_i[GKYL_MAX_DIM] = {0};
    for (int d = 0; d < grid->ndim; ++d) {
      loidx_i[d] = loidx[d];
      upidx_i[d] = upidx[d];
    }
    struct gkyl_range blk_rng; // block range
    gkyl_range_init(&blk_rng, grid->ndim, loidx_i, upidx_i);

    status = rio_read_block(&sink, file_sz, loc + rng_sz, sz, &blk_rng, range);

    loc += rng_sz + sz * hdr->esznc;
  }

  rio_sink_finish(&sink);
  return status;
}

enum gkyl_array_rio_status
gkyl_grid_sub_array_read(
  struct gkyl_rect_grid *grid, const struct gkyl_range *range, struct gkyl_array *arr,
  const char *fname
)
{
  enum gkyl_array_rio_status status = GKYL_ARRAY_RIO_FOPEN_FAILED;
  struct gkyl_array_header_info hdr = {0};
  FILE *fp = 0;
  char *fbuf = 0;
  with_file(fp, fname, "r")
  {
    long file_sz = rio_file_size(fp);
    fbuf = rio_setvbuf(fp, file_sz < 0 ? RIO_STDIO_BUFF_MAX : (size_t)file_sz);
    grid_sub_array_header_read_fp(grid, &hdr, false, fp);

    if (hdr.file_type == 1) {
      status = grid_sub_array_read_ft_1(grid, &hdr, range, arr, fp);
    }
    if (hdr.file_type == 3) {
      status = grid_sub_array_read_ft_3(grid, &hdr, range, arr, fp);
    }
  }
  gkyl_free(fbuf);
  return status;
}

struct gkyl_array *
gkyl_grid_array_new_from_file(struct gkyl_rect_grid *grid, const char *fname)
{
  struct gkyl_array *arr = 0;
  struct gkyl_array_header_info hdr;

  enum gkyl_array_rio_status status = GKYL_ARRAY_RIO_FREAD_FAILED;
  FILE *fp = 0;
  with_file(fp, fname, "r")
  {
    status = grid_sub_array_header_read_fp(grid, &hdr, false, fp);
  }

  if (status != GKYL_ARRAY_RIO_SUCCESS) {
    return 0;
  }

  struct gkyl_range range;
  gkyl_range_init_from_shape1(&range, grid->ndim, grid->cells);
  // Reading a full grid indexes the allocation using grid->cells. Reject
  // inconsistent headers before a smaller allocation can be overwritten.
  if (hdr.tot_cells != range.volume) {
    return 0;
  }

  size_t nc = hdr.esznc / gkyl_elem_type_size[hdr.etype];
  arr = gkyl_array_new(hdr.etype, nc, hdr.tot_cells);

  status = gkyl_grid_sub_array_read(grid, &range, arr, fname);

  if (status != GKYL_ARRAY_RIO_SUCCESS) {
    gkyl_array_release(arr);
    arr = 0;
  }

  return arr;
}

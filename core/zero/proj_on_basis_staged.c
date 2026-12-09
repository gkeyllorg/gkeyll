#ifdef __linux__
#ifndef _GNU_SOURCE
#define _GNU_SOURCE // sched_getaffinity, CPU_COUNT
#endif
#endif

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_proj_on_basis_priv.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

#ifdef GKYL_HAVE_CUDA
#include <assert.h>
#include <fenv.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif

// Projects the cells of block whose row-major offsets lie in [first, last) into
// chunk (laid out on block), in the order gkyl_proj_on_basis_advance visits
// them. The interval is cut into boxes contiguous in that order (leading
// indices fixed, a run along one dimension, trailing dimensions whole), at most
// 2*ndim - 1 of them, each projected as a sub-range of block.
static void
proj_on_basis_staged_interval(
  const struct gkyl_proj_on_basis *up, double tm, const struct gkyl_range *block, long first,
  long last, struct gkyl_array *chunk
)
{
  int ndim = block->ndim;
  long trail[GKYL_MAX_DIM + 1];
  trail[ndim] = 1;
  for (int d = ndim - 1; d >= 0; --d) {
    trail[d] = trail[d + 1] * gkyl_range_shape(block, d);
  }

  while (first < last) {
    int lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
    long offset = first;
    for (int d = 0; d < ndim; ++d) {
      lower[d] = block->lower[d] + (int)(offset / trail[d + 1]);
      offset %= trail[d + 1];
    }
    // The box runs along run_dim, the outermost dimension whose trailing
    // dimensions start at their lower bounds and whose trailing box fits in
    // the cells left.
    long left = last - first;
    int run_dim = ndim - 1;
    while (run_dim > 0 && lower[run_dim] == block->lower[run_dim] && trail[run_dim] <= left) {
      run_dim -= 1;
    }
    long run_len =
      GKYL_MIN2((long)(block->upper[run_dim] - lower[run_dim] + 1), left / trail[run_dim + 1]);
    for (int d = 0; d < ndim; ++d) {
      upper[d] = d < run_dim ? lower[d] : block->upper[d];
    }
    upper[run_dim] = lower[run_dim] + (int)run_len - 1;

    struct gkyl_range box;
    gkyl_sub_range_init(&box, block, lower, upper);
    gkyl_proj_on_basis_advance(up, tm, &box, chunk);
    first += run_len * trail[run_dim + 1];
  }
}

// One block's owned cells, [first, last) of its row-major order, to project
// into chunk, plus the caller's floating-point environment.
struct proj_on_basis_staged_job {
  const struct gkyl_proj_on_basis *up;
  double tm;
  const struct gkyl_range *block;
  long first, last;
  struct gkyl_array *chunk;
  fenv_t fp_env; // rounding mode and exception masks (and, off x86, flush-to-zero)
#if defined(__x86_64__) || defined(__i386__)
  unsigned int mxcsr; // SSE control and status, including FTZ and DAZ
#endif
};

// Portable POSIX worker team synchronized by a mutex, condition variables, and
// a monotonically increasing job generation counter. Rank 0 is the caller;
// workers hold ranks 1 .. num_workers.
struct proj_on_basis_staged_team {
  int num_threads; // caller + num_workers
  int num_workers; // started worker threads
  bool quit;
  uint64_t generation;
  int remaining; // workers not yet finished with current generation
  struct proj_on_basis_staged_job job;
  pthread_mutex_t lock;
  pthread_cond_t start_cond;
  pthread_cond_t done_cond;
  pthread_t *workers; // ranks 1 .. num_workers
  struct proj_on_basis_staged_worker *worker_ranks;
};

struct proj_on_basis_staged_worker {
  struct proj_on_basis_staged_team *team;
  int rank;
};

static int
proj_on_basis_staged_num_cpus(void)
{
#ifdef __linux__
  cpu_set_t cpus;
  if (sched_getaffinity(0, sizeof(cpus), &cpus) == 0) {
    int count = CPU_COUNT(&cpus);
    if (count > 0) {
      return count;
    }
  }
#endif
#if defined(_SC_NPROCESSORS_ONLN)
  long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
  if (nprocs > 0) {
    return nprocs > INT_MAX ? INT_MAX : (int)nprocs;
  }
#endif
  return 1;
}

static void
proj_on_basis_staged_slice(const struct proj_on_basis_staged_job *job, int rank, int num_threads)
{
  long len = job->last - job->first;
  long quot = len / num_threads;
  long rem = len % num_threads;
  long lo = job->first + (long)rank * quot + GKYL_MIN2((long)rank, rem);
  long hi = lo + quot + (rank < rem ? 1 : 0);
  if (lo < hi) {
    proj_on_basis_staged_interval(job->up, job->tm, job->block, lo, hi, job->chunk);
  }
}

static void *
proj_on_basis_staged_worker_main(void *arg)
{
  struct proj_on_basis_staged_worker *worker = arg;
  struct proj_on_basis_staged_team *team = worker->team;
  uint64_t seen_gen = 0;

  while (true) {
    pthread_mutex_lock(&team->lock);
    while (!team->quit && team->generation == seen_gen) {
      pthread_cond_wait(&team->start_cond, &team->lock);
    }
    if (team->quit) {
      pthread_mutex_unlock(&team->lock);
      break;
    }
    seen_gen = team->generation;
    pthread_mutex_unlock(&team->lock);

    // Apply the caller's FP environment explicitly for each block.
    fesetenv(&team->job.fp_env);
#if defined(__x86_64__) || defined(__i386__)
    _mm_setcsr(team->job.mxcsr);
#endif
    proj_on_basis_staged_slice(&team->job, worker->rank, team->num_threads);

    pthread_mutex_lock(&team->lock);
    team->remaining -= 1;
    if (team->remaining == 0) {
      pthread_cond_signal(&team->done_cond);
    }
    pthread_mutex_unlock(&team->lock);
  }
  return NULL;
}

static void
proj_on_basis_staged_team_release(struct proj_on_basis_staged_team *team)
{
  pthread_mutex_lock(&team->lock);
  team->quit = true;
  pthread_cond_broadcast(&team->start_cond);
  pthread_mutex_unlock(&team->lock);

  for (int rank = 1; rank <= team->num_workers; ++rank) {
    pthread_join(team->workers[rank], NULL);
  }
  pthread_cond_destroy(&team->done_cond);
  pthread_cond_destroy(&team->start_cond);
  pthread_mutex_destroy(&team->lock);
  gkyl_free(team->worker_ranks);
  gkyl_free(team->workers);
  gkyl_free(team);
}

// Create a host worker team bounded by available CPUs (calling thread affinity
// mask on Linux, online CPUs otherwise) and max_threads. Returns NULL when
// only one thread is needed or if thread/sync initialization fails, falling
// back cleanly to single-threaded execution without leaking threads.
static struct proj_on_basis_staged_team *
proj_on_basis_staged_team_new(long max_threads)
{
  int num_cpus = proj_on_basis_staged_num_cpus();
  int num_threads = (int)GKYL_MAX2(1L, GKYL_MIN2((long)num_cpus, max_threads));
  if (num_threads <= 1) {
    return NULL;
  }

  struct proj_on_basis_staged_team *team = gkyl_calloc(1, sizeof(*team));
  team->num_threads = num_threads;
  if (pthread_mutex_init(&team->lock, NULL) != 0) {
    gkyl_free(team);
    return NULL;
  }
  if (pthread_cond_init(&team->start_cond, NULL) != 0) {
    pthread_mutex_destroy(&team->lock);
    gkyl_free(team);
    return NULL;
  }
  if (pthread_cond_init(&team->done_cond, NULL) != 0) {
    pthread_cond_destroy(&team->start_cond);
    pthread_mutex_destroy(&team->lock);
    gkyl_free(team);
    return NULL;
  }

  team->workers = gkyl_malloc(sizeof(pthread_t) * (size_t)num_threads);
  team->worker_ranks =
    gkyl_malloc(sizeof(struct proj_on_basis_staged_worker) * (size_t)num_threads);
  for (int rank = 1; rank < num_threads; ++rank) {
    team->worker_ranks[rank] = (struct proj_on_basis_staged_worker){.team = team, .rank = rank};
    if (pthread_create(
          &team->workers[rank], NULL, proj_on_basis_staged_worker_main, &team->worker_ranks[rank]
        ) != 0) {
      proj_on_basis_staged_team_release(team);
      return NULL;
    }
    team->num_workers = rank;
  }
  return team;
}

static void
proj_on_basis_staged_team_run(
  struct proj_on_basis_staged_team *team, const struct gkyl_proj_on_basis *up, double tm,
  const struct gkyl_range *block, long first, long last, struct gkyl_array *chunk
)
{
  pthread_mutex_lock(&team->lock);
  team->job = (struct proj_on_basis_staged_job){
    .up = up,
    .tm = tm,
    .block = block,
    .first = first,
    .last = last,
    .chunk = chunk,
  };
  fegetenv(&team->job.fp_env);
#if defined(__x86_64__) || defined(__i386__)
  team->job.mxcsr = _mm_getcsr();
#endif
  team->remaining = team->num_workers;
  team->generation += 1;
  pthread_cond_broadcast(&team->start_cond);
  pthread_mutex_unlock(&team->lock);

  proj_on_basis_staged_slice(&team->job, 0, team->num_threads);

  pthread_mutex_lock(&team->lock);
  while (team->remaining > 0) {
    pthread_cond_wait(&team->done_cond, &team->lock);
  }
  pthread_mutex_unlock(&team->lock);
}

static void
proj_on_basis_staged_dev(
  const struct gkyl_proj_on_basis *up, double tm, const struct gkyl_range *update_range,
  struct gkyl_array *out, size_t budget_bytes
)
{
  if (update_range->volume <= 0) {
    return;
  }
  long own_len = gkyl_range_split_len(update_range);
  if (own_len <= 0) {
    return;
  }
  if (gkyl_cu_capture_active()) {
    gkyl_cu_capture_abort_mark();
    return;
  }

  assert(out->type == GKYL_DOUBLE);
  if (out->esznc == 0 || out->ncomp == 0) {
    // Still invoke eval callbacks on owned cells without allocating zero-byte
    // device buffers or dividing by zero.
    struct gkyl_array host_zero = {
      .type = out->type,
      .elemsz = out->elemsz,
      .ncomp = 0,
      .size = 0,
      .esznc = 0,
      .data = NULL,
    };
    gkyl_proj_on_basis_advance(up, tm, update_range, &host_zero);
    return;
  }

  int ndim = update_range->ndim;
  assert(ndim > 0 && ndim <= GKYL_MAX_DIM);

  size_t max_cells_sz = budget_bytes / out->esznc;
  if (max_cells_sz == 0) {
    max_cells_sz = 1;
  }
  if (max_cells_sz > (size_t)LONG_MAX) {
    max_cells_sz = (size_t)LONG_MAX;
  }
  long max_cells = (long)max_cells_sz;

  // trail[d]: cells in dimensions d..ndim-1. The smallest d whose trailing box
  // fits in max_cells is d = split + 1.
  long trail[GKYL_MAX_DIM + 1];
  trail[ndim] = 1;
  for (int d = ndim - 1; d >= 0; --d) {
    trail[d] = trail[d + 1] * gkyl_range_shape(update_range, d);
  }
  int split = -1;
  while (trail[split + 1] > max_cells) {
    split += 1;
  }

  // Owned cells: [own_first, own_first + own_len) in row-major order of
  // update_range.
  struct gkyl_range_iter own_iter;
  gkyl_range_iter_init(&own_iter, update_range);
  long own_first = 0;
  for (int d = 0; d < ndim; ++d) {
    own_first += (long)(own_iter.idx[d] - update_range->lower[d]) * trail[d + 1];
  }
  long own_last = own_first + own_len;

  int num_coeff = proj_on_basis_num_coeff(up);
  int num_write = (int)GKYL_MIN2((size_t)num_coeff, out->ncomp);
  bool keep_tail = out->ncomp > (size_t)num_write;

  // Blocks are copied whole, so their sub-ranges come from an unsplit copy of
  // update_range.
  struct gkyl_range update_copy = *update_range;
  struct gkyl_range update_whole = gkyl_range_split(&update_copy, 1, 0);

  // Block positions: one per index of the leading dimensions and per run along
  // split.
  int run = 1, nouter = split + 1 > 0 ? split + 1 : 1;
  int outer_lower[GKYL_MAX_DIM] = {0}, outer_upper[GKYL_MAX_DIM] = {0};
  long block_cells = update_range->volume;
  if (split >= 0) {
    long split_shape = gkyl_range_shape(update_range, split);
    run = (int)GKYL_MIN2(max_cells / trail[split + 1], split_shape);
    block_cells = (long)run * trail[split + 1];
    for (int d = 0; d < split; ++d) {
      outer_lower[d] = update_range->lower[d];
      outer_upper[d] = update_range->upper[d];
    }
    outer_upper[split] = (int)((split_shape - 1) / (long)run);
  }
  if ((size_t)block_cells > SIZE_MAX / out->esznc) {
    gkyl_exit("proj_on_basis_staged: staging buffer byte size overflow");
  }

  struct gkyl_range outer;
  gkyl_range_init(&outer, nouter, outer_lower, outer_upper);

  struct gkyl_array *host_chunk = gkyl_array_new(out->type, out->ncomp, (size_t)block_cells);
  char *dev_chunk = gkyl_cu_malloc((size_t)block_cells * out->esznc);
  struct proj_on_basis_staged_team *team =
    proj_on_basis_eval_thread_safe(up) ?
      proj_on_basis_staged_team_new(GKYL_MIN2(own_len, block_cells)) :
      NULL;

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &outer);
  while (gkyl_range_iter_next(&iter)) {
    int lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
    for (int d = 0; d < ndim; ++d) {
      lower[d] = update_range->lower[d];
      upper[d] = update_range->upper[d];
    }
    if (split >= 0) {
      for (int d = 0; d < split; ++d) {
        lower[d] = upper[d] = iter.idx[d];
      }
      long lo_split = (long)update_range->lower[split] + (long)iter.idx[split] * (long)run;
      long hi_split = GKYL_MIN2(lo_split + (long)run - 1, (long)update_range->upper[split]);
      lower[split] = (int)lo_split;
      upper[split] = (int)hi_split;
    }

    struct gkyl_range block, block_sub;
    gkyl_range_init(&block, ndim, lower, upper);
    long block_first = 0;
    for (int d = 0; d < ndim; ++d) {
      block_first += (long)(lower[d] - update_range->lower[d]) * trail[d + 1];
    }
    if (block_first >= own_last) {
      break;
    }
    if (block_first + block.volume <= own_first) {
      continue;
    }
    gkyl_sub_range_init(&block_sub, &update_whole, lower, upper);

    // Owned cells of the block: [first, last) in its row-major order.
    long first = GKYL_MAX2(own_first, block_first) - block_first;
    long last = GKYL_MIN2(own_last, block_first + block.volume) - block_first;
    bool whole_block = first == 0 && last == block.volume;
    if (team) {
      proj_on_basis_staged_team_run(team, up, tm, &block, first, last, host_chunk);
    } else if (whole_block) {
      gkyl_proj_on_basis_advance(up, tm, &block, host_chunk);
    } else {
      proj_on_basis_staged_interval(up, tm, &block, first, last, host_chunk);
    }

    bool can_bulk_copy = whole_block && !keep_tail &&
                         (size_t)block.volume <= (size_t)INT_MAX / out->ncomp;
    if (can_bulk_copy) {
      gkyl_cu_memcpy(
        dev_chunk, host_chunk->data, (size_t)block.volume * out->esznc, GKYL_CU_MEMCPY_H2D
      );
      gkyl_array_copy_from_buffer(out, dev_chunk, &block_sub);
    } else {
      gkyl_cu_memcpy(
        dev_chunk, gkyl_array_cfetch(host_chunk, first), (size_t)(last - first) * out->esznc,
        GKYL_CU_MEMCPY_H2D
      );
      proj_on_basis_staged_scatter_cu(
        out, (const double *)dev_chunk, &block_sub, first, last - first, num_write
      );
    }
  }

  if (team) {
    proj_on_basis_staged_team_release(team);
  }
  gkyl_cu_free(dev_chunk);
  gkyl_array_release(host_chunk);
}
#endif

void
proj_on_basis_advance_staged_budget(
  const struct gkyl_proj_on_basis *up, double tm, const struct gkyl_range *update_range,
  struct gkyl_array *out, size_t budget_bytes
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(out)) {
    proj_on_basis_staged_dev(up, tm, update_range, out, budget_bytes);
    return;
  }
#else
  (void)budget_bytes;
#endif
  gkyl_proj_on_basis_advance(up, tm, update_range, out);
}

void
gkyl_proj_on_basis_advance_staged(
  const struct gkyl_proj_on_basis *up, double tm, const struct gkyl_range *update_range,
  struct gkyl_array *out
)
{
  proj_on_basis_advance_staged_budget(up, tm, update_range, out, GKYL_PROJ_ON_BASIS_STAGED_BYTES);
}

/* -*- c++ -*- */

// Non-RDC (-rdc=false) CUDA Graph capture/replay cache for gyrokinetic stepping phases.
//
// Lifecycle per (phase_id, exact pointer tuple) slot:
//   WARMUP           -> run body on default stream 0 (populates lazy allocations/handles) -> READY
//   READY_TO_CAPTURE -> begin ThreadLocal capture on the blocking cache->stream, bind
//                       gkyl_cu_set_active_stream(cache->stream), run body, end capture.
//                       If clean and nnodes > 0: instantiate exec, transition -> CAPTURED,
//                       and launch exec once with GPU-side event fences against stream 0.
//                       Otherwise: discard partial graph, clear CUDA error, transition ->
//                       UNCAPTURABLE, and run body once directly on stream 0 (safe because
//                       CUDA stream capture performs zero GPU execution or device writes).
//   CAPTURED         -> pre-fence (0 -> stream), cudaGraphLaunch(exec, stream), post-fence (stream -> 0).
//   UNCAPTURABLE     -> run body directly on default stream 0.

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_gk_cuda_graph_priv.h>
#include <gkyl_util.h>
}

enum gk_cg_slot_state {
  GK_CG_SLOT_WARMUP = 0,
  GK_CG_SLOT_READY = 1,
  GK_CG_SLOT_CAPTURED = 2,
  GK_CG_SLOT_UNCAPTURABLE = 3
};

struct gk_cg_slot {
  struct gk_cuda_graph_key key;
  enum gk_cg_slot_state state;
  cudaGraphExec_t exec;
  long nnodes;
};

struct gk_cuda_graph_cache {
  bool enabled;
  unsigned long phase_mask; // GKYL_CUDA_GRAPH_PHASE_MASK (bit i enables phase i), read once.
  cudaStream_t stream;
  cudaEvent_t ev_pre;
  cudaEvent_t ev_post;
  int nslots;
  struct gk_cg_slot slots[GK_CUDA_GRAPH_MAX_SLOTS];
  struct gk_cuda_graph_stats stats;
};

static bool
gk_cg_key_equal(const struct gk_cuda_graph_key *a, const struct gk_cuda_graph_key *b)
{
  if (a->phase_id != b->phase_id || a->nptrs != b->nptrs) {
    return false;
  }
  for (uint32_t i = 0; i < a->nptrs; ++i) {
    if (a->ptrs[i] != b->ptrs[i]) {
      return false;
    }
  }
  return true;
}

static void
gk_cg_launch_fenced(struct gk_cuda_graph_cache *cache, cudaGraphExec_t exec)
{
  checkCuda(cudaEventRecord(cache->ev_pre, 0));
  checkCuda(cudaStreamWaitEvent(cache->stream, cache->ev_pre, 0));
  checkCuda(cudaGraphLaunch(exec, cache->stream));
  checkCuda(cudaEventRecord(cache->ev_post, cache->stream));
  checkCuda(cudaStreamWaitEvent(0, cache->ev_post, 0));
}

extern "C" struct gk_cuda_graph_cache *
gk_cuda_graph_cache_new(bool enabled)
{
  struct gk_cuda_graph_cache *cache = (struct gk_cuda_graph_cache *)gkyl_calloc(1, sizeof(*cache));
  cache->enabled = enabled;
  cache->phase_mask = ~0UL;
  const char *pmask_env = getenv("GKYL_CUDA_GRAPH_PHASE_MASK");
  if (pmask_env && pmask_env[0] != '\0') {
    char *end = 0;
    unsigned long mask = strtoul(pmask_env, &end, 0);
    if (end && *end == '\0') {
      cache->phase_mask = mask;
    } else {
      fprintf(
        stderr, "[GK_CUDA_GRAPH] ignoring invalid GKYL_CUDA_GRAPH_PHASE_MASK='%s'\n", pmask_env
      );
    }
  }
  if (!enabled) {
    return cache;
  }
  // Use a default (blocking) capture stream rather than cudaStreamNonBlocking so that any
  // accidental stream-0 launch or memset during capture fails loudly with
  // cudaErrorStreamCaptureImplicit (triggering safe fallback to UNCAPTURABLE) instead of
  // silently executing outside the captured graph.
  if (cudaStreamCreate(&cache->stream) != cudaSuccess) {
    (void)cudaGetLastError();
    cache->enabled = false;
    return cache;
  }
  if (cudaEventCreateWithFlags(&cache->ev_pre, cudaEventDisableTiming) != cudaSuccess ||
      cudaEventCreateWithFlags(&cache->ev_post, cudaEventDisableTiming) != cudaSuccess) {
    (void)cudaGetLastError();
    if (cache->ev_pre) {
      (void)cudaEventDestroy(cache->ev_pre);
      cache->ev_pre = 0;
    }
    if (cache->ev_post) {
      (void)cudaEventDestroy(cache->ev_post);
      cache->ev_post = 0;
    }
    (void)cudaStreamDestroy(cache->stream);
    cache->stream = 0;
    cache->enabled = false;
  }
  return cache;
}

extern "C" void
gk_cuda_graph_cache_invalidate(struct gk_cuda_graph_cache *cache)
{
  if (!cache) {
    return;
  }
  if (cache->stream) {
    (void)cudaStreamSynchronize(cache->stream);
  }
  for (int i = 0; i < cache->nslots; ++i) {
    if (cache->slots[i].exec) {
      (void)cudaGraphExecDestroy(cache->slots[i].exec);
      cache->slots[i].exec = 0;
    }
  }
  cache->nslots = 0;
}

extern "C" void
gk_cuda_graph_cache_release(struct gk_cuda_graph_cache *cache)
{
  if (!cache) {
    return;
  }
  const char *dbg = getenv("GKYL_CUDA_GRAPH_DEBUG");
  if (dbg && dbg[0] == '1' && dbg[1] == '\0') {
    fprintf(
      stderr,
      "[GK_CUDA_GRAPH] enabled=%d slots=%d captures=%ld replays=%ld fallbacks=%ld nodes=%ld\n",
      (int)cache->enabled, cache->nslots, cache->stats.n_captures, cache->stats.n_replays,
      cache->stats.n_fallbacks, cache->stats.n_nodes_total
    );
  }
  gk_cuda_graph_cache_invalidate(cache);
  if (cache->ev_pre) {
    (void)cudaEventDestroy(cache->ev_pre);
  }
  if (cache->ev_post) {
    (void)cudaEventDestroy(cache->ev_post);
  }
  if (cache->stream) {
    (void)cudaStreamDestroy(cache->stream);
  }
  gkyl_free(cache);
}

extern "C" bool
gk_cuda_graph_run(
  struct gk_cuda_graph_cache *cache, const struct gk_cuda_graph_key *key,
  gk_cuda_graph_body_fn body, void *ctx
)
{
  if (!body) {
    return false;
  }
  if (!cache || !cache->enabled || !key || key->nptrs > GK_CUDA_GRAPH_MAX_PTRS) {
    body(ctx);
    return false;
  }
  if (key->phase_id >= 8 * sizeof(cache->phase_mask) ||
      (cache->phase_mask & (1UL << key->phase_id)) == 0) {
    body(ctx);
    return false;
  }
  // Never nest CUDA Graph capture inside another active capture.
  if (gkyl_cu_capture_active()) {
    body(ctx);
    return false;
  }

  struct gk_cg_slot *slot = 0;
  for (int i = 0; i < cache->nslots; ++i) {
    if (gk_cg_key_equal(&cache->slots[i].key, key)) {
      slot = &cache->slots[i];
      break;
    }
  }
  if (!slot) {
    if (cache->nslots >= GK_CUDA_GRAPH_MAX_SLOTS) {
      cache->stats.n_fallbacks += 1;
      body(ctx);
      return false;
    }
    slot = &cache->slots[cache->nslots++];
    memset(slot, 0, sizeof(*slot));
    slot->key = *key;
    slot->state = GK_CG_SLOT_WARMUP;
  }

  if (slot->state == GK_CG_SLOT_CAPTURED) {
    gk_cg_launch_fenced(cache, slot->exec);
    cache->stats.n_replays += 1;
    return true;
  }
  if (slot->state == GK_CG_SLOT_UNCAPTURABLE) {
    body(ctx);
    return false;
  }
  if (slot->state == GK_CG_SLOT_WARMUP) {
    body(ctx);
    slot->state = GK_CG_SLOT_READY;
    return false;
  }

  // SLOT_READY: attempt capture on the blocking cache->stream (stray legacy-stream work fails loudly).
  gkyl_cu_capture_abort_clear();
  cudaError_t begin_err = cudaStreamBeginCapture(cache->stream, cudaStreamCaptureModeThreadLocal);
  if (begin_err != cudaSuccess) {
    (void)cudaGetLastError();
    slot->state = GK_CG_SLOT_UNCAPTURABLE;
    cache->stats.n_fallbacks += 1;
    body(ctx);
    return false;
  }

  gkyl_cu_set_active_stream(cache->stream);
  body(ctx);
  gkyl_cu_set_active_stream(0);

  cudaGraph_t graph = 0;
  cudaError_t end_err = cudaStreamEndCapture(cache->stream, &graph);
  const bool aborted = gkyl_cu_capture_aborted();
  gkyl_cu_capture_abort_clear();
  gkyl_cu_capture_flush_deferred();

  if (end_err != cudaSuccess || aborted || !graph) {
    const char *dbg = getenv("GKYL_CUDA_GRAPH_DEBUG");
    if (dbg && dbg[0] == '1' && dbg[1] == '\0') {
      fprintf(
        stderr, "[GK_CUDA_GRAPH_FALLBACK] phase=%d end_err=%d(%s) aborted=%d graph=%p\n",
        (int)key->phase_id, (int)end_err, cudaGetErrorName(end_err), (int)aborted, (void *)graph
      );
    }
    if (graph) {
      (void)cudaGraphDestroy(graph);
    }
    (void)cudaGetLastError();
    slot->state = GK_CG_SLOT_UNCAPTURABLE;
    cache->stats.n_fallbacks += 1;
    body(ctx);
    return false;
  }

  size_t nnodes = 0;
  cudaError_t nodes_err = cudaGraphGetNodes(graph, 0, &nnodes);
  if (nodes_err != cudaSuccess || nnodes == 0) {
    (void)cudaGraphDestroy(graph);
    (void)cudaGetLastError();
    slot->state = GK_CG_SLOT_UNCAPTURABLE;
    cache->stats.n_fallbacks += 1;
    body(ctx);
    return false;
  }

  cudaGraphExec_t exec = 0;
#if CUDART_VERSION >= 12000
  cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0);
#else
  cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0, 0, 0);
#endif
  (void)cudaGraphDestroy(graph);

  if (inst_err != cudaSuccess || !exec) {
    (void)cudaGetLastError();
    slot->state = GK_CG_SLOT_UNCAPTURABLE;
    cache->stats.n_fallbacks += 1;
    body(ctx);
    return false;
  }

  slot->exec = exec;
  slot->nnodes = (long)nnodes;
  slot->state = GK_CG_SLOT_CAPTURED;
  cache->stats.n_captures += 1;
  cache->stats.n_nodes_total += (long)nnodes;

  gk_cg_launch_fenced(cache, slot->exec);
  cache->stats.n_replays += 1;
  return true;
}

extern "C" bool
gk_cuda_graph_cache_enabled(const struct gk_cuda_graph_cache *cache)
{
  return cache && cache->enabled;
}

extern "C" struct gk_cuda_graph_stats
gk_cuda_graph_cache_stats(const struct gk_cuda_graph_cache *cache)
{
  if (!cache) {
    struct gk_cuda_graph_stats z = {0};
    return z;
  }
  return cache->stats;
}

// Private header: not for direct use
#pragma once

#include <stdbool.h>
#include <stdint.h>

// Private CUDA Graph capture/replay cache for hot gyrokinetic stepping phases.
// Pure C interface; safe to include from CPU-only builds (no-op stubs when !GKYL_HAVE_CUDA).

#define GK_CUDA_GRAPH_MAX_PTRS 20
#define GK_CUDA_GRAPH_MAX_SLOTS 16

enum gk_cuda_graph_phase {
  GK_CG_PHASE_DFDT_GPU = 1,
  GK_CG_PHASE_IMPLICIT_BGK_PREP = 2,
  GK_CG_PHASE_CALC_FIELD = 3,
  GK_CG_PHASE_APPLY_BC = 4
};

struct gk_cuda_graph_key {
  uint32_t phase_id;
  uint32_t nptrs;
  uintptr_t ptrs[GK_CUDA_GRAPH_MAX_PTRS];
};

struct gk_cuda_graph_stats {
  long n_captures;
  long n_replays;
  long n_fallbacks;
  long n_nodes_total;
};

struct gk_cuda_graph_cache;

typedef void (*gk_cuda_graph_body_fn)(void *ctx);

#ifdef GKYL_HAVE_CUDA
struct gk_cuda_graph_cache *gk_cuda_graph_cache_new(bool enabled);
void gk_cuda_graph_cache_release(struct gk_cuda_graph_cache *cache);
void gk_cuda_graph_cache_invalidate(struct gk_cuda_graph_cache *cache);
bool gk_cuda_graph_run(
  struct gk_cuda_graph_cache *cache, const struct gk_cuda_graph_key *key,
  gk_cuda_graph_body_fn body, void *ctx
);
struct gk_cuda_graph_stats gk_cuda_graph_cache_stats(const struct gk_cuda_graph_cache *cache);
bool gk_cuda_graph_cache_enabled(const struct gk_cuda_graph_cache *cache);
#else
static inline bool
gk_cuda_graph_cache_enabled(const struct gk_cuda_graph_cache *cache)
{
  (void)cache;
  return false;
}
static inline struct gk_cuda_graph_cache *
gk_cuda_graph_cache_new(bool enabled)
{
  (void)enabled;
  return 0;
}
static inline void
gk_cuda_graph_cache_release(struct gk_cuda_graph_cache *cache)
{
  (void)cache;
}
static inline void
gk_cuda_graph_cache_invalidate(struct gk_cuda_graph_cache *cache)
{
  (void)cache;
}
static inline bool
gk_cuda_graph_run(
  struct gk_cuda_graph_cache *cache, const struct gk_cuda_graph_key *key,
  gk_cuda_graph_body_fn body, void *ctx
)
{
  (void)cache;
  (void)key;
  if (body) {
    body(ctx);
  }
  return false;
}
static inline struct gk_cuda_graph_stats
gk_cuda_graph_cache_stats(const struct gk_cuda_graph_cache *cache)
{
  (void)cache;
  struct gk_cuda_graph_stats st = {0};
  return st;
}
#endif

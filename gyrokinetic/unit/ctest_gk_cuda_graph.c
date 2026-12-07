#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_gk_cuda_graph_priv.h>
#include <math.h>
#include <stdint.h>

static void
cpu_inc_body(void *vctx)
{
  *(int *)vctx += 1;
}

static void
test_gk_cuda_graph_cpu_smoke(void)
{
  struct gk_cuda_graph_cache *cache = gk_cuda_graph_cache_new(false);
  TEST_CHECK(!gk_cuda_graph_cache_enabled(cache));
  int counter = 0;
  struct gk_cuda_graph_key key = {.phase_id = GK_CG_PHASE_DFDT_GPU, .nptrs = 1, .ptrs = {1}};
  TEST_CHECK(!gk_cuda_graph_run(cache, &key, cpu_inc_body, &counter) && counter == 1);
  TEST_CHECK(!gk_cuda_graph_run(cache, &key, NULL, &counter) && counter == 1);
  struct gk_cuda_graph_stats st = gk_cuda_graph_cache_stats(cache);
  TEST_CHECK(st.n_captures == 0 && st.n_replays == 0 && st.n_fallbacks == 0);
  gk_cuda_graph_cache_invalidate(cache);
  gk_cuda_graph_cache_release(cache);
}

#ifdef GKYL_HAVE_CUDA
struct cg_dev_ctx {
  struct gkyl_array *a, *b;
  double *host_sink;
  bool trigger_d2h, trigger_alloc;
};

static void
cg_dev_body(void *vctx)
{
  struct cg_dev_ctx *c = vctx;
  gkyl_array_accumulate(c->a, 1.0, c->b);
  if (c->trigger_d2h) {
    gkyl_cu_memcpy(c->host_sink, c->a->data, sizeof(double), GKYL_CU_MEMCPY_D2H);
  }
  if (c->trigger_alloc) {
    void *d = gkyl_cu_malloc(64), *h = gkyl_cu_malloc_host(64);
    gkyl_cu_free(d);
    gkyl_cu_free_host(h);
  }
}

static void
test_gk_cuda_graph_lifecycle_dev(void)
{
  const long n = 64;
  struct gkyl_array *a_ref = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, n);
  struct gkyl_array *a_cg = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, n);
  struct gkyl_array *a_fb = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, n);
  struct gkyl_array *b = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, n);
  struct gkyl_array *h_ref = gkyl_array_new(GKYL_DOUBLE, 1, n);
  struct gkyl_array *h_cg = gkyl_array_new(GKYL_DOUBLE, 1, n);
  gkyl_array_clear(a_ref, 1.5);
  gkyl_array_clear(a_cg, 1.5);
  gkyl_array_clear(b, 0.25);

  struct gk_cuda_graph_cache *cache = gk_cuda_graph_cache_new(true);
  TEST_CHECK(cache != NULL && gk_cuda_graph_cache_enabled(cache));

  // Capture + replay parity: step 0 warms up, steps 1..5 capture and replay.
  struct gk_cuda_graph_key key = {.phase_id = GK_CG_PHASE_DFDT_GPU, .nptrs = 2};
  key.ptrs[0] = (uintptr_t)a_cg;
  key.ptrs[1] = (uintptr_t)b;
  struct cg_dev_ctx ctx = {.a = a_cg, .b = b};
  for (int s = 0; s < 6; ++s) {
    gkyl_array_accumulate(a_ref, 1.0, b);
    bool graphed = gk_cuda_graph_run(cache, &key, cg_dev_body, &ctx);
    TEST_CHECK(s == 0 ? !graphed : graphed);
  }
  gkyl_array_copy(h_ref, a_ref);
  gkyl_array_copy(h_cg, a_cg);
  for (long i = 0; i < n; ++i) {
    double vr = ((const double *)gkyl_array_cfetch(h_ref, i))[0];
    double vc = ((const double *)gkyl_array_cfetch(h_cg, i))[0];
    TEST_CHECK(fabs(vr - vc) < 1e-14);
  }
  struct gk_cuda_graph_stats st = gk_cuda_graph_cache_stats(cache);
  TEST_CHECK(
    st.n_captures == 1 && st.n_replays == 5 && st.n_fallbacks == 0 && st.n_nodes_total >= 1
  );

  // Uncapturable D2H body and allocating body (deferred flush): abort cleanly, execute once per call.
  double sink = 0.0;
  const uint32_t phases[2] = {GK_CG_PHASE_APPLY_BC, GK_CG_PHASE_CALC_FIELD};
  for (int mode = 0; mode < 2; ++mode) {
    gkyl_array_clear(a_fb, 2.0 + 3.0 * mode);
    key.phase_id = phases[mode];
    key.ptrs[0] = (uintptr_t)a_fb;
    struct cg_dev_ctx fctx = {
      .a = a_fb,
      .b = b,
      .host_sink = &sink,
      .trigger_d2h = (mode == 0),
      .trigger_alloc = (mode == 1),
    };
    for (int s = 0; s < 4; ++s) {
      TEST_CHECK(!gk_cuda_graph_run(cache, &key, cg_dev_body, &fctx));
    }
    gkyl_array_copy(h_cg, a_fb);
    TEST_CHECK(fabs(((const double *)gkyl_array_cfetch(h_cg, 0))[0] - (3.0 + 3.0 * mode)) < 1e-14);
    TEST_CHECK(gk_cuda_graph_cache_stats(cache).n_fallbacks == mode + 1);
  }

  gk_cuda_graph_cache_invalidate(cache);
  gk_cuda_graph_cache_release(cache);
  gkyl_array_release(a_ref);
  gkyl_array_release(a_cg);
  gkyl_array_release(a_fb);
  gkyl_array_release(b);
  gkyl_array_release(h_ref);
  gkyl_array_release(h_cg);
}
#endif

TEST_LIST = {
  {"test_gk_cuda_graph_cpu_smoke", test_gk_cuda_graph_cpu_smoke},
#ifdef GKYL_HAVE_CUDA
  {"test_gk_cuda_graph_lifecycle_dev", test_gk_cuda_graph_lifecycle_dev},
#endif
  {NULL, NULL}
};

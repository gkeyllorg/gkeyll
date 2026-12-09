#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_util.h>

// Output command for use in debugging memory usage
#define GKYL_MEMMSG(fmt, ...)            \
  do {                                   \
    if (gkyl_mem_debug)                  \
      fprintf(stderr, fmt, __VA_ARGS__); \
  } while (0);

// Output command for use in debugging CUDA memory usage
#define GKYL_CU_MEMMSG(fmt, ...)         \
  do {                                   \
    if (gkyl_cu_dev_mem_debug)           \
      fprintf(stderr, fmt, __VA_ARGS__); \
  } while (0);

// by default, do not print memory allocation traces
static bool gkyl_mem_debug = false;
static bool gkyl_cu_dev_mem_debug = false;

void
gkyl_mem_debug_set(bool flag)
{
  gkyl_mem_debug = flag;
}

void
gkyl_cu_dev_mem_debug_set(bool flag)
{
  gkyl_cu_dev_mem_debug = flag;
}

// Compute first 'align' boundary after 'num'
#define align_up(num, align) (((num) + ((align) - 1)) & ~((align) - 1))

static const size_t PTR_OFFSET_SZ = sizeof(uint16_t);

void *
gkyl_malloc_(const char *file, int line, const char *func, size_t size)
{
  void *mem = malloc(size);
  GKYL_MEMMSG("%p [%zu] 0.malloc: %s %s:%d\n", mem, size, file, func, line);
  if (0 == mem) {
    gkyl_exit("malloc failed!");
  }
  return mem;
}

void *
gkyl_calloc_(const char *file, int line, const char *func, size_t num, size_t size)
{
  void *mem = calloc(num, size);
  GKYL_MEMMSG("%p [%zu] 0.calloc: %s %s:%d\n", mem, size, file, func, line);
  if (0 == mem) {
    gkyl_exit("calloc failed!");
  }
  return mem;
}

void *
gkyl_realloc_(const char *file, int line, const char *func, void *ptr, size_t new_size)
{
  void *mem = realloc(ptr, new_size);
  GKYL_MEMMSG("%p [%zu] 0.realloc: %s %s:%d\n", mem, new_size, file, func, line);
  if (0 == mem) {
    gkyl_exit("realloc failed!");
  }
  return mem;
}

void
gkyl_free_(const char *file, int line, const char *func, void *ptr)
{
  GKYL_MEMMSG("%p 1.free: %s %s:%d\n", ptr, file, func, line);
  free(ptr);
}

void *
gkyl_aligned_alloc_(const char *file, int line, const char *func, size_t align, size_t size)
{
  void *ptr = 0;
  assert((align & (align - 1)) == 0); // power of 2?

  if (align && size) {
    uint32_t hdr_size = PTR_OFFSET_SZ + (align - 1);
    void *p = gkyl_calloc(size + hdr_size, 1);
    if (p) {
      ptr = (void *)align_up(((uintptr_t)p + PTR_OFFSET_SZ), align);
      *((uint16_t *)ptr - 1) = (uint16_t)((uintptr_t)ptr - (uintptr_t)p);
    }
  }

  GKYL_MEMMSG("%p 0.aligned_alloc: %s %s:%d\n", ptr, file, func, line);
  return ptr;
}

void *
gkyl_aligned_realloc_(
  const char *file, int line, const char *func, void *ptr, size_t align, size_t old_sz,
  size_t new_sz
)
{
  void *nptr = gkyl_aligned_alloc(align, new_sz);
  if (0 == nptr) {
    gkyl_exit("aligned_realloc failed!");
    return 0;
  }
  memcpy(nptr, ptr, old_sz < new_sz ? old_sz : new_sz);
  gkyl_aligned_free(ptr);

  GKYL_MEMMSG("%p 0.aligned_realloc: %s %s:%d\n", ptr, file, func, line);
  return nptr;
}

void
gkyl_aligned_free_(const char *file, int line, const char *func, void *ptr)
{
  assert(ptr);
  GKYL_MEMMSG("%p 1.aligned_free: %s %s:%d\n", ptr, file, func, line);

  uint16_t offset = *((uint16_t *)ptr - 1);
  gkyl_free((uint8_t *)ptr - offset);
}

struct gkyl_mem_buff_tag {
  bool on_gpu; // is this on GPU?
  size_t count; // size of memory in bytes
  char *data; // Allocated memory
};

gkyl_mem_buff
gkyl_mem_buff_new(size_t count)
{
  struct gkyl_mem_buff_tag *mem = gkyl_malloc(sizeof(*mem));
  mem->on_gpu = false;
  mem->count = count;
  mem->data = gkyl_malloc(count);
  return mem;
}

gkyl_mem_buff
gkyl_mem_buff_cu_new(size_t count)
{
  struct gkyl_mem_buff_tag *mem = gkyl_malloc(sizeof(*mem));
  mem->on_gpu = true;
  mem->count = count;
  mem->data = gkyl_cu_malloc(count);
  return mem;
}

gkyl_mem_buff
gkyl_mem_buff_resize(gkyl_mem_buff mem, size_t count)
{
  if (count > mem->count) {
    if (mem->on_gpu) {
      char *data_new = gkyl_cu_malloc(count);
      gkyl_cu_memcpy(data_new, mem->data, mem->count, GKYL_CU_MEMCPY_D2D);
      gkyl_cu_free(mem->data);
      mem->data = data_new;
    } else {
      mem->data = gkyl_realloc(mem->data, count);
    }
    mem->count = count;
  }
  return mem;
}

size_t
gkyl_mem_buff_size(gkyl_mem_buff mem)
{
  return mem->count;
}

char *
gkyl_mem_buff_data(gkyl_mem_buff mem)
{
  return mem->data;
}

void
gkyl_mem_buff_release(gkyl_mem_buff mem)
{
  if (mem->on_gpu) {
    gkyl_cu_free(mem->data);
  } else {
    gkyl_free(mem->data);
  }

  gkyl_free(mem);
}

// CUDA specific code

#ifdef GKYL_HAVE_CUDA

#include <cuda_runtime.h>
#include <pthread.h>

static __thread cudaStream_t gkyl_cu_active_stream_tls = 0;
static __thread bool gkyl_cu_capture_aborted_tls = false;

cudaStream_t
gkyl_cu_active_stream(void)
{
  return gkyl_cu_active_stream_tls;
}

void
gkyl_cu_set_active_stream(cudaStream_t stream)
{
  gkyl_cu_active_stream_tls = stream;
}

bool
gkyl_cu_capture_active(void)
{
  return gkyl_cu_active_stream_tls != 0;
}

void
gkyl_cu_capture_abort_mark(void)
{
  gkyl_cu_capture_aborted_tls = true;
}

bool
gkyl_cu_capture_aborted(void)
{
  return gkyl_cu_capture_aborted_tls;
}

void
gkyl_cu_capture_abort_clear(void)
{
  gkyl_cu_capture_aborted_tls = false;
}

// Allocation calls are prohibited while a ThreadLocal stream capture is active on this thread: they
// would invalidate the capture and, for cudaMalloc, fail and exit. During capture we therefore mark
// the capture aborted and skip the CUDA call. Device and pinned-host frees are deferred in
// dynamically grown mutex-protected lists until gkyl_cu_capture_flush_deferred() runs; pinned-host
// allocations fall back to pageable memory tracked in a shared mutex-protected list so cross-thread
// frees and >64 allocations always release with free() cleanly.
struct gkyl_cu_ptr_list {
  void **items;
  size_t len;
  size_t cap;
};

static pthread_mutex_t gkyl_cu_capture_lock = PTHREAD_MUTEX_INITIALIZER;
static struct gkyl_cu_ptr_list gkyl_cu_deferred_free = {0};
static struct gkyl_cu_ptr_list gkyl_cu_deferred_free_host = {0};
static struct gkyl_cu_ptr_list gkyl_cu_host_fallback = {0};
static size_t gkyl_cu_host_fallback_count = 0;

static void
gkyl_cu_ptr_list_push(struct gkyl_cu_ptr_list *list, void *ptr)
{
  if (list->len == list->cap) {
    size_t new_cap = list->cap ? list->cap * 2 : 64;
    void **new_items = realloc(list->items, new_cap * sizeof(void *));
    if (0 == new_items) {
      gkyl_exit("realloc failed in CUDA capture tracking list!");
    }
    list->items = new_items;
    list->cap = new_cap;
  }
  list->items[list->len++] = ptr;
}

void
gkyl_cu_capture_flush_deferred(void)
{
  pthread_mutex_lock(&gkyl_cu_capture_lock);
  struct gkyl_cu_ptr_list dev_list = gkyl_cu_deferred_free;
  struct gkyl_cu_ptr_list host_list = gkyl_cu_deferred_free_host;
  gkyl_cu_deferred_free = (struct gkyl_cu_ptr_list){0};
  gkyl_cu_deferred_free_host = (struct gkyl_cu_ptr_list){0};
  pthread_mutex_unlock(&gkyl_cu_capture_lock);

  for (size_t i = 0; i < dev_list.len; ++i) {
    cudaFree(dev_list.items[i]);
  }
  free(dev_list.items);
  for (size_t i = 0; i < host_list.len; ++i) {
    cudaFreeHost(host_list.items[i]);
  }
  free(host_list.items);
}

static bool
gkyl_cu_take_host_fallback(void *ptr)
{
  if (!ptr || __atomic_load_n(&gkyl_cu_host_fallback_count, __ATOMIC_ACQUIRE) == 0) {
    return false;
  }
  bool found = false;
  pthread_mutex_lock(&gkyl_cu_capture_lock);
  for (size_t i = 0; i < gkyl_cu_host_fallback.len; ++i) {
    if (gkyl_cu_host_fallback.items[i] == ptr) {
      gkyl_cu_host_fallback.items[i] = gkyl_cu_host_fallback.items[--gkyl_cu_host_fallback.len];
      __atomic_store_n(&gkyl_cu_host_fallback_count, gkyl_cu_host_fallback.len, __ATOMIC_RELEASE);
      if (gkyl_cu_host_fallback.len == 0) {
        free(gkyl_cu_host_fallback.items);
        gkyl_cu_host_fallback = (struct gkyl_cu_ptr_list){0};
      }
      found = true;
      break;
    }
  }
  pthread_mutex_unlock(&gkyl_cu_capture_lock);
  return found;
}

void *
gkyl_cu_malloc_(const char *file, int line, const char *func, size_t size)
{
  if (gkyl_cu_active_stream_tls != 0) {
    gkyl_cu_capture_aborted_tls = true;
    return 0;
  }
  void *ptr;
  cudaError_t err = cudaMalloc(&ptr, size);
  if (err != cudaSuccess) {
    gkyl_exit("cudaMalloc failed!");
  }

  GKYL_CU_MEMMSG("%p 0.cudaMalloc: %s %s:%d\n", ptr, file, func, line);

  return ptr;
}

void *
gkyl_cu_malloc_host_(const char *file, int line, const char *func, size_t size)
{
  if (gkyl_cu_active_stream_tls != 0) {
    gkyl_cu_capture_aborted_tls = true;
    void *hptr = malloc(size > 0 ? size : 1);
    if (0 == hptr) {
      gkyl_exit("malloc failed!");
    }
    pthread_mutex_lock(&gkyl_cu_capture_lock);
    gkyl_cu_ptr_list_push(&gkyl_cu_host_fallback, hptr);
    __atomic_store_n(&gkyl_cu_host_fallback_count, gkyl_cu_host_fallback.len, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&gkyl_cu_capture_lock);
    return hptr;
  }
  // Allocate pinned host memory.
  void *ptr;
  cudaError_t err = cudaMallocHost(&ptr, size);
  if (err != cudaSuccess) {
    gkyl_exit("cudaMallocHost failed!");
  }

  GKYL_CU_MEMMSG("%p 0.cudaMallocHost: %s %s:%d\n", ptr, file, func, line);

  return ptr;
}

void
gkyl_cu_free_(const char *file, int line, const char *func, void *ptr)
{
  if (gkyl_cu_active_stream_tls != 0) {
    gkyl_cu_capture_aborted_tls = true;
    if (ptr) {
      pthread_mutex_lock(&gkyl_cu_capture_lock);
      gkyl_cu_ptr_list_push(&gkyl_cu_deferred_free, ptr);
      pthread_mutex_unlock(&gkyl_cu_capture_lock);
    }
    return;
  }
  GKYL_CU_MEMMSG("%p 1.cudaFree: %s %s:%d\n", ptr, file, func, line);
  cudaFree(ptr);
}

void
gkyl_cu_free_host_(const char *file, int line, const char *func, void *ptr)
{
  if (gkyl_cu_take_host_fallback(ptr)) {
    free(ptr);
    return;
  }
  if (gkyl_cu_active_stream_tls != 0) {
    gkyl_cu_capture_aborted_tls = true;
    if (ptr) {
      pthread_mutex_lock(&gkyl_cu_capture_lock);
      gkyl_cu_ptr_list_push(&gkyl_cu_deferred_free_host, ptr);
      pthread_mutex_unlock(&gkyl_cu_capture_lock);
    }
    return;
  }
  GKYL_CU_MEMMSG("%p 1.cudaFreeHost: %s %s:%d\n", ptr, file, func, line);
  cudaFreeHost(ptr);
}

void
gkyl_cu_memcpy(void *dst, const void *src, size_t count, enum gkyl_cu_memcpy_kind kind)
{
  if (gkyl_cu_active_stream_tls != 0) {
    if (kind == GKYL_CU_MEMCPY_D2D) {
      cudaError_t err =
        cudaMemcpyAsync(dst, src, count, (enum cudaMemcpyKind)kind, gkyl_cu_active_stream_tls);
      if (err != cudaSuccess) {
        gkyl_cu_capture_aborted_tls = true;
      }
      return;
    }
    // Non-D2D synchronous copies cannot be captured; abort capture cleanly for fallback.
    gkyl_cu_capture_aborted_tls = true;
    return;
  }
  cudaError_t err = cudaMemcpy(dst, src, count, kind);
  if (err != cudaSuccess) {
    char str[1024];
    sprintf(str, "\nCUDA error: %s\n", cudaGetErrorString(err));
    gkyl_exit(str);
  }
}

void
gkyl_cu_memcpy_async(
  void *dst, const void *src, size_t count, enum gkyl_cu_memcpy_kind kind, cudaStream_t stream
)
{
  cudaStream_t eff = (gkyl_cu_active_stream_tls != 0 && stream == 0) ? gkyl_cu_active_stream_tls :
                                                                       stream;
  cudaError_t err = cudaMemcpyAsync(dst, src, count, kind, eff);
  if (err != cudaSuccess) {
    if (gkyl_cu_active_stream_tls != 0) {
      gkyl_cu_capture_aborted_tls = true;
      return;
    }
    char str[1024];
    sprintf(str, "\nCUDA error: %s\n", cudaGetErrorString(err));
    gkyl_exit(str);
  }
}

void
gkyl_cu_memset(void *data, int val, size_t count)
{
  if (gkyl_cu_active_stream_tls != 0) {
    cudaError_t err = cudaMemsetAsync(data, val, count, gkyl_cu_active_stream_tls);
    if (err != cudaSuccess) {
      gkyl_cu_capture_aborted_tls = true;
    }
    return;
  }
  cudaError_t err = cudaMemset(data, val, count);
  if (err != cudaSuccess) {
    gkyl_exit("gkyl_cu_memset failed!");
  }
}

#else

// These non-CUDA functions will simply abort. When not using CUDA
// none of these methods should be called at all.

void *
gkyl_cu_malloc_(const char *file, int line, const char *func, size_t size)
{
  assert(false);
  return 0;
}

void *
gkyl_cu_malloc_host_(const char *file, int line, const char *func, size_t size)
{
  assert(false);
  return 0;
}

void
gkyl_cu_free_(const char *file, int line, const char *func, void *ptr)
{
  assert(false);
}

void
gkyl_cu_free_host_(const char *file, int line, const char *func, void *ptr)
{
  assert(false);
}

void
gkyl_cu_memcpy(void *dst, const void *src, size_t count, enum gkyl_cu_memcpy_kind kind)
{
  assert(false);
}

void
gkyl_cu_memcpy_async(
  void *dst, const void *src, size_t count, enum gkyl_cu_memcpy_kind kind, int stream
)
{
  assert(false);
}

void
gkyl_cu_memset(void *data, int val, size_t count)
{
  assert(false);
}

#endif // CUDA specific code

// Host or device allocators.

void *
gkyl_calloc_hodev_(
  const char *file, int line, const char *func, bool use_gpu, size_t num, size_t size
)
{
  if (use_gpu) {
    void *ptr = gkyl_cu_malloc_(file, line, func, num * size);
    gkyl_cu_memset(ptr, 0, num * size);
    return ptr;
  }
  return gkyl_calloc_(file, line, func, num, size);
}

void
gkyl_free_hodev_(const char *file, int line, const char *func, bool use_gpu, void *ptr)
{
  if (use_gpu) {
    gkyl_cu_free_(file, line, func, ptr);
  } else {
    gkyl_free_(file, line, func, ptr);
  }
}

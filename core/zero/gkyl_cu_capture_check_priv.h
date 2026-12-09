#pragma once

// Capture-aware CUDA error check for code that may run inside a CUDA Graph capture.
//
// Outside a capture this behaves exactly like checkCuda (print and exit on error). While a
// ThreadLocal stream capture is active on this thread, an error only invalidates the capture: the
// capture is marked aborted, the sticky launch error is cleared, and the capture caller re-runs
// the body uncaptured, where this check is fatal again. Kept in its own header so that only
// the translation units that can run inside a captured body include it.

#include <gkyl_alloc.h>
#include <gkyl_util.h>

#ifdef GKYL_HAVE_CUDA

static inline cudaError_t
gkyl_cu_check_capture_impl_(cudaError_t code, const char *func, const char *file, int line)
{
  if (code != cudaSuccess && gkyl_cu_capture_active()) {
    gkyl_cu_capture_abort_mark();
    (void)cudaGetLastError();
    return code;
  }
  return __checkCudaErrors__(code, func, file, line);
}

#define gkyl_cu_check_capture(val) gkyl_cu_check_capture_impl_((val), #val, __FILE__, __LINE__)

#endif

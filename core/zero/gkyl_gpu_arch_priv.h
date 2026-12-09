// Private header: not for direct use
#pragma once

// Dynamic shared-memory launch admission; CUDA C++ only, except the declarations of the admission's
// test seams gpu_arch_admit_test_fault and gpu_arch_admit_test_optin_bytes, which C tests also see.
//
// gpu_arch_admit_dynamic_smem queries the current device and kernel at run time, so it holds on
// every architecture.

// Static plus dynamic shared memory of a CTA that needs no opt-in, on every architecture (bytes).
#define GPU_ARCH_DEFAULT_SMEM_PER_BLOCK 49152

#ifdef __NVCC__

#include <cuda_runtime.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Test seam of gpu_arch_admit_dynamic_smem (defined in core/zero/gpu_arch_cu.cu): cudaSuccess
// unless a test sets another value, which every admission then returns before any CUDA call, so
// that the test drives a library call site's error exit. Set it only while no admission runs.
extern cudaError_t gpu_arch_admit_test_fault;

// Test seam of gpu_arch_admit_dynamic_smem (defined in core/zero/gpu_arch_cu.cu): 0 unless a test
// sets a per-CTA shared-memory limit in bytes (static plus dynamic), which every admission then
// enforces as well as the device's, so that the test runs a launch site's choice for a device with
// less shared memory. Set it only while no admission runs.
extern size_t gpu_arch_admit_test_optin_bytes;

#ifdef __cplusplus
}
#endif

#endif // __NVCC__

#ifdef __CUDACC__

// C++ linkage, so that the header can also be included from an extern "C" block.
extern "C++" {

#include <cuda_runtime.h>
#include <stddef.h>

/*
 * Implementation rationale of gpu_arch_admit_dynamic_smem. The static size counted is the
 * kernel's attr.sharedSizeBytes, which includes any compiler reserve, and the device's
 * cudaDevAttrMaxSharedMemoryPerBlockOptin already excludes the per-CTA system reserve, so nothing
 * else is subtracted. The kernel's current dynamic cap starts at 48 KiB less its static size; a
 * raise sets it to the opt-in limit less the static size, the same value for every caller, so the
 * cap never decreases and concurrent admissions of one kernel cannot undo each other. The helper
 * is header-only, so its CUDA calls go to the CUDA runtime of the library that registered func
 * (its host stub, as passed to <<<>>>) and launches it. gpu_arch_admit_test_fault and
 * gpu_arch_admit_test_optin_bytes are test-only seams, cudaSuccess and 0 unless a unit test sets
 * them; their checks cost a few host instructions.
 */

// Admits a launch of func with dynamic_bytes of dynamic shared memory on the current device;
// launch only on cudaSuccess. Returns gpu_arch_admit_test_fault if a test set it. Queries func's
// attributes, then above its dynamic cap the device opt-in limit, returning any query error;
// returns cudaErrorInvalidValue without cudaFuncSetAttribute if static + dynamic_bytes exceeds
// the limit (or gpu_arch_admit_test_optin_bytes when a test set it), else cudaSuccess or the result
// of cudaFuncSetAttribute raising the cap.
template <typename Kernel>
static inline cudaError_t
gpu_arch_admit_dynamic_smem(Kernel *func, size_t dynamic_bytes)
{
  if (gpu_arch_admit_test_fault != cudaSuccess) {
    return gpu_arch_admit_test_fault;
  }
  struct cudaFuncAttributes attr;
  cudaError_t err = cudaFuncGetAttributes(&attr, func);
  if (err != cudaSuccess) {
    return err;
  }
  const size_t test_optin = gpu_arch_admit_test_optin_bytes;
  if (test_optin != 0 &&
      (attr.sharedSizeBytes > test_optin || dynamic_bytes > test_optin - attr.sharedSizeBytes)) {
    return cudaErrorInvalidValue;
  }
  if (dynamic_bytes <= (size_t)attr.maxDynamicSharedSizeBytes) {
    return cudaSuccess;
  }

  int device = 0, optin_bytes = 0;
  err = cudaGetDevice(&device);
  if (err == cudaSuccess) {
    err = cudaDeviceGetAttribute(&optin_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  }
  if (err != cudaSuccess) {
    return err;
  }
  const size_t optin = (size_t)optin_bytes;
  if (attr.sharedSizeBytes > optin || dynamic_bytes > optin - attr.sharedSizeBytes) {
    return cudaErrorInvalidValue;
  }
  return cudaFuncSetAttribute(
    func, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(optin - attr.sharedSizeBytes)
  );
}

} // extern "C++"

#endif // __CUDACC__

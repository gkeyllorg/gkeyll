// Private header: not for direct use. Launch helpers of the PKPM kernels that run one block per
// configuration cell with its threads over the velocity cells (CUDA sources only).
#pragma once

#include <stdio.h>

#include <gkyl_util.h>

/**
 * Threads of a block over the velocity cells (or faces) of a configuration cell: their number
 * rounded up to whole warps, at most GKYL_DEFAULT_NUM_THREADS (the kernels use up to 255
 * registers per thread, so a block holds at most 256 threads; the threads loop over the cells
 * beyond that).
 *
 * @param num_vel Number of velocity cells (or faces) of a configuration cell.
 * @return Number of threads per block.
 */
static inline int
pkpm_block_launch_threads(int num_vel)
{
  int nt = 32 * ((num_vel + 31) / 32);
  return nt < 32 ? 32 : (nt > GKYL_DEFAULT_NUM_THREADS ? GKYL_DEFAULT_NUM_THREADS : nt);
}

/**
 * Allow a kernel the dynamic shared memory it needs beyond the default 48 KB (the 3x kernels),
 * after checking it against the opt-in limit of the device.
 *
 * @param kern Kernel (host pointer of the __global__ function).
 * @param bytes Dynamic shared memory of a block, in bytes.
 */
static inline void
pkpm_block_launch_set_shared(const void *kern, size_t bytes)
{
  int dev, max_optin;
  checkCuda(cudaGetDevice(&dev));
  checkCuda(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  struct cudaFuncAttributes attr;
  checkCuda(cudaFuncGetAttributes(&attr, kern));
  if (bytes + attr.sharedSizeBytes > (size_t)max_optin) {
    fprintf(
      stderr, "PKPM kernel needs %zu bytes of shared memory per block; the device allows %d.\n",
      bytes + attr.sharedSizeBytes, max_optin
    );
    gkyl_exit("pkpm_block_launch_set_shared: not enough shared memory.");
  }
  checkCuda(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

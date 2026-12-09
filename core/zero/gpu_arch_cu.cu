/* -*- c++ -*- */

// Definitions of the test seams of gpu_arch_admit_dynamic_smem (core/zero/gkyl_gpu_arch_priv.h).

#include <gkyl_gpu_arch_priv.h>

cudaError_t gpu_arch_admit_test_fault = cudaSuccess;
size_t gpu_arch_admit_test_optin_bytes = 0;

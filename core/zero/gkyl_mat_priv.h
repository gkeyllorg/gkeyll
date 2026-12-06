#pragma once

#include <gkyl_array.h>
#include <gkyl_mat.h>
#include <gkyl_mat_warp_lu_priv.h>
#include <gkyl_util.h>
#include <gkyl_ref_count.h>

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

#ifdef GKYL_HAVE_CUDA
#if !defined(CUBLAS_V2_H_)
#include <cublas_v2.h>
#endif
#endif

struct gkyl_mat_mm_array_mem {
  // info for alpha*matrix_multiplication(A,B) + Beta*C = C
  // using mat_mm_array
  bool on_gpu; // flag to indicate if we are on GPU
  double alpha;
  double beta;
  enum gkyl_mat_trans transa;
  enum gkyl_mat_trans transb;
  struct gkyl_mat *A;

#ifdef GKYL_HAVE_CUDA
  cublasHandle_t cuh; // cublas handle
#endif
};
struct gkyl_mat_mm_mem {
  bool on_gpu; // flag to indicate if the multiplies run on the GPU

#ifdef GKYL_HAVE_CUDA
  cublasHandle_t cuh; // cuBLAS handle, owned by this object; null on the host
#endif
  struct gkyl_ref_count ref_count;
};

struct gkyl_nmat_mem {
  bool on_gpu; // flag to indicate if we are on GPU

  size_t num, nrows; // numer of RHSs and rows in matrix

  // data needed in batched LU solves on host
  long *ipiv_ho; // host-side pivot vector

  // data needed in batched LU solves on device
  int *ipiv_cu; // device-side pivot vector (1-based, num * nrows)
  int *infos_cu; // device-side info flags (num)
  int *infos_ho; // host-side info flags (num), used by the cuBLAS path only
  int *nfail_cu; // device-side count of failed systems, used by the single-warp path only

#ifdef GKYL_HAVE_CUDA
  // Device solve chosen at construction: the single-warp LU for nrows <= MAT_WARP_LU_MAX_N, else
  // cuBLAS batched getrf/getrs.
  bool (*linsolve_cu)(gkyl_nmat_mem *mem, struct gkyl_nmat *A, struct gkyl_nmat *x);
  cublasHandle_t cuh; // cuBLAS handle; null on the single-warp path
#endif
};

#ifdef GKYL_HAVE_CUDA
/**
 * Solve the batched systems A x = b on the GPU, one warp per system, for A->nr <= MAT_WARP_LU_MAX_N
 * (see gkyl_nmat_linsolve_lu_pa for the contract). Each A is replaced by its LU factors, the pivots
 * (1-based) and info of every system are stored in mem, and x holds the solutions of the systems
 * with info == 0; those with an exactly zero pivot (info > 0, the only failure, as with cuBLAS
 * getrf) keep their right-hand sides, and those with a NaN or an infinity (info 0) get NaN in every
 * right-hand side. Waits for the device to read back the number of failed systems.
 *
 * @param mem Memory from gkyl_nmat_linsolve_lu_cu_dev_new
 * @param A Matrices on the device
 * @param x Right-hand sides on the device, replaced by the solutions
 * @return True if every system has info == 0
 */
bool mat_cu_nmat_linsolve_lu_warp(gkyl_nmat_mem *mem, struct gkyl_nmat *A, struct gkyl_nmat *x);
#endif

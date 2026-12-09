/* -*- c++ -*- */

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_cu_capture_check_priv.h>
#include <gkyl_range.h>
#include <gkyl_vlasov_lte_correct.h>
#include <gkyl_vlasov_lte_correct_priv.h>
}

static constexpr unsigned long long VLASOV_LTE_NAN_BITS = 0x7ff8000000000000ULL;

__device__ __forceinline__ static unsigned long long
vlasov_lte_err_to_ull(double v)
{
  const unsigned long long bits = (unsigned long long)__double_as_longlong(v);
  if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL &&
      (bits & 0x000fffffffffffffULL) != 0ULL) {
    return VLASOV_LTE_NAN_BITS;
  }
  if (bits >> 63) {
    return 0ULL;
  }
  return bits;
}

// One thread per configuration-space cell: the per-cell error of every moment, with the
// cell dropped from the correction according to drop_mode.
__global__ static void
gkyl_vlasov_lte_correct_cell_errors_cu_ker(
  struct gkyl_range conf_range, int num_comp, int nc, double tol, int drop_mode,
  const struct gkyl_array *moms_target, const struct gkyl_array *moms_iter,
  const struct gkyl_array *abs_diff_init, struct gkyl_array *corr_mask,
  struct gkyl_array *abs_diff_moms
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);

    vlasov_lte_correct_cell_errors(
      num_comp, nc, tol, drop_mode, (const double *)gkyl_array_cfetch(moms_target, loc),
      (const double *)gkyl_array_cfetch(moms_iter, loc),
      (const double *)gkyl_array_cfetch(abs_diff_init, loc),
      (double *)gkyl_array_fetch(corr_mask, loc), (double *)gkyl_array_fetch(abs_diff_moms, loc)
    );
  }
}

// Fused conf-space Picard update per iteration: computes per-cell errors + positivity drops,
// optionally saves abs_diff_init on iter 0, updates d_moms += mask * (target - iter), writes
// next moms_iter = target + d_moms, and reduces max error per component into error_cu (ordered ULL).
__global__ static void
gkyl_vlasov_lte_correct_iter_step_cu_ker(
  struct gkyl_range conf_range, int num_comp, int nc, double tol, bool save_init,
  const struct gkyl_array *moms_target, struct gkyl_array *moms_iter, struct gkyl_array *d_moms,
  struct gkyl_array *abs_diff_init, struct gkyl_array *corr_mask, struct gkyl_array *abs_diff_moms,
  unsigned long long *error_bits_cu
)
{
  int idx[GKYL_MAX_DIM];
  unsigned long long local_max[GKYL_MAX_VDIM + 2];
  for (int c = 0; c < num_comp; ++c) {
    local_max[c] = 0ULL;
  }

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);

    const double *mt = (const double *)gkyl_array_cfetch(moms_target, loc);
    double *mi = (double *)gkyl_array_fetch(moms_iter, loc);
    double *dm = (double *)gkyl_array_fetch(d_moms, loc);
    double *ad_init = (double *)gkyl_array_fetch(abs_diff_init, loc);
    double *mask = (double *)gkyl_array_fetch(corr_mask, loc);
    double *ad = (double *)gkyl_array_fetch(abs_diff_moms, loc);

    vlasov_lte_correct_cell_errors(
      num_comp, nc, tol, VLASOV_LTE_CORRECT_DROP_NONPOSITIVE, mt, mi, ad_init, mask, ad
    );
    if (save_init) {
      for (int c = 0; c < num_comp; ++c) {
        ad_init[c] = ad[c];
      }
    }
    for (int c = 0; c < num_comp; ++c) {
      unsigned long long b = vlasov_lte_err_to_ull(ad[c]);
      if (b > local_max[c]) {
        local_max[c] = b;
      }
    }

    const double m = mask[0];
    const int ntot = num_comp * nc;
    for (int k = 0; k < ntot; ++k) {
      double dd = mt[k] - mi[k];
      dm[k] += m * dd;
      mi[k] = mt[k] + dm[k];
    }
  }

  for (int c = 0; c < num_comp; ++c) {
    if (local_max[c] != 0ULL) {
      atomicMax(&error_bits_cu[c], local_max[c]);
    }
  }
}

void
gkyl_vlasov_lte_correct_cell_errors_cu(
  const struct gkyl_range *conf_range, int num_comp, int nc, double tol, int drop_mode,
  const struct gkyl_array *moms_target, const struct gkyl_array *moms_iter,
  const struct gkyl_array *abs_diff_init, struct gkyl_array *corr_mask,
  struct gkyl_array *abs_diff_moms
)
{
  if (!conf_range || conf_range->volume <= 0 || num_comp <= 0) {
    return;
  }
  const int nthreads = 256;
  const long nb = (conf_range->volume + nthreads - 1) / nthreads;
  const unsigned int nblocks = (unsigned int)(nb > 65535L ? 65535L : nb);
  gkyl_vlasov_lte_correct_cell_errors_cu_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    *conf_range, num_comp, nc, tol, drop_mode, moms_target->on_dev, moms_iter->on_dev,
    abs_diff_init->on_dev, corr_mask->on_dev, abs_diff_moms->on_dev
  );
}

void
gkyl_vlasov_lte_correct_iter_step_cu(
  const struct gkyl_range *conf_range, int num_comp, int nc, double tol, bool save_init,
  const struct gkyl_array *moms_target, struct gkyl_array *moms_iter, struct gkyl_array *d_moms,
  struct gkyl_array *abs_diff_init, struct gkyl_array *corr_mask, struct gkyl_array *abs_diff_moms,
  double *error_cu
)
{
  if (!conf_range || conf_range->volume <= 0 || num_comp <= 0) {
    if (error_cu && num_comp > 0) {
      gkyl_cu_check_capture(
        cudaMemsetAsync(error_cu, 0, (size_t)num_comp * sizeof(double), gkyl_cu_active_stream())
      );
    }
    return;
  }
  gkyl_cu_check_capture(
    cudaMemsetAsync(error_cu, 0, (size_t)num_comp * sizeof(double), gkyl_cu_active_stream())
  );
  const int nthreads = 256;
  const long nb = (conf_range->volume + nthreads - 1) / nthreads;
  const unsigned int nblocks = (unsigned int)(nb > 65535L ? 65535L : nb);
  gkyl_vlasov_lte_correct_iter_step_cu_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    *conf_range, num_comp, nc, tol, save_init, moms_target->on_dev, moms_iter->on_dev,
    d_moms->on_dev, abs_diff_init->on_dev, corr_mask->on_dev, abs_diff_moms->on_dev,
    (unsigned long long *)error_cu
  );
}

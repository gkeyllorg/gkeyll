/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_dg_lowpass_filter.h>
#include <gkyl_dg_lowpass_filter_priv.h>
#include <gkyl_util.h>
}

__global__ static void
gkyl_dg_lowpass_filter_advance_cu_ker(
  int dir, int M, int num_basis, bool reflect_lo, bool reflect_up,
  const double *GKYL_RESTRICT weights, const double *GKYL_RESTRICT sign_plain,
  const double *GKYL_RESTRICT sign_mirror, struct gkyl_range range,
  const struct gkyl_array *GKYL_RESTRICT fdo, struct gkyl_array *GKYL_RESTRICT ftar
)
{
  const int lo_dir = range.lower[dir];
  const int up_dir = range.upper[dir];
  const long stride_dir = range.ac[dir + 1];
  const unsigned long total = (unsigned long)range.volume * (unsigned long)num_basis;

  for (unsigned long tid = threadIdx.x + (unsigned long)blockIdx.x * blockDim.x; tid < total;
       tid += (unsigned long)blockDim.x * gridDim.x) {
    unsigned long cell = tid / (unsigned long)num_basis;
    int c = (int)(tid - cell * (unsigned long)num_basis);

    long n = (long)cell;
    long linidx_tar = range.ac[0];
    int tar_dir_idx = 0;
    for (int d = 0; d < range.ndim; ++d) {
      long iac = range.iac[d + 1];
      long quot = n / iac;
      n -= quot * iac;
      int idx_d = (int)quot + range.lower[d];
      linidx_tar += (long)idx_d * range.ac[d + 1];
      if (d == dir) {
        tar_dir_idx = idx_d;
      }
    }

    double s_plain = sign_plain[c];
    double s_mirror = sign_mirror[c];
    double acc = 0.0;
    double wsum = 0.0;

    for (int k = -M; k <= M; ++k) {
      bool mirrored = false;
      int idx_k = tar_dir_idx + k;
      int do_dir_idx;
      if (idx_k < lo_dir) {
        if (!reflect_lo) {
          continue; // Interior edge: drop donor, renormalize.
        }
        do_dir_idx = dg_lpf_mirror_idx(idx_k, lo_dir, up_dir, &mirrored);
      } else if (idx_k > up_dir) {
        if (!reflect_up) {
          continue; // Interior edge: drop donor, renormalize.
        }
        do_dir_idx = dg_lpf_mirror_idx(idx_k, lo_dir, up_dir, &mirrored);
      } else {
        do_dir_idx = idx_k;
      }

      long linidx_do = linidx_tar + (long)(do_dir_idx - tar_dir_idx) * stride_dir;
      const double *fdo_c = (const double *)gkyl_array_cfetch(fdo, linidx_do);

      double w = weights[k + M];
      wsum += w;
      acc += w * (mirrored ? s_mirror : s_plain) * fdo_c[c];
    }

    double *ftar_c = (double *)gkyl_array_fetch(ftar, linidx_tar);
    ftar_c[c] = acc / wsum;
  }
}

void
gkyl_dg_lowpass_filter_advance_cu(
  gkyl_dg_lowpass_filter *up, struct gkyl_array *GKYL_RESTRICT fdo,
  struct gkyl_array *GKYL_RESTRICT ftar
)
{
  unsigned long total = (unsigned long)up->range.volume * (unsigned long)up->num_basis;
  if (total == 0) {
    return;
  }
  int nthreads = GKYL_DEFAULT_NUM_THREADS;
  unsigned long nb = (total + (unsigned long)nthreads - 1UL) / (unsigned long)nthreads;
  int nblocks = (nb > 65535UL) ? 65535 : (int)nb;

  gkyl_dg_lowpass_filter_advance_cu_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->dir, up->half_width, up->num_basis, up->reflect_lo, up->reflect_up, up->weights_cu,
    up->sign_plain_cu, up->sign_mirror_cu, up->range, fdo->on_dev, ftar->on_dev
  );
}

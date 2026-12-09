/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) target-gather p=1 DG interpolation kernels for
// 1x/2x/3x serendipity and 1x1v/1x2v/2x2v/3x2v gyrokinetic hybrid bases (all directions).
// Each thread owns one independent 2x2 (linear dir) or 3x3 (quadratic vpar dir) mode group
// in one target cell, accumulating from all overlapping donor cells into registers and writing
// once: zero atomic operations, zero race conditions on coarsening/non-integer ratios, zero
// pre-clear pass, and STACK: 0 B.

#include <stdint.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

// Constant-memory lookup tables mapping each mode group to its modal basis indices.
// Total size < 500 bytes across all 16 linear and 4 quadratic p=1 configurations.
__constant__ static const uint8_t c_lin_pairs[] = {
  // [0] 1x ser x (1 pair, 2 entries)
  0, 1,
  // [2] 2x ser x (2 pairs, 4 entries)
  0, 1, 2, 3,
  // [6] 2x ser y (2 pairs, 4 entries)
  0, 2, 1, 3,
  // [10] 3x ser x (4 pairs, 8 entries)
  0, 1, 2, 4, 3, 5, 6, 7,
  // [18] 3x ser y (4 pairs, 8 entries)
  0, 2, 1, 4, 3, 6, 5, 7,
  // [26] 3x ser z (4 pairs, 8 entries)
  0, 3, 1, 5, 2, 6, 4, 7,
  // [34] 1x1v gkhyb x (3 pairs, 6 entries)
  0, 1, 2, 3, 4, 5,
  // [40] 1x2v gkhyb x (6 pairs, 12 entries)
  0, 1, 2, 4, 3, 5, 6, 7, 8, 9, 10, 11,
  // [52] 1x2v gkhyb mu (6 pairs, 12 entries)
  0, 3, 1, 5, 2, 6, 4, 7, 8, 10, 9, 11,
  // [64] 2x2v gkhyb x (12 pairs, 24 entries)
  0, 1, 2, 5, 3, 6, 4, 8, 7, 11, 9, 12, 10, 13, 14, 15, 16, 17, 18, 20, 19, 21, 22, 23,
  // [88] 2x2v gkhyb z (12 pairs, 24 entries)
  0, 2, 1, 5, 3, 7, 4, 9, 6, 11, 8, 12, 10, 14, 13, 15, 16, 18, 17, 20, 19, 22, 21, 23,
  // [112] 2x2v gkhyb mu (12 pairs, 24 entries)
  0, 4, 1, 8, 2, 9, 3, 10, 5, 12, 6, 13, 7, 14, 11, 15, 16, 19, 17, 21, 18, 22, 20, 23,
  // [136] 3x2v gkhyb x (24 pairs, 48 entries)
  0, 1, 2, 6, 3, 7, 4, 9, 5, 12, 8, 16, 10, 17, 11, 18, 13, 20, 14, 21, 15, 23, 19, 26, 22, 27, 24,
  28, 25, 29, 30, 31, 32, 33, 34, 37, 35, 38, 36, 40, 39, 43, 41, 44, 42, 45, 46, 47,
  // [184] 3x2v gkhyb y (24 pairs, 48 entries)
  0, 2, 1, 6, 3, 8, 4, 10, 5, 13, 7, 16, 9, 17, 11, 19, 12, 20, 14, 22, 15, 24, 18, 26, 21, 27, 23,
  28, 25, 30, 29, 31, 32, 34, 33, 37, 35, 39, 36, 41, 38, 43, 40, 44, 42, 46, 45, 47,
  // [232] 3x2v gkhyb z (24 pairs, 48 entries)
  0, 3, 1, 7, 2, 8, 4, 11, 5, 14, 6, 16, 9, 18, 10, 19, 12, 21, 13, 22, 15, 25, 17, 26, 20, 27, 23,
  29, 24, 30, 28, 31, 32, 35, 33, 38, 34, 39, 36, 42, 37, 43, 40, 45, 41, 46, 44, 47,
  // [280] 3x2v gkhyb mu (24 pairs, 48 entries)
  0, 5, 1, 12, 2, 13, 3, 14, 4, 15, 6, 20, 7, 21, 8, 22, 9, 23, 10, 24, 11, 25, 16, 27, 17, 28, 18,
  29, 19, 30, 26, 31, 32, 36, 33, 40, 34, 41, 35, 42, 37, 44, 38, 45, 39, 46, 43, 47
};

__constant__ static const uint8_t c_quad_triples[] = {
  // [0] 1x1v gkhyb vpar (2 triples, 6 entries)
  0, 2, 4, 1, 3, 5,
  // [6] 1x2v gkhyb vpar (4 triples, 12 entries)
  0, 2, 8, 1, 4, 9, 3, 6, 10, 5, 7, 11,
  // [18] 2x2v gkhyb vpar (8 triples, 24 entries)
  0, 3, 16, 1, 6, 17, 2, 7, 18, 4, 10, 19, 5, 11, 20, 8, 13, 21, 9, 14, 22, 12, 15, 23,
  // [42] 3x2v gkhyb vpar (16 triples, 48 entries)
  0, 4, 32, 1, 9, 33, 2, 10, 34, 3, 11, 35, 5, 15, 36, 6, 17, 37, 7, 18, 38, 8, 19, 39, 12, 23, 40,
  13, 24, 41, 14, 25, 42, 16, 26, 43, 20, 28, 44, 21, 29, 45, 22, 30, 46, 27, 31, 47
};

__device__ static __forceinline__ void
dg_interp_p1_decode_cell(
  unsigned long cell, int dir, const struct gkyl_range &range_do,
  const struct gkyl_range &range_tar, int &i_tar_out, long &linidx_tar_out, long &linidx_do_base_out
)
{
  long n = (long)cell;
  long linidx_tar = range_tar.ac[0];
  long linidx_do_base = range_do.ac[0];
  int i_tar = 0;

  for (int d = 0; d < range_tar.ndim; ++d) {
    long iac = range_tar.iac[d + 1];
    long quot = n / iac;
    n -= quot * iac;
    int idx_d = (int)quot + range_tar.lower[d];
    linidx_tar += (long)idx_d * range_tar.ac[d + 1];
    if (d == dir) {
      i_tar = idx_d;
    } else {
      linidx_do_base += (long)idx_d * range_do.ac[d + 1];
    }
  }

  i_tar_out = i_tar;
  linidx_tar_out = linidx_tar;
  linidx_do_base_out = linidx_do_base;
}

__device__ static __forceinline__ void
dg_interp_p1_donor_bounds(
  int i_tar, int n_do, int n_tar, int do_lo_bound, int do_up_bound, int &i_do_lo, int &i_do_up
)
{
  long num_lo = (long)(i_tar - 1) * (long)n_do;
  long q_lo = num_lo >= 0 ? (num_lo / (long)n_tar) : -((-num_lo + (long)n_tar - 1L) / (long)n_tar);
  long num_up = (long)i_tar * (long)n_do;
  long q_up = num_up >= 0 ? ((num_up + (long)n_tar - 1L) / (long)n_tar) :
                            -((-num_up) / (long)n_tar);

  int lo = (int)(1L + q_lo);
  int up = (int)q_up;
  if (lo < do_lo_bound) {
    lo = do_lo_bound;
  }
  if (up > do_up_bound) {
    up = do_up_bound;
  }
  i_do_lo = lo;
  i_do_up = up;
}

__global__ static void
dg_interp_p1_linear_cu_ker(
  int dir, int table_offset, int ngroups, double lo_dir, double dx_do, double dx_tar, int n_do,
  int n_tar, struct gkyl_range range_do, struct gkyl_range range_tar,
  const struct gkyl_array *GKYL_RESTRICT fdo, struct gkyl_array *GKYL_RESTRICT ftar
)
{
  const double SQRT3 = 1.7320508075688772935274463415059;
  const double inv_dx_do = 1.0 / dx_do;
  const double inv_dx_tar = 1.0 / dx_tar;
  const double dx_r = dx_tar * inv_dx_do;
  const long stride_do = range_do.ac[dir + 1];
  const int do_lo_bound = range_do.lower[dir];
  const int do_up_bound = range_do.upper[dir];
  const unsigned long total = (unsigned long)range_tar.volume * (unsigned long)ngroups;

  for (unsigned long tid = threadIdx.x + (unsigned long)blockIdx.x * blockDim.x; tid < total;
       tid += (unsigned long)blockDim.x * gridDim.x) {
    unsigned long cell = tid / (unsigned long)ngroups;
    int g = (int)(tid - cell * (unsigned long)ngroups);

    int i_tar;
    long linidx_tar, linidx_do_base;
    dg_interp_p1_decode_cell(cell, dir, range_do, range_tar, i_tar, linidx_tar, linidx_do_base);

    int a = c_lin_pairs[table_offset + 2 * g];
    int b = c_lin_pairs[table_offset + 2 * g + 1];

    int i_do_lo, i_do_up;
    dg_interp_p1_donor_bounds(i_tar, n_do, n_tar, do_lo_bound, do_up_bound, i_do_lo, i_do_up);

    double w_tar = lo_dir + ((double)i_tar - 0.5) * dx_tar;
    double tar_lo = w_tar - 0.5 * dx_tar;
    double tar_up = w_tar + 0.5 * dx_tar;

    double acc0 = 0.0;
    double acc1 = 0.0;

    for (int i_do = i_do_lo; i_do <= i_do_up; ++i_do) {
      double w_do = lo_dir + ((double)i_do - 0.5) * dx_do;
      double x_lo = fmax(w_do - 0.5 * dx_do, tar_lo);
      double x_up = fmin(w_do + 0.5 * dx_do, tar_up);
      double e_lo = 2.0 * (x_lo - w_tar) * inv_dx_tar;
      double e_up = 2.0 * (x_up - w_tar) * inv_dx_tar;
      if (e_up <= e_lo) {
        continue;
      }

      double de1 = e_up - e_lo;
      double de2 = e_up * e_up - e_lo * e_lo;
      double de3 = e_up * e_up * e_up - e_lo * e_lo * e_lo;
      double dw_r = (w_tar - w_do) * inv_dx_do;

      double c00 = 0.5 * de1;
      double c01 = (0.25 * SQRT3) * dx_r * de2 + SQRT3 * dw_r * de1;
      double c10 = (0.25 * SQRT3) * de2;
      double c11 = 0.5 * dx_r * de3 + 1.5 * dw_r * de2;

      long linidx_do = linidx_do_base + (long)i_do * stride_do;
      const double *fdo_c = (const double *)gkyl_array_cfetch(fdo, linidx_do);
      double fa = fdo_c[a];
      double fb = fdo_c[b];

      acc0 += c00 * fa + c01 * fb;
      acc1 += c10 * fa + c11 * fb;
    }

    double *ftar_c = (double *)gkyl_array_fetch(ftar, linidx_tar);
    ftar_c[a] = acc0;
    ftar_c[b] = acc1;
  }
}

__global__ static void
dg_interp_p1_quad_cu_ker(
  int dir, int table_offset, int ngroups, double lo_dir, double dx_do, double dx_tar, int n_do,
  int n_tar, struct gkyl_range range_do, struct gkyl_range range_tar,
  const struct gkyl_array *GKYL_RESTRICT fdo, struct gkyl_array *GKYL_RESTRICT ftar
)
{
  const double SQRT3 = 1.7320508075688772935274463415059;
  const double SQRT5 = 2.2360679774997896964091736687313;
  const double SQRT15 = 3.8729833462074168851792653997824;
  const double inv_dx_do = 1.0 / dx_do;
  const double inv_dx_tar = 1.0 / dx_tar;
  const double dx_r = dx_tar * inv_dx_do;
  const double dx_r2 = dx_r * dx_r;
  const long stride_do = range_do.ac[dir + 1];
  const int do_lo_bound = range_do.lower[dir];
  const int do_up_bound = range_do.upper[dir];
  const unsigned long total = (unsigned long)range_tar.volume * (unsigned long)ngroups;

  for (unsigned long tid = threadIdx.x + (unsigned long)blockIdx.x * blockDim.x; tid < total;
       tid += (unsigned long)blockDim.x * gridDim.x) {
    unsigned long cell = tid / (unsigned long)ngroups;
    int g = (int)(tid - cell * (unsigned long)ngroups);

    int i_tar;
    long linidx_tar, linidx_do_base;
    dg_interp_p1_decode_cell(cell, dir, range_do, range_tar, i_tar, linidx_tar, linidx_do_base);

    int a = c_quad_triples[table_offset + 3 * g];
    int b = c_quad_triples[table_offset + 3 * g + 1];
    int c = c_quad_triples[table_offset + 3 * g + 2];

    int i_do_lo, i_do_up;
    dg_interp_p1_donor_bounds(i_tar, n_do, n_tar, do_lo_bound, do_up_bound, i_do_lo, i_do_up);

    double w_tar = lo_dir + ((double)i_tar - 0.5) * dx_tar;
    double tar_lo = w_tar - 0.5 * dx_tar;
    double tar_up = w_tar + 0.5 * dx_tar;

    double acc0 = 0.0;
    double acc1 = 0.0;
    double acc2 = 0.0;

    for (int i_do = i_do_lo; i_do <= i_do_up; ++i_do) {
      double w_do = lo_dir + ((double)i_do - 0.5) * dx_do;
      double x_lo = fmax(w_do - 0.5 * dx_do, tar_lo);
      double x_up = fmin(w_do + 0.5 * dx_do, tar_up);
      double e_lo = 2.0 * (x_lo - w_tar) * inv_dx_tar;
      double e_up = 2.0 * (x_up - w_tar) * inv_dx_tar;
      if (e_up <= e_lo) {
        continue;
      }

      double e_lo2 = e_lo * e_lo, e_up2 = e_up * e_up;
      double e_lo3 = e_lo2 * e_lo, e_up3 = e_up2 * e_up;
      double e_lo4 = e_lo2 * e_lo2, e_up4 = e_up2 * e_up2;
      double e_lo5 = e_lo4 * e_lo, e_up5 = e_up4 * e_up;

      double de1 = e_up - e_lo;
      double de2 = e_up2 - e_lo2;
      double de3 = e_up3 - e_lo3;
      double de4 = e_up4 - e_lo4;
      double de5 = e_up5 - e_lo5;
      double de3m1 = de3 - de1;

      double dw_r = (w_tar - w_do) * inv_dx_do;
      double dw_r2 = dw_r * dw_r;
      double dx_dw = dx_r * dw_r;

      double c00 = 0.5 * de1;
      double c01 = (0.25 * SQRT3) * dx_r * de2 + SQRT3 * dw_r * de1;
      double c02 = (0.25 * SQRT5) * dx_r2 * de3 + (1.5 * SQRT5) * dx_dw * de2 +
                   (3.0 * SQRT5 * dw_r2 - 0.25 * SQRT5) * de1;

      double c10 = (0.25 * SQRT3) * de2;
      double c11 = 0.5 * dx_r * de3 + 1.5 * dw_r * de2;
      double c12 = (0.1875 * SQRT15) * dx_r2 * de4 + SQRT15 * dx_dw * de3 +
                   (1.5 * SQRT15 * dw_r2 - 0.125 * SQRT15) * de2;

      double c20 = (0.25 * SQRT5) * de3m1;
      double c21 =
        (0.1875 * SQRT15 * de4 - 0.125 * SQRT15 * de2) * dx_r + (0.5 * SQRT15 * de3m1) * dw_r;
      double c22 = (1.125 * de5 - 0.625 * de3) * dx_r2 + (5.625 * de4 - 3.75 * de2) * dx_dw +
                   (7.5 * dw_r2 - 0.625) * de3m1;

      long linidx_do = linidx_do_base + (long)i_do * stride_do;
      const double *fdo_c = (const double *)gkyl_array_cfetch(fdo, linidx_do);
      double fa = fdo_c[a];
      double fb = fdo_c[b];
      double fc = fdo_c[c];

      acc0 += c00 * fa + c01 * fb + c02 * fc;
      acc1 += c10 * fa + c11 * fb + c12 * fc;
      acc2 += c20 * fa + c21 * fb + c22 * fc;
    }

    double *ftar_c = (double *)gkyl_array_fetch(ftar, linidx_tar);
    ftar_c[a] = acc0;
    ftar_c[b] = acc1;
    ftar_c[c] = acc2;
  }
}

extern "C" void
gkyl_dg_interpolate_advance_1x_p1_cu(
  int cdim, int ndim, int dir, double lo_dir, double dx_do, double dx_tar, int n_do, int n_tar,
  const struct gkyl_range *range_do, const struct gkyl_range *range_tar,
  const struct gkyl_array *GKYL_RESTRICT fdo, struct gkyl_array *GKYL_RESTRICT ftar
)
{
  int vdim = ndim - cdim;
  bool is_quad = false;
  int table_offset = 0;
  int ngroups = 0;

  if (vdim == 0) {
    if (ndim == 1) {
      table_offset = 0;
      ngroups = 1;
    } else if (ndim == 2) {
      table_offset = (dir == 0) ? 2 : 6;
      ngroups = 2;
    } else {
      table_offset = (dir == 0) ? 10 : (dir == 1 ? 18 : 26);
      ngroups = 4;
    }
  } else {
    if (dir == cdim) {
      // Quadratic vpar direction in gkhybrid p1.
      is_quad = true;
      if (ndim == 2) {
        table_offset = 0;
        ngroups = 2;
      } else if (ndim == 3) {
        table_offset = 6;
        ngroups = 4;
      } else if (ndim == 4) {
        table_offset = 18;
        ngroups = 8;
      } else {
        table_offset = 42;
        ngroups = 16;
      }
    } else if (ndim == 2) {
      table_offset = 34;
      ngroups = 3;
    } else if (ndim == 3) {
      table_offset = (dir == 0) ? 40 : 52;
      ngroups = 6;
    } else if (ndim == 4) {
      table_offset = (dir == 0) ? 64 : (dir == 1 ? 88 : 112);
      ngroups = 12;
    } else {
      table_offset = (dir == 0) ? 136 : (dir == 1 ? 184 : (dir == 2 ? 232 : 280));
      ngroups = 24;
    }
  }

  unsigned long total = (unsigned long)range_tar->volume * (unsigned long)ngroups;
  if (total == 0) {
    return;
  }
  int nthreads = GKYL_DEFAULT_NUM_THREADS;
  unsigned long nb = (total + (unsigned long)nthreads - 1UL) / (unsigned long)nthreads;
  int nblocks = (nb > 65535UL) ? 65535 : (int)nb;

  if (is_quad) {
    dg_interp_p1_quad_cu_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      dir, table_offset, ngroups, lo_dir, dx_do, dx_tar, n_do, n_tar, *range_do, *range_tar,
      fdo->on_dev, ftar->on_dev
    );
  } else {
    dg_interp_p1_linear_cu_ker<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      dir, table_offset, ngroups, lo_dir, dx_do, dx_tar, n_do, n_tar, *range_do, *range_tar,
      fdo->on_dev, ftar->on_dev
    );
  }
}

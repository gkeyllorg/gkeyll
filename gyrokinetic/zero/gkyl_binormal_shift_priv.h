#pragma once

// Private header for the binormal_shift updater, not for direct use in user code.

#include <gkyl_array.h>
#include <gkyl_binormal_shift.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

// Primary struct in this updater.
//
// The shift is linear, acts independently on each (shear_dir, par_dir) column of
// cells and commutes with periodic translations in shift_dir. In each column it
// is therefore a block-circulant map in shift_dir,
//   fout(j) = sum_o mat[o] fin(j + o mod Ny),
// with num_basis x num_basis blocks mat[o]. The blocks are composed at creation
// (twist-shift at Gauss nodes in par_dir plus the par_dir projection) and stored
// for the donor offsets o that contribute.
struct gkyl_binormal_shift {
  int num_basis; // Number of basis functions.
  int shift_dir, shear_dir, par_dir; // Directions of the shift, shear and variation along B.
  int num_shift_cells; // Number of cells in shift_dir (Ny).
  int num_shear_cells; // Number of local cells in shear_dir.
  int num_off; // Number of donor offsets stored per column (max over columns).
  struct gkyl_range local; // Range to shift.
  bool use_gpu; // Whether to apply the shift on the GPU.

  // Per column c = (shear_dir index) + num_shear_cells*(par_dir index), both
  // relative to the local lower bounds, and per offset slot s < num_off:
  //   off[c*num_off + s]: donor offset o in [0, Ny) along shift_dir.
  //   mat[(c*num_off + s)*nb*nb ...]: block mat[o] (row-major), zero for padding.
  int *off;
  double *mat;
};

/**
 * Shift one num_basis block of one cell: fout(idx) = sum_s mat[s] fin(idx shifted by off[s]).
 *
 * @param up Binormal shift updater (off and mat in the memory this runs in).
 * @param fin Input field.
 * @param fout Output field.
 * @param idx Index of the target cell, in the local range.
 * @param blk Block of num_basis components to shift.
 */
GKYL_CU_DH static inline void
binormal_shift_cell(
  const struct gkyl_binormal_shift *up, const struct gkyl_array *fin, struct gkyl_array *fout,
  const int *idx, int blk
)
{
  const int nb = up->num_basis, ny = up->num_shift_cells, sd = up->shift_dir;
  const int ylo = up->local.lower[sd];
  long col = (idx[up->shear_dir] - up->local.lower[up->shear_dir]) +
             (long)up->num_shear_cells * (idx[up->par_dir] - up->local.lower[up->par_dir]);

  double *out_c = (double *)gkyl_array_fetch(fout, gkyl_range_idx(&up->local, idx)) + blk * nb;
  for (int l = 0; l < nb; ++l) {
    out_c[l] = 0.0;
  }

  int idx_do[3] = {idx[0], idx[1], idx[2]}; // The updater is 3D only.
  for (int s = 0; s < up->num_off; ++s) {
    long cs = col * up->num_off + s;
    const double *mat = &up->mat[cs * nb * nb];
    idx_do[sd] = ylo + (idx[sd] - ylo + up->off[cs]) % ny;
    const double *in_c =
      (const double *)gkyl_array_cfetch(fin, gkyl_range_idx(&up->local, idx_do)) + blk * nb;
    for (int l = 0; l < nb; ++l) {
      double sum = 0.0;
      for (int m = 0; m < nb; ++m) {
        sum += mat[l * nb + m] * in_c[m];
      }
      out_c[l] += sum;
    }
  }
}

#ifdef GKYL_HAVE_CUDA
/**
 * Apply the binormal shift on the GPU.
 *
 * @param up Binormal shift updater.
 * @param fin Input field (device array).
 * @param fout Output field (device array).
 */
void binormal_shift_advance_cu(
  const struct gkyl_binormal_shift *up, const struct gkyl_array *fin, struct gkyl_array *fout
);
#endif

#include "math.h"

#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_calc_em_vars.h>
#include <gkyl_dg_calc_em_vars_priv.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_util.h>
#include <stdint.h>

// allocate array (filled with zeros)
static struct gkyl_array *
mkarr(long nc, long size)
{
  struct gkyl_array *a = gkyl_array_new(GKYL_DOUBLE, nc, size);
  return a;
}

// Frames of the cell centers in flat space over the range (gkyl_dg_calc_em_vars_flat_center_frame).
static struct gkyl_array *
flat_center_frame_new(const struct gkyl_rect_grid *grid, struct gkyl_range *range)
{
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(grid, range, NULL, NULL, false);
  struct gkyl_array *frames =
    gkyl_array_new(GKYL_USER, grid->ndim * sizeof(struct gkyl_gr_face_frame), range->volume);
  gkyl_dg_calc_em_vars_flat_center_frame(geom, range, grid->ndim, frames);
  gkyl_wave_geom_release(geom);
  return frames;
}

// Slope limiter of the field (c = 1). A slope along the sweep direction of the field component
// along it (E_n or B_n) that the neighbours do not support is removed: the two waves that carry it
// (E_n -+ c phi or B_n -+ psi/c) lose all of their slope and the fraction |removed| / (|slope| +
// sum |beta|) of each amplitude beta of the higher (mixed) coefficients, so the higher coefficients
// of that component and of its correction potential change and those of every other component do
// not. A slope above the support of the neighbours by a relative 1e-9 loses the excess, and no
// higher coefficient changes by more than twice the excess: the limiter is continuous in the data.
static void
test_dg_em_vars_limiter(int cdim, bool is_magnetic)
{
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {4, 4, 4}, ghost[] = {1, 1, 1}, idx_cell[] = {2, 2, 2};

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int num_basis = basis.num_basis, num_higher = num_basis - 1 - cdim;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_array *frames = flat_center_frame_new(&grid, &local_ext);
  struct gkyl_dg_calc_em_vars *calc_em_vars =
    gkyl_dg_calc_em_vars_inew(&(struct gkyl_dg_calc_em_vars_inp){
      .cbasis = &basis,
      .mem_range = &local_ext,
      .c = 1.0,
      .center_frame = frames,
    });

  double uniform[8] = {0.3, 0.2, 0.1, 0.5, 0.4, 0.6, 0.05, 0.07};
  double avg_coeff = sqrt((double)(1 << cdim));
  double slope = 0.5, higher = 0.1;

  for (int dir = 0; dir < cdim; ++dir) {
    int comp_normal = (is_magnetic ? 3 : 0) + dir, comp_potential = is_magnetic ? 7 : 6;
    for (int is_ramp = 0; is_ramp < 2; ++is_ramp) {
      // Uniform averages, or a ramp of the normal component along dir (the differences of
      // neighbouring averages over sqrt(3), the limiter's estimate of a slope, are support).
      double ramp = 0.03, support = ramp * avg_coeff / sqrt(3.0);
      struct gkyl_array *em = mkarr(8 * num_basis, local_ext.volume);
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &local_ext);
      while (gkyl_range_iter_next(&iter)) {
        double *em_d = gkyl_array_fetch(em, gkyl_range_idx(&local_ext, iter.idx));
        for (int c = 0; c < 8; ++c) {
          em_d[c * num_basis] = uniform[c] * avg_coeff;
        }
        em_d[comp_normal * num_basis] += is_ramp ? ramp * avg_coeff * iter.idx[dir] : 0.0;
      }

      // In one cell: a slope along dir of the field component along dir (unsupported, or above
      // its support by a relative 1e-9), and the same higher coefficients in all eight components.
      double *em_d = gkyl_array_fetch(em, gkyl_range_idx(&local_ext, idx_cell));
      double slope_in = is_ramp ? support * (1.0 + 1.0e-9) : slope;
      em_d[comp_normal * num_basis + 1 + dir] = slope_in;
      for (int c = 0; c < 8; ++c) {
        for (int k = cdim + 1; k < num_basis; ++k) {
          em_d[c * num_basis + k] = higher;
        }
      }
      double avg_in = em_d[comp_normal * num_basis];

      gkyl_dg_calc_em_vars_limiter(calc_em_vars, &local, em);

      // The amplitudes of the higher coefficients on the two waves are 0 and higher (c = 1), and
      // the second wave loses the fraction removed / (slope_in/2 + num_higher*higher).
      double removed = is_ramp ? 0.5 * (slope_in - support) : 0.5 * slope_in;
      double kept = higher * (1.0 - removed / (0.5 * slope_in + num_higher * higher));
      double slope_out = is_ramp ? support : 0.0;
      TEST_CHECK(fabs(em_d[comp_normal * num_basis + 1 + dir] - slope_out) < 1.0e-15);
      TEST_MSG(
        "sweep %d: slope %.17g, expected %.17g", dir, em_d[comp_normal * num_basis + 1 + dir],
        slope_out
      );
      for (int c = 0; c < 8; ++c) {
        bool is_limited = c == comp_normal || c == comp_potential;
        for (int k = cdim + 1; k < num_basis; ++k) {
          if (is_limited) {
            TEST_CHECK(gkyl_compare(em_d[c * num_basis + k], kept, 1e-14));
          } else {
            TEST_CHECK(em_d[c * num_basis + k] == higher);
          }
          TEST_MSG(
            "sweep %d, component %d, coefficient %d: %.17g (kept %.17g)", dir, c, k,
            em_d[c * num_basis + k], kept
          );
          if (is_ramp) {
            TEST_CHECK(fabs(em_d[c * num_basis + k] - higher) <= 2.0 * (slope_in - support));
          }
        }
      }
      TEST_CHECK(em_d[comp_normal * num_basis] == avg_in);

      gkyl_array_release(em);
    }
  }

  gkyl_dg_calc_em_vars_release(calc_em_vars);
  gkyl_array_release(frames);
}

void
test_dg_em_vars_limiter_1x()
{
  test_dg_em_vars_limiter(1, false);
  test_dg_em_vars_limiter(1, true);
}

void
test_dg_em_vars_limiter_2x()
{
  test_dg_em_vars_limiter(2, false);
  test_dg_em_vars_limiter(2, true);
}

void
test_dg_em_vars_limiter_3x()
{
  test_dg_em_vars_limiter(3, false);
  test_dg_em_vars_limiter(3, true);
}

// Uniform random number in [0, 1) (linear congruential generator).
static double
rnd(uint64_t *s)
{
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (*s >> 11) * 0x1.0p-53;
}

// Coefficient positions under the exchange of x and y: f(y, x) has the coefficient f[k] at
// perm[k] (a generic point and its mirror image identify the basis functions).
static void
mirror_xy_perm(const struct gkyl_basis *basis, int *perm)
{
  double z[3] = {0.31, -0.67, 0.43}, zm[3] = {-0.67, 0.31, 0.43}, b[27], bm[27];
  basis->eval(z, b);
  basis->eval(zm, bm);
  for (int k = 0; k < basis->num_basis; ++k) {
    for (int j = 0; j < basis->num_basis; ++j) {
      if (fabs(bm[k] - b[j]) < 1.0e-12) {
        perm[k] = j;
      }
    }
  }
}

// Image of the field under the reflection that exchanges x and y, on a range of equal extents in
// x and y: the cell (i, j, k) takes the field of (j, i, k), with the coefficients at perm, E_x and
// E_y exchanged, B -> -(B_y, B_x, B_z) and psi -> -psi (axial), phi unchanged.
static void
mirror_xy_em(
  const struct gkyl_range *range, int nb, const int *perm, const struct gkyl_array *in,
  struct gkyl_array *out
)
{
  const int comp[8] = {1, 0, 2, 4, 3, 5, 6, 7};
  const double sign[8] = {1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    int idx_m[3] = {iter.idx[1], iter.idx[0], iter.idx[2]};
    const double *em_in = gkyl_array_cfetch(in, gkyl_range_idx(range, idx_m));
    double *em_out = gkyl_array_fetch(out, gkyl_range_idx(range, iter.idx));
    for (int m = 0; m < 8; ++m) {
      for (int k = 0; k < nb; ++k) {
        em_out[comp[m] * nb + perm[k]] = sign[m] * em_in[m * nb + k];
      }
    }
  }
}

// Random cells (averages up to 1 in every component, every other coefficient up to 0.5, so the
// limiter clips many slopes and mixed coefficients) and their images under the reflection that
// exchanges x and y give limited fields that are images of each other to round-off: the limiter
// does not depend on the order of the directions.
static void
test_dg_em_vars_limiter_diagonal(int cdim)
{
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {4, 4, 4}, ghost[] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis, perm[27];
  mirror_xy_perm(&basis, perm);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct gkyl_array *frames = flat_center_frame_new(&grid, &local_ext);
  struct gkyl_dg_calc_em_vars *calc_em_vars =
    gkyl_dg_calc_em_vars_inew(&(struct gkyl_dg_calc_em_vars_inp){
      .cbasis = &basis,
      .mem_range = &local_ext,
      .c = 1.0,
      .center_frame = frames,
    });

  struct gkyl_array *em = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *before = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *image = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *image_out = mkarr(8 * nb, local_ext.volume);
  uint64_t st = 10 + 3 * cdim;
  double avg_coeff = sqrt((double)(1 << cdim));
  for (long i = 0; i < local_ext.volume; ++i) {
    double *em_d = gkyl_array_fetch(em, i);
    for (int m = 0; m < 8; ++m) {
      em_d[m * nb] = avg_coeff * (2.0 * rnd(&st) - 1.0);
      for (int k = 1; k < nb; ++k) {
        em_d[m * nb + k] = 0.5 * avg_coeff * (2.0 * rnd(&st) - 1.0);
      }
    }
  }
  gkyl_array_copy(before, em);
  mirror_xy_em(&local_ext, nb, perm, em, image);

  gkyl_dg_calc_em_vars_limiter(calc_em_vars, &local, em);
  gkyl_dg_calc_em_vars_limiter(calc_em_vars, &local, image);
  mirror_xy_em(&local_ext, nb, perm, em, image_out);

  double max_diff = 0.0, max_change = 0.0, max_val = 0.0;
  int n_mixed = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *f = gkyl_array_cfetch(em, loc), *f0 = gkyl_array_cfetch(before, loc);
    const double *g = gkyl_array_cfetch(image, loc), *h = gkyl_array_cfetch(image_out, loc);
    for (int k = 0; k < 8 * nb; ++k) {
      max_diff = fmax(max_diff, fabs(g[k] - h[k]));
      max_change = fmax(max_change, fabs(f[k] - f0[k]));
      max_val = fmax(max_val, fabs(f0[k]));
    }
    // The coefficient after the slopes (xy) of E_x changed.
    n_mixed += f[cdim + 1] != f0[cdim + 1];
  }
  TEST_CHECK(max_change > 0.1 * avg_coeff);
  TEST_MSG("largest change by the limiter %g", max_change);
  TEST_CHECK(2 * n_mixed > local.volume);
  TEST_MSG("xy coefficient of E_x changed in %d of %ld cells", n_mixed, local.volume);
  TEST_CHECK(max_diff < 1.0e-14 * max_val);
  TEST_MSG("images differ by %g of the largest coefficient", max_diff / max_val);

  gkyl_array_release(em);
  gkyl_array_release(before);
  gkyl_array_release(image);
  gkyl_array_release(image_out);
  gkyl_dg_calc_em_vars_release(calc_em_vars);
  gkyl_array_release(frames);
}

void
test_dg_em_vars_limiter_diagonal_2x()
{
  test_dg_em_vars_limiter_diagonal(2);
}

void
test_dg_em_vars_limiter_diagonal_3x()
{
  test_dg_em_vars_limiter_diagonal(3);
}

// Limiter in the frames of the constant spatial metric diag(a^2, b^2, e^2) (lapse 1, no shift):
// the frame of each direction is the triple of the face divided by a, b, e along x, y, z, and its
// reciprocal triple multiplies by them, so the frame components of D and B are those of S D and S B
// in flat space, S = diag(a, b, e). For random cells the limited field is S^-1 of the flat limiter
// of the field with S D and S B (to round-off), and differs from the flat limiter of the field.
static void
test_dg_em_vars_limiter_gr_diagonal(int cdim)
{
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {4, 4, 4}, ghost[] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  const double scale[3] = {1.7, 0.6, 1.3};
  struct gkyl_gr_metric_point mp = {0};
  mp.lapse = 1.0;
  for (int i = 0; i < 3; ++i) {
    mp.metric[i][i] = scale[i] * scale[i];
  }
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(&grid, &local_ext, NULL, NULL, false);
  struct gkyl_array *flat = flat_center_frame_new(&grid, &local_ext);
  struct gkyl_array *curved =
    gkyl_array_new(GKYL_USER, cdim * sizeof(struct gkyl_gr_face_frame), local_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_wave_cell_geom *wg = gkyl_wave_geom_get(geom, iter.idx);
    struct gkyl_gr_face_frame *frame =
      gkyl_array_fetch(curved, gkyl_range_idx(&local_ext, iter.idx));
    for (int d = 0; d < cdim; ++d) {
      gkyl_gr_metric_point_face_frame(&mp, wg->norm[d], wg->tau1[d], wg->tau2[d], &frame[d]);
    }
  }
  gkyl_wave_geom_release(geom);
  struct gkyl_dg_calc_em_vars *calc_flat =
    gkyl_dg_calc_em_vars_inew(&(struct gkyl_dg_calc_em_vars_inp){
      .cbasis = &basis,
      .mem_range = &local_ext,
      .c = 1.0,
      .center_frame = flat,
    });
  struct gkyl_dg_calc_em_vars *calc_curved =
    gkyl_dg_calc_em_vars_inew(&(struct gkyl_dg_calc_em_vars_inp){
      .cbasis = &basis,
      .mem_range = &local_ext,
      .c = 1.0,
      .center_frame = curved,
    });

  struct gkyl_array *em = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *before = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *em_s = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *em_flat = mkarr(8 * nb, local_ext.volume);
  uint64_t st = 18 + 3 * cdim;
  double avg_coeff = sqrt((double)(1 << cdim));
  for (long i = 0; i < local_ext.volume; ++i) {
    double *em_d = gkyl_array_fetch(em, i);
    double *em_s_d = gkyl_array_fetch(em_s, i);
    for (int m = 0; m < 8; ++m) {
      em_d[m * nb] = avg_coeff * (2.0 * rnd(&st) - 1.0);
      for (int k = 1; k < nb; ++k) {
        em_d[m * nb + k] = 0.5 * avg_coeff * (2.0 * rnd(&st) - 1.0);
      }
      double s = m < 6 ? scale[m % 3] : 1.0;
      for (int k = 0; k < nb; ++k) {
        em_s_d[m * nb + k] = s * em_d[m * nb + k];
      }
    }
  }
  gkyl_array_copy(before, em);
  gkyl_array_copy(em_flat, em);

  gkyl_dg_calc_em_vars_limiter(calc_curved, &local, em);
  gkyl_dg_calc_em_vars_limiter(calc_flat, &local, em_s);
  gkyl_dg_calc_em_vars_limiter(calc_flat, &local, em_flat);

  double max_diff = 0.0, max_change = 0.0, max_flat_diff = 0.0, max_val = 0.0;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *f = gkyl_array_cfetch(em, loc), *f0 = gkyl_array_cfetch(before, loc);
    const double *g = gkyl_array_cfetch(em_s, loc), *h = gkyl_array_cfetch(em_flat, loc);
    for (int m = 0; m < 8; ++m) {
      double s = m < 6 ? scale[m % 3] : 1.0;
      for (int k = 0; k < nb; ++k) {
        int i = m * nb + k;
        max_diff = fmax(max_diff, fabs(f[i] - g[i] / s));
        max_change = fmax(max_change, fabs(f[i] - f0[i]));
        max_flat_diff = fmax(max_flat_diff, fabs(f[i] - h[i]));
        max_val = fmax(max_val, fabs(f0[i]));
      }
    }
  }
  TEST_CHECK(max_change > 0.1 * avg_coeff);
  TEST_MSG("largest change by the limiter %g", max_change);
  TEST_CHECK(max_flat_diff > 0.01 * max_val);
  TEST_MSG(
    "largest difference from the flat limiter %g of the largest coefficient",
    max_flat_diff / max_val
  );
  TEST_CHECK(max_diff < 1.0e-14 * max_val);
  TEST_MSG(
    "S^-1 of the flat limiter of S em differs by %g of the largest coefficient", max_diff / max_val
  );

  gkyl_array_release(em);
  gkyl_array_release(before);
  gkyl_array_release(em_s);
  gkyl_array_release(em_flat);
  gkyl_dg_calc_em_vars_release(calc_flat);
  gkyl_dg_calc_em_vars_release(calc_curved);
  gkyl_array_release(flat);
  gkyl_array_release(curved);
}

void
test_dg_em_vars_limiter_gr_diagonal_1x()
{
  test_dg_em_vars_limiter_gr_diagonal(1);
}

void
test_dg_em_vars_limiter_gr_diagonal_2x()
{
  test_dg_em_vars_limiter_gr_diagonal(2);
}

void
test_dg_em_vars_limiter_gr_diagonal_3x()
{
  test_dg_em_vars_limiter_gr_diagonal(3);
}

// Logical coordinates of the interior Gauss-Legendre node n of a p = 1 cell (x slowest).
static void
p1_node(int cdim, int n, double *z)
{
  for (int d = 0; d < cdim; ++d) {
    z[d] = ((n >> (cdim - 1 - d)) & 1) ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
  }
}

// Node values of a p = 1 expansion (orthonormal basis, so f_k = sum_n f(z_n) b_k(z_n)), and back.
static void
p1_to_nodal(const struct gkyl_basis *basis, const double *f, double *fn)
{
  for (int n = 0; n < basis->num_basis; ++n) {
    double z[3], b[8];
    p1_node(basis->ndim, n, z);
    basis->eval(z, b);
    fn[n] = 0.0;
    for (int k = 0; k < basis->num_basis; ++k) {
      fn[n] += f[k] * b[k];
    }
  }
}

static void
p1_to_modal(const struct gkyl_basis *basis, const double *fn, double *f)
{
  for (int k = 0; k < basis->num_basis; ++k) {
    f[k] = 0.0;
  }
  for (int n = 0; n < basis->num_basis; ++n) {
    double z[3], b[8];
    p1_node(basis->ndim, n, z);
    basis->eval(z, b);
    for (int k = 0; k < basis->num_basis; ++k) {
      f[k] += fn[n] * b[k];
    }
  }
}

// Limiter of the field W divided by a volume element (vol_nodal), q = W/vol.
// 1. A q linear in space, on the volume element (1 + x)^2 (1 + y/2) (1 + 3 z/10): the limiter
//    leaves W unchanged to round-off, while the limiter of W itself (without vol_nodal) clips it.
// 2. Random W and volume element: the cell averages of W are unchanged bitwise, and W_new/vol at
//    the nodes differs from the limited q (without vol_nodal) by a constant per cell and component.
static void
test_dg_em_vars_limiter_vol(int cdim)
{
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {6, 6, 6}, ghost[] = {1, 1, 1};

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_array *frames = flat_center_frame_new(&grid, &local_ext);
  struct gkyl_array *vol = mkarr(nb, local_ext.volume);
  struct gkyl_dg_calc_em_vars *calc_vol =
    gkyl_dg_calc_em_vars_inew(&(struct gkyl_dg_calc_em_vars_inp){
      .cbasis = &basis,
      .mem_range = &local_ext,
      .c = 1.0,
      .center_frame = frames,
      .vol_nodal = vol,
    });
  struct gkyl_dg_calc_em_vars *calc_flat =
    gkyl_dg_calc_em_vars_inew(&(struct gkyl_dg_calc_em_vars_inp){
      .cbasis = &basis,
      .mem_range = &local_ext,
      .c = 1.0,
      .center_frame = frames,
    });

  struct gkyl_array *em = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *em0 = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *em_flat = mkarr(8 * nb, local_ext.volume);
  struct gkyl_array *q = mkarr(8 * nb, local_ext.volume);
  struct gkyl_range_iter iter;

  // 1. Linear q.
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    double xc[3], *vol_d = gkyl_array_fetch(vol, loc), *em_d = gkyl_array_fetch(em, loc);
    gkyl_rect_grid_cell_center(&grid, iter.idx, xc);
    double x[8][3];
    for (int n = 0; n < nb; ++n) {
      double z[3], xn[3] = {0.0, 0.0, 0.0};
      p1_node(cdim, n, z);
      for (int d = 0; d < cdim; ++d) {
        xn[d] = xc[d] + 0.5 * grid.dx[d] * z[d];
        x[n][d] = xn[d];
      }
      vol_d[n] = (1.0 + xn[0]) * (1.0 + xn[0]) * (1.0 + 0.5 * xn[1]) * (1.0 + 0.3 * xn[2]);
    }
    for (int m = 0; m < 8; ++m) {
      double wn[8];
      for (int n = 0; n < nb; ++n) {
        double qn = 0.3 + 0.1 * m;
        for (int d = 0; d < cdim; ++d) {
          qn += (m % 2 ? -0.2 : 0.2) * (1 + m + d) * x[n][d];
        }
        wn[n] = vol_d[n] * qn;
      }
      p1_to_modal(&basis, wn, &em_d[m * nb]);
    }
  }
  gkyl_array_copy(em0, em);
  gkyl_array_copy(em_flat, em);
  gkyl_dg_calc_em_vars_limiter(calc_vol, &local, em);
  gkyl_dg_calc_em_vars_limiter(calc_flat, &local, em_flat);
  double max_w = 0.0, max_diff = 0.0, max_diff_flat = 0.0;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *em_d = gkyl_array_cfetch(em, loc), *em0_d = gkyl_array_cfetch(em0, loc);
    const double *em_flat_d = gkyl_array_cfetch(em_flat, loc);
    for (int k = 0; k < 8 * nb; ++k) {
      max_w = fmax(max_w, fabs(em0_d[k]));
      max_diff = fmax(max_diff, fabs(em_d[k] - em0_d[k]));
      max_diff_flat = fmax(max_diff_flat, fabs(em_flat_d[k] - em0_d[k]));
    }
  }
  TEST_CHECK(max_diff < 1.0e-14 * max_w);
  TEST_MSG("linear q: W changes by %.3g (max |W| %.3g)", max_diff, max_w);
  TEST_CHECK(max_diff_flat > 1.0e-4 * max_w);
  TEST_MSG("linear q: the limiter of W changes it by %.3g (max |W| %.3g)", max_diff_flat, max_w);

  // 2. Random W and volume element.
  uint64_t seed = 26 + 3 * cdim;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    double *vol_d = gkyl_array_fetch(vol, loc), *em_d = gkyl_array_fetch(em, loc);
    double *q_d = gkyl_array_fetch(q, loc);
    for (int n = 0; n < nb; ++n) {
      vol_d[n] = 0.5 + rnd(&seed);
    }
    for (int m = 0; m < 8; ++m) {
      em_d[m * nb] = 2.0 * rnd(&seed) - 1.0;
      for (int k = 1; k < nb; ++k) {
        em_d[m * nb + k] = rnd(&seed) - 0.5;
      }
      double wn[8];
      p1_to_nodal(&basis, &em_d[m * nb], wn);
      for (int n = 0; n < nb; ++n) {
        wn[n] = wn[n] / vol_d[n];
      }
      p1_to_modal(&basis, wn, &q_d[m * nb]);
    }
  }
  gkyl_array_copy(em0, em);
  gkyl_dg_calc_em_vars_limiter(calc_vol, &local, em);
  gkyl_dg_calc_em_vars_limiter(calc_flat, &local, q);
  double max_spread = 0.0, max_change = 0.0;
  bool avg_kept = true;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *em_d = gkyl_array_cfetch(em, loc), *em0_d = gkyl_array_cfetch(em0, loc);
    const double *vol_d = gkyl_array_cfetch(vol, loc), *q_d = gkyl_array_cfetch(q, loc);
    for (int m = 0; m < 8; ++m) {
      avg_kept = avg_kept && em_d[m * nb] == em0_d[m * nb];
      double wn[8], qn[8], lo = INFINITY, hi = -INFINITY;
      p1_to_nodal(&basis, &em_d[m * nb], wn);
      p1_to_nodal(&basis, &q_d[m * nb], qn);
      for (int n = 0; n < nb; ++n) {
        double offset = wn[n] / vol_d[n] - qn[n];
        lo = fmin(lo, offset);
        hi = fmax(hi, offset);
      }
      max_spread = fmax(max_spread, hi - lo);
      for (int k = 0; k < nb; ++k) {
        max_change = fmax(max_change, fabs(em_d[m * nb + k] - em0_d[m * nb + k]));
      }
    }
  }
  TEST_CHECK(avg_kept);
  TEST_CHECK(max_spread < 1.0e-13);
  TEST_MSG("random W: W/vol - q_lim varies by %.3g over the nodes of a cell", max_spread);
  TEST_CHECK(max_change > 0.1);
  TEST_MSG("random W: the limiter changes W by %.3g", max_change);

  gkyl_array_release(em);
  gkyl_array_release(em0);
  gkyl_array_release(em_flat);
  gkyl_array_release(q);
  gkyl_dg_calc_em_vars_release(calc_vol);
  gkyl_dg_calc_em_vars_release(calc_flat);
  gkyl_array_release(vol);
  gkyl_array_release(frames);
}

void
test_dg_em_vars_limiter_vol_1x()
{
  test_dg_em_vars_limiter_vol(1);
}

void
test_dg_em_vars_limiter_vol_2x()
{
  test_dg_em_vars_limiter_vol(2);
}

void
test_dg_em_vars_limiter_vol_3x()
{
  test_dg_em_vars_limiter_vol(3);
}

TEST_LIST = {
  {"test_dg_em_vars_limiter_1x", test_dg_em_vars_limiter_1x},
  {"test_dg_em_vars_limiter_2x", test_dg_em_vars_limiter_2x},
  {"test_dg_em_vars_limiter_3x", test_dg_em_vars_limiter_3x},
  {"test_dg_em_vars_limiter_diagonal_2x", test_dg_em_vars_limiter_diagonal_2x},
  {"test_dg_em_vars_limiter_diagonal_3x", test_dg_em_vars_limiter_diagonal_3x},
  {"test_dg_em_vars_limiter_gr_diagonal_1x", test_dg_em_vars_limiter_gr_diagonal_1x},
  {"test_dg_em_vars_limiter_gr_diagonal_2x", test_dg_em_vars_limiter_gr_diagonal_2x},
  {"test_dg_em_vars_limiter_gr_diagonal_3x", test_dg_em_vars_limiter_gr_diagonal_3x},
  {"test_dg_em_vars_limiter_vol_1x", test_dg_em_vars_limiter_vol_1x},
  {"test_dg_em_vars_limiter_vol_2x", test_dg_em_vars_limiter_vol_2x},
  {"test_dg_em_vars_limiter_vol_3x", test_dg_em_vars_limiter_vol_3x},
  {NULL, NULL}
};

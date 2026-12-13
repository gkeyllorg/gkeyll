// Tests of the updater of the ghost cells of a wedge edge (gkyl_dg_bc_wedge), in 2x and 3x:
//   rotate     : in the ghost cells of the edge every coefficient of the three components of the
//                vector is rotated, the other components keep their values, and no other cell
//                changes.
//   rotate_dev : the same on the device.
#include <acutest.h>

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_bc_wedge.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

static void
test_rotate_case(int cdim, int dir, enum gkyl_edge_loc edge, bool use_gpu)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis, num_comp = 5, ncomp = num_comp * nb;
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {4, 3, 5}, nghost[] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext, skin, ghost;
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);
  gkyl_skin_ghost_ranges(&skin, &ghost, dir, edge, &local_ext, nghost);

  // A rotation about an axis that is not a coordinate axis.
  double angle = 0.7, ax[3] = {0.3, -0.5, 0.8}, norm = sqrt(0.09 + 0.25 + 0.64);
  double rot[3][3];
  for (int i = 0; i < 3; ++i) {
    ax[i] /= norm;
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      int k = 3 - i - j;
      double cross = i == j ? 0.0 : ((j - i + 3) % 3 == 1 ? -ax[k] : ax[k]);
      rot[i][j] =
        cos(angle) * (i == j ? 1.0 : 0.0) + sin(angle) * cross + (1.0 - cos(angle)) * ax[i] * ax[j];
    }
  }

  struct gkyl_dg_bc_wedge_inp inp = {
    .num_comp = num_comp,
    .num_basis = nb,
    .vec_comp = 1,
    .range_ext = &local_ext,
    .ghost_r = &ghost,
    .use_gpu = use_gpu,
  };
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      inp.rot[i][j] = rot[i][j];
    }
  }
  struct gkyl_dg_bc_wedge *up = gkyl_dg_bc_wedge_inew(&inp);

  struct gkyl_array *state = gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);
  struct gkyl_array *state0 = gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    double *s = gkyl_array_fetch(state0, loc);
    for (int k = 0; k < ncomp; ++k) {
      s[k] = sin(0.37 * loc + 1.3 * k) + 0.2 * k;
    }
  }
  gkyl_array_copy(state, state0);
  if (use_gpu) {
    struct gkyl_array *state_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, local_ext.volume);
    gkyl_array_copy(state_dev, state);
    gkyl_dg_bc_wedge_advance(up, state_dev);
    gkyl_array_copy(state, state_dev);
    gkyl_array_release(state_dev);
  } else {
    gkyl_dg_bc_wedge_advance(up, state);
  }

  double max_err = 0.0;
  bool is_rest_same = true;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    const double *s = gkyl_array_cfetch(state, loc), *s0 = gkyl_array_cfetch(state0, loc);
    bool is_ghost = gkyl_range_contains_idx(&ghost, iter.idx);
    for (int c = 0; c < num_comp; ++c) {
      bool is_vec = c >= 1 && c <= 3;
      for (int k = 0; k < nb; ++k) {
        if (is_ghost && is_vec) {
          int i = c - 1;
          double expected =
            rot[i][0] * s0[nb + k] + rot[i][1] * s0[2 * nb + k] + rot[i][2] * s0[3 * nb + k];
          max_err = fmax(max_err, fabs(s[c * nb + k] - expected));
        } else {
          is_rest_same = is_rest_same && s[c * nb + k] == s0[c * nb + k];
        }
      }
    }
  }
  TEST_CHECK(max_err < 1.0e-14);
  TEST_MSG("%dx dir %d edge %d: largest difference %.3e", cdim, dir, edge, max_err);
  TEST_CHECK(is_rest_same);

  gkyl_array_release(state);
  gkyl_array_release(state0);
  gkyl_dg_bc_wedge_release(up);
}

static void
test_rotate(void)
{
  for (int cdim = 2; cdim <= 3; ++cdim) {
    for (int dir = 0; dir < cdim; ++dir) {
      test_rotate_case(cdim, dir, GKYL_LOWER_EDGE, false);
      test_rotate_case(cdim, dir, GKYL_UPPER_EDGE, false);
    }
  }
}

#ifdef GKYL_HAVE_CUDA
static void
test_rotate_dev(void)
{
  for (int cdim = 2; cdim <= 3; ++cdim) {
    for (int dir = 0; dir < cdim; ++dir) {
      test_rotate_case(cdim, dir, GKYL_LOWER_EDGE, true);
      test_rotate_case(cdim, dir, GKYL_UPPER_EDGE, true);
    }
  }
}
#endif

TEST_LIST = {
  {"rotate", test_rotate},
#ifdef GKYL_HAVE_CUDA
  {"rotate_dev", test_rotate_dev},
#endif
  {NULL, NULL}
};

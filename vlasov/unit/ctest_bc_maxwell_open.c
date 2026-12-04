// Tests of the open (characteristic) boundary of Maxwell's equations (gkyl_bc_maxwell_open),
// 1x, 2x and 3x, every direction and edge:
//   * the average of the ghost cell and of the boundary cell at mirror points of the face, which
//     the DG Maxwell solver takes as the state of the face, is the upwind state: its outgoing
//     wave is that of the boundary cell and its incoming wave that of the held field (the waves
//     E_a +/- c B_b and E_b -/+ c B_a travel along +/- d, with (d, a, b) cyclic);
//   * the same for the waves psi +/- c B_d of the cleaning of div(B): the incoming wave is that of
//     an exterior without psi and with the normal B of the boundary cell, so the ghost cell has
//     psi = 0 and the face has half of the psi of the boundary cell;
//   * the normal E and the potential phi of the ghost cell are the mirror image of the boundary
//     cell;
//   * a boundary cell that holds the held field gives a ghost cell with the held field (a held
//     field has no psi);
//   * the updater on the device gives the ghost cells of the host.
#include <math.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_bc_maxwell_open.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

// A different, non-symmetric value in every coefficient of every cell.
static void
fill_array(struct gkyl_array *arr, double phase)
{
  for (long i = 0; i < arr->size; ++i) {
    double *arr_d = gkyl_array_fetch(arr, i);
    for (int k = 0; k < arr->ncomp; ++k) {
      arr_d[k] = sin(phase + 0.7 * i + 1.3 * k);
    }
  }
}

static void
test_open(int cdim, bool use_gpu)
{
  double lower[] = {-2.0, -2.0, -2.0}, upper[] = {2.0, 2.0, 2.0};
  int cells[] = {4, 3, 2}, ghost[] = {1, 1, 1};
  double light_speed = 1.7;

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  struct gkyl_basis *basis_run = &basis;
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    basis_run = gkyl_cu_malloc(sizeof(struct gkyl_basis));
    gkyl_cart_modal_serendip_cu_dev(basis_run, cdim, 1);
  }
#endif
  int nb = basis.num_basis;

  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *before = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *held = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  fill_array(before, 1.0);
  fill_array(held, 2.5);
  struct gkyl_array *em_run = em, *held_run = held;
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    em_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
    held_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
    gkyl_array_copy(held_run, held);
  }
#endif

  // A point of the ghost cell away from every symmetry plane, and its mirror image.
  double xi_ghost[] = {0.3, -0.45, 0.6}, xi_skin[3];
  double max_wave = 0.0, max_normal = 0.0, max_held = 0.0;

  for (int dir = 0; dir < cdim; ++dir) {
    for (int edge = 0; edge < 2; ++edge) {
      struct gkyl_range skin_r, ghost_r;
      gkyl_skin_ghost_ranges(
        &skin_r, &ghost_r, dir, edge == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE, &local_ext, ghost
      );
      struct gkyl_bc_maxwell_open *up =
        gkyl_bc_maxwell_open_inew(&(struct gkyl_bc_maxwell_open_inp){
          .dir = dir,
          .edge = edge == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE,
          .basis = basis_run,
          .ghost_range = &ghost_r,
          .light_speed = light_speed,
          .held = held_run,
          .use_gpu = use_gpu,
        });
      for (int d = 0; d < cdim; ++d) {
        xi_skin[d] = d == dir ? -xi_ghost[d] : xi_ghost[d];
      }
      int sign = edge == 0 ? -1 : 1;
      int ea = (dir + 1) % 3, eb = (dir + 2) % 3, ba = 3 + ea, bb = 3 + eb;

      // pass 0: a field that differs from the held one; pass 1: the held field itself
      for (int pass = 0; pass < 2; ++pass) {
        gkyl_array_copy(em_run, pass == 0 ? before : held);
        gkyl_bc_maxwell_open_advance(up, em_run);
        gkyl_array_copy(em, em_run);

        struct gkyl_range_iter iter;
        gkyl_range_iter_init(&iter, &ghost_r);
        while (gkyl_range_iter_next(&iter)) {
          int idx_skin[GKYL_MAX_DIM];
          gkyl_copy_int_arr(cdim, iter.idx, idx_skin);
          idx_skin[dir] -= sign;
          long loc = gkyl_range_idx(&local_ext, iter.idx);
          const double *ghost_d = gkyl_array_cfetch(em, loc);
          const double *held_d = gkyl_array_cfetch(held, loc);
          const double *skin_d = gkyl_array_cfetch(em, gkyl_range_idx(&local_ext, idx_skin));
          double g[8], s[8], h[8];
          for (int c = 0; c < 8; ++c) {
            g[c] = basis.eval_expand(xi_ghost, &ghost_d[c * nb]);
            s[c] = basis.eval_expand(xi_skin, &skin_d[c * nb]);
            h[c] = basis.eval_expand(xi_ghost, &held_d[c * nb]);
          }
          if (pass == 1) {
            // the boundary cell holds what the test put there, not the held field of its own
            // position, so only the form of the check below applies; here the ghost cell of a
            // boundary cell equal to the mirror image of the held ghost field is tested instead
            continue;
          }
          // state of the face: the average of the two sides
          double face[8];
          for (int c = 0; c < 8; ++c) {
            face[c] = 0.5 * (g[c] + s[c]);
          }
          // outgoing waves (along sign * dir) from the boundary cell, incoming from the held field
          double out_1 = face[ea] + sign * light_speed * face[bb];
          double out_2 = face[eb] - sign * light_speed * face[ba];
          double in_1 = face[ea] - sign * light_speed * face[bb];
          double in_2 = face[eb] + sign * light_speed * face[ba];
          max_wave = fmax(max_wave, fabs(out_1 - (s[ea] + sign * light_speed * s[bb])));
          max_wave = fmax(max_wave, fabs(out_2 - (s[eb] - sign * light_speed * s[ba])));
          max_wave = fmax(max_wave, fabs(in_1 - (h[ea] - sign * light_speed * h[bb])));
          max_wave = fmax(max_wave, fabs(in_2 - (h[eb] + sign * light_speed * h[ba])));
          // normal B and psi: the outgoing wave of the boundary cell, and the incoming wave of
          // an exterior without psi and with the normal B of the boundary cell
          int bn = 3 + dir;
          double out_3 = face[7] + sign * light_speed * face[bn];
          double in_3 = face[7] - sign * light_speed * face[bn];
          max_wave = fmax(max_wave, fabs(out_3 - (s[7] + sign * light_speed * s[bn])));
          max_wave = fmax(max_wave, fabs(in_3 - (0.0 - sign * light_speed * s[bn])));
          max_wave = fmax(max_wave, fabs(g[7]) + fabs(face[7] - 0.5 * s[7]));
          // normal E and phi: the mirror image
          int normal[2] = {dir, 6};
          for (int i = 0; i < 2; ++i) {
            max_normal = fmax(max_normal, fabs(g[normal[i]] - s[normal[i]]));
          }
        }
      }

      // A boundary cell whose mirror image is the held field of the ghost cell, without psi (a
      // held field has none): the ghost cell gets the held field.
      gkyl_array_copy(em, before);
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &ghost_r);
      while (gkyl_range_iter_next(&iter)) {
        int idx_skin[GKYL_MAX_DIM];
        gkyl_copy_int_arr(cdim, iter.idx, idx_skin);
        idx_skin[dir] -= sign;
        const double *held_d = gkyl_array_cfetch(held, gkyl_range_idx(&local_ext, iter.idx));
        double *skin_d = gkyl_array_fetch(em, gkyl_range_idx(&local_ext, idx_skin));
        for (int c = 0; c < 8; ++c) {
          basis.flip_odd_sign(dir, &held_d[c * nb], &skin_d[c * nb]);
        }
        for (int k = 0; k < nb; ++k) {
          skin_d[7 * nb + k] = 0.0;
        }
      }
      gkyl_array_copy(em_run, em);
      gkyl_bc_maxwell_open_advance(up, em_run);
      gkyl_array_copy(em, em_run);
      gkyl_range_iter_init(&iter, &ghost_r);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&local_ext, iter.idx);
        const double *ghost_d = gkyl_array_cfetch(em, loc);
        const double *held_d = gkyl_array_cfetch(held, loc);
        for (int k = 0; k < 7 * nb; ++k) {
          max_held = fmax(max_held, fabs(ghost_d[k] - held_d[k]));
        }
        for (int k = 7 * nb; k < 8 * nb; ++k) {
          max_held = fmax(max_held, fabs(ghost_d[k]));
        }
      }
      gkyl_bc_maxwell_open_release(up);
    }
  }
  TEST_CHECK(max_wave < 1.0e-13);
  TEST_MSG("%dx: waves of the face state off by %.3e", cdim, max_wave);
  TEST_CHECK(max_normal < 1.0e-14);
  TEST_MSG("%dx: normal E and phi off the mirror image by %.3e", cdim, max_normal);
  TEST_CHECK(max_held < 1.0e-14);
  TEST_MSG("%dx: ghost cell of the held field off by %.3e", cdim, max_held);
  // the updater holds one reference to the held field while it lives
  TEST_CHECK(held_run->ref_count.count == 1);

#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    gkyl_array_release(em_run);
    gkyl_array_release(held_run);
    gkyl_cu_free(basis_run);
  }
#endif
  gkyl_array_release(em);
  gkyl_array_release(before);
  gkyl_array_release(held);
}

static void
test_open_1x(void)
{
  test_open(1, false);
}

static void
test_open_2x(void)
{
  test_open(2, false);
}

static void
test_open_3x(void)
{
  test_open(3, false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_open_device_2x(void)
{
  test_open(2, true);
}

static void
test_open_device_3x(void)
{
  test_open(3, true);
}
#endif

TEST_LIST = {
  {"open_1x", test_open_1x},
  {"open_2x", test_open_2x},
  {"open_3x", test_open_3x},
#ifdef GKYL_HAVE_CUDA
  {"open_device_2x", test_open_device_2x},
  {"open_device_3x", test_open_device_3x},
#endif
  {NULL, NULL}
};

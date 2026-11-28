#include <acutest.h>
#include <gkyl_array_ops.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_cross_prim_moms_bgk.h>

static struct gkyl_array *
mkarr(bool use_gpu, long nc, long size)
{
  // Allocate array (filled with zeros)
  struct gkyl_array *a = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                                   gkyl_array_new(GKYL_DOUBLE, nc, size);
  return a;
}

// Check all velocity components and pair conservation on a range with ghost cells.
static void
check_cross_moms(int cdim, int vdim, int poly_order, bool use_gpu)
{
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  if (poly_order == 1) {
    gkyl_cart_modal_hybrid(&pbasis, cdim, vdim);
  } else {
    gkyl_cart_modal_serendip(&pbasis, cdim + vdim, poly_order);
  }

  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {2, 2, 2}, ghost[] = {1, 1, 1};

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);

  struct gkyl_range local, ext;
  gkyl_create_grid_ranges(&grid, ghost, &ext, &local);

  int nb = cbasis.num_basis, ncomp = (vdim + 2) * nb;
  double norm = pow(sqrt(2.0), cdim);
  const double mass[] = {2.0, 3.0}, density[] = {1.5, 1.0}, theta[] = {3.0, 1.5};
  const double velocity[][3] = {{0.3, -0.4, 0.5}, {-0.2, 0.1, -0.3}};
  struct gkyl_array *moms[2], *cross[2], *moms_ho[2], *cross_ho[2];

  for (int s = 0; s < 2; ++s) {
    moms[s] = mkarr(use_gpu, ncomp, ext.volume);
    cross[s] = mkarr(use_gpu, ncomp, ext.volume);
    moms_ho[s] = mkarr(false, moms[s]->ncomp, moms[s]->size);
    cross_ho[s] = mkarr(false, cross[s]->ncomp, cross[s]->size);

    gkyl_array_clear(moms_ho[s], 0.0);
    gkyl_array_shiftc(moms_ho[s], norm * density[s], 0);
    for (int d = 0; d < vdim; ++d) {
      gkyl_array_shiftc(moms_ho[s], norm * velocity[s][d], (d + 1) * nb);
    }
    gkyl_array_shiftc(moms_ho[s], norm * theta[s], (vdim + 1) * nb);
    gkyl_array_copy(moms[s], moms_ho[s]);
    gkyl_array_clear(cross[s], 0.0);
  }

  gkyl_vlasov_cross_prim_moms_bgk *up =
    gkyl_vlasov_cross_prim_moms_bgk_new(&pbasis, &cbasis, use_gpu);

  // Exercise both full exchange (delta=2) and intermediate relaxation.
  for (int delta = 1; delta <= 2; ++delta) {
    for (int s = 0; s < 2; ++s) {
      int r = 1 - s;

      gkyl_vlasov_cross_prim_moms_bgk_advance(
        up, &local, delta, 1.0, mass[s], moms[s], mass[r], moms[r], cross[s]
      );

      gkyl_array_copy(cross_ho[s], cross[s]);
    }

    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local, iter.idx);

      double energy_rate = 0.0, momentum_rate[3] = {0.0};
      for (int s = 0; s < 2; ++s) {
        int r = 1 - s;

        const double *out = gkyl_array_cfetch(cross_ho[s], loc);
        double du2 = 0.0, energy_change = 0.0;
        TEST_CHECK(gkyl_compare(out[0] / norm, density[s], 1e-13));

        for (int d = 0; d < vdim; ++d) {
          double du = velocity[r][d] - velocity[s][d];
          du2 += du * du;
          double uc = out[(d + 1) * nb] / norm;
          TEST_CHECK(gkyl_compare(uc, velocity[s][d] + 0.5 * delta * du, 1e-13));
          momentum_rate[d] += mass[s] * density[s] * (uc - velocity[s][d]);
          energy_change += uc * uc - velocity[s][d] * velocity[s][d];
        }

        // Independent scalar form of the cross-temperature relation.
        double expected =
          theta[s] + delta / (mass[s] + mass[r]) *
                       (mass[r] * theta[r] - mass[s] * theta[s] +
                        (mass[r] - 0.25 * delta * (mass[s] + mass[r])) * du2 / vdim);

        double tc = out[(vdim + 1) * nb] / norm;
        TEST_CHECK(gkyl_compare(tc, expected, 1e-13));
        energy_rate += 0.5 * mass[s] * density[s] * (vdim * (tc - theta[s]) + energy_change);
        for (int m = 0; m < vdim + 2; ++m) {
          for (int k = 1; k < nb; ++k) {
            TEST_CHECK(fabs(out[m * nb + k]) < 1e-13);
          }
        }
      }

      // Equal mass densities and equal cross frequencies give balanced exchange.
      for (int d = 0; d < vdim; ++d) {
        TEST_CHECK(fabs(momentum_rate[d]) < 1e-12);
      }
      TEST_CHECK(fabs(energy_rate) < 1e-12);
    }
  }

  gkyl_vlasov_cross_prim_moms_bgk_release(up);
  for (int s = 0; s < 2; ++s) {
    gkyl_array_release(moms[s]);
    gkyl_array_release(cross[s]);
    gkyl_array_release(moms_ho[s]);
    gkyl_array_release(cross_ho[s]);
  }
}

static void
test_cross_moms_dev(void)
{
  for (int vdim = 1; vdim <= 3; ++vdim) {
    for (int poly_order = 1; poly_order <= 2; ++poly_order) {
      check_cross_moms(1, vdim, poly_order, false);
    }
  }
  check_cross_moms(2, 3, 1, false);
  check_cross_moms(3, 3, 1, false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_cross_moms_dev(void)
{
  for (int vdim = 1; vdim <= 3; ++vdim) {
    for (int poly_order = 1; poly_order <= 2; ++poly_order) {
      check_cross_moms(1, vdim, poly_order, true);
    }
  }
  check_cross_moms(2, 3, 1, true);
  check_cross_moms(3, 3, 1, true);
}
#endif

TEST_LIST = {
  {"vlasov_cross_prim_moms_bgk_ho", test_cross_moms_ho},
#ifdef GKYL_HAVE_CUDA
  {"vlasov_cross_prim_moms_bgk_dev", test_cross_moms_dev},
#endif
  {NULL, NULL}
};

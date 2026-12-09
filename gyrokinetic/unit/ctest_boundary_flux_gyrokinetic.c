// Test construction of the gyrokinetic boundary-flux updater
// (gkyl_boundary_flux_new). Verifies that the stored direction, edge,
// number of equations, copied grid, and skin/ghost range volumes match the
// inputs, and that the equation object is acquired (so it survives release of
// the caller's reference). A lightweight gyrokinetic-diffusion DG equation is
// used as the equation object.
#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_boundary_flux.h>
#include <gkyl_boundary_flux_priv.h>
#include <gkyl_dg_diffusion_gyrokinetic.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_gk_anomalous_diffusion.h>
#include <gkyl_gk_bc_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <math.h>

static struct gkyl_dg_eqn *
make_diffusion_eqn(struct gkyl_range *diff_range)
{
  int cdim = 1, vdim = 1, poly_order = 1;
  struct gkyl_basis basis, cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
  gkyl_cart_modal_gkhybrid(&basis, cdim, vdim);

  gkyl_range_init(diff_range, cdim, (int[]){0}, (int[]){7});
  bool dir[] = {true};
  return gkyl_dg_diffusion_gyrokinetic_new(&basis, &cbasis, true, dir, 2, diff_range, false);
}

static void
check_boundary_flux(int dir, enum gkyl_edge_loc edge)
{
  // Phase-space grid: 1x1v.
  int cells[] = {8, 8};
  int ghost[] = {1, 0};
  double lower[] = {0.0, -1.0}, upper[] = {1.0, 1.0};

  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_range skin_r, ghost_r;
  gkyl_skin_ghost_ranges(&skin_r, &ghost_r, dir, edge, &local_ext, ghost);

  struct gkyl_range diff_range;
  struct gkyl_dg_eqn *eqn = make_diffusion_eqn(&diff_range);

  const struct gkyl_dg_eqn *eqns[] = {eqn};
  struct gkyl_boundary_flux *bf =
    gkyl_boundary_flux_new(dir, edge, &grid, &skin_r, &ghost_r, 1, eqns, false);

  TEST_CHECK(bf != NULL);
  TEST_CHECK(bf->dir == dir);
  TEST_CHECK(bf->edge == edge);
  TEST_CHECK(bf->num_eqns == 1);
  TEST_CHECK(bf->use_gpu == false);
  TEST_CHECK(bf->grid.ndim == 2);
  TEST_CHECK(bf->grid.cells[0] == 8);
  TEST_CHECK(bf->skin_r.volume == skin_r.volume);
  TEST_CHECK(bf->ghost_r.volume == ghost_r.volume);
  TEST_CHECK(bf->eqns[0] != NULL);

  // The updater acquired its own reference; release ours and confirm the
  // equation object is still alive (num_equations readable).
  gkyl_dg_eqn_release(eqn);
  TEST_CHECK(bf->eqns[0]->num_equations == 1);

  gkyl_boundary_flux_release(bf);
}

void
test_boundary_flux_lower()
{
  check_boundary_flux(0, GKYL_LOWER_EDGE);
}
void
test_boundary_flux_upper()
{
  check_boundary_flux(0, GKYL_UPPER_EDGE);
}

#ifdef GKYL_HAVE_CUDA
void
test_boundary_flux_anom_2x2v_dev(void)
{
  double lo[4] = {0.0, -1.0, -2.0, 0.0}, up[4] = {1.0, 1.0, 2.0, 2.0};
  int cells[4] = {4, 2, 4, 2}, ghost[4] = {1, 1, 0, 0};
  struct gkyl_rect_grid cgrid, pgrid;
  struct gkyl_range crng, crng_ext, prng, prng_ext, skin_r, ghost_r;
  gkyl_rect_grid_init(&cgrid, 2, lo, up, cells);
  gkyl_rect_grid_init(&pgrid, 4, lo, up, cells);
  gkyl_create_grid_ranges(&cgrid, ghost, &crng_ext, &crng);
  gkyl_create_grid_ranges(&pgrid, ghost, &prng_ext, &prng);
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, 2, 1);
  gkyl_cart_modal_gkhybrid(&pbasis, 2, 2);

  int nc = cbasis.num_basis, np = pbasis.num_basis, ncs[3] = {nc, nc, np};
  long szs[3] = {crng_ext.volume, crng_ext.volume, prng_ext.volume};
  struct gkyl_array *ho[3], *dev[3];
  for (int i = 0; i < 3; ++i) {
    ho[i] = gkyl_array_new(GKYL_DOUBLE, ncs[i], szs[i]);
    dev[i] = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncs[i], szs[i]);
  }
  for (long i = 0; i < crng_ext.volume; ++i) {
    double *nu = gkyl_array_fetch(ho[0], i), *ji = gkyl_array_fetch(ho[1], i);
    for (int k = 0; k < nc; ++k) {
      nu[k] = (k == 0 ? 0.5 : 0.04);
      ji[k] = (k == 0 ? 2.0 : 0.01);
    }
  }
  for (long i = 0; i < prng_ext.volume; ++i) {
    double *fp = gkyl_array_fetch(ho[2], i);
    for (int k = 0; k < np; ++k) {
      fp[k] = 0.2 + 0.1 * sin(0.21 * (i + 1) + 0.13 * k);
    }
  }
  for (int i = 0; i < 3; ++i) {
    gkyl_array_copy(dev[i], ho[i]);
  }

  struct gkyl_dg_eqn *eqn_ho = gkyl_gk_anomalous_diffusion_new(
    &pbasis, &cbasis, &crng, GKYL_BC_GK_SPECIES_COPY, GKYL_BC_GK_SPECIES_COPY, false
  );
  struct gkyl_dg_eqn *eqn_dev = gkyl_gk_anomalous_diffusion_new(
    &pbasis, &cbasis, &crng, GKYL_BC_GK_SPECIES_COPY, GKYL_BC_GK_SPECIES_COPY, true
  );
  gkyl_gk_anomalous_diffusion_set_auxfields(
    eqn_ho, (struct gkyl_gk_anomalous_diffusion_auxfields){.nu = ho[0], .jacobgeo_inv = ho[1]}
  );
  gkyl_gk_anomalous_diffusion_set_auxfields(
    eqn_dev, (struct gkyl_gk_anomalous_diffusion_auxfields){.nu = dev[0], .jacobgeo_inv = dev[1]}
  );

  enum gkyl_edge_loc edges[2] = {GKYL_LOWER_EDGE, GKYL_UPPER_EDGE};
  for (int e = 0; e < 2; ++e) {
    gkyl_skin_ghost_ranges(&skin_r, &ghost_r, 0, edges[e], &prng_ext, ghost);
    const struct gkyl_dg_eqn *eqs_ho[1] = {eqn_ho}, *eqs_dev[1] = {eqn_dev};
    struct gkyl_boundary_flux *bf_ho =
      gkyl_boundary_flux_new(0, edges[e], &pgrid, &skin_r, &ghost_r, 1, eqs_ho, false);
    struct gkyl_boundary_flux *bf_dev =
      gkyl_boundary_flux_new(0, edges[e], &pgrid, &skin_r, &ghost_r, 1, eqs_dev, true);
    struct gkyl_array *out_ho = gkyl_array_new(GKYL_DOUBLE, np, prng_ext.volume);
    struct gkyl_array *out_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, np, prng_ext.volume);
    struct gkyl_array *out_cmp = gkyl_array_new(GKYL_DOUBLE, np, prng_ext.volume);
    gkyl_array_clear(out_ho, 0.0);
    gkyl_array_clear(out_dev, 0.0);
    gkyl_boundary_flux_advance(bf_ho, ho[2], out_ho);
    gkyl_boundary_flux_advance(bf_dev, dev[2], out_dev);
    gkyl_array_copy(out_cmp, out_dev);
    struct gkyl_range_iter it;
    gkyl_range_iter_init(&it, &ghost_r);
    while (gkyl_range_iter_next(&it)) {
      long loc = gkyl_range_idx(&ghost_r, it.idx);
      const double *hv = gkyl_array_cfetch(out_ho, loc), *dv = gkyl_array_cfetch(out_cmp, loc);
      for (int k = 0; k < np; ++k) {
        TEST_CHECK(fabs(hv[k] - dv[k]) <= 1e-12 * fmax(1.0, fabs(hv[k])));
      }
    }
    gkyl_boundary_flux_release(bf_ho);
    gkyl_boundary_flux_release(bf_dev);
    gkyl_array_release(out_ho);
    gkyl_array_release(out_dev);
    gkyl_array_release(out_cmp);
  }
  gkyl_dg_eqn_release(eqn_ho);
  gkyl_dg_eqn_release(eqn_dev);
  for (int i = 0; i < 3; ++i) {
    gkyl_array_release(ho[i]);
    gkyl_array_release(dev[i]);
  }
}
#endif

TEST_LIST = {
  {"boundary_flux_lower", test_boundary_flux_lower},
  {"boundary_flux_upper", test_boundary_flux_upper},
#ifdef GKYL_HAVE_CUDA
  {"boundary_flux_anom_2x2v_dev", test_boundary_flux_anom_2x2v_dev},
#endif
  {NULL, NULL}
};

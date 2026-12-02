// The primitive moments [u, vtsq] of the PKPM LBO at the configuration-space nodes: at every node
// they satisfy
//   M0 u - cM vtsq = M1,
//   M1 u + (3 M0 - cE) vtsq = M2 + 2 M0_G,
// with cM = F(w_max) - F(w_min) and cE = w_max F(w_max) - w_min F(w_min). The coefficients are
// evaluated here from the modal expansions at the node, whose position in the cell is read off the
// nodal form of the coordinates. Checked on a uniform velocity grid and on velocity cells of unequal
// width, where F at an end is the stored value over the velocity Jacobian of the end cell and
// w_min, w_max are the physical ends.
#include <math.h>
#include <stdlib.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_conf_nodal.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_pkpm_lbo_moms.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_velocity_map.h>

#define NB 8 // blocks of the distribution functions
#define NM 6 // moments [M0, M2, M0_G, M1, M3, M1_G]
#define NCELL 3 // configuration cells per direction
#define NVEL 4 // velocity cells

static double
rnd(void)
{
  return 2.0 * rand() / (double)RAND_MAX - 1.0;
}

// A velocity map with cells of unequal width: w = zeta (0.5 + 0.125 |zeta|).
static void
eval_stretched_vmap(double t, const double *zc, double *restrict vp, void *ctx)
{
  vp[0] = zc[0] * (0.5 + 0.125 * fabs(zc[0]));
}

// stretched: the velocity cells are the image of the uniform grid under eval_stretched_vmap (the
// distributions are then stored with the velocity Jacobian of their cell); otherwise the identity
// map.
static void
test_moms(int cdim, bool stretched)
{
  int pdim = cdim + 1, nc = 1 << cdim, np = 3 * nc;
  double mean = pow(sqrt(2.0), cdim); // expansion coefficient of the constant 1
  double comp_bounds[2] = {-3.0, 4.0};

  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_ser_hybrid(&pbasis, cdim, 1);

  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], clo[GKYL_MAX_DIM], cup[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    lower[d] = 0.0;
    upper[d] = 1.0 + d;
    cells[d] = NCELL;
    clo[d] = 1;
    cup[d] = NCELL;
  }
  lower[cdim] = comp_bounds[0];
  upper[cdim] = comp_bounds[1];
  cells[cdim] = NVEL;
  clo[cdim] = 1;
  cup[cdim] = NVEL;
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, pdim, lower, upper, cells);
  struct gkyl_range crange, prange;
  gkyl_range_init(&crange, cdim, clo, cup);
  gkyl_range_init(&prange, pdim, clo, cup);

  struct gkyl_array *moms = gkyl_array_new(GKYL_DOUBLE, NM * nc, crange.volume);
  struct gkyl_array *fin = gkyl_array_new(GKYL_DOUBLE, NB * np, prange.volume);
  struct gkyl_array *fnodal = gkyl_array_new(GKYL_DOUBLE, NB * np, prange.volume);
  struct gkyl_array *prim = gkyl_array_new(GKYL_DOUBLE, 2 * nc, crange.volume);
  struct gkyl_array *coord = gkyl_array_new(GKYL_DOUBLE, cdim * nc, crange.volume);
  struct gkyl_array *coord_nodal = gkyl_array_new(GKYL_DOUBLE, cdim * nc, crange.volume);

  // Expansion of each logical coordinate of a cell (2-point Gauss-Legendre is exact for it).
  double coord_modal[GKYL_MAX_CDIM * 8] = {0.0};
  int node_lower[GKYL_MAX_CDIM] = {0, 0, 0}, node_upper[GKYL_MAX_CDIM] = {1, 1, 1};
  struct gkyl_range node_range;
  gkyl_range_init(&node_range, cdim, node_lower, node_upper);
  struct gkyl_range_iter node_iter;
  gkyl_range_iter_init(&node_iter, &node_range);
  while (gkyl_range_iter_next(&node_iter)) {
    double z[GKYL_MAX_CDIM], basis[8];
    for (int d = 0; d < cdim; ++d) {
      z[d] = gkyl_gauss_ordinates_2[node_iter.idx[d]];
    }
    cbasis.eval(z, basis);
    for (int d = 0; d < cdim; ++d) {
      for (int k = 0; k < nc; ++k) {
        coord_modal[d * nc + k] += z[d] * basis[k];
      }
    }
  }

  // Moments near [1, 1, 1, 0] with slopes that keep every corner value positive, and
  // distributions small at the velocity edges.
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &crange);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&crange, iter.idx);
    double *moms_d = gkyl_array_fetch(moms, loc);
    for (int i = 0; i < nc; ++i) {
      double slope = 0.1 * rnd();
      moms_d[i] = (i == 0 ? mean : 0.0) + slope; // M0
      moms_d[nc + i] = (i == 0 ? mean : 0.0) + 0.1 * rnd(); // M2
      moms_d[2 * nc + i] = (i == 0 ? mean : 0.0) + 0.1 * rnd(); // M0_G
      moms_d[3 * nc + i] = 0.2 * rnd(); // M1
      moms_d[4 * nc + i] = rnd(); // M3 (not read)
      moms_d[5 * nc + i] = rnd(); // M1_G (not read)
    }
    double *coord_d = gkyl_array_fetch(coord, loc);
    for (int i = 0; i < cdim * nc; ++i) {
      coord_d[i] = coord_modal[i];
    }
  }
  gkyl_range_iter_init(&iter, &prange);
  while (gkyl_range_iter_next(&iter)) {
    double *f_d = gkyl_array_fetch(fin, gkyl_range_idx(&prange, iter.idx));
    for (int i = 0; i < NB * np; ++i) {
      f_d[i] = 0.02 * rnd();
    }
  }

  // The velocity map, the physical ends of the grid and the Jacobians of the two end cells.
  struct gkyl_rect_grid vel_grid;
  gkyl_rect_grid_init(&vel_grid, 1, &lower[cdim], &upper[cdim], &cells[cdim]);
  int vel_ghost[] = {0};
  struct gkyl_range vrange, vrange_ext;
  gkyl_create_grid_ranges(&vel_grid, vel_ghost, &vrange_ext, &vrange);
  struct gkyl_basis vel_basis;
  gkyl_cart_modal_serendip(&vel_basis, 1, 2);
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {
    {.eval_vmap = stretched ? eval_stretched_vmap : 0},
  };
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&vel_grid, &vrange, &vel_basis, inp_vmap, false, false);
  TEST_CHECK(vel_map->is_identity == !stretched);
  double vel_bounds[2], edge_jacob[2];
  for (int e = 0; e < 2; ++e) {
    gkyl_vlasov_velocity_map_eval_c2p(vel_map, &comp_bounds[e], &vel_bounds[e]);
    int vel_idx = e == 0 ? vrange.lower[0] : vrange.upper[0];
    const double *jacob_d =
      gkyl_array_cfetch(vel_map->jacob_vel, gkyl_range_idx(&vrange, &vel_idx));
    edge_jacob[e] = jacob_d[0];
  }
  TEST_CHECK(stretched == (fabs(edge_jacob[0] - edge_jacob[1]) > 0.1));

  struct gkyl_pkpm_lbo_moms *up = gkyl_pkpm_lbo_moms_inew(&(struct gkyl_pkpm_lbo_moms_inp){
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_map = vel_map,
    .use_gpu = false,
  });
  gkyl_vlasov_velocity_map_release(vel_map);
  struct gkyl_dg_conf_nodal *conf_nodal = gkyl_dg_conf_nodal_inew(&(struct gkyl_dg_conf_nodal_inp){
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .use_gpu = false,
  });
  gkyl_dg_conf_nodal_phase_to_nodal(conf_nodal, &prange, fin, fnodal);
  gkyl_pkpm_lbo_moms_advance(up, &crange, &prange, moms, fnodal, prim);
  gkyl_dg_conf_nodal_conf_to_nodal(conf_nodal, &crange, coord, coord_nodal);

  double err_res = 0.0, max_corr = 0.0;
  gkyl_range_iter_init(&iter, &crange);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&crange, iter.idx);
    const double *moms_d = gkyl_array_cfetch(moms, loc);
    const double *prim_d = gkyl_array_cfetch(prim, loc);
    const double *coord_d = gkyl_array_cfetch(coord_nodal, loc);
    // stored F in the lowest and the highest velocity cell of this configuration cell
    int pidx[GKYL_MAX_DIM];
    for (int d = 0; d < cdim; ++d) {
      pidx[d] = iter.idx[d];
    }
    pidx[cdim] = prange.lower[cdim];
    const double *f_lo = gkyl_array_cfetch(fin, gkyl_range_idx(&prange, pidx));
    pidx[cdim] = prange.upper[cdim];
    const double *f_up = gkyl_array_cfetch(fin, gkyl_range_idx(&prange, pidx));
    for (int q = 0; q < nc; ++q) {
      double z[GKYL_MAX_DIM];
      for (int d = 0; d < cdim; ++d) {
        z[d] = coord_d[d * nc + q];
      }
      double m0 = cbasis.eval_expand(z, &moms_d[0]), m2 = cbasis.eval_expand(z, &moms_d[nc]);
      double m0_g = cbasis.eval_expand(z, &moms_d[2 * nc]);
      double m1 = cbasis.eval_expand(z, &moms_d[3 * nc]);
      z[cdim] = -1.0;
      double edge_lo = pbasis.eval_expand(z, f_lo) / edge_jacob[0];
      z[cdim] = 1.0;
      double edge_up = pbasis.eval_expand(z, f_up) / edge_jacob[1];
      double corr_m = edge_up - edge_lo;
      double corr_e = vel_bounds[1] * edge_up - vel_bounds[0] * edge_lo;
      double u = prim_d[q], vtsq = prim_d[nc + q];
      err_res = fmax(err_res, fabs(m0 * u - corr_m * vtsq - m1));
      err_res = fmax(err_res, fabs(m1 * u + (3.0 * m0 - corr_e) * vtsq - (m2 + 2.0 * m0_g)));
      max_corr = fmax(max_corr, fmax(fabs(corr_m), fabs(corr_e)));
    }
  }
  TEST_CHECK(max_corr > 1.0e-3);
  TEST_MSG("largest correction for the velocity extent %g", max_corr);
  TEST_CHECK(err_res < 1.0e-13);
  TEST_MSG("residual of the node systems %g", err_res);

#ifdef GKYL_HAVE_CUDA
  // the same primitive moments from an updater and arrays on the device
  {
    struct gkyl_vlasov_velocity_map *vel_map_dev =
      gkyl_vlasov_velocity_map_new(&vel_grid, &vrange, &vel_basis, inp_vmap, false, true);
    struct gkyl_pkpm_lbo_moms *up_dev = gkyl_pkpm_lbo_moms_inew(&(struct gkyl_pkpm_lbo_moms_inp){
      .conf_basis = &cbasis,
      .phase_basis = &pbasis,
      .vel_map = vel_map_dev,
      .use_gpu = true,
    });
    struct gkyl_array *moms_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, moms->ncomp, moms->size);
    struct gkyl_array *fnodal_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, fnodal->ncomp, fnodal->size);
    struct gkyl_array *prim_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, prim->ncomp, prim->size);
    struct gkyl_array *prim_dev_ho = gkyl_array_new(GKYL_DOUBLE, prim->ncomp, prim->size);
    gkyl_array_copy(moms_dev, moms);
    gkyl_array_copy(fnodal_dev, fnodal);
    gkyl_pkpm_lbo_moms_advance(up_dev, &crange, &prange, moms_dev, fnodal_dev, prim_dev);
    gkyl_array_copy(prim_dev_ho, prim_dev);
    const double *prim_ho_d = prim->data, *prim_dev_d = prim_dev_ho->data;
    double max_val = 0.0, max_diff = 0.0;
    for (size_t i = 0; i < prim->size * prim->ncomp; ++i) {
      max_val = fmax(max_val, fabs(prim_ho_d[i]));
      max_diff = fmax(max_diff, fabs(prim_ho_d[i] - prim_dev_d[i]));
    }
    TEST_CHECK(max_val > 0.1);
    TEST_CHECK(max_diff <= 1e-13 * max_val);
    TEST_MSG("device differs from host by %g (largest value %g)", max_diff, max_val);
    gkyl_array_release(moms_dev);
    gkyl_array_release(fnodal_dev);
    gkyl_array_release(prim_dev);
    gkyl_array_release(prim_dev_ho);
    gkyl_pkpm_lbo_moms_release(up_dev);
    gkyl_vlasov_velocity_map_release(vel_map_dev);
  }
#endif

  gkyl_pkpm_lbo_moms_release(up);
  gkyl_dg_conf_nodal_release(conf_nodal);
  gkyl_array_release(fnodal);
  gkyl_array_release(moms);
  gkyl_array_release(fin);
  gkyl_array_release(prim);
  gkyl_array_release(coord);
  gkyl_array_release(coord_nodal);
}

static void
test_moms_1x(void)
{
  test_moms(1, false);
}

static void
test_moms_2x(void)
{
  test_moms(2, false);
}

static void
test_moms_3x(void)
{
  test_moms(3, false);
}

static void
test_moms_vmap_1x(void)
{
  test_moms(1, true);
}

static void
test_moms_vmap_2x(void)
{
  test_moms(2, true);
}

static void
test_moms_vmap_3x(void)
{
  test_moms(3, true);
}

TEST_LIST = {
  {"moms_1x", test_moms_1x},
  {"moms_2x", test_moms_2x},
  {"moms_3x", test_moms_3x},
  {"moms_vmap_1x", test_moms_vmap_1x},
  {"moms_vmap_2x", test_moms_vmap_2x},
  {"moms_vmap_3x", test_moms_vmap_3x},
  {NULL, NULL}
};

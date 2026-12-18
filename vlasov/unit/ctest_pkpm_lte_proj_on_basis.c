// Tests for the projection of an LTE on the normalized distributions of a PKPM species.
#include <math.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_conf_nodal.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_pkpm_lte.h>
#include <gkyl_pkpm_lte_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_velocity_map.h>

static void
eval_stretched_vmap(double t, const double *zc, double *restrict vp, void *ctx)
{
  double zeta_max = *(double *)ctx;
  vp[0] = zc[0] * (0.4 + 0.6 * fabs(zc[0]) / zeta_max);
}

// Node value of component comp of a test field at node q of the configuration cell idx: smooth,
// different in every cell, node and component, and within base -+ amp.
static double
node_value(int cdim, const int *idx, int q, int comp, double base, double amp)
{
  double phase = 1.3 * q + 0.7 * comp;
  for (int d = 0; d < cdim; ++d) {
    phase += 0.5 * (d + 1) * idx[d];
  }
  return base + amp * sin(phase);
}

struct lte_case {
  int cdim, nc, np;
  double mass, zeta_max;
  struct gkyl_basis cbasis, pbasis;
  struct gkyl_range crange, crange_ext, prange, prange_ext, vrange;
  struct gkyl_vlasov_velocity_map *vel_map;
  struct gkyl_array *moms_n, *rho_n, *u_n, *xi_n, *b_n; // node values
  struct gkyl_array *moms, *rho, *u, *xi, *bvar, *f_lte; // expansions
  struct gkyl_dg_conf_nodal *conf_nodal;
};

// A grid of 2^cdim configuration cells and num_vel velocity cells on [-5, 5]; the test fields are
// set at the nodes and converted to expansions. With bad_node the LTE temperature is negative at
// node 0 of the first cell.
static void
case_init(struct lte_case *s, int cdim, int num_vel, bool stretched, bool bad_node)
{
  s->cdim = cdim;
  s->mass = 1.7;
  gkyl_cart_modal_serendip(&s->cbasis, cdim, 1);
  gkyl_cart_modal_ser_hybrid(&s->pbasis, cdim, 1);
  s->nc = s->cbasis.num_basis;
  s->np = s->pbasis.num_basis;

  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    lower[d] = 0.0;
    upper[d] = 1.0;
    cells[d] = 2;
    ghost[d] = 1;
  }
  lower[cdim] = -5.0;
  upper[cdim] = 5.0;
  cells[cdim] = num_vel;
  ghost[cdim] = 0;
  struct gkyl_rect_grid conf_grid, phase_grid, vel_grid;
  gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&phase_grid, cdim + 1, lower, upper, cells);
  gkyl_rect_grid_init(&vel_grid, 1, &lower[cdim], &upper[cdim], &cells[cdim]);
  gkyl_create_grid_ranges(&conf_grid, ghost, &s->crange_ext, &s->crange);
  gkyl_create_grid_ranges(&phase_grid, ghost, &s->prange_ext, &s->prange);
  struct gkyl_range vrange_ext;
  gkyl_create_grid_ranges(&vel_grid, &ghost[cdim], &vrange_ext, &s->vrange);

  struct gkyl_basis vel_basis;
  gkyl_cart_modal_serendip(&vel_basis, 1, 2);
  s->zeta_max = 5.0;
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {
    {.eval_vmap = stretched ? eval_stretched_vmap : 0, .ctx = &s->zeta_max},
  };
  s->vel_map =
    gkyl_vlasov_velocity_map_new(&vel_grid, &s->vrange, &vel_basis, inp_vmap, false, false);

  int nc = s->nc;
  long cvol = s->crange_ext.volume;
  s->moms_n = gkyl_array_new(GKYL_DOUBLE, PKPM_PRIM_NUM_COMP * nc, cvol);
  s->rho_n = gkyl_array_new(GKYL_DOUBLE, nc, cvol);
  s->u_n = gkyl_array_new(GKYL_DOUBLE, 3 * nc, cvol);
  s->xi_n = gkyl_array_new(GKYL_DOUBLE, 3 * nc, cvol);
  s->b_n = gkyl_array_new(GKYL_DOUBLE, 3 * nc, cvol);
  s->moms = gkyl_array_new(GKYL_DOUBLE, PKPM_PRIM_NUM_COMP * nc, cvol);
  s->rho = gkyl_array_new(GKYL_DOUBLE, nc, cvol);
  s->u = gkyl_array_new(GKYL_DOUBLE, 3 * nc, cvol);
  s->xi = gkyl_array_new(GKYL_DOUBLE, 3 * nc, cvol);
  s->bvar = gkyl_array_new(GKYL_DOUBLE, 3 * nc, cvol);
  s->f_lte = gkyl_array_new(GKYL_DOUBLE, 2 * s->np, s->prange_ext.volume);
  gkyl_array_clear(s->f_lte, 0.0);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->crange_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s->crange_ext, iter.idx);
    double *mn = gkyl_array_fetch(s->moms_n, loc), *rn = gkyl_array_fetch(s->rho_n, loc);
    double *un = gkyl_array_fetch(s->u_n, loc), *xn = gkyl_array_fetch(s->xi_n, loc);
    double *bn = gkyl_array_fetch(s->b_n, loc);
    for (int q = 0; q < nc; ++q) {
      mn[PKPM_PRIM_N * nc + q] = node_value(cdim, iter.idx, q, 0, 0.6, 0.2);
      for (int i = 0; i < 3; ++i) {
        mn[(PKPM_PRIM_U + i) * nc + q] = node_value(cdim, iter.idx, q, 1 + i, 0.1, 0.8);
        un[i * nc + q] = node_value(cdim, iter.idx, q, 4 + i, -0.2, 0.5);
      }
      mn[PKPM_PRIM_VTSQ * nc + q] = node_value(cdim, iter.idx, q, 7, 1.4, 0.5);
      rn[q] = node_value(cdim, iter.idx, q, 8, 2.0, 0.6);
      xn[q] = node_value(cdim, iter.idx, q, 9, 1.1, 0.3);
      xn[nc + q] = xn[q] * xn[q];
      xn[2 * nc + q] = 0.0;
      double b[3], bmag = 0.0;
      for (int i = 0; i < 3; ++i) {
        b[i] = node_value(cdim, iter.idx, q, 10 + i, 0.3, 1.0);
        bmag += b[i] * b[i];
      }
      for (int i = 0; i < 3; ++i) {
        bn[i * nc + q] = b[i] / sqrt(bmag);
      }
    }
  }
  if (bad_node) {
    int idx0[GKYL_MAX_DIM];
    for (int d = 0; d < cdim; ++d) {
      idx0[d] = s->crange.lower[d];
    }
    double *mn = gkyl_array_fetch(s->moms_n, gkyl_range_idx(&s->crange_ext, idx0));
    mn[PKPM_PRIM_VTSQ * nc] = -0.1;
  }
  s->conf_nodal = gkyl_dg_conf_nodal_inew(&(struct gkyl_dg_conf_nodal_inp){
    .conf_basis = &s->cbasis,
    .phase_basis = &s->pbasis,
    .use_gpu = false,
  });
  gkyl_dg_conf_nodal_conf_to_modal(s->conf_nodal, &s->crange_ext, s->moms_n, s->moms);
  gkyl_dg_conf_nodal_conf_to_modal(s->conf_nodal, &s->crange_ext, s->rho_n, s->rho);
  gkyl_dg_conf_nodal_conf_to_modal(s->conf_nodal, &s->crange_ext, s->u_n, s->u);
  gkyl_dg_conf_nodal_conf_to_modal(s->conf_nodal, &s->crange_ext, s->xi_n, s->xi);
  gkyl_dg_conf_nodal_conf_to_modal(s->conf_nodal, &s->crange_ext, s->b_n, s->bvar);
}

static void
case_release(struct lte_case *s)
{
  gkyl_vlasov_velocity_map_release(s->vel_map);
  gkyl_array_release(s->moms_n);
  gkyl_array_release(s->rho_n);
  gkyl_array_release(s->u_n);
  gkyl_array_release(s->xi_n);
  gkyl_array_release(s->b_n);
  gkyl_array_release(s->moms);
  gkyl_array_release(s->rho);
  gkyl_array_release(s->u);
  gkyl_array_release(s->xi);
  gkyl_array_release(s->bvar);
  gkyl_array_release(s->f_lte);
  gkyl_dg_conf_nodal_release(s->conf_nodal);
}

static struct gkyl_pkpm_lte_proj_on_basis *
case_updater(const struct lte_case *s, int num_quad, bool use_gpu)
{
  return gkyl_pkpm_lte_proj_on_basis_inew(&(struct gkyl_pkpm_lte_proj_on_basis_inp){
    .conf_basis = &s->cbasis,
    .phase_basis = &s->pbasis,
    .vel_map = s->vel_map,
    .vel_range = &s->vrange,
    .mass = s->mass,
    .num_quad = num_quad,
    .use_gpu = use_gpu,
  });
}

// At every node the nodal form of [F, G] is that of the Maxwellian in w with the normalized
// moments of the node values, projected by gkyl_pkpm_lte_proj and times the Jacobian (zero where
// the temperature is not positive).
static void
check_nodes(int cdim, bool stretched, bool bad_node)
{
  int num_vel = 8, num_quad = gkyl_gauss_max;
  struct lte_case s;
  case_init(&s, cdim, num_vel, stretched, bad_node);
  struct gkyl_pkpm_lte_proj_on_basis *up = case_updater(&s, num_quad, false);
  gkyl_pkpm_lte_proj_on_basis_advance(
    up, &s.crange, &s.prange, s.moms, s.rho, s.u, s.xi, s.bvar, s.f_lte
  );

  struct gkyl_array *f_nodal = gkyl_array_new(GKYL_DOUBLE, 2 * s.np, s.prange_ext.volume);
  gkyl_dg_conf_nodal_phase_to_nodal(s.conf_nodal, &s.prange, s.f_lte, f_nodal);
  gkyl_pkpm_lte *ref = gkyl_pkpm_lte_inew(&(struct gkyl_pkpm_lte_inp){
    .vel_map = s.vel_map,
    .vel_range = &s.vrange,
    .num_quad = num_quad,
    .eps = 1.0e-14,
    .max_iter = 0,
  });
  struct gkyl_array *f_ref = gkyl_array_new(GKYL_DOUBLE, PKPM_NUM_VEL_MODES, s.vrange.volume);

  int nc = s.nc, np = s.np;
  double worst = 0.0, scale = 0.0;
  int idx[GKYL_MAX_DIM];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.crange);
  while (gkyl_range_iter_next(&iter)) {
    long cloc = gkyl_range_idx(&s.crange_ext, iter.idx);
    const double *mn = gkyl_array_cfetch(s.moms_n, cloc), *rn = gkyl_array_cfetch(s.rho_n, cloc);
    const double *un = gkyl_array_cfetch(s.u_n, cloc), *xn = gkyl_array_cfetch(s.xi_n, cloc);
    const double *bn = gkyl_array_cfetch(s.b_n, cloc);
    for (int q = 0; q < nc; ++q) {
      double du_par = 0.0;
      for (int i = 0; i < 3; ++i) {
        du_par += (mn[(PKPM_PRIM_U + i) * nc + q] - un[i * nc + q]) * bn[i * nc + q];
      }
      double vt = mn[PKPM_PRIM_VTSQ * nc + q];
      double norm[3] = {
        mn[PKPM_PRIM_N * nc + q] / (rn[q] / s.mass), du_par / xn[q], vt / (xn[q] * xn[q])
      };
      bool admissible = vt > 0.0;
      if (admissible) {
        gkyl_pkpm_lte_proj(ref, norm, f_ref);
      }
      for (int d = 0; d < cdim; ++d) {
        idx[d] = iter.idx[d];
      }
      for (int v = s.vrange.lower[0]; v <= s.vrange.upper[0]; ++v) {
        idx[cdim] = v;
        long vloc = gkyl_range_idx(&s.vrange, &v);
        double jacob = ((const double *)gkyl_array_cfetch(s.vel_map->jacob_vel, vloc))[0];
        const double *fr = gkyl_array_cfetch(f_ref, vloc);
        const double *fn = gkyl_array_cfetch(f_nodal, gkyl_range_idx(&s.prange_ext, idx));
        for (int j = 0; j < PKPM_NUM_VEL_MODES; ++j) {
          double got_f = fn[q * PKPM_NUM_VEL_MODES + j];
          double got_g = fn[np + q * PKPM_NUM_VEL_MODES + j];
          // zero at an inadmissible node, to round-off from the other nodes of the cell
          double want_f = admissible ? jacob * fr[j] : 0.0, want_g = norm[2] * want_f;
          worst = fmax(worst, fmax(fabs(got_f - want_f), fabs(got_g - want_g)));
          scale = fmax(scale, fabs(want_f));
        }
      }
    }
  }
  TEST_CHECK(worst <= 1.0e-14 * scale);
  TEST_MSG("cdim %d stretched %d: worst %.3e of %.3e", cdim, stretched, worst, scale);

  gkyl_array_release(f_ref);
  gkyl_array_release(f_nodal);
  gkyl_pkpm_lte_release(ref);
  gkyl_pkpm_lte_proj_on_basis_release(up);
  case_release(&s);
}

void
test_nodes_1x()
{
  check_nodes(1, false, false);
  check_nodes(1, true, true);
}

void
test_nodes_2x()
{
  check_nodes(2, false, true);
  check_nodes(2, true, false);
}

void
test_nodes_3x()
{
  check_nodes(3, false, false);
  check_nodes(3, true, true);
}

#ifdef GKYL_HAVE_CUDA

// The device projection is the host one to round-off.
static void
check_dev(int cdim)
{
  struct lte_case s;
  case_init(&s, cdim, 8, true, true);
  struct gkyl_pkpm_lte_proj_on_basis *up_ho = case_updater(&s, gkyl_gauss_max, false);
  gkyl_pkpm_lte_proj_on_basis_advance(
    up_ho, &s.crange, &s.prange, s.moms, s.rho, s.u, s.xi, s.bvar, s.f_lte
  );

  // the device updater takes the same velocity map made on the device
  struct gkyl_vlasov_velocity_map *vel_map_ho = s.vel_map;
  struct gkyl_basis vel_basis;
  gkyl_cart_modal_serendip(&vel_basis, 1, 2);
  double vlo = -5.0, vup = 5.0;
  int vcells = 8;
  struct gkyl_rect_grid vel_grid;
  gkyl_rect_grid_init(&vel_grid, 1, &vlo, &vup, &vcells);
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {
    {.eval_vmap = eval_stretched_vmap, .ctx = &s.zeta_max},
  };
  struct gkyl_vlasov_velocity_map *vel_map_dev =
    gkyl_vlasov_velocity_map_new(&vel_grid, &s.vrange, &vel_basis, inp_vmap, false, true);
  s.vel_map = vel_map_dev;
  struct gkyl_pkpm_lte_proj_on_basis *up_dev = case_updater(&s, gkyl_gauss_max, true);
  s.vel_map = vel_map_ho;

  long cvol = s.crange_ext.volume;
  struct gkyl_array *moms = gkyl_array_cu_dev_new(GKYL_DOUBLE, s.moms->ncomp, cvol);
  struct gkyl_array *rho = gkyl_array_cu_dev_new(GKYL_DOUBLE, s.rho->ncomp, cvol);
  struct gkyl_array *u = gkyl_array_cu_dev_new(GKYL_DOUBLE, s.u->ncomp, cvol);
  struct gkyl_array *xi = gkyl_array_cu_dev_new(GKYL_DOUBLE, s.xi->ncomp, cvol);
  struct gkyl_array *bvar = gkyl_array_cu_dev_new(GKYL_DOUBLE, s.bvar->ncomp, cvol);
  struct gkyl_array *f_dev =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, s.f_lte->ncomp, s.prange_ext.volume);
  struct gkyl_array *f_back = gkyl_array_new(GKYL_DOUBLE, s.f_lte->ncomp, s.prange_ext.volume);
  gkyl_array_copy(moms, s.moms);
  gkyl_array_copy(rho, s.rho);
  gkyl_array_copy(u, s.u);
  gkyl_array_copy(xi, s.xi);
  gkyl_array_copy(bvar, s.bvar);
  gkyl_array_clear(f_dev, 0.0);
  gkyl_pkpm_lte_proj_on_basis_advance(up_dev, &s.crange, &s.prange, moms, rho, u, xi, bvar, f_dev);
  gkyl_array_copy(f_back, f_dev);

  double worst = 0.0, scale = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.prange);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.prange_ext, iter.idx);
    const double *a = gkyl_array_cfetch(s.f_lte, loc), *b = gkyl_array_cfetch(f_back, loc);
    for (int k = 0; k < s.f_lte->ncomp; ++k) {
      worst = fmax(worst, fabs(a[k] - b[k]));
      scale = fmax(scale, fabs(a[k]));
    }
  }
  TEST_CHECK(worst <= 1.0e-14 * scale);
  TEST_MSG("cdim %d: device - host %.3e of %.3e", cdim, worst, scale);

  gkyl_array_release(moms);
  gkyl_array_release(rho);
  gkyl_array_release(u);
  gkyl_array_release(xi);
  gkyl_array_release(bvar);
  gkyl_array_release(f_dev);
  gkyl_array_release(f_back);
  gkyl_vlasov_velocity_map_release(vel_map_dev);
  gkyl_pkpm_lte_proj_on_basis_release(up_ho);
  gkyl_pkpm_lte_proj_on_basis_release(up_dev);
  case_release(&s);
}

void
test_dev()
{
  check_dev(1);
  check_dev(2);
  check_dev(3);
}

#endif

TEST_LIST = {
  {"nodes_1x", test_nodes_1x},
  {"nodes_2x", test_nodes_2x},
  {"nodes_3x", test_nodes_3x},
#ifdef GKYL_HAVE_CUDA
  {"dev", test_dev},
#endif
  {NULL, NULL}
};

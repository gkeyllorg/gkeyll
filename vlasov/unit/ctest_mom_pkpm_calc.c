// Test actual computation of PKPM moments via gkyl_mom_calc.
//
// The PKPM distribution f is the eight blocks [F, G, M0_perp (x, y, z), N_perp (x, y, z)]
// (each with num_basis components). The non-diagnostic moment kernel produces
//   out = [M0, M2, M0_G, M1, M3, M1_G, mu (3), m1 (3), m2 (3), n0 (3)]   (mass weighted)
// where
//   M0      = mass * \int F dvpar
//   M2      = mass * \int vpar^2 F dvpar
//   M0_G    = mass * \int G dvpar
//   M1      = mass * \int vpar F dvpar
//   M3      = mass * \int vpar^3 F dvpar
//   M1_G    = mass * \int vpar G dvpar
//   mu      = mass * \int M0_perp dvpar
//   m1, m2  = mass * \int vpar M0_perp dvpar, mass * \int vpar^2 M0_perp dvpar
//   n0      = mass * \int N_perp dvpar
//
// We project a distribution that is constant in velocity:
//   F = a,  G = b,  M0_perp = (c_x, c_y, c_z), N_perp = (d_x, d_y, d_z)
// over a symmetric velocity domain [-V, V] (so M1 = 0), and check the
// resulting moments against the exact analytic integrals.
#include <acutest.h>

#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_pkpm.h>
#include <gkyl_mom_type.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_velocity_map.h>

// Velocity grid, range and map of a moment test (the identity map without a function).
struct test_vel_map {
  struct gkyl_rect_grid grid;
  struct gkyl_range range, range_ext;
  struct gkyl_basis basis;
  struct gkyl_vlasov_velocity_map *map;
};

static void
test_vel_map_init(struct test_vel_map *vm, double lower, double upper, int cells, evalf_t func)
{
  gkyl_rect_grid_init(&vm->grid, 1, &lower, &upper, &cells);
  int ghost[] = {0};
  gkyl_create_grid_ranges(&vm->grid, ghost, &vm->range_ext, &vm->range);
  gkyl_cart_modal_serendip(&vm->basis, 1, 2);
  struct gkyl_vlasov_velocity_map_inp inp[GKYL_MAX_CDIM] = {{.eval_vmap = func}};
  vm->map = gkyl_vlasov_velocity_map_new(&vm->grid, &vm->range, &vm->basis, inp, false, false);
}

static const double AVAL = 0.75; // F amplitude
static const double BVAL = 0.40; // G amplitude
static const double CVAL[3] = {0.3, -0.2, 0.15}; // M0_perp amplitudes

static void
eval_distf(double t, const double *xn, double *restrict fout, void *ctx)
{
  // Eight blocks, constant in velocity: F, G, M0_perp, N_perp.
  fout[0] = AVAL;
  fout[1] = BVAL;
  for (int i = 0; i < 3; ++i) {
    fout[2 + i] = CVAL[i];
    fout[5 + i] = 10.0 * (i + 1);
  }
}

static struct gkyl_array *
mkarr(long nc, long size)
{
  return gkyl_array_new(GKYL_DOUBLE, nc, size);
}

void
test_mom_pkpm_calc_1x1v_p1()
{
  int poly_order = 1;
  double mass = 1.5;
  double lower[] = {-2.0, -3.0}, upper[] = {2.0, 3.0};
  int cells[] = {4, 8};
  int cdim = 1, vdim = 1;
  int pdim = cdim + vdim;

  double Vlo = lower[1], Vhi = upper[1];
  double Lv = Vhi - Vlo;

  double confLower[] = {lower[0]}, confUpper[] = {upper[0]};
  int confCells[] = {cells[0]};

  struct gkyl_rect_grid grid, confGrid;
  gkyl_rect_grid_init(&grid, pdim, lower, upper, cells);
  gkyl_rect_grid_init(&confGrid, cdim, confLower, confUpper, confCells);

  // PKPM p1 uses hybrid phase basis (p=2 in velocity space).
  struct gkyl_basis basis, confBasis;
  gkyl_cart_modal_tensor_hybrid(&basis, cdim, vdim);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  int confGhost[] = {1};
  struct gkyl_range confLocal, confLocal_ext;
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int ghost[] = {confGhost[0], 0};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // Distribution function: eight blocks of num_basis components.
  gkyl_proj_on_basis *proj =
    gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, 8, eval_distf, NULL);
  struct gkyl_array *distf = mkarr(8 * basis.num_basis, local_ext.volume);
  gkyl_proj_on_basis_advance(proj, 0.0, &local, distf);

  struct test_vel_map vm;
  test_vel_map_init(&vm, lower[1], upper[1], cells[1], 0);

  struct gkyl_mom_type *mt = gkyl_mom_pkpm_inew(&(struct gkyl_mom_pkpm_inp){
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .vel_range = &vm.range,
    .vel_map = vm.map,
    .mass = mass,
    .is_diag = false,
    .use_gpu = false,
  });
  TEST_CHECK(mt->num_mom == 18);
  gkyl_mom_calc *mcalc = gkyl_mom_calc_new(&grid, mt, false);

  struct gkyl_array *mom = mkarr(mt->num_mom * confBasis.num_basis, confLocal_ext.volume);
  gkyl_mom_calc_advance(mcalc, &local, &confLocal, distf, mom);

  // Exact expectations (cell-average component, index 0 of each moment block;
  // recall the orthonormal cell-average basis is 1/sqrt(2^cdim) = 1/sqrt(2)).
  double sqrt2 = sqrt(2.0);
  double rho_exp = mass * AVAL * Lv; // \int a dv
  double ppar_exp = mass * AVAL * (Vhi * Vhi * Vhi - Vlo * Vlo * Vlo) / 3.0; // \int v^2 a dv
  double pperp_exp = mass * BVAL * Lv; // \int b dv
  double m1_exp = 0.0; // symmetric => 0

  // moment block layout: [M0(2), M2(2), M0_G(2), M1(2), M3(2), M1_G(2), mu(3 x 2), m1(3 x 2),
  // m2(3 x 2), n0(3 x 2)] per conf cell (rho, ppar, pperp and m1 below are M0, M2, M0_G and M1).
  for (int i = 1; i <= cells[0]; ++i) {
    int cidx[] = {i};
    long lidx = gkyl_range_idx(&confLocal, cidx);
    double *m = gkyl_array_fetch(mom, lidx);
    // cell-average physical value = m[block*2 + 0]/sqrt(2) for p1 1D conf basis.
    double rho = m[0] / sqrt2;
    double ppar = m[2] / sqrt2;
    double pperp = m[4] / sqrt2;
    double m1 = m[6] / sqrt2;
    TEST_CHECK(gkyl_compare(rho_exp, rho, 1e-12));
    TEST_CHECK(gkyl_compare(ppar_exp, ppar, 1e-12));
    TEST_CHECK(gkyl_compare(pperp_exp, pperp, 1e-12));
    TEST_CHECK(gkyl_compare(m1_exp, m1, 1e-12));
    for (int c = 0; c < 3; ++c) {
      TEST_CHECK(gkyl_compare(mass * CVAL[c] * Lv, m[12 + 2 * c] / sqrt2, 1e-12));
      TEST_CHECK(gkyl_compare(0.0, m[12 + 2 * c + 1], 1e-12));
      TEST_CHECK(gkyl_compare(0.0, m[18 + 2 * c] / sqrt2, 1e-12)); // symmetric
      TEST_CHECK(gkyl_compare(mass * CVAL[c] * (Vhi * Vhi * Vhi - Vlo * Vlo * Vlo) / 3.0, m[24 + 2 * c] / sqrt2, 1e-12));
      TEST_CHECK(gkyl_compare(mass * 10.0 * (c + 1) * Lv, m[30 + 2 * c] / sqrt2, 1e-12));
    }
    // x-slope (component 1 of each block) should be ~0 for uniform profile.
    TEST_CHECK(gkyl_compare(0.0, m[1], 1e-12));
    TEST_CHECK(gkyl_compare(0.0, m[5], 1e-12));
  }

  gkyl_array_release(mom);
  gkyl_array_release(distf);
  gkyl_mom_calc_release(mcalc);
  gkyl_mom_type_release(mt);
  gkyl_vlasov_velocity_map_release(vm.map);
  gkyl_proj_on_basis_release(proj);
}

// The stored distributions on a mapped velocity grid: the Jacobian of the continuous
// piecewise-linear map times distributions that are polynomials of the physical w,
//   F = a0 + a1 w + a2 w^2,  G = b0 + b1 w,  M0_perp = c (1 + w),  N_perp = d,
// which the p=2 basis holds exactly in every cell. The moments are the exact integrals over
// the physical extent [-V, V].
static const double V_LIN = 1.5, V_MAX = 6.0; // the map w = V_LIN z + (V_MAX - V_LIN) z |z|
static const double A_POLY[3] = {0.75, -0.2, 0.05};
static const double B_POLY[2] = {0.40, 0.1};

static void
eval_vmap(double t, const double *zc, double *restrict vp, void *ctx)
{
  vp[0] = V_LIN * zc[0] + (V_MAX - V_LIN) * zc[0] * fabs(zc[0]);
}

static void
eval_distf_poly(double t, const double *xn, double *restrict fout, void *ctx)
{
  double w = xn[1];
  fout[0] = A_POLY[0] + A_POLY[1] * w + A_POLY[2] * w * w;
  fout[1] = B_POLY[0] + B_POLY[1] * w;
  for (int i = 0; i < 3; ++i) {
    fout[2 + i] = CVAL[i] * (1.0 + w);
    fout[5 + i] = 10.0 * (i + 1);
  }
}

// Computational to physical coordinates of the projection: the velocity map in w.
static void
c2p_vmap(const double *xc, double *xp, void *ctx)
{
  const struct gkyl_vlasov_velocity_map *map = ctx;
  double wp;
  gkyl_vlasov_velocity_map_eval_c2p(map, &xc[1], &wp);
  xp[0] = xc[0];
  xp[1] = wp;
}

void
test_mom_pkpm_calc_vmap_1x1v_p1()
{
  int poly_order = 1;
  double mass = 1.5;
  double lower[] = {-2.0, -1.0}, upper[] = {2.0, 1.0};
  int cells[] = {4, 8};
  int cdim = 1, vdim = 1;
  int pdim = cdim + vdim;

  double confLower[] = {lower[0]}, confUpper[] = {upper[0]};
  int confCells[] = {cells[0]};

  struct gkyl_rect_grid grid, confGrid;
  gkyl_rect_grid_init(&grid, pdim, lower, upper, cells);
  gkyl_rect_grid_init(&confGrid, cdim, confLower, confUpper, confCells);

  struct gkyl_basis basis, confBasis;
  gkyl_cart_modal_tensor_hybrid(&basis, cdim, vdim);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  int confGhost[] = {1};
  struct gkyl_range confLocal, confLocal_ext;
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int ghost[] = {confGhost[0], 0};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct test_vel_map vm;
  test_vel_map_init(&vm, lower[1], upper[1], cells[1], eval_vmap);
  TEST_CHECK(!vm.map->is_identity);
  TEST_CHECK(vm.map->rep == GKYL_VLASOV_VMAP_C0_LINEAR);

  // The distributions at the physical w of the map, then times the Jacobian of the velocity cell.
  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &grid,
    .basis = &basis,
    .num_quad = 4,
    .num_ret_vals = 8,
    .eval = eval_distf_poly,
    .c2p_func = c2p_vmap,
    .c2p_func_ctx = vm.map,
  });
  struct gkyl_array *distf = mkarr(8 * basis.num_basis, local_ext.volume);
  gkyl_proj_on_basis_advance(proj, 0.0, &local, distf);
  double jacob_min = 1.0e30, jacob_max = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    const double *jacob_vel = gkyl_array_cfetch(vm.map->jacob_vel, gkyl_range_idx(&vm.range, &iter.idx[cdim]));
    double *distf_d = gkyl_array_fetch(distf, gkyl_range_idx(&local, iter.idx));
    for (int k = 0; k < 8 * basis.num_basis; ++k) {
      distf_d[k] *= jacob_vel[0];
    }
    jacob_min = fmin(jacob_min, jacob_vel[0]);
    jacob_max = fmax(jacob_max, jacob_vel[0]);
  }
  TEST_CHECK(jacob_max > 3.0 * jacob_min); // the cells differ in width

  struct gkyl_mom_type *mt = gkyl_mom_pkpm_inew(&(struct gkyl_mom_pkpm_inp){
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .vel_range = &vm.range,
    .vel_map = vm.map,
    .mass = mass,
    .is_diag = false,
    .use_gpu = false,
  });
  gkyl_mom_calc *mcalc = gkyl_mom_calc_new(&grid, mt, false);
  struct gkyl_array *mom = mkarr(mt->num_mom * confBasis.num_basis, confLocal_ext.volume);
  gkyl_mom_calc_advance(mcalc, &local, &confLocal, distf, mom);

  // int_{-V}^{V} w^k dw for k = 0..5
  double V = V_MAX, wk[6];
  for (int k = 0; k < 6; ++k) {
    wk[k] = (k % 2 == 0) ? 2.0 * pow(V, k + 1) / (k + 1) : 0.0;
  }
  double sqrt2 = sqrt(2.0);
  double m0_exp = mass * (A_POLY[0] * wk[0] + A_POLY[2] * wk[2]);
  double m1_exp = mass * A_POLY[1] * wk[2];
  double m2_exp = mass * (A_POLY[0] * wk[2] + A_POLY[2] * wk[4]);
  double m3_exp = mass * A_POLY[1] * wk[4];
  double m0g_exp = mass * B_POLY[0] * wk[0];
  double m1g_exp = mass * B_POLY[1] * wk[2];
  for (int i = 1; i <= cells[0]; ++i) {
    int cidx[] = {i};
    const double *m = gkyl_array_cfetch(mom, gkyl_range_idx(&confLocal, cidx));
    TEST_CHECK(gkyl_compare(m0_exp, m[0] / sqrt2, 1e-12));
    TEST_CHECK(gkyl_compare(m2_exp, m[2] / sqrt2, 1e-12));
    TEST_CHECK(gkyl_compare(m0g_exp, m[4] / sqrt2, 1e-12));
    TEST_CHECK(gkyl_compare(m1_exp, m[6] / sqrt2, 1e-12));
    TEST_CHECK(gkyl_compare(m3_exp, m[8] / sqrt2, 1e-12));
    TEST_CHECK(gkyl_compare(m1g_exp, m[10] / sqrt2, 1e-12));
    for (int c = 0; c < 3; ++c) {
      TEST_CHECK(gkyl_compare(mass * CVAL[c] * wk[0], m[12 + 2 * c] / sqrt2, 1e-12)); // int M0_perp
      TEST_CHECK(gkyl_compare(mass * CVAL[c] * wk[2], m[18 + 2 * c] / sqrt2, 1e-12)); // int w M0_perp
      TEST_CHECK(gkyl_compare(mass * CVAL[c] * wk[2], m[24 + 2 * c] / sqrt2, 1e-12)); // int w^2 M0_perp
      TEST_CHECK(gkyl_compare(mass * 10.0 * (c + 1) * wk[0], m[30 + 2 * c] / sqrt2, 1e-12)); // int N_perp
    }
  }

  gkyl_array_release(mom);
  gkyl_array_release(distf);
  gkyl_mom_calc_release(mcalc);
  gkyl_mom_type_release(mt);
  gkyl_vlasov_velocity_map_release(vm.map);
  gkyl_proj_on_basis_release(proj);
}

TEST_LIST = {
  {"mom_pkpm_calc_1x1v_p1", test_mom_pkpm_calc_1x1v_p1},
  {"mom_pkpm_calc_vmap_1x1v_p1", test_mom_pkpm_calc_vmap_1x1v_p1},
  {NULL, NULL},
};

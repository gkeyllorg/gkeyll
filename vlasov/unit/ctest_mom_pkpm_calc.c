// Test actual computation of PKPM moments via gkyl_mom_calc.
//
// The PKPM distribution f is the eight blocks [F, G, M0_perp (x, y, z), N_perp (x, y, z)]
// (each with num_basis components). The moment kernels of the update produce (mass weighted)
//   constraint set: out = [M0, M2, M0_G, M1, mu (3)]
//   update set:     out = [M0, M2, M0_G, M1, mu (3), M3, M1_G, m1 (3), m2/2 + n0 (3)]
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

// Velocity grid, range and map of a moment test (the identity map without a function), with
// its arrays on the device if use_gpu.
struct test_vel_map {
  struct gkyl_rect_grid grid;
  struct gkyl_range range, range_ext;
  struct gkyl_basis basis;
  struct gkyl_vlasov_velocity_map *map;
};

static void
test_vel_map_init(
  struct test_vel_map *vm, double lower, double upper, int cells, evalf_t func, bool use_gpu
)
{
  gkyl_rect_grid_init(&vm->grid, 1, &lower, &upper, &cells);
  int ghost[] = {0};
  gkyl_create_grid_ranges(&vm->grid, ghost, &vm->range_ext, &vm->range);
  gkyl_cart_modal_serendip(&vm->basis, 1, 2);
  struct gkyl_vlasov_velocity_map_inp inp[GKYL_MAX_CDIM] = {{.eval_vmap = func}};
  vm->map = gkyl_vlasov_velocity_map_new(&vm->grid, &vm->range, &vm->basis, inp, false, use_gpu);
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

// The moments of the set mom_set (num_mom of them) of the distributions distf.
static struct gkyl_array *
calc_mom_set(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *conf_basis,
  const struct gkyl_basis *phase_basis, const struct test_vel_map *vm, double mass,
  enum gkyl_mom_pkpm_set mom_set, int num_mom, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_range *conf_range_ext,
  const struct gkyl_array *distf
)
{
  struct gkyl_mom_type *momt = gkyl_mom_pkpm_inew(&(struct gkyl_mom_pkpm_inp){
    .conf_basis = conf_basis,
    .phase_basis = phase_basis,
    .vel_range = &vm->range,
    .vel_map = vm->map,
    .mass = mass,
    .mom_set = mom_set,
    .use_gpu = false,
  });
  TEST_CHECK(momt->num_mom == num_mom);
  gkyl_mom_calc *mcalc = gkyl_mom_calc_new(grid, momt, false);
  struct gkyl_array *mom = mkarr(momt->num_mom * conf_basis->num_basis, conf_range_ext->volume);
  gkyl_mom_calc_advance(mcalc, phase_range, conf_range, distf, mom);
  gkyl_mom_calc_release(mcalc);
  gkyl_mom_type_release(momt);
  return mom;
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
  gkyl_cart_modal_ser_hybrid(&basis, cdim, vdim);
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
  test_vel_map_init(&vm, lower[1], upper[1], cells[1], 0, false);

  struct gkyl_array *mom_cons = calc_mom_set(
    &grid, &confBasis, &basis, &vm, mass, GKYL_MOM_PKPM_CONSTRAINT, 7, &local, &confLocal,
    &confLocal_ext, distf
  );
  struct gkyl_array *mom_upd = calc_mom_set(
    &grid, &confBasis, &basis, &vm, mass, GKYL_MOM_PKPM_UPDATE, 15, &local, &confLocal,
    &confLocal_ext, distf
  );

  // Exact expectations (cell-average component, index 0 of each moment block;
  // recall the orthonormal cell-average basis is 1/sqrt(2^cdim) = 1/sqrt(2)).
  double sqrt2 = sqrt(2.0);
  double rho_exp = mass * AVAL * Lv; // \int a dv
  double ppar_exp = mass * AVAL * (Vhi * Vhi * Vhi - Vlo * Vlo * Vlo) / 3.0; // \int v^2 a dv
  double pperp_exp = mass * BVAL * Lv; // \int b dv
  double m1_exp = 0.0; // symmetric => 0

  // moment block layouts per conf cell: constraint [M0(2), M2(2), M0_G(2), M1(2), mu(3 x 2)]
  // (rho, ppar, pperp and m1 below are M0, M2, M0_G and M1); the update set adds the flux
  // moments [M3(2), M1_G(2), m1(3 x 2), m2/2 + n0 (3 x 2)] after them.
  double w2_exp = (Vhi * Vhi * Vhi - Vlo * Vlo * Vlo) / 3.0; // \int v^2 dv
  for (int i = 1; i <= cells[0]; ++i) {
    int cidx[] = {i};
    long lidx = gkyl_range_idx(&confLocal, cidx);
    const double *m = gkyl_array_cfetch(mom_cons, lidx);
    // the update set repeats the constraint moments (to round-off: another kernel), then holds
    // the flux moments
    const double *mu = gkyl_array_cfetch(mom_upd, lidx);
    const double *mf = mu + 7 * confBasis.num_basis;
    for (int k = 0; k < 7 * confBasis.num_basis; ++k) {
      TEST_CHECK(fabs(mu[k] - m[k]) <= 1e-14 * fabs(m[0]));
    }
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
      TEST_CHECK(gkyl_compare(mass * CVAL[c] * Lv, m[8 + 2 * c] / sqrt2, 1e-12));
      TEST_CHECK(gkyl_compare(0.0, m[8 + 2 * c + 1], 1e-12));
      TEST_CHECK(gkyl_compare(0.0, mf[4 + 2 * c] / sqrt2, 1e-12)); // symmetric
      TEST_CHECK(gkyl_compare(
        mass * (0.5 * CVAL[c] * w2_exp + 10.0 * (c + 1) * Lv), mf[10 + 2 * c] / sqrt2, 1e-12
      ));
    }
    // M3 and M1_G of the even distributions vanish.
    TEST_CHECK(gkyl_compare(0.0, mf[0], 1e-12));
    TEST_CHECK(gkyl_compare(0.0, mf[2], 1e-12));
    // x-slope (component 1 of each block) should be ~0 for uniform profile.
    TEST_CHECK(gkyl_compare(0.0, m[1], 1e-12));
    TEST_CHECK(gkyl_compare(0.0, m[5], 1e-12));
  }

  gkyl_array_release(mom_cons);
  gkyl_array_release(mom_upd);
  gkyl_array_release(distf);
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
  gkyl_cart_modal_ser_hybrid(&basis, cdim, vdim);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  int confGhost[] = {1};
  struct gkyl_range confLocal, confLocal_ext;
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int ghost[] = {confGhost[0], 0};
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct test_vel_map vm;
  test_vel_map_init(&vm, lower[1], upper[1], cells[1], eval_vmap, false);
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
    const double *jacob_vel =
      gkyl_array_cfetch(vm.map->jacob_vel, gkyl_range_idx(&vm.range, &iter.idx[cdim]));
    double *distf_d = gkyl_array_fetch(distf, gkyl_range_idx(&local, iter.idx));
    for (int k = 0; k < 8 * basis.num_basis; ++k) {
      distf_d[k] *= jacob_vel[0];
    }
    jacob_min = fmin(jacob_min, jacob_vel[0]);
    jacob_max = fmax(jacob_max, jacob_vel[0]);
  }
  TEST_CHECK(jacob_max > 3.0 * jacob_min); // the cells differ in width

  struct gkyl_array *mom_cons = calc_mom_set(
    &grid, &confBasis, &basis, &vm, mass, GKYL_MOM_PKPM_CONSTRAINT, 7, &local, &confLocal,
    &confLocal_ext, distf
  );
  struct gkyl_array *mom_upd = calc_mom_set(
    &grid, &confBasis, &basis, &vm, mass, GKYL_MOM_PKPM_UPDATE, 15, &local, &confLocal,
    &confLocal_ext, distf
  );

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
    const double *m = gkyl_array_cfetch(mom_cons, gkyl_range_idx(&confLocal, cidx));
    // the update set repeats the constraint moments (to round-off: another kernel), then holds
    // the flux moments
    const double *mu = gkyl_array_cfetch(mom_upd, gkyl_range_idx(&confLocal, cidx));
    const double *mf = mu + 7 * confBasis.num_basis;
    for (int k = 0; k < 7 * confBasis.num_basis; ++k) {
      TEST_CHECK(fabs(mu[k] - m[k]) <= 1e-14 * fabs(m[0]));
    }
    TEST_CHECK(gkyl_compare(m0_exp, m[0] / sqrt2, 1e-12));
    TEST_CHECK(gkyl_compare(m2_exp, m[2] / sqrt2, 1e-12));
    TEST_CHECK(gkyl_compare(m0g_exp, m[4] / sqrt2, 1e-12));
    TEST_CHECK(gkyl_compare(m1_exp, m[6] / sqrt2, 1e-12));
    TEST_CHECK(gkyl_compare(m3_exp, mf[0] / sqrt2, 1e-12));
    TEST_CHECK(gkyl_compare(m1g_exp, mf[2] / sqrt2, 1e-12));
    for (int c = 0; c < 3; ++c) {
      TEST_CHECK(gkyl_compare(mass * CVAL[c] * wk[0], m[8 + 2 * c] / sqrt2, 1e-12)); // int M0_perp
      TEST_CHECK(gkyl_compare(mass * CVAL[c] * wk[2], mf[4 + 2 * c] / sqrt2, 1e-12)
      ); // int w M0_perp
      // int (w^2/2) M0_perp + int N_perp
      TEST_CHECK(gkyl_compare(
        mass * (0.5 * CVAL[c] * wk[2] + 10.0 * (c + 1) * wk[0]), mf[10 + 2 * c] / sqrt2, 1e-12
      ));
    }
  }

  gkyl_array_release(mom_cons);
  gkyl_array_release(mom_upd);
  gkyl_array_release(distf);
  gkyl_vlasov_velocity_map_release(vm.map);
  gkyl_proj_on_basis_release(proj);
}

#ifdef GKYL_HAVE_CUDA

// The moments of every set on the device against those of the host, for a (cdim)x1v species on
// a mapped velocity grid: distributions with a different value in every coefficient of every
// cell, so that every term of the kernels is exercised.
static void
test_mom_pkpm_calc_cu(int cdim)
{
  int poly_order = 1, vdim = 1, pdim = cdim + vdim;
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM];
  int conf_cells[3] = {4, 3, 2};
  for (int d = 0; d < cdim; ++d) {
    lower[d] = -2.0;
    upper[d] = 2.0;
    cells[d] = conf_cells[d];
    ghost[d] = 1;
  }
  lower[cdim] = -1.0;
  upper[cdim] = 1.0;
  cells[cdim] = 8;
  ghost[cdim] = 0;

  struct gkyl_rect_grid grid, conf_grid;
  gkyl_rect_grid_init(&grid, pdim, lower, upper, cells);
  gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, cells);
  struct gkyl_basis basis, conf_basis;
  gkyl_cart_modal_ser_hybrid(&basis, cdim, vdim);
  gkyl_cart_modal_serendip(&conf_basis, cdim, poly_order);
  struct gkyl_range conf_local, conf_local_ext, local, local_ext;
  gkyl_create_grid_ranges(&conf_grid, ghost, &conf_local_ext, &conf_local);
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct test_vel_map vm_ho, vm_dev;
  test_vel_map_init(&vm_ho, lower[cdim], upper[cdim], cells[cdim], eval_vmap, false);
  test_vel_map_init(&vm_dev, lower[cdim], upper[cdim], cells[cdim], eval_vmap, true);

  int num_comp = 8 * basis.num_basis;
  struct gkyl_array *distf_ho = mkarr(num_comp, local_ext.volume);
  struct gkyl_array *distf_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, num_comp, local_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    double *distf_d = gkyl_array_fetch(distf_ho, loc);
    for (int k = 0; k < num_comp; ++k) {
      distf_d[k] = sin(0.7 * k + 1.3 * loc) + 0.25 * cos(0.11 * k * loc);
    }
  }
  gkyl_array_copy(distf_dev, distf_ho);

  enum gkyl_mom_pkpm_set mom_sets[3] = {
    GKYL_MOM_PKPM_CONSTRAINT, GKYL_MOM_PKPM_UPDATE, GKYL_MOM_PKPM_DIAG
  };
  int num_mom[3] = {7, 15, 8};
  for (int i = 0; i < 3; ++i) {
    struct gkyl_array *mom_ho = calc_mom_set(
      &grid, &conf_basis, &basis, &vm_ho, 1.5, mom_sets[i], num_mom[i], &local, &conf_local,
      &conf_local_ext, distf_ho
    );

    struct gkyl_mom_type *momt_dev = gkyl_mom_pkpm_inew(&(struct gkyl_mom_pkpm_inp){
      .conf_basis = &conf_basis,
      .phase_basis = &basis,
      .vel_range = &vm_dev.range,
      .vel_map = vm_dev.map,
      .mass = 1.5,
      .mom_set = mom_sets[i],
      .use_gpu = true,
    });
    gkyl_mom_calc *mcalc_dev = gkyl_mom_calc_new(&grid, momt_dev, true);
    struct gkyl_array *mom_dev =
      gkyl_array_cu_dev_new(GKYL_DOUBLE, mom_ho->ncomp, conf_local_ext.volume);
    struct gkyl_array *mom_dev_ho = mkarr(mom_ho->ncomp, conf_local_ext.volume);
    gkyl_mom_calc_advance_cu(mcalc_dev, &local, &conf_local, distf_dev, mom_dev);
    gkyl_array_copy(mom_dev_ho, mom_dev);

    double max_val = 0.0, max_diff = 0.0;
    struct gkyl_range_iter conf_iter;
    gkyl_range_iter_init(&conf_iter, &conf_local);
    while (gkyl_range_iter_next(&conf_iter)) {
      long loc = gkyl_range_idx(&conf_local, conf_iter.idx);
      const double *mom_ho_d = gkyl_array_cfetch(mom_ho, loc);
      const double *mom_dev_d = gkyl_array_cfetch(mom_dev_ho, loc);
      for (int k = 0; k < mom_ho->ncomp; ++k) {
        max_val = fmax(max_val, fabs(mom_ho_d[k]));
        max_diff = fmax(max_diff, fabs(mom_ho_d[k] - mom_dev_d[k]));
      }
    }
    TEST_CHECK(max_val > 0.1);
    TEST_CHECK(max_diff < 1e-13 * max_val);
    TEST_MSG(
      "cdim=%d moment set %d: device differs from host by %g (largest moment %g)", cdim, i,
      max_diff, max_val
    );

    gkyl_array_release(mom_ho);
    gkyl_array_release(mom_dev);
    gkyl_array_release(mom_dev_ho);
    gkyl_mom_calc_release(mcalc_dev);
    gkyl_mom_type_release(momt_dev);
  }

  gkyl_array_release(distf_ho);
  gkyl_array_release(distf_dev);
  gkyl_vlasov_velocity_map_release(vm_ho.map);
  gkyl_vlasov_velocity_map_release(vm_dev.map);
}

void
test_mom_pkpm_calc_1x1v_p1_cu()
{
  test_mom_pkpm_calc_cu(1);
}

void
test_mom_pkpm_calc_2x1v_p1_cu()
{
  test_mom_pkpm_calc_cu(2);
}

void
test_mom_pkpm_calc_3x1v_p1_cu()
{
  test_mom_pkpm_calc_cu(3);
}

#endif

TEST_LIST = {
  {"mom_pkpm_calc_1x1v_p1", test_mom_pkpm_calc_1x1v_p1},
  {"mom_pkpm_calc_vmap_1x1v_p1", test_mom_pkpm_calc_vmap_1x1v_p1},
#ifdef GKYL_HAVE_CUDA
  {"mom_pkpm_calc_1x1v_p1_cu", test_mom_pkpm_calc_1x1v_p1_cu},
  {"mom_pkpm_calc_2x1v_p1_cu", test_mom_pkpm_calc_2x1v_p1_cu},
  {"mom_pkpm_calc_3x1v_p1_cu", test_mom_pkpm_calc_3x1v_p1_cu},
#endif
  {NULL, NULL}
};

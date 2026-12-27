#include <stdio.h>
#include <float.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#include <unistd.h>
#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_rio.h>
#include <gkyl_array_ops.h>
#include <gkyl_eval_on_nodes.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_util.h>
#include <gkyl_basis.h>

#include <gkyl_efit_priv.h>

static void
check_same_array(
  const struct gkyl_array *reference, const struct gkyl_array *actual,
  const struct gkyl_range *range
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const double *expected = gkyl_array_cfetch(reference, loc);
    const double *found = gkyl_array_cfetch(actual, loc);
    for (int k = 0; k < reference->ncomp; ++k) {
      TEST_CHECK(fabs(expected[k] - found[k]) < 1e-8 * (1.0 + fabs(expected[k])));
    }
  }
}

static void
write_cocos_variant(
  const char *source, const char *target, int nr, int nz, double psi_factor, double f_factor,
  double q_factor
)
{
  FILE *input = fopen(source, "r"), *output = fopen(target, "w");
  char header[256];
  TEST_ASSERT(input && output && fgets(header, sizeof(header), input));
  fputs(header, output);
  int psi_start = 20 + 4 * nr, q_start = psi_start + nr * nz;
  int count = q_start + nr;
  for (int i = 0; i < count; ++i) {
    double value;
    TEST_ASSERT(fscanf(input, "%lf", &value) == 1);
    if (i == 7 || i == 8 || i == 11 || i == 17 || (i >= psi_start && i < q_start)) {
      value /= psi_factor;
    } else if (i == 9 || i == 10 || (i >= 20 && i < 20 + nr)) {
      value /= f_factor;
    } else if (i >= 20 + 2 * nr && i < 20 + 3 * nr) {
      value *= psi_factor;
    } else if (i >= q_start) {
      value /= q_factor;
    }
    fprintf(output, "%.17e\n", value);
  }
  fclose(input);
  fclose(output);
}

// Sample an analytic poloidal flux on a GEQDSK grid with constant F and q.
static void
write_analytic_eqdsk(
  char *path, double (*flux)(double, double), double sibry, int n, double psi_offset
)
{
  int fd = mkstemp(path);
  TEST_ASSERT(fd >= 0);
  FILE *file = fdopen(fd, "w");
  TEST_ASSERT(file != NULL);
  fprintf(file, "analytic %d %d\n", n, n);
  fprintf(
    file, "1 1 1.5 1 0\n1.5 0 %.17g %.17g 1\n1 %.17g 0 1.5 0\n0 0 %.17g 0 0\n", psi_offset,
    sibry + psi_offset, psi_offset, sibry + psi_offset
  );
  for (int i = 0; i < 4 * n; i++) {
    fprintf(file, "%d\n", i < n ? 1 : 0);
  }
  for (int iz = 0; iz < n; iz++) {
    for (int ir = 0; ir < n; ir++) {
      fprintf(file, "%.17g\n", flux(1.0 + ir / (n - 1.0), -0.5 + iz / (n - 1.0)) + psi_offset);
    }
  }
  for (int i = 0; i < n; i++) {
    fputs("1\n", file);
  }
  TEST_ASSERT(fclose(file) == 0);
}

static gkyl_efit *
read_analytic_efit(
  double (*flux)(double, double), double sibry, int rz_order, int n, bool reflect, double psi_offset
)
{
  char path[] = "gkyl_efit_xpt_XXXXXX";
  write_analytic_eqdsk(path, flux, sibry, n, psi_offset);
  struct gkyl_efit_inp inp = {.rz_poly_order = rz_order, .flux_poly_order = 1, .reflect = reflect};
  snprintf(inp.filepath, sizeof inp.filepath, "%s", path);
  gkyl_efit *efit = gkyl_efit_new(&inp);
  unlink(path);
  TEST_ASSERT(efit != NULL);
  return efit;
}

static double
flux_minimum(double R, double Z)
{
  return (R - 1.427) * (R - 1.427) + (Z - 0.171) * (Z - 0.171);
}

static double
flux_saddle(double R, double Z)
{
  return (R - 1.427) * (Z - 0.171);
}

static double
flux_vertex_saddle(double R, double Z)
{
  return (R - 1.375) * (Z + 0.25);
}

static double
flux_quadratic_vertex_saddle(double R, double Z)
{
  double u = R - 1.375, v = Z + 0.25;
  return u * u + u * v + 0.01 * v * v;
}

static double
flux_rotated_vertex_saddle(double R, double Z)
{
  double u = R - 1.375, v = Z + 0.25;
  return 0.3 * u * v + 0.05 * (u * u - v * v);
}

static double
flux_exterior_saddle(double R, double Z)
{
  return (R - (1.0 - 1e-10)) * (Z + 0.25);
}

static double
flux_two_saddles(double R, double Z)
{
  return (R - 1.28) * (R - 1.72) * Z + 0.04 * R;
}

// The two stationary points are the axis at Z = 0.14 and a saddle at Z = -0.29.
static double
flux_lower_null(double R, double Z)
{
  double axis = 0.14, saddle = -0.29;
  double fz = Z * Z * Z / 3.0 - (axis + saddle) * Z * Z / 2.0 + axis * saddle * Z;
  double fa = axis * axis * axis / 3.0 - (axis + saddle) * axis * axis / 2.0 + axis * saddle * axis;
  return (R - 1.427) * (R - 1.427) + fz - fa;
}

static double
flux_upper_null(double R, double Z)
{
  return flux_lower_null(R, -Z);
}

// The dyadic coefficients give exactly representable flux samples on the 17 x 17 grid.
static double
flux_tilted_single_null(double R, double Z)
{
  double z = Z - 0.125, r = R - 1.421875 + 0.25 * z;
  return r * r + z * z * (0.5625 + z);
}

static double
flux_tilted_single_null_scaled(double R, double Z)
{
  return 8.0 * flux_tilted_single_null(R, Z);
}

static void
test_efit_cubic_flux_scale_ho(void)
{
  const double saddle_R = 1.515625, saddle_Z = -0.25;
  double sibry = flux_tilted_single_null(saddle_R, saddle_Z);
  gkyl_efit *base = read_analytic_efit(flux_tilted_single_null, sibry, 2, 17, false, 0.0);
  gkyl_efit *scaled =
    read_analytic_efit(flux_tilted_single_null_scaled, 8.0 * sibry, 2, 17, false, 0.0);

  TEST_ASSERT(base->num_xpts_cubic == 1 && scaled->num_xpts_cubic == 1);
  TEST_CHECK(fabs(base->Rxpt_cubic[0] - saddle_R) < 0.003);
  TEST_CHECK(fabs(base->Zxpt_cubic[0] - saddle_Z) < 0.003);
  TEST_CHECK(fabs(scaled->Rxpt_cubic[0] - base->Rxpt_cubic[0]) < 1e-12);
  TEST_CHECK(fabs(scaled->Zxpt_cubic[0] - base->Zxpt_cubic[0]) < 1e-12);
  TEST_CHECK(fabs(scaled->psisep_cubic - 8.0 * base->psisep_cubic) < 1e-12);
  gkyl_efit_release(scaled);
  gkyl_efit_release(base);
}

static void
test_efit_reflected_null_pair_ho(void)
{
  double sibry = flux_lower_null(1.427, -0.29);
  for (int upper = 0; upper < 2; ++upper) {
    gkyl_efit *efit =
      read_analytic_efit(upper ? flux_upper_null : flux_lower_null, sibry, 2, 33, true, 0.0);
    TEST_ASSERT(efit->num_xpts == 2 && efit->num_xpts_cubic == 2);
    TEST_CHECK(fabs(efit->Zxpt[0] + 0.29) < 0.002);
    TEST_CHECK(efit->Zxpt[1] == -efit->Zxpt[0]);
    TEST_CHECK(fabs(efit->Zxpt_cubic[0] + 0.29) < 0.002);
    TEST_CHECK(efit->Zxpt_cubic[1] == -efit->Zxpt_cubic[0]);
    TEST_CHECK(fabs(efit->psisep - sibry) < 1e-5);
    TEST_CHECK(fabs(efit->psisep_cubic - sibry) < 1e-5);
    gkyl_efit_release(efit);
  }
}

// The lower half has a physical saddle. In the monotonically increasing upper
// samples, a drop in slope produces an extra saddle in the P2 reconstruction.
static double
flux_lower_cubic_null(double R, double Z)
{
  double fz = 0.38 * Z * Z * (0.5 + Z / 0.87);
  if (Z > 0.0) {
    int row = lround(32.0 * Z);
    const double first_rows[] = {0.0, 0.00010, 0.00032};
    fz = row < 3 ? first_rows[row] : 0.00056 + (row - 3) * 0.00006;
  }
  return (R - 1.5) * (R - 1.5) + fz;
}

static double
flux_upper_cubic_null(double R, double Z)
{
  return flux_lower_cubic_null(R, -Z);
}

static void
test_efit_reflected_prefer_cubic_ho(void)
{
  double sibry = flux_lower_cubic_null(1.5, -0.29);
  for (int upper = 0; upper < 2; ++upper) {
    gkyl_efit *efit = read_analytic_efit(
      upper ? flux_upper_cubic_null : flux_lower_cubic_null, sibry, 2, 33, true, 0.0
    );
    TEST_CHECK(efit->num_xpts_cubic == 2 && efit->num_xpts == 2);
    for (int i = 0; i < efit->num_xpts_cubic; ++i) {
      TEST_CHECK(fabs(efit->Rxpt_cubic[i] - 1.5) < 0.002);
      TEST_CHECK(fabs(efit->Zxpt_cubic[i] - (i == 0 ? -0.29 : 0.29)) < 0.002);
    }
    TEST_CHECK(fabs(efit->psisep_cubic - sibry) < 1e-5);
    TEST_CHECK(fabs(efit->psisep - sibry) < 1e-5);
    gkyl_efit_release(efit);
  }
}

// Mirroring the tilted axis creates an artificial saddle close to the midplane.
static double
flux_tilted_lower_null(double R, double Z)
{
  // In these coordinates the axis is at z=0 and the lower saddle is at z=-span.
  double z = Z - 0.025, span = 0.315, r = R - 1.427 + 0.9 * z;
  return r * r + 0.38 * z * z * (0.5 + z / (3.0 * span));
}

static double
flux_tilted_upper_null(double R, double Z)
{
  return flux_tilted_lower_null(R, -Z);
}

static double
flux_tilted_minimum(double R, double Z)
{
  double z = Z - 0.025, r = R - 1.427 + 0.9 * z;
  return r * r + 0.19 * z * z;
}

static void
test_efit_reflected_tilted_null_ho(void)
{
  double R = 1.427 + 0.9 * 0.315, sibry = flux_tilted_lower_null(R, -0.29);
  for (int upper = 0; upper < 2; ++upper) {
    gkyl_efit *efit = read_analytic_efit(
      upper ? flux_tilted_upper_null : flux_tilted_lower_null, sibry, 2, 33, true, 0.0
    );
    TEST_ASSERT(efit->num_xpts == 2 && efit->num_xpts_cubic == 2);
    for (int i = 0; i < 2; ++i) {
      double Z = i == 0 ? -0.29 : 0.29;
      TEST_CHECK(fabs(efit->Rxpt[i] - R) < 0.002 && fabs(efit->Zxpt[i] - Z) < 0.002);
      TEST_CHECK(fabs(efit->Rxpt_cubic[i] - R) < 0.002 && fabs(efit->Zxpt_cubic[i] - Z) < 0.002);
    }
    TEST_CHECK(fabs(efit->psisep - sibry) < 1e-5);
    TEST_CHECK(fabs(efit->psisep_cubic - sibry) < 1e-5);
    gkyl_efit_release(efit);
  }

  // With only a tilted minimum, neither half can supply an X-point. Exercise
  // both a plane between nodes (32) and a plane on a node (33).
  for (int n = 32; n <= 33; ++n) {
    gkyl_efit *efit = read_analytic_efit(flux_tilted_minimum, sibry, n == 32 ? 1 : 2, n, true, 0.0);
    TEST_CHECK(efit->num_xpts == 0 && efit->num_xpts_cubic == 0);
    TEST_CHECK(efit->psisep == efit->sibry && efit->psisep_cubic == efit->sibry);
    gkyl_efit_release(efit);
  }
}

// A minimum away from the reflection plane has no physical X-point.
static double
flux_shallow_minimum(double R, double Z)
{
  return (R - 1.427) * (R - 1.427) + 0.1 * (Z - 0.171) * (Z - 0.171);
}

// Saddles at (1.427, +/-0.025), each within one nodal spacing of the midplane.
static double
flux_close_nulls(double R, double Z)
{
  return (R - 1.427) * (R - 1.427) + Z * Z * (0.025 / 2.0 - fabs(Z) / 3.0);
}

static void
test_efit_reflected_flux_offset_ho(void)
{
  for (int shifted = 0; shifted <= 1; ++shifted) {
    double offset = 2.0 * shifted;
    gkyl_efit *efit = read_analytic_efit(flux_shallow_minimum, 0.09, 2, 33, true, offset);
    TEST_CHECK(efit->num_xpts_cubic == 0);
    TEST_CHECK(efit->num_xpts == 0);
    TEST_CHECK(efit->psisep_cubic == efit->sibry);
    TEST_CHECK(efit->psisep == efit->sibry);
    gkyl_efit_release(efit);

    efit =
      read_analytic_efit(flux_close_nulls, flux_close_nulls(1.427, 0.025), 2, 33, true, offset);
    TEST_ASSERT(efit->num_xpts_cubic == 2 && efit->num_xpts == 2);
    TEST_CHECK(fabs(efit->Zxpt_cubic[0] + 0.025) < 0.01);
    TEST_CHECK(fabs(efit->Zxpt[0] + 0.025) < 0.01);
    TEST_CHECK(efit->Zxpt_cubic[1] == -efit->Zxpt_cubic[0]);
    TEST_CHECK(efit->Zxpt[1] == -efit->Zxpt[0]);
    gkyl_efit_release(efit);
  }
}

static void
check_one_xpt(const gkyl_efit *efit, double R, double Z, double psi)
{
  TEST_CHECK(efit->num_xpts == 1);
  TEST_CHECK(efit->num_xpts_cubic == 1);
  if (efit->num_xpts == 1 && efit->num_xpts_cubic == 1) {
    TEST_CHECK(fabs(efit->Rxpt[0] - R) < 1e-10);
    TEST_CHECK(fabs(efit->Zxpt[0] - Z) < 1e-10);
    TEST_CHECK(fabs(efit->Rxpt_cubic[0] - R) < 1e-10);
    TEST_CHECK(fabs(efit->Zxpt_cubic[0] - Z) < 1e-10);
    TEST_CHECK(fabs(efit->psisep - psi) < 1e-10);
    TEST_CHECK(fabs(efit->psisep_cubic - psi) < 1e-10);
  }
}

static void
test_efit_opoint_only_ho(void)
{
  gkyl_efit *efit = read_analytic_efit(flux_minimum, 0.09, 2, 17, false, 0.0);
  TEST_CHECK(efit->num_xpts == 0);
  TEST_CHECK(efit->num_xpts_cubic == 0);
  TEST_CHECK(efit->psisep == efit->sibry);
  TEST_CHECK(efit->psisep_cubic == efit->sibry);

  // A nearby cubic target should survive refinement if the DG field has only an O-point.
  const double target_R = 1.437, target_Z = 0.171;
  double R, Z;
  TEST_ASSERT(find_xpts(efit, NULL, 1, &target_R, &target_Z, &R, &Z) == 1);
  TEST_CHECK(R == target_R && Z == target_Z);
  TEST_CHECK(fabs(efit->psisep - flux_minimum(target_R, target_Z)) < 1e-10);
  TEST_CHECK(!efit->xpt_diag_quadratic_found && efit->xpt_diag_fallback_to_cubic);
  TEST_CHECK(efit->xpt_diag_quad_R == 0.0 && efit->xpt_diag_quad_Z == 0.0);
  TEST_CHECK(efit->xpt_diag_quad_psi == DBL_MAX && efit->xpt_diag_quad_dist_cell == DBL_MAX);
  gkyl_efit_release(efit);
}

static void
test_efit_single_saddle_ho(void)
{
  for (int order = 1; order <= 2; order++) {
    gkyl_efit *efit = read_analytic_efit(flux_saddle, 0.09, order, 17, false, 0.0);
    check_one_xpt(efit, 1.427, 0.171, 0.0);

    // Exercise the DG search independently of the cubic fallback.
    double R, Z;
    TEST_ASSERT(find_xpts(efit, NULL, 0, NULL, NULL, &R, &Z) == 1);
    TEST_CHECK(fabs(R - 1.427) < 1e-10 && fabs(Z - 0.171) < 1e-10);

    // A distant cubic target triggers fallback while retaining the measured DG saddle.
    const double target_R = 1.527, target_Z = 0.171;
    TEST_ASSERT(find_xpts(efit, NULL, 1, &target_R, &target_Z, &R, &Z) == 1);
    TEST_CHECK(R == target_R && Z == target_Z);
    TEST_CHECK(efit->xpt_diag_quadratic_found && efit->xpt_diag_fallback_to_cubic);
    TEST_CHECK(fabs(efit->xpt_diag_quad_R - 1.427) < 1e-10);
    TEST_CHECK(fabs(efit->xpt_diag_quad_Z - 0.171) < 1e-10);
    gkyl_efit_release(efit);
  }
}

static void
test_efit_cubic_vertex_saddle_ho(void)
{
  // Four cubic cells share this vertex on the 17 x 17 GEQDSK node grid.
  gkyl_efit *efit = read_analytic_efit(flux_vertex_saddle, 0.09, 2, 17, false, 0.0);
  check_one_xpt(efit, 1.375, -0.25, 0.0);
  gkyl_efit_release(efit);

  // A constant shifts the separatrix flux while preserving the saddle location.
  const double offsets[] = {0.0, 0.037, 1.0, -5.0};
  for (size_t i = 0; i < sizeof(offsets) / sizeof(offsets[0]); ++i) {
    double offset = offsets[i];
    efit = read_analytic_efit(flux_quadratic_vertex_saddle, 0.09, 2, 17, false, offset);
    check_one_xpt(efit, 1.375, -0.25, offset);
    gkyl_efit_release(efit);

    efit = read_analytic_efit(flux_rotated_vertex_saddle, 0.09, 2, 17, false, offset);
    check_one_xpt(efit, 1.375, -0.25, offset);
    gkyl_efit_release(efit);

    // A stationary point 1e-10 m outside the R domain must stay outside.
    efit = read_analytic_efit(flux_exterior_saddle, 0.09, 2, 17, false, offset);
    TEST_CHECK(efit->num_xpts_cubic == 0);
    TEST_CHECK(efit->psisep_cubic == efit->sibry);
    gkyl_efit_release(efit);
  }
}

static void
test_efit_xpt_polygon_boundary_ho(void)
{
  char path[] = "gkyl_efit_xpt_XXXXXX";
  write_analytic_eqdsk(path, flux_vertex_saddle, 0.09, 17, 0.0);
  // Translate a right triangle to place the saddle on each edge, at a vertex,
  // just beyond an edge by roundoff, and clearly outside the finite segments.
  const double width = 0.125, mid = width / 2;
  const struct {
    double r, z;
    bool inside;
  } cases[] = {
    {mid, 0, true},
    {0, mid, true},
    {mid, mid, true},
    {width, 0, true},
    {mid, mid / 2, true},
    {-DBL_EPSILON, mid, true},
    {mid, mid + DBL_EPSILON, true},
    {-1e-10, mid, false},
    {mid, -1e-10, false},
    {mid, mid + 1e-10, false},
    {width + 1e-10, 0, false}
  };
  for (int sign = -1; sign <= 1; sign += 2) {
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i) {
      double r = 1.375 - sign * cases[i].r, z = -0.25 - sign * cases[i].z;
      double rs[] = {r, r + sign * width, r, r}, zs[] = {z, z, z + sign * width, z};
      struct gkyl_efit_inp inp = {
        .rz_poly_order = 2,
        .flux_poly_order = 1,
        .xpt_bound_n = 4,
        .xpt_bound_R = rs,
        .xpt_bound_Z = zs,
      };
      snprintf(inp.filepath, sizeof inp.filepath, "%s", path);
      for (int reflect = 0; reflect <= 1; ++reflect) {
        inp.reflect = reflect;
        gkyl_efit *efit = gkyl_efit_new(&inp);
        TEST_ASSERT(efit != NULL);
        int expected = cases[i].inside ? 1 + reflect : 0;
        TEST_CHECK(efit->num_xpts_cubic == expected && efit->num_xpts == expected);
        TEST_MSG(
          "case %zu, sign %d, reflect %d: cubic %d, DG %d", i, sign, reflect, efit->num_xpts_cubic,
          efit->num_xpts
        );
        gkyl_efit_release(efit);
      }
    }
  }
  unlink(path);
}

static void
test_efit_competing_saddles_ho(void)
{
  // At either radial root of d(psi)/dZ, d(psi)/dR fixes Z and psi = 0.04*R.
  const double radii[] = {1.28, 1.72};
  for (int i = 0; i < 2; i++) {
    double R = radii[i], psi = 0.04 * R;
    gkyl_efit *efit = read_analytic_efit(flux_two_saddles, psi, 2, 17, false, 0.0);
    check_one_xpt(efit, R, -0.04 / (2 * R - 3), psi);
    gkyl_efit_release(efit);
  }
}

static void
check_efit_cocos_conversion(bool reflect)
{
  struct gkyl_efit_inp inp = {
    .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .reflect = reflect,
  };

  gkyl_efit *reference = gkyl_efit_new(&inp);
  TEST_ASSERT(reference && reference->eqdsk_cocos_index == 3);

  const int indices[] = {1, 2, 3, 7, 11, 17};
  const double psi_factors[] = {-1, 1, 1, 1, -1 / (2 * M_PI), 1 / (2 * M_PI)};
  const double f_factors[] = {1, -1, 1, 1, 1, 1};
  const double q_factors[] = {-1, -1, 1, -1, -1, -1};
  for (int i = 0; i < 6; ++i) {
    char path[] = "gkyl_efit_cocos_XXXXXX";
    int fd = mkstemp(path);
    TEST_ASSERT(fd >= 0);
    close(fd);

    write_cocos_variant(
      inp.filepath, path, reference->nr, reference->nz, psi_factors[i], f_factors[i], q_factors[i]
    );

    struct gkyl_efit_inp variant_inp = inp;
    snprintf(variant_inp.filepath, sizeof variant_inp.filepath, "%s", path);
    variant_inp.eqdsk_cocos_index = indices[i];

    gkyl_efit *variant = gkyl_efit_new(&variant_inp);

    TEST_ASSERT(variant && variant->eqdsk_cocos_index == indices[i]);
    TEST_CHECK(fabs(variant->simag - reference->simag) < 1e-10);
    TEST_CHECK(fabs(variant->sibry - reference->sibry) < 1e-10);
    TEST_CHECK(fabs(variant->bcentr - reference->bcentr) < 1e-10);
    TEST_CHECK(fabs(variant->current - reference->current) < 1e-8);
    check_same_array(reference->psizr, variant->psizr, &reference->rzlocal);
    check_same_array(reference->bmagzr, variant->bmagzr, &reference->rzlocal);
    check_same_array(reference->fpolflux, variant->fpolflux, &reference->fluxlocal);
    check_same_array(reference->fpolprimeflux, variant->fpolprimeflux, &reference->fluxlocal);
    check_same_array(reference->qflux, variant->qflux, &reference->fluxlocal);

    gkyl_efit_release(variant);
    unlink(path);
  }

  inp.eqdsk_cocos_index = 4;
  TEST_CHECK(gkyl_efit_new(&inp) == NULL);

  gkyl_efit_release(reference);
}

void
test_efit_cocos_conversion_ho(void)
{
  check_efit_cocos_conversion(false);
}

void
test_efit_cocos_conversion_reflected_ho(void)
{
  check_efit_cocos_conversion(true);
}

void
test_efit_solovev_ho()
{
  bool write_files = false;

  struct gkyl_efit_inp inp = {
    .filepath = "gyrokinetic/data/eqdsk/solovev.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .reflect = true,
  };
  struct gkyl_efit *efit = gkyl_efit_new(&inp);

  if (write_files) {
    printf(
      "rdim=%g zdim=%g rcentr=%g rleft=%g zmid=%g  rmaxis=%g zmaxis=%g simag=%1.16e sibry=%1.16e bcentr=%g  current=%g simag=%g rmaxis=%g   zmaxis=%g sibry=%g \n",
      efit->rdim, efit->zdim, efit->rcentr, efit->rleft, efit->zmid, efit->rmaxis, efit->zmaxis,
      efit->simag, efit->sibry, efit->bcentr, efit->current, efit->simag, efit->rmaxis,
      efit->zmaxis, efit->sibry
    );
    gkyl_grid_sub_array_write(&efit->rzgrid, &efit->rzlocal, 0, efit->psizr, "solovev_psi.gkyl");
    gkyl_grid_sub_array_write(
      &efit->fluxgrid, &efit->fluxlocal, 0, efit->fpolflux, "solovev_fpol.gkyl"
    );
    gkyl_grid_sub_array_write(&efit->fluxgrid, &efit->fluxlocal, 0, efit->qflux, "solovev_q.gkyl");
  }

  gkyl_efit_release(efit);
}

void
test_efit_step_ho()
{
  bool write_files = false;

  struct gkyl_efit_inp inp = {
    .filepath = "gyrokinetic/data/eqdsk/step.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .reflect = true,
  };
  struct gkyl_efit *efit = gkyl_efit_new(&inp);

  if (write_files) {
    printf(
      "rdim=%g zdim=%g rcentr=%g rleft=%g zmid=%g  rmaxis=%g zmaxis=%g simag=%1.16e sibry=%1.16e bcentr=%g  current=%g simag=%g rmaxis=%g   zmaxis=%g sibry=%g \n",
      efit->rdim, efit->zdim, efit->rcentr, efit->rleft, efit->zmid, efit->rmaxis, efit->zmaxis,
      efit->simag, efit->sibry, efit->bcentr, efit->current, efit->simag, efit->rmaxis,
      efit->zmaxis, efit->sibry
    );
    gkyl_grid_sub_array_write(&efit->rzgrid, &efit->rzlocal, 0, efit->psizr, "step_psi.gkyl");
    gkyl_grid_sub_array_write(
      &efit->fluxgrid, &efit->fluxlocal, 0, efit->fpolflux, "step_fpol.gkyl"
    );
    gkyl_grid_sub_array_write(&efit->fluxgrid, &efit->fluxlocal, 0, efit->qflux, "step_q.gkyl");
  }

  gkyl_efit_release(efit);
}

void
test_efit_nstxu_ho()
{
  bool write_files = false;

  // Uses DN configuration by default, but one can switch to SN by changing the filepath if desired.
  struct gkyl_efit_inp inp = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .reflect = true,
  };
  struct gkyl_efit *efit = gkyl_efit_new(&inp);

  if (write_files) {
    printf(
      "rdim=%g zdim=%g rcentr=%g rleft=%g zmid=%g  rmaxis=%g zmaxis=%g simag=%1.16e sibry=%1.16e bcentr=%g  current=%g simag=%g rmaxis=%g   zmaxis=%g sibry=%g psisep=%g \n",
      efit->rdim, efit->zdim, efit->rcentr, efit->rleft, efit->zmid, efit->rmaxis, efit->zmaxis,
      efit->simag, efit->sibry, efit->bcentr, efit->current, efit->simag, efit->rmaxis,
      efit->zmaxis, efit->sibry, efit->psisep
    );
    gkyl_grid_sub_array_write(&efit->rzgrid, &efit->rzlocal, 0, efit->psizr, "nstxu_DN_psi.gkyl");
    gkyl_grid_sub_array_write(
      &efit->fluxgrid, &efit->fluxlocal, 0, efit->fpolflux, "nstxu_DN_fpol.gkyl"
    );
    gkyl_grid_sub_array_write(&efit->fluxgrid, &efit->fluxlocal, 0, efit->qflux, "nstxu_DN_q.gkyl");
  }

  gkyl_efit_release(efit);
}

void
test_efit_asdex_ho()
{
  bool write_files = false;

  struct gkyl_efit_inp inp = {
    .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_efit *efit = gkyl_efit_new(&inp);

  if (write_files) {
    printf(
      "rdim=%g zdim=%g rcentr=%g rleft=%g zmid=%g  rmaxis=%g zmaxis=%g simag=%1.16e sibry=%1.16e bcentr=%g  current=%g simag=%g rmaxis=%g   zmaxis=%g sibry=%g \n",
      efit->rdim, efit->zdim, efit->rcentr, efit->rleft, efit->zmid, efit->rmaxis, efit->zmaxis,
      efit->simag, efit->sibry, efit->bcentr, efit->current, efit->simag, efit->rmaxis,
      efit->zmaxis, efit->sibry
    );
    gkyl_grid_sub_array_write(&efit->rzgrid, &efit->rzlocal, 0, efit->psizr, "asdex_psi.gkyl");
    gkyl_grid_sub_array_write(
      &efit->fluxgrid, &efit->fluxlocal, 0, efit->fpolflux, "asdex_fpol.gkyl"
    );
    gkyl_grid_sub_array_write(&efit->fluxgrid, &efit->fluxlocal, 0, efit->qflux, "asdex_q.gkyl");
  }

  gkyl_efit_release(efit);
}

void
test_efit_cerfon_ho()
{
  bool write_files = false;

  struct gkyl_efit_inp inp = {
    .filepath = "gyrokinetic/data/eqdsk/cerfon.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .reflect = true,
  };
  struct gkyl_efit *efit = gkyl_efit_new(&inp);

  if (write_files) {
    printf(
      "rdim=%g zdim=%g rcentr=%g rleft=%g zmid=%g  rmaxis=%g zmaxis=%g simag=%1.16e sibry=%1.16e bcentr=%g  current=%g simag=%g rmaxis=%g   zmaxis=%g sibry=%g \n",
      efit->rdim, efit->zdim, efit->rcentr, efit->rleft, efit->zmid, efit->rmaxis, efit->zmaxis,
      efit->simag, efit->sibry, efit->bcentr, efit->current, efit->simag, efit->rmaxis,
      efit->zmaxis, efit->sibry
    );
    gkyl_grid_sub_array_write(&efit->rzgrid, &efit->rzlocal, 0, efit->psizr, "cerfon_psi.gkyl");
    gkyl_grid_sub_array_write(
      &efit->fluxgrid, &efit->fluxlocal, 0, efit->fpolflux, "cerfon_fpol.gkyl"
    );
    gkyl_grid_sub_array_write(&efit->fluxgrid, &efit->fluxlocal, 0, efit->qflux, "cerfon_q.gkyl");
  }

  gkyl_efit_release(efit);
}

void
test_efit_elliptical_ho()
{
  bool write_files = false;

  struct gkyl_efit_inp inp = {
    .filepath = "gyrokinetic/data/eqdsk/elliptical.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .reflect = true,
  };
  struct gkyl_efit *efit = gkyl_efit_new(&inp);

  // The reflected elliptical flux has one maximum at the magnetic axis.
  TEST_CHECK(efit->num_xpts == 0);
  TEST_CHECK(efit->num_xpts_cubic == 0);

  if (write_files) {
    printf(
      "rdim=%g zdim=%g rcentr=%g rleft=%g zmid=%g  rmaxis=%g zmaxis=%g simag=%1.16e sibry=%1.16e bcentr=%g  current=%g simag=%g rmaxis=%g   zmaxis=%g sibry=%g \n",
      efit->rdim, efit->zdim, efit->rcentr, efit->rleft, efit->zmid, efit->rmaxis, efit->zmaxis,
      efit->simag, efit->sibry, efit->bcentr, efit->current, efit->simag, efit->rmaxis,
      efit->zmaxis, efit->sibry
    );
    gkyl_grid_sub_array_write(&efit->rzgrid, &efit->rzlocal, 0, efit->psizr, "elliptical_psi.gkyl");
    gkyl_grid_sub_array_write(
      &efit->fluxgrid, &efit->fluxlocal, 0, efit->fpolflux, "elliptical_fpol.gkyl"
    );
    gkyl_grid_sub_array_write(
      &efit->fluxgrid, &efit->fluxlocal, 0, efit->qflux, "elliptical_q.gkyl"
    );
  }

  gkyl_efit_release(efit);
}

void
test_efit_wham_ho()
{
  bool write_files = false;

  struct gkyl_efit_inp inp = {
    .filepath = "gyrokinetic/data/eqdsk/wham.geqdsk", .rz_poly_order = 2, .flux_poly_order = 1,
    //.reflect =  true,
  };
  struct gkyl_efit *efit = gkyl_efit_new(&inp);

  if (write_files) {
    printf(
      "rdim=%g zdim=%g rcentr=%g rleft=%g zmid=%g  rmaxis=%g zmaxis=%g simag=%1.16e sibry=%1.16e bcentr=%g  current=%g simag=%g rmaxis=%g   zmaxis=%g sibry=%g \n",
      efit->rdim, efit->zdim, efit->rcentr, efit->rleft, efit->zmid, efit->rmaxis, efit->zmaxis,
      efit->simag, efit->sibry, efit->bcentr, efit->current, efit->simag, efit->rmaxis,
      efit->zmaxis, efit->sibry
    );
    gkyl_grid_sub_array_write(&efit->rzgrid, &efit->rzlocal, 0, efit->psizr, "wham_psi.gkyl");
    gkyl_grid_sub_array_write(
      &efit->fluxgrid, &efit->fluxlocal, 0, efit->fpolflux, "wham_fpol.gkyl"
    );
    gkyl_grid_sub_array_write(&efit->fluxgrid, &efit->fluxlocal, 0, efit->qflux, "wham_q.gkyl");
  }

  gkyl_efit_release(efit);
}

void
test_efit_tcv_ho()
{
  bool write_files = false;

  struct gkyl_efit_inp inp = {
    .filepath = "gyrokinetic/data/eqdsk/tcv_65402_t1.eqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_efit *efit = gkyl_efit_new(&inp);

  if (write_files) {
    printf(
      "rdim=%g zdim=%g rcentr=%g rleft=%g zmid=%g  rmaxis=%g zmaxis=%g simag=%1.16e sibry=%1.16e bcentr=%g  current=%g simag=%g rmaxis=%g   zmaxis=%g sibry=%g \n",
      efit->rdim, efit->zdim, efit->rcentr, efit->rleft, efit->zmid, efit->rmaxis, efit->zmaxis,
      efit->simag, efit->sibry, efit->bcentr, efit->current, efit->simag, efit->rmaxis,
      efit->zmaxis, efit->sibry
    );
    gkyl_grid_sub_array_write(&efit->rzgrid, &efit->rzlocal, 0, efit->psizr, "tcv_psi.gkyl");
    gkyl_grid_sub_array_write(&efit->fluxgrid, &efit->fluxlocal, 0, efit->fpolflux, "tcv_fpol.gkyl");
    gkyl_grid_sub_array_write(&efit->fluxgrid, &efit->fluxlocal, 0, efit->qflux, "tcv_q.gkyl");
  }

  gkyl_efit_release(efit);
}

void
test_efit_mast_ho()
{
  bool write_files = false;

  struct gkyl_efit_inp inp = {
    .filepath = "gyrokinetic/data/eqdsk/mast.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .reflect = true,
  };
  struct gkyl_efit *efit = gkyl_efit_new(&inp);

  if (write_files) {
    printf(
      "rdim=%g zdim=%g rcentr=%g rleft=%g zmid=%g  rmaxis=%g zmaxis=%g simag=%1.16e sibry=%1.16e bcentr=%g  current=%g simag=%g rmaxis=%g   zmaxis=%g sibry=%g \n",
      efit->rdim, efit->zdim, efit->rcentr, efit->rleft, efit->zmid, efit->rmaxis, efit->zmaxis,
      efit->simag, efit->sibry, efit->bcentr, efit->current, efit->simag, efit->rmaxis,
      efit->zmaxis, efit->sibry
    );
    gkyl_grid_sub_array_write(&efit->rzgrid, &efit->rzlocal, 0, efit->psizr, "mast_psi.gkyl");
    gkyl_grid_sub_array_write(
      &efit->fluxgrid, &efit->fluxlocal, 0, efit->fpolflux, "mast_fpol.gkyl"
    );
    gkyl_grid_sub_array_write(&efit->fluxgrid, &efit->fluxlocal, 0, efit->qflux, "mast_q.gkyl");
  }

  gkyl_efit_release(efit);
}

void
test_efit_ltx_ho()
{
  bool write_files = false;

  struct gkyl_efit_inp inp = {
    .filepath = "gyrokinetic/data/eqdsk/LTX_103955_03.eqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .reflect = true,
  };
  struct gkyl_efit *efit = gkyl_efit_new(&inp);

  if (write_files) {
    printf(
      "rdim=%g zdim=%g rcentr=%g rleft=%g zmid=%g  rmaxis=%g zmaxis=%g simag=%1.16e sibry=%1.16e bcentr=%g  current=%g simag=%g rmaxis=%g   zmaxis=%g sibry=%g \n",
      efit->rdim, efit->zdim, efit->rcentr, efit->rleft, efit->zmid, efit->rmaxis, efit->zmaxis,
      efit->simag, efit->sibry, efit->bcentr, efit->current, efit->simag, efit->rmaxis,
      efit->zmaxis, efit->sibry
    );
    gkyl_grid_sub_array_write(&efit->rzgrid, &efit->rzlocal, 0, efit->psizr, "ltx_psi.gkyl");
    gkyl_grid_sub_array_write(&efit->fluxgrid, &efit->fluxlocal, 0, efit->fpolflux, "ltx_fpol.gkyl");
    gkyl_grid_sub_array_write(&efit->fluxgrid, &efit->fluxlocal, 0, efit->qflux, "ltx_q.gkyl");
  }

  gkyl_efit_release(efit);
}

// A translated file must place its limiter and flux in the same reflected frame.
static void
test_efit_limiter_coordinates_ho(void)
{
  const double shift = 0.75, zr[] = {-0.45, -0.45, 0.35, 0.35};
  const double rr[] = {1.05, 1.95, 1.95, 1.05};
  for (int upper = 0; upper < 2; ++upper) {
    for (int reflect = 0; reflect < 2; ++reflect) {
      double (*flux)(double, double) = upper ? flux_upper_null : flux_lower_null;
      double boundary = flux_lower_null(1.427, -0.29);
      char source[] = "gkyl_efit_wall_source_XXXXXX", target[] = "gkyl_efit_wall_shift_XXXXXX";
      write_analytic_eqdsk(source, flux, boundary, 17, 0);
      int fd = mkstemp(target);
      TEST_ASSERT(fd >= 0);
      FILE *input = fopen(source, "r"), *output = fdopen(fd, "w");
      char header[256];
      TEST_ASSERT(input && output && fgets(header, sizeof header, input));
      fputs(header, output);

      // Translate the box and give the file axis a distinct height. Reflection
      // follows main's box-center convention, not the input magnetic-axis height.
      double value;
      int index = 0;
      while (fscanf(input, "%lf", &value) == 1) {
        if (index == 4 || index == 6 || index == 15) {
          value += shift;
        }
        if (index == 6 || index == 15) {
          value += 0.125;
        }
        fprintf(output, "%.17g\n", value);
        ++index;
      }
      fputs("0 4\n", output);
      for (int k = 0; k < 4; ++k) {
        fprintf(output, "%.17g %.17g\n", rr[k], zr[k] + shift);
      }
      fclose(input);
      TEST_ASSERT(fclose(output) == 0);

      struct gkyl_efit_inp inp = {.rz_poly_order = 2, .flux_poly_order = 1, .reflect = reflect};
      snprintf(inp.filepath, sizeof inp.filepath, "%s", target);
      gkyl_efit *actual = gkyl_efit_new(&inp);
      gkyl_efit *reference = read_analytic_efit(flux, boundary, 2, 17, reflect, 0);
      TEST_ASSERT(actual && actual->limiter_status == 1 && actual->limiter_n == 4);
      TEST_CHECK(actual->limiter_xpt_filter);
      TEST_CHECK(actual->num_xpts_cubic == (reflect ? 2 : 1));
      double expected_null = reflect ? -0.29 : (upper ? 0.29 : -0.29) + shift;
      TEST_CHECK(fabs(actual->Zxpt_cubic[0] - expected_null) < 0.01);
      check_same_array(reference->psizr_cubic, actual->psizr_cubic, &actual->rzlocal_cubic);
      for (int k = 0; k < 4; ++k) {
        double expected = reflect ? (upper ? -zr[k] : zr[k]) : zr[k] + shift;
        TEST_CHECK(fabs(actual->limiter_Z[k] - expected) < 1e-14);
        TEST_CHECK(actual->limiter_R[k] == rr[k]);
      }
      // A standalone wall overrides the embedded outline, in the same source frame.
      char wall_path[] = "gkyl_efit_wall_override_XXXXXX";
      int wall_fd = mkstemp(wall_path);
      TEST_ASSERT(wall_fd >= 0);
      FILE *wall_file = fdopen(wall_fd, "w");
      TEST_ASSERT(wall_file != NULL);
      fputs("# R [m] Z [m]\n\n", wall_file);
      for (int k = 0; k < 5; ++k) {
        int vertex = k % 4;
        fprintf(wall_file, "%.17g %.17g # vertex\n", rr[vertex] + 0.01, zr[vertex] + shift);
      }
      TEST_ASSERT(fclose(wall_file) == 0);
      snprintf(inp.wall_filepath, sizeof inp.wall_filepath, "%s", wall_path);
      gkyl_efit *override = gkyl_efit_new(&inp);
      TEST_ASSERT(override && override->limiter_status == 1 && override->limiter_n == 4);
      TEST_CHECK(override->limiter_xpt_filter);
      TEST_CHECK(override->limiter_self_intersections == actual->limiter_self_intersections);
      TEST_CHECK(override->num_xpts_cubic == actual->num_xpts_cubic);
      TEST_CHECK(fabs(override->psisep_cubic - actual->psisep_cubic) < 1e-14);
      check_same_array(actual->psizr_cubic, override->psizr_cubic, &actual->rzlocal_cubic);
      for (int k = 0; k < 4; ++k) {
        TEST_CHECK(override->limiter_R[k] == rr[k] + 0.01);
        TEST_CHECK(override->limiter_Z[k] == actual->limiter_Z[k]);
      }
      gkyl_efit_release(override);
      unlink(wall_path);
      gkyl_efit_release(reference);
      gkyl_efit_release(actual);
      unlink(source);
      unlink(target);
    }
  }
}

// The plasma well is at Z=0 with a saddle below it; a detached well lies above.
static int detached_flip;
static double detached_external, detached_scale;
static double
flux_detached_vessel(double R, double Z)
{
  const double knots[] = {-0.5, -0.25, 0, 0.125, 0.25, 0.375, 0.5};
  const double values[] = {-0.10, 0.09, 0, 0.30, -0.05, detached_external, -0.07};
  if (detached_flip) {
    Z = -Z;
  }
  int i = 0;
  while (i < 5 && Z > knots[i + 1]) {
    ++i;
  }
  double t = (Z - knots[i]) / (knots[i + 1] - knots[i]);
  return detached_scale *
         ((R - 1.5) * (R - 1.5) + values[i] + (values[i + 1] - values[i]) * t * t * (3 - 2 * t));
}

static void
test_efit_vessel_saddles_ho(void)
{
  for (detached_flip = 0; detached_flip < 2; ++detached_flip) {
    for (int sign = -1; sign <= 1; sign += 2) {
      for (int scaled = 0; scaled < 2; ++scaled) {
        for (int reflect = 0; reflect < 2; ++reflect) {
          char label[96];
          snprintf(
            label, sizeof label, "upper=%d external_sign=%d scaled=%d reflect=%d", detached_flip,
            sign, scaled, reflect
          );
          TEST_CASE(label);
          detached_external = sign * 0.01;
          detached_scale = scaled ? -2.0 : 1.0;
          double offset = scaled ? 8.0 : 0.0;
          char path[] = "gkyl_efit_vessel_XXXXXX";
          write_analytic_eqdsk(path, flux_detached_vessel, detached_scale * 0.09, 65, offset);

          // The asymmetric vessel contains the axis and plasma saddle only.
          FILE *file = fopen(path, "a");
          TEST_ASSERT(file != NULL);
          double r[] = {1.1, 1.9, 1.9, 1.1}, z[] = {-0.35, -0.35, 0.05, 0.05};
          fputs("0 4\n", file);
          for (int k = 0; k < 4; ++k) {
            int vertex = scaled ? 3 - k : k;
            fprintf(file, "%.17g %.17g\n", r[vertex], detached_flip ? -z[vertex] : z[vertex]);
          }
          TEST_ASSERT(fclose(file) == 0);
          struct gkyl_efit_inp inp = {
            .rz_poly_order = 2,
            .flux_poly_order = 1,
            .reflect = reflect,
            .eqdsk_cocos_index = 3,
          };
          snprintf(inp.filepath, sizeof inp.filepath, "%s", path);
          gkyl_efit *efit = gkyl_efit_new(&inp);
          TEST_ASSERT(efit != NULL);

          // Both representations must use the enclosed well, even when the
          // external saddle is closer to the axis in flux on the other half.
          TEST_CHECK(efit->limiter_xpt_filter);
          TEST_CHECK(efit->num_xpts_cubic == (reflect ? 2 : 1));
          TEST_CHECK(efit->num_xpts == (reflect ? 2 : 1));
          TEST_CHECK(fabs((efit->psisep_cubic - offset) / detached_scale - 0.09) < 1e-3);
          TEST_CHECK(fabs((efit->psisep - offset) / detached_scale - 0.09) < 1e-3);
          double expected_z = !reflect && detached_flip ? 0.25 : -0.25;
          TEST_CHECK(fabs(efit->Zxpt_cubic[0] - expected_z) < 0.01);
          TEST_CHECK(fabs(efit->Zxpt[0] - expected_z) < 0.01);
          gkyl_efit_release(efit);
          unlink(path);
        }
      }
    }
  }
}

static void
test_efit_vessel_outline_ho(void)
{
  // Repeated consecutive and closing vertices do not change a simple outline.
  double r[] = {1, 2, 2, 2, 1, 1}, z[] = {-1, -1, -1, 1, 1, -1};
  struct gkyl_efit e = {.limiter_status = 1, .limiter_n = 6, .limiter_R = r, .limiter_Z = z};
  TEST_CHECK(efit_limiter_filter_reason(&e) == NULL);
  const double points[][2] = {{1, -1}, {2, -1},   {2, 1},   {1, 1},  {1, 0},
                              {2, 0},  {1.5, -1}, {1.5, 1}, {1.5, 0}};
  for (int k = 0; k < sizeof points / sizeof points[0]; ++k) {
    TEST_CHECK(
      efit_outline_contains(6, r, z, points[k][0], points[k][1], 8 * DBL_EPSILON, 8 * DBL_EPSILON)
    );
  }
  TEST_CHECK(!efit_outline_contains(6, r, z, 2 + 1e-10, 0, 8 * DBL_EPSILON, 8 * DBL_EPSILON));
  TEST_CHECK(!efit_outline_contains(6, r, z, 1 - 1e-10, 0, 8 * DBL_EPSILON, 8 * DBL_EPSILON));

  // A concave vessel includes both arms and their boundary, but excludes the notch.
  const double concave_r[] = {1, 3, 3, 2, 2, 1}, concave_z[] = {0, 0, 1, 1, 2, 2};
  for (int reverse = 0; reverse < 2; ++reverse) {
    double ordered_r[6], ordered_z[6];
    for (int k = 0; k < 6; ++k) {
      int vertex = reverse ? 5 - k : k;
      ordered_r[k] = concave_r[vertex];
      ordered_z[k] = concave_z[vertex];
    }
    e.limiter_R = ordered_r;
    e.limiter_Z = ordered_z;
    TEST_CHECK(efit_limiter_filter_reason(&e) == NULL);
    const double included[][2] = {{1.5, 1.5}, {2.5, 0.5}, {2, 1}, {2, 1.5}, {2.5, 1}};
    for (int k = 0; k < sizeof included / sizeof included[0]; ++k) {
      TEST_CHECK(efit_outline_contains(
        6, ordered_r, ordered_z, included[k][0], included[k][1], 8 * DBL_EPSILON, 8 * DBL_EPSILON
      ));
    }
    TEST_CHECK(
      !efit_outline_contains(6, ordered_r, ordered_z, 2.5, 1.5, 8 * DBL_EPSILON, 8 * DBL_EPSILON)
    );
  }

  // Crossings, nonadjacent touches, collinear retracing and zero area are unavailable.
  double bad_r[][6] = {{1, 2, 1, 2}, {1, 2, 2, 1.5, 1, 1.5}, {1, 2, 1.5, 2, 1}, {1, 1.5, 2}};
  double bad_z[][6] = {{-1, 1, 1, -1}, {-1, -1, 1, 0, 1, 0}, {-1, -1, -1, 1, 1}, {0, 0, 0}};
  int counts[] = {4, 6, 5, 3};
  for (int k = 0; k < 4; ++k) {
    e.limiter_n = counts[k];
    e.limiter_R = bad_r[k];
    e.limiter_Z = bad_z[k];
    TEST_CHECK(efit_limiter_filter_reason(&e) != NULL);
  }
  e.limiter_n = 6;
  e.limiter_R = r;
  e.limiter_Z = z;
  uint64_t nan_bits = UINT64_C(0x7ff8000000000000);
  memcpy(&z[1], &nan_bits, sizeof z[1]);
  TEST_CHECK(efit_limiter_filter_reason(&e) != NULL);
}

static void
test_efit_vessel_fallback_ho(void)
{
  detached_flip = 0;
  detached_external = 0.01;
  detached_scale = 1.0;
  gkyl_efit *reference = read_analytic_efit(flux_detached_vessel, 0.09, 2, 65, true, 0);
  const char *tails[] = {
    "0 0\n", "0 2\n1 0\n2 0\n", "0 3\n1 0\n1.5 0\n2 0\n", "0 4\n1 -0.4\n2 0.4\n1 0.4\n2 -0.4\n",
    "0 3\n1 0\n"
  };
  for (int k = 0; k < sizeof tails / sizeof tails[0]; ++k) {
    char label[64];
    snprintf(label, sizeof label, "unavailable outline %d", k);
    TEST_CASE(label);
    char path[] = "gkyl_efit_vessel_bad_XXXXXX";
    write_analytic_eqdsk(path, flux_detached_vessel, 0.09, 65, 0);
    FILE *file = fopen(path, "a");
    TEST_ASSERT(file != NULL);
    fputs(tails[k], file);
    TEST_ASSERT(fclose(file) == 0);
    struct gkyl_efit_inp inp = {.rz_poly_order = 2, .flux_poly_order = 1, .reflect = true};
    snprintf(inp.filepath, sizeof inp.filepath, "%s", path);
    gkyl_efit *actual = gkyl_efit_new(&inp);
    TEST_ASSERT(actual != NULL);

    TEST_CHECK(!actual->limiter_xpt_filter);
    TEST_CHECK(actual->num_xpts_cubic == reference->num_xpts_cubic);
    TEST_CHECK(actual->num_xpts == reference->num_xpts);
    TEST_CHECK(actual->psisep_cubic == reference->psisep_cubic);
    TEST_CHECK(actual->psisep == reference->psisep);
    check_same_array(reference->psizr_cubic, actual->psizr_cubic, &actual->rzlocal_cubic);
    gkyl_efit_release(actual);
    unlink(path);
  }
  gkyl_efit_release(reference);

  // A valid vessel and an explicit search polygon are intersected, never alternatives.
  for (int polygon = 0; polygon < 2; ++polygon) {
    char path[] = "gkyl_efit_vessel_empty_XXXXXX";
    write_analytic_eqdsk(path, flux_detached_vessel, 0.09, 65, 0);
    FILE *file = fopen(path, "a");
    TEST_ASSERT(file != NULL);
    double bottom = polygon ? -0.35 : -0.04;
    fprintf(file, "0 4\n1.1 %.17g\n1.9 %.17g\n1.9 0.04\n1.1 0.04\n", bottom, bottom);
    TEST_ASSERT(fclose(file) == 0);
    double r[] = {1.1, 1.9, 1.9, 1.1}, z[] = {-0.45, -0.45, -0.32, -0.32};
    struct gkyl_efit_inp inp = {
      .rz_poly_order = 2,
      .flux_poly_order = 1,
      .reflect = true,
      .xpt_bound_n = polygon ? 4 : 0,
      .xpt_bound_R = r,
      .xpt_bound_Z = z,
    };
    snprintf(inp.filepath, sizeof inp.filepath, "%s", path);
    gkyl_efit *actual = gkyl_efit_new(&inp);
    TEST_ASSERT(actual != NULL);
    TEST_CHECK(actual->limiter_xpt_filter);
    TEST_CHECK(actual->num_xpts == 0);
    TEST_CHECK(actual->num_xpts_cubic == 0);
    gkyl_efit_release(actual);
    unlink(path);
  }
}

// A missing DG saddle may fall back only to an admissible cubic location.
static void
test_efit_vessel_quad_fallback_ho(void)
{
  char path[] = "gkyl_efit_vessel_quad_XXXXXX";
  detached_flip = 0;
  detached_external = 0.01;
  detached_scale = 1.0;
  write_analytic_eqdsk(path, flux_detached_vessel, 0.09, 65, 0);
  FILE *file = fopen(path, "a");
  TEST_ASSERT(file != NULL);
  fputs("0 4\n1.1 -0.35\n1.9 -0.35\n1.9 0.05\n1.1 0.05\n", file);
  TEST_ASSERT(fclose(file) == 0);
  struct gkyl_efit_inp inp = {.rz_poly_order = 2, .flux_poly_order = 1};
  snprintf(inp.filepath, sizeof inp.filepath, "%s", path);
  gkyl_efit *efit = gkyl_efit_new(&inp);
  TEST_ASSERT(efit != NULL);
  TEST_ASSERT(efit->num_xpts_cubic == 1);

  // Force the no-quadratic-saddle path without changing the cubic representation.
  gkyl_array_clear(efit->psizr, 0.0);
  double r[2], z[2];
  int count = find_xpts(efit, NULL, 1, efit->Rxpt_cubic, efit->Zxpt_cubic, r, z);
  TEST_CHECK(count == 1);
  TEST_CHECK(efit->xpt_diag_fallback_to_cubic);
  TEST_CHECK(r[0] == efit->Rxpt_cubic[0] && z[0] == efit->Zxpt_cubic[0]);

  // Even an explicitly supplied fallback target cannot bypass the vessel gate.
  double outside_r = 1.5, outside_z = 0.375;
  count = find_xpts(efit, NULL, 1, &outside_r, &outside_z, r, z);
  TEST_CHECK(count == 0);
  TEST_CHECK(!efit->xpt_diag_fallback_to_cubic);
  gkyl_efit_release(efit);
  unlink(path);
}

static void
test_efit_wall_file_errors_ho(void)
{
  char eq_path[] = "gkyl_efit_wall_eq_XXXXXX", wall_path[] = "gkyl_efit_wall_bad_XXXXXX";
  write_analytic_eqdsk(eq_path, flux_lower_null, flux_lower_null(1.427, -0.29), 17, 0);
  int fd = mkstemp(wall_path);
  TEST_ASSERT(fd >= 0);
  close(fd);
  struct gkyl_efit_inp inp = {.rz_poly_order = 2, .flux_poly_order = 1};
  snprintf(inp.filepath, sizeof inp.filepath, "%s", eq_path);
  snprintf(inp.wall_filepath, sizeof inp.wall_filepath, "%s", wall_path);
  const char *bad[] = {
    "",
    "# empty\n",
    "1 0\n2 0\n1 0\n",
    "1 0\n2 nope\n1 1\n",
    "1 0\n2 nan\n1 1\n",
    "1 0\ninf 0\n1 1\n",
    "1 0 9\n2 0\n1 1\n",
    "1,0\n2,0\n1,1\n",
    "1 0\n2\n1 1\n"
  };
  for (size_t k = 0; k < sizeof bad / sizeof bad[0]; ++k) {
    TEST_CASE(bad[k]);
    FILE *file = fopen(wall_path, "w");
    TEST_ASSERT(file != NULL);
    fputs(bad[k], file);
    TEST_ASSERT(fclose(file) == 0);
    gkyl_efit *efit = gkyl_efit_new(&inp);
    TEST_CHECK(efit == NULL);
    if (efit) {
      gkyl_efit_release(efit);
    }
  }
  // A wall override also works when the EQDSK has no limiter record.
  FILE *file = fopen(wall_path, "w");
  TEST_ASSERT(file != NULL);
  fputs("1.05 -0.45\n1.95 -0.45\n1.95 0.35\n1.05 0.35", file);
  TEST_ASSERT(fclose(file) == 0);
  gkyl_efit *efit = gkyl_efit_new(&inp);
  TEST_ASSERT(efit != NULL);
  TEST_CHECK(efit->limiter_n == 4 && efit->limiter_xpt_filter);
  gkyl_efit_release(efit);
  // Exercise growth of the reader's arrays with a finely sampled closed wall.
  file = fopen(wall_path, "w");
  TEST_ASSERT(file != NULL);
  for (int k = 0; k < 513; ++k) {
    double theta = 2 * M_PI * (k % 512) / 512;
    fprintf(file, "%.17g %.17g\n", 1.5 + 0.49 * cos(theta), 0.49 * sin(theta));
  }
  TEST_ASSERT(fclose(file) == 0);
  efit = gkyl_efit_new(&inp);
  TEST_ASSERT(efit != NULL);
  TEST_CHECK(efit->limiter_n == 512 && efit->limiter_xpt_filter);
  for (int k = 0; k < 512; ++k) {
    double theta = 2 * M_PI * k / 512;
    TEST_CHECK(fabs(efit->limiter_R[k] - (1.5 + 0.49 * cos(theta))) < 1e-15);
    TEST_CHECK(fabs(efit->limiter_Z[k] - 0.49 * sin(theta)) < 1e-15);
  }
  gkyl_efit_release(efit);
  // An unusable EQDSK tail is ignored when an explicit wall is supplied.
  file = fopen(eq_path, "a");
  TEST_ASSERT(file != NULL);
  fputs("malformed limiter record\n", file);
  TEST_ASSERT(fclose(file) == 0);
  efit = gkyl_efit_new(&inp);
  TEST_ASSERT(efit != NULL);
  TEST_CHECK(efit->limiter_n == 512 && efit->limiter_xpt_filter);
  gkyl_efit_release(efit);
  unlink(wall_path);
  TEST_CASE("missing file");
  efit = gkyl_efit_new(&inp);
  TEST_CHECK(efit == NULL);
  if (efit) {
    gkyl_efit_release(efit);
  }
  unlink(eq_path);
}

TEST_LIST = {
  {"test_efit_wall_file_errors_ho", test_efit_wall_file_errors_ho},
  {"test_efit_vessel_quad_fallback_ho", test_efit_vessel_quad_fallback_ho},
  {"test_efit_vessel_saddles_ho", test_efit_vessel_saddles_ho},
  {"test_efit_vessel_outline_ho", test_efit_vessel_outline_ho},
  {"test_efit_vessel_fallback_ho", test_efit_vessel_fallback_ho},
  {"test_efit_limiter_coordinates_ho", test_efit_limiter_coordinates_ho},
  {"test_efit_reflected_flux_offset_ho", test_efit_reflected_flux_offset_ho},
  {"test_efit_reflected_null_pair_ho", test_efit_reflected_null_pair_ho},
  {"test_efit_reflected_prefer_cubic_ho", test_efit_reflected_prefer_cubic_ho},
  {"test_efit_reflected_tilted_null_ho", test_efit_reflected_tilted_null_ho},
  {"test_efit_opoint_only_ho", test_efit_opoint_only_ho},
  {"test_efit_single_saddle_ho", test_efit_single_saddle_ho},
  {"test_efit_cubic_vertex_saddle_ho", test_efit_cubic_vertex_saddle_ho},
  {"test_efit_cubic_flux_scale_ho", test_efit_cubic_flux_scale_ho},
  {"test_efit_competing_saddles_ho", test_efit_competing_saddles_ho},
  {"test_efit_xpt_polygon_boundary_ho", test_efit_xpt_polygon_boundary_ho},
  {"test_efit_cocos_conversion_ho", test_efit_cocos_conversion_ho},
  {"test_efit_cocos_conversion_reflected_ho", test_efit_cocos_conversion_reflected_ho},
  {"test_efit_solovev_ho", test_efit_solovev_ho},
  {"test_efit_step_ho", test_efit_step_ho},
  {"test_efit_asdex_ho", test_efit_asdex_ho},
  {"test_efit_nstxu_ho", test_efit_nstxu_ho},
  {"test_efit_cerfon_ho", test_efit_cerfon_ho},
  {"test_efit_elliptical_ho", test_efit_elliptical_ho},
  {"test_efit_wham_ho", test_efit_wham_ho},
  {"test_efit_tcv_ho", test_efit_tcv_ho},
  {"test_efit_mast_ho", test_efit_mast_ho},
  {"test_efit_ltx_ho", test_efit_ltx_ho},
  {NULL, NULL}
};

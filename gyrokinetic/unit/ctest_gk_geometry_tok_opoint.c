#include <acutest.h>
#include <gkyl_gk_geometry_tok_opoint_priv.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_tok_geo_priv.h>
#include <math.h>
#include <unistd.h>

/**
 * Relabel a coordinate with an affine map for the physical-membership tests.
 *
 * @param t Unused evaluation time.
 * @param x Input coordinate.
 * @param out Mapped coordinate.
 * @param ctx Two coefficients: scale and offset.
 */
static void
affine_map(double t, const double *x, double *out, void *ctx)
{
  const double *coeff = ctx;
  out[0] = coeff[0] * x[0] + coeff[1];
}

/**
 * Supply a radial map that folds at x = 0.15.
 *
 * @param t Unused evaluation time.
 * @param x Input coordinate.
 * @param out Mapped flux.
 * @param ctx Unused context.
 */
static void
folded_map(double t, const double *x, double *out, void *ctx)
{
  out[0] = 0.1 + 40.0 * (x[0] - 0.15) * (x[0] - 0.15);
}

/**
 * Check physical membership under radial relabeling, theta cropping and a folded map.
 */
static void
test_tok_opoint_mapped_region_ho(void)
{
  // Set up a cylindrical equilibrium with analytically known flux surfaces.
  struct gkyl_efit_inp efit = {
    .filepath = "gyrokinetic/data/eqdsk/straight_cylinder.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .reflect = true,
  };
  struct gkyl_tok_geo_grid_inp inp = {
    .rclose = 0.5,
    .zmin = -1,
    .zmax = 1,
    .rleft = 0.001,
    .rmax = 1,
    .rright = 1,
  };
  gkyl_cart_modal_serendip(&inp.cbasis, 3, 1);
  struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&efit, &inp);
  TEST_ASSERT(geo != NULL);
  struct gkyl_position_map *pmap = gkyl_position_map_null_new();

  // Probe the interior, exterior and radial boundary of the physical slab.
  const double R[] = {0.75, 0.5, 0.75, sqrt(0.4), 0.75};
  const double Z[] = {0.5, 0.5, 1.2, 0.0, -0.5};
  const enum tok_point_membership expected[] = {
    TOK_POINT_INSIDE, TOK_POINT_OUTSIDE, TOK_POINT_OUTSIDE, TOK_POINT_INSIDE, TOK_POINT_INSIDE
  };

  // Shifted, rescaled and reversed logical labels describe the same physical slab.
  for (int variant = 0; variant < 4; ++variant) {
    double coefficients[][2] = {{1, 0}, {1, -10}, {2, 0}, {-1, 0.3}};
    double lower[] = {variant == 1 ? 10.1 : variant == 2 ? 0.05 : 0.1, -0.01, -M_PI};
    double upper[] = {variant == 1 ? 10.2 : variant == 2 ? 0.1 : 0.2, 0.01, M_PI};
    int cells[] = {2, 1, 4};
    gkyl_rect_grid_init(&inp.cgrid, 3, lower, upper, cells);
    pmap->maps[0] = affine_map;
    pmap->ctxs[0] = coefficients[variant];
    enum tok_point_membership actual[5];
    TEST_CHECK(tok_geometry_classify_points(geo, &inp, pmap, 3, 5, R, Z, actual));
    for (int k = 0; k < 5; ++k) {
      TEST_CHECK(actual[k] == expected[k]);
    }
  }

  // A crop preserves the complete block's theta normalization and excludes the discarded half.
  double coefficients[] = {1, 0}, lower[] = {0.1, -0.01, 0}, upper[] = {0.2, 0.01, M_PI};
  int cells[] = {2, 1, 4};
  gkyl_rect_grid_init(&inp.cgrid, 3, lower, upper, cells);
  inp.arc_frac_valid = true;
  inp.arc_frac_lo = 0;
  inp.arc_frac_hi = 1;
  inp.block_theta_lo = -M_PI;
  inp.block_theta_up = M_PI;
  pmap->ctxs[0] = coefficients;
  enum tok_point_membership cropped[5];
  TEST_CHECK(tok_geometry_classify_points(geo, &inp, pmap, 3, 5, R, Z, cropped));
  TEST_CHECK(cropped[0] == TOK_POINT_INSIDE);
  TEST_CHECK(cropped[4] == TOK_POINT_OUTSIDE);

  // A folded map must not be mistaken for a simple physical perimeter.
  pmap->maps[0] = folded_map;
  TEST_CHECK(!tok_geometry_classify_points(geo, &inp, pmap, 3, 5, R, Z, cropped));
  TEST_CHECK(cropped[0] == TOK_POINT_UNRESOLVED);

  // Release the map and equilibrium shared by these checks.
  gkyl_position_map_release(pmap);
  gkyl_tok_geo_release(geo);
}

/**
 * Check that a closed-core block excludes its inner hole and the exterior.
 */
static void
test_tok_opoint_core_hole_ho(void)
{
  // Construct an annular core block from the ASDEX equilibrium.
  struct gkyl_efit_inp efit = {
    .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_tok_geo_grid_inp inp = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_CORE,
    .rmin = 0,
    .rmax = 5,
    .rclose = 2.5,
    .rright = 2.5,
    .rleft = 0.7,
    .zmin = -1.3,
    .zmax = 1.0,
  };
  struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&efit, &inp);
  TEST_ASSERT(geo != NULL);
  double lower[] = {0.01, -0.01, -M_PI}, upper[] = {0.08, 0.01, M_PI};
  int cells[] = {2, 1, 4};
  gkyl_rect_grid_init(&inp.cgrid, 3, lower, upper, cells);
  gkyl_cart_modal_serendip(&inp.cbasis, 3, 1);
  struct gkyl_position_map *pmap = gkyl_position_map_null_new();

  // The magnetic axis is inside the outer contour but outside the annular block.
  double R[] = {geo->efit->rmaxis, 4.0}, Z[] = {geo->efit->zmaxis, 0.0};
  enum tok_point_membership membership[2];
  TEST_CHECK(tok_geometry_classify_points(geo, &inp, pmap, 3, 2, R, Z, membership));
  TEST_CHECK(membership[0] == TOK_POINT_OUTSIDE);
  TEST_CHECK(membership[1] == TOK_POINT_OUTSIDE);

  // A second block owns its contour state but borrows the immutable equilibrium.
  struct gkyl_tok_geo_grid_inp other = inp;
  other.use_cubics = true;
  struct gkyl_tok_geo *borrowed = tok_geo_new_from_efit(geo->efit, &other);
  TEST_ASSERT(borrowed != NULL);
  TEST_CHECK(borrowed->efit == geo->efit && !borrowed->owns_efit && geo->owns_efit);
  TEST_CHECK(borrowed->use_cubics && !geo->use_cubics);
  gkyl_tok_geo_release(borrowed);

  // Repeated block checks must not compact or otherwise mutate the shared catalogue.
  struct tok_critical_points points = {0};
  TEST_ASSERT(tok_geometry_critical_points(geo->efit, 32, &points));
  double R_before[100], Z_before[100], psi_before[100];
  int is_o_before[100];
  TEST_ASSERT(points.count <= 100);
  memcpy(R_before, points.R, points.count * sizeof(double));
  memcpy(Z_before, points.Z, points.count * sizeof(double));
  memcpy(psi_before, points.psi, points.count * sizeof(double));
  memcpy(is_o_before, points.is_o, points.count * sizeof(int));
  for (int repeat = 0; repeat < 2; ++repeat) {
    TEST_CHECK(tok_geometry_check_opoints_catalogue(geo, &inp, pmap, 3, false, &points));
    TEST_CHECK(memcmp(R_before, points.R, points.count * sizeof(double)) == 0);
    TEST_CHECK(memcmp(Z_before, points.Z, points.count * sizeof(double)) == 0);
    TEST_CHECK(memcmp(psi_before, points.psi, points.count * sizeof(double)) == 0);
    TEST_CHECK(memcmp(is_o_before, points.is_o, points.count * sizeof(int)) == 0);
  }
  tok_geometry_critical_points_release(&points);

  // Release the test geometry and identity map.
  gkyl_position_map_release(pmap);
  gkyl_tok_geo_release(geo);
}

/**
 * Check that 1x membership uses the fixed-flux curve, excluding its auxiliary radial width.
 */
static void
test_tok_opoint_world_slice_ho(void)
{
  // Prepare the cylindrical equilibrium and a one-dimensional theta grid.
  struct gkyl_efit_inp efit = {
    .filepath = "gyrokinetic/data/eqdsk/straight_cylinder.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .reflect = true,
  };
  struct gkyl_tok_geo_grid_inp inp = {
    .rclose = 0.5,
    .zmin = -1,
    .zmax = 1,
    .rleft = 0.001,
    .rmax = 1,
    .rright = 1,
  };
  struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&efit, &inp);
  TEST_ASSERT(geo != NULL);
  gkyl_cart_modal_serendip(&inp.cbasis, 3, 1);
  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  double lower[] = {-M_PI}, upper[] = {M_PI};
  int cells[] = {4};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);

  // Points on the requested curve are inside; an adjacent auxiliary flux surface is not.
  const double R[] = {sqrt(0.6), sqrt(0.60002), sqrt(0.6)};
  const double Z[] = {0.5, 0.5, 1.2};
  for (int shifted = 0; shifted < 2; ++shifted) {
    double shift = shifted ? 10.0 : 0.0, coefficients[] = {1.0, -shift};
    struct gkyl_gk_geometry_inp geometry = {.world = {0.15 + shift, 0.3}};
    inp.cgrid = gkyl_gk_geometry_augment_grid(grid, geometry);
    pmap->maps[0] = affine_map;
    pmap->ctxs[0] = coefficients;
    enum tok_point_membership result[3];
    TEST_CHECK(tok_geometry_classify_points(geo, &inp, pmap, 1, 3, R, Z, result));
    TEST_CHECK(result[0] == TOK_POINT_INSIDE);
    TEST_CHECK(result[1] == TOK_POINT_OUTSIDE);
    TEST_CHECK(result[2] == TOK_POINT_OUTSIDE);
  }

  // Off-slice monotonicity is irrelevant to a physical-region query of one fixed flux.
  struct gkyl_gk_geometry_inp geometry = {.world = {0.15, 0.3}};
  inp.cgrid = gkyl_gk_geometry_augment_grid(grid, geometry);
  pmap->maps[0] = folded_map;
  const double fixed_r = sqrt(0.4), fixed_z = 0.5;
  enum tok_point_membership result;
  TEST_CHECK(tok_geometry_classify_points(geo, &inp, pmap, 1, 1, &fixed_r, &fixed_z, &result));
  TEST_CHECK(result == TOK_POINT_INSIDE);

  // Release the map and equilibrium used by both slice checks.
  gkyl_position_map_release(pmap);
  gkyl_tok_geo_release(geo);
}

/**
 * Write two off-plane magnetic wells with the declared axis in one well.
 *
 * @param path Output GEQDSK filename.
 * @param mid Vertical center of the file grid [m].
 * @param orientation Source-height sign, +1 or -1.
 */
static void
write_axis_wells(const char *path, double mid, double orientation)
{
  // Write the grid, declared axis and one-dimensional profile arrays.
  FILE *file = fopen(path, "w");
  TEST_ASSERT(file != NULL);
  const int n = 65;
  double axis = mid + orientation * -0.2513;
  fprintf(
    file,
    "axis %d %d\n2 1 2 1 %.17g\n2.007 %.17g 0 0.00018 1\n1 0 0 2.007 0\n%.17g 0 0.00018 0 0\n", n,
    n, mid, axis, axis
  );
  for (int k = 0; k < 4 * n; ++k) {
    fprintf(file, "%d\n", k < n ? 1 : 0);
  }

  // Sample the two-well flux on the R-Z grid in the requested orientation.
  for (int iz = 0; iz < n; ++iz) {
    double z = orientation * (-0.5 + (double)iz / (n - 1));
    double well = (z + 0.2513) * (z + 0.0201);
    for (int ir = 0; ir < n; ++ir) {
      double r = 1.0 + 2.0 * ir / (n - 1) - 2.007;
      fprintf(file, "%.17g\n", r * r + well * well);
    }
  }

  // Finish with a constant safety-factor profile and no boundary or limiter records.
  for (int k = 0; k < n; ++k) {
    fputs("1\n", file);
  }
  fputs("0 0\n", file);
  TEST_ASSERT(fclose(file) == 0);
}

/**
 * Check that reflection exempts the source magnetic axis rather than a nearby secondary O-point.
 */
static void
test_tok_opoint_reflected_axis_ho(void)
{
  // Reserve a temporary equilibrium file for the source-transform variants.
  char path[] = "/tmp/gkyl_opoint_axis_XXXXXX";
  int fd = mkstemp(path);
  TEST_ASSERT(fd >= 0);
  close(fd);

  // Exercise translated grids, both source orientations and reflection on or off.
  for (int shifted = 0; shifted < 2; ++shifted) {
    double mid = shifted ? 0.7 : 0.0;
    for (int upper = 0; upper < 2; ++upper) {
      double orientation = upper ? -1.0 : 1.0;
      write_axis_wells(path, mid, orientation);
      for (int reflected = 0; reflected < 2; ++reflected) {
        struct gkyl_efit_inp inp = {
          .rz_poly_order = 2,
          .flux_poly_order = 1,
          .eqdsk_cocos_index = 3,
          .reflect = reflected,
        };
        snprintf(inp.filepath, sizeof inp.filepath, "%s", path);
        struct gkyl_efit *efit = gkyl_efit_new(&inp);
        TEST_ASSERT(efit != NULL);

        // Distinguish the retained source-axis height from the geometry's reflected height.
        double expected_z = reflected ? -0.2513 : mid + orientation * -0.2513;
        TEST_CHECK(fabs(efit->zmaxis_source - expected_z) < 1e-14);
        TEST_CHECK(fabs(efit->zmaxis - (reflected ? 0.0 : expected_z)) < 1e-14);

        // The secondary O-point near the artificial plane must not win the exemption.
        double R[100], Z[100], psi[100];
        int is_o[100];
        int count = gkyl_efit_critical_points(efit, 100, R, Z, psi, is_o);
        TEST_ASSERT(count > 0 && count <= 100);
        int axis = tok_geometry_axis_index(efit, count, R, Z, is_o);
        TEST_ASSERT(axis >= 0);
        TEST_CHECK(fabs(R[axis] - 2.007) < efit->rzgrid_cubic.dx[0]);
        TEST_CHECK(fabs(Z[axis] - expected_z) < efit->rzgrid_cubic.dx[1]);

        // Ensure the fixture still contains another O-point competing for the exemption.
        int other = 0;
        for (int k = 0; k < count; ++k) {
          other += is_o[k] && k != axis;
        }
        TEST_CHECK(other >= 1);

        gkyl_efit_release(efit);
      }
    }
  }

  // Remove the temporary equilibrium after all variants have been checked.
  unlink(path);
}

/**
 * Compare forced catalogue growth with a fully stored scan, including deduplication.
 */
static void
test_tok_opoint_catalogue_growth_ho(void)
{
  struct gkyl_efit_inp inp = {
    .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_efit *efit = gkyl_efit_new(&inp);
  TEST_ASSERT(efit != NULL);

  // One entry forces overflow; the generous reference stores every candidate.
  double R[100], Z[100], psi[100];
  int is_o[100];
  int count = gkyl_efit_critical_points(efit, 100, R, Z, psi, is_o);
  TEST_ASSERT(count > 1 && count <= 100);
  struct tok_critical_points points = {0};
  TEST_ASSERT(tok_geometry_critical_points(efit, 1, &points));
  TEST_CHECK(points.count == count);
  TEST_CHECK(points.capacity >= count);
  for (int k = 0; k < count; ++k) {
    TEST_CHECK(points.R[k] == R[k] && points.Z[k] == Z[k]);
    TEST_CHECK(points.psi[k] == psi[k] && points.is_o[k] == is_o[k]);
  }

  // Clearing permits safe reuse and release of an already empty catalogue.
  tok_geometry_critical_points_release(&points);
  TEST_CHECK(points.count == 0 && points.R == NULL);
  tok_geometry_critical_points_release(&points);
  gkyl_efit_release(efit);
}

TEST_LIST = {
  {"test_tok_opoint_catalogue_growth_ho", test_tok_opoint_catalogue_growth_ho},
  {"test_tok_opoint_mapped_region_ho", test_tok_opoint_mapped_region_ho},
  {"test_tok_opoint_core_hole_ho", test_tok_opoint_core_hole_ho},
  {"test_tok_opoint_reflected_axis_ho", test_tok_opoint_reflected_axis_ho},
  {"test_tok_opoint_world_slice_ho", test_tok_opoint_world_slice_ho},
  {NULL, NULL}
};

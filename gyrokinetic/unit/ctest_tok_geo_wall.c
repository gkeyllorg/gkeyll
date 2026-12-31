#include <acutest.h>
#include <gkyl_efit.h>
#include <gkyl_efit_priv.h>
#include <gkyl_tok_geo_priv.h>
#include <gkyl_tok_geo_optional_priv.h>

#include <math.h>
#include <stdbool.h>
#include <stddef.h>

// These fixtures borrow stack arrays. They contain no equilibrium fields and
// must not be passed to gkyl_efit_release: wall predicates need only the outline.
static struct gkyl_efit
wall(int n, double *R, double *Z)
{
  return (struct gkyl_efit){
    .limiter_status = 1,
    .limiter_n = n,
    .limiter_R = R,
    .limiter_Z = Z,
    .rdim = 4.0,
    .zdim = 4.0,
  };
}

static void
check_point(const struct gkyl_efit *efit, double R, double Z, bool expected)
{
  const double p[2] = {R, Z};
  TEST_CHECK(tok_wall_point_inside(efit, p, NULL) == expected);
  TEST_MSG("point (%g, %g): expected inside=%d", R, Z, expected);
}

static void
check_segment(const struct gkyl_efit *efit, const double a[2], const double b[2], bool expected)
{
  TEST_CHECK(tok_wall_segment_inside(efit, a, b, NULL) == expected);
  TEST_MSG("segment (%g, %g) -> (%g, %g): expected inside=%d", a[0], a[1], b[0], b[1], expected);
  TEST_CHECK(tok_wall_segment_inside(efit, b, a, NULL) == expected);
  TEST_MSG(
    "reversed segment (%g, %g) -> (%g, %g): expected inside=%d", b[0], b[1], a[0], a[1], expected
  );
}

static void
test_tok_wall_square_points_and_winding_ho(void)
{
  // No repeated closing vertex: the last-to-first edge must be included.
  double R[] = {1.0, 3.0, 3.0, 1.0};
  double Z[] = {-1.0, -1.0, 1.0, 1.0};
  for (int reversed = 0; reversed < 2; ++reversed) {
    double r[4], z[4];
    for (int i = 0; i < 4; ++i) {
      int j = reversed ? 3 - i : i;
      r[i] = R[j];
      z[i] = Z[j];
    }
    struct gkyl_efit efit = wall(4, r, z);
    check_point(&efit, 2.0, 0.0, true);
    check_point(&efit, 1.0, 0.0, true);
    check_point(&efit, 3.0, 0.0, true);
    check_point(&efit, 2.0, -1.0, true);
    check_point(&efit, 2.0, 1.0, true);
    for (int i = 0; i < 4; ++i) {
      check_point(&efit, R[i], Z[i], true);
    }
    check_point(&efit, 0.9, 0.0, false);
    check_point(&efit, 3.1, 0.0, false);
    check_point(&efit, 2.0, -1.1, false);
    check_point(&efit, 2.0, 1.1, false);
  }
}

static void
test_tok_wall_square_segments_ho(void)
{
  double R[] = {1.0, 3.0, 3.0, 1.0};
  double Z[] = {-1.0, -1.0, 1.0, 1.0};
  struct gkyl_efit efit = wall(4, R, Z);
  const double center[] = {2.0, 0.0}, interior[] = {2.5, 0.5};
  const double lo[] = {1.0, -1.0}, hi[] = {3.0, 1.0};
  const double left_lo[] = {1.0, -0.75}, left_hi[] = {1.0, 0.75};
  const double bottom_lo[] = {1.0, -1.0}, bottom_hi[] = {3.0, -1.0};
  const double outside[] = {3.5, 0.0}, other_outside[] = {0.5, 0.0};
  const double extended_bottom[] = {3.5, -1.0};
  check_segment(&efit, center, interior, true);
  check_segment(&efit, lo, hi, true);
  check_segment(&efit, left_lo, left_hi, true); // closing boundary edge
  check_segment(&efit, bottom_lo, bottom_hi, true);
  check_segment(&efit, center, outside, false);
  check_segment(&efit, other_outside, outside, false); // crosses vessel
  check_segment(&efit, bottom_lo, extended_bottom, false);

  // Touching a polygon vertex alone cannot make an exterior segment valid.
  const double tangent_a[] = {0.5, -0.5}, tangent_b[] = {1.5, -1.5};
  check_segment(&efit, tangent_a, tangent_b, false);
}

static void
test_tok_wall_concave_segments_ho(void)
{
  // A narrow notch removes 2<R<2.2, 1<Z<=3 from a rectangular vessel.
  double R[] = {1.0, 4.0, 4.0, 2.2, 2.2, 2.0, 2.0, 1.0};
  double Z[] = {0.0, 0.0, 3.0, 3.0, 1.0, 1.0, 3.0, 3.0};
  struct gkyl_efit efit = wall(8, R, Z);
  const double a[] = {1.75, 2.0}, b[] = {2.45, 2.0};
  check_point(&efit, a[0], a[1], true);
  check_point(&efit, b[0], b[1], true);
  check_point(&efit, 2.1, 2.0, false);
  check_segment(&efit, a, b, false);

  // Here even the midpoint is inside: checking only endpoints and midpoint
  // misses the short exterior interval near the first third of the segment.
  const double long_a[] = {1.25, 2.0}, long_b[] = {3.75, 2.0};
  check_point(&efit, long_a[0], long_a[1], true);
  check_point(&efit, long_b[0], long_b[1], true);
  check_point(&efit, 2.5, 2.0, true);
  check_segment(&efit, long_a, long_b, false);

  // Both endpoints lie on the notch boundary; the open segment is outside.
  const double notch_a[] = {2.0, 2.0}, notch_b[] = {2.2, 2.0};
  check_point(&efit, notch_a[0], notch_a[1], true);
  check_point(&efit, notch_b[0], notch_b[1], true);
  check_segment(&efit, notch_a, notch_b, false);

  // The notch floor is admissible boundary, and merely touching the reflex
  // vertex (2,1) while remaining inside on both sides is also admissible.
  const double floor_a[] = {1.5, 1.0}, floor_b[] = {3.5, 1.0};
  const double touch_a[] = {1.5, 1.5}, touch_b[] = {2.5, 0.5};
  check_segment(&efit, floor_a, floor_b, true);
  check_segment(&efit, touch_a, touch_b, true);

  // Reversing polygon winding must preserve a concave segment rejection.
  double reverse_R[8], reverse_Z[8];
  for (int i = 0; i < 8; ++i) {
    reverse_R[i] = R[7 - i];
    reverse_Z[i] = Z[7 - i];
  }
  struct gkyl_efit reverse = wall(8, reverse_R, reverse_Z);
  check_segment(&reverse, long_a, long_b, false);
  check_segment(&reverse, touch_a, touch_b, true);
}

static void
test_tok_wall_collinear_boundary_vertices_ho(void)
{
  // Extra collinear vertices and an explicitly repeated closing vertex must
  // not create a hole or make a boundary-contained segment leave the vessel.
  double R[] = {1.0, 2.0, 3.0, 3.0, 3.0, 1.0, 1.0};
  double Z[] = {-1.0, -1.0, -1.0, 0.0, 1.0, 1.0, -1.0};
  struct gkyl_efit efit = wall(7, R, Z);
  const double a[] = {1.25, -1.0}, b[] = {2.75, -1.0};
  const double right_a[] = {3.0, -0.75}, right_b[] = {3.0, 0.75};
  check_point(&efit, 2.0, 0.0, true);
  check_point(&efit, 2.0, -1.0, true);
  check_point(&efit, 2.0, -1.1, false);
  check_segment(&efit, a, b, true);
  check_segment(&efit, right_a, right_b, true);
}

static void
test_tok_wall_zero_length_segments_ho(void)
{
  double R[] = {1.0, 3.0, 3.0, 1.0};
  double Z[] = {-1.0, -1.0, 1.0, 1.0};
  struct gkyl_efit efit = wall(4, R, Z);
  const double inside[] = {2.0, 0.0}, edge[] = {1.0, 0.0};
  const double vertex[] = {1.0, -1.0}, outside[] = {0.5, 0.0};
  check_segment(&efit, inside, inside, true);
  check_segment(&efit, edge, edge, true);
  check_segment(&efit, vertex, vertex, true);
  check_segment(&efit, outside, outside, false);
}

static void
test_tok_wall_unavailable_and_malformed_walls_ho(void)
{
  double R[] = {1.0, 3.0, 3.0, 1.0};
  double Z[] = {-1.0, -1.0, 1.0, 1.0};
  const double a[] = {2.0, 0.0}, b[] = {2.5, 0.5};
  for (int invalid = 0; invalid < 7; ++invalid) {
    struct gkyl_efit efit = wall(4, R, Z);
    switch (invalid) {
      case 0:
        efit.limiter_status = 0;
        break;
      case 1:
        efit.limiter_status = -1;
        break;
      case 2:
        efit.limiter_n = 0;
        break;
      case 3:
        efit.limiter_n = 1;
        break;
      case 4:
        efit.limiter_n = 2;
        break;
      case 5:
        efit.limiter_R = NULL;
        break;
      case 6:
        efit.limiter_Z = NULL;
        break;
    }
    check_point(&efit, a[0], a[1], false);
    check_segment(&efit, a, b, false);
    check_segment(&efit, a, a, false);
  }

  // A claimed-valid status must not allow nonfinite wall coordinates to
  // produce an apparent interior via partial ray crossings.
  struct gkyl_efit efit = wall(4, R, Z);
  R[0] = NAN;
  check_point(&efit, a[0], a[1], false);
  check_segment(&efit, a, b, false);
  R[0] = 1.0;
  Z[2] = INFINITY;
  check_point(&efit, a[0], a[1], false);
  check_segment(&efit, a, b, false);
}

static void
test_tok_wall_nonfinite_query_points_ho(void)
{
  double R[] = {1.0, 3.0, 3.0, 1.0};
  double Z[] = {-1.0, -1.0, 1.0, 1.0};
  struct gkyl_efit efit = wall(4, R, Z);
  const double good[] = {2.0, 0.0};
  const double bad[][2] = {{NAN, 0.0},       {2.0, NAN},      {INFINITY, 0.0},
                           {-INFINITY, 0.0}, {2.0, INFINITY}, {2.0, -INFINITY}};
  for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); ++i) {
    check_point(&efit, bad[i][0], bad[i][1], false);
    check_segment(&efit, good, bad[i], false);
    check_segment(&efit, bad[i], bad[i], false);
  }
}

static void
test_tok_wall_quadratic_excursion_between_nodes_ho(void)
{
  double R[] = {1, 4, 4, 1}, Z[] = {0, 0, 1, 1};
  struct gkyl_efit e = wall(4, R, Z);
  // z(t)=1.0625-(t-.25)^2: all three nodes inside, but z(.25)>1.
  double a[] = {1.25, 1.0}, m[] = {2.5, 1.0}, b[] = {3.75, .5};
  TEST_CHECK(tok_wall_point_inside(&e, a, NULL));
  TEST_CHECK(tok_wall_point_inside(&e, m, NULL));
  TEST_CHECK(tok_wall_point_inside(&e, b, NULL));
  TEST_CHECK(!tok_wall_curve_inside(&e, a, m, b, NULL));
  TEST_CHECK(!tok_wall_curve_inside(&e, b, m, a, NULL));
  // Move down to exact tangency, then further into the vessel.
  a[1] -= .0625;
  m[1] -= .0625;
  b[1] -= .0625;
  TEST_CHECK(tok_wall_curve_inside(&e, a, m, b, NULL));
  a[1] -= .1;
  m[1] -= .1;
  b[1] -= .1;
  TEST_CHECK(tok_wall_curve_inside(&e, a, m, b, NULL));
  // Straight edge is a degenerate quadratic and may lie on the wall.
  a[1] = m[1] = b[1] = 0.0;
  TEST_CHECK(tok_wall_curve_inside(&e, a, m, b, NULL));
  // Collinear nodes in the vessel can still overshoot past a wall vertex.
  double c[] = {4.0, .5}, n[] = {4.0, .5}, d[] = {3.5, .5};
  TEST_CHECK(!tok_wall_curve_inside(&e, c, n, d, NULL));
}

// Containment is opt-in. Without the request no outline is consulted, whatever
// state it is in; with it, only an outline that can bound a region is accepted.
static void
test_tok_wall_vessel_outline_declaration_ho(void)
{
  double R[] = {0.0, 1.0, 1.0, 0.0}, Z[] = {0.0, 0.0, 1.0, 1.0};
  struct gkyl_efit usable = wall(4, R, Z); // status 1, 4 vertices
  struct gkyl_efit absent = wall(4, R, Z);
  absent.limiter_status = 0;
  absent.limiter_n = 0;
  struct gkyl_efit degenerate = wall(4, R, Z);
  degenerate.limiter_status = 2;
  degenerate.limiter_n = 1;
  struct gkyl_efit malformed = wall(4, R, Z);
  malformed.limiter_status = -1;
  malformed.limiter_n = 0;

  struct gkyl_tok_geo_grid_inp silent = {0};
  struct gkyl_tok_geo_grid_inp enforced = {0};
  enforced.enforce_wall = true;

  // Not requested: never enforced, never rejected.
  TEST_CHECK(gkyl_tok_wall_policy_for(&silent, &usable) == GKYL_TOK_WALL_POLICY_NOT_ENFORCED);
  TEST_CHECK(gkyl_tok_wall_policy_for(&silent, &absent) == GKYL_TOK_WALL_POLICY_NOT_ENFORCED);
  TEST_CHECK(gkyl_tok_wall_policy_for(&silent, &degenerate) == GKYL_TOK_WALL_POLICY_NOT_ENFORCED);
  TEST_CHECK(gkyl_tok_wall_policy_for(&silent, &malformed) == GKYL_TOK_WALL_POLICY_NOT_ENFORCED);
  TEST_CHECK(gkyl_tok_wall_policy_for(NULL, &usable) == GKYL_TOK_WALL_POLICY_NOT_ENFORCED);

  // Requested: enforced against a usable outline, rejected against anything else.
  TEST_CHECK(gkyl_tok_wall_policy_for(&enforced, &usable) == GKYL_TOK_WALL_POLICY_ENFORCE);
  TEST_CHECK(gkyl_tok_wall_policy_for(&enforced, &absent) == GKYL_TOK_WALL_POLICY_REJECT_UNUSABLE);
  TEST_CHECK(
    gkyl_tok_wall_policy_for(&enforced, &degenerate) == GKYL_TOK_WALL_POLICY_REJECT_UNUSABLE
  );
  TEST_CHECK(
    gkyl_tok_wall_policy_for(&enforced, &malformed) == GKYL_TOK_WALL_POLICY_REJECT_MALFORMED
  );
  TEST_CHECK(gkyl_tok_wall_policy_for(&enforced, NULL) == GKYL_TOK_WALL_POLICY_REJECT_UNUSABLE);

  // The usability predicate itself, which every site now shares.
  TEST_CHECK(gkyl_tok_wall_usable(&usable));
  TEST_CHECK(!gkyl_tok_wall_usable(&absent));
  TEST_CHECK(!gkyl_tok_wall_usable(&degenerate));
  TEST_CHECK(!gkyl_tok_wall_usable(&malformed));
  TEST_CHECK(!gkyl_tok_wall_usable(NULL));

  // A 2-vertex outline cannot bound a region even though it parses.
  struct gkyl_efit two = wall(4, R, Z);
  two.limiter_n = 2;
  TEST_CHECK(!gkyl_tok_wall_usable(&two));
}

// A declared plate and its pocket (2026-10-05). The outline is an octagon
// inscribed in the unit circle about (2,0); the plate spans its bottom edge
// and bows below the chord by `plate_bow`, as a real target bows past a coarse
// outline. The chord's sagitta band is 1-cos(pi/8) = 0.0761.
static double plate_bow;
static const double oct_c = 0.92387953251128674; // cos(pi/8)

static void
bowed_plate(double s, double *RZ)
{
  const double a = 2.0 - 0.38268343236508978, b = 2.0 + 0.38268343236508978; // 2 -/+ sin(pi/8)
  RZ[0] = a + s * (b - a);
  RZ[1] = -oct_c - 4.0 * s * (1.0 - s) * plate_bow;
}

// Force the pocket builder's early return before any valid polygon is installed.
static void
nonfinite_plate(double s, double *rz)
{
  rz[0] = NAN;
  rz[1] = s;
}

// Release a context's polygon before reusing the same containment scope.
static void
build_and_release_pocket(const struct gkyl_efit *efit, struct tok_wall_context *context)
{
  struct tok_wall_plate_report report;
  TEST_ASSERT(
    tok_wall_pocket_build(efit, bowed_plate, false, 0, 0, NULL, &context->pockets[0], &report)
  );
  tok_wall_context_release(context);
}

static void
test_tok_wall_declared_plate_pocket_ho(void)
{
  double R[8], Z[8];
  for (int k = 0; k < 8; ++k) {
    double th = -5.0 * M_PI / 8.0 + k * M_PI / 4.0;
    R[k] = 2.0 + cos(th);
    Z[k] = sin(th);
  }
  struct gkyl_efit e = wall(8, R, Z);
  const double sag = 1.0 - oct_c, chord = -oct_c;

  // Inside the band: the pocket builds. A node ON the plate becomes a vertex.
  plate_bow = 0.5 * sag;
  double node[2];
  bowed_plate(0.3, node);
  struct tok_wall_context context = {0};
  struct tok_wall_pocket *pk = &context.pockets[0];
  const struct tok_wall_context *active_wall = NULL;
  struct tok_wall_plate_report rep;
  TEST_CHECK(tok_wall_pocket_build(&e, bowed_plate, false, 0, 1, node, pk, &rep));
  TEST_CHECK(pk->n >= 3);
  TEST_CHECK(!rep.beyond_band);

  // Between the chord and the plate: outside the outline, inside the pocket.
  const double between[2] = {2.0, chord - 0.5 * plate_bow};
  const double beyond[2] = {2.0, chord - 1.5 * plate_bow}; // still inside the band
  const double centre[2] = {2.0, 0.0};
  TEST_CHECK(!tok_wall_point_inside(&e, between, active_wall));
  TEST_CHECK(!tok_wall_segment_inside(&e, centre, between, active_wall));
  active_wall = &context;
  TEST_CHECK(tok_wall_point_inside(&e, between, active_wall));
  TEST_CHECK(tok_wall_segment_inside(&e, centre, between, active_wall));

  // Saddle filtering uses the strict EFIT outline predicate, not the
  // declared-plate region accepted by represented-grid containment.
  TEST_CHECK(
    !efit_outline_contains(e.limiter_n, e.limiter_R, e.limiter_Z, between[0], between[1], 0, 0)
  );

  // A different equilibrium must not inherit this block's declared plate,
  // even when its vessel coordinates are identical.
  struct gkyl_efit other = wall(8, R, Z);
  const double halfway[2] = {2.0, 0.5 * between[1]};
  TEST_CHECK(!tok_wall_point_inside(&other, between, active_wall));
  TEST_CHECK(!tok_wall_segment_inside(&other, centre, between, active_wall));
  TEST_CHECK(!tok_wall_curve_inside(&other, centre, halfway, between, active_wall));

  // Building or rejecting another pocket must restore the active region.
  struct tok_wall_pocket failed;
  struct tok_wall_plate_report failed_report;
  TEST_CHECK(
    !tok_wall_pocket_build(&other, nonfinite_plate, false, 0, 0, NULL, &failed, &failed_report)
  );
  TEST_CHECK(failed.n == 0);
  tok_wall_pocket_release(&failed);
  TEST_CHECK(tok_wall_point_inside(&e, between, active_wall));
  TEST_ASSERT(tok_wall_pocket_build(&other, bowed_plate, false, 0, 0, NULL, &failed, &failed_report)
  );
  TEST_CHECK(tok_wall_point_inside(&e, between, active_wall));
  TEST_CHECK(!tok_wall_point_inside(&other, between, active_wall));
  tok_wall_pocket_release(&failed);
  // Past the plate is outside, though the outline's band would have covered it:
  // grid points are judged to roundoff.
  TEST_CHECK(!tok_wall_point_inside(&e, beyond, active_wall));
  TEST_CHECK(!tok_wall_segment_inside(&e, centre, beyond, active_wall));
  // The node on the plate, and segments and curves leaving it inward.
  TEST_CHECK(tok_wall_point_inside(&e, node, active_wall));
  TEST_CHECK(tok_wall_segment_inside(&e, node, centre, active_wall));
  const double mid[2] = {0.5 * (node[0] + centre[0]) + 0.01, 0.5 * (node[1] + centre[1])};
  TEST_CHECK(tok_wall_curve_inside(&e, node, mid, centre, active_wall));
  TEST_CHECK(!tok_wall_segment_inside(&e, node, beyond, active_wall));
  // Away from the plate the outline alone decides, to roundoff.
  const double side[2] = {2.0 + oct_c + 1e-4, 0.0}; // past the right chord, inside its band
  TEST_CHECK(!tok_wall_point_inside(&e, side, active_wall));
  active_wall = NULL;
  TEST_CHECK(!tok_wall_point_inside(&e, between, active_wall));
  tok_wall_pocket_release(pk);
  TEST_CHECK(pk->n == 0);

  // A completed scope must not widen subsequent strict wall tests or retain
  // a pointer to released caller storage (also checked under ASan).
  build_and_release_pocket(&e, &context);
  active_wall = &context;
  TEST_CHECK(!tok_wall_point_inside(&e, between, active_wall));
  TEST_CHECK(!tok_wall_point_inside(&e, side, active_wall));

  // A plate past the outline's band is reported, and its pocket still built
  // (user decision 2026-10-06): the worst point is the plate's apex, half a
  // sagitta past the band.
  plate_bow = 1.5 * sag;
  TEST_CHECK(tok_wall_pocket_build(&e, bowed_plate, false, 0, 0, 0, pk, &rep));
  TEST_CHECK(pk->n >= 3);
  TEST_CHECK(rep.beyond_band);
  TEST_CHECK(rep.rz[1] < chord - sag);
  TEST_CHECK(fabs(rep.beyond_m - 0.5 * sag) < 1e-3 * sag);
  TEST_MSG("rz = (%g, %g) beyond %g outside %g", rep.rz[0], rep.rz[1], rep.beyond_m, rep.outside_m);
  const double past[2] = {2.0, chord - 1.2 * sag}; // in the pocket, past the band
  active_wall = &context;
  TEST_CHECK(tok_wall_point_inside(&e, past, active_wall));

  // Reporting must ignore even an active pocket belonging to this equilibrium:
  // the declared plate cannot hide its own excess beyond the outline's band.
  struct tok_wall_pocket repeated;
  struct tok_wall_plate_report repeated_report;
  TEST_ASSERT(tok_wall_pocket_build(&e, bowed_plate, false, 0, 0, NULL, &repeated, &repeated_report)
  );
  TEST_CHECK(repeated_report.beyond_band);
  TEST_CHECK(repeated_report.beyond_m == rep.beyond_m);
  TEST_CHECK(repeated_report.outside_m == rep.outside_m);
  TEST_CHECK(tok_wall_point_inside(&e, past, active_wall));
  TEST_CHECK(!tok_wall_point_inside(&e, side, active_wall));
  tok_wall_pocket_release(&repeated);

  active_wall = NULL;
  tok_wall_pocket_release(pk);
}

TEST_LIST = {
  {"test_tok_wall_square_points_and_winding_ho", test_tok_wall_square_points_and_winding_ho},
  {"test_tok_wall_square_segments_ho", test_tok_wall_square_segments_ho},
  {"test_tok_wall_concave_segments_ho", test_tok_wall_concave_segments_ho},
  {"test_tok_wall_collinear_boundary_vertices_ho", test_tok_wall_collinear_boundary_vertices_ho},
  {"test_tok_wall_zero_length_segments_ho", test_tok_wall_zero_length_segments_ho},
  {"test_tok_wall_unavailable_and_malformed_walls_ho",
   test_tok_wall_unavailable_and_malformed_walls_ho},
  {"test_tok_wall_nonfinite_query_points_ho", test_tok_wall_nonfinite_query_points_ho},
  {"test_tok_wall_quadratic_excursion_between_nodes_ho",
   test_tok_wall_quadratic_excursion_between_nodes_ho},
  {"test_tok_wall_vessel_outline_declaration_ho", test_tok_wall_vessel_outline_declaration_ho},
  {"test_tok_wall_declared_plate_pocket_ho", test_tok_wall_declared_plate_pocket_ho},
  {NULL, NULL}
};

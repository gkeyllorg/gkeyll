#include <acutest.h>
#include <gkyl_gyrokinetic_multib.h>

#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static struct gkyl_gk_block_geom *
make_pair_dir(int dir, bool extended0, bool extended1)
{
  struct gkyl_gk_block_geom *bgeom = gkyl_gk_block_geom_new(2, 2);
  for (int b = 0; b < 2; ++b) {
    struct gkyl_gk_block_geom_info info = {
      .lower = {0.0, -1.0},
      .upper = {1.0, 1.0},
      .cells = {2, 2},
      .geometry =
        {
          .geometry_id = GKYL_GEOMETRY_TOKAMAK,
          .tok_grid_info =
            {
              .ftype = GKYL_GEOMETRY_TOKAMAK_CORE_L,
              .straight_xpt_ray = b ? extended1 : extended0,
              .redistribute_theta = b ? extended1 : extended0,
            },
          .is_verbose = true, // the tests read the preflight report
        },
    };
    for (int d = 0; d < 2; ++d) {
      for (int e = 0; e < 2; ++e) {
        info.connections[d][e] = (struct gkyl_target_edge){.dir = d, .edge = GKYL_PHYSICAL};
      }
    }
    info.connections[dir][b ? 0 : 1] = (struct gkyl_target_edge){
      .bid = 1 - b,
      .dir = dir,
      .edge = b ? GKYL_UPPER_POSITIVE : GKYL_LOWER_POSITIVE,
    };
    gkyl_gk_block_geom_set_block(bgeom, b, &info);
  }
  return bgeom;
}

static struct gkyl_gk_block_geom *
make_pair(bool extended0, bool extended1)
{
  return make_pair_dir(0, extended0, extended1);
}

/**
 * Check preflight results and the stream used for the corresponding diagnostic.
 *
 * @param inp Multiblock declaration to check.
 * @param expected Expected return value: one for success, zero for refusal.
 * @param summary Diagnostic text expected only on stdout for success, stderr for refusal.
 */
static void
check_preflight_report(const struct gkyl_gyrokinetic_multib *inp, int expected, const char *summary)
{
  // Keep the streams separate so the test enforces the verbosity/error policy.
  FILE *streams[] = {stdout, stderr}, *capture[2];
  int descriptors[] = {STDOUT_FILENO, STDERR_FILENO}, saved[2];
  for (int s = 0; s < 2; ++s) {
    capture[s] = tmpfile();
    TEST_ASSERT(capture[s] != NULL);
    fflush(streams[s]);
    saved[s] = dup(descriptors[s]);
    TEST_ASSERT(saved[s] >= 0);
    TEST_ASSERT(dup2(fileno(capture[s]), descriptors[s]) >= 0);
  }

  int actual = gkyl_gyrokinetic_multib_app_geometry_preflight(inp);

  // Restore the test runner's output before reporting assertion failures.
  char report[2][16384];
  for (int s = 0; s < 2; ++s) {
    fflush(streams[s]);
    TEST_ASSERT(dup2(saved[s], descriptors[s]) >= 0);
    close(saved[s]);
    rewind(capture[s]);
    size_t len = fread(report[s], 1, sizeof(report[s]) - 1, capture[s]);
    report[s][len] = '\0';
    fclose(capture[s]);
  }

  int selected = expected ? 0 : 1;
  TEST_CHECK(actual == expected);
  TEST_MSG("preflight returned %d; expected %d\n%s", actual, expected, report[selected]);
  TEST_CHECK(strstr(report[selected], summary) != NULL);
  TEST_MSG(
    "missing summary on %s: %s\nactual report: %s", expected ? "stdout" : "stderr", summary,
    report[selected]
  );
  TEST_CHECK(strstr(report[1 - selected], summary) == NULL);
  TEST_MSG("summary appeared on %s: %s", expected ? "stderr" : "stdout", summary);
}

static void
check_constructors_reject(struct gkyl_gk_block_geom *bgeom)
{
  // No communicator is supplied: both constructors must reject BEFORE any
  // communicator access, reference acquisition, or geometry construction.
  struct gkyl_gyrokinetic_multib inp = {.cdim = 2, .gk_block_geom = bgeom};
  TEST_CHECK(gkyl_gyrokinetic_multib_app_new_geom(&inp) == NULL);
  TEST_CHECK(gkyl_gyrokinetic_multib_app_new(&inp) == NULL);
}

static void
test_uniform_ho(void)
{
  for (int extended = 0; extended < 2; ++extended) {
    struct gkyl_gk_block_geom *bgeom = make_pair(extended, extended);
    struct gkyl_gyrokinetic_multib inp = {.cdim = 2, .gk_block_geom = bgeom};
    check_preflight_report(
      &inp, 1,
      "GKYL_GEOMETRY_PREFLIGHT status=PASS scope=declaration num_blocks=2 "
      "strict=1 interfaces_examined=1 mixed=0"
    );
    gkyl_gk_block_geom_release(bgeom);
  }
}

// A mixed interface whose shared row is built twice is fatal. A THETA interface
// joins two different rows, so nothing there can come from one trace builder.
static void
test_mixed_unshared_ho(void)
{
  struct gkyl_gk_block_geom *bgeom = make_pair_dir(1, true, false);
  struct gkyl_gyrokinetic_multib inp = {.cdim = 2, .gk_block_geom = bgeom};
  check_preflight_report(
    &inp, 0,
    "GKYL_GEOMETRY_PREFLIGHT status=FAIL scope=declaration num_blocks=2 "
    "strict=1 interfaces_examined=1 mixed=1 unshared=1"
  );
  check_constructors_reject(bgeom);
  // Rejection must leave the caller's declaration usable and owned: the same
  // check gives the same answer again, and the caller can still release it.
  TEST_CHECK(gkyl_gk_block_geom_check_consistency(bgeom) == 0);
  gkyl_gk_block_geom_release(bgeom);
}

// A mixed declaration is only a defect when the two blocks build their shared
// separatrix row SEPARATELY.  A radial interface takes that row from one trace
// builder. Here extended participation is requested explicitly with
// redistribute_theta; straight_xpt_ray alone uses main's reviewed construction.
// Historically 3-of-6 straight_xpt_ray -- asdex's and tcv's deliberate
// declaration -- is a supported configuration.  The measured stake: the same X-point cut is 7.7e-05
// (asdex) / 3.1e-03 (tcv) cells with the row shared and 0.83 / 2.04 cells
// without it, against a 0.01 cell tolerance.
static void
test_mixed_shared_row_ho(void)
{
  struct gkyl_gk_block_geom *bgeom = make_pair(true, false);
  struct gkyl_gyrokinetic_multib inp = {.cdim = 2, .gk_block_geom = bgeom};
  check_preflight_report(
    &inp, 1,
    "GKYL_GEOMETRY_PREFLIGHT status=PASS scope=declaration num_blocks=2 "
    "strict=1 interfaces_examined=1 mixed=1 unshared=0"
  );
  gkyl_gk_block_geom_release(bgeom);

  // A row can only be reused when it is the SAME curve. Differing equilibrium
  // descriptors leave the interface unshared, and strict still fails.
  const char *field[] = {"filepath",    "reflect",    "rz_poly_order", "flux_poly_order",
                         "xpt_bound_n", "use_cubics", "wall_filepath"};
  for (size_t i = 0; i < sizeof(field) / sizeof(field[0]); ++i) {
    bgeom = make_pair(true, false);
    struct gkyl_gk_block_geom_info b0 = *gkyl_gk_block_geom_get_block(bgeom, 0);
    struct gkyl_gk_block_geom_info b1 = *gkyl_gk_block_geom_get_block(bgeom, 1);
    strcpy(b0.geometry.efit_info.filepath, "same.geqdsk");
    strcpy(b1.geometry.efit_info.filepath, "same.geqdsk");
    switch (i) {
      case 0:
        strcpy(b1.geometry.efit_info.filepath, "other.geqdsk");
        break;
      case 1:
        b1.geometry.efit_info.reflect = true;
        break;
      case 2:
        b1.geometry.efit_info.rz_poly_order = 2;
        break;
      case 3:
        b1.geometry.efit_info.flux_poly_order = 2;
        break;
      // An X-point bounding polygon narrows the critical-point search, so it
      // is disqualifying on EITHER side, not just when the two disagree.
      case 4:
        b0.geometry.efit_info.xpt_bound_n = 4;
        b1.geometry.efit_info.xpt_bound_n = 4;
        break;
      case 5:
        b1.geometry.tok_grid_info.use_cubics = true;
        break;
      case 6:
        strcpy(b1.geometry.efit_info.wall_filepath, "other_wall.txt");
        break;
    }
    gkyl_gk_block_geom_set_block(bgeom, 0, &b0);
    gkyl_gk_block_geom_set_block(bgeom, 1, &b1);
    inp = (struct gkyl_gyrokinetic_multib){.cdim = 2, .gk_block_geom = bgeom};
    check_preflight_report(
      &inp, 0,
      "GKYL_GEOMETRY_PREFLIGHT status=FAIL scope=declaration num_blocks=2 "
      "strict=1 interfaces_examined=1 mixed=1 unshared=1"
    );
    TEST_MSG("differing %s must not count as a shared row", field[i]);
    gkyl_gk_block_geom_release(bgeom);
  }
}

static void
test_malformed_ho(void)
{
  const struct gkyl_target_edge malformed[] = {
    {.bid = 1, .dir = 0, .edge = 0}, // unspecified
    {.bid = 2, .dir = 0, .edge = GKYL_LOWER_POSITIVE}, // invalid block
    {.bid = -1, .dir = 0, .edge = GKYL_LOWER_POSITIVE},
    {.bid = 1, .dir = 2, .edge = GKYL_LOWER_POSITIVE}, // invalid direction
    {.bid = 1, .dir = -1, .edge = GKYL_LOWER_POSITIVE},
    {.bid = 1, .dir = 1, .edge = GKYL_LOWER_POSITIVE}, // wrong valid direction
    {.bid = 1, .dir = 0, .edge = GKYL_PHYSICAL + 1}, // invalid enum
    {.bid = 1, .dir = 0, .edge = GKYL_LOWER_NEGATIVE}, // nonreciprocal
  };
  for (size_t i = 0; i < sizeof(malformed) / sizeof(malformed[0]); ++i) {
    struct gkyl_gk_block_geom *bgeom = make_pair(false, false);
    struct gkyl_gk_block_geom_info info = *gkyl_gk_block_geom_get_block(bgeom, 0);
    info.connections[0][1] = malformed[i];
    gkyl_gk_block_geom_set_block(bgeom, 0, &info);
    check_constructors_reject(bgeom);
    gkyl_gk_block_geom_release(bgeom);
  }
}

static void
test_orientation_and_rotated_restriction_ho(void)
{
  struct gkyl_gk_block_geom *bgeom = make_pair(true, true);
  struct gkyl_gk_block_geom_info a = *gkyl_gk_block_geom_get_block(bgeom, 0);
  struct gkyl_gk_block_geom_info b = *gkyl_gk_block_geom_get_block(bgeom, 1);
  a.connections[0][1].edge = GKYL_LOWER_NEGATIVE;
  b.connections[0][0].edge = GKYL_UPPER_NEGATIVE;
  gkyl_gk_block_geom_set_block(bgeom, 0, &a);
  gkyl_gk_block_geom_set_block(bgeom, 1, &b);
  struct gkyl_gyrokinetic_multib inp = {.cdim = 2, .gk_block_geom = bgeom};
  check_preflight_report(&inp, 0, "GKYL_BLOCK_GEOMETRY_INVALID unsupported_negative_orientation");
  check_constructors_reject(bgeom);
  TEST_CHECK(memcmp(&a, gkyl_gk_block_geom_get_block(bgeom, 0), sizeof a) == 0);
  TEST_CHECK(memcmp(&b, gkyl_gk_block_geom_get_block(bgeom, 1), sizeof b) == 0);

  // This connection is reciprocal but rotates logical directions. The
  // aligned-axis restriction belongs to gyrokinetic preflight, not core matching.
  a.connections[0][1] = (struct gkyl_target_edge){.bid = 1, .dir = 1, .edge = GKYL_LOWER_POSITIVE};
  b.connections[0][0].edge = GKYL_PHYSICAL;
  b.connections[1][0] = (struct gkyl_target_edge){.bid = 0, .dir = 0, .edge = GKYL_UPPER_POSITIVE};
  gkyl_gk_block_geom_set_block(bgeom, 0, &a);
  gkyl_gk_block_geom_set_block(bgeom, 1, &b);
  check_preflight_report(&inp, 0, "GKYL_BLOCK_GEOMETRY_INVALID unsupported_rotated_direction");
  check_constructors_reject(bgeom);
  TEST_CHECK(memcmp(&a, gkyl_gk_block_geom_get_block(bgeom, 0), sizeof a) == 0);
  TEST_CHECK(memcmp(&b, gkyl_gk_block_geom_get_block(bgeom, 1), sizeof b) == 0);
  gkyl_gk_block_geom_release(bgeom);
}

static void
test_same_side_radial_edges_ho(void)
{
  for (int side = 0; side < 2; ++side) {
    struct gkyl_gk_block_geom *bgeom = make_pair(true, true);
    for (int bid = 0; bid < 2; ++bid) {
      struct gkyl_gk_block_geom_info info = *gkyl_gk_block_geom_get_block(bgeom, bid);
      info.connections[0][0].edge = GKYL_PHYSICAL;
      info.connections[0][1].edge = GKYL_PHYSICAL;
      info.connections[0][side] = (struct gkyl_target_edge){
        .bid = 1 - bid,
        .dir = 0,
        .edge = side ? GKYL_UPPER_POSITIVE : GKYL_LOWER_POSITIVE,
      };
      gkyl_gk_block_geom_set_block(bgeom, bid, &info);
    }
    struct gkyl_gyrokinetic_multib inp = {.cdim = 2, .gk_block_geom = bgeom};
    check_preflight_report(
      &inp, 1,
      "GKYL_GEOMETRY_PREFLIGHT status=PASS scope=declaration num_blocks=2 "
      "strict=1 interfaces_examined=1 mixed=0"
    );
    gkyl_gk_block_geom_release(bgeom);
  }
}

// Containment is one decision for the whole domain: blocks that disagree about
// enforce_wall are rejected before any geometry is built.
static void
test_enforce_wall_agreement_ho(void)
{
  for (int disagree = 0; disagree < 2; ++disagree) {
    struct gkyl_gk_block_geom *bgeom = make_pair(true, true);
    for (int b = 0; b < 2; ++b) {
      struct gkyl_gk_block_geom_info info = *gkyl_gk_block_geom_get_block(bgeom, b);
      info.geometry.tok_grid_info.enforce_wall = disagree ? b == 1 : true;
      gkyl_gk_block_geom_set_block(bgeom, b, &info);
    }
    struct gkyl_gyrokinetic_multib inp = {.cdim = 2, .gk_block_geom = bgeom};
    check_preflight_report(
      &inp, !disagree,
      disagree ? "GKYL_BLOCK_GEOMETRY_INVALID enforce_wall block=1 is 1 but block=0 is 0" :
                 "GKYL_GEOMETRY_PREFLIGHT status=PASS scope=declaration num_blocks=2"
    );
    if (disagree) {
      check_constructors_reject(bgeom);
    }
    gkyl_gk_block_geom_release(bgeom);
  }
}

static void
test_missing_or_dimension_mismatch_ho(void)
{
  check_preflight_report(
    NULL, 0,
    "GKYL_GEOMETRY_PREFLIGHT status=FAIL scope=declaration num_blocks=0 "
    "strict=1 interfaces_examined=0 mixed=0"
  );
  TEST_CHECK(gkyl_gyrokinetic_multib_app_new_geom(NULL) == NULL);
  TEST_CHECK(gkyl_gyrokinetic_multib_app_new(NULL) == NULL);
  check_constructors_reject(NULL);

  struct gkyl_gk_block_geom *bgeom = make_pair(false, false);
  struct gkyl_gyrokinetic_multib inp = {.cdim = 3, .gk_block_geom = bgeom};
  check_preflight_report(
    &inp, 0, "GKYL_GEOMETRY_PREFLIGHT status=FAIL scope=declaration num_blocks=2"
  );
  TEST_CHECK(gkyl_gyrokinetic_multib_app_new_geom(&inp) == NULL);
  TEST_CHECK(gkyl_gyrokinetic_multib_app_new(&inp) == NULL);
  gkyl_gk_block_geom_release(bgeom);
}

static void
test_main_straight_ray_dispatch_ho(void)
{
  struct gkyl_tok_geo_grid_inp inp = {.straight_xpt_ray = true};
  TEST_CHECK(!gkyl_tok_geo_uses_extended_construction(&inp));

  inp.redistribute_theta = true;
  TEST_CHECK(gkyl_tok_geo_uses_extended_construction(&inp));
}

/**
 * Reject empty rank ranges and incompatible tangential lattices before communicator access.
 */
static void
test_partition_shape_ho(void)
{
  for (int defect = 0; defect < 4; ++defect) {
    struct gkyl_gk_block_geom *bgeom = make_pair(false, false);
    struct gkyl_gk_block_geom_info info = *gkyl_gk_block_geom_get_block(bgeom, 0);
    if (defect == 0) {
      info.cells[0] = 0;
    }
    if (defect == 1) {
      info.cells[0] = -1;
    }
    if (defect == 2) {
      info.cuts[0] = 3;
    }
    if (defect == 3) {
      info.cells[1] = 3;
    }
    gkyl_gk_block_geom_set_block(bgeom, 0, &info);
    struct gkyl_gyrokinetic_multib inp = {.cdim = 2, .gk_block_geom = bgeom};
    check_preflight_report(&inp, 0, defect == 3 ? "tangential_cells" : "empty_partition");
    check_constructors_reject(bgeom);
    TEST_CHECK(memcmp(&info, gkyl_gk_block_geom_get_block(bgeom, 0), sizeof info) == 0);
    gkyl_gk_block_geom_release(bgeom);
  }

  // Normal cell counts may differ, as for TCV's radial core/SOL connection.
  struct gkyl_gk_block_geom *bgeom = make_pair(false, false);
  struct gkyl_gk_block_geom_info info = *gkyl_gk_block_geom_get_block(bgeom, 0);
  info.cells[0] = 3;
  gkyl_gk_block_geom_set_block(bgeom, 0, &info);
  struct gkyl_gyrokinetic_multib inp = {.cdim = 2, .gk_block_geom = bgeom};
  check_preflight_report(&inp, 1, "GKYL_GEOMETRY_PREFLIGHT status=PASS");
  gkyl_gk_block_geom_release(bgeom);
}

TEST_LIST = {
  {"test_partition_shape_ho", test_partition_shape_ho},
  {"test_main_straight_ray_dispatch_ho", test_main_straight_ray_dispatch_ho},
  {"uniform_ho", test_uniform_ho},
  {"mixed_unshared_ho", test_mixed_unshared_ho},
  {"mixed_shared_row_ho", test_mixed_shared_row_ho},
  {"malformed_ho", test_malformed_ho},
  {"orientation_and_rotated_restriction_ho", test_orientation_and_rotated_restriction_ho},
  {"same_side_radial_edges_ho", test_same_side_radial_edges_ho},
  {"enforce_wall_agreement_ho", test_enforce_wall_agreement_ho},
  {"missing_or_dimension_mismatch_ho", test_missing_or_dimension_mismatch_ho},
  {NULL, NULL}
};

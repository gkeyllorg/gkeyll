// Constructor-level checks of per-block O-point and material validation, before solver allocation.
#include <acutest.h>
#include <gkyl_gyrokinetic_multib.h>
#include <gkyl_gyrokinetic_priv.h>
#include <gkyl_comm_priv.h>
#include <gkyl_tok_geo.h>
#include <gkyl_gk_geometry_tok.h>
#include <gkyl_gk_geometry_tok_opoint_priv.h>
#include <gkyl_tok_geo_wall_trial_priv.h>
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>

static void
write_two_wells_outline(char *path, double second_height, bool notch)
{
  int fd = mkstemp(path);
  TEST_ASSERT(fd >= 0);
  FILE *file = fdopen(fd, "w");
  TEST_ASSERT(file != NULL);
  int n = 65;
  fprintf(file, "opoint %d %d\n2 1 2 1 0\n1.5 0 0 0.5 1\n1 0 0 1.5 0\n0 0 0.5 0 0\n", n, n);
  for (int i = 0; i < 4 * n; ++i) {
    fprintf(file, "%d\n", i < n ? 1 : 0);
  }
  double values[] = {0.8, 0, 0.5, second_height, 0.9};
  for (int iz = 0; iz < n; ++iz) {
    for (int ir = 0; ir < n; ++ir) {
      double R = 1 + 2.0 * ir / (n - 1), Z = -0.5 + 1.0 * iz / (n - 1);
      int piece = ir / 16;
      if (piece > 3) {
        piece = 3;
      }
      double t = (R - (1 + 0.5 * piece)) / 0.5;
      double flux =
        values[piece] + (values[piece + 1] - values[piece]) * t * t * (3 - 2 * t) + Z * Z;
      fprintf(file, "%.17g\n", flux);
    }
  }
  for (int i = 0; i < n; ++i) {
    fputs("1\n", file);
  }
  if (notch) {
    fputs(
      "0 8\n1.05 -0.45\n1.72 -0.45\n1.72 0.01\n1.9 0.01\n1.9 -0.45\n2.95 -0.45\n2.95 0.45\n1.05 0.45\n",
      file
    );
  } else {
    fputs("0 4\n1.05 -0.45\n2.95 -0.45\n2.95 0.45\n1.05 0.45\n", file);
  }
  TEST_ASSERT(fclose(file) == 0);
}

static void
write_two_wells(char *path, double second_height)
{
  write_two_wells_outline(path, second_height, false);
}

// Remove the temporary equilibrium and its verbose X-point diagnostic.
static void
remove_two_wells(const char *path)
{
  char diagnostic[256];
  snprintf(diagnostic, sizeof diagnostic, "%s-xpt_diag.csv", path);
  unlink(diagnostic);
  unlink(path);
}

static void
shift_map(double t, const double *x, double *out, void *ctx)
{
  out[0] = x[0] - *(const double *)ctx;
}

static int
stop_at_rank(struct gkyl_comm *comm, int *rank)
{
  fflush(NULL);
  _exit(83);
}

/**
 * Preserve the constructor test's serial success/failure while allowing setup agreement.
 *
 * @param comm Sentinel communicator (unused).
 * @param type Element type, expected to be int64.
 * @param op Reduction operation (unused for one rank).
 * @param nelem Number of status elements.
 * @param inp Local status.
 * @param out Identical serial status.
 * @return Zero on success.
 */
static int
preflight_serial_agreement(
  struct gkyl_comm *comm, enum gkyl_elem_type type, enum gkyl_array_op op, int nelem,
  const void *inp, void *out
)
{
  TEST_ASSERT(type == GKYL_INT_64);
  memcpy(out, inp, nelem * sizeof(int64_t));
  return 0;
}

static struct gkyl_gk_block_geom_info
make_block(const char *path, double shift, double rclose)
{
  struct gkyl_gk_block_geom_info block = {
    .lower = {0.105 + shift, -0.1},
    .upper = {0.31 + shift, 0.1},
    .cells = {2, 4},
    .geometry =
      {
        .geometry_id = GKYL_GEOMETRY_TOKAMAK,
        .is_verbose = true,
        .efit_info = {.rz_poly_order = 2, .flux_poly_order = 1, .eqdsk_cocos_index = 3},
        .tok_grid_info =
          {
            .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT,
            .use_cubics = true,
            .rmin = 1.01,
            .rmax = 2.99,
            .rclose = rclose,
            .rleft = 1.01,
            .rright = rclose,
            .zmin = -0.001,
            .zmax = 0.001,
          },
      },
  };
  snprintf(block.geometry.efit_info.filepath, sizeof block.geometry.efit_info.filepath, "%s", path);
  for (int d = 0; d < 2; ++d) {
    for (int edge = 0; edge < 2; ++edge) {
      block.connections[d][edge] = (struct gkyl_target_edge){.dir = d, .edge = GKYL_PHYSICAL};
    }
  }
  return block;
}

static void
check_blocks_impl(struct gkyl_gk_block_geom *blocks, bool expected, const char *reason, bool adjust)
{
  // Stop passing constructors when they first query communicator rank; failing ones must return NULL.
  for (int full = 0; full < 2; ++full) {
    FILE *capture = tmpfile();
    TEST_ASSERT(capture != NULL);
    fflush(NULL);
    pid_t child = fork();
    TEST_ASSERT(child >= 0);
    if (child == 0) {
      // Verbose preflight success uses stdout; refusals use stderr.
      if (dup2(fileno(capture), STDERR_FILENO) < 0 || dup2(fileno(capture), STDOUT_FILENO) < 0) {
        _exit(120);
      }
      alarm(120);
      struct gkyl_comm_priv sentinel = {
        .get_rank = stop_at_rank,
        .get_size = stop_at_rank,
        .allreduce_host = preflight_serial_agreement,
      };
      struct gkyl_gyrokinetic_multib *inp = gkyl_calloc(1, sizeof(*inp));
      inp->adjust_if_exceeding_wall = adjust;
      inp->cdim = gkyl_gk_block_geom_ndim(blocks);
      inp->gk_block_geom = blocks;
      inp->comm = &sentinel.pub_comm;
      void *app = full ? gkyl_gyrokinetic_multib_app_new(inp) :
                         gkyl_gyrokinetic_multib_app_new_geom(inp);
      gkyl_free(inp);
      fflush(NULL);
      _exit(app ? 121 : 0);
    }
    int status;
    pid_t waited;
    do {
      waited = waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    TEST_ASSERT(waited == child);
    rewind(capture);
    char report[32768];
    size_t n = fread(report, 1, sizeof report - 1, capture);
    report[n] = 0;
    fclose(capture);
    TEST_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == (expected ? 83 : 0));
    TEST_MSG("wait status=%d; %s\n", status, report);
    if (reason) {
      TEST_CHECK(strstr(report, reason) != NULL);
      TEST_MSG("%s\n", report);
    }
  }
}

static void
check_blocks(struct gkyl_gk_block_geom *blocks, bool expected, const char *reason)
{
  check_blocks_impl(blocks, expected, reason, false);
}

static void
test_multib_opoint_wall_adjust_ho(void)
{
  char path[] = "gkyl_opoint_wall_XXXXXX";
  write_two_wells_outline(path, 0.2, true);
  struct gkyl_gk_block_geom *bg = gkyl_gk_block_geom_new(2, 1);
  struct gkyl_gk_block_geom_info block = make_block(path, 0, 1.9);
  block.geometry.tok_grid_info.enforce_wall = true;
  gkyl_gk_block_geom_set_block(bg, 0, &block);

  // The notch cuts the outer strip; the irrelevant second well stays in the vessel.
  // Both constructors must reach the adjuster's size query, without enforcing containment early.
  check_blocks_impl(bg, true, "scope=physical_block", true);

  // Sampling during a wall trial must not record violations on its temporary strips.
  struct gkyl_tok_geo_grid_inp grid = block.geometry.tok_grid_info;
  double lower[] = {block.lower[0], -0.01, -M_PI};
  double upper[] = {block.upper[0], 0.01, M_PI};
  int cells[] = {2, 1, 4};
  gkyl_rect_grid_init(&grid.cgrid, 3, lower, upper, cells);
  gkyl_cart_modal_serendip(&grid.cbasis, 3, 1);
  struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&block.geometry.efit_info, &grid);
  TEST_ASSERT(geo != NULL);
  gkyl_tok_geo_set_extent(&grid, geo, &lower[2], &upper[2]);
  gkyl_rect_grid_init(&grid.cgrid, 3, lower, upper, cells);
  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  struct tok_wall_trial trial = {0};
  geo->wall_trial = &trial;
  tok_wall_trial_begin(&trial, 1);
  TEST_CHECK(tok_geometry_check_opoints(geo, &grid, pmap, 3, true));
  TEST_CHECK(tok_wall_trial_end(&trial) == 0);
  TEST_CHECK(!tok_wall_trial_has_fixed_violation(&trial));
  TEST_CHECK(!tok_wall_trial_row_rule_refused(&trial));
  gkyl_tok_geo_release(geo);
  gkyl_position_map_release(pmap);

  // Ordinary construction of the same unadjusted domain must still detect the wall crossing.
  struct gkyl_gk_geometry_inp inp = {
    .geometry_id = GKYL_GEOMETRY_TOKAMAK,
    .efit_info = block.geometry.efit_info,
    .tok_grid_info = grid,
  };
  inp.grid = grid.cgrid;
  inp.basis = grid.cbasis;
  int ghosts[] = {1, 1, 1};
  gkyl_create_grid_ranges(&inp.grid, ghosts, &inp.local_ext, &inp.local);
  inp.global = inp.local;
  inp.global_ext = inp.local_ext;
  inp.geo_grid = inp.grid;
  inp.geo_basis = inp.basis;
  inp.geo_local = inp.local;
  inp.geo_local_ext = inp.local_ext;
  inp.geo_global = inp.global;
  inp.geo_global_ext = inp.global_ext;
  inp.position_map = gkyl_position_map_null_new();
  tok_wall_trial_begin(&trial, 1);
  struct gk_geometry *production = tok_geometry_new_trial(&inp, &trial);
  TEST_CHECK(tok_wall_trial_end(&trial) > 0);
  gkyl_gk_geometry_release(production);
  gkyl_position_map_release(inp.position_map);
  gkyl_gk_block_geom_release(bg);
  remove_two_wells(path);
}

static void
test_multib_opoint_mapped_ho(void)
{
  char path[] = "gkyl_opoint_wells_XXXXXX";
  write_two_wells(path, 0.2);
  for (int shifted = 0; shifted < 2; ++shifted) {
    double shift = shifted ? 10.0 : 0.0;
    struct gkyl_gk_block_geom *bg = gkyl_gk_block_geom_new(2, 1);
    struct gkyl_gk_block_geom_info block = make_block(path, shift, 1.9);
    block.geometry.position_map_info.maps[0] = shift_map;
    block.geometry.position_map_info.ctxs[0] = &shift;
    gkyl_gk_block_geom_set_block(bg, 0, &block);
    // Same vessel and flux band, but the second O-point is outside the selected primary-well strip.
    check_blocks(bg, true, "scope=physical_block");
    block.geometry.tok_grid_info.rclose = 2.99;
    block.geometry.tok_grid_info.rright = 2.99;
    gkyl_gk_block_geom_set_block(bg, 0, &block);
    // The opposite selection encloses the extra O-point; logical relabeling cannot hide it.
    check_blocks(bg, false, "reason=o_point_in_physical_block");
    gkyl_gk_block_geom_release(bg);
  }
  // Built-in maps cannot claim a completed early check before their map is installed.
  struct gkyl_gk_block_geom *bg = gkyl_gk_block_geom_new(2, 1);
  struct gkyl_gk_block_geom_info deferred = make_block(path, 0, 2.99);
  deferred.geometry.position_map_info.id = GKYL_PMAP_CONSTANT_DB_NUMERIC;
  gkyl_gk_block_geom_set_block(bg, 0, &deferred);
  check_blocks(bg, true, "status=DEFERRED");
  gkyl_gk_block_geom_release(bg);
  remove_two_wells(path);
}

static void
test_multib_opoint_1x_ho(void)
{
  char path[] = "gkyl_opoint_1x_XXXXXX";
  write_two_wells(path, 0.2);
  struct gkyl_gk_block_geom *bg = gkyl_gk_block_geom_new(1, 1);
  struct gkyl_gk_block_geom_info block = make_block(path, 0, 1.9);
  block.lower[0] = -M_PI;
  block.upper[0] = M_PI;
  block.cells[0] = 4;
  block.geometry.world[0] = 0.15;
  block.geometry.world[1] = 0.3;
  gkyl_gk_block_geom_set_block(bg, 0, &block);
  // Theta bounds are not flux bounds. The other well is outside this one-dimensional curve.
  check_blocks(bg, true, "scope=physical_block");

  // Relabel the fixed radial coordinate without moving the physical curve.
  double shift = 10.0;
  block.geometry.world[0] += shift;
  block.geometry.position_map_info.maps[0] = shift_map;
  block.geometry.position_map_info.ctxs[0] = &shift;
  gkyl_gk_block_geom_set_block(bg, 0, &block);
  check_blocks(bg, true, "scope=physical_block");
  gkyl_gk_block_geom_release(bg);

  // The actual deferred path must also preserve 1x after installing its built-in map.
  struct gkyl_gk_geometry_inp inp = {
    .geometry_id = GKYL_GEOMETRY_TOKAMAK,
    .efit_info = block.geometry.efit_info,
    .tok_grid_info = block.geometry.tok_grid_info,
    .world = {0.15, 0.3},
  };
  inp.tok_grid_info.check_opoints = true;
  inp.tok_grid_info.rclose = inp.tok_grid_info.rright = 2.99;
  struct gkyl_efit *efit = gkyl_efit_new(&inp.efit_info);
  TEST_ASSERT(efit != NULL);
  double R[100], Z[100], psi[100];
  int is_o[100];
  int count = gkyl_efit_critical_points(efit, 100, R, Z, psi, is_o);
  TEST_ASSERT(count <= 100);
  bool found = false;
  double extra_r = 0.0, extra_z = 0.0;
  for (int k = 0; k < count; ++k) {
    if (is_o[k] && R[k] > 2.2) {
      // The fixed slice misses this well, although its artificial radial width spans the minimum.
      inp.world[0] = psi[k] - 2e-6;
      extra_r = R[k];
      extra_z = Z[k];
      found = true;
    }
  }
  TEST_ASSERT(found);
  gkyl_efit_release(efit);
  double lower[] = {-M_PI}, upper[] = {M_PI};
  int cells[] = {4}, ghosts[] = {1, 1, 1};
  gkyl_gk_geometry_tok_set_grid_extents(inp.efit_info, &inp.tok_grid_info, &lower[0], &upper[0]);
  gkyl_rect_grid_init(&inp.grid, 1, lower, upper, cells);
  gkyl_cart_modal_serendip(&inp.basis, 1, 1);
  gkyl_create_grid_ranges(&inp.grid, ghosts, &inp.local_ext, &inp.local);
  inp.global = inp.local;
  inp.global_ext = inp.local_ext;
  inp.geo_grid = gkyl_gk_geometry_augment_grid(inp.grid, inp);
  gkyl_cart_modal_serendip(&inp.geo_basis, 3, 1);
  gkyl_create_grid_ranges(&inp.geo_grid, ghosts, &inp.geo_local_ext, &inp.geo_local);
  inp.geo_global = inp.geo_local;
  inp.geo_global_ext = inp.geo_local_ext;
  // Treating the auxiliary interval as a real 3x band rejects this otherwise valid 1x slice.
  struct gkyl_tok_geo_grid_inp query = inp.tok_grid_info;
  query.cgrid = inp.geo_grid;
  query.cbasis = inp.geo_basis;
  struct gkyl_tok_geo *query_geo = gkyl_tok_geo_new(&inp.efit_info, &query);
  TEST_ASSERT(query_geo != NULL);
  struct gkyl_position_map *identity = gkyl_position_map_null_new();
  enum tok_point_membership membership;
  TEST_CHECK(
    tok_geometry_classify_points(query_geo, &query, identity, 3, 1, &extra_r, &extra_z, &membership)
  );
  TEST_CHECK(membership == TOK_POINT_INSIDE);
  TEST_CHECK(
    tok_geometry_classify_points(query_geo, &query, identity, 1, 1, &extra_r, &extra_z, &membership)
  );
  TEST_CHECK(membership == TOK_POINT_OUTSIDE);
  gkyl_position_map_release(identity);
  gkyl_tok_geo_release(query_geo);

  struct gkyl_position_map_inp map = {.id = GKYL_PMAP_XPT_COMPRESSION};
  inp.position_map = gkyl_position_map_new(
    map, inp.grid, inp.local, inp.local_ext, inp.global, inp.global_ext, inp.basis
  );
  struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);
  TEST_CHECK(geo != NULL);
  gkyl_gk_geometry_release(geo);
  gkyl_position_map_release(inp.position_map);
  remove_two_wells(path);
}

// Exercise the deferred guard with an actual built-in map and geometry constructor.
// A collapsed radial map makes the physical O-point region unresolved before tracing.
static void
opoint_collapsed_map(double t, const double *x, double *out, void *ctx)
{
  out[0] = 0.21;
}

static void
test_multib_opoint_deferred_ho(void)
{
  for (int mode = 0; mode < 4; ++mode) {
    TEST_CASE_("O-point refusal mode %d", mode);
    char path[] = "gkyl_opoint_deferred_XXXXXX";
    write_two_wells(path, 0.2);
    FILE *capture = tmpfile();
    TEST_ASSERT(capture != NULL);
    fflush(NULL);
    pid_t child = fork();
    TEST_ASSERT(child >= 0);
    if (child == 0) {
      if (dup2(fileno(capture), STDERR_FILENO) < 0 || dup2(fileno(capture), STDOUT_FILENO) < 0) {
        _exit(120);
      }
      alarm(120);
      struct gkyl_gk_block_geom_info block = make_block(path, 0, 2.99);
      struct gkyl_gk_geometry_inp inp = {
        .geometry_id = GKYL_GEOMETRY_TOKAMAK,
        .efit_info = block.geometry.efit_info,
        .tok_grid_info = block.geometry.tok_grid_info,
      };
      inp.tok_grid_info.check_opoints = true;
      double lower[] = {0.105, -0.01, -M_PI}, upper[] = {0.31, 0.01, M_PI};
      int cells[] = {2, 1, 4}, ghost[] = {1, 1, 1};
      gkyl_rect_grid_init(&inp.grid, 3, lower, upper, cells);
      gkyl_cart_modal_serendip(&inp.basis, 3, 1);
      gkyl_create_grid_ranges(&inp.grid, ghost, &inp.local_ext, &inp.local);
      inp.global = inp.local;
      inp.global_ext = inp.local_ext;
      inp.geo_grid = inp.grid;
      inp.geo_basis = inp.basis;
      inp.geo_local = inp.local;
      inp.geo_local_ext = inp.local_ext;
      inp.geo_global = inp.global;
      inp.geo_global_ext = inp.global_ext;
      // Zero compression preserves the offending physical domain while exercising map installation.
      struct gkyl_position_map_inp map = {.id = GKYL_PMAP_XPT_COMPRESSION};
      if (mode == 1) {
        map.id = GKYL_PMAP_USER_INPUT;
        map.maps[0] = opoint_collapsed_map;
      }
      inp.position_map = gkyl_position_map_new(
        map, inp.grid, inp.local, inp.local_ext, inp.global, inp.global_ext, inp.basis
      );
      struct gkyl_tok_geo_xptcut_trial_status trial_status = {
        .contour_valid = true,
        .branch_valid = true,
        .trace_ordering_valid = true,
        .finite_map_valid = true,
        .cell_jacobian_valid = true,
        .jacobian_valid = true,
      };
      struct tok_wall_trial wall_trial = {0};
      if (mode == 1 || mode == 3) {
        inp.tok_grid_info.relaxed_xptcut_optimizer_trial = true;
        inp.tok_grid_info.relaxed_xptcut_trial_status = &trial_status;
        inp.position_map->maps[0] = opoint_collapsed_map;
      }
      if (mode == 3) {
        inp.efit_info.eqdsk_cocos_index = 4; // Unsupported input convention returns NULL.
      }
      if (mode == 2) {
        tok_wall_trial_begin(&wall_trial, 1);
      }
      struct gk_geometry *geo = tok_geometry_new_trial(&inp, mode == 2 ? &wall_trial : NULL);
      bool refused = !geo &&
                     (mode == 3 ?
                        trial_status.first_failure_reason == GKYL_XPTCUT_TRIAL_INVALID_PARAMETER :
                      mode == 1 ? trial_status.first_failure_reason == GKYL_XPTCUT_TRIAL_OPOINT :
                                  tok_wall_trial_row_rule_refused(&wall_trial));
      if (geo) {
        gkyl_gk_geometry_release(geo);
      }
      if (mode && !refused) {
        _exit(121);
      }
      if (mode == 1) {
        // The app wrapper must release its maps, communicators and decomposition on NULL.
        struct gkyl_gk *gk = calloc(1, sizeof *gk);
        strcpy(gk->name, "opoint_trial_cleanup");
        gk->cdim = 3;
        gk->poly_order = 1;
        gk->basis_type = GKYL_BASIS_MODAL_SERENDIPITY;
        gk->geometry = block.geometry;
        gk->geometry.tok_grid_info = inp.tok_grid_info;
        gk->geometry.position_map_info.id = GKYL_PMAP_USER_INPUT;
        gk->geometry.position_map_info.maps[0] = opoint_collapsed_map;
        for (int d = 0; d < 3; ++d) {
          gk->lower[d] = lower[d];
          gk->upper[d] = upper[d];
          gk->cells[d] = cells[d];
          gk->parallelism.cuts[d] = 1;
        }
        struct gkyl_gyrokinetic_app *app = gyrokinetic_app_new_geom(gk, true, false, NULL);
        free(gk);
        if (app) {
          _exit(122);
        }
      }

      gkyl_position_map_release(inp.position_map);
      fflush(NULL);
      _exit(0);
    }
    int status;
    pid_t waited;
    do {
      waited = waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    TEST_ASSERT(waited == child);
    rewind(capture);
    char report[32768];
    size_t n = fread(report, 1, sizeof report - 1, capture);
    report[n] = 0;
    fclose(capture);
    TEST_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == (mode == 0 ? EXIT_FAILURE : 0));
    if (mode != 3) {
      TEST_CHECK(
        strstr(
          report,
          mode == 1 ? "reason=physical_region_unresolved" : "reason=o_point_in_physical_block"
        ) != NULL
      );
    }
    TEST_MSG("%s", report);
    remove_two_wells(path);
  }
}
static void
test_multib_opoint_equilibria_ho(void)
{
  char a[] = "gkyl_opoint_a_XXXXXX", b[] = "gkyl_opoint_b_XXXXXX";
  write_two_wells(a, 0.6);
  write_two_wells(b, 0.2);
  for (int reverse = 0; reverse < 2; ++reverse) {
    struct gkyl_gk_block_geom *bg = gkyl_gk_block_geom_new(2, 2);
    struct gkyl_gk_block_geom_info good = make_block(a, 0, 1.01), bad = make_block(b, 0, 2.99);
    gkyl_gk_block_geom_set_block(bg, reverse, &good);
    gkyl_gk_block_geom_set_block(bg, 1 - reverse, &bad);
    check_blocks(bg, false, "reason=o_point_in_physical_block");
    // An unreadable equilibrium in either position must fail cleanly, without dereferencing NULL.
    snprintf(
      bad.geometry.efit_info.filepath, sizeof bad.geometry.efit_info.filepath,
      "missing-opoint-fixture.eqdsk"
    );
    gkyl_gk_block_geom_set_block(bg, 1 - reverse, &bad);
    check_blocks(bg, false, "reason=equilibrium_unreadable");
    gkyl_gk_block_geom_release(bg);
  }
  struct gkyl_gk_block_geom *disjoint = gkyl_gk_block_geom_new(2, 2);
  for (int half = 0; half < 2; ++half) {
    struct gkyl_gk_block_geom_info block = make_block(b, 0, 2.99);
    block.geometry.tok_grid_info.zmin = half ? 0.002 : -0.004;
    block.geometry.tok_grid_info.zmax = half ? 0.004 : -0.002;
    gkyl_gk_block_geom_set_block(disjoint, half, &block);
  }
  check_blocks(disjoint, true, "scope=physical_block");
  gkyl_gk_block_geom_release(disjoint);
  // Revisit the low second-well equilibrium after a different catalogue.
  // Its right-hand block must report the extra O-point, not use the middle scan.
  struct gkyl_gk_block_geom *sequence = gkyl_gk_block_geom_new(2, 3);
  struct gkyl_gk_block_geom_info first = make_block(b, 0, 2.99);
  first.geometry.tok_grid_info.zmin = -0.004;
  first.geometry.tok_grid_info.zmax = -0.002;
  struct gkyl_gk_block_geom_info middle = make_block(a, 0, 1.01);
  struct gkyl_gk_block_geom_info last = make_block(b, 0, 2.99);
  gkyl_gk_block_geom_set_block(sequence, 0, &first);
  gkyl_gk_block_geom_set_block(sequence, 1, &middle);
  gkyl_gk_block_geom_set_block(sequence, 2, &last);
  check_blocks(sequence, false, "GKYL_OPOINT_PREFLIGHT status=FAIL block=2");
  gkyl_gk_block_geom_release(sequence);

  remove_two_wells(a);
  remove_two_wells(b);
}
/**
 * Specify the ASDEX outboard plate used to check material coverage.
 *
 * @param s Plate parameter in [0,1].
 * @param rz Output R,Z coordinates [m].
 */
static void
material_lower_plate(double s, double *rz)
{
  rz[0] = 1.5966 + (1.6888 - 1.5966) * s;
  rz[1] = -1.1421 + (-0.8781 + 1.1421) * s;
}

/**
 * Specify the corresponding ASDEX inboard plate.
 *
 * @param s Plate parameter in [0,1].
 * @param rz Output R,Z coordinates [m].
 */
static void
material_upper_plate(double s, double *rz)
{
  rz[0] = 1.2686 + (1.1886 - 1.2686) * s;
  rz[1] = -1.0520 + (-0.7294 + 1.0520) * s;
}

/**
 * Check mapped material coverage at the fixed 1x flux and over the 2x/3x radial interval.
 */
static void
test_multib_material_world_flux_ho(void)
{
  // Use an existing equilibrium and plates with known covered and uncovered fluxes.
  struct gkyl_gk_block_geom_info base = make_block("gyrokinetic/data/eqdsk/asdex.geqdsk", 0, 2.5);
  base.geometry.tok_grid_info = (struct gkyl_tok_geo_grid_inp){
    .ftype = GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO,
    .enforce_wall = true,
    .rmin = 0.0,
    .rmax = 5.0,
    .rclose = 2.5,
    .rright = 2.5,
    .rleft = 0.7,
    .zmin = -1.3,
    .zmax = 1.0,
    .zmin_left = -1.0,
    .zmin_right = -0.9,
    .plate_spec = true,
    .plate_func_lower = material_lower_plate,
    .plate_func_upper = material_upper_plate,
  };
  struct gkyl_tok_geo *geo =
    gkyl_tok_geo_new(&base.geometry.efit_info, &base.geometry.tok_grid_info);
  TEST_ASSERT(geo != NULL);
  TEST_CHECK(gkyl_tok_geo_check_plate_coverage(geo, &base.geometry.tok_grid_info, 0.16));
  TEST_CHECK(!gkyl_tok_geo_check_plate_coverage(geo, &base.geometry.tok_grid_info, 0.174));
  gkyl_tok_geo_release(geo);

  // Relabel flux without changing coverage; theta and alpha must never be used as flux.
  for (int ndim = 1; ndim <= 3; ++ndim) {
    for (int shifted = 0; shifted < 2; ++shifted) {
      double shift = shifted ? 10.0 : 0.0;
      for (int covered = 0; covered < 2; ++covered) {
        for (int derivative = 0; derivative < 2; ++derivative) {
          TEST_CASE_(
            "ndim=%d shifted=%d covered=%d derivative=%d", ndim, shifted, covered, derivative
          );
          struct gkyl_gk_block_geom_info block = base;
          block.geometry.position_map_info.id = derivative ? GKYL_PMAP_USER_INPUT_W_DERIVATIVE :
                                                             GKYL_PMAP_USER_INPUT;
          if (shifted) {
            block.geometry.position_map_info.maps[0] = shift_map;
            block.geometry.position_map_info.ctxs[0] = &shift;
          }
          for (int d = 0; d < ndim; ++d) {
            block.lower[d] = -0.01;
            block.upper[d] = 0.01;
            block.cells[d] = 4;
            for (int edge = 0; edge < 2; ++edge) {
              block.connections[d][edge] =
                (struct gkyl_target_edge){.dir = d, .edge = GKYL_PHYSICAL};
            }
          }
          block.lower[ndim - 1] = -M_PI;
          block.upper[ndim - 1] = M_PI;
          if (ndim == 1) {
            block.geometry.world[0] = (covered ? 0.16 : 0.174) + shift;
            block.geometry.world[1] = 0.3;
            if (!covered) {
              // These theta labels lie in the covered flux band, but the fixed flux does not.
              block.lower[0] = 0.155;
              block.upper[0] = 0.165;
            }
          } else {
            block.lower[0] = (covered ? 0.155 : 0.165) + shift;
            block.upper[0] = (covered ? 0.165 : 0.175) + shift;
            block.geometry.world[0] = 0.3;
          }

          // Both constructors must agree before any communicator-dependent allocation.
          struct gkyl_gk_block_geom *bg = gkyl_gk_block_geom_new(ndim, 1);
          gkyl_gk_block_geom_set_block(bg, 0, &block);
          check_blocks(
            bg, covered,
            covered ? "GKYL_MATERIAL_PREFLIGHT status=PASS" : "GKYL_MATERIAL_PREFLIGHT status=FAIL"
          );
          gkyl_gk_block_geom_release(bg);
        }
      }
    }
  }
}

TEST_LIST = {
  {"test_multib_opoint_mapped_ho", test_multib_opoint_mapped_ho},
  {"test_multib_opoint_equilibria_ho", test_multib_opoint_equilibria_ho},
  {"test_multib_opoint_deferred_ho", test_multib_opoint_deferred_ho},
  {"test_multib_opoint_wall_adjust_ho", test_multib_opoint_wall_adjust_ho},
  {"test_multib_opoint_1x_ho", test_multib_opoint_1x_ho},
  {"test_multib_material_world_flux_ho", test_multib_material_world_flux_ho},
  {NULL, NULL}
};

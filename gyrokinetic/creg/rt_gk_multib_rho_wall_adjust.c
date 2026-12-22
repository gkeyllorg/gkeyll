// Constructor-level radial wall adjustment with real ASDEX geometry.
#include <acutest.h>
#include <gkyl_gyrokinetic_multib.h>
#include <gkyl_gyrokinetic_multib_priv.h>
#include <gkyl_gk_geometry_priv.h>
#include <gkyl_gk_geometry_tok.h>
#include <gkyl_null_comm.h>
#include <gkyl_comm_priv.h>
#include <gkyl_rho_wall_adjust_priv.h>
#include <gkyl_tok_geo_wall_trial_priv.h>
#include <dirent.h>
#include <unistd.h>

// Build one disposable augmented map for an exhaustive fine-step reference.
static struct gk_geometry *
build_trial(const struct gkyl_gk_block_geom_info *block, struct tok_wall_trial *trial)
{
  double clower[] = {block->lower[0], -0.01, block->lower[1]};
  double cupper[] = {block->upper[0], 0.01, block->upper[1]};
  int ccells[] = {block->cells[0], 1, block->cells[1]};
  struct gkyl_rect_grid cgrid;
  struct gkyl_range clocal, clocal_ext;
  struct gkyl_basis cbasis;
  int ghost[] = {1, 1, 1};
  gkyl_rect_grid_init(&cgrid, 3, clower, cupper, ccells);
  gkyl_create_grid_ranges(&cgrid, ghost, &clocal_ext, &clocal);
  gkyl_cart_modal_serendip(&cbasis, 3, 1);
  struct gkyl_efit_inp efit_inp = block->geometry.efit_info;
  struct gkyl_tok_geo_grid_inp ginp = block->geometry.tok_grid_info;
  struct gkyl_position_map *pmap = gkyl_position_map_null_new();
  struct gkyl_gk_geometry_inp geometry_inp = {
    .geometry_id = GKYL_GEOMETRY_TOKAMAK,
    .efit_info = efit_inp,
    .tok_grid_info = ginp,
    .position_map = pmap,
    .grid = cgrid,
    .local = clocal,
    .local_ext = clocal_ext,
    .global = clocal,
    .global_ext = clocal_ext,
    .basis = cbasis,
    .geo_grid = cgrid,
    .geo_local = clocal,
    .geo_local_ext = clocal_ext,
    .geo_global = clocal,
    .geo_global_ext = clocal_ext,
    .geo_basis = cbasis,
  };

  struct gk_geometry *geom = tok_geometry_new_trial(&geometry_inp, trial);
  gkyl_position_map_release(pmap);
  return geom;
}

// Make a fixed-plate ASDEX SOL block with a narrow, contained inner boundary.
static struct gkyl_gk_block_geom_info
sol_block(double upper, int nr, int nt)
{
  struct gkyl_gk_block_geom_info block = {
    .lower = {0.15, -M_PI},
    .upper = {upper, M_PI},
    .cells = {nr, nt},
    .cuts = {1, 1},
    .geometry =
      {
        .geometry_id = GKYL_GEOMETRY_TOKAMAK,
        .efit_info =
          {
            .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
            .rz_poly_order = 2,
            .flux_poly_order = 1,
          },
        .tok_grid_info =
          {
            .ftype = GKYL_GEOMETRY_TOKAMAK_LSN_SOL,
            .enforce_wall = true,
            .rmin = 0,
            .rmax = 5,
            .rclose = 2.5,
            .rright = 2.5,
            .rleft = 0.7,
            .zmin = -1.3,
            .zmax = 1,
            .zmin_left = -1,
            .zmin_right = -0.9,
          },
      },
  };
  for (int d = 0; d < 2; ++d) {
    for (int e = 0; e < 2; ++e) {
      block.connections[d][e] = (struct gkyl_target_edge){.dir = d, .edge = GKYL_PHYSICAL};
    }
  }
  return block;
}

// Remove only files created in this fixture's unique output directory.
static void
remove_outputs(const char *directory)
{
  DIR *dir = opendir(directory);
  TEST_ASSERT(dir != NULL);
  struct dirent *entry;
  while ((entry = readdir(dir))) {
    if (entry->d_name[0] == '.') {
      continue;
    }
    char path[512];
    snprintf(path, sizeof path, "%s/%s", directory, entry->d_name);
    TEST_CHECK(unlink(path) == 0);
  }
  closedir(dir);
  TEST_CHECK(rmdir(directory) == 0);
}

// Check actual production determinants and metric values, including every face.
static void
check_geometry(const struct gk_geometry *geo)
{
  for (int d = -1; d < geo->grid.ndim; ++d) {
    const struct gkyl_range *range = d < 0 ? &geo->nrange_int : &geo->nrange_surf[d];
    const struct gkyl_array *jac = d < 0 ? geo->geo_int.jacobgeo_nodal :
                                           geo->geo_surf[d].jacobgeo_nodal;
    const struct gkyl_array *metric = d < 0 ? geo->geo_int.g_ij_nodal : geo->geo_surf[d].g_ij_nodal;
    struct gkyl_range_iter it;
    gkyl_range_iter_init(&it, range);
    while (gkyl_range_iter_next(&it)) {
      long loc = gkyl_range_idx(range, it.idx);
      const double *j = gkyl_array_cfetch(jac, loc), *g = gkyl_array_cfetch(metric, loc);
      TEST_CHECK(gkyl_rho_wall_finite(j[0]) && j[0] > 0);
      for (int k = 0; k < metric->ncomp; ++k) {
        TEST_CHECK(gkyl_rho_wall_finite(g[k]));
      }
    }
  }
}

/**
 * Check fixed-height material endpoints on the accepted ASDEX maps.
 *
 * @param geo Constructed geometry in its simulation dimensions.
 * @param block Requested topology and plate heights.
 */
static void
check_endpoints(const struct gk_geometry *geo, const struct gkyl_gk_block_geom_info *block)
{
  const struct gkyl_tok_geo_grid_inp *grid = &block->geometry.tok_grid_info;
  bool sol = grid->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL;
  bool pf = grid->ftype == GKYL_GEOMETRY_TOKAMAK_PF_LO_R;
  if (!sol && !pf) {
    return;
  }
  // Deflation retains the modal corner map; reconstruct its nodal values here.
  struct gkyl_nodal_ops *ops = gkyl_nodal_ops_new(&geo->basis, &geo->grid, false);
  struct gkyl_array *nodes = gkyl_array_new(GKYL_DOUBLE, 3, geo->nrange_corn.volume);
  gkyl_nodal_ops_m2n(
    ops, &geo->basis, &geo->grid, &geo->nrange_corn, &geo->local, 3, nodes, geo->geo_corn.mc2p,
    false
  );
  int theta = geo->grid.ndim - 1;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &geo->nrange_corn);
  while (gkyl_range_iter_next(&it)) {
    bool first = it.idx[theta] == geo->nrange_corn.lower[theta];
    bool last = it.idx[theta] == geo->nrange_corn.upper[theta];
    if (!first && !(sol && last)) {
      continue;
    }
    const double *rz = gkyl_array_cfetch(nodes, gkyl_range_idx(&geo->nrange_corn, it.idx));
    double expected = first ? grid->zmin_right : grid->zmin_left;
    TEST_CHECK(fabs(rz[1] - expected) < 1e-9);
    TEST_MSG("material Z %.17g; expected %.17g", rz[1], expected);
  }
  gkyl_array_release(nodes);
  gkyl_nodal_ops_release(ops);
}

// Run the public geometry constructor and retain its selected radial interval.
static double
adjust_blocks(struct gkyl_gk_block_geom_info block, int count)
{
  char directory[] = "/tmp/gkyl-rho-wall-XXXXXX";
  TEST_ASSERT(mkdtemp(directory) != NULL);
  int ndim = count == 2 ? 3 : 2;
  struct gkyl_gk_block_geom *bg = gkyl_gk_block_geom_new(ndim, count);
  for (int b = 0; b < count; ++b) {
    struct gkyl_gk_block_geom_info member = block;
    if (count == 2) {
      // Axisymmetric SOL copies joined in alpha exercise grouped radial motion.
      member.lower[2] = block.lower[1];
      member.upper[2] = block.upper[1];
      member.cells[2] = block.cells[1];
      member.cuts[2] = 1;
      member.lower[1] = (b - 1) * 0.01;
      member.upper[1] = b * 0.01;
      member.cells[1] = 1;
      for (int edge = 0; edge < 2; ++edge) {
        member.connections[2][edge] = (struct gkyl_target_edge){.dir = 2, .edge = GKYL_PHYSICAL};
      }
      member.connections[1][b ? 0 : 1] = (struct gkyl_target_edge){
        .bid = 1 - b,
        .dir = 1,
        .edge = b ? GKYL_UPPER_POSITIVE : GKYL_LOWER_POSITIVE,
      };
    }
    gkyl_gk_block_geom_set_block(bg, b, &member);
  }
  struct gkyl_gyrokinetic_multib *inp = gkyl_calloc(1, sizeof(*inp));
  snprintf(inp->name, sizeof inp->name, "%s/geometry", directory);
  inp->cdim = ndim;
  inp->poly_order = 1;
  inp->basis_type = GKYL_BASIS_MODAL_SERENDIPITY;
  inp->gk_block_geom = bg;
  inp->adjust_if_exceeding_wall = true;
  inp->comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = false});

  struct gkyl_gyrokinetic_multib_app *app = gkyl_gyrokinetic_multib_app_new_geom(inp);
  TEST_ASSERT(app != NULL);
  const struct gkyl_gk_block_geom_info *effective =
    gkyl_gk_block_geom_get_block(app->gk_block_geom, 0);
  bool pf = gkyl_rho_wall_family(block.geometry.tok_grid_info.ftype) == 2;
  double selected = pf ? effective->lower[0] : effective->upper[0];
  for (int b = 0; b < count; ++b) {
    effective = gkyl_gk_block_geom_get_block(app->gk_block_geom, b);
    TEST_CHECK(
      (pf ? effective->upper[0] : effective->lower[0]) == (pf ? block.upper[0] : block.lower[0])
    );
    TEST_CHECK((pf ? effective->lower[0] : effective->upper[0]) == selected);
    TEST_CHECK(pf ? selected >= block.lower[0] : selected <= block.upper[0]);
    const struct gkyl_gk_block_geom_info *original = gkyl_gk_block_geom_get_block(bg, b);
    TEST_CHECK(original->lower[0] == block.lower[0] && original->upper[0] == block.upper[0]);
    check_geometry(app->singleb_apps[b]->gk_geom);
    check_endpoints(app->singleb_apps[b]->gk_geom, &block);
  }

  gkyl_gyrokinetic_multib_app_release_geom(app);
  gkyl_comm_release(inp->comm);
  gkyl_gk_block_geom_release(bg);
  gkyl_free(inp);
  remove_outputs(directory);
  return selected;
}

// Single-block form of the constructor fixture.
static double
adjust_block(struct gkyl_gk_block_geom_info block)
{
  return adjust_blocks(block, 1);
}

// Make a PF branch below the ASDEX X-point with fixed-height material cuts.
static struct gkyl_gk_block_geom_info
pf_block(double lower)
{
  struct gkyl_gk_block_geom_info block = sol_block(0.15, 2, 8);
  block.lower[0] = lower;
  block.geometry.tok_grid_info.ftype = GKYL_GEOMETRY_TOKAMAK_PF_LO_R;
  block.geometry.tok_grid_info.use_cubics = true;
  block.geometry.tok_grid_info.straight_xpt_ray = true;
  block.geometry.tok_grid_info.zmin_left = -1.10;
  block.geometry.tok_grid_info.zmin_right = -1.10;
  struct gkyl_tok_geo *eq =
    gkyl_tok_geo_new(&block.geometry.efit_info, &block.geometry.tok_grid_info);
  block.upper[0] = eq->psisep;
  gkyl_tok_geo_release(eq);
  return block;
}

// PF shrinkage raises the lower flux bound and preserves the shared separatrix.
static void
test_rho_wall_private_flux_ho(void)
{
  struct gkyl_gk_block_geom_info block = pf_block(0.1448);
  double selected = adjust_block(block);
  TEST_CHECK(selected > block.lower[0] && selected < block.upper[0]);
  struct gkyl_tok_geo *eq =
    gkyl_tok_geo_new(&block.geometry.efit_info, &block.geometry.tok_grid_info);
  double axis = eq->efit->simag, sep = eq->psisep;
  gkyl_tok_geo_release(eq);
  double requested = sqrt((block.lower[0] - axis) / (sep - axis));
  gkyl_gk_geometry_tok_set_grid_extents(
    block.geometry.efit_info, &block.geometry.tok_grid_info, &block.lower[1], &block.upper[1]
  );

  bool found = false;
  for (int step = 0; step < 12 && !found; ++step) {
    double rho;
    if (step) {
      TEST_ASSERT(gkyl_rho_wall_next(requested, 1.0, axis, sep, 2, step, &rho, &block.lower[0]));
    }
    struct tok_wall_trial trial = {0};
    tok_wall_trial_begin(&trial, 0);
    struct gk_geometry *geo = build_trial(&block, &trial);
    found = tok_wall_trial_end(&trial) == 0 && !trial.row_rule_refused;
    if (found) {
      TEST_CHECK(fabs(block.lower[0] - selected) < 32 * DBL_EPSILON);
      TEST_MSG("PF fine candidate %.17g; application %.17g", block.lower[0], selected);
      check_geometry(geo);
    }
    gkyl_gk_geometry_release(geo);
  }
  TEST_CHECK(found);
}

// Contained requests keep their bounds at both radial/parallel resolutions.
static void
test_rho_wall_contained_ho(void)
{
  TEST_CHECK(adjust_block(sol_block(0.152, 2, 8)) == 0.152);
  TEST_CHECK(adjust_block(sol_block(0.152, 4, 16)) == 0.152);
}

// Core intervals are validated but never adjusted.
static void
test_rho_wall_core_ho(void)
{
  struct gkyl_gk_block_geom_info block = sol_block(0.145, 2, 16);
  block.lower[0] = 0.14;
  block.geometry.tok_grid_info.ftype = GKYL_GEOMETRY_TOKAMAK_CORE;
  block.geometry.tok_grid_info.use_cubics = true;
  TEST_CHECK(adjust_block(block) == block.upper[0]);
}

// Compare the application search with every finer candidate, using real wall checks.
static void
test_rho_wall_sol_fine_reference_ho(void)
{
  struct gkyl_gk_block_geom_info block = sol_block(0.153, 2, 8);
  double selected = adjust_block(block);
  TEST_CHECK(selected < block.upper[0]);
  struct gkyl_tok_geo *eq =
    gkyl_tok_geo_new(&block.geometry.efit_info, &block.geometry.tok_grid_info);
  double axis = eq->efit->simag, sep = eq->psisep;
  gkyl_tok_geo_release(eq);
  double requested = sqrt((block.upper[0] - axis) / (sep - axis));
  double other = sqrt((block.lower[0] - axis) / (sep - axis));
  gkyl_gk_geometry_tok_set_grid_extents(
    block.geometry.efit_info, &block.geometry.tok_grid_info, &block.lower[1], &block.upper[1]
  );

  bool found = false;
  for (int step = 0; step < 40 && !found; ++step) {
    double rho = requested;
    if (step) {
      TEST_ASSERT(gkyl_rho_wall_next(requested, other, axis, sep, 1, step, &rho, &block.upper[0]));
    }
    struct tok_wall_trial trial = {0};
    tok_wall_trial_begin(&trial, 1);
    struct gk_geometry *geo = build_trial(&block, &trial);
    found = tok_wall_trial_end(&trial) == 0 && !trial.row_rule_refused;
    if (found) {
      TEST_CHECK(fabs(block.upper[0] - selected) < 32 * DBL_EPSILON);
      TEST_MSG("first fine candidate %.17g; application selected %.17g", block.upper[0], selected);
      check_geometry(geo);
    }
    gkyl_gk_geometry_release(geo);
  }
  TEST_CHECK(found);

  // Alpha neighbors must retain compatible shared radial bounds in 3x.
  double grouped = adjust_blocks(sol_block(0.153, 2, 8), 2);
  TEST_CHECK(fabs(grouped - selected) < 32 * DBL_EPSILON);
}

// A user map is unsupported even when it happens to be the identity.
static void
identity_map(double t, const double *x, double *out, void *ctx)
{
  out[0] = x[0];
}

// Model a multi-rank communicator without starting MPI: rejection precedes construction.
static int
two_ranks(struct gkyl_comm *comm, int *size)
{
  *size = 2;
  return 0;
}

// Simulate agreeing ranks for the preflight that precedes the unsupported-MPI refusal.
static int
wall_serial_agreement(
  struct gkyl_comm *comm, enum gkyl_elem_type type, enum gkyl_array_op op, int nelem,
  const void *inp, void *out
)
{
  TEST_ASSERT(type == GKYL_INT_64 && op == GKYL_MAX);
  memcpy(out, inp, nelem * sizeof(int64_t));
  return 0;
}

// Both constructor entry points must reject unsupported adjustment declarations.
static void
test_rho_wall_restrictions_ho(void)
{
  for (int mode = 0; mode < 5; ++mode) {
    int ndim = mode == 3 ? 1 : 2;
    struct gkyl_gk_block_geom *bg = gkyl_gk_block_geom_new(ndim, 1);
    struct gkyl_gk_block_geom_info block = sol_block(0.152, 2, 8);
    if (ndim == 1) {
      block.geometry.world[0] = 0.151;
      block.lower[0] = -M_PI;
      block.upper[0] = M_PI;
    }
    if (mode == 2) {
      block.geometry.position_map_info.maps[0] = identity_map;
    }
    if (mode == 4) {
      block.geometry.tok_grid_info.enforce_wall = false;
    }
    gkyl_gk_block_geom_set_block(bg, 0, &block);
    struct gkyl_gyrokinetic_multib *inp = gkyl_calloc(1, sizeof(*inp));
    inp->cdim = ndim;
    inp->poly_order = mode == 1 ? 2 : 1;
    inp->gk_block_geom = bg;
    inp->adjust_if_exceeding_wall = true;
    struct gkyl_comm_priv fake = {.get_size = two_ranks, .allreduce_host = wall_serial_agreement};
    struct gkyl_comm *comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = false});
    inp->comm = mode == 0 ? &fake.pub_comm : comm;

    TEST_CHECK(gkyl_gyrokinetic_multib_app_new_geom(inp) == NULL);
    TEST_CHECK(gkyl_gyrokinetic_multib_app_new(inp) == NULL);
    gkyl_comm_release(comm);
    gkyl_gk_block_geom_release(bg);
    gkyl_free(inp);
  }
}

// Verify refusal and its reason through both public constructor entry points.
static void
check_refusal(struct gkyl_gk_block_geom_info block, const char *reason)
{
  struct gkyl_gk_block_geom *bg = gkyl_gk_block_geom_new(2, 1);
  gkyl_gk_block_geom_set_block(bg, 0, &block);
  struct gkyl_gyrokinetic_multib *inp = gkyl_calloc(1, sizeof(*inp));
  inp->cdim = 2;
  inp->poly_order = 1;
  inp->basis_type = GKYL_BASIS_MODAL_SERENDIPITY;
  inp->gk_block_geom = bg;
  inp->adjust_if_exceeding_wall = true;
  inp->comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = false});

  for (int full = 0; full < 2; ++full) {
    FILE *capture = tmpfile();
    TEST_ASSERT(capture != NULL);
    fflush(stderr);
    int saved = dup(STDERR_FILENO);
    TEST_ASSERT(saved >= 0 && dup2(fileno(capture), STDERR_FILENO) >= 0);
    void *app = full ? gkyl_gyrokinetic_multib_app_new(inp) :
                       gkyl_gyrokinetic_multib_app_new_geom(inp);
    fflush(stderr);
    TEST_ASSERT(dup2(saved, STDERR_FILENO) >= 0);
    close(saved);
    char report[32768];
    rewind(capture);
    size_t n = fread(report, 1, sizeof report - 1, capture);
    report[n] = 0;
    fclose(capture);
    TEST_CHECK(app == NULL);
    TEST_CHECK(strstr(report, reason) != NULL);
    TEST_MSG("expected %s; received %s", reason, report);
  }

  gkyl_comm_release(inp->comm);
  gkyl_gk_block_geom_release(bg);
  gkyl_free(inp);
}

// Supply distinct, finite ASDEX divertor callback declarations.
static void
outer_plate(double s, double *rz)
{
  rz[0] = 1.6 + 0.4 * s;
  rz[1] = -0.9;
}

static void
inner_plate(double s, double *rz)
{
  rz[0] = 1.1 + 0.3 * s;
  rz[1] = -1.0;
}

// An invalid callback must never be repaired by moving the radial boundary.
static void
invalid_plate(double s, double *rz)
{
  uint64_t invalid = UINT64_C(0x7ff8000000000000);
  memcpy(&rz[0], &invalid, sizeof invalid);
  rz[1] = -0.9;
}

// Invalid bounds and unavailable fixed endpoints must fail before searching.
static void
test_rho_wall_invalid_declarations_ho(void)
{
  struct gkyl_gk_block_geom_info block = sol_block(0.152, 2, 8);
  uint64_t invalid = UINT64_C(0x7ff8000000000000);
  memcpy(&block.upper[0], &invalid, sizeof invalid);
  check_refusal(block, "reason=invalid_radial_bounds");
  invalid = UINT64_C(0x7ff0000000000000);
  memcpy(&block.upper[0], &invalid, sizeof invalid);
  check_refusal(block, "reason=invalid_radial_bounds");
  block.upper[0] = block.lower[0];
  check_refusal(block, "reason=invalid_radial_bounds");

  block = sol_block(0.152, 2, 8);
  block.geometry.tok_grid_info.zmin_left = -2.0;
  check_refusal(block, "reason=fixed_boundary_target_unavailable");

  // A valid contour with its fixed edge outside the vessel cannot be repaired
  // by moving its other edge; test actual construction, not just bound arithmetic.
  block = sol_block(0.155, 2, 8);
  block.lower[0] = 0.154;
  check_refusal(block, "reason=fixed_boundary_outside_vessel");

  // A valid explicit wall segment with no strike cannot replace the fixed end.
  int upper_wall[] = {5, 6};
  block = sol_block(0.152, 2, 8);
  block.geometry.tok_grid_info.plate_spec = true;
  block.geometry.tok_grid_info.plate_func_lower = outer_plate;
  block.geometry.tok_grid_info.plate_func_upper = inner_plate;
  block.geometry.tok_grid_info.extend_to_limiter = true;
  block.geometry.tok_grid_info.divertor_wall[0] = (struct gkyl_tok_geo_wall_target){2, upper_wall};
  check_refusal(block, "reason=fixed_boundary_target_unavailable");

  block.geometry.tok_grid_info.divertor_wall[0] = (struct gkyl_tok_geo_wall_target){0};
  block.geometry.tok_grid_info.plate_func_lower = invalid_plate;
  check_refusal(block, "reason=fixed_boundary_target_unavailable");

  // The wall leaves less than one fine increment between the two boundaries.
  block = sol_block(0.152065, 2, 8);
  block.lower[0] = 0.15202;
  check_refusal(block, "reason=region_shrunk_to_adjuster_floor");
}

TEST_LIST = {
  {"test_rho_wall_core_ho", test_rho_wall_core_ho},
  {"test_rho_wall_private_flux_ho", test_rho_wall_private_flux_ho},
  {"test_rho_wall_invalid_declarations_ho", test_rho_wall_invalid_declarations_ho},
  {"test_rho_wall_contained_ho", test_rho_wall_contained_ho},
  {"test_rho_wall_sol_fine_reference_ho", test_rho_wall_sol_fine_reference_ho},
  {"test_rho_wall_restrictions_ho", test_rho_wall_restrictions_ho},
  {NULL, NULL}
};

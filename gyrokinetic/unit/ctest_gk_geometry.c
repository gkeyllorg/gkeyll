#include <acutest.h>

#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_nodal_ops.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_gen_miller_eqdsk_priv.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_rio.h>
#include <gkyl_efit.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static void
miller_shape_constant(double t, const double *xc, double *GKYL_RESTRICT out, void *ctx)
{
  out[0] = *(const double *)ctx;
}

// Linear shaping profile c0 + c1*r, with ctx = {c0, c1}.
static void
miller_shape_linear(double t, const double *xc, double *GKYL_RESTRICT out, void *ctx)
{
  const double *coef = ctx;
  out[0] = coef[0] + coef[1] * xc[0];
}

struct query_ctx {
  int ndim, order, field;
};

/**
 * Supply independently known polynomial fields for modal-query tests.
 *
 * @param t Unused time.
 * @param xc Computational coordinates.
 * @param out Field values.
 * @param vctx Dimension, order and field selector.
 */
static void
query_polynomial(double t, const double *xc, double *out, void *vctx)
{
  struct query_ctx *ctx = vctx;
  double value = 0;
  for (int d = 0; d < ctx->ndim; ++d) {
    value += (d + 1) * xc[d] + (ctx->order == 2 ? 0.1 * xc[d] * xc[d] : 0);
  }
  if (ctx->field == 0) {
    out[0] = 2 + 0.1 * value;
  } else if (ctx->field == 1) {
    out[0] = 0.2 + 0.01 * value;
    out[1] = -0.7;
    out[2] = 0.4;
  } else {
    out[0] = 2 + 0.05 * value;
    out[1] = 0.3;
    out[2] = 7.2;
  }
}

/**
 * Allocate just the arrays used by queries, with a ghosted index layout.
 *
 * @param ndim Configuration dimension.
 * @param order Polynomial order.
 * @return Manufactured host geometry.
 */
static struct gk_geometry
query_geometry(int ndim, int order)
{
  struct gk_geometry geo = {.geometry_id = GKYL_GEOMETRY_TOKAMAK};
  gkyl_rect_grid_init(&geo.grid, ndim, (double[]){0, 0, 0}, (double[]){1, 1, 1}, (int[]){4, 4, 4});
  gkyl_cart_modal_serendip(&geo.basis, ndim, order);
  gkyl_create_grid_ranges(&geo.grid, (int[]){1, 1, 1}, &geo.local_ext, &geo.local);
  geo.geo_int.bmag = gkyl_array_new(GKYL_DOUBLE, geo.basis.num_basis, geo.local_ext.volume);
  geo.geo_int.bcart = gkyl_array_new(GKYL_DOUBLE, 3 * geo.basis.num_basis, geo.local_ext.volume);
  geo.geo_int.mc2p = gkyl_array_new(GKYL_DOUBLE, 3 * geo.basis.num_basis, geo.local_ext.volume);
  struct gkyl_array *arrays[] = {geo.geo_int.bmag, geo.geo_int.bcart, geo.geo_int.mc2p};
  for (int field = 0; field < 3; ++field) {
    struct query_ctx ctx = {ndim, order, field};
    gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(
      &geo.grid, &geo.basis, order + 1, field == 0 ? 1 : 3, query_polynomial, &ctx
    );
    gkyl_proj_on_basis_advance(proj, 0, &geo.local, arrays[field]);
    gkyl_proj_on_basis_release(proj);
  }
  return geo;
}

/**
 * Free the manufactured geometry's three arrays.
 *
 * @param geo Manufactured geometry.
 */
static void
query_release(struct gk_geometry *geo)
{
  gkyl_array_release(geo->geo_int.bmag);
  gkyl_array_release(geo->geo_int.bcart);
  gkyl_array_release(geo->geo_int.mc2p);
}

/**
 * Compare polynomial field queries in 1x, 2x and 3x at orders one and two.
 *
 */
static void
test_modal_queries_ho(void)
{
  for (int ndim = 1; ndim <= 3; ++ndim) {
    for (int order = 1; order <= 2; ++order) {
      struct gk_geometry geo = query_geometry(ndim, order);
      for (int point = 0; point <= 10; ++point) {
        double xc[] = {0.1 * point, 0.1 * point, 0.1 * point};
        double bmag, expected_bmag, bhat[3], map[3], actual[3], expected[3];
        struct query_ctx ctx = {ndim, order, 0};
        query_polynomial(0, xc, &expected_bmag, &ctx);
        ctx.field = 1;
        query_polynomial(0, xc, bhat, &ctx);
        ctx.field = 2;
        query_polynomial(0, xc, map, &ctx);
        gkyl_gk_geometry_geo_int_bmag_at_comp_coord(&geo, xc, &bmag);
        TEST_CHECK(gkyl_compare(bmag, expected_bmag, 2e-13));
        gkyl_gk_geometry_geo_int_bfieldcart_at_comp_coord(&geo, xc, actual);
        for (int d = 0; d < 3; ++d) {
          TEST_CHECK(gkyl_compare(actual[d], expected_bmag * bhat[d], 2e-13));
        }
        gkyl_gk_geometry_geo_int_comp2cyl_coords(&geo, xc, actual);
        TEST_CHECK(gkyl_compare(actual[0], map[0], 2e-13));
        TEST_CHECK(gkyl_compare(actual[1], map[2], 2e-13)); // Unwrapped phi > 2pi.
        TEST_CHECK(gkyl_compare(actual[2], map[1], 2e-13));
        expected[0] = bmag * (cos(map[2]) * bhat[0] + sin(map[2]) * bhat[1]);
        expected[1] = bmag * (-sin(map[2]) * bhat[0] + cos(map[2]) * bhat[1]);
        expected[2] = bmag * bhat[2];
        gkyl_gk_geometry_geo_int_bfieldcyl_at_comp_coord(&geo, xc, actual);
        for (int d = 0; d < 3; ++d) {
          TEST_CHECK(gkyl_compare(actual[d], expected[d], 2e-13));
        }
        gkyl_gk_geometry_geo_int_bfieldtor_at_comp_coord(&geo, xc, actual);
        TEST_CHECK(gkyl_compare(actual[0], expected[1], 2e-13));
        TEST_CHECK(gkyl_compare(actual[1], hypot(expected[0], expected[2]), 2e-13));
      }
      query_release(&geo);
    }
  }
}

/**
 * Set a vector or scalar constant in every modal cell.
 *
 * @param geo Manufactured geometry.
 * @param array Array to set.
 * @param values Constant components.
 */
static void
query_constant(struct gk_geometry *geo, struct gkyl_array *array, const double *values)
{
  gkyl_array_clear(array, 0);
  int nb = geo->basis.num_basis;
  for (long cell = 0; cell < array->size; ++cell) {
    double *coeff = gkyl_array_fetch(array, cell);
    for (int comp = 0; comp < array->ncomp / nb; ++comp) {
      coeff[comp * nb] = values[comp] * pow(2, 0.5 * geo->basis.ndim);
    }
  }
}

/**
 * Check spatial conversions, shaping, field reversal, and zero poloidal field.
 *
 */
static void
test_coordinate_queries_ho(void)
{
  struct gk_geometry geo = query_geometry(2, 1);
  double xc[] = {0.3, 0.8}, out[3];
  struct gkyl_gen_miller_eqdsk_inp miller = {
    .Rmajor_axis = 2,
    .Zvert_axis = 0.2,
    .kappa = miller_shape_constant,
    .kappa_ctx = &(double){1},
  };
  double kappa[] = {1, 1.5, 1.5, 1.5}, delta[] = {0, 0.35, 0.35, 0.35};
  double a_shift[] = {0, 0, 0.4, 0.4}; // Values at the tested surface.
  for (int shape = 0; shape < 4; ++shape) {
    miller.kappa = shape ? miller_shape_constant : NULL;
    miller.kappa_ctx = &(double){1.5}; // NULL selects the generator default.
    miller.delta = miller_shape_constant;
    miller.delta_ctx = &(double){shape ? 0.35 : 0};
    miller.a_shift = miller_shape_constant;
    miller.a_shift_ctx = &(double){a_shift[shape]};
    double radius = 0.4;
    double slopes[] = {0.8, 0.5, -0.6};
    double coef[][2] = {
      {kappa[shape] - slopes[0] * radius, slopes[0]},
      {delta[shape] - slopes[1] * radius, slopes[1]},
      {a_shift[shape] - slopes[2] * radius, slopes[2]}
    };
    if (shape == 3) {
      // Radially varying shaping with the same values at the tested surface.
      miller.kappa = miller.delta = miller.a_shift = miller_shape_linear;
      miller.kappa_ctx = coef[0];
      miller.delta_ctx = coef[1];
      miller.a_shift_ctx = coef[2];
    }
    for (int angle = -15; angle <= 15; ++angle) {
      double theta = angle * 0.2, phi = -0.6;
      double Rmajor = 2 - a_shift[shape] * radius * radius / 4 +
                      radius * cos(theta + asin(delta[shape]) * sin(theta));
      double Zvert = 0.2 + kappa[shape] * radius * sin(theta);
      for (int cartesian = 0; cartesian < 2; ++cartesian) {
        geo.geometry_id = cartesian ? GKYL_GEOMETRY_MAPC2P : GKYL_GEOMETRY_TOKAMAK;
        double mapped[3] = {Rmajor, Zvert, phi};
        if (cartesian) {
          mapped[0] = Rmajor * cos(phi);
          mapped[1] = Rmajor * sin(phi);
          mapped[2] = Zvert;
        }
        query_constant(&geo, geo.geo_int.mc2p, mapped);
        gkyl_gk_geometry_geo_int_comp2miller_coords(&geo, xc, &miller, out);
        TEST_CHECK(gkyl_compare(out[0], radius, 2e-12));
        TEST_CHECK(gkyl_compare(out[1], theta, 2e-12));
        TEST_CHECK(gkyl_compare(out[2], phi, 2e-12));
        gkyl_gk_geometry_geo_int_comp2tor_coords(&geo, xc, 2, 0.2, out);
        TEST_CHECK(gkyl_compare(out[0], hypot(Rmajor - 2, Zvert - 0.2), 2e-12));
        TEST_CHECK(gkyl_compare(out[1], atan2(Zvert - 0.2, Rmajor - 2), 2e-12));
        for (int sign = -1; sign <= 1; sign += 2) {
          query_constant(&geo, geo.geo_int.bmag, (double[]){2});
          query_constant(&geo, geo.geo_int.bcart, (double[]){-sign * sin(phi), sign * cos(phi), 0});
          gkyl_gk_geometry_geo_int_bfieldtor_at_comp_coord(&geo, xc, out);
          TEST_CHECK(gkyl_compare(out[0], 2 * sign, 2e-13));
          TEST_CHECK(fabs(out[1]) < 1e-13);
        }
      }
    }
  }
  // A valid root near the shift-induced fold must not be rejected because
  // the initial bracketing step overshoots the fold.
  geo.geometry_id = GKYL_GEOMETRY_TOKAMAK;
  miller = (struct gkyl_gen_miller_eqdsk_inp){
    .Rmajor_axis = 2,
    .kappa = miller_shape_constant,
    .kappa_ctx = &(double){1},
    .a_shift = miller_shape_constant,
    .a_shift_ctx = &(double){2},
  };
  double radius = 0.9999;
  query_constant(&geo, geo.geo_int.mc2p, (double[]){2 + radius - 0.5 * radius * radius, 0, 0});
  gkyl_gk_geometry_geo_int_comp2miller_coords(&geo, xc, &miller, out);
  TEST_CHECK(gkyl_compare(out[0], radius, 1e-10));
  query_release(&geo);
}

/**
 * Check deterministic traces, including a local MPI-like subdomain boundary.
 *
 */
static void
test_query_traces_ho(void)
{
  struct gk_geometry geo = query_geometry(1, 1);
  query_constant(&geo, geo.geo_int.bmag, (double[]){1});
  double *cell = gkyl_array_fetch(geo.geo_int.bmag, gkyl_range_idx(&geo.local, (int[]){3}));
  cell[0] = 3 * sqrt(2.0);
  double out;
  gkyl_gk_geometry_geo_int_bmag_at_comp_coord(&geo, (double[]){0.5}, &out);
  TEST_CHECK(gkyl_compare(out, 3, 1e-14));
  gkyl_sub_range_init(&geo.local, &geo.local_ext, (int[]){1}, (int[]){2});
  gkyl_gk_geometry_geo_int_bmag_at_comp_coord(&geo, (double[]){0.5}, &out);
  TEST_CHECK(gkyl_compare(out, 1, 1e-14));
  query_release(&geo);
}

/**
 * Verify fail-fast behavior in child processes without terminating the suite.
 *
 */
static void
test_query_failures_ho(void)
{
  struct gk_geometry geo = query_geometry(1, 1);
  for (int scenario = 0; scenario < 9; ++scenario) {
    int pipefd[2];
    TEST_ASSERT(pipe(pipefd) == 0);
    fflush(NULL);
    pid_t pid = fork();
    TEST_ASSERT(pid >= 0);
    if (pid == 0) {
      close(pipefd[0]);
      dup2(pipefd[1], STDERR_FILENO);
      close(pipefd[1]);
      double xc[] = {0.3}, out[3];
      struct gkyl_gen_miller_eqdsk_inp miller = {
        .Rmajor_axis = 2,
        .kappa = miller_shape_constant,
        .kappa_ctx = &(double){1},
      };
      switch (scenario) {
        case 0:
          gkyl_gk_geometry_geo_int_bmag_at_comp_coord(NULL, xc, out);
          break;
        case 1:
          xc[0] = 1.1;
          gkyl_gk_geometry_geo_int_bmag_at_comp_coord(&geo, xc, out);
          break;
        case 2:
          xc[0] = gkyl_get_dnan();
          gkyl_gk_geometry_geo_int_bmag_at_comp_coord(&geo, xc, out);
          break;
        case 3:
          geo.geometry_id = GKYL_GEOMETRY_FROMFILE;
          gkyl_gk_geometry_geo_int_comp2cyl_coords(&geo, xc, out);
          break;
        case 4:
          query_constant(&geo, geo.geo_int.mc2p, (double[]){2, 0, 0});
          gkyl_gk_geometry_geo_int_comp2tor_coords(&geo, xc, 2, 0, out);
          break;
        case 5:
          miller.kappa = miller_shape_constant;
          miller.kappa_ctx = &(double){-1};
          gkyl_gk_geometry_geo_int_comp2miller_coords(&geo, xc, &miller, out);
          break;
        case 6:
          query_constant(&geo, geo.geo_int.mc2p, (double[]){10, 0, 0});
          miller.a_shift = miller_shape_constant;
          miller.a_shift_ctx = &(double){2};
          gkyl_gk_geometry_geo_int_comp2miller_coords(&geo, xc, &miller, out);
          break;
        case 7:
          query_constant(&geo, geo.geo_int.mc2p, (double[]){0, 0, 0});
          gkyl_gk_geometry_geo_int_comp2cyl_coords(&geo, xc, out);
          break;
        case 8:
          gkyl_sub_range_init(&geo.local, &geo.local_ext, (int[]){3}, (int[]){4});
          gkyl_gk_geometry_geo_int_bmag_at_comp_coord(&geo, xc, out);
          break;
      }
      _exit(0);
    }
    close(pipefd[1]);
    char message[512] = {0};
    ssize_t count = read(pipefd[0], message, sizeof message - 1);
    close(pipefd[0]);
    int status;
    TEST_ASSERT(waitpid(pid, &status, 0) == pid);
    TEST_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE);
    TEST_MSG("scenario=%d status=%d message=%s", scenario, status, message);
    TEST_CHECK(count > 0 && strstr(message, "geo_int query:") != NULL);
  }
  query_release(&geo);
}

// A helical cylindrical map with independently known tangents and derivatives.
static void
world_map(double t, const double *xc, double *out, void *ctx)
{
  double phi = xc[1] + xc[2];
  out[0] = xc[0] * cos(phi);
  out[1] = xc[0] * sin(phi);
  out[2] = xc[2];
}

static void
world_field(double t, const double *xc, double *out, void *ctx)
{
  double phi = xc[1] + xc[2];
  out[0] = -xc[0] * sin(phi);
  out[1] = xc[0] * cos(phi);
  out[2] = 1.0;
}

/**
 * Check 1D/2D world-slice tangents and derivatives against an analytic helix,
 * independence from the auxiliary grid width, and consistency after modal reconstruction.
 */
static void
test_world_slice_ho(void)
{
  for (int ndim = 1; ndim <= 2; ++ndim) {
    for (int wide = 0; wide < 2; ++wide) {
      struct gkyl_gk_geometry_inp inp = {
        .geometry_id = GKYL_GEOMETRY_MAPC2P,
        .mapc2p = world_map,
        .bfield_func = world_field,
      };

      double lower[] = {1.8, -0.4}, upper[] = {2.2, 0.4};
      int cells[] = {2, 4}, ghost[] = {1, 1, 1};

      gkyl_rect_grid_init(&inp.grid, ndim, &lower[2 - ndim], &upper[2 - ndim], &cells[2 - ndim]);
      gkyl_cart_modal_serendip(&inp.basis, ndim, 1);
      gkyl_create_grid_ranges(&inp.grid, ghost, &inp.local_ext, &inp.local);

      inp.global = inp.local;
      inp.global_ext = inp.local_ext;
      inp.world[0] = ndim == 1 ? 2.0 : 0.3;
      inp.world[1] = 0.3;
      inp.geo_grid = gkyl_gk_geometry_augment_grid(inp.grid, inp);

      // Deliberately vary the artificial width; the world slice and its
      // derivative sampling must not depend on this choice.
      double lo3[3], hi3[3];
      for (int d = 0; d < 3; ++d) {
        lo3[d] = inp.geo_grid.lower[d];
        hi3[d] = inp.geo_grid.upper[d];
      }
      lo3[1] = 0.3 - (wide ? 0.1 : 0.01);
      hi3[1] = 0.3 + (wide ? 0.1 : 0.01);
      gkyl_rect_grid_init(&inp.geo_grid, 3, lo3, hi3, inp.geo_grid.cells);
      gkyl_cart_modal_serendip(&inp.geo_basis, 3, 1);
      gkyl_create_grid_ranges(&inp.geo_grid, ghost, &inp.geo_local_ext, &inp.geo_local);

      inp.geo_global = inp.geo_local;
      inp.geo_global_ext = inp.geo_local_ext;
      inp.position_map = gkyl_position_map_null_new();
      struct gk_geometry *full = gkyl_gk_geometry_mapc2p_new(&inp);
      struct gk_geometry *geo = gkyl_gk_geometry_deflate(full, &inp);

      TEST_CHECK(inp.position_map->constB_ctx->psi_min == inp.geo_grid.lower[0]);
      TEST_CHECK(inp.position_map->constB_ctx->psi_max == inp.geo_grid.upper[0]);
      TEST_CHECK(inp.position_map->constB_ctx->alpha_min == inp.geo_grid.lower[1]);
      TEST_CHECK(inp.position_map->constB_ctx->alpha_max == inp.geo_grid.upper[1]);

      struct gkyl_array *saved = gkyl_array_new(GKYL_DOUBLE, 9, geo->nrange_int.volume);
      gkyl_array_copy(saved, geo->geo_int.dxdz_nodal);

      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &geo->nrange_int);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&geo->nrange_int, iter.idx);

        double eta = ((iter.idx[ndim - 1] & 1) ? 1.0 : -1.0) / sqrt(3.0);
        double z = -0.4 + ((iter.idx[ndim - 1] / 2) + 0.5 * (1.0 + eta)) * inp.grid.dx[ndim - 1];
        double radius = 2.0;
        if (ndim == 2) {
          radius =
            1.8 + (iter.idx[0] / 2 + 0.5 * (1.0 + ((iter.idx[0] & 1) ? 1.0 : -1.0) / sqrt(3.0))) *
                    inp.grid.dx[0];
        }

        double phi = 0.3 + z;
        const double *tan = gkyl_array_cfetch(saved, loc);
        const double *bcart = gkyl_array_cfetch(geo->geo_int.bcart_nodal, loc);
        const double *grad = gkyl_array_cfetch(geo->geo_int.dxdz_grad_nodal, loc);

        double expected[] = {cos(phi),           sin(phi),          0,
                             -radius * sin(phi), radius * cos(phi), 0,
                             -radius * sin(phi), radius * cos(phi), 1};
        double dalpha[] = {-sin(phi),          cos(phi),           0,
                           -radius * cos(phi), -radius * sin(phi), 0,
                           -radius * cos(phi), -radius * sin(phi), 0};
        double dr[] = {0, 0, 0, -sin(phi), cos(phi), 0, -sin(phi), cos(phi), 0};

        for (int k = 0; k < 9; ++k) {
          TEST_CHECK(fabs(tan[k] - expected[k]) < 2e-6);
          if (ndim == 1) {
            TEST_CHECK(fabs(grad[k] - dr[k]) < 2e-4);
          }
          TEST_CHECK(fabs(grad[9 + k] - dalpha[k]) < 2e-4);
          TEST_MSG(
            "ndim=%d width=%d component=%d derivative error=%g", ndim, wide, k,
            grad[9 + k] - dalpha[k]
          );
        }

        double norm = sqrt(tan[6] * tan[6] + tan[7] * tan[7] + tan[8] * tan[8]);
        for (int k = 0; k < 3; ++k) {
          TEST_CHECK(fabs(bcart[k] - tan[6 + k] / norm) < 1e-10);
        }
      }

      // This is the same modal-to-nodal reconstruction used after file reads.
      gkyl_gk_geometry_populate_nodal(geo);
      gkyl_range_iter_init(&iter, &geo->nrange_int);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&geo->nrange_int, iter.idx);
        const double *before = gkyl_array_cfetch(saved, loc);
        const double *after = gkyl_array_cfetch(geo->geo_int.dxdz_nodal, loc);
        const double *bcart = gkyl_array_cfetch(geo->geo_int.bcart_nodal, loc);
        double norm = sqrt(after[6] * after[6] + after[7] * after[7] + after[8] * after[8]);
        for (int k = 0; k < 9; ++k) {
          TEST_CHECK(fabs(before[k] - after[k]) < 1e-12);
        }
        for (int k = 0; k < 3; ++k) {
          TEST_CHECK(fabs(bcart[k] - after[6 + k] / norm) < 1e-10);
        }
      }

      gkyl_array_release(saved);
      gkyl_gk_geometry_release(geo);
      gkyl_gk_geometry_release(full);
      gkyl_position_map_release(inp.position_map);
    }
  }
}

/**
 * Check that repeated metadata resets preserve the list size and values after
 * adding tokamak entries, and that the resulting owned list can be released.
 */
static void
test_metadata_growth_ho(void)
{
  struct gkyl_gk_geometry_inp inp = {.geometry_id = GKYL_GEOMETRY_MAPC2P};

  gkyl_rect_grid_init(&inp.grid, 1, (double[]){0}, (double[]){1}, (int[]){1});
  gkyl_cart_modal_serendip(&inp.basis, 1, 1);
  gkyl_create_grid_ranges(&inp.grid, (int[]){1}, &inp.local_ext, &inp.local);

  inp.global = inp.local;
  inp.global_ext = inp.local_ext;
  struct gk_geometry *geo = gkyl_gk_geometry_new(NULL, &inp, false);

  geo->geometry_id = GKYL_GEOMETRY_TOKAMAK;
  geo->geqdsk_sign_convention = 1;
  geo->half_domain = 1;

  gkyl_gk_geometry_reset_io_meta(geo);
  TEST_CHECK(geo->io_meta_basic_len == 3);

  gkyl_gk_geometry_reset_io_meta(geo);
  TEST_CHECK(geo->io_meta_basic_len == 3);
  TEST_CHECK(gkyl_msgpack_map_elem_get_uint(3, geo->io_meta_basic, "half_domain") == 1);

  gkyl_gk_geometry_release(geo);
}

/**
 * Check that equilibrium output preserves distinct radial and vertical metadata.
 */
static void
test_efit_metadata_ho(void)
{
  struct gkyl_gk_geometry_inp inp = {
    .geometry_id = GKYL_GEOMETRY_TOKAMAK,
    .efit_info =
      {.filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk", .rz_poly_order = 2, .flux_poly_order = 1},
  };
  struct gkyl_efit *efit = gkyl_efit_new(&inp.efit_info);
  TEST_ASSERT(fabs(efit->rcentr - efit->zmaxis) > 1.0);

  char path[] = "gkyl_geometry_efit_metadata_XXXXXX";
  int fd = mkstemp(path);
  TEST_ASSERT(fd >= 0);
  close(fd);
  gkyl_gk_geometry_write_efit(&inp, NULL, 0, path);

  struct gkyl_rect_grid grid;
  struct gkyl_array_header_info hdr = {0};
  TEST_ASSERT(gkyl_grid_sub_array_header_read(&grid, &hdr, path) == GKYL_ARRAY_RIO_SUCCESS);
  struct gkyl_msgpack_data metadata = {.meta_sz = hdr.meta_size, .meta = hdr.meta};
  struct gkyl_msgpack_map_elem values[] = {
    {.key = "rcentr", .elem_type = GKYL_MP_DOUBLE},
    {.key = "zmaxis", .elem_type = GKYL_MP_DOUBLE},
    {.key = "eqdsk_cocos_index", .elem_type = GKYL_MP_UNSIGNED_INT},
  };
  gkyl_msgpack_to_map_elem_list(&metadata, 3, values);
  TEST_CHECK(gkyl_compare(values[0].dval, efit->rcentr, 1e-14));
  TEST_CHECK(gkyl_compare(values[1].dval, efit->zmaxis, 1e-14));
  TEST_CHECK(values[2].uval == 3);

  gkyl_array_header_info_release(&hdr);
  gkyl_efit_release(efit);
  TEST_CHECK(unlink(path) == 0);
}

/**
 * CPU allocations start empty and do not inherit a supplied host's diagnostics.
 */
static void
test_gk_geometry_empty_diagnostics_ho(void)
{
  struct gkyl_gk_geometry_inp inp = {.geometry_id = GKYL_GEOMETRY_MAPC2P, .write_diagnostics = true};
  gkyl_rect_grid_init(&inp.grid, 1, (double[]){0}, (double[]){1}, (int[]){1});
  gkyl_cart_modal_serendip(&inp.basis, 1, 1);
  gkyl_create_grid_ranges(&inp.grid, (int[]){1}, &inp.local_ext, &inp.local);
  inp.global = inp.local;
  inp.global_ext = inp.local_ext;

  // Even a populated host argument is unused in the empty CPU constructor.
  struct gkyl_array *record = gkyl_array_new(GKYL_DOUBLE, 1, 1);
  struct gk_geometry host = {.xpoint_diagnostic = record, .theta_arc_diagnostic = record};
  struct gk_geometry *geo = gkyl_gk_geometry_new(&host, &inp, false);
  TEST_CHECK(geo->write_diagnostics);
  TEST_CHECK(geo->xpoint_diagnostic == NULL);
  TEST_CHECK(geo->theta_arc_diagnostic == NULL);

  gkyl_gk_geometry_release(geo);
  gkyl_array_release(record);
}

TEST_LIST = {
  {"test_gk_geometry_empty_diagnostics_ho", test_gk_geometry_empty_diagnostics_ho},
  {"gk_geo_world_slice_ho", test_world_slice_ho},
  {"gk_geo_metadata_growth_ho", test_metadata_growth_ho},
  {"gk_geo_efit_metadata_ho", test_efit_metadata_ho},
  {"gk_geo_modal_queries_ho", test_modal_queries_ho},
  {"gk_geo_coordinate_queries_ho", test_coordinate_queries_ho},
  {"gk_geo_query_traces_ho", test_query_traces_ho},
  {"gk_geo_query_failures_ho", test_query_failures_ho},
  {NULL, NULL}
};

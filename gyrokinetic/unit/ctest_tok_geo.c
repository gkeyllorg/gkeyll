#include <acutest.h>
#include <gkyl_eval_on_nodes.h>
#include <gkyl_gk_geometry_tok.h>
#include <gkyl_gk_geometry_priv.h>
#include <gkyl_position_map.h>
#include <gkyl_tok_geo_priv.h>
#include <gkyl_tok_geo_optional_priv.h>
#include <gkyl_util.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/wait.h>

enum { TOK_FIELD_N = 65 }; // Number of EQDSK nodes in each direction for the field tests.

struct tok_field_ctx {
  double psi_sign, tor_sign, shear;
};

/**
 * Write nested analytic flux surfaces and a linear F profile, constant in the SOL.
 *
 * @param stream Temporary GEQDSK stream owned by the caller.
 * @param ctx Flux orientation, toroidal orientation, and F slope.
 */
static void
tok_write_equilibrium(FILE *stream, const struct tok_field_ctx *ctx)
{
  const int count = TOK_FIELD_N;
  double boundary = ctx->psi_sign * 0.125;
  double header[] = {2, 2, 2, 1, 0, 2, 0, 0,        boundary, ctx->tor_sign * 1.5,
                     0, 0, 0, 2, 0, 0, 0, boundary, 0,        0};
  fprintf(stream, "%-48s%4d%4d%4d\n", "Tokamak field and curl reference", 0, count, count);
  for (int i = 0; i < 20; ++i) {
    fprintf(stream, "%16.9E%s", header[i], i % 5 == 4 ? "\n" : "");
  }
  // FPOL, pressure, FF', and pressure derivative, in axis-to-boundary order.
  for (int profile = 0; profile < 4; ++profile) {
    for (int i = 0; i < count; ++i) {
      double psi = boundary * i / (count - 1);
      double fpol = ctx->tor_sign * (3 + ctx->shear * psi);
      double value = profile == 0 ? fpol : profile == 2 ? fpol * ctx->tor_sign * ctx->shear : 0;
      fprintf(stream, "%16.9E%s", value, i % 5 == 4 ? "\n" : "");
    }
  }
  for (int iz = 0; iz < count; ++iz) {
    for (int ir = 0; ir < count; ++ir) {
      double Rmajor = 1 + 2.0 * ir / (count - 1), Zvert = -1 + 2.0 * iz / (count - 1);
      double offset = Rmajor - 2;
      double psi =
        ctx->psi_sign * (0.5 * (offset * offset + Zvert * Zvert) + 0.05 * offset * offset * offset);
      fprintf(stream, "%16.9E%s", psi, (iz * count + ir) % 5 == 4 ? "\n" : "");
    }
  }
  fprintf(stream, "\n");
  for (int i = 0; i < count; ++i) {
    fprintf(stream, "%16.9E%s", 2.0, i % 5 == 4 ? "\n" : "");
  }
  fprintf(stream, "\n");
  fprintf(stream, "%5d%5d\n", count, 0);
  for (int i = 0; i < count; ++i) {
    double theta = 2 * M_PI * i / (count - 1);
    double lo = 0, hi = 1;
    for (int j = 0; j < 52; ++j) {
      double rminor = (lo + hi) / 2, offset = rminor * cos(theta);
      if (0.5 * rminor * rminor + 0.05 * offset * offset * offset < 0.125) {
        lo = rminor;
      } else {
        hi = rminor;
      }
    }
    double rminor = (lo + hi) / 2;
    fprintf(stream, "%16.9E%16.9E\n", 2 + rminor * cos(theta), rminor * sin(theta));
  }
}

/**
 * Evaluate the analytic Cartesian unit field using B = grad(psi) cross grad(phi) + F grad(phi).
 *
 * @param ctx Signed equilibrium parameters.
 * @param position Cartesian position [m].
 * @param cell Lower R,Z corner of a bilinear cell, or NULL for the analytic flux.
 * @param bhat Output Cartesian unit field.
 * @param flux_out Output unsigned flux, or NULL.
 * @return Magnetic-field magnitude.
 */
static double
tok_reference_bhat(
  const struct tok_field_ctx *ctx, const double position[3], const double cell[2], double bhat[3],
  double *flux_out
)
{
  double Rmajor = hypot(position[0], position[1]), Zvert = position[2];
  double offset = Rmajor - 2;
  double flux = 0.5 * (offset * offset + Zvert * Zvert) + 0.05 * offset * offset * offset;
  double dpsiR = offset + 0.15 * offset * offset, dpsiZ = Zvert;
  if (cell) {
    // Independently interpolate the four EQDSK corner values, without using modal derivatives.
    double h = 2.0 / (TOK_FIELD_N - 1), corner[2][2];
    for (int ir = 0; ir < 2; ++ir) {
      for (int iz = 0; iz < 2; ++iz) {
        double dr = cell[0] + ir * h - 2, z = cell[1] + iz * h;
        corner[ir][iz] = 0.5 * (dr * dr + z * z) + 0.05 * dr * dr * dr;
      }
    }
    double r = (Rmajor - cell[0]) / h, z = (Zvert - cell[1]) / h;
    flux = (1 - r) * ((1 - z) * corner[0][0] + z * corner[0][1]) +
           r * ((1 - z) * corner[1][0] + z * corner[1][1]);
    dpsiR = ((1 - z) * (corner[1][0] - corner[0][0]) + z * (corner[1][1] - corner[0][1])) / h;
    dpsiZ = ((1 - r) * (corner[0][1] - corner[0][0]) + r * (corner[1][1] - corner[1][0])) / h;
  }
  if (flux_out) {
    *flux_out = flux;
  }
  double psi = ctx->psi_sign * fmin(flux, 0.125);
  double fpol = ctx->tor_sign * (3 + ctx->shear * psi);
  double Br = -ctx->psi_sign * dpsiZ / Rmajor;
  double Bz = ctx->psi_sign * dpsiR / Rmajor;
  double Bphi = fpol / Rmajor, bmag = sqrt(Br * Br + Bphi * Bphi + Bz * Bz);
  bhat[0] = (Br * position[0] - Bphi * position[1]) / (Rmajor * bmag);
  bhat[1] = (Br * position[1] + Bphi * position[0]) / (Rmajor * bmag);
  bhat[2] = Bz / bmag;
  return bmag;
}

/**
 * Compare nodal unit fields and their curl with independent Cartesian finite differences.
 *
 * @param ctx Signed equilibrium parameters.
 * @param range Nodal range for interior or face geometry.
 * @param position Stored cylindrical positions and radial stencil points in (R,Z,phi) order.
 * @param bhat Stored Cartesian unit field.
 * @param curl Stored Cartesian curl of the unit field.
 * @param bmag Stored magnetic-field magnitude.
 * @param linear True to compare with the bilinear reconstruction in each EQDSK cell.
 * @param errors Output maximum errors in bhat, core curl, SOL curl, and field magnitude.
 */
static void
tok_check_field(
  const struct tok_field_ctx *ctx, const struct gkyl_range *range,
  const struct gkyl_array *position, const struct gkyl_array *bhat, const struct gkyl_array *curl,
  const struct gkyl_array *bmag, bool linear, double errors[4]
)
{
  struct gkyl_range_iter iter;
  int samples[2] = {0}, field_samples = 0;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const double *rzphi = gkyl_array_cfetch(position, loc);
    const double *actual_b = gkyl_array_cfetch(bhat, loc);
    const double *actual_curl = gkyl_array_cfetch(curl, loc);
    for (int comp = 0; comp < 3; ++comp) {
      TEST_ASSERT(gkyl_is_dfinite(rzphi[comp]));
      TEST_ASSERT(gkyl_is_dfinite(actual_b[comp]));
      TEST_ASSERT(gkyl_is_dfinite(actual_curl[comp]));
    }
    TEST_ASSERT(rzphi[0] > 0);
    double xyz[] = {rzphi[0] * cos(rzphi[2]), rzphi[0] * sin(rzphi[2]), rzphi[1]};
    double cell[2], h = 2.0 / (TOK_FIELD_N - 1);
    cell[0] = 1 + floor((rzphi[0] - 1) / h) * h;
    cell[1] = -1 + floor((rzphi[1] + 1) / h) * h;
    // Metric-derived bhat uses a radial finite-difference stencil. Its pointwise comparison
    // excludes stencils crossing a P1 gradient jump; field magnitude and curl remain checked.
    bool same_cell = true;
    if (linear) {
      for (int off = 3; off < 15; off += 3) {
        // Unused stencil points are zero in volume storage (R >= 1 m here),
        // and marked unavailable on surfaces.
        if (rzphi[off] == 0) {
          continue;
        }
        if (!gkyl_is_dfinite(rzphi[off])) {
          TEST_CHECK(!gkyl_is_dfinite(rzphi[off + 1]));
          TEST_CHECK(!gkyl_is_dfinite(rzphi[off + 2]));
          continue;
        }
        same_cell = same_cell && rzphi[off] >= cell[0] && rzphi[off] < cell[0] + h &&
                    rzphi[off + 1] >= cell[1] && rzphi[off + 1] < cell[1] + h;
      }
    }
    double expected_b[3], grad_b[3][3], flux;
    double expected_mag = tok_reference_bhat(ctx, xyz, linear ? cell : NULL, expected_b, &flux);
    const double *actual_mag = gkyl_array_cfetch(bmag, loc);
    TEST_ASSERT(gkyl_is_dfinite(actual_mag[0]));
    errors[3] = fmax(errors[3], fabs(actual_mag[0] - expected_mag));
    // The piecewise F profile has a derivative jump at the LCFS; omit that trace.
    if (fabs(flux - 0.125) < 1e-5) {
      continue;
    }
    samples[flux < 0.125 ? 0 : 1] += 1;
    field_samples += same_cell;
    const double step = 1e-5;
    for (int dir = 0; dir < 3; ++dir) {
      double plus[] = {xyz[0], xyz[1], xyz[2]}, minus[] = {xyz[0], xyz[1], xyz[2]};
      double bplus[3], bminus[3];
      plus[dir] += step;
      minus[dir] -= step;
      // Hold the reference cell fixed to differentiate its one-sided polynomial at a DG face.
      tok_reference_bhat(ctx, plus, linear ? cell : NULL, bplus, NULL);
      tok_reference_bhat(ctx, minus, linear ? cell : NULL, bminus, NULL);
      for (int comp = 0; comp < 3; ++comp) {
        grad_b[dir][comp] = (bplus[comp] - bminus[comp]) / (2 * step);
      }
    }
    double expected_curl[] = {
      grad_b[1][2] - grad_b[2][1], grad_b[2][0] - grad_b[0][2], grad_b[0][1] - grad_b[1][0]
    };
    for (int comp = 0; comp < 3; ++comp) {
      if (same_cell) {
        errors[0] = fmax(errors[0], fabs(actual_b[comp] - expected_b[comp]));
      }
      int region = flux < 0.125 ? 1 : 2;
      errors[region] = fmax(errors[region], fabs(actual_curl[comp] - expected_curl[comp]));
    }
  }
  TEST_CHECK(samples[0] > 0 && samples[1] > 0 && field_samples > 0);
}

// Independent polar-angle quadrature for the synthetic cubic flux (not a traced contour).
static double
tok_reference_q(const struct tok_field_ctx *ctx, double psi)
{
  double fpol = ctx->tor_sign * (3 + ctx->shear * ctx->psi_sign * fmin(ctx->psi_sign * psi, 0.125));
  double integral = 0;
  const int nodes = 4096;
  for (int i = 0; i < nodes; ++i) {
    double angle = 2 * M_PI * (i + 0.5) / nodes, cosine = cos(angle),
           cube = cosine * cosine * cosine;
    double radius = sqrt(2 * ctx->psi_sign * psi);
    for (int j = 0; j < 8; ++j) {
      radius -=
        (0.5 * radius * radius + 0.05 * radius * radius * radius * cube - ctx->psi_sign * psi) /
        (radius + 0.15 * radius * radius * cube);
    }
    integral += 1 / ((2 + radius * cosine) * (1 + 0.15 * radius * cube));
  }
  return ctx->psi_sign * fpol * integral / nodes;
}

// Check the signed full-surface q despite the partial simulation theta interval.
static void
tok_check_q(const struct tok_field_ctx *ctx, const struct gk_geometry *geo)
{
  struct gkyl_range_iter iter;
  double error = 0;
  gkyl_range_iter_init(&iter, &geo->local);
  while (gkyl_range_iter_next(&iter)) {
    double center[3];
    gkyl_rect_grid_cell_center(&geo->grid, iter.idx, center);
    const double *modal =
      gkyl_array_cfetch(geo->geo_int.qprofile, gkyl_range_idx(&geo->local, iter.idx));
    for (int side = -1; side <= 1; side += 2) {
      double eta[] = {side / sqrt(3.0), 0, 0};
      double psi = center[0] + eta[0] * geo->grid.dx[0] / 2;
      double expected = tok_reference_q(ctx, psi);
      double actual = geo->basis.eval_expand(eta, modal);
      // Without a limiter cut the full IWL connection covers the whole contour,
      // including outside the nominal LCFS of this analytic equilibrium.
      TEST_CHECK(gkyl_is_dfinite(actual));
      error = fmax(error, fabs(actual - expected));
    }
  }
  TEST_CHECK(error < 1e-3);
  TEST_MSG("signed q error=%.9g psi_sign=%g F_sign=%g", error, ctx->psi_sign, ctx->tor_sign);
}

// Shift a nonuniform parallel map to differentiate the actual geometry map.
static void
tok_shift_theta(double t, const double *xn, double *out, void *ctx)
{
  double *params = ctx;
  out[0] = xn[0] + params[0] + params[1] * sin(xn[0]);
}

// Compare independently shifted position maps with the supplied contour derivatives.
static void
tok_check_map(struct gk_geometry *geometry, struct gkyl_gk_geometry_inp *inp)
{
  inp->tok_grid_info.cgrid = inp->grid;
  inp->tok_grid_info.cbasis = inp->basis;

  struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&inp->efit_info, &inp->tok_grid_info);

  struct gkyl_array *deriv = gkyl_array_clone(geometry->geo_int.ddtheta_nodal);
  struct gkyl_array *plus = gkyl_array_clone(geometry->geo_int.mc2p_nodal);

  bool original_derivs = inp->position_map->use_map_derivs;
  inp->position_map->use_map_derivs = false;
  mc2nu_t original = inp->position_map->maps[2];
  void *original_ctx = inp->position_map->ctxs[2];
  double params[] = {0, 0.07};
  inp->position_map->maps[2] = tok_shift_theta;
  inp->position_map->ctxs[2] = params;

  gkyl_tok_geo_calc_interior(
    geometry, &geometry->nrange_int, geometry->dzc, tok, &inp->tok_grid_info, inp->position_map
  );

  gkyl_array_copy(deriv, geometry->geo_int.ddtheta_nodal);

  const double step = 1e-4;
  params[0] = step;
  gkyl_tok_geo_calc_interior(
    geometry, &geometry->nrange_int, geometry->dzc, tok, &inp->tok_grid_info, inp->position_map
  );
  gkyl_array_copy(plus, geometry->geo_int.mc2p_nodal);

  params[0] = -step;
  gkyl_tok_geo_calc_interior(
    geometry, &geometry->nrange_int, geometry->dzc, tok, &inp->tok_grid_info, inp->position_map
  );

  double error[3] = {0}, scale[3] = {1, 1, 1};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &geometry->nrange_int);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&geometry->nrange_int, iter.idx);

    const double *upper = gkyl_array_cfetch(plus, loc);
    const double *lower = gkyl_array_cfetch(geometry->geo_int.mc2p_nodal, loc);
    const double *expected = gkyl_array_cfetch(deriv, loc);

    double theta = gk_geometry_node_coord(
      &geometry->grid, &geometry->local, &geometry->global, &geometry->nrange_int, 2, iter.idx[2],
      geometry->basis.poly_order + 1, true
    );

    double slope = 1 + params[1] * cos(theta);
    for (int c = 0; c < 3; ++c) {
      scale[c] = fmax(scale[c], fabs(expected[c]));
      error[c] = fmax(error[c], fabs((upper[c] - lower[c]) / (2 * step) * slope - expected[c]));
    }
  }

  for (int c = 0; c < 3; ++c) {
    // Ordered traces estimate the arc derivative from adjacent trace points;
    // their finite-difference derivative therefore agrees to trace accuracy.
    // A relative 0.2% bound still resolves any orientation or chain-rule error.
    bool ordered = inp->tok_grid_info.straight_xpt_ray;
    TEST_CHECK(error[c] < (ordered ? 2e-3 * scale[c] : 4e-4));
    TEST_MSG(
      "map derivative comp=%d flux orientation=%d error=%.9g scale=%.9g", c, tok->theta_orientation,
      error[c], scale[c]
    );
  }

  inp->position_map->use_map_derivs = original_derivs;
  inp->position_map->maps[2] = original;
  inp->position_map->ctxs[2] = original_ctx;

  gkyl_array_release(plus);
  gkyl_array_release(deriv);
  gkyl_tok_geo_release(tok);
}

/**
 * Check the solver's characteristic coefficients against Cartesian field derivatives.
 * The model uses B, rather than B-star-parallel, in the phase-space denominator.
 *
 * @param ctx Analytic equilibrium with independently selected poloidal/toroidal signs.
 * @param geo Discrete geometry on the same physical equilibrium.
 */
static void
tok_check_characteristics(const struct tok_field_ctx *ctx, const struct gk_geometry *geo)
{
  const struct gk_geom_int *g = &geo->geo_int;
  struct gkyl_range_iter iter;
  double max_transport_error = 0, max_mirror_error = 0;
  int samples = 0;
  gkyl_range_iter_init(&iter, &geo->nrange_int);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&geo->nrange_int, iter.idx);
    const double *rzphi = gkyl_array_cfetch(g->mc2p_nodal, loc);
    double xyz[] = {rzphi[0] * cos(rzphi[2]), rzphi[0] * sin(rzphi[2]), rzphi[1]};
    double bhat[3], gradB[3], db[3][3], flux;
    double B = tok_reference_bhat(ctx, xyz, NULL, bhat, &flux);
    if (fabs(flux - 0.125) < 1e-5) {
      continue; // F' jumps at this synthetic LCFS.
    }

    // Differentiate the independent Cartesian equilibrium, not the stored metrics.
    const double step = 1e-5;
    for (int d = 0; d < 3; ++d) {
      double plus[3], minus[3], bp[3], bm[3];
      memcpy(plus, xyz, sizeof xyz);
      memcpy(minus, xyz, sizeof xyz);
      plus[d] += step;
      minus[d] -= step;
      double Bp = tok_reference_bhat(ctx, plus, NULL, bp, NULL);
      double Bm = tok_reference_bhat(ctx, minus, NULL, bm, NULL);
      gradB[d] = (Bp - Bm) / (2 * step);
      for (int k = 0; k < 3; ++k) {
        db[d][k] = (bp[k] - bm[k]) / (2 * step);
      }
    }
    double curl[] = {db[1][2] - db[2][1], db[2][0] - db[0][2], db[0][1] - db[1][0]};
    const double *tangent = gkyl_array_cfetch(g->dxdz_nodal, loc);
    const double *curl_over_B = gkyl_array_cfetch(g->dualcurlbhatoverB_nodal, loc);
    const double *b_over_JB = gkyl_array_cfetch(g->bioverJB_nodal, loc);
    const double *b3 = gkyl_array_cfetch(g->B3overB_nodal, loc);
    const double *jacobian = gkyl_array_cfetch(g->jacobgeo_nodal, loc);
    TEST_CHECK(jacobian[0] > 0 && b3[0] > 0);

    // For H=v_parallel^2/2+mu B, transform the solver coefficients back to Cartesian space.
    const double mu = 0.2;
    double dH[3] = {0};
    for (int d = 0; d < 3; ++d) {
      for (int k = 0; k < 3; ++k) {
        dH[d] += mu * tangent[3 * d + k] * gradB[k];
      }
    }
    for (int velocity_sign = -1; velocity_sign <= 1; velocity_sign += 2) {
      for (int charge = -1; charge <= 1; charge += 2) {
        double vpar = velocity_sign * 0.3, actual[3] = {0}, mirror = 0;
        double reference_mirror = 0;
        for (int d = 0; d < 3; ++d) {
          int j = (d + 1) % 3, k = (d + 2) % 3;
          double coefficient = (d == 2 ? vpar * b3[0] : 0) + vpar * vpar * curl_over_B[d] / charge +
                               (b_over_JB[j] * dH[k] - b_over_JB[k] * dH[j]) / charge;
          for (int component = 0; component < 3; ++component) {
            actual[component] += tangent[3 * d + component] * coefficient;
          }
          mirror -= ((d == 2 ? b3[0] : 0) + vpar * curl_over_B[d] / charge) * dH[d];
          reference_mirror -= mu * (bhat[d] + vpar * curl[d] / (charge * B)) * gradB[d];
        }
        for (int d = 0; d < 3; ++d) {
          int j = (d + 1) % 3, k = (d + 2) % 3;
          double reference = vpar * bhat[d] + vpar * vpar * curl[d] / (charge * B) +
                             mu * (bhat[j] * gradB[k] - bhat[k] * gradB[j]) / (charge * B);
          max_transport_error = fmax(max_transport_error, fabs(actual[d] - reference));
        }
        max_mirror_error = fmax(max_mirror_error, fabs(mirror - reference_mirror));
      }
    }
    ++samples;
  }
  TEST_CHECK(samples > 0);
  TEST_CHECK(max_transport_error < 4e-3 && max_mirror_error < 4e-3);
  TEST_MSG(
    "psi sign %.0f, toroidal sign %.0f, transport %.9g, mirror %.9g", ctx->psi_sign, ctx->tor_sign,
    max_transport_error, max_mirror_error
  );
}

/**
 * Check both field signs and flux orientations at interior and face nodes, in core and SOL.
 *
 * @param cubic Whether to use the cubic EQDSK reconstruction.
 * @param rz_order Order of the noncubic equilibrium representation.
 */
static void
tok_check_curl(bool cubic, int rz_order)
{
  for (int psi_sign = 1; psi_sign >= -1; psi_sign -= 2) {
    for (int tor_sign = -1; tor_sign <= 1; tor_sign += 2) {
      for (int varying = 0; varying < 2; ++varying) {
        struct tok_field_ctx ctx = {psi_sign, tor_sign, varying ? 0.4 : 0};

        char filename[] = "/tmp/gkyl_tok_curl_XXXXXX";
        int descriptor = mkstemp(filename);
        TEST_ASSERT(descriptor >= 0);

        FILE *stream = fdopen(descriptor, "w");
        TEST_ASSERT(stream != NULL);

        tok_write_equilibrium(stream, &ctx);
        TEST_ASSERT(fclose(stream) == 0);

        struct gkyl_gk_geometry_inp inp = {
          .geometry_id = GKYL_GEOMETRY_TOKAMAK,
          .efit_info = {.rz_poly_order = rz_order, .flux_poly_order = 1},
          .tok_grid_info =
            {
              .ftype = GKYL_GEOMETRY_TOKAMAK_IWL,
              .rleft = 1,
              .rright = 3,
              .rmin = 1,
              .rmax = 3,
              .rclose = 2.5,
              .zmin = -1,
              .zmax = 1,
              .use_cubics = cubic,
              // Exercise both cubic solvers for each flux and toroidal-field orientation.
              .use_hyperbolic_numbers = !varying,
            },
          .position_map = gkyl_position_map_null_new(),
        };
        snprintf(inp.efit_info.filepath, sizeof inp.efit_info.filepath, "%s", filename);

        double lower[] = {psi_sign > 0 ? 0.08 : -0.17, -0.2, -2.8};
        double upper[] = {psi_sign > 0 ? 0.17 : -0.08, 0.2, 2.8};
        gkyl_rect_grid_init(&inp.grid, 3, lower, upper, (int[]){2, 1, 2});
        gkyl_cart_modal_serendip(&inp.basis, 3, 1);
        gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);

        inp.global = inp.geo_local = inp.geo_global = inp.local;
        inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
        inp.geo_grid = inp.grid;
        inp.geo_basis = inp.basis;
        struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);
        if (rz_order == 2) {
          tok_check_q(&ctx, geo);
          tok_check_characteristics(&ctx, geo);
        }
        double errors[4] = {0};
        tok_check_field(
          &ctx, &geo->nrange_int, geo->geo_int.mc2p_nodal_fd, geo->geo_int.bcart_nodal,
          geo->geo_int.curlbhat_nodal, geo->geo_int.bmag_nodal, rz_order == 1, errors
        );

        for (int dir = 0; dir < 3; ++dir) {
          tok_check_field(
            &ctx, &geo->nrange_surf[dir], geo->geo_surf[dir].mc2p_nodal_fd,
            geo->geo_surf[dir].bcart_nodal, geo->geo_surf[dir].curlbhat_nodal,
            geo->geo_surf[dir].bmag_nodal, rz_order == 1, errors
          );
        }
        for (int quantity = 0; quantity < 4; ++quantity) {
          // Linear flux is checked against its cell polynomial; higher orders approximate the
          // analytic flux and retain interpolation error in its second derivatives.
          double tol = rz_order == 1 ? 1e-6 : (quantity == 0 || quantity == 3 ? 5e-5 : 4e-3);
          TEST_CHECK(errors[quantity] < tol);
          TEST_MSG(
            "cubic=%d psi_sign=%d tor_sign=%d varying_F=%d quantity=%d error=%.9g", cubic, psi_sign,
            tor_sign, varying, quantity, errors[quantity]
          );
        }
        if (!varying && rz_order == 2) {
          tok_check_map(geo, &inp);
        }

        gkyl_gk_geometry_release(geo);
        gkyl_position_map_release(inp.position_map);
        TEST_CHECK(unlink(filename) == 0);
      }
    }
  }
}

// Exercise the field and curl paths with four coefficients per equilibrium cell.
static void
test_tok_curl_linear_ho(void)
{
  tok_check_curl(false, 1);
}

// A bilinear polynomial keeps its mixed derivative and ignores neighboring cells' modes.
static void
test_tok_linear_flux_derivs_ho(void)
{
  const double dx[] = {0.4, 0.7}, center[] = {2.0, -0.3};
  struct gkyl_array *flux = gkyl_array_new(GKYL_DOUBLE, 4, 3);
  const double samples[][2] = {{0, 0}, {-0.7, 0.4}, {1, -1}};

  for (int poison = 0; poison < 2; ++poison) {
    gkyl_array_clear(flux, poison ? -1e6 : 1e6);
    double *coeff = gkyl_array_fetch(flux, 0);
    // psi(R,Z) = 1 + 2R - 3Z + 4RZ, expanded in the orthonormal tensor basis.
    coeff[0] = 2 * (1 + 2 * center[0] - 3 * center[1] + 4 * center[0] * center[1]);
    coeff[1] = dx[0] / sqrt(3) * (2 + 4 * center[1]);
    coeff[2] = dx[1] / sqrt(3) * (-3 + 4 * center[0]);
    coeff[3] = 4 * dx[0] * dx[1] / 6;

    for (int sample = 0; sample < 3; ++sample) {
      double grad[2], hess[3], first_only[2];
      const double *eta = samples[sample];
      tok_eval_dg_flux_derivs(1, coeff, eta, dx, grad, hess);
      tok_eval_dg_flux_derivs(1, coeff, eta, dx, first_only, NULL);
      double radius = center[0] + 0.5 * dx[0] * eta[0];
      double height = center[1] + 0.5 * dx[1] * eta[1];
      TEST_CHECK(fabs(grad[0] - (2 + 4 * height)) < 1e-13);
      TEST_CHECK(fabs(grad[1] - (-3 + 4 * radius)) < 1e-13);
      TEST_CHECK(hess[0] == 0 && hess[1] == 0);
      TEST_CHECK(fabs(hess[2] - 4) < 1e-13);
      TEST_CHECK(first_only[0] == grad[0] && first_only[1] == grad[1]);

      // The root finder must return a nonzero tangent along the same bilinear contour.
      if (sample < 2) {
        double psi = 1 + 2 * radius - 3 * height + 4 * radius * height;
        double xc[] = {center[0], center[1]}, widths[] = {dx[0], dx[1]};
        struct RdRdZ_sol root = calc_RdR_p1(coeff, psi, height, xc, widths);
        TEST_ASSERT(root.nsol == 1);
        TEST_CHECK(fabs(root.R[0] - radius) < 1e-13);
        TEST_CHECK(root.dZ[0] > 0);
        TEST_CHECK(fabs(root.dRdZ[0] + grad[1] / grad[0]) < 1e-12);
        TEST_CHECK(fabs(root.dR[0] / root.dZ[0] - root.dRdZ[0]) < 1e-12);
      }
    }
  }
  gkyl_array_release(flux);
}

/**
 * Check the quadratic EQDSK field and curl reconstruction.
 *
 */
static void
test_tok_curl_quadratic(void)
{
  tok_check_curl(false, 2);
}

/**
 * Check the cubic EQDSK field and curl reconstruction.
 *
 */
static void
test_tok_curl_cubic(void)
{
  tok_check_curl(true, 2);
}

/**
 * Check that the quadratic limit of the cubic root solver returns signed contour tangents.
 *
 */
static void
test_tok_cubic_quadratic_limit(void)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_tensor(&basis, 2, 3);
  double nodes[] = {-sqrt(3.0 / 5), 0, sqrt(3.0 / 5)}, weights[] = {5.0 / 9, 8.0 / 9, 5.0 / 9};
  for (int sign = -1; sign <= 1; sign += 2) {
    double modal[16] = {0};
    // Three-point Gauss quadrature exactly projects this quadratic onto a p3 basis.
    for (int ir = 0; ir < 3; ++ir) {
      for (int iz = 0; iz < 3; ++iz) {
        double point[] = {nodes[ir], nodes[iz]}, values[16];
        basis.eval(point, values);
        double flux = sign * 0.5 * ((point[0] - 0.1) * (point[0] - 0.1) + point[1] * point[1]);
        for (int mode = 0; mode < 16; ++mode) {
          modal[mode] += weights[ir] * weights[iz] * flux * values[mode];
        }
      }
    }
    double center[] = {2, 0}, spacing[] = {2, 2}, Zvert = 0.2;
    struct RdRdZ_sol algorithms[] = {
      calc_RdR_p3_hyperbolic(modal, sign * 0.125, Zvert, center, spacing),
      calc_RdR_p3(modal, sign * 0.125, Zvert, center, spacing)
    };
    for (int method = 0; method < 2; ++method) {
      struct RdRdZ_sol roots = algorithms[method];
      TEST_ASSERT(roots.nsol == 2);
      for (int i = 0; i < roots.nsol; ++i) {
        double offset = roots.R[i] - 2.1;
        TEST_CHECK(fabs(offset * offset + Zvert * Zvert - 0.25) < 1e-12);
        TEST_CHECK(fabs(roots.dR[i] + 2 * sign * Zvert) < 1e-12);
        TEST_CHECK(fabs(roots.dZ[i] - 2 * sign * offset) < 1e-12);
      }
    }
  }
}

// Exercise the ordered X-point construction with increasing and decreasing flux.
// Finite differences of the actual map must agree with its supplied derivatives.
static void
test_tok_ordered_cocos_ho(void)
{
  // ASDEX has outward-increasing psi; TCV exercises the opposite flux orientation.
  const char *files[] = {
    "gyrokinetic/data/eqdsk/asdex.geqdsk", "gyrokinetic/data/eqdsk/tcv_65402_t1.eqdsk"
  };

  for (int equilibrium = 0; equilibrium < 2; ++equilibrium) {
    struct gkyl_gk_geometry_inp inp = {
      .geometry_id = GKYL_GEOMETRY_TOKAMAK,
      .efit_info = {.rz_poly_order = 2, .flux_poly_order = 1},
      .tok_grid_info =
        {.ftype = GKYL_GEOMETRY_TOKAMAK_CORE, .use_cubics = true, .straight_xpt_ray = true},
      .position_map = gkyl_position_map_null_new(),
    };
    snprintf(inp.efit_info.filepath, sizeof inp.efit_info.filepath, "%s", files[equilibrium]);

    struct gkyl_efit *efit = gkyl_efit_new(&inp.efit_info);

    inp.tok_grid_info.rmin = inp.tok_grid_info.rleft = efit->rmin;
    inp.tok_grid_info.rmax = inp.tok_grid_info.rright = efit->rmax;
    inp.tok_grid_info.rclose = efit->rmaxis;
    inp.tok_grid_info.zmin = efit->zmin;
    inp.tok_grid_info.zmax = efit->zmax;

    // Select rho_pol in [0.9, 0.97], inside the cubic representation's separatrix.
    double span = efit->psisep_cubic - efit->simag;
    double psi0 = efit->simag + 0.9 * 0.9 * span;
    double psi1 = efit->simag + 0.97 * 0.97 * span;

    TEST_CHECK((equilibrium == 0 ? 1 : -1) * span > 0);
    gkyl_efit_release(efit);

    struct gkyl_tok_geo *tok = gkyl_tok_geo_new(&inp.efit_info, &inp.tok_grid_info);
    double theta_lo, theta_up;
    // Resolve the oriented theta bounds and cache the separatrix arc fraction.
    gkyl_tok_geo_set_extent(&inp.tok_grid_info, tok, &theta_lo, &theta_up);

    TEST_CHECK(theta_up > theta_lo);
    TEST_CHECK(inp.tok_grid_info.arc_frac_valid);

    // Grid bounds must increase numerically even when psi decreases outward.
    double lower[] = {fmin(psi0, psi1), -0.1, theta_lo};
    double upper[] = {fmax(psi0, psi1), 0.1, theta_up};
    gkyl_rect_grid_init(&inp.grid, 3, lower, upper, (int[]){2, 1, 4});
    gkyl_cart_modal_serendip(&inp.basis, 3, 1);
    gkyl_create_grid_ranges(&inp.grid, (int[]){1, 1, 1}, &inp.local_ext, &inp.local);

    inp.global = inp.geo_local = inp.geo_global = inp.local;
    inp.global_ext = inp.geo_local_ext = inp.geo_global_ext = inp.local_ext;
    inp.geo_grid = inp.grid;
    inp.geo_basis = inp.basis;

    struct gk_geometry *geo = gkyl_gk_geometry_tok_new(&inp);

    // Check the theta tangent against finite differences with a nonuniform theta map.
    tok_check_map(geo, &inp);

    gkyl_gk_geometry_release(geo);
    gkyl_tok_geo_release(tok);
    gkyl_position_map_release(inp.position_map);
  }
}

// Repeated q requests reuse a completed contour; a changed flux must match a fresh integral.
static void
test_tok_qprofile_cache_ho(void)
{
  struct gkyl_efit_inp einp = {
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
  struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&einp, &inp);
  geo->rleft = inp.rleft;
  geo->rright = inp.rright;
  geo->rmin = inp.rmin;
  geo->rmax = inp.rmax;
  int nz = geo->rzgrid.cells[1];
  double *memo = gkyl_malloc(3 * nz * sizeof(double));
  struct arc_length_ctx ctx = {.geo = geo, .ftype = inp.ftype, .zmaxis = geo->zmaxis};
  struct plate_ctx plate = {.geo = geo};

  // Both fluxes are regular closed surfaces, away from the singular separatrix.
  for (int row = 0; row < 2; ++row) {
    tok_find_endpoints(
      &inp, geo, &ctx, &plate, 0.04 + 0.01 * row, 0, memo, memo + nz, memo + 2 * nz
    );
    double value = tok_qprofile_func(&ctx);
    TEST_CHECK(gkyl_is_dfinite(value) && ctx.closed_q.valid);
    TEST_CHECK(tok_qprofile_func(&ctx) == value);
    struct arc_length_ctx fresh = ctx;
    fresh.closed_q.valid = false;
    TEST_CHECK(tok_qprofile_func(&fresh) == value);
  }

  // A new branch reference is a different request even if it selects the same root.
  ctx.rright += 0.01;
  double changed = tok_qprofile_func(&ctx);
  struct arc_length_ctx fresh = ctx;
  fresh.closed_q.valid = false;
  TEST_CHECK(gkyl_is_dfinite(changed) && tok_qprofile_func(&fresh) == changed);
  TEST_CHECK(ctx.closed_q.rright == ctx.rright);

  // Exact saddles retain their unavailable q diagnostic even after a valid cached row.
  ctx.psi = geo->psisep;
  TEST_CHECK(!gkyl_is_dfinite(tok_qprofile_func(&ctx)));
  gkyl_free(memo);
  gkyl_tok_geo_release(geo);
}

// Compare core q with EQDSK and check finite, identical full-connection SOL
// profiles for the unsplit contour and each of its three block types.
static void
test_tok_qprofile_branches(void)
{
  struct gkyl_efit_inp einp = {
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
    .zmin_left = -1.2,
    .zmin_right = -1.0,
  };
  struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&einp, &inp);

  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, 1);

  double lower[] = {0.01}, upper[] = {0.08};
  int cells[] = {4};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);

  struct gkyl_array *profile = gkyl_array_new(GKYL_DOUBLE, 2, cells[0]);
  struct gkyl_array *split = gkyl_array_new(GKYL_DOUBLE, 2, cells[0]);

  gkyl_tok_geo_calc_qprofile(geo, &inp, &grid, &basis, profile);

  double max_error = 0;
  for (int cell = 0; cell < cells[0]; ++cell) {
    for (int side = -1; side <= 1; side += 2) {
      double eta = side / sqrt(3.0);
      double psi = grid.lower[0] + (cell + 0.5 * (1 + eta)) * grid.dx[0];
      int idx = geo->frange.lower[0] + (int)((psi - geo->fgrid.lower[0]) / geo->fgrid.dx[0]);

      double center;
      gkyl_rect_grid_cell_center(&geo->fgrid, &idx, &center);

      double efeta = 2 * (psi - center) / geo->fgrid.dx[0];
      double expected = geo->fbasis.eval_expand(
        &efeta, gkyl_array_cfetch(geo->qdg, gkyl_range_idx(&geo->frange, &idx))
      );

      double actual = basis.eval_expand(&eta, gkyl_array_cfetch(profile, cell));
      TEST_CHECK(gkyl_is_dfinite(actual));
      max_error = fmax(max_error, fabs(actual / expected - 1));
    }
  }
  TEST_CHECK(max_error < 0.02);
  TEST_MSG("core q relative error against EQDSK = %.9g", max_error);

  // A cell face lies at the separatrix, while the Gauss nodes remain in the SOL.
  lower[0] = geo->psisep;
  upper[0] = lower[0] + 0.01;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);

  inp.ftype = GKYL_GEOMETRY_TOKAMAK_LSN_SOL;
  gkyl_tok_geo_calc_qprofile(geo, &inp, &grid, &basis, profile);

  enum gkyl_tok_geo_type types[] = {
    GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO, GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID,
    GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP
  };
  for (int part = 0; part < 3; ++part) {
    inp.ftype = types[part];
    gkyl_tok_geo_calc_qprofile(geo, &inp, &grid, &basis, split);
    for (int cell = 0; cell < cells[0]; ++cell) {
      const double *full = gkyl_array_cfetch(profile, cell);
      const double *piece = gkyl_array_cfetch(split, cell);
      for (int mode = 0; mode < 2; ++mode) {
        TEST_CHECK(gkyl_is_dfinite(piece[mode]));
        TEST_CHECK(fabs(piece[mode] - full[mode]) < 1e-12);
      }
    }
  }

  gkyl_array_release(split);
  gkyl_array_release(profile);
  gkyl_tok_geo_release(geo);
}

// Evaluate each reconstruction at both reflected nulls and compare with the contour target.
static void
test_tok_separatrix_flux_ho(void)
{
  const char *files[] = {
    "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk", "gyrokinetic/data/eqdsk/step.geqdsk"
  };
  for (int f = 0; f < 2; ++f) {
    struct gkyl_efit_inp einp = {.rz_poly_order = 2, .flux_poly_order = 1, .reflect = true};
    snprintf(einp.filepath, sizeof einp.filepath, "%s", files[f]);
    for (int cubic = 0; cubic <= 1; ++cubic) {
      struct gkyl_tok_geo_grid_inp inp = {.use_cubics = cubic};
      struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&einp, &inp);
      const struct gkyl_efit *efit = geo->efit;
      TEST_ASSERT((cubic ? efit->num_xpts_cubic : efit->num_xpts) == 2);
      const struct gkyl_rect_grid *grid = cubic ? &geo->rzgrid_cubic : &geo->rzgrid;
      const struct gkyl_range *range = cubic ? &geo->rzlocal_cubic : &geo->rzlocal;
      const struct gkyl_basis *basis = cubic ? &geo->rzbasis_cubic : &geo->rzbasis;
      const struct gkyl_array *flux = cubic ? geo->psiRZ_cubic : geo->psiRZ;
      for (int n = 0; n < 2; ++n) {
        double rz[] = {
          cubic ? efit->Rxpt_cubic[n] : efit->Rxpt[n], cubic ? efit->Zxpt_cubic[n] : efit->Zxpt[n]
        };
        int idx[2];
        gkyl_rect_grid_find_cell(grid, rz, (bool[]){false, false}, (int[]){-1, -1}, idx);
        double center[2], eta[2];
        gkyl_rect_grid_cell_center(grid, idx, center);
        for (int d = 0; d < 2; ++d) {
          eta[d] = 2 * (rz[d] - center[d]) / grid->dx[d];
        }
        double psi = basis->eval_expand(eta, gkyl_array_cfetch(flux, gkyl_range_idx(range, idx)));
        TEST_CHECK(fabs(psi - geo->psisep) < 1e-12);
        TEST_MSG("%s cubic=%d null=%d flux residual=%.12g", files[f], cubic, n, psi - geo->psisep);
      }
      gkyl_tok_geo_release(geo);
    }
  }
}

// Unequal strike heights distinguish the two leg lengths in the inboard SOL.
static void
test_tok_inboard_sol_extent_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .reflect = true,
  };
  const enum gkyl_tok_geo_type blocks[] = {
    GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP, GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID,
    GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO
  };

  for (int cocos = 1; cocos <= 3; cocos += 2) {
    eq.eqdsk_cocos_index = cocos;
    for (int cubic = 0; cubic <= 1; ++cubic) {
      struct gkyl_tok_geo_grid_inp inp = {
        .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN,
        .use_cubics = cubic,
        .rmin = 0.1,
        .rmax = 2.0,
        .rleft = 0.2,
        .zmin = -1.35,
        .zmax = 1.4,
      };
      struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&eq, &inp);
      double lo, hi;
      gkyl_tok_geo_set_extent(&inp, geo, &lo, &hi);

      // Measure the separatrix from each plate to the X-point on its own side.
      TEST_ASSERT((cubic ? geo->efit->num_xpts_cubic : geo->efit->num_xpts) == 2);
      const double *zxpt = cubic ? geo->efit->Zxpt_cubic : geo->efit->Zxpt;
      double total =
        gkyl_tok_geo_integrate_psi_contour(geo, geo->psisep, inp.zmin, inp.zmax, inp.rleft);
      double upper =
        gkyl_tok_geo_integrate_psi_contour(geo, geo->psisep, zxpt[1], inp.zmax, inp.rleft);
      double lower =
        gkyl_tok_geo_integrate_psi_contour(geo, geo->psisep, inp.zmin, zxpt[0], inp.rleft);
      TEST_ASSERT(total > 0.0 && fabs(upper - lower) > 1e-3 * total);
      const double cuts[] = {0.0, upper / total, 1.0 - lower / total, 1.0};

      // The reference traversal starts at the upper plate in both flux orientations.
      for (int i = 0; i < 3; ++i) {
        inp.ftype = blocks[i];
        gkyl_tok_geo_set_extent(&inp, geo, &lo, &hi);
        TEST_CHECK(
          inp.arc_frac_valid && fabs(inp.arc_frac_lo - cuts[i]) < 1e-12 &&
          fabs(inp.arc_frac_hi - cuts[i + 1]) < 1e-12
        );
        TEST_MSG(
          "COCOS=%d cubic=%d block=%d interval=[%.12g, %.12g], expected [%.12g, %.12g]", cocos,
          cubic, i, inp.arc_frac_lo, inp.arc_frac_hi, cuts[i], cuts[i + 1]
        );
        double theta_start = geo->theta_orientation > 0 ? lo : -hi;
        double theta_end = geo->theta_orientation > 0 ? hi : -lo;
        TEST_CHECK(fabs(theta_start - (2.0 * cuts[i] - 1.0) * M_PI) < 1e-12);
        TEST_CHECK(fabs(theta_end - (2.0 * cuts[i + 1] - 1.0) * M_PI) < 1e-12);
      }

      // The half-domain middle block runs from the midplane to the same lower cut.
      inp.half_domain = true;
      inp.ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID;
      gkyl_tok_geo_set_extent(&inp, geo, &lo, &hi);
      TEST_CHECK(
        inp.arc_frac_valid && fabs(inp.arc_frac_lo - 0.5) < 1e-12 &&
        fabs(inp.arc_frac_hi - cuts[2]) < 1e-12
      );
      gkyl_tok_geo_release(geo);
    }
  }
}

// Full SOL traces use their supplied endpoints. Split SOL blocks require X-points.
static void
test_tok_extent_missing_xpts_ho(void)
{
  const double R[] = {1.5, 1.55, 1.55, 1.5}, Z[] = {-0.1, -0.1, -0.05, -0.05};
  struct gkyl_efit_inp einp = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .reflect = true,
    .xpt_bound_n = 4,
    .xpt_bound_R = R,
    .xpt_bound_Z = Z,
  };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    struct gkyl_tok_geo_grid_inp inp = {
      .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT,
      .use_cubics = cubic,
      .rmin = 0.1,
      .rmax = 2.0,
      .rright = 1.5,
      .zmin = -1.4,
      .zmax = 1.4,
    };
    struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&einp, &inp);
    TEST_ASSERT(geo->efit->num_xpts == 0 && geo->efit->num_xpts_cubic == 0);
    double lo, hi;
    gkyl_tok_geo_set_extent(&inp, geo, &lo, &hi);
    TEST_CHECK(fabs(lo + M_PI) < 1e-12 && fabs(hi - M_PI) < 1e-12);

    inp.ftype = GKYL_GEOMETRY_TOKAMAK_IWL;
    lo = hi = 0.0;
    gkyl_tok_geo_set_extent(&inp, geo, &lo, &hi);
    TEST_CHECK(fabs(lo + M_PI) < 1e-12 && fabs(hi - M_PI) < 1e-12);

    inp.ftype = GKYL_GEOMETRY_TOKAMAK_LSN_SOL;
    lo = hi = 0.0;
    gkyl_tok_geo_set_extent(&inp, geo, &lo, &hi);
    TEST_CHECK(fabs(lo + M_PI) < 1e-12 && fabs(hi - M_PI) < 1e-12);

    const enum gkyl_tok_geo_type split[] = {
      GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID, GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID
    };
    for (size_t i = 0; i < sizeof(split) / sizeof(split[0]); ++i) {
      inp.ftype = split[i];
      fflush(NULL);
      pid_t child = fork();
      TEST_ASSERT(child >= 0);
      if (child == 0) {
        gkyl_tok_geo_set_extent(&inp, geo, &lo, &hi);
        _exit(EXIT_SUCCESS);
      }
      int status;
      TEST_ASSERT(waitpid(child, &status, 0) == child);
      TEST_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE);
    }
    gkyl_tok_geo_release(geo);
  }
}

// Compare filtered and exhaustive scans on a two-branch equilibrium, including a Z extrapolation.
static void
test_tok_flux_cell_bounds_ho(void)
{
  struct tok_field_ctx ctx = {.psi_sign = 1, .tor_sign = 1};
  char path[] = "/tmp/gkyl_tok_bounds_XXXXXX";
  int fd = mkstemp(path);
  TEST_ASSERT(fd >= 0);
  FILE *stream = fdopen(fd, "w");
  TEST_ASSERT(stream != NULL);
  tok_write_equilibrium(stream, &ctx);
  TEST_ASSERT(fclose(stream) == 0);

  for (int order = 1; order <= 3; ++order) {
    for (int sign = 1; sign >= -1; sign -= 2) {
      struct gkyl_efit_inp inp = {
        .rz_poly_order = order == 3 ? 2 : order,
        .flux_poly_order = 1,
        .eqdsk_cocos_index = sign > 0 ? 3 : 1,
      };
      snprintf(inp.filepath, sizeof inp.filepath, "%s", path);
      struct gkyl_tok_geo *geo =
        gkyl_tok_geo_new(&inp, &(struct gkyl_tok_geo_grid_inp){.use_cubics = order == 3});
      geo->rmin = 1;
      geo->rmax = 3;
      TEST_ASSERT(
        order == 3 ? geo->psi_cell_bounds_cubic && geo->psi_num_blocks_cubic > 1 :
                     geo->psi_cell_bounds && geo->psi_num_blocks > 1
      );

      // Use the same equilibrium with cell bounds disabled as the reference scan.
      struct gkyl_tok_geo exhaustive = *geo;
      exhaustive.psi_cell_bounds = NULL;
      exhaustive.psi_cell_bounds_cubic = NULL;

      const double heights[] = {-0.21, 0, 0.21, 1.35};
      for (int h = 0; h < 4; ++h) {
        double z = heights[h];
        for (int level = 0; level <= 2; ++level) {
          // The last level has no crossing, while the other two cross both branches.
          double psi = sign * (0.5 * z * z + (level == 2 ? -0.05 : 0.08 + level * 0.04));
          double actual[4][4], reference[4][4];
          int count =
            gkyl_tok_geo_R_psiZ(geo, psi, z, 4, actual[0], actual[1], actual[2], actual[3]);
          int ref = gkyl_tok_geo_R_psiZ(
            &exhaustive, psi, z, 4, reference[0], reference[1], reference[2], reference[3]
          );
          TEST_CHECK(count == ref);
          if (h < 3 || order == 2) {
            TEST_CHECK(ref == (level == 2 ? 0 : 2));
          }
          for (int i = 0; i < count && i < ref; ++i) {
            for (int j = 0; j < 4; ++j) {
              TEST_CHECK(actual[j][i] == reference[j][i]);
            }
          }
        }
      }

      // At fixed R the analytic surface intersects the column at both signs of height.
      if (order == 3) {
        TEST_ASSERT(geo->cubic_transpose_ok);
        const double radius = 2.125, offset = radius - 2, height = 0.35;
        double psi =
          sign * (0.5 * (offset * offset + height * height) + 0.05 * offset * offset * offset);
        double direct[2], scan[2];
        TEST_ASSERT(tok_geo_Z_psiR_cubic(geo, psi, radius, 2, direct) == 2);
        TEST_CHECK(fabs(direct[0] + height) < 1e-8 && fabs(direct[1] - height) < 1e-8);
        TEST_ASSERT(tok_geo_Z_psiR_cubic(&exhaustive, psi, radius, 2, scan) == 2);
        TEST_CHECK(scan[0] == direct[0] && scan[1] == direct[1]);

        exhaustive.cubic_transpose_ok = false;
        TEST_ASSERT(tok_geo_Z_psiR_cubic(&exhaustive, psi, radius, 2, scan) == 2);
        TEST_CHECK(fabs(scan[0] - direct[0]) < 1e-12 && fabs(scan[1] - direct[1]) < 1e-12);

        // A one-root buffer must leave the second slot untouched.
        direct[1] = 99;
        TEST_CHECK(tok_geo_Z_psiR_cubic(geo, psi, radius, 1, direct) == 1 && direct[1] == 99);
      }
      gkyl_tok_geo_release(geo);
    }
  }
  TEST_CHECK(unlink(path) == 0);
}

// Check real crossings of a single cell and ownership of the shared face.
static void
test_tok_cubic_cell_crossings_ho(void)
{
  const struct {
    double coeff[4];
    int count;
    double roots[3];
  } cases[] = {
    {{1, 0, 1, 0}, 0}, // No real crossing.
    {{0, 0, 1, 0}, 0}, // Interior tangency.
    {{1, 2, 1, 0}, 0}, // Tangency at lower face.
    {{1, 3, 3, 1}, 1, {-1}}, // A triple root crosses at the lower face.
    {{-1, 1, 0, 0}, 0},
    {{1, 1, 0, 0}, 1, {-1}}, // Shared face.
    {{-0.25, 0, 1, 1e-18}, 2, {-0.5, 0.5}}, // Nearly quadratic.
    {{0, -0.25, 0, 1}, 3, {-0.5, 0, 0.5}},
    {{0, 0, -0.5, 1}, 1, {0.5}} // Double root and one crossing.
  };

  for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i) {
    double roots[3];
    int n = tok_cubic_cell_roots(cases[i].coeff, 0, roots);
    TEST_ASSERT(n == cases[i].count);
    for (int k = 0; k < n; ++k) {
      TEST_CHECK(fabs(roots[k] - cases[i].roots[k]) < 1e-13);
    }
  }

  // psi-psi0 = sign * (x^3-x/4+y). A constant offset must leave both the
  // crossings and the COCOS tangent (-psi_y, psi_x) intact.
  double center[] = {0, 0}, spacing[] = {2, 2};
  for (int sign = -1; sign <= 1; sign += 2) {
    for (int shift = 0; shift < 2; ++shift) {
      double level = shift ? 0x1p42 : 0;
      double modal[16] = {2 * level};
      modal[8] = sign * 4 / (5 * sqrt(7.0));
      modal[1] = sign * (0.6 - 0.25) * 2 / sqrt(3.0);
      modal[2] = sign * 2 / sqrt(3.0);

      struct RdRdZ_sol roots = calc_RdR_p3(modal, level, 0, center, spacing);
      TEST_ASSERT(roots.nsol == 3);
      for (int k = 0; k < 3; ++k) {
        double x = 0.5 * (k - 1), grad = 3 * x * x - 0.25;
        TEST_CHECK(fabs(roots.R[k] - x) < 1e-13);
        TEST_CHECK(fabs(roots.dRdZ[k] + 1 / grad) < 1e-12);
        TEST_CHECK(fabs(roots.dR[k] + 2 * sign) < 1e-13);
        TEST_CHECK(fabs(roots.dZ[k] - 2 * sign * grad) < 1e-13);
      }
    }
  }
}

// Parameters for the analytic flux contour used to test poloidal arc length.
struct tok_arc_test_ctx {
  int sign; // Sign of dpsi/dZ (+1 or -1), which sets the field-line traversal direction.
  double scale; // Positive multiplier of the analytic flux.
  double offset; // Flux assigned to the contour.
  bool multicell; // True for four joined parabolic arcs, false for a single-cell cubic.
};

// Each test contour meets its straight chord at both ends and at its midpoint.
static void
tok_test_inflected_flux(double time, const double *rz, double *flux, void *ctx)
{
  const struct tok_arc_test_ctx *inp = ctx;
  double x = rz[0] - 2, height = x * (x * x - 0.25);
  if (inp->multicell) {
    // Four parabolic arcs meet with continuous slopes at the quarter points.
    double u = 4 * (rz[0] - 1.5);
    int cell = (int)floor(u);
    double t = u - cell;
    height = (cell % 2 ? -0.125 : 0.125) * t * (1 - t);
  }
  flux[0] = inp->offset + inp->scale * inp->sign * (rz[1] - height);
}

static void
test_tok_inflected_arc_ho(void)
{
  struct tok_arc_test_ctx ctx;
  struct gkyl_basis_ops_evalf eval = {.eval_cubic = tok_test_inflected_flux, .ctx = &ctx};
  struct gkyl_efit efit = {.evf = &eval};
  struct gkyl_tok_geo geo = {.use_cubics = true, .efit = &efit};
  gkyl_cart_modal_tensor(&geo.rzbasis_cubic, 2, 3);

  // Integrate sqrt(1+(dZ/dR)^2) independently for the single cubic.
  double cubic_arc = 0;
  enum { intervals = 1024 };
  for (int i = 0; i <= intervals; ++i) {
    double x = i / (double)intervals - 0.5;
    int weight = i == 0 || i == intervals ? 1 : (i % 2 ? 4 : 2);
    cubic_arc += weight * hypot(1, 3 * x * x - 0.25);
  }
  cubic_arc /= 3 * intervals;
  // On each parabolic arc dZ/dR ranges linearly between -1/2 and 1/2.
  double parabola_arc = 0.5 * hypot(1, 0.5) + asinh(0.5);

  struct tok_flux_trace row = {.n = 2};
  for (int multi = 0; multi <= 1; ++multi) {
    ctx.multicell = multi;
    gkyl_rect_grid_init(
      &geo.rzgrid_cubic, 2, (double[]){1, -1}, (double[]){3, 1}, (int[]){multi ? 8 : 1, 1}
    );
    gkyl_range_init(&geo.rzlocal_cubic, 2, (int[]){1, 1}, geo.rzgrid_cubic.cells);
    geo.psi_cell_bounds_cubic = gkyl_array_new(GKYL_DOUBLE, 2, geo.rzlocal_cubic.volume);
    for (ctx.sign = -1; ctx.sign <= 1; ctx.sign += 2) {
      // Order the endpoints along B_R = -psi_Z/R.
      row.r[0] = 2 + ctx.sign * 0.5;
      row.r[1] = 2 - ctx.sign * 0.5;

      // These flux normalizations and additive offsets describe the same physical curve.
      const double scales[] = {1., 1e-12, 1e-14, 1e8};
      for (int norm = 0; norm < 4; ++norm) {
        ctx.scale = scales[norm];
        ctx.offset = norm == 3 ? 1024 * ctx.scale : 0;
        TEST_CASE_(
          "multicell %d, sign %d, scale %g, offset %g", multi, ctx.sign, ctx.scale, ctx.offset
        );
        // On this grid |Z-height(R)| is less than two for either analytic curve.
        for (long i = 0; i < geo.rzlocal_cubic.volume; ++i) {
          double *bounds = gkyl_array_fetch(geo.psi_cell_bounds_cubic, i);
          bounds[0] = ctx.offset - 2 * ctx.scale;
          bounds[1] = ctx.offset + 2 * ctx.scale;
        }
        tok_measure_trace(&geo, ctx.offset, &row);
        double expected = multi ? parabola_arc : cubic_arc;
        TEST_CHECK(fabs(row.s[1] - expected) < 1e-10);
        TEST_MSG("measured %.15g m, expected %.15g m", row.s[1], expected);

        // Measure the height error in metres so shrinking the flux cannot hide a misplaced point.
        struct tok_arc_test_ctx unscaled = {.sign = 1, .scale = 1, .multicell = multi};
        for (size_t k = 1; k < row.count; ++k) {
          double dz, rz[] = {row.points[k].r, row.points[k].z};
          tok_test_inflected_flux(0, rz, &dz, &unscaled);
          TEST_CHECK(fabs(dz) < 2e-12);
          TEST_CHECK((row.points[k - 1].r - row.points[k].r) * ctx.sign > 0);
        }
      }
    }
    gkyl_array_release(geo.psi_cell_bounds_cubic);
  }
  gkyl_free(row.points);
}

// Parameters of the test contour that changes curvature at an equilibrium-cell face.
struct tok_face_test_ctx {
  int dir; // Direction normal to the face, 0 for R and 1 for Z.
  double scale; // Signed multiplier of the poloidal flux.
};

// The zero-flux curve joins a straight line to a parabola with the same tangent at x=0.
static void
tok_test_face_flux(double time, const double *rz, double *flux, void *ctx)
{
  const struct tok_face_test_ctx *inp = ctx;
  double local[] = {rz[0] - 2, rz[1]}, x = local[inp->dir], bend = fmax(0., x);
  flux[0] = inp->scale * (local[1 - inp->dir] - (0.125 + 0.25 * x + 0.5 * bend * bend));
}

static void
test_tok_cell_face_arc_ho(void)
{
  struct tok_face_test_ctx ctx;
  struct gkyl_basis_ops_evalf eval = {.eval_cubic = tok_test_face_flux, .ctx = &ctx};
  struct gkyl_efit efit = {.evf = &eval};
  struct gkyl_tok_geo geo = {.efit = &efit};
  gkyl_cart_modal_tensor(&geo.rzbasis, 2, 2);
  struct tok_flux_trace row = {.n = 2};

  // Integrate ds/dx = hypot(1,0.25+max(0,x)) on [-0.8,0.02].
  const double slope0 = 0.25, slope1 = 0.27;
  double expected = 0.8 * hypot(1, slope0) + 0.5 * (slope1 * hypot(1, slope1) + asinh(slope1) -
                                                    slope0 * hypot(1, slope0) - asinh(slope0));

  // Put the curvature change on the shared face of two cells, first in R and then in Z.
  for (ctx.dir = 0; ctx.dir < 2; ++ctx.dir) {
    int cells[] = {1, 1};
    cells[ctx.dir] = 2;
    gkyl_rect_grid_init(&geo.rzgrid, 2, (double[]){1, -1}, (double[]){3, 1}, cells);
    geo.rzgrid_cubic = geo.rzgrid;
    gkyl_range_init(&geo.rzlocal, 2, (int[]){1, 1}, cells);

    // Project the same analytic flux used by the cubic evaluator onto the DG basis.
    struct gkyl_array *coeff =
      gkyl_array_new(GKYL_DOUBLE, geo.rzbasis.num_basis, geo.rzlocal.volume);
    geo.psiRZ = coeff;
    gkyl_eval_on_nodes *project =
      gkyl_eval_on_nodes_new(&geo.rzgrid, &geo.rzbasis, 1, tok_test_face_flux, &ctx);

    const double scales[] = {-1., 1., -1e-14, 1e-14};
    for (int norm = 0; norm < 4; ++norm) {
      ctx.scale = scales[norm];
      gkyl_eval_on_nodes_advance(project, 0, &geo.rzlocal, coeff);

      // Order the endpoints along the COCOS 3 poloidal field (-psi_Z, psi_R).
      int first = (ctx.dir == 0) == (ctx.scale > 0) ? 1 : 0;
      double *normal = ctx.dir == 0 ? row.r : row.z, *along = ctx.dir == 0 ? row.z : row.r;
      double face = ctx.dir == 0 ? 2 : 0, offset = ctx.dir == 0 ? 0 : 2;
      normal[first] = face - 0.8;
      along[first] = offset + 0.125 - 0.25 * 0.8;
      normal[1 - first] = face + 0.02;
      along[1 - first] = offset + 0.125 + 0.25 * 0.02 + 0.5 * 0.02 * 0.02;

      for (int cubic = 0; cubic <= 1; ++cubic) {
        geo.use_cubics = cubic;
        TEST_CASE_("face %d flux scale %g cubic %d", ctx.dir, ctx.scale, cubic);

        // Compare each representation's measured arc with the analytic integral.
        tok_measure_trace(&geo, 0, &row);
        TEST_CHECK(fabs(row.s[1] - expected) < 1e-12);
        TEST_MSG("arc %.16g m, expected %.16g m", row.s[1], expected);

        // The crossing belongs to both pieces and appears once in the ordered trace.
        int crossings = 0;
        for (size_t i = 0; i < row.count; ++i) {
          double rz[] = {row.points[i].r, row.points[i].z};
          if (rz[ctx.dir] == face) {
            ++crossings;
            TEST_CHECK(fabs(rz[1 - ctx.dir] - (offset + 0.125)) < 1e-13);
          }
        }
        TEST_CHECK(crossings == 1);
      }
    }

    gkyl_eval_on_nodes_release(project);
    gkyl_array_release(coeff);
  }
  gkyl_free(row.points);
}

// Refining a DG contour across a cell face must stop at evaluation roundoff.
static void
test_tok_arc_roundoff_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .eqdsk_cocos_index = 3,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  struct gkyl_tok_geo_grid_inp block = {
    .ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO,
    .rmin = 0.1,
    .rmax = 2.,
    .rleft = 0.2,
    .rright = 1.5,
    .zmin = -1.4,
    .zmax = 1.4,
  };
  struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&eq, &block);
  double psi = geo->psisep + 1e-5;
  const double a[] = {0.60502791331017902, -1.1004303421646018};
  const double b[] = {0.60840552736093911, -1.0959866869744554};
  struct tok_flux_trace row = {0};
  tok_append_arc(&row, a[0], a[1], 0);

  // This segment crosses Z=-1.1 and formerly failed after about 45 subdivisions.
  bool ok = tok_contour_leaves(geo, psi, a[0], a[1], b[0], b[1], 0, &row);
  TEST_CHECK(ok);
  if (ok) {
    double chord = hypot(b[0] - a[0], b[1] - a[1]);
    double arc = row.points[row.count - 1].arc;
    TEST_CHECK(arc >= chord && arc < 1.1 * chord);
    for (size_t i = 0; i < row.count; ++i) {
      double flux = tok_eval_psi_rz(geo, row.points[i].r, row.points[i].z);
      TEST_CHECK(fabs(flux - psi) < 1e-14);
      if (i) {
        TEST_CHECK(row.points[i].arc > row.points[i - 1].arc);
      }
    }
  }

  // A physically missing nearby contour must still refuse the projection.
  row.count = 0;
  TEST_CHECK(!tok_contour_leaves(geo, psi + 1, a[0], a[1], b[0], b[1], 0, &row));
  gkyl_free(row.points);
  gkyl_tok_geo_release(geo);
}

// The zero contour crosses R=2 once for linear flux and twice for quadratic flux.
static void
tok_test_kinked_flux(double time, const double *rz, double *flux, void *ctx)
{
  int order = *(const int *)ctx;
  double x = rz[0] - 2, z = rz[1];
  flux[0] = x + fmax(x, 0.) - (order == 1 ? z : z * z) + 0.25;
}

static void
test_tok_dg_face_arc_ho(void)
{
  for (int order = 1; order <= 2; ++order) {
    TEST_CASE_("DG order %d", order);
    struct gkyl_tok_geo geo = {
      .rmin = .5,
      .rmax = 3.5,
      .quad_param = {.eps = 1e-10, .max_level = 10},
      .calc_roots = order == 1 ? calc_RdR_p1 : calc_RdR_p2_tensor_nrc,
    };
    gkyl_rect_grid_init(&geo.rzgrid, 2, (double[]){.5, -1}, (double[]){3.5, 1}, (int[]){2, 1});
    gkyl_range_init(&geo.rzlocal, 2, (int[]){1, 1}, (int[]){2, 1});
    gkyl_cart_modal_tensor(&geo.rzbasis, 2, order);
    struct gkyl_array *coeff =
      gkyl_array_new(GKYL_DOUBLE, geo.rzbasis.num_basis, geo.rzlocal.volume);
    geo.psiRZ = coeff;
    gkyl_eval_on_nodes *project =
      gkyl_eval_on_nodes_new(&geo.rzgrid, &geo.rzbasis, 1, tok_test_kinked_flux, &order);
    gkyl_eval_on_nodes_advance(project, 0, &geo.rzlocal, coeff);

    // Integrate the analytic speed on each side of the face. Both p2 crossings lie in one Z slab.
    double expected = 1.25 * hypot(1., 1.) + 0.75 * hypot(1., 0.5);
    if (order == 2) {
      // Here |dR/dZ| is 2|Z| inside the central interval and |Z| outside it.
      expected = 1.5 * (sqrt(2.) + asinh(1.)) - (0.5 * hypot(1., 0.5) + asinh(0.5));
    }
    struct arc_length_ctx row = {.geo = &geo, .psi = 0.};
    double memo;
    double arc = tok_integrate_psi_contour_memo(&row, -1, 1, 2, true, true, &memo);
    TEST_ASSERT(row.num_face_z == (size_t)order);
    TEST_CHECK(fabs(arc - expected) < 1e-9);
    TEST_MSG("arc %.16g m, expected %.16g m", arc, expected);

    // A cut used as an endpoint belongs to neither interval's interior.
    double split = row.face_z[0];
    double left = tok_integrate_psi_contour_memo(&row, -1, split, 2, true, false, &memo);
    double right = tok_integrate_psi_contour_memo(&row, split, 1, 2, true, false, &memo);
    TEST_CHECK(fabs(left + right - arc) < 1e-14);
    gkyl_free(row.dg_pieces);
    gkyl_free(row.face_z);
    gkyl_eval_on_nodes_release(project);
    gkyl_array_release(coeff);
  }
}

// Reproduce the CBC Miller endpoint and then request an arc outside the same bracket.
static void
test_tok_arc_root_ho(void)
{
  struct gkyl_tok_geo geo = {.root_param.max_iter = 100};
  struct arc_length_ctx ctx = {
    .geo = &geo,
    .zmin = -0.4,
    .zmax = 0.1,
    .arcL_tot = 0.36168980392589628,
  };
  struct gkyl_qr_res res = tok_arc_root(&ctx, -ctx.arcL_tot, -5.5511151231257827e-17);
  TEST_CHECK(res.res == ctx.zmax && res.nevals == 0);

  // No equilibrium arrays are installed. Rejection must precede the first field lookup.
  fflush(NULL);
  pid_t child = fork();
  TEST_ASSERT(child >= 0);
  if (child == 0) {
    tok_arc_root(&ctx, -ctx.arcL_tot, -0.01);
    _exit(EXIT_SUCCESS);
  }
  int status;
  TEST_ASSERT(waitpid(child, &status, 0) == child);
  TEST_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE);
}

// Check whole-slab reuse and clipped-slab quadrature on the NSTX-U cubic inboard contour.
static void
test_tok_arc_slab_cache_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .eqdsk_cocos_index = 1,
  };
  struct gkyl_tok_geo_grid_inp inp = {.use_cubics = true};
  struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&eq, &inp);
  geo->rmin = .1;
  geo->rmax = 2.;
  struct arc_length_ctx row = {.geo = geo, .psi = 0.03521892302367543, .rclose = .2};
  const struct gkyl_rect_grid *grid = &geo->rzgrid_cubic;
  double memo[grid->cells[1]];
  tok_integrate_psi_contour_memo(&row, -1.4, 1.4, row.rclose, true, true, memo);

  // Between two interior grid faces, every slab should come directly from the cache.
  // On this grid, quarter-grid faces agree with fused and separately rounded arithmetic.
  int quarter = grid->cells[1] / 4;
  double dz = grid->dx[1], lo = grid->lower[1] + quarter * dz;
  double hi = grid->lower[1] + 3 * quarter * dz;
  double ref = tok_integrate_psi_contour_memo(&row, lo, hi, row.rclose, false, false, NULL);
  long calls = geo->stat.nquad_cont_calls;
  TEST_CHECK(ref > 0);
  TEST_CHECK(tok_integrate_psi_contour_memo(&row, lo, hi, row.rclose, true, false, memo) == ref);
  TEST_CHECK(geo->stat.nquad_cont_calls == calls);

  // Cropping the two end slabs must integrate their actual lengths.
  lo += 0.25 * dz;
  hi -= 0.5 * dz;
  double clipped = tok_integrate_psi_contour_memo(&row, lo, hi, row.rclose, true, false, memo);
  TEST_CHECK(geo->stat.nquad_cont_calls > calls);
  TEST_CHECK(clipped < ref);
  TEST_CHECK(
    clipped == tok_integrate_psi_contour_memo(&row, lo, hi, row.rclose, false, false, NULL)
  );
  gkyl_tok_geo_release(geo);
}

// Reproduce the interior arc inversion from the narrow NSTX-U upper inboard SOL block.
static void
test_tok_nstxu_inboard_arc_root_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/nstxu_DN.geqdsk",
    .reflect = true,
    .rz_poly_order = 2,
    .flux_poly_order = 1,
    .eqdsk_cocos_index = 1,
  };
  struct gkyl_tok_geo_grid_inp inp = {.ftype = GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP};
  struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&eq, &inp);
  geo->rmin = .1;
  geo->rmax = 2.;

  // Record the full row and request the measured distance from this node to the upper plate.
  double memo[geo->rzgrid.cells[1]];
  struct arc_length_ctx row = {
    .geo = geo,
    .ftype = inp.ftype,
    .rclose = .2,
    .zmin = -1.4,
    .zmax = 1.4,
    .arc_memo = memo,
    .psi = 0.03521892302367543,
    .arcL = 0.414472088048823,
  };
  row.arcL_tot =
    tok_integrate_psi_contour_memo(&row, row.zmin, row.zmax, row.rclose, true, true, memo);
  struct gkyl_qr_res root = tok_arc_root(&row, row.arcL_tot - row.arcL, -row.arcL);

  // Check the actual arc at the returned height against the requested distance.
  double arc =
    tok_integrate_psi_contour_memo(&row, root.res, row.zmax, row.rclose, true, false, memo);
  TEST_CHECK(fabs(arc - row.arcL) <= geo->quad_param.eps * row.arcL_tot);
  TEST_MSG("Z %.16g m, arc residual %.12g m", root.res, arc - row.arcL);
  // Independent polyline lengths converge to the represented contour's arc.
  // This catches the former 13-micrometre quadrature error, which an inversion
  // residual evaluated with the same integrator cannot detect.
  double polyline = 0, previous_r = 0, previous_z = 0;
  int segments = 65536;
  for (int j = 0; j <= segments; ++j) {
    double height = root.res + (row.zmax - root.res) * j / segments;
    double radii[16], slopes[16], grad_r[16], grad_z[16];
    int count = gkyl_tok_geo_R_psiZ(geo, row.psi, height, 16, radii, slopes, grad_r, grad_z);
    TEST_ASSERT(count > 0);
    double radius = choose_closest(row.rclose, radii, radii, count);
    if (j > 0) {
      polyline += hypot(radius - previous_r, height - previous_z);
    }
    previous_r = radius;
    previous_z = height;
  }
  TEST_CHECK(fabs(arc - polyline) < 5e-8);
  TEST_MSG("production arc %.16g, independent polyline %.16g m", arc, polyline);

  // With four radial cells the newly sampled row used to jump across the requested arc.
  row.psi = 0.03513741667272932;
  row.arcL = 0.1343958384349659;
  row.arcL_tot =
    tok_integrate_psi_contour_memo(&row, row.zmin, row.zmax, row.rclose, true, true, memo);
  double z = 1.2778128318341366;
  double first = tok_integrate_psi_contour_memo(&row, z, row.zmax, row.rclose, true, false, memo);
  double next = tok_integrate_psi_contour_memo(
    &row, nextafter(z, row.zmax), row.zmax, row.rclose, true, false, memo
  );
  TEST_CHECK(fabs(first - next) < 2e-15);
  root = tok_arc_root(&row, row.arcL_tot - row.arcL, -row.arcL);

  // Independent reference from a converged polyline on the same inboard contour.
  TEST_CHECK(fabs(root.res - 1.277818640092087) < 5e-11);
  TEST_MSG("four-cell row: Z %.16g, arc jump %.12g m", root.res, first - next);
  gkyl_free(row.dg_pieces);
  gkyl_free(row.face_z);
  gkyl_tok_geo_release(geo);
}

// The branch R=2 of psi=(R-2)Z has dphi/dZ = F/(2Z) above its saddle.
static void
tok_test_saddle_flux(double time, const double *rz, double *flux, void *ctx)
{
  flux[0] = (rz[0] - 2) * rz[1];
}

static void
test_tok_saddle_phase_ho(void)
{
  double rx = 2, zx = 0;
  struct gkyl_efit efit = {.num_xpts = 1, .Rxpt = &rx, .Zxpt = &zx};
  struct gkyl_tok_geo geo = {.efit = &efit};
  struct arc_length_ctx ctx = {.geo = &geo, .phase_fpol = 1};
  int cells[] = {1, 1};
  gkyl_rect_grid_init(&geo.rzgrid, 2, (double[]){1, -1}, (double[]){3, 1}, cells);
  gkyl_range_init(&geo.rzlocal, 2, (int[]){1, 1}, cells);
  gkyl_cart_modal_tensor(&geo.rzbasis, 2, 2);
  struct gkyl_array *coeff = gkyl_array_new(GKYL_DOUBLE, geo.rzbasis.num_basis, 1);
  geo.psiRZ = coeff;
  gkyl_eval_on_nodes *project =
    gkyl_eval_on_nodes_new(&geo.rzgrid, &geo.rzbasis, 1, tok_test_saddle_flux, 0);
  gkyl_eval_on_nodes_advance(project, 0, &geo.rzlocal, coeff);

  // A change to the numerical phase assigned at the saddle cannot move a regular node.
  struct tok_phase_station null = {.rz = {2, 0}}, reg = {.rz = {2, 0.5}, .phi = 1.25};
  for (int reverse = 0; reverse < 2; ++reverse) {
    struct tok_flux_trace row = {.fixed_first = !reverse};
    for (int cutoff = 0; cutoff < 2; ++cutoff) {
      null.phi = cutoff ? -100 : -20;
      double phase;
      TEST_ASSERT(tok_phase_in_bracket(
        &ctx, &row, reverse ? &reg : &null, reverse ? &null : &reg, (double[]){2, 0.125}, &phase
      ));
      TEST_CHECK(fabs(phase - (reg.phi - 0.5 * log(4.))) < 1e-10);
    }
  }
  gkyl_eval_on_nodes_release(project);
  gkyl_array_release(coeff);
}

// On psi = +/- (Z - h(R)), ds/|grad psi| = |dR| even where the contour bends.
static void
test_tok_contour_angle_ho(void)
{
  struct tok_face_test_ctx ctx = {.dir = 0};
  struct gkyl_basis_ops_evalf eval = {.eval_cubic = tok_test_face_flux, .ctx = &ctx};
  struct gkyl_efit efit = {.evf = &eval};
  struct gkyl_tok_geo geo = {.efit = &efit};
  int cells[] = {2, 1};
  gkyl_rect_grid_init(&geo.rzgrid, 2, (double[]){1, -1}, (double[]){3, 1}, cells);
  gkyl_range_init(&geo.rzlocal, 2, (int[]){1, 1}, cells);
  geo.rzgrid_cubic = geo.rzgrid;
  geo.rzlocal_cubic = geo.rzlocal;

  for (int cubic = 0; cubic <= 1; ++cubic) {
    geo.use_cubics = cubic;
    struct gkyl_basis *basis = cubic ? &geo.rzbasis_cubic : &geo.rzbasis;
    gkyl_cart_modal_tensor(basis, 2, cubic ? 3 : 2);
    struct gkyl_array *coeff = gkyl_array_new(GKYL_DOUBLE, basis->num_basis, geo.rzlocal.volume);
    if (cubic) {
      geo.psiRZ_cubic = coeff;
    } else {
      geo.psiRZ = coeff;
    }
    gkyl_eval_on_nodes *project =
      gkyl_eval_on_nodes_new(&geo.rzgrid, basis, 1, tok_test_face_flux, &ctx);

    const double scales[] = {-1., 1., -1e-14, 1e-14};
    for (int norm = 0; norm < 4; ++norm) {
      ctx.scale = scales[norm];
      gkyl_eval_on_nodes_advance(project, 0, &geo.rzlocal, coeff);
      // Traverse along (-psi_Z,psi_R) and cross the face at R=2.
      double a[] = {1.25, 0.125 - 0.25 * 0.75}, b[] = {2.6, 0.125 + 0.25 * 0.6 + 0.5 * 0.6 * 0.6};
      const double *first = ctx.scale > 0 ? b : a, *last = ctx.scale > 0 ? a : b;
      for (int fpol = -2; fpol <= 2; fpol += 2) {
        double angle, expected = fpol * log(b[0] / a[0]);
        TEST_CASE_("cubic %d, flux scale %g, F/scale %d", cubic, ctx.scale, fpol);
        // Scale F with |grad psi| to preserve the analytic field-line angle.
        double scaled_fpol = fpol * fabs(ctx.scale);
        TEST_ASSERT(tok_phi_integral(&geo, 0, scaled_fpol, first, last, &angle));
        TEST_CHECK(fabs(angle - expected) < 2e-8);
        TEST_MSG("angle %.15g, expected %.15g", angle, expected);
        TEST_ASSERT(tok_phi_integral(&geo, 0, scaled_fpol, first, first, &angle));
        TEST_CHECK(angle == 0);
      }
    }
    gkyl_eval_on_nodes_release(project);
    gkyl_array_release(coeff);
  }
}

// Trace across the top and outboard extrema of a closed surface in the COCOS 3 field direction.
static void
test_tok_ordered_contour_candidate_ho(void)
{
  char path[] = "/tmp/gkyl_tok_trace_XXXXXX";
  int fd = mkstemp(path);
  TEST_ASSERT(fd >= 0);
  FILE *stream = fdopen(fd, "w");
  TEST_ASSERT(stream != NULL);
  tok_write_equilibrium(stream, &(struct tok_field_ctx){.psi_sign = 1, .tor_sign = 1});
  TEST_ASSERT(fclose(stream) == 0);

  for (int order = 1; order <= 3; ++order) {
    for (int sign = 1; sign >= -1; sign -= 2) {
      struct gkyl_efit_inp einp = {
        .rz_poly_order = order == 3 ? 2 : order,
        .flux_poly_order = 1,
        .eqdsk_cocos_index = sign > 0 ? 3 : 1,
      };
      snprintf(einp.filepath, sizeof einp.filepath, "%s", path);
      struct gkyl_tok_geo *geo =
        gkyl_tok_geo_new(&einp, &(struct gkyl_tok_geo_grid_inp){.use_cubics = order == 3});
      geo->rmin = 1;
      geo->rmax = 3;

      // Use the two radial crossings at this height to locate the arc endpoints.
      const double psi = sign * 0.125, height = 0.25;
      double roots[4], slope[4], tr[4], tz[4];
      int nr = gkyl_tok_geo_R_psiZ(geo, psi, height, 4, roots, slope, tr, tz);
      TEST_ASSERT(nr == 2);
      double inner = fmin(roots[0], roots[1]), outer = fmax(roots[0], roots[1]);

      enum { n = 65 };
      double radius[n], z[n], score;
      for (int sweep_r = 0; sweep_r <= 1; ++sweep_r) {
        // Each arc crosses an extremum of the coordinate solved for. Reversing
        // the flux reverses the physical traversal of the same analytic arc.
        double start_r = sweep_r && sign < 0 ? inner : outer;
        double end_r = sweep_r && sign > 0 ? inner : outer;
        double start_z = sweep_r ? height : -sign * height;
        double end_z = sweep_r ? height : sign * height;
        TEST_ASSERT(tok_build_contour_candidate(
          geo, psi, sweep_r, start_r, start_z, end_r, end_z, n, radius, z, false, true, &score
        ));
        TEST_CHECK(radius[0] == start_r && z[0] == start_z);
        TEST_CHECK(radius[n - 1] == end_r && z[n - 1] == end_z);
        TEST_CHECK(score > 0 && gkyl_is_dfinite(score));
        TEST_CHECK(sweep_r ? z[n / 2] > height : radius[n / 2] > outer);

        // Check flux along the arc and compare its centered chord with the analytic field.
        for (int k = 1; k < n - 1; ++k) {
          double off = radius[k] - 2;
          double flux = 0.5 * (off * off + z[k] * z[k]) + 0.05 * off * off * off;
          TEST_CHECK(fabs(flux - 0.125) < (order == 1 ? 4e-4 : 1e-6));
          double dr = radius[k + 1] - radius[k - 1], dz = z[k + 1] - z[k - 1];
          double br = -sign * z[k], bz = sign * (off + 0.15 * off * off);
          TEST_CHECK((dr * br + dz * bz) > 0.995 * hypot(dr, dz) * hypot(br, bz));
        }
      }

      // The final point is on the opposite branch. Reaching it would require a jump.
      TEST_CHECK(!tok_build_contour_candidate(
        geo, psi, true, outer, height, inner, -height, n, radius, z, false, true, &score
      ));
      TEST_CHECK(!tok_build_contour_candidate(
        geo, psi, false, outer, -height, inner, height, n, radius, z, false, true, &score
      ));

      // A small off-surface displacement can pass the step-size check at either end.
      TEST_CHECK(!tok_build_contour_candidate(
        geo, psi, true, outer, height + 1e-3, inner, height, n, radius, z, false, true, &score
      ));
      TEST_CHECK(!tok_build_contour_candidate(
        geo, psi, true, outer, height, inner, height + 1e-3, n, radius, z, false, true, &score
      ));
      gkyl_tok_geo_release(geo);
    }
  }
  TEST_CHECK(unlink(path) == 0);
}

// Follow a complete regular core loop from an off-midplane X-point cut in both field directions.
static void
test_tok_closed_core_trace_ho(void)
{
  char path[] = "/tmp/gkyl_tok_closed_XXXXXX";
  int fd = mkstemp(path);
  TEST_ASSERT(fd >= 0);
  FILE *stream = fdopen(fd, "w");
  TEST_ASSERT(stream != NULL);
  tok_write_equilibrium(stream, &(struct tok_field_ctx){.psi_sign = 1, .tor_sign = 1});
  TEST_ASSERT(fclose(stream) == 0);

  enum { n = 129 };
  for (int order = 1; order <= 3; ++order) {
    double forward_r[n], forward_z[n];
    for (int sign = 1; sign >= -1; sign -= 2) {
      struct gkyl_efit_inp einp = {
        .rz_poly_order = order == 3 ? 2 : order,
        .flux_poly_order = 1,
        .eqdsk_cocos_index = sign > 0 ? 3 : 1,
      };
      snprintf(einp.filepath, sizeof einp.filepath, "%s", path);
      struct gkyl_tok_geo *geo =
        gkyl_tok_geo_new(&einp, &(struct gkyl_tok_geo_grid_inp){.use_cubics = order == 3});
      geo->rleft = geo->rmin = 1;
      geo->rright = geo->rmax = 3;

      // Locate the X-point cut on the outboard branch. Use the same turning-point brackets as the core mapper.
      double zturn = 0.375, psi = sign * 0.5 * zturn * zturn, zxptcut = 0.125;
      double roots[4], slope[4], tr[4], tz[4];
      TEST_ASSERT(gkyl_tok_geo_R_psiZ(geo, psi, zxptcut, 4, roots, slope, tr, tz) == 2);
      double rxptcut = fmax(roots[0], roots[1]);
      double r[n], z[n];
      // The core endpoint solver returns a height on the side where roots still exist.
      double zlo = -0.6, zup = 0.6;
      tok_core_turning_points(geo, psi, &zlo, &zup);
      TEST_ASSERT(tok_ext_build_closed_core_trace(geo, psi, zlo, zup, n, rxptcut, zxptcut, r, z));
      TEST_CHECK(r[0] == rxptcut && r[n - 1] == rxptcut && z[0] == zxptcut && z[n - 1] == zxptcut);

      double zmin = z[0], zmax = z[0], winding = 0;
      for (int k = 0; k < n - 1; ++k) {
        double off = r[k] - 2;
        double flux = 0.5 * (off * off + z[k] * z[k]) + 0.05 * off * off * off;
        TEST_CHECK(fabs(flux - fabs(psi)) < (order == 1 ? 4e-4 : 1e-6));
        zmin = fmin(zmin, z[k]);
        zmax = fmax(zmax, z[k]);

        // Each chord follows the COCOS 3 field, including the closing chord at the X-point cut.
        double dr = r[k + 1] - r[k], dz = z[k + 1] - z[k];
        double offmid = off + 0.5 * dr, br = -sign * (z[k] + 0.5 * dz);
        double bz = sign * (offmid + 0.15 * offmid * offmid);
        TEST_CHECK(dr * br + dz * bz > 0.99 * hypot(dr, dz) * hypot(br, bz));
        winding +=
          atan2(off * z[k + 1] - z[k] * (r[k + 1] - 2), off * (r[k + 1] - 2) + z[k] * z[k + 1]);
      }
      TEST_CHECK(zmin < -zturn + 3e-4 && zmax > zturn - 3e-4);
      TEST_CHECK(fabs(winding - sign * 2 * M_PI) < 1e-12);

      if (sign > 0) {
        memcpy(forward_r, r, sizeof r);
        memcpy(forward_z, z, sizeof z);
      } else {
        for (int k = 0; k < n; ++k) {
          TEST_CHECK(hypot(r[k] - forward_r[n - 1 - k], z[k] - forward_z[n - 1 - k]) < 1e-10);
        }
      }

      // A sparse reference loop still follows both branches through the turns on this grid.
      TEST_CHECK(tok_ext_build_closed_core_trace(geo, psi, zlo, zup, 9, rxptcut, zxptcut, r, z));

      // A cropped vertical interval has two distinct branches at its end and cannot close.
      TEST_CHECK(!tok_ext_build_closed_core_trace(geo, psi, zlo, 0.25, n, rxptcut, zxptcut, r, z));
      TEST_CHECK(
        !tok_ext_build_closed_core_trace(geo, psi, zlo, zup, n, rxptcut + 1e-3, zxptcut, r, z)
      );
      gkyl_tok_geo_release(geo);
    }
  }
  TEST_CHECK(unlink(path) == 0);
}

// Cut real core surfaces at the straight rays and check which part of the loop each block owns.
static void
test_tok_core_ray_cuts_ho(void)
{
  enum { n = 257 };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    for (int dn = 0; dn <= 1; ++dn) {
      double reference_r[3][n], reference_z[3][n];
      for (int cocos = 3; cocos >= 1; cocos -= 2) {
        struct gkyl_efit_inp eq = {
          .rz_poly_order = 2,
          .flux_poly_order = 1,
          .reflect = dn,
          .eqdsk_cocos_index = cocos,
        };
        snprintf(
          eq.filepath, sizeof eq.filepath, "gyrokinetic/data/eqdsk/%s",
          dn ? "nstxu_DN.geqdsk" : "asdex.geqdsk"
        );
        struct gkyl_tok_geo_grid_inp inp = {
          .use_cubics = cubic,
          .rleft = dn ? 0.2 : 0.7,
          .rright = dn ? 1.5 : 2.5,
        };
        struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&eq, &inp);
        geo->rmin = geo->rzgrid.lower[0];
        geo->rmax = geo->rzgrid.upper[0];
        geo->rleft = inp.rleft;
        geo->rright = inp.rright;
        TEST_CASE_("file %s, cubic %d, COCOS %d", eq.filepath, cubic, cocos);

        // Fix the rays on the halfway surface, then reuse them on a row nearer the separatrix.
        double span = geo->psisep - geo->efit->simag, far = geo->efit->simag + 0.5 * span;
        double psi = geo->efit->simag + 0.85 * span;
        const double *zx = cubic ? geo->efit->Zxpt_cubic : geo->efit->Zxpt;
        double bound = dn ? zx[1] : geo->rzgrid.upper[1], zlo = zx[0], zup = bound;
        tok_core_turning_points(geo, far, &zlo, &zup);
        struct tok_core_ray rays[2];
        double cuts[2][2];
        if (!dn) {
          TEST_CHECK(!tok_init_core_ray(geo, true, far, zlo, zup, &rays[1]));
        }
        for (int j = 0; j <= dn; ++j) {
          TEST_ASSERT(tok_init_core_ray(geo, j, far, zlo, zup, &rays[j]));
          double end[2];
          TEST_ASSERT(tok_core_ray_endpoint(geo, &rays[j], geo->psisep, end));
          TEST_CHECK(end[0] == rays[j].xpt[0] && end[1] == rays[j].xpt[1]);
          TEST_ASSERT(tok_core_ray_endpoint(geo, &rays[j], far, end));
          TEST_CHECK(end[0] == rays[j].far[0] && end[1] == rays[j].far[1]);
          TEST_CHECK(!tok_core_ray_endpoint(geo, &rays[j], far - 0.1 * span, end));
          TEST_ASSERT(tok_core_ray_endpoint(geo, &rays[j], psi, cuts[j]));
          double dr = rays[j].far[0] - rays[j].xpt[0], dz = rays[j].far[1] - rays[j].xpt[1];
          TEST_CHECK(
            fabs((cuts[j][0] - rays[j].xpt[0]) * dz - (cuts[j][1] - rays[j].xpt[1]) * dr) < 1e-13
          );
          TEST_CHECK(
            (cuts[j][1] - rays[j].xpt[1]) / dz > 0 && (cuts[j][1] - rays[j].xpt[1]) / dz < 1
          );
        }

        // The ray target must also be a usable X-point cut on the far row itself.
        inp.ftype = GKYL_GEOMETRY_TOKAMAK_CORE;
        double far_r[n], far_z[n];
        TEST_ASSERT(
          tok_build_core_block_trace(geo, &inp, &rays[0], NULL, far, zlo, zup, n, far_r, far_z)
        );
        for (int j = 0; j <= dn; ++j) {
          double target_dist =
            hypot(rays[j].far[0] - rays[j].xpt[0], rays[j].far[1] - rays[j].xpt[1]);
          for (int k = 0; k < n; ++k) {
            double sampled_dist = hypot(far_r[k] - rays[j].xpt[0], far_z[k] - rays[j].xpt[1]);
            TEST_CHECK(target_dist <= sampled_dist + 1e-8);
          }
        }

        zlo = zx[0];
        zup = bound;
        tok_core_turning_points(geo, psi, &zlo, &zup);
        const enum gkyl_tok_geo_type types[] = {
          GKYL_GEOMETRY_TOKAMAK_CORE, GKYL_GEOMETRY_TOKAMAK_CORE_R, GKYL_GEOMETRY_TOKAMAK_CORE_L
        };
        double length[3] = {0};
        for (int block = 0; block < (dn ? 3 : 1); ++block) {
          inp.ftype = types[block];
          double r[n], z[n];
          TEST_ASSERT(tok_build_core_block_trace(
            geo, &inp, &rays[0], dn ? &rays[1] : NULL, psi, zlo, zup, n, r, z
          ));
          int a = geo->theta_orientation > 0 ? 0 : n - 1, b = n - 1 - a;
          int first = block == 2, last = block == 1;
          TEST_CHECK(r[a] == cuts[first][0] && z[a] == cuts[first][1]);
          TEST_CHECK(r[b] == cuts[last][0] && z[b] == cuts[last][1]);

          // Sum the winding about the magnetic axis and compare the two halves with a full turn.
          double winding = 0;
          for (int k = 1; k < n; ++k) {
            double x = r[k - 1] - geo->efit->rmaxis, y = z[k - 1] - geo->zmaxis;
            double xx = r[k] - geo->efit->rmaxis, yy = z[k] - geo->zmaxis;
            winding += atan2(x * yy - y * xx, x * xx + y * yy);
            length[block] += hypot(r[k] - r[k - 1], z[k] - z[k - 1]);
          }
          if (!block) {
            TEST_CHECK(fabs(winding - geo->theta_orientation * 2 * M_PI) < 1e-11);
          } else {
            TEST_CHECK(winding * geo->theta_orientation > 0);
            TEST_CHECK(block == 1 ? r[n / 2] > geo->efit->rmaxis : r[n / 2] < geo->efit->rmaxis);
          }
          if (cocos == 3) {
            memcpy(reference_r[block], r, sizeof r);
            memcpy(reference_z[block], z, sizeof z);
          } else {
            for (int k = 0; k < n; ++k) {
              TEST_CHECK(
                hypot(r[k] - reference_r[block][n - 1 - k], z[k] - reference_z[block][n - 1 - k]) <
                1e-8
              );
            }
          }

          if (block) {
            // In a lower-half grid the other end is the appropriate magnetic-axis midplane crossing.
            inp.half_domain = true;
            TEST_ASSERT(
              tok_build_core_block_trace(geo, &inp, &rays[0], NULL, psi, zlo, zup, n, r, z)
            );
            int m = block == 1 ? b : a;
            TEST_CHECK(z[m] == geo->zmaxis);
            TEST_CHECK(block == 1 ? r[m] > geo->efit->rmaxis : r[m] < geo->efit->rmaxis);
            TEST_CHECK(r[n - 1 - m] == cuts[0][0] && z[n - 1 - m] == cuts[0][1]);
            inp.half_domain = false;
          }
        }
        if (dn) {
          TEST_CHECK(fabs(length[1] + length[2] - length[0]) < 1e-4 * length[0]);
        }
        gkyl_tok_geo_release(geo);
      }
    }
  }
}

// At the separatrix the two cuts coincide at the saddle. At the far midplane they bracket the axis.
static void
test_tok_lsn_middle_trace_ho(void)
{
  enum { n = 256 };
  for (int cubic = 0; cubic <= 1; ++cubic) {
    for (int cocos = 1; cocos <= 3; cocos += 2) {
      struct gkyl_efit_inp eq = {
        .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
        .rz_poly_order = 2,
        .flux_poly_order = 1,
        .eqdsk_cocos_index = cocos,
      };
      struct gkyl_tok_geo_grid_inp inp = {
        .ftype = GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID,
        .use_cubics = cubic,
        .rleft = 0.8,
        .rright = 2.5,
        .rmin = 0.75,
        .rmax = 2.65,
        .zmin_left = -1.2,
        .zmin_right = -1.0,
        .zmax = 1.0,
      };
      struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&eq, &inp);
      double lo, hi;
      gkyl_tok_geo_set_extent(&inp, geo, &lo, &hi);
      TEST_ASSERT((cubic ? geo->efit->num_xpts_cubic : geo->efit->num_xpts) == 1);
      double rx = (cubic ? geo->efit->Rxpt_cubic : geo->efit->Rxpt)[0];
      double zx = (cubic ? geo->efit->Zxpt_cubic : geo->efit->Zxpt)[0];

      for (int far = 0; far <= 1; ++far) {
        TEST_CASE_("far %d, cubic %d, COCOS %d", far, cubic, cocos);
        double psi = geo->psisep + far * geo->theta_orientation * 0.015;
        double outer[] = {rx, zx}, inner[] = {rx, zx}, zlo = zx, zup = inp.zmax;
        tok_core_turning_points(geo, psi, &zlo, &zup);
        if (far) {
          double roots[16], slopes[16], gr[16], gz[16];
          int nr = gkyl_tok_geo_R_psiZ(geo, psi, geo->zmaxis, 16, roots, slopes, gr, gz);
          TEST_ASSERT(nr >= 2);
          outer[0] = choose_closest(inp.rright, roots, roots, nr);
          inner[0] = choose_closest(inp.rleft, roots, roots, nr);
          inner[1] = outer[1] = geo->zmaxis;
        }
        double r[n], z[n], winding = 0;
        TEST_ASSERT(tok_build_lsn_upper_trace(geo, psi, zup, n, outer, inner, r, z));
        int a = geo->theta_orientation > 0 ? 0 : n - 1, b = n - 1 - a;
        TEST_CHECK(r[a] == outer[0] && z[a] == outer[1]);
        TEST_CHECK(r[b] == inner[0] && z[b] == inner[1]);

        // Coincident ends enclose one poloidal revolution. The midplane cuts enclose half.
        for (int i = 1; i < n; ++i) {
          double x = r[i - 1] - geo->efit->rmaxis, y = z[i - 1] - geo->zmaxis;
          double xx = r[i] - geo->efit->rmaxis, yy = z[i] - geo->zmaxis;
          winding += atan2(x * yy - y * xx, x * xx + y * yy);
        }
        TEST_CHECK(fabs(winding - geo->theta_orientation * (far ? M_PI : 2 * M_PI)) < 1e-11);
        if (far) {
          TEST_CHECK(!tok_build_lsn_upper_trace(geo, psi, zup, n, inner, outer, r, z));
        }
      }
      gkyl_tok_geo_release(geo);
    }
  }
}

// Distinguish a repeated crossing connected to the X-point from one preceded by a deep flux reversal.
static void
test_tok_core_ray_fold_ho(void)
{
  enum { cells = 4 };
  struct gkyl_tok_geo geo = {0};
  gkyl_rect_grid_init(&geo.rzgrid, 2, (double[]){1, 0}, (double[]){2, 1}, (int[]){cells, 1});
  gkyl_range_init(&geo.rzlocal, 2, (int[]){1, 1}, (int[]){cells, 1});
  gkyl_cart_modal_tensor(&geo.rzbasis, 2, 1);
  struct gkyl_array *flux = gkyl_array_new(GKYL_DOUBLE, 4, geo.rzlocal.volume);
  geo.psiRZ = flux;
  gkyl_array_clear(flux, 0);

  for (int sign = 1; sign >= -1; sign -= 2) {
    struct tok_core_ray ray = {.xpt = {1, 0.5}, .far = {2, 0.5}, .psi_far = sign};
    for (int deep = 0; deep <= 1; ++deep) {
      // The piecewise-linear profile crosses q=1/2 three times. Vary only the initial dip.
      double q[] = {0, deep ? -0.1 : -0.01, 0.75, 0.25, 1};
      for (int k = 0; k < cells; ++k) {
        int idx[] = {k + 1, 1};
        double *coeff = gkyl_array_fetch(flux, gkyl_range_idx(&geo.rzlocal, idx));
        coeff[0] = sign * (q[k] + q[k + 1]);
        coeff[1] = sign * (q[k + 1] - q[k]) / sqrt(3.);
      }

      double end[2];
      bool ok = tok_core_ray_endpoint(&geo, &ray, sign * 0.5, end);
      TEST_CHECK(ok == !deep);
      if (ok) {
        double first = 1.25 + 0.25 * (0.5 - q[1]) / (q[2] - q[1]);
        TEST_CHECK(fabs(end[0] - first) < 1e-14 && end[1] == 0.5);
      }
    }
  }
  gkyl_array_release(flux);
}

// Keep the selected branch when a line intersects more contours than fit in the local root buffer.
static void
test_tok_ordered_contour_many_roots_ho(void)
{
  enum { cells = 24, n = 65 };
  struct gkyl_tok_geo geo = {.rmin = 1, .rmax = 2, .calc_roots = calc_RdR_p1};
  gkyl_rect_grid_init(&geo.rzgrid, 2, (double[]){1, 0}, (double[]){2, 1}, (int[]){cells, cells});
  gkyl_range_init(&geo.rzlocal, 2, (int[]){1, 1}, (int[]){cells, cells});
  gkyl_cart_modal_tensor(&geo.rzbasis, 2, 1);
  struct gkyl_array *flux = gkyl_array_new(GKYL_DOUBLE, 4, geo.rzlocal.volume);
  geo.psiRZ = flux;

  for (int dir = 0; dir < 2; ++dir) {
    // A continuous triangular wave has one zero in the center of each cell.
    gkyl_array_clear(flux, 0.0);
    struct gkyl_range_iter it;
    gkyl_range_iter_init(&it, &geo.rzlocal);
    while (gkyl_range_iter_next(&it)) {
      double *coeff = gkyl_array_fetch(flux, gkyl_range_idx(&geo.rzlocal, it.idx));
      coeff[1 + dir] = it.idx[dir] % 2 ? 1 : -1;
    }

    // Select the last of the 24 crossings so a truncated search would miss the branch.
    double top = 1 - 0.5 / cells;
    double r0 = dir ? 1.25 : 1 + top, r1 = dir ? 1.75 : 1 + top;
    double z0 = dir ? top : 0.25, z1 = dir ? top : 0.75;
    double radius[n], z[n], score;
    TEST_ASSERT(tok_build_contour_candidate(
      &geo, 0, dir == 1, r0, z0, r1, z1, n, radius, z, false, true, &score
    ));
    for (int k = 0; k < n; ++k) {
      TEST_CHECK(fabs(dir ? z[k] - top : radius[k] - (1 + top)) < 1e-14);
    }

    // With only three stations each chord needs subdivision. The adjacent root is inside
    // the two-cell distance bound, but the straight contour cannot reach it.
    TEST_CHECK(tok_build_contour_candidate(
      &geo, 0, dir == 1, r0, z0, r1, z1, 3, radius, z, false, true, &score
    ));
    double gap = 1.0 / cells;
    TEST_CHECK(!tok_build_contour_candidate(
      &geo, 0, dir == 1, r0, z0, dir ? r1 : r1 - gap, dir ? z1 - gap : z1, 3, radius, z, false,
      true, &score
    ));
  }
  gkyl_array_release(flux);
}

// The zero-flux contours are two parallel lines, Z = R - 2 +/- 0.25.
static void
tok_test_parallel_flux(double time, const double *rz, double *flux, void *ctx)
{
  double offset = rz[1] - (rz[0] - 2);
  flux[0] = offset * offset - 0.25 * 0.25;
}

// Keep the same output stations while refining the equilibrium under a known contour.
static void
test_tok_contour_grid_refinement_ho(void)
{
  enum { n = 9 };
  for (int cells = 16; cells <= 128; cells *= 2) {
    struct gkyl_tok_geo geo = {.rmin = 1, .rmax = 3, .calc_roots = calc_RdR_p2_tensor};
    gkyl_rect_grid_init(&geo.rzgrid, 2, (double[]){1, -1}, (double[]){3, 1}, (int[]){cells, cells});
    gkyl_range_init(&geo.rzlocal, 2, (int[]){1, 1}, (int[]){cells, cells});
    gkyl_cart_modal_tensor(&geo.rzbasis, 2, 2);
    struct gkyl_array *flux =
      gkyl_array_new(GKYL_DOUBLE, geo.rzbasis.num_basis, geo.rzlocal.volume);
    geo.psiRZ = flux;
    gkyl_eval_on_nodes *project =
      gkyl_eval_on_nodes_new(&geo.rzgrid, &geo.rzbasis, 1, tok_test_parallel_flux, NULL);
    gkyl_eval_on_nodes_advance(project, 0, &geo.rzlocal, flux);

    for (int sweep_r = 0; sweep_r <= 1; ++sweep_r) {
      TEST_CASE_("cells=%d sweep_r=%d", cells, sweep_r);
      double r[n], z[n], score;
      // Both sweeps follow the upper line, with the same physical spacing on every grid.
      TEST_ASSERT(tok_build_contour_candidate(
        &geo, 0, sweep_r, 1.51, -0.24, 2.51, 0.76, n, r, z, false, true, &score
      ));
      for (int i = 0; i < n; ++i) {
        double f = i / (double)(n - 1);
        TEST_CHECK(fabs(r[i] - (1.51 + f)) < 1e-12 && fabs(z[i] - (-0.24 + f)) < 1e-12);
      }

      // The alternative endpoint also has zero flux, but lies on the disconnected lower line.
      TEST_CHECK(!tok_build_contour_candidate(
        &geo, 0, sweep_r, 1.51, -0.24, 2.51, 0.26, n, r, z, false, true, &score
      ));
    }
    gkyl_eval_on_nodes_release(project);
    gkyl_array_release(flux);
  }
}

// Resolve a lower-half parabola whose first uniform R step jumps beyond the cell-size limit.
static void
test_tok_midplane_clustered_trace_ho(void)
{
  enum { n = 33 };
  struct gkyl_tok_geo geo = {0};
  gkyl_rect_grid_init(&geo.rzgrid, 2, (double[]){1.69, -0.51}, (double[]){2.01, 0}, (int[]){64, 16});
  gkyl_range_init(&geo.rzlocal, 2, (int[]){1, 1}, (int[]){64, 16});
  gkyl_cart_modal_tensor(&geo.rzbasis, 2, 2);
  struct gkyl_array *flux = gkyl_array_new(GKYL_DOUBLE, 9, geo.rzlocal.volume);
  geo.psiRZ = flux;

  double hr = geo.rzgrid.dx[0] / 2, hz = geo.rzgrid.dx[1] / 2;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &geo.rzlocal);
  while (gkyl_range_iter_next(&it)) {
    // Modal expansion of psi = R - 2 + Z^2 on this cell.
    double xc[2];
    gkyl_rect_grid_cell_center(&geo.rzgrid, it.idx, xc);
    double *p = gkyl_array_fetch(flux, gkyl_range_idx(&geo.rzlocal, it.idx));
    p[0] = 2 * (xc[0] - 2 + xc[1] * xc[1] + hz * hz / 3);
    p[1] = 2 * hr / sqrt(3);
    p[2] = 4 * xc[1] * hz / sqrt(3);
    p[5] = 4 * hz * hz / (3 * sqrt(5));
  }

  // On the lower branch, quadratic spacing in R gives uniform spacing in Z.
  double r[n], z[n], score;
  TEST_CHECK(
    !tok_build_contour_candidate(&geo, 0, true, 2, 0, 1.75, -0.5, n, r, z, false, false, &score)
  );
  // The long first chord of the uniform sweep is also connected when subdivided.
  TEST_CHECK(
    tok_build_contour_candidate(&geo, 0, true, 2, 0, 1.75, -0.5, n, r, z, false, true, &score)
  );
  TEST_ASSERT(
    tok_build_contour_candidate(&geo, 0, true, 2, 0, 1.75, -0.5, n, r, z, true, false, &score)
  );
  for (int i = 0; i < n; ++i) {
    TEST_CHECK(fabs(z[i] + 0.5 * i / (n - 1)) < 1e-12);
  }
  gkyl_array_release(flux);
}

// Bad plate coordinates must be rejected before either flux interpolator indexes a cell.
static void
test_tok_flux_nonfinite_ho(void)
{
  struct gkyl_efit_inp eq = {
    .filepath = "gyrokinetic/data/eqdsk/asdex.geqdsk",
    .rz_poly_order = 2,
    .flux_poly_order = 1,
  };
  const uint64_t bits[] = {
    UINT64_C(0x7ff8000000000000), UINT64_C(0x7ff0000000000000), UINT64_C(0xfff0000000000000)
  };
  for (int cubic = 0; cubic < 2; ++cubic) {
    struct gkyl_tok_geo_grid_inp block = {.use_cubics = cubic};
    struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&eq, &block);
    TEST_ASSERT(geo != NULL);
    TEST_CHECK(tok_geo_finite(tok_eval_psi_rz(geo, 1.7, 0.0)));

    // Check each coordinate independently, for NaN and both infinities.
    for (int k = 0; k < 3; ++k) {
      double invalid;
      memcpy(&invalid, &bits[k], sizeof invalid);
      TEST_CHECK(!tok_geo_finite(tok_eval_psi_rz(geo, invalid, 0.0)));
      TEST_CHECK(!tok_geo_finite(tok_eval_psi_rz(geo, 1.7, invalid)));
    }
    gkyl_tok_geo_release(geo);
  }
}

TEST_LIST = {
  {"test_tok_qprofile_cache_ho", test_tok_qprofile_cache_ho},
  {"test_tok_flux_nonfinite_ho", test_tok_flux_nonfinite_ho},
  {"test_tok_ordered_cocos_ho", test_tok_ordered_cocos_ho},
  {"test_tok_saddle_phase_ho", test_tok_saddle_phase_ho},
  {"test_tok_dg_face_arc_ho", test_tok_dg_face_arc_ho},
  {"test_tok_arc_root_ho", test_tok_arc_root_ho},
  {"test_tok_arc_slab_cache_ho", test_tok_arc_slab_cache_ho},
  {"test_tok_nstxu_inboard_arc_root_ho", test_tok_nstxu_inboard_arc_root_ho},
  {"test_tok_contour_angle_ho", test_tok_contour_angle_ho},
  {"test_tok_arc_roundoff_ho", test_tok_arc_roundoff_ho},
  {"test_tok_cell_face_arc_ho", test_tok_cell_face_arc_ho},
  {"test_tok_inflected_arc_ho", test_tok_inflected_arc_ho},
  {"test_tok_lsn_middle_trace_ho", test_tok_lsn_middle_trace_ho},
  {"test_tok_core_ray_fold_ho", test_tok_core_ray_fold_ho},
  {"test_tok_core_ray_cuts_ho", test_tok_core_ray_cuts_ho},
  {"test_tok_closed_core_trace_ho", test_tok_closed_core_trace_ho},
  {"test_tok_midplane_clustered_trace_ho", test_tok_midplane_clustered_trace_ho},
  {"test_tok_ordered_contour_many_roots_ho", test_tok_ordered_contour_many_roots_ho},
  {"test_tok_ordered_contour_candidate_ho", test_tok_ordered_contour_candidate_ho},
  {"test_tok_contour_grid_refinement_ho", test_tok_contour_grid_refinement_ho},
  {"test_tok_cubic_cell_crossings_ho", test_tok_cubic_cell_crossings_ho},
  {"test_tok_flux_cell_bounds_ho", test_tok_flux_cell_bounds_ho},
  {"test_tok_separatrix_flux_ho", test_tok_separatrix_flux_ho},
  {"test_tok_extent_missing_xpts_ho", test_tok_extent_missing_xpts_ho},
  {"test_tok_inboard_sol_extent_ho", test_tok_inboard_sol_extent_ho},
  {"tok_qprofile_branches", test_tok_qprofile_branches},
  {"tok_cubic_quadratic_limit", test_tok_cubic_quadratic_limit},
  {"test_tok_curl_linear_ho", test_tok_curl_linear_ho},
  {"test_tok_linear_flux_derivs_ho", test_tok_linear_flux_derivs_ho},
  {"tok_curl_quadratic", test_tok_curl_quadratic},
  {"tok_curl_cubic", test_tok_curl_cubic},
  {NULL, NULL}
};

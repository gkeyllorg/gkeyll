#include <acutest.h>

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_eval_on_nodes.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_boyer_lindquist.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_chart_geom.h>
#include <gkyl_vlasov_triad_geom.h>

#include "ctest_triad_preset_ref.h"

// A triad geometry written by hand (a preset: its vierbein, the gradient of the vierbein and,
// with a spacetime, its Hamiltonian in closed form) and the chart and spacetime it is the
// geometry of.
struct geom_case {
  const char *name;
  enum triad_preset_type preset; // Geometry written by hand.
  enum gkyl_chart_kind chart; // Kind of the chart.
  int coords[3]; // Coordinates of the chart of the directions of the species.
  int cdim, vdim; // Grid and velocity directions.
  bool is_hole; // The spacetime is a Kerr-Schild black hole (flat space otherwise).
  bool has_hamil; // The geometry written by hand has a Hamiltonian.
  double lower[3], upper[3]; // Extents of the coordinates of the grid.
};

static const struct geom_case geom_cases[] = {
  {"flat 1x1v", TRIAD_PRESET_FLAT, GKYL_CHART_CART, {0}, 1, 1, false, true, {-1.0}, {1.0}},
  {"flat 1x2v", TRIAD_PRESET_FLAT, GKYL_CHART_CART, {0}, 1, 2, false, true, {-1.0}, {1.0}},
  {"flat 2x3v", TRIAD_PRESET_FLAT, GKYL_CHART_CART, {0}, 2, 3, false, true, {-1.0, -1.0}, {1.0, 1.0}
  },
  {"annulus 1x2v", TRIAD_PRESET_ANNULUS, GKYL_CHART_CYL, {0, 2}, 1, 2, false, false, {0.5}, {5.0}},
  {"annulus 2x2v",
   TRIAD_PRESET_ANNULUS,
   GKYL_CHART_CYL,
   {0, 2},
   2,
   2,
   false,
   false,
   {0.5, 0.0},
   {5.0, 6.0}},
  {"cylindrical (r, z) 2x3v",
   TRIAD_PRESET_CYLINDRICAL_RZ,
   GKYL_CHART_CYL,
   {0},
   2,
   3,
   false,
   false,
   {0.5, -2.0},
   {5.0, 2.0}},
  {"spherical (r, theta) 2x3v",
   TRIAD_PRESET_SPHERICAL_RTHETA,
   GKYL_CHART_SPH,
   {0},
   2,
   3,
   false,
   false,
   {0.5, 0.3},
   {5.0, 2.8}},
  {"Kerr-Schild (r) 1x3v",
   TRIAD_PRESET_GR_KERR_SCHILD_R,
   GKYL_CHART_SPHEROIDAL,
   {0},
   1,
   3,
   true,
   true,
   {1.2},
   {10.0}},
  {"Kerr-Schild (r, theta) 2x3v",
   TRIAD_PRESET_GR_KERR_SCHILD_RTHETA,
   GKYL_CHART_SPHEROIDAL,
   {0},
   2,
   3,
   true,
   true,
   {1.2, 0.3},
   {10.0, 2.8}},
  {"Kerr-Schild (r, phi) 1x2v",
   TRIAD_PRESET_GR_KERR_SCHILD_RPHI,
   GKYL_CHART_SPHEROIDAL,
   {0, 2},
   1,
   2,
   true,
   true,
   {1.2},
   {10.0}},
  {"Kerr-Schild (r, phi) 2x2v",
   TRIAD_PRESET_GR_KERR_SCHILD_RPHI,
   GKYL_CHART_SPHEROIDAL,
   {0, 2},
   2,
   2,
   true,
   true,
   {1.2, 0.0},
   {10.0, 6.0}}
};
#define NUM_GEOM_CASES ((int)(sizeof(geom_cases) / sizeof(geom_cases[0])))

// Mass and Kerr parameter a = J / M of the holes of the cases with one (lengths in units of the
// first mass).
static const double hole_params[3][2] = {{1.0, 0.0}, {1.0, 0.9}, {1.7, 1.53}};

// Contexts of case c with the hole p: that of the geometry written by hand and that of the chart
// and spacetime (the spacetime is released by the caller when not 0).
static void
make_contexts(
  const struct geom_case *gc, int p, struct triad_preset_ctx *hand_ctx,
  struct gkyl_vlasov_chart_geom_ctx *geom_ctx
)
{
  double mass = hole_params[p][0], kerr_a = gc->is_hole ? hole_params[p][1] : 0.0;
  *hand_ctx = (struct triad_preset_ctx){.mass_bh = mass, .spin_bh = kerr_a};
  *geom_ctx = (struct gkyl_vlasov_chart_geom_ctx){
    .chart_ctx =
      {
        .chart = gc->chart,
        .chart_param = kerr_a,
        .ndim = gc->cdim,
        .spacetime =
          gc->is_hole ? gkyl_gr_blackhole_new(false, mass, kerr_a / mass, 0.0, 0.0, 0.0) : 0,
        .coords = {gc->coords[0], gc->coords[1], gc->coords[2]},
      },
    .vdim = gc->vdim,
  };
}

// Largest difference of two tuples over the largest magnitude of the second.
static double
tuple_diff(int num, const double *vals, const double *vals_ref)
{
  double diff = 0.0, scale = 0.0;
  for (int k = 0; k < num; ++k) {
    diff = fmax(diff, fabs(vals[k] - vals_ref[k]));
    scale = fmax(scale, fabs(vals_ref[k]));
  }
  return scale > 0.0 ? diff / scale : diff;
}

// The vierbein, its gradient and the Hamiltonian from the chart and the spacetime against the
// geometries written by hand, at points of their grids (lengths scaled by the mass of the hole).
static void
test_pointwise(void)
{
  for (int c = 0; c < NUM_GEOM_CASES; ++c) {
    const struct geom_case *gc = &geom_cases[c];
    int cdim = gc->cdim, vdim = gc->vdim;
    for (int p = 0; p < (gc->is_hole ? 3 : 1); ++p) {
      struct triad_preset_ctx hand_ctx;
      struct gkyl_vlasov_chart_geom_ctx geom_ctx;
      make_contexts(gc, p, &hand_ctx, &geom_ctx);
      double len = gc->is_hole ? hole_params[p][0] : 1.0;
      evalf_t hand_vierbein = choose_vierbein_kern(gc->preset, vdim);
      evalf_t hand_gradient = choose_vierbein_gradient_kern(gc->preset, vdim);
      evalf_t hand_hamil = gc->has_hamil ? choose_hamil_kern(gc->preset, cdim, vdim) : 0;
      double worst_vierbein = 0.0, worst_gradient = 0.0, worst_hamil = 0.0, worst_frame = 0.0;
      for (int n = 0; n < 500; ++n) {
        double frac[6] = {fmod(n * 0.6180339887, 1.0), fmod(n * 0.7548776662, 1.0),
                          fmod(n * 0.5698402910, 1.0), fmod(n * 0.8191725134, 1.0),
                          fmod(n * 0.6710436067, 1.0), fmod(n * 0.5497004779, 1.0)};
        double xn[6];
        for (int d = 0; d < cdim; ++d) {
          double scale = gc->is_hole && d == 0 ? len : 1.0;
          xn[d] = scale * (gc->lower[d] + frac[d] * (gc->upper[d] - gc->lower[d]));
        }
        for (int a = 0; a < vdim; ++a) {
          xn[cdim + a] = 6.0 * frac[3 + a] - 3.0;
        }
        double vierbein[9], gradient[27], vierbein_ref[9] = {0.0}, gradient_ref[27] = {0.0};
        gkyl_vlasov_chart_geom_eval_vierbein(0.0, xn, vierbein, &geom_ctx);
        gkyl_vlasov_chart_geom_eval_vierbein_gradient(0.0, xn, gradient, &geom_ctx);
        hand_vierbein(0.0, xn, vierbein_ref, &hand_ctx);
        hand_gradient(0.0, xn, gradient_ref, &hand_ctx);
        worst_vierbein = fmax(worst_vierbein, tuple_diff(vdim * vdim, vierbein, vierbein_ref));
        double vierbein_inv[9], vierbein_inv_ref[9] = {0.0};
        gkyl_vlasov_chart_geom_eval_vierbein_inv(0.0, xn, vierbein_inv, &geom_ctx);
        choose_vierbein_inv_preset_kern(gc->preset, vdim)(0.0, xn, vierbein_inv_ref, &hand_ctx);
        worst_vierbein =
          fmax(worst_vierbein, tuple_diff(vdim * vdim, vierbein_inv, vierbein_inv_ref));
        // The gradient over the size of the vierbein per unit length.
        double grad_diff = 0.0, vierbein_scale = 0.0;
        for (int k = 0; k < vdim * vdim * vdim; ++k) {
          grad_diff = fmax(grad_diff, fabs(gradient[k] - gradient_ref[k]));
        }
        for (int k = 0; k < vdim * vdim; ++k) {
          vierbein_scale = fmax(vierbein_scale, fabs(vierbein_ref[k]));
        }
        worst_gradient = fmax(worst_gradient, grad_diff * len / vierbein_scale);
        // The triad is upper triangular and, along the directions the grid does not carry, its
        // gradient is zero.
        for (int i = 0; i < vdim; ++i) {
          for (int a = 0; a < i; ++a) {
            TEST_CHECK(vierbein[i * vdim + a] == 0.0);
          }
        }
        // With three velocity directions the legs are those of the frame of the coordinate
        // directions of the fluid solvers.
        if (vdim == 3) {
          double h_ij[6];
          gkyl_vlasov_chart_geom_eval_h_ij(0.0, xn, h_ij, &geom_ctx);
          struct gkyl_gr_metric_point mp = {.lapse = 1.0};
          for (int i = 0, m = 0; i < 3; ++i) {
            for (int j = i; j < 3; ++j, ++m) {
              mp.metric[i][j] = mp.metric[j][i] = h_ij[m];
            }
          }
          const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
          struct gkyl_gr_face_frame frame;
          gkyl_gr_metric_point_face_frame(&mp, ex, ey, ez, &frame);
          const double *legs[3] = {frame.norm, frame.tau1, frame.tau2};
          for (int a = 0; a < 3; ++a) {
            worst_frame = fmax(worst_frame, tuple_diff(3, legs[a], &vierbein_inv[3 * a]));
          }
        }
        for (int k = vdim * vdim * cdim; k < vdim * vdim * vdim; ++k) {
          TEST_CHECK(gradient[k] == 0.0);
        }
        if (hand_hamil) {
          double hamil, hamil_ref, mom_sq = 0.0, lapse;
          gkyl_vlasov_chart_geom_eval_triad_gr_hamil(0.0, xn, &hamil, &geom_ctx);
          hand_hamil(0.0, xn, &hamil_ref, &hand_ctx);
          for (int a = 0; a < vdim; ++a) {
            mom_sq += xn[cdim + a] * xn[cdim + a];
          }
          gkyl_chart_eval_lapse(0.0, xn, &lapse, &geom_ctx.chart_ctx);
          worst_hamil = fmax(worst_hamil, fabs(hamil - hamil_ref) / (lapse * sqrt(1.0 + mom_sq)));
        }
      }
      TEST_CHECK(worst_vierbein < 2.0e-15);
      TEST_MSG("%s, hole %d: vierbein %g", gc->name, p, worst_vierbein);
      TEST_CHECK(worst_gradient < 5.0e-15);
      TEST_MSG("%s, hole %d: gradient of the vierbein %g", gc->name, p, worst_gradient);
      TEST_CHECK(worst_hamil < 5.0e-15);
      TEST_MSG("%s, hole %d: Hamiltonian %g", gc->name, p, worst_hamil);
      TEST_CHECK(worst_frame < 5.0e-15);
      TEST_MSG(
        "%s, hole %d: legs against the frame of the fluid solvers %g", gc->name, p, worst_frame
      );
      if (geom_ctx.chart_ctx.spacetime) {
        gkyl_gr_spacetime_release(geom_ctx.chart_ctx.spacetime);
      }
    }
  }
}

// Largest difference of two arrays over a range, over the largest magnitude of the second.
static double
array_diff(
  const struct gkyl_range *range, const struct gkyl_array *arr, const struct gkyl_array *ref
)
{
  double diff = 0.0, scale = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const double *vals = gkyl_array_cfetch(arr, loc), *vals_ref = gkyl_array_cfetch(ref, loc);
    for (int k = 0; k < (int)ref->ncomp; ++k) {
      diff = fmax(diff, fabs(vals[k] - vals_ref[k]));
      scale = fmax(scale, fabs(vals_ref[k]));
    }
  }
  return scale > 0.0 ? diff / scale : diff;
}

// What the triad solvers read, built from the chart and the spacetime and from the geometries
// written by hand: the Poisson tensor at the Gauss-Legendre nodes (polynomial order 1: the
// interior nodes and the face nodes), its expansion (serendipity order 2), and the expansion of
// the Hamiltonian in phase space (tensor hybrid order 1 and serendipity order 2).
static void
test_discrete(void)
{
  const int num_pt_indices[3] = {1, 6, 18};
  for (int c = 0; c < NUM_GEOM_CASES; ++c) {
    const struct geom_case *gc = &geom_cases[c];
    int cdim = gc->cdim, vdim = gc->vdim, pdim = cdim + vdim;
    for (int p = 0; p < (gc->is_hole ? 2 : 1); ++p) {
      struct triad_preset_ctx hand_ctx;
      struct gkyl_vlasov_chart_geom_ctx geom_ctx;
      make_contexts(gc, p, &hand_ctx, &geom_ctx);

      double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
      int cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM] = {0};
      for (int d = 0; d < pdim; ++d) {
        lower[d] = d < cdim ? gc->lower[d] : -3.0;
        upper[d] = d < cdim ? gc->upper[d] : 3.0;
        cells[d] = d < cdim ? 6 : 2;
        ghost[d] = d < cdim ? 1 : 0;
      }
      struct gkyl_rect_grid grid, conf_grid;
      gkyl_rect_grid_init(&grid, pdim, lower, upper, cells);
      gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, cells);
      struct gkyl_range conf_local, conf_local_ext, local, local_ext;
      gkyl_create_grid_ranges(&conf_grid, ghost, &conf_local_ext, &conf_local);
      gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

      struct gkyl_vlasov_triad_geom_inp inp_hand = {
        .use_vierbein = true,
        .eval_vierbein = choose_vierbein_kern(gc->preset, vdim),
        .eval_vierbein_gradient = choose_vierbein_gradient_kern(gc->preset, vdim),
        .eval_vierbein_ctx = &hand_ctx,
        .eval_vierbein_gradient_ctx = &hand_ctx,
      };
      struct gkyl_vlasov_triad_geom_inp inp_chart = {
        .use_vierbein = true,
        .eval_vierbein = gkyl_vlasov_chart_geom_eval_vierbein,
        .eval_vierbein_gradient = gkyl_vlasov_chart_geom_eval_vierbein_gradient,
        .eval_vierbein_ctx = &geom_ctx,
        .eval_vierbein_gradient_ctx = &geom_ctx,
      };

      // Expansion of the Poisson tensor (serendipity order 2).
      struct gkyl_basis basis, conf_basis;
      gkyl_cart_modal_serendip(&basis, pdim, 2);
      gkyl_cart_modal_serendip(&conf_basis, cdim, 2);
      int num_comp = conf_basis.num_basis * num_pt_indices[vdim - 1];
      struct gkyl_array *pt_hand = gkyl_array_new(GKYL_DOUBLE, num_comp, conf_local_ext.volume);
      struct gkyl_array *pt_chart = gkyl_array_new(GKYL_DOUBLE, num_comp, conf_local_ext.volume);
      gkyl_vlasov_triad_geom_new(
        &conf_grid, &conf_local, conf_basis, &grid, &local, basis, inp_hand, pt_hand
      );
      gkyl_vlasov_triad_geom_new(
        &conf_grid, &conf_local, conf_basis, &grid, &local, basis, inp_chart, pt_chart
      );
      double diff_modal = array_diff(&conf_local, pt_chart, pt_hand);
      TEST_CHECK(diff_modal < 1.0e-13);
      TEST_MSG("%s, hole %d: expansion of the Poisson tensor %g", gc->name, p, diff_modal);
      gkyl_array_release(pt_hand);
      gkyl_array_release(pt_chart);

      // Poisson tensor at the nodes (polynomial order 1, two or three velocity directions).
      if (vdim > 1) {
        int num_nodes = 1, num_face_nodes = 1;
        for (int d = 0; d < cdim; ++d) {
          num_nodes *= 2;
          num_face_nodes *= d > 0 ? 2 : 1;
        }
        int num_vol = num_nodes * num_pt_indices[vdim - 1];
        int num_surf = cdim * 2 * num_face_nodes * vdim;
        struct gkyl_array *vol_hand = gkyl_array_new(GKYL_DOUBLE, num_vol, conf_local_ext.volume);
        struct gkyl_array *vol_chart = gkyl_array_new(GKYL_DOUBLE, num_vol, conf_local_ext.volume);
        struct gkyl_array *surf_hand = gkyl_array_new(GKYL_DOUBLE, num_surf, conf_local_ext.volume);
        struct gkyl_array *surf_chart =
          gkyl_array_new(GKYL_DOUBLE, num_surf, conf_local_ext.volume);
        gkyl_vlasov_triad_geom_nodal_new(
          &conf_grid, &conf_local, vdim, inp_hand, vol_hand, surf_hand
        );
        gkyl_vlasov_triad_geom_nodal_new(
          &conf_grid, &conf_local, vdim, inp_chart, vol_chart, surf_chart
        );
        double diff_vol = array_diff(&conf_local, vol_chart, vol_hand);
        double diff_surf = array_diff(&conf_local, surf_chart, surf_hand);
        TEST_CHECK(diff_vol < 1.0e-13);
        TEST_MSG("%s, hole %d: Poisson tensor at the interior nodes %g", gc->name, p, diff_vol);
        TEST_CHECK(diff_surf < 1.0e-13);
        TEST_MSG("%s, hole %d: Poisson tensor at the face nodes %g", gc->name, p, diff_surf);
        gkyl_array_release(vol_hand);
        gkyl_array_release(vol_chart);
        gkyl_array_release(surf_hand);
        gkyl_array_release(surf_chart);
      }

      // Expansion of the Hamiltonian in phase space.
      if (gc->has_hamil) {
        for (int poly_order = 1; poly_order <= 2; ++poly_order) {
          struct gkyl_basis hamil_basis;
          if (poly_order == 1) {
            gkyl_cart_modal_tensor_hybrid(&hamil_basis, cdim, vdim);
          } else {
            gkyl_cart_modal_serendip(&hamil_basis, pdim, 2);
          }
          struct gkyl_array *hamil_hand =
            gkyl_array_new(GKYL_DOUBLE, hamil_basis.num_basis, local_ext.volume);
          struct gkyl_array *hamil_chart =
            gkyl_array_new(GKYL_DOUBLE, hamil_basis.num_basis, local_ext.volume);
          struct gkyl_eval_on_nodes *proj_hand = gkyl_eval_on_nodes_new(
            &grid, &hamil_basis, 1, choose_hamil_kern(gc->preset, cdim, vdim), &hand_ctx
          );
          struct gkyl_eval_on_nodes *proj_chart = gkyl_eval_on_nodes_new(
            &grid, &hamil_basis, 1, gkyl_vlasov_chart_geom_eval_triad_gr_hamil, &geom_ctx
          );
          gkyl_eval_on_nodes_advance(proj_hand, 0.0, &local, hamil_hand);
          gkyl_eval_on_nodes_advance(proj_chart, 0.0, &local, hamil_chart);
          double diff_hamil = array_diff(&local, hamil_chart, hamil_hand);
          TEST_CHECK(diff_hamil < 1.0e-13);
          TEST_MSG(
            "%s, hole %d: expansion of the Hamiltonian, order %d: %g", gc->name, p, poly_order,
            diff_hamil
          );
          gkyl_eval_on_nodes_release(proj_hand);
          gkyl_eval_on_nodes_release(proj_chart);
          gkyl_array_release(hamil_hand);
          gkyl_array_release(hamil_chart);
        }
      }
      if (geom_ctx.chart_ctx.spacetime) {
        gkyl_gr_spacetime_release(geom_ctx.chart_ctx.spacetime);
      }
    }
  }
}

// The metric, its inverse, the volume element and the Hamiltonian of the canonical
// Poisson-bracket solver against closed forms: the plane in polar coordinates (r, phi), space in
// the cylindrical chart in the order (r, phi, z), and the surface of the sphere of radius 2 in
// (theta, phi).
static void
test_canonical(void)
{
  struct gkyl_vlasov_chart_geom_ctx plane = {
    .chart_ctx = {.chart = GKYL_CHART_CYL, .ndim = 2, .coords = {0, 2}},
    .vdim = 2,
  };
  struct gkyl_vlasov_chart_geom_ctx space = {
    .chart_ctx = {.chart = GKYL_CHART_CYL, .ndim = 1, .coords = {0, 2}},
    .vdim = 3,
  };
  struct gkyl_vlasov_chart_geom_ctx sphere = {
    .chart_ctx =
      {
        .chart = GKYL_CHART_SPH,
        .ndim = 2,
        .coords = {1, 2},
        .is_held = {true, false, false},
        .held = {2.0, 0.0, 0.0},
      },
    .vdim = 2,
  };
  double worst = 0.0;
  for (int n = 0; n < 500; ++n) {
    double frac[5] = {
      fmod(n * 0.6180339887, 1.0), fmod(n * 0.7548776662, 1.0), fmod(n * 0.5698402910, 1.0),
      fmod(n * 0.8191725134, 1.0), fmod(n * 0.6710436067, 1.0)
    };
    double rad = 0.5 + 4.5 * frac[0], theta = 0.3 + 2.5 * frac[0], phi = 6.0 * frac[1];
    double mom[3] = {6.0 * frac[2] - 3.0, 6.0 * frac[3] - 3.0, 6.0 * frac[4] - 3.0};
    double sin_th = sin(theta);

    // Plane, polar coordinates.
    double xn_plane[4] = {rad, phi, mom[0], mom[1]}, vals[6], hamil;
    double h_plane[3] = {1.0, 0.0, rad * rad}, h_inv_plane[3] = {1.0, 0.0, 1.0 / (rad * rad)};
    gkyl_vlasov_chart_geom_eval_h_ij(0.0, xn_plane, vals, &plane);
    worst = fmax(worst, tuple_diff(3, vals, h_plane));
    gkyl_vlasov_chart_geom_eval_h_ij_inv(0.0, xn_plane, vals, &plane);
    worst = fmax(worst, tuple_diff(3, vals, h_inv_plane));
    gkyl_vlasov_chart_geom_eval_sqrt_det_h(0.0, xn_plane, vals, &plane);
    worst = fmax(worst, fabs(vals[0] - rad) / rad);
    gkyl_vlasov_chart_geom_eval_canonical_hamil(0.0, xn_plane, &hamil, &plane);
    double hamil_ref = 0.5 * mom[0] * mom[0] + 0.5 * mom[1] * mom[1] / (rad * rad);
    worst = fmax(worst, fabs(hamil - hamil_ref) / hamil_ref);

    // Space, cylindrical chart in the order (r, phi, z), on a grid of the radius.
    double xn_space[4] = {rad, mom[0], mom[1], mom[2]};
    double h_space[6] = {1.0, 0.0, 0.0, rad * rad, 0.0, 1.0};
    double h_inv_space[6] = {1.0, 0.0, 0.0, 1.0 / (rad * rad), 0.0, 1.0};
    gkyl_vlasov_chart_geom_eval_h_ij(0.0, xn_space, vals, &space);
    worst = fmax(worst, tuple_diff(6, vals, h_space));
    gkyl_vlasov_chart_geom_eval_h_ij_inv(0.0, xn_space, vals, &space);
    worst = fmax(worst, tuple_diff(6, vals, h_inv_space));
    gkyl_vlasov_chart_geom_eval_sqrt_det_h(0.0, xn_space, vals, &space);
    worst = fmax(worst, fabs(vals[0] - rad) / rad);
    gkyl_vlasov_chart_geom_eval_canonical_hamil(0.0, xn_space, &hamil, &space);
    hamil_ref = 0.5 * (mom[0] * mom[0] + mom[1] * mom[1] / (rad * rad) + mom[2] * mom[2]);
    worst = fmax(worst, fabs(hamil - hamil_ref) / hamil_ref);
    gkyl_vlasov_chart_geom_eval_canonical_gr_hamil(0.0, xn_space, &hamil, &space);
    worst = fmax(worst, fabs(hamil - sqrt(1.0 + 2.0 * hamil_ref)) / sqrt(1.0 + 2.0 * hamil_ref));

    // Surface of the sphere of radius 2.
    double xn_sphere[4] = {theta, phi, mom[0], mom[1]};
    double h_sphere[3] = {4.0, 0.0, 4.0 * sin_th * sin_th};
    double h_inv_sphere[3] = {0.25, 0.0, 0.25 / (sin_th * sin_th)};
    gkyl_vlasov_chart_geom_eval_h_ij(0.0, xn_sphere, vals, &sphere);
    worst = fmax(worst, tuple_diff(3, vals, h_sphere));
    gkyl_vlasov_chart_geom_eval_h_ij_inv(0.0, xn_sphere, vals, &sphere);
    worst = fmax(worst, tuple_diff(3, vals, h_inv_sphere));
    gkyl_vlasov_chart_geom_eval_sqrt_det_h(0.0, xn_sphere, vals, &sphere);
    worst = fmax(worst, fabs(vals[0] - 4.0 * sin_th) / (4.0 * sin_th));
    gkyl_vlasov_chart_geom_eval_canonical_hamil(0.0, xn_sphere, &hamil, &sphere);
    hamil_ref = 0.125 * (mom[0] * mom[0] + mom[1] * mom[1] / (sin_th * sin_th));
    worst = fmax(worst, fabs(hamil - hamil_ref) / hamil_ref);

    // Flat space: no shift.
    gkyl_vlasov_chart_geom_eval_shift_cov(0.0, xn_sphere, vals, &sphere);
    TEST_CHECK(vals[0] == 0.0 && vals[1] == 0.0);
    gkyl_vlasov_chart_geom_eval_shift_potential(0.0, xn_sphere, vals, &sphere);
    TEST_CHECK(vals[0] == 0.0);
    TEST_CHECK(gkyl_vlasov_chart_geom_shift_off_surface(&sphere, 0.0, xn_sphere) == 0.0);
  }
  TEST_CHECK(worst < 1.0e-14);
  TEST_MSG("canonical geometry against the closed forms: %g", worst);
}

// A frame that turns at the angular velocity omega: on the unit sphere in (theta, phi) the
// shift is beta^phi = omega, the Hamiltonian of the canonical Poisson-bracket solver is
// (p_theta^2 + p_phi^2 / sin^2(theta)) / 2 - omega p_phi, the covariant shift is
// (0, omega sin^2(theta)) and the potential of the shift -omega^2 sin^2(theta) / 2; in the plane
// in polar coordinates (r, phi) the same shift along phi, with the covariant shift omega r^2.
static void
test_rotating_frame(void)
{
  double omega = 0.7;
  struct gkyl_vlasov_chart_geom_ctx sphere = {
    .chart_ctx =
      {
        .chart = GKYL_CHART_SPH,
        .ndim = 2,
        .coords = {1, 2},
        .is_held = {true, false, false},
        .held = {1.0, 0.0, 0.0},
        .frame_rotation = omega,
      },
    .vdim = 2,
  };
  struct gkyl_vlasov_chart_geom_ctx plane = {
    .chart_ctx = {.chart = GKYL_CHART_CYL, .ndim = 2, .coords = {0, 2}, .frame_rotation = omega},
    .vdim = 2,
  };
  double worst = 0.0;
  for (int n = 0; n < 500; ++n) {
    double frac[4] = {
      fmod(n * 0.6180339887, 1.0), fmod(n * 0.7548776662, 1.0), fmod(n * 0.5698402910, 1.0),
      fmod(n * 0.8191725134, 1.0)
    };
    double theta = 0.3 + 2.5 * frac[0], phi = 6.0 * frac[1], rad = 0.5 + 4.5 * frac[0];
    double mom[2] = {6.0 * frac[2] - 3.0, 6.0 * frac[3] - 3.0};
    double sin_sq = sin(theta) * sin(theta);
    double xn[4] = {theta, phi, mom[0], mom[1]}, vals[3], hamil;
    gkyl_chart_eval_shift(0.0, xn, vals, &sphere.chart_ctx);
    worst = fmax(worst, fabs(vals[0]) + fabs(vals[1] - omega) + fabs(vals[2]));
    gkyl_vlasov_chart_geom_eval_canonical_hamil(0.0, xn, &hamil, &sphere);
    double hamil_ref = 0.5 * mom[0] * mom[0] + 0.5 * mom[1] * mom[1] / sin_sq - omega * mom[1];
    worst = fmax(
      worst, fabs(hamil - hamil_ref) / (0.5 * mom[0] * mom[0] + 0.5 * mom[1] * mom[1] / sin_sq)
    );
    gkyl_vlasov_chart_geom_eval_shift_cov(0.0, xn, vals, &sphere);
    worst = fmax(worst, fabs(vals[0]) + fabs(vals[1] - omega * sin_sq));
    gkyl_vlasov_chart_geom_eval_shift_potential(0.0, xn, vals, &sphere);
    worst = fmax(worst, fabs(vals[0] + 0.5 * omega * omega * sin_sq));
    TEST_CHECK(gkyl_vlasov_chart_geom_shift_off_surface(&sphere, 0.0, xn) < 1.0e-15);
    TEST_CHECK(gkyl_chart_symmetry_error_dirs(&sphere.chart_ctx, 2, 0.0, xn) == 0.0);

    double xn_plane[4] = {rad, phi, mom[0], mom[1]};
    gkyl_chart_eval_shift(0.0, xn_plane, vals, &plane.chart_ctx);
    worst = fmax(worst, fabs(vals[0]) + fabs(vals[1] - omega) + fabs(vals[2]));
    gkyl_vlasov_chart_geom_eval_shift_cov(0.0, xn_plane, vals, &plane);
    worst = fmax(worst, (fabs(vals[0]) + fabs(vals[1] - omega * rad * rad)) / (rad * rad));
  }
  TEST_CHECK(worst < 1.0e-14);
  TEST_MSG("rotating frame against the closed forms: %g", worst);
}

// Shear of the plane, x = z1, y = z2 + amp cos(pi z1).
static void
shear_map(double t, const double *xc, double *xp, void *ctx)
{
  double amp = *(const double *)ctx;
  xp[0] = xc[0];
  xp[1] = xc[1] + amp * cos(M_PI * xc[0]);
}

// Largest difference of the metric, its inverse, the volume element and the Hamiltonian of the
// canonical Poisson-bracket solver on the sheared grid with num_cells cells along z1 from the
// closed forms h = [[1 + s^2, s], [s, 1]], h^-1 = [[1, -s], [-s, 1 + s^2]], sqrt(det) = 1,
// s = -amp pi sin(pi z1), at points of every cell.
static double
shear_error(int num_cells, double amp)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, (double[]){-1.0, 0.0}, (double[]){1.0, 1.0}, (int[]){num_cells, 2});
  struct gkyl_vlasov_chart_geom_ctx geom_ctx = {
    .chart_ctx = {.chart = GKYL_CHART_CART, .ndim = 2},
    .vdim = 2,
    .map_grid = &grid,
    .mapc2p = shear_map,
    .mapc2p_ctx = &amp,
  };
  double worst = 0.0;
  for (int n = 0; n < 40 * num_cells; ++n) {
    double xn[4] = {
      -1.0 + 2.0 * fmod(n * 0.6180339887, 1.0), fmod(n * 0.7548776662, 1.0),
      6.0 * fmod(n * 0.5698402910, 1.0) - 3.0, 6.0 * fmod(n * 0.8191725134, 1.0) - 3.0
    };
    double slope = -amp * M_PI * sin(M_PI * xn[0]), vals[3], hamil;
    double h_ref[3] = {1.0 + slope * slope, slope, 1.0};
    double h_inv_ref[3] = {1.0, -slope, 1.0 + slope * slope};
    gkyl_vlasov_chart_geom_eval_h_ij(0.0, xn, vals, &geom_ctx);
    worst = fmax(worst, tuple_diff(3, vals, h_ref));
    gkyl_vlasov_chart_geom_eval_h_ij_inv(0.0, xn, vals, &geom_ctx);
    worst = fmax(worst, tuple_diff(3, vals, h_inv_ref));
    gkyl_vlasov_chart_geom_eval_sqrt_det_h(0.0, xn, vals, &geom_ctx);
    worst = fmax(worst, fabs(vals[0] - 1.0));
    gkyl_vlasov_chart_geom_eval_canonical_hamil(0.0, xn, &hamil, &geom_ctx);
    double hamil_ref =
      0.5 * xn[2] * xn[2] - slope * xn[2] * xn[3] + 0.5 * (1.0 + slope * slope) * xn[3] * xn[3];
    worst = fmax(worst, fabs(hamil - hamil_ref) / (0.5 * (xn[2] * xn[2] + xn[3] * xn[3])));
  }
  return worst;
}

// A grid mapped by mapc2p: the canonical geometry in the computational basis converges to the
// closed forms of the map at the order of the tangents of its cubic interpolant.
static void
test_mapped(void)
{
  double err_coarse = shear_error(16, 0.2), err_fine = shear_error(32, 0.2);
  double order = log2(err_coarse / err_fine);
  TEST_CHECK(err_fine < 1.0e-4);
  TEST_CHECK(order > 2.8);
  TEST_MSG(
    "sheared grid: errors %g (16 cells), %g (32 cells), order %g", err_coarse, err_fine, order
  );
}

// Linear shear of the plane, x = z1, y = z2 + slope z1.
static void
linear_shear_map(double t, const double *xc, double *xp, void *ctx)
{
  double slope = *(const double *)ctx;
  xp[0] = xc[0];
  xp[1] = xc[1] + slope * xc[0];
}

// The measure of how far the reversal of the momentum normal to a wall is from the reflection of a
// wall at rest in the coordinates: the plane in polar coordinates in a rotating frame (0 for a wall
// of constant radius, 1 for one of constant angle), a black hole in the coordinates (r, theta, phi)
// with and without spin, and a sheared grid (the sine of the shear, for both directions). Where
// the measure is zero the reversal conserves the Hamiltonian.
static void
test_wall_mixing(void)
{
  struct gkyl_vlasov_chart_geom_ctx plane = {
    .chart_ctx = {.chart = GKYL_CHART_CYL, .ndim = 2, .coords = {0, 2}, .frame_rotation = 0.7},
    .vdim = 2,
  };
  double slope = 0.3, sin_shear = slope / sqrt(1.0 + slope * slope);
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, (double[]){-1.0, 0.0}, (double[]){1.0, 1.0}, (int[]){8, 2});
  struct gkyl_vlasov_chart_geom_ctx shear = {
    .chart_ctx = {.chart = GKYL_CHART_CART, .ndim = 2},
    .vdim = 2,
    .map_grid = &grid,
    .mapc2p = linear_shear_map,
    .mapc2p_ctx = &slope,
  };
  double worst = 0.0;
  for (int n = 0; n < 100; ++n) {
    double frac[2] = {fmod(n * 0.6180339887, 1.0), fmod(n * 0.7548776662, 1.0)};
    double xn_plane[2] = {0.5 + 4.5 * frac[0], 6.0 * frac[1]};
    worst = fmax(worst, gkyl_vlasov_chart_geom_wall_mixing(&plane, 0, 0.0, xn_plane));
    worst = fmax(worst, fabs(gkyl_vlasov_chart_geom_wall_mixing(&plane, 1, 0.0, xn_plane) - 1.0));
    double xn_shear[2] = {-1.0 + 2.0 * frac[0], frac[1]};
    for (int d = 0; d < 2; ++d) {
      double mixing = gkyl_vlasov_chart_geom_wall_mixing(&shear, d, 0.0, xn_shear);
      worst = fmax(worst, fabs(mixing - sin_shear));
    }
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("rotating frame and sheared grid: %g", worst);

  for (int p = 0; p < 2; ++p) {
    double mass = hole_params[p][0], kerr_a = hole_params[p][1];
    struct gkyl_gr_spacetime *spacetime =
      gkyl_gr_blackhole_new(false, mass, kerr_a / mass, 0.0, 0.0, 0.0);
    struct gkyl_vlasov_chart_geom_ctx hole = {
      .chart_ctx =
        {.chart = GKYL_CHART_SPHEROIDAL, .chart_param = kerr_a, .ndim = 2, .spacetime = spacetime},
      .vdim = 3,
    };
    double worst_mixing = 0.0, worst_hamil = 0.0;
    for (int n = 0; n < 500; ++n) {
      double frac[5] = {
        fmod(n * 0.6180339887, 1.0), fmod(n * 0.7548776662, 1.0), fmod(n * 0.5698402910, 1.0),
        fmod(n * 0.8191725134, 1.0), fmod(n * 0.6710436067, 1.0)
      };
      double xn[5] = {
        2.5 + 7.5 * frac[0], 0.3 + 2.5 * frac[1], 6.0 * frac[2] - 3.0, 6.0 * frac[3] - 3.0,
        6.0 * frac[4] - 3.0
      };
      // The shift is radial and the radius and phi are oblique with spin. The cosine of the angle
      // between the normals of their surfaces is that between their tangents in the plane of the
      // two.
      double h_ij[6];
      gkyl_vlasov_chart_geom_eval_h_ij(0.0, xn, h_ij, &hole);
      double cos_rphi = fabs(h_ij[2]) / sqrt(h_ij[0] * h_ij[5]);
      double ref[3] = {fmax(cos_rphi, sqrt(1.0 - cos_rphi * cos_rphi)), 0.0, cos_rphi};
      for (int d = 0; d < 3; ++d) {
        double mixing = gkyl_vlasov_chart_geom_wall_mixing(&hole, d, 0.0, xn);
        worst_mixing = fmax(worst_mixing, fabs(mixing - ref[d]));
      }
      TEST_CHECK(kerr_a > 0.0 ? cos_rphi > 1.0e-3 : cos_rphi < 1.0e-14);
      // A wall of constant theta.
      double hamil, hamil_rev;
      gkyl_vlasov_chart_geom_eval_canonical_gr_hamil(0.0, xn, &hamil, &hole);
      xn[3] = -xn[3];
      gkyl_vlasov_chart_geom_eval_canonical_gr_hamil(0.0, xn, &hamil_rev, &hole);
      worst_hamil = fmax(worst_hamil, fabs(hamil_rev - hamil));
    }
    TEST_CHECK(worst_mixing < 1.0e-14);
    TEST_MSG("hole %d: mixing %g", p, worst_mixing);
    TEST_CHECK(worst_hamil < 1.0e-14);
    TEST_MSG("hole %d: Hamiltonian of the reversed momentum %g", p, worst_hamil);
    gkyl_gr_spacetime_release(spacetime);
  }
}

// Functions of a stationary state for the triad solver against two references: the distribution
// of the ring of orbits of rt_triad_gr_coord_ks_ring_orbits_1x2v (rows [r, p_r, p_phi, f], printed
// with 17
// digits from a function of its own) and an independent table of Michel's flow of a Juttner gas
// with sonic radius 8 M (rows [r, n, T, W v^r], 7 digits).
static void
test_stationary(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.0, 0.0, 0.0, 0.0);

  // Ring orbits: directions (r, phi) of the spheroidal chart.
  struct gkyl_vlasov_chart_geom_ctx geom_ring = {
    .chart_ctx =
      {.chart = GKYL_CHART_SPHEROIDAL, .ndim = 1, .spacetime = spacetime, .coords = {0, 2}},
    .vdim = 2,
  };
  struct gkyl_gr_stationary *ring = gkyl_gr_stationary_new(&(struct gkyl_gr_stationary_inp){
    .id = GKYL_GR_STATIONARY_RING_ORBITS,
    .chart_ctx = geom_ring.chart_ctx,
    .mass = 1.0,
    .ring_dens = 1.0,
    .ring_radius = 10.0,
    .ring_temp = 1.0e-3,
    .ring_width = 0.1,
  });
  struct gkyl_vlasov_chart_geom_stationary_ctx ctx_ring = {
    .geom_ctx = &geom_ring,
    .stationary = ring,
    .mass = 1.0,
  };
  double rows_ring[4][4] = {
    {10.0, 0.10000000000000001, 0.35999999999999999, 0.0029541879010086896},
    {8.0, 0.29999999999999999, 0.45000000000000001, 1.5649819262754354},
    {13.0, 0.050000000000000003, 0.28000000000000003, 0.00041930390146848953},
    {6.0, 0.02, 0.5, 0.0}
  };
  double worst = 0.0;
  for (int n = 0; n < 4; ++n) {
    double distf;
    gkyl_vlasov_chart_geom_eval_triad_gr_stationary_distf(0.0, rows_ring[n], &distf, &ctx_ring);
    worst = fmax(worst, fabs(distf - rows_ring[n][3]) / fmax(rows_ring[n][3], 1.0e-300));
  }
  TEST_CHECK(worst < 1.0e-11);
  TEST_MSG("distribution against rt_triad_gr_coord_ks_ring_orbits_1x2v: %g", worst);
  gkyl_gr_stationary_release(ring);

  // Ring orbits of a hole of spin 0.9, where r and phi are not orthogonal: the distribution
  // against sqrt(h) F(E, L) with E and L from the covariant momenta p_i = e_i^a p_a, the energy of
  // the metric point and L = p_phi.
  struct gkyl_gr_spacetime *kerr = gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.0, 0.0, 0.0);
  struct gkyl_vlasov_chart_geom_ctx geom_kerr = {
    .chart_ctx =
      {
        .chart = GKYL_CHART_SPHEROIDAL,
        .chart_param = 0.9,
        .ndim = 1,
        .spacetime = kerr,
        .coords = {0, 2},
      },
    .vdim = 2,
  };
  struct gkyl_gr_stationary *ring_kerr = gkyl_gr_stationary_new(&(struct gkyl_gr_stationary_inp){
    .id = GKYL_GR_STATIONARY_RING_ORBITS,
    .chart_ctx = geom_kerr.chart_ctx,
    .mass = 1.0,
    .ring_dens = 1.0,
    .ring_radius = 8.0,
    .ring_temp = 1.0e-2,
    .ring_width = 0.3,
  });
  struct gkyl_vlasov_chart_geom_stationary_ctx ctx_kerr = {
    .geom_ctx = &geom_kerr,
    .stationary = ring_kerr,
    .mass = 1.0,
  };
  worst = 0.0;
  for (int n = 0; n < 20; ++n) {
    double xn[3] = {
      5.0 + 6.0 * fmod(n * 0.6180339887, 1.0), -0.2 + 0.4 * fmod(n * 0.7548776662, 1.0),
      0.5 + 0.3 * fmod(n * 0.5698402910, 1.0)
    };
    double distf, vierb[4], inv[3][3];
    struct gkyl_gr_metric_point mp;
    gkyl_vlasov_chart_geom_eval_triad_gr_stationary_distf(0.0, xn, &distf, &ctx_kerr);
    gkyl_vlasov_chart_geom_eval_vierbein(0.0, xn, vierb, &geom_kerr);
    gkyl_chart_metric_point_dirs(&geom_kerr.chart_ctx, 0.0, xn, &mp);
    gkyl_gr_metric_point_inv(&mp, inv);
    double pcov[3] = {vierb[0] * xn[1] + vierb[1] * xn[2], vierb[2] * xn[1] + vierb[3] * xn[2], 0.0};
    double energy = gkyl_gr_metric_point_energy(&mp, inv, 1.0, pcov);
    double sqrt_det = sqrt(mp.metric[0][0] * mp.metric[1][1] - mp.metric[0][1] * mp.metric[0][1]);
    double ref = sqrt_det * gkyl_gr_stationary_distf(ring_kerr, energy, pcov[1]);
    worst = fmax(worst, fabs(distf / ref - 1.0));
    TEST_CHECK(ref > 0.0 && fabs(mp.metric[0][1]) > 0.1);
  }
  TEST_CHECK(worst < 1.0e-11);
  TEST_MSG("distribution on a hole with spin against its covariant form: %g", worst);
  gkyl_gr_stationary_release(ring_kerr);
  gkyl_gr_spacetime_release(kerr);

  // Michel flow of the Juttner gas: directions (r, theta, phi), sonic radius 8 M with unit
  // density there. The input gives sqrt(h) n with sqrt(h) = r sqrt(r^2 + 2 M r).
  struct gkyl_vlasov_chart_geom_ctx geom_michel = {
    .chart_ctx = {.chart = GKYL_CHART_SPHEROIDAL, .ndim = 1, .spacetime = spacetime},
    .vdim = 3,
  };
  struct gkyl_gr_stationary *michel = gkyl_gr_stationary_new(&(struct gkyl_gr_stationary_inp){
    .id = GKYL_GR_STATIONARY_MICHEL,
    .chart_ctx = geom_michel.chart_ctx,
    .eos = GKYL_GR_STATIONARY_EOS_SYNGE,
    .mass = 1.0,
    .ref_dens = 1.0,
    .sonic_radius = 8.0,
  });
  struct gkyl_vlasov_chart_geom_stationary_ctx ctx_michel = {
    .geom_ctx = &geom_michel,
    .stationary = michel,
    .mass = 1.0,
  };
  double rows_michel[5][4] = {
    {1.8, 6.164246e+00, 1.512292e-01, -5.141481e-02},
    {5.0, 1.716494e+00, 7.566677e-02, -4.083238e-02},
    {8.0, 1.000000e+00, 5.527834e-02, -2.940047e-02},
    {12.0, 6.477272e-01, 4.261795e-02, -1.858890e-02},
    {15.0, 5.177441e-01, 3.717951e-02, -1.287373e-02}
  };
  worst = 0.0;
  for (int n = 0; n < 5; ++n) {
    double rad = rows_michel[n][0], dens, temp, drift[3];
    gkyl_vlasov_chart_geom_eval_triad_gr_stationary_density(0.0, &rad, &dens, &ctx_michel);
    gkyl_vlasov_chart_geom_eval_triad_gr_stationary_temp(0.0, &rad, &temp, &ctx_michel);
    gkyl_vlasov_chart_geom_eval_triad_gr_stationary_drift(0.0, &rad, drift, &ctx_michel);
    worst = fmax(worst, fabs(dens / (rad * sqrt(rad * rad + 2.0 * rad) * rows_michel[n][1]) - 1.0));
    worst = fmax(worst, fabs(temp / rows_michel[n][2] - 1.0));
    worst = fmax(worst, fabs(drift[0] / rows_michel[n][3] - 1.0));
    TEST_CHECK(fabs(drift[1]) < 1.0e-15 && fabs(drift[2]) < 1.0e-15);
  }
  TEST_CHECK(worst < 1.0e-6);
  TEST_MSG("density, temperature and drift against the table of Michel's flow: %g", worst);
  gkyl_gr_stationary_release(michel);
  gkyl_gr_spacetime_release(spacetime);

  // Tolman gas of particles of mass 0.7 in Boyer-Lindquist coordinates, where the distribution
  // depends on the size of the momentum only: its integral over the momenta of the solver,
  // 4 pi int u^2 f du, is the density of the solver, sqrt(h) times the number density.
  double mass = 0.7;
  spacetime = gkyl_gr_boyer_lindquist_new(false, 1.0, 0.0, 0.0, 0.0, 0.0);
  struct gkyl_vlasov_chart_geom_ctx geom_tolman = {
    .chart_ctx = {.chart = GKYL_CHART_SPH, .ndim = 1, .spacetime = spacetime},
    .vdim = 3,
  };
  struct gkyl_gr_stationary *tolman = gkyl_gr_stationary_new(&(struct gkyl_gr_stationary_inp){
    .id = GKYL_GR_STATIONARY_TOLMAN,
    .chart_ctx = geom_tolman.chart_ctx,
    .eos = GKYL_GR_STATIONARY_EOS_SYNGE,
    .mass = mass,
    .ref_point = {8.0},
    .ref_dens = 1.3,
    .ref_pres = 0.26,
  });
  struct gkyl_vlasov_chart_geom_stationary_ctx ctx_tolman = {
    .geom_ctx = &geom_tolman,
    .stationary = tolman,
    .mass = mass,
  };
  worst = 0.0;
  for (int n = 0; n < 10; ++n) {
    double rad = 3.0 + n, dens, sum = 0.0, step = 0.02;
    gkyl_vlasov_chart_geom_eval_triad_gr_stationary_density(0.0, &rad, &dens, &ctx_tolman);
    // u = sinh(s): the trapezoidal rule converges geometrically.
    for (int k = 1; k < 2000; ++k) {
      double xn[4] = {rad, sinh(k * step), 0.0, 0.0}, distf;
      gkyl_vlasov_chart_geom_eval_triad_gr_stationary_distf(0.0, xn, &distf, &ctx_tolman);
      sum += step * 4.0 * M_PI * xn[1] * xn[1] * cosh(k * step) * distf;
    }
    worst = fmax(worst, fabs(sum / dens - 1.0));
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("integral of the Tolman distribution against the density: %g", worst);
  gkyl_gr_stationary_release(tolman);
  gkyl_gr_spacetime_release(spacetime);
}

TEST_LIST = {{"pointwise", test_pointwise},   {"discrete", test_discrete},
             {"canonical", test_canonical},   {"rotating_frame", test_rotating_frame},
             {"mapped", test_mapped},         {"wall_mixing", test_wall_mixing},
             {"stationary", test_stationary}, {NULL, NULL}};

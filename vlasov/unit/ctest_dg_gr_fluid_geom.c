// Tests of the geometry of the DG GR fluids: the metric at the interior Gauss-Legendre nodes in
// the node order of gkyl_dg_conf_nodal, the frames of the interior and surface nodes and of the
// cell centers against the metric of the spacetime at the same points, and the flat triples with
// the identity metric.
#include <acutest.h>

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_dg_gr_fluid_geom.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>

// Geometry arrays of a spacetime on a grid.
struct geom_test {
  int cdim;
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_wave_geom *geom;
  struct gkyl_gr_spacetime *spacetime;
  struct gkyl_array *node_geom, *face_frame, *center_frame;
};

static struct geom_test
geom_test_new(int cdim, bool is_curved)
{
  struct geom_test gt = {.cdim = cdim};
  gkyl_cart_modal_serendip(&gt.basis, cdim, 1);
  int cells[3] = {4, 3, 2};
  double lower[3] = {1.3, 0.4, -0.5}, upper[3] = {3.3, 1.3, 0.3};
  gkyl_rect_grid_init(&gt.grid, cdim, lower, upper, cells);
  int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(&gt.grid, ghost, &gt.local_ext, &gt.local);
  gt.geom = gkyl_wave_geom_new(&gt.grid, &gt.local_ext, NULL, NULL, false);
  gt.spacetime = is_curved ? gkyl_gr_blackhole_new(false, 1.0, 0.5, 0.0, 0.0, 0.0) :
                             gkyl_gr_minkowski_new(false);
  struct gkyl_dg_gr_fluid_geom *sampler =
    gkyl_dg_gr_fluid_geom_inew(&(struct gkyl_dg_gr_fluid_geom_inp){
      .grid = &gt.grid,
      .cbasis = &gt.basis,
      .spacetime = gt.spacetime,
      .geom = gt.geom,
    });
  gt.node_geom =
    gkyl_array_new(GKYL_USER, gkyl_dg_gr_fluid_geom_node_size(&gt.basis), gt.local_ext.volume);
  gt.face_frame =
    gkyl_array_new(GKYL_USER, gkyl_dg_gr_fluid_geom_face_size(&gt.basis), gt.local_ext.volume);
  gt.center_frame =
    gkyl_array_new(GKYL_USER, gkyl_dg_gr_fluid_geom_center_size(&gt.basis), gt.local_ext.volume);
  gkyl_dg_gr_fluid_geom_advance(
    sampler, 0.0, &gt.local_ext, gt.node_geom, gt.face_frame, gt.center_frame
  );
  gkyl_dg_gr_fluid_geom_release(sampler);
  return gt;
}

static void
geom_test_release(struct geom_test *gt)
{
  gkyl_array_release(gt->node_geom);
  gkyl_array_release(gt->face_frame);
  gkyl_array_release(gt->center_frame);
  gkyl_gr_spacetime_release(gt->spacetime);
  gkyl_wave_geom_release(gt->geom);
}

// Largest departure from orthonormality of a frame in a metric, and of its lenr and its shift
// from alpha sqrt(gamma^dd) and beta^d for the face of direction dir.
static double
frame_error(const struct gkyl_gr_metric_point *mp, const struct gkyl_gr_face_frame *frame, int dir)
{
  const double *legs[3] = {frame->norm, frame->tau1, frame->tau2};
  double inv[3][3], err = 0.0;
  gkyl_gr_metric_point_inv(mp, inv);
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      double dot = 0.0;
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          dot += mp->metric[i][j] * legs[a][i] * legs[b][j];
        }
      }
      err = fmax(err, fabs(dot - (a == b ? 1.0 : 0.0)));
    }
  }
  // The normal is along gamma^{dir,i}.
  for (int i = 0; i < 3; ++i) {
    err = fmax(err, fabs(frame->norm[i] - inv[dir][i] / sqrt(inv[dir][dir])));
  }
  err = fmax(err, fabs(frame->lenr - mp->lapse * sqrt(inv[dir][dir])));
  err = fmax(err, fabs(frame->shift[0] - mp->shift[dir]));
  return err;
}

// Kerr spacetime: the stored metric and frames against the spacetime at the nodes, in the
// row-major order of the nodes (the last direction fastest), which is the order of the node
// values of gkyl_dg_conf_nodal. The stored gradient is that of the slab (no derivatives along the
// coordinates the grid does not have).
static void
test_curved(int cdim)
{
  struct geom_test gt = geom_test_new(cdim, true);
  int nn = 1 << cdim, nsurf = 1 << (cdim - 1);
  double worst_metric = 0.0, worst_frame = 0.0, worst_face = 0.0, worst_center = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &gt.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&gt.local_ext, iter.idx);
    const struct gkyl_gr_node_geom *node = gkyl_array_cfetch(gt.node_geom, loc);
    const struct gkyl_gr_face_frame *frame = gkyl_array_cfetch(gt.face_frame, loc);
    double xc[3] = {0.0, 0.0, 0.0};
    gkyl_rect_grid_cell_center(&gt.grid, iter.idx, xc);

    for (int n = 0; n < nn; ++n) {
      double xp[3] = {0.0, 0.0, 0.0};
      for (int d = 0; d < cdim; ++d) {
        double z = (n >> (cdim - 1 - d)) & 1 ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
        xp[d] = xc[d] + 0.5 * gt.grid.dx[d] * z;
      }
      struct gkyl_gr_metric_point mp;
      gkyl_gr_spacetime_metric_point(gt.spacetime, 0.0, xp[0], xp[1], xp[2], &mp);
      gkyl_gr_metric_point_slab(cdim, &mp);
      const double *stored = (const double *)&node[n].metric, *ref = (const double *)&mp;
      for (int i = 0; i < (int)(sizeof(mp) / sizeof(double)); ++i) {
        worst_metric = fmax(worst_metric, fabs(stored[i] - ref[i]));
      }
      worst_frame = fmax(worst_frame, frame_error(&mp, &node[n].frame, 0));
    }

    for (int dir = 0; dir < cdim; ++dir) {
      for (int n = 0; n < nsurf; ++n) {
        double xp[3] = {0.0, 0.0, 0.0};
        int bit = cdim - 2;
        for (int d = 0; d < cdim; ++d) {
          double z = -1.0;
          if (d != dir) {
            z = (n >> bit) & 1 ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
            bit -= 1;
          }
          xp[d] = xc[d] + 0.5 * gt.grid.dx[d] * z;
        }
        struct gkyl_gr_metric_point mp;
        gkyl_gr_spacetime_metric_point(gt.spacetime, 0.0, xp[0], xp[1], xp[2], &mp);
        worst_face = fmax(worst_face, frame_error(&mp, &frame[dir * nsurf + n], dir));
      }
    }

    const struct gkyl_gr_face_frame *center = gkyl_array_cfetch(gt.center_frame, loc);
    struct gkyl_gr_metric_point mpc;
    gkyl_gr_spacetime_metric_point(gt.spacetime, 0.0, xc[0], xc[1], xc[2], &mpc);
    for (int dir = 0; dir < cdim; ++dir) {
      worst_center = fmax(worst_center, frame_error(&mpc, &center[dir], dir));
    }
  }
  TEST_CHECK(worst_metric < 1.0e-14);
  TEST_MSG("metric at the interior nodes: %g", worst_metric);
  TEST_CHECK(worst_frame < 1.0e-13);
  TEST_MSG("frames of the interior nodes: %g", worst_frame);
  TEST_CHECK(worst_face < 1.0e-13);
  TEST_MSG("frames of the surface nodes: %g", worst_face);
  TEST_CHECK(worst_center < 1.0e-13);
  TEST_MSG("frames of the cell centers: %g", worst_center);
  geom_test_release(&gt);
}

// The node order is that of gkyl_dg_conf_nodal: the node values of the expansion of a linear
// function of the coordinates are its values at the nodes whose metric is stored. On the x axis
// of a Schwarzschild hole the stored lapse identifies the node.
static void
test_node_order(void)
{
  struct geom_test gt = geom_test_new(1, true);
  int idx[1] = {2};
  double xc[1], f[2], fn[2];
  gkyl_rect_grid_cell_center(&gt.grid, idx, xc);
  // Expansion of x in the cell.
  f[0] = xc[0] * sqrt(2.0);
  f[1] = 0.5 * gt.grid.dx[0] * sqrt(2.0 / 3.0);
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(f, fn);
  const struct gkyl_gr_node_geom *node =
    gkyl_array_cfetch(gt.node_geom, gkyl_range_idx(&gt.local_ext, idx));
  for (int n = 0; n < 2; ++n) {
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(gt.spacetime, 0.0, fn[n], 0.0, 0.0, &mp);
    TEST_CHECK(fabs(node[n].metric.lapse - mp.lapse) < 1.0e-14);
  }
  TEST_CHECK(fn[0] < fn[1]);
  geom_test_release(&gt);
}

// Identity metric: the frames (of the interior and surface nodes and of the cell centers) are the
// flat triples of the wave geometry with lenr 1 and no shift, to the last bit in 1x and 2x. In 3x
// the flat normals of the wave geometry are unit vectors only to round-off, and the frame
// normalises them, so the frames agree to round-off there.
static void
test_flat(int cdim)
{
  struct geom_test gt = geom_test_new(cdim, false);
  int nn = 1 << cdim, nsurf = 1 << (cdim - 1);
  double tol = cdim < 3 ? 0.0 : 4.0e-16;
  bool is_same = true;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &gt.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&gt.local_ext, iter.idx);
    const struct gkyl_gr_node_geom *node = gkyl_array_cfetch(gt.node_geom, loc);
    const struct gkyl_gr_face_frame *frame = gkyl_array_cfetch(gt.face_frame, loc);
    const struct gkyl_gr_face_frame *center = gkyl_array_cfetch(gt.center_frame, loc);
    const struct gkyl_wave_cell_geom *flat = gkyl_wave_geom_get(gt.geom, iter.idx);
    for (int n = 0; n < nn; ++n) {
      for (int i = 0; i < 3; ++i) {
        is_same = is_same && node[n].frame.norm[i] == (i == 0 ? 1.0 : 0.0) &&
                  node[n].frame.tau1[i] == (i == 1 ? 1.0 : 0.0) &&
                  node[n].frame.tau2[i] == (i == 2 ? 1.0 : 0.0);
      }
    }
    for (int dir = 0; dir < cdim; ++dir) {
      for (int n = 0; n < nsurf; ++n) {
        const struct gkyl_gr_face_frame *fr = &frame[dir * nsurf + n];
        for (int i = 0; i < 3; ++i) {
          is_same = is_same && fabs(fr->norm[i] - flat->norm[dir][i]) <= tol &&
                    fabs(fr->tau1[i] - flat->tau1[dir][i]) <= tol &&
                    fabs(fr->tau2[i] - flat->tau2[dir][i]) <= tol && fr->shift[i] == 0.0;
        }
        is_same = is_same && fabs(fr->lenr - 1.0) <= tol;
      }
      const struct gkyl_gr_face_frame *fc = &center[dir];
      for (int i = 0; i < 3; ++i) {
        is_same = is_same && fabs(fc->norm[i] - flat->norm[dir][i]) <= tol &&
                  fabs(fc->tau1[i] - flat->tau1[dir][i]) <= tol &&
                  fabs(fc->tau2[i] - flat->tau2[dir][i]) <= tol && fc->shift[i] == 0.0;
      }
      is_same = is_same && fabs(fc->lenr - 1.0) <= tol;
    }
  }
  TEST_CHECK(is_same);
  geom_test_release(&gt);
}

void
test_curved_1x(void)
{
  test_curved(1);
}
void
test_curved_2x(void)
{
  test_curved(2);
}
void
test_curved_3x(void)
{
  test_curved(3);
}
void
test_flat_1x(void)
{
  test_flat(1);
}
void
test_flat_2x(void)
{
  test_flat(2);
}
void
test_flat_3x(void)
{
  test_flat(3);
}

TEST_LIST = {{"curved_1x", test_curved_1x}, {"curved_2x", test_curved_2x},
             {"curved_3x", test_curved_3x}, {"node_order", test_node_order},
             {"flat_1x", test_flat_1x},     {"flat_2x", test_flat_2x},
             {"flat_3x", test_flat_3x},     {NULL, NULL}};

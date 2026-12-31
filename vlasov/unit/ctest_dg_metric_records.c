#include <acutest.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_array_mask.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_spacetime_eval.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_maxwell_frame.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>

static double
rand_range(double lo, double hi)
{
  return lo + (hi - lo) * rand() / (double)RAND_MAX;
}

// Grid of 2 cells per direction on [0, 1]^cdim with one ghost layer, and its extended range.
static void
make_grid(int cdim, struct gkyl_rect_grid *grid, struct gkyl_range *local_ext)
{
  double lower[3] = {0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {2, 2, 2}, nghost[3] = {1, 1, 1};
  gkyl_rect_grid_init(grid, cdim, lower, upper, cells);
  struct gkyl_range local;
  gkyl_create_grid_ranges(grid, nghost, local_ext, &local);
}

// Largest difference of two arrays of n numbers.
static double
max_abs_diff(int n, const double *a, const double *b)
{
  double err = 0.0;
  for (int i = 0; i < n; ++i) {
    err = fmax(err, fabs(a[i] - b[i]));
  }
  return err;
}

// The terms of the map of a grid without a map, one element for all cells: at every node, unit
// reciprocals of the Jacobian and J e^a_i the identity.
static void
check_unmapped_terms(const struct gkyl_dg_metric_records *rec)
{
  TEST_CHECK(!rec->is_mapped);
  TEST_CHECK(rec->map_stride == 0);
  TEST_CHECK(rec->face_map->size == 1 && rec->vol_map->size == 1);
  const struct gkyl_dg_map_face *fmap = gkyl_array_cfetch(rec->face_map, 0);
  for (int f = 0; f < rec->cdim * rec->num_surf_nodes; ++f) {
    TEST_CHECK(fmap[f].rjac[0] == 1.0 && fmap[f].rjac[1] == 1.0 && fmap[f].area == 1.0);
  }
  const struct gkyl_dg_map_vol *vmap = gkyl_array_cfetch(rec->vol_map, 0);
  for (int n = 0; n < rec->num_vol_nodes; ++n) {
    TEST_CHECK(vmap[n].rjac == 1.0);
    for (int a = 0; a < 3; ++a) {
      for (int i = 0; i < 3; ++i) {
        TEST_CHECK(vmap[n].jac_dual[a][i] == (a == i ? 1.0 : 0.0));
      }
    }
  }
}

// Uniform records: one element for all cells, whose face nodes hold the flat triple of their
// direction with lapse and lenr 1 and no shift, and whose volume nodes the identity metric, with
// the p + 1 nodes per direction of the default and with p + 2.
static void
test_uniform(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int poly_order = 1; poly_order <= 2; ++poly_order) {
      for (int num_quad = poly_order + 1; num_quad <= poly_order + 2; ++num_quad) {
        struct gkyl_rect_grid grid;
        struct gkyl_range local_ext;
        make_grid(cdim, &grid, &local_ext);
        struct gkyl_basis basis;
        gkyl_cart_modal_serendip(&basis, cdim, poly_order);
        int nsn = (int)pow(num_quad, cdim - 1), nvn = (int)pow(num_quad, cdim);
        struct gkyl_dg_metric_records *rec =
          gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
            .grid = &grid,
            .conf_basis = &basis,
            .range = &local_ext,
            .num_quad = num_quad == poly_order + 1 ? 0 : num_quad,
            .with_center = true,
          });
        TEST_CHECK(rec->stride == 0);
        TEST_CHECK(rec->num_quad == num_quad);
        TEST_CHECK(rec->num_surf_nodes == nsn && rec->num_vol_nodes == nvn);
        TEST_CHECK(rec->face->size == 1 && rec->vol->size == 1 && rec->center->size == 1);
        TEST_CHECK(rec->node_geom == 0 && rec->chart_src == 0);
        TEST_CHECK(rec->press_fac == 0);

        struct gkyl_wave_geom *wg = gkyl_wave_geom_new(&grid, &local_ext, 0, 0, false);
        const struct gkyl_wave_cell_geom *flat = gkyl_wave_geom_get(wg, local_ext.lower);
        const struct gkyl_gr_face_frame *center = gkyl_array_cfetch(rec->center, 0);
        for (int dir = 0; dir < cdim; ++dir) {
          const struct gkyl_gr_face_frame *frame =
            gkyl_dg_metric_records_face_frames(rec->face, rec->stride, nsn, dir, 3);
          for (int s = 0; s < nsn; ++s) {
            for (int i = 0; i < 3; ++i) {
              TEST_CHECK(frame[s].norm[i] == flat->norm[dir][i]);
              TEST_CHECK(frame[s].tau1[i] == flat->tau1[dir][i]);
              TEST_CHECK(frame[s].tau2[i] == flat->tau2[dir][i]);
              TEST_CHECK(frame[s].shift[i] == 0.0);
            }
            TEST_CHECK(frame[s].lapse == 1.0);
            TEST_CHECK(frame[s].lenr == 1.0);
            // The frame of the cell center is that of the faces.
            TEST_CHECK(
              max_abs_diff(
                sizeof(frame[s]) / sizeof(double), (const double *)&center[dir],
                (const double *)&frame[s]
              ) == 0.0
            );
          }
        }
        gkyl_wave_geom_release(wg);
        // The last frame of the cell center: the coordinate directions.
        for (int i = 0; i < 3; ++i) {
          TEST_CHECK(center[cdim].norm[i] == (i == 0 ? 1.0 : 0.0));
          TEST_CHECK(center[cdim].tau1[i] == (i == 1 ? 1.0 : 0.0));
          TEST_CHECK(center[cdim].tau2[i] == (i == 2 ? 1.0 : 0.0));
        }

        const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(rec->vol, 0);
        const double ident[6] = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0};
        for (int n = 0; n < nvn; ++n) {
          TEST_CHECK(metric[n].lapse == 1.0);
          TEST_CHECK(metric[n].sqrt_det == 1.0);
          for (int i = 0; i < 3; ++i) {
            TEST_CHECK(metric[n].shift[i] == 0.0);
          }
          for (int c = 0; c < 6; ++c) {
            TEST_CHECK(metric[n].metric[c] == ident[c]);
            TEST_CHECK(metric[n].metric_inv[c] == ident[c]);
          }
        }
        check_unmapped_terms(rec);
        gkyl_dg_metric_records_release(rec);
      }
    }
  }
}

// Metric that varies from node to node without a pattern (the values of a struct
// gkyl_gr_metric_point, with no gradient): diagonal in [1, 2] and off-diagonal in [-0.45, 0.45] (a
// non-orthogonal chart, positive definite by diagonal dominance), lapse in [0.5, 1.5], shift in
// [-0.3, 0.3].
static void
scattered_metric(double t, const double *x, double *fout, void *ctx)
{
  int ndim = *(const int *)ctx;
  const double freq[3] = {137.1, 91.7, 53.3};
  double arg = 0.0, rnd[10];
  for (int d = 0; d < ndim; ++d) {
    arg += freq[d] * x[d];
  }
  for (int m = 0; m < 10; ++m) {
    rnd[m] = sin((1.0 + 0.37 * m) * arg + 2.4 * m);
  }
  struct gkyl_gr_metric_point mp = {.lapse = 1.0 + 0.5 * rnd[0]};
  for (int i = 0; i < 3; ++i) {
    mp.shift[i] = 0.3 * rnd[1 + i];
    mp.metric[i][i] = 1.5 + 0.5 * rnd[4 + i];
    for (int j = i + 1; j < 3; ++j) {
      mp.metric[i][j] = mp.metric[j][i] = 0.45 * rnd[6 + i + j];
    }
  }
  memcpy(fout, &mp, sizeof(mp));
}

// Metric of the function metric_func at the position x.
static struct gkyl_gr_metric_point
metric_point_at(evalf_t metric_func, void *metric_ctx, const double *x)
{
  struct gkyl_gr_metric_point mp;
  double vals[GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM];
  metric_func(0.0, x, vals, metric_ctx);
  memcpy(&mp, vals, sizeof(mp));
  return mp;
}

// Largest difference of the metric of a volume node from that of a metric point.
static double
node_metric_error(const struct gkyl_gr_metric_point *mp, const struct gkyl_gr_node_metric *node)
{
  const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  double inv[3][3];
  double det = gkyl_gr_metric_point_inv(mp, inv);
  double err = fmax(fabs(node->lapse - mp->lapse), fabs(node->sqrt_det - sqrt(det)));
  err = fmax(err, max_abs_diff(3, node->shift, mp->shift));
  for (int c = 0; c < 6; ++c) {
    err = fmax(err, fabs(node->metric[c] - mp->metric[comp[c][0]][comp[c][1]]));
    err = fmax(err, fabs(node->metric_inv[c] - inv[comp[c][0]][comp[c][1]]));
  }
  return err;
}

// Position of node n of block d of a cell with center xmid (d < cdim: the surface nodes of its
// lower face of direction d; d = cdim: its volume nodes), with num_quad nodes per direction.
static void
node_position(
  int num_quad, const struct gkyl_rect_grid *grid, const double *xmid, int d, int n, double x[3]
)
{
  int cdim = grid->ndim, ndim = d < cdim ? cdim - 1 : cdim;
  double ords[3 * 64], weights[64];
  gkyl_ndim_ordinates_weights(ndim, ords, weights, num_quad);
  for (int k = 0; k < 3; ++k) {
    x[k] = 0.0;
  }
  for (int k = 0, count = 0; k < cdim; ++k) {
    double eta = k == d ? -1.0 : ords[ndim * n + count];
    count += k == d ? 0 : 1;
    x[k] = xmid[k] + 0.5 * grid->dx[k] * eta;
  }
}

// Face flux of gkyl_maxwell_frame_face_flux through a face of the frame given, prepared with the
// correction speeds e_fact and b_fact.
static double
frame_face_flux(
  enum gkyl_maxwell_frame_rp rp_type, double tau, double c, double e_fact, double b_fact,
  const struct gkyl_gr_face_frame *frame, const double *ql, const double *qr, double *flux
)
{
  struct gkyl_maxwell_frame_face face;
  gkyl_maxwell_frame_face_init(
    e_fact, b_fact, 1.0, frame->norm, frame->tau1, frame->tau2, frame->lenr, frame->shift, &face
  );
  return gkyl_maxwell_frame_face_flux(
    gkyl_maxwell_frame_numerical_flux_func(rp_type), tau, c, &face, ql, qr, flux
  );
}

// Records of a metric that varies from node to node. The fluxes through the frames of the records
// agree to round-off with the fluxes through the frames of the cyclic triple (e_d, e_(d+1),
// e_(d+2)) of each face, for the Lax and Roe solvers, c = 2 and random states; the volume records
// hold the metric of the node.
static void
test_frames_and_metric(void)
{
  srand(5);
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int poly_order = 1; poly_order <= 2; ++poly_order) {
      struct gkyl_rect_grid grid;
      struct gkyl_range local_ext;
      make_grid(cdim, &grid, &local_ext);
      struct gkyl_basis basis;
      gkyl_cart_modal_serendip(&basis, cdim, poly_order);
      int nsn = (int)pow(poly_order + 1, cdim - 1), nvn = (int)pow(poly_order + 1, cdim);
      struct gkyl_dg_metric_records *rec =
        gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
          .grid = &grid,
          .conf_basis = &basis,
          .range = &local_ext,
          .metric_func = scattered_metric,
          .metric_ctx = &cdim,
        });
      TEST_CHECK(rec->stride == 1);
      TEST_CHECK(rec->num_surf_nodes == nsn && rec->num_vol_nodes == nvn);
      TEST_CHECK(rec->face->size == local_ext.volume);
      TEST_CHECK(rec->vol->size == local_ext.volume);
      check_unmapped_terms(rec);

      const enum gkyl_maxwell_frame_rp rps[2] = {
        GKYL_MAXWELL_FRAME_RP_LAX, GKYL_MAXWELL_FRAME_RP_ROE
      };
      double c = 2.0, e_fact = 1.3, b_fact = 0.7, err_metric = 0.0;
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &local_ext);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&local_ext, iter.idx);
        double xmid[3] = {0.0}, x[3];
        gkyl_rect_grid_cell_center(&grid, iter.idx, xmid);
        const struct gkyl_gr_face_frame *frame = gkyl_array_cfetch(rec->face, loc);
        for (int dir = 0; dir < cdim; ++dir) {
          for (int n = 0; n < nsn; ++n) {
            node_position(poly_order + 1, &grid, xmid, dir, n, x);
            struct gkyl_gr_metric_point mp = metric_point_at(scattered_metric, &cdim, x);
            double norm[3] = {0.0}, tau1[3] = {0.0}, tau2[3] = {0.0};
            norm[dir] = 1.0;
            tau1[(dir + 1) % 3] = 1.0;
            tau2[(dir + 2) % 3] = 1.0;
            struct gkyl_gr_face_frame cyc;
            gkyl_gr_metric_point_face_frame(&mp, norm, tau1, tau2, &cyc);

            const struct gkyl_gr_face_frame *fr = &frame[dir * nsn + n];
            TEST_CHECK(fabs(fr->lapse - cyc.lapse) < 1.0e-14);
            TEST_CHECK(fabs(fr->lenr - cyc.lenr) < 1.0e-14 * cyc.lenr);
            TEST_CHECK(fabs(fr->shift[0] - cyc.shift[0]) < 1.0e-14);
            for (int i = 0; i < 3; ++i) {
              TEST_CHECK(fabs(fr->norm[i] - cyc.norm[i]) < 1.0e-14);
            }

            for (int r = 0; r < 2; ++r) {
              for (int trial = 0; trial < 3; ++trial) {
                double ql[8], qr[8], flux_rec[8], flux_cyc[8];
                for (int m = 0; m < 8; ++m) {
                  ql[m] = rand_range(-1.0, 1.0);
                  qr[m] = rand_range(-1.0, 1.0);
                }
                double tau = trial == 0 ? 1.0 : (trial == 1 ? 0.0 : 0.5);
                double s_rec =
                  frame_face_flux(rps[r], tau, c, e_fact, b_fact, fr, ql, qr, flux_rec);
                double s_cyc =
                  frame_face_flux(rps[r], tau, c, e_fact, b_fact, &cyc, ql, qr, flux_cyc);
                TEST_CHECK(fabs(s_rec - s_cyc) < 1.0e-14 * s_cyc);
                for (int m = 0; m < 8; ++m) {
                  TEST_CHECK(
                    fabs(flux_rec[m] - flux_cyc[m]) < 1.0e-13 * fmax(1.0, fabs(flux_cyc[m]))
                  );
                  TEST_MSG(
                    "%dx p%d dir %d node %d rp %d comp %d: %.16e %.16e", cdim, poly_order, dir, n,
                    r, m, flux_rec[m], flux_cyc[m]
                  );
                }
              }
            }
          }
        }
        const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(rec->vol, loc);
        for (int n = 0; n < nvn; ++n) {
          node_position(poly_order + 1, &grid, xmid, cdim, n, x);
          struct gkyl_gr_metric_point mp = metric_point_at(scattered_metric, &cdim, x);
          err_metric = fmax(err_metric, node_metric_error(&mp, &metric[n]));
        }
      }
      TEST_CHECK(err_metric < 1.0e-13);
      TEST_MSG("metric of the volume nodes, %dx p%d: %.3e", cdim, poly_order, err_metric);
      gkyl_dg_metric_records_release(rec);
    }
  }
}

// Grid on [lower, upper] with one ghost layer, its local and extended ranges.
static void
make_grid_on(
  int cdim, const double *lower, const double *upper, const int *cells, struct gkyl_rect_grid *grid,
  struct gkyl_range *local, struct gkyl_range *local_ext
)
{
  int nghost[3] = {1, 1, 1};
  gkyl_rect_grid_init(grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(grid, nghost, local_ext, local);
}

// Geometry of a grid mapped by map (0: the identity) with poly_order + 2 nodes per direction, and
// 4 Gauss-Lobatto nodes per direction of the curl form in 3D.
static struct gkyl_dg_geom *
make_geom(
  const struct gkyl_rect_grid *grid, struct gkyl_range *local_ext, int poly_order, evalf_t map,
  void *ctx
)
{
  return gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
    .grid = grid,
    .range = local_ext,
    .nquad = poly_order + 2,
    .ncurl = 4,
    .mapc2p = map,
    .ctx = ctx,
  });
}

// Kerr black hole in Kerr-Schild coordinates, centred off the grids of the tests.
static struct gkyl_gr_spacetime *
make_blackhole(void)
{
  return gkyl_gr_blackhole_new(false, 1.0, 0.5, -2.0, -1.5, -1.0);
}

// Largest differences of the records of two geometries of the same grid with the same nodes, array
// by array: the triples and lapses of the frames of the faces, their lenr and shifts (face), the
// metric of the volume nodes (vol), the terms of the map (map), the frames of the centers
// (center), and the gradient of the metric, the frame of the coordinate directions and the pressure
// factor (fluid, where the records have them).
struct records_error {
  double triple, face, vol, map, center, fluid;
};

static struct records_error
compare_records(
  const struct gkyl_dg_metric_records *ra, const struct gkyl_dg_metric_records *rb,
  const struct gkyl_range *range
)
{
  TEST_CHECK(ra->num_surf_nodes == rb->num_surf_nodes && ra->num_vol_nodes == rb->num_vol_nodes);
  int cdim = ra->cdim, nsn = ra->num_surf_nodes, nvn = ra->num_vol_nodes;
  struct records_error err = {0.0};
  for (long loc = 0; loc < range->volume; ++loc) {
    for (int d = 0; d < cdim; ++d) {
      const struct gkyl_gr_face_frame *fa =
        gkyl_dg_metric_records_face_frames(ra->face, ra->stride, nsn, d, loc);
      const struct gkyl_gr_face_frame *fb =
        gkyl_dg_metric_records_face_frames(rb->face, rb->stride, nsn, d, loc);
      const struct gkyl_dg_map_face *ma =
        gkyl_dg_metric_records_face_map(ra->face_map, ra->map_stride, nsn, d, loc);
      const struct gkyl_dg_map_face *mb =
        gkyl_dg_metric_records_face_map(rb->face_map, rb->map_stride, nsn, d, loc);
      for (int s = 0; s < nsn; ++s) {
        err.triple = fmax(err.triple, max_abs_diff(3, fa[s].norm, fb[s].norm));
        err.triple = fmax(err.triple, max_abs_diff(3, fa[s].tau1, fb[s].tau1));
        err.triple = fmax(err.triple, max_abs_diff(3, fa[s].tau2, fb[s].tau2));
        err.triple = fmax(err.triple, fabs(fa[s].lapse - fb[s].lapse));
        err.face = fmax(err.face, fabs(fa[s].lenr - fb[s].lenr));
        err.face = fmax(err.face, max_abs_diff(3, fa[s].shift, fb[s].shift));
        err.map = fmax(err.map, max_abs_diff(2, ma[s].rjac, mb[s].rjac));
        err.map = fmax(err.map, fabs(ma[s].area - mb[s].area));
      }
    }
    const struct gkyl_gr_node_metric *va = gkyl_array_cfetch(ra->vol, ra->stride * loc);
    const struct gkyl_gr_node_metric *vb = gkyl_array_cfetch(rb->vol, rb->stride * loc);
    const struct gkyl_dg_map_vol *ma = gkyl_array_cfetch(ra->vol_map, ra->map_stride * loc);
    const struct gkyl_dg_map_vol *mb = gkyl_array_cfetch(rb->vol_map, rb->map_stride * loc);
    int num_vol = nvn * sizeof(*va) / sizeof(double), num_map = nvn * sizeof(*ma) / sizeof(double);
    err.vol = fmax(err.vol, max_abs_diff(num_vol, (const double *)va, (const double *)vb));
    err.map = fmax(err.map, max_abs_diff(num_map, (const double *)ma, (const double *)mb));
    const double *ca = gkyl_array_cfetch(ra->center, ra->stride * loc);
    const double *cb = gkyl_array_cfetch(rb->center, rb->stride * loc);
    int num_center = (cdim + 1) * sizeof(struct gkyl_gr_face_frame) / sizeof(double);
    err.center = fmax(err.center, max_abs_diff(num_center, ca, cb));
    if (ra->node_geom) {
      int num_node = nvn * sizeof(struct gkyl_gr_node_geom) / sizeof(double);
      err.fluid = fmax(
        err.fluid,
        max_abs_diff(
          num_node, gkyl_array_cfetch(ra->node_geom, loc), gkyl_array_cfetch(rb->node_geom, loc)
        )
      );
      err.fluid = fmax(
        err.fluid,
        max_abs_diff(
          3 * nvn, gkyl_array_cfetch(ra->press_fac, loc), gkyl_array_cfetch(rb->press_fac, loc)
        )
      );
    }
  }
  return err;
}

// Map of each coordinate on its own: x_d = shift_d + scale_d xi_d + bend_d xi_d^2.
struct sep_map_ctx {
  int ndim;
  double shift[3], scale[3], bend[3];
};

static void
sep_c2p(const double *xc, double *xp, void *ctx)
{
  const struct sep_map_ctx *map = ctx;
  for (int d = 0; d < map->ndim; ++d) {
    xp[d] = map->shift[d] + map->scale[d] * xc[d] + map->bend[d] * xc[d] * xc[d];
  }
}

static void
sep_map(double t, const double *xc, double *xp, void *ctx)
{
  sep_c2p(xc, xp, ctx);
}

// Jacobian of the map in each direction at the center of every cell, in both entries of the
// direction (the mean over the cell of that of a quadratic map).
static struct gkyl_array *
sep_jacob_pos(
  const struct sep_map_ctx *map, const struct gkyl_rect_grid *grid, const struct gkyl_range *range
)
{
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, 2 * map->ndim, range->volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    double xc[3], *jac = gkyl_array_fetch(jacob, gkyl_range_idx(range, iter.idx));
    gkyl_rect_grid_cell_center(grid, iter.idx, xc);
    for (int d = 0; d < map->ndim; ++d) {
      jac[2 * d] = jac[2 * d + 1] = map->scale[d] + 2.0 * map->bend[d] * xc[d];
    }
  }
  return jacob;
}

// The records of a grid do not depend on how its map is given: those of the identity and of an
// affine map of each coordinate, given as a position map (a Jacobian per direction in each cell,
// nothing for the identity) and as the geometry of a mapping, agree to round-off in every array, in
// flat space and in the spacetime of a Kerr black hole, with the terms of a relativistic fluid in
// the latter (where the frames of the records with a dg_geom also carry the area element of the
// face times sqrt(det gamma_ij)).
static void
test_map_sources(void)
{
  struct gkyl_gr_spacetime *st = make_blackhole();
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int poly_order = 1; poly_order <= 2; ++poly_order) {
      struct gkyl_rect_grid grid;
      struct gkyl_range local_ext;
      make_grid(cdim, &grid, &local_ext);
      struct gkyl_basis basis;
      gkyl_cart_modal_serendip(&basis, cdim, poly_order);
      struct sep_map_ctx maps[2] = {
        {.ndim = cdim, .scale = {1.0, 1.0, 1.0}},
        {.ndim = cdim, .shift = {0.3, -0.2, 0.5}, .scale = {1.4, 0.8, 1.1}},
      };
      struct gkyl_gr_spacetime_eval_ctx eval_ctx = {.spacetime = st, .ndim = cdim};
      for (int m = 0; m < 2; ++m) {
        struct gkyl_dg_geom *dgg = make_geom(&grid, &local_ext, poly_order, sep_map, &maps[m]);
        struct gkyl_array *jacob = sep_jacob_pos(&maps[m], &grid, &local_ext);
        // Flat space, the spacetime, and the spacetime with the terms of a fluid.
        for (int k = 0; k < 3; ++k) {
          struct gkyl_dg_metric_records_inp inp = {
            .grid = &grid,
            .conf_basis = &basis,
            .range = &local_ext,
            .num_quad = poly_order + 2,
            .metric_func = k == 0 ? 0 : gkyl_gr_spacetime_eval_metric_point,
            .metric_ctx = &eval_ctx,
            .with_center = true,
            .with_fluid_terms = k == 2,
          };
          struct gkyl_dg_metric_records_inp inp_pos = inp, inp_geom = inp;
          inp_pos.c2p_func = m == 0 ? 0 : sep_c2p;
          inp_pos.c2p_func_ctx = &maps[m];
          inp_pos.jacob_pos = m == 0 ? 0 : jacob;
          inp_geom.dg_geom = dgg;
          struct gkyl_dg_metric_records *rec_pos = gkyl_dg_metric_records_new(&inp_pos);
          struct gkyl_dg_metric_records *rec_geom = gkyl_dg_metric_records_new(&inp_geom);
          TEST_CHECK(!rec_pos->is_mapped && rec_geom->is_mapped);
          TEST_CHECK(rec_pos->stride == (m == 0 && k == 0 ? 0 : 1));
          TEST_CHECK(rec_pos->map_stride == (m == 0 && k < 2 ? 0 : 1));
          TEST_CHECK(rec_geom->stride == 1 && rec_geom->map_stride == 1);
          struct records_error err = compare_records(rec_pos, rec_geom, &local_ext);
          TEST_CHECK(err.triple < 1.0e-13);
          TEST_CHECK(k == 2 || err.face < 1.0e-13);
          TEST_CHECK(err.vol < 1.0e-13);
          TEST_CHECK(err.map < 1.0e-12);
          TEST_CHECK(err.center < 1.0e-13);
          TEST_CHECK(err.fluid < 1.0e-12);
          TEST_MSG(
            "%dx p%d map %d case %d: triple %.1e face %.1e vol %.1e map %.1e center %.1e fluid %.1e",
            cdim, poly_order, m, k, err.triple, err.face, err.vol, err.map, err.center, err.fluid
          );
          gkyl_dg_metric_records_release(rec_geom);
          gkyl_dg_metric_records_release(rec_pos);
        }
        gkyl_array_release(jacob);
        gkyl_dg_geom_release(dgg);
      }
    }
  }
  gkyl_gr_spacetime_release(st);
}

// A quadratic map of each coordinate, given as a position map (its mean Jacobian in each cell) and
// as the geometry of a mapping, which reproduces it, in the spacetime of a Kerr black hole: the
// nodes are the same points, with the same metric and the same triples of the faces to round-off,
// and J e^a_i and the area elements of the position map are the means over the nodes of those of the
// geometry.
static void
test_map_sources_separable(void)
{
  struct gkyl_gr_spacetime *st = make_blackhole();
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int poly_order = 1; poly_order <= 2; ++poly_order) {
      struct gkyl_rect_grid grid;
      struct gkyl_range local_ext;
      make_grid(cdim, &grid, &local_ext);
      struct gkyl_basis basis;
      gkyl_cart_modal_serendip(&basis, cdim, poly_order);
      struct sep_map_ctx map = {
        .ndim = cdim,
        .shift = {0.3, -0.2, 0.5},
        .scale = {1.4, 0.8, 1.1},
        .bend = {0.2, -0.1, 0.15},
      };
      struct gkyl_gr_spacetime_eval_ctx eval_ctx = {.spacetime = st, .ndim = cdim};
      struct gkyl_dg_geom *dgg = make_geom(&grid, &local_ext, poly_order, sep_map, &map);
      struct gkyl_array *jacob = sep_jacob_pos(&map, &grid, &local_ext);
      struct gkyl_dg_metric_records_inp inp = {
        .grid = &grid,
        .conf_basis = &basis,
        .range = &local_ext,
        .num_quad = poly_order + 2,
        .metric_func = gkyl_gr_spacetime_eval_metric_point,
        .metric_ctx = &eval_ctx,
        .with_center = true,
      };
      struct gkyl_dg_metric_records_inp inp_pos = inp, inp_geom = inp;
      inp_pos.c2p_func = sep_c2p;
      inp_pos.c2p_func_ctx = &map;
      inp_pos.jacob_pos = jacob;
      inp_geom.dg_geom = dgg;
      struct gkyl_dg_metric_records *rec_pos = gkyl_dg_metric_records_new(&inp_pos);
      struct gkyl_dg_metric_records *rec_geom = gkyl_dg_metric_records_new(&inp_geom);
      struct records_error err = compare_records(rec_pos, rec_geom, &local_ext);
      TEST_CHECK(err.triple < 1.0e-13);
      TEST_CHECK(err.vol < 1.0e-13);
      TEST_CHECK(err.center < 1.0e-13);
      TEST_MSG(
        "%dx p%d: triple %.1e vol %.1e center %.1e", cdim, poly_order, err.triple, err.vol,
        err.center
      );

      int nsn = rec_pos->num_surf_nodes, nvn = rec_pos->num_vol_nodes;
      double err_mean = 0.0;
      for (long loc = 0; loc < local_ext.volume; ++loc) {
        const struct gkyl_dg_map_vol *vm_pos = gkyl_array_cfetch(rec_pos->vol_map, loc);
        const struct gkyl_dg_map_vol *vm_geom = gkyl_array_cfetch(rec_geom->vol_map, loc);
        double mean[3][3] = {{0.0}}, vol_ref = pow(2.0, cdim), surf_ref = pow(2.0, cdim - 1);
        for (int n = 0; n < nvn; ++n) {
          for (int a = 0; a < 3; ++a) {
            for (int i = 0; i < 3; ++i) {
              mean[a][i] += dgg->vol_weights[n] / vol_ref * vm_geom[n].jac_dual[a][i];
            }
          }
        }
        err_mean = fmax(err_mean, max_abs_diff(9, &mean[0][0], &vm_pos[0].jac_dual[0][0]));
        const struct gkyl_dg_map_face *fm_pos = gkyl_array_cfetch(rec_pos->face_map, loc);
        const struct gkyl_dg_map_face *fm_geom = gkyl_array_cfetch(rec_geom->face_map, loc);
        for (int d = 0; d < cdim; ++d) {
          double area = 0.0;
          for (int s = 0; s < nsn; ++s) {
            area += dgg->surf_weights[s] / surf_ref * fm_geom[d * nsn + s].area;
          }
          err_mean = fmax(err_mean, fabs(area - fm_pos[d * nsn].area));
        }
      }
      TEST_CHECK(err_mean < 1.0e-13);
      TEST_MSG("%dx p%d: largest difference of the means %.3e", cdim, poly_order, err_mean);

      gkyl_dg_metric_records_release(rec_geom);
      gkyl_dg_metric_records_release(rec_pos);
      gkyl_array_release(jacob);
      gkyl_dg_geom_release(dgg);
    }
  }
  gkyl_gr_spacetime_release(st);
}

// Affine map with non-orthogonal tangents.
static const double aff[3][3] = {{1.2, 0.3, -0.2}, {-0.4, 0.9, 0.25}, {0.1, -0.3, 1.1}};

static void
affine_map(double t, const double *xc, double *xp, void *ctx)
{
  int ndim = *(const int *)ctx;
  for (int c = 0; c < ndim; ++c) {
    xp[c] = 0.5 + c;
    for (int k = 0; k < ndim; ++k) {
      xp[c] += aff[c][k] * xc[k];
    }
  }
}

// Records of an affine map in the spacetime of a Kerr black hole against the finite-volume wave
// geometry of the same map and spacetime, at the centre node of each face (polyOrder 1):
// normals, lenr, shifts through the faces, and the face fluxes of random states with the Lax and
// Roe solvers, equal to round-off.
static void
test_mapped_affine_fv(void)
{
  srand(7);
  struct gkyl_gr_spacetime *st = make_blackhole();
  for (int cdim = 1; cdim <= 3; ++cdim) {
    int poly_order = 1;
    struct gkyl_rect_grid grid;
    struct gkyl_range local, local_ext;
    make_grid_on(
      cdim, (double[]){0.0, 0.0, 0.0}, (double[]){1.0, 1.0, 1.0}, (int[]){3, 3, 3}, &grid, &local,
      &local_ext
    );
    struct gkyl_basis basis;
    gkyl_cart_modal_serendip(&basis, cdim, poly_order);
    int nsn = (int)pow(poly_order + 2, cdim - 1), s_mid = nsn / 2;
    struct gkyl_dg_geom *dgg = make_geom(&grid, &local_ext, poly_order, affine_map, &cdim);
    struct gkyl_gr_spacetime_eval_ctx eval_ctx = {.spacetime = st, .ndim = cdim};
    struct gkyl_dg_metric_records *rec =
      gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
        .grid = &grid,
        .conf_basis = &basis,
        .range = &local_ext,
        .dg_geom = dgg,
        .metric_func = gkyl_gr_spacetime_eval_metric_point,
        .metric_ctx = &eval_ctx,
      });
    struct gkyl_wave_geom *wg = gkyl_wave_geom_inew(&(struct gkyl_wave_geom_inp){
      .grid = &grid,
      .range = &local_ext,
      .mapc2p = affine_map,
      .ctx = &cdim,
      .spacetime = st,
    });

    const enum gkyl_maxwell_frame_rp rps[2] = {GKYL_MAXWELL_FRAME_RP_LAX, GKYL_MAXWELL_FRAME_RP_ROE};
    double c = 2.0, e_fact = 1.3, b_fact = 0.7;
    double err = 0.0, err_flux = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local_ext, iter.idx);
      const struct gkyl_wave_cell_geom *geo = gkyl_wave_geom_get(wg, iter.idx);
      const struct gkyl_gr_face_frame *frame = gkyl_array_cfetch(rec->face, loc);
      for (int dir = 0; dir < cdim; ++dir) {
        const struct gkyl_gr_face_frame *fr = &frame[dir * nsn + s_mid];
        err = fmax(err, max_abs_diff(3, fr->norm, geo->norm[dir]));
        err = fmax(err, fabs(fr->lenr - geo->lenr[dir]) / geo->lenr[dir]);
        err = fmax(err, fabs(fr->shift[0] - geo->shift[dir][0]));
        struct gkyl_gr_face_frame fv = *fr;
        for (int i = 0; i < 3; ++i) {
          fv.norm[i] = geo->norm[dir][i];
          fv.tau1[i] = geo->tau1[dir][i];
          fv.tau2[i] = geo->tau2[dir][i];
          fv.shift[i] = geo->shift[dir][i];
        }
        fv.lenr = geo->lenr[dir];
        for (int r = 0; r < 2; ++r) {
          double ql[8], qr[8], flux_rec[8], flux_fv[8];
          for (int m = 0; m < 8; ++m) {
            ql[m] = rand_range(-1.0, 1.0);
            qr[m] = rand_range(-1.0, 1.0);
          }
          double s_rec = frame_face_flux(rps[r], 1.0, c, e_fact, b_fact, fr, ql, qr, flux_rec);
          double s_fv = frame_face_flux(rps[r], 1.0, c, e_fact, b_fact, &fv, ql, qr, flux_fv);
          err_flux = fmax(err_flux, fabs(s_rec - s_fv) / s_fv);
          for (int m = 0; m < 8; ++m) {
            err_flux = fmax(err_flux, fabs(flux_rec[m] - flux_fv[m]) / fmax(1.0, fabs(flux_fv[m])));
          }
        }
      }
    }
    TEST_CHECK(err < 1.0e-12);
    TEST_MSG("affine map in a black hole spacetime, %dx: largest frame error %.3e", cdim, err);
    TEST_CHECK(err_flux < 1.0e-12);
    TEST_MSG("affine map in a black hole spacetime, %dx: largest flux error %.3e", cdim, err_flux);

    gkyl_wave_geom_release(wg);
    gkyl_dg_metric_records_release(rec);
    gkyl_dg_geom_release(dgg);
  }
  gkyl_gr_spacetime_release(st);
}

// polar map on (r, theta)
static void
polar_map(double t, const double *xc, double *xp, void *ctx)
{
  xp[0] = xc[0] * cos(xc[1]);
  xp[1] = xc[0] * sin(xc[1]);
}

// non-orthogonal sinusoidal map on [0, 1]^2
static void
wavy2_map(double t, const double *xc, double *xp, void *ctx)
{
  double u = xc[0], v = xc[1], a = 0.05;
  xp[0] = u + a * sin(2 * M_PI * u) * sin(2 * M_PI * v);
  xp[1] = v - a * sin(2 * M_PI * u) * sin(4 * M_PI * v);
}

// spherical shell sector on (r, theta, phi)
static void
sphere_map(double t, const double *xc, double *xp, void *ctx)
{
  double r = xc[0], th = xc[1], ph = xc[2];
  xp[0] = r * sin(th) * cos(ph);
  xp[1] = r * sin(th) * sin(ph);
  xp[2] = r * cos(th);
}

// non-orthogonal sinusoidal map on [0, 1]^3
static void
wavy3_map(double t, const double *xc, double *xp, void *ctx)
{
  double u = xc[0], v = xc[1], w = xc[2], a = 0.03;
  double su = sin(2 * M_PI * u), sv = sin(2 * M_PI * v), sw = sin(2 * M_PI * w);
  xp[0] = u + a * su * sv * sw;
  xp[1] = v + a * su * sin(4 * M_PI * v) * sw;
  xp[2] = w + a * su * sv * sin(4 * M_PI * w);
}

// Basis functions and their derivatives at the nodes of a geometry: phi_vol[n*nb + k] at the
// volume nodes, dphi_vol[(n*cdim + a)*nb + k] their derivatives along a, and
// phi_surf[((d*2 + side)*nsn + s)*nb + k] at the surface nodes of the lower (side 0) and upper
// (side 1) faces of direction d.
static void
basis_at_nodes(
  const struct gkyl_basis *basis, const struct gkyl_dg_geom *dgg, double *phi_vol, double *dphi_vol,
  double *phi_surf
)
{
  int cdim = basis->ndim, nb = basis->num_basis;
  int nsn = dgg->surf_quad_range.volume, nvn = dgg->vol_quad_range.volume;
  double unit[64] = {0.0};
  for (int n = 0; n < nvn; ++n) {
    const double *eta = &dgg->vol_ords[cdim * n];
    basis->eval(eta, &phi_vol[n * nb]);
    for (int a = 0; a < cdim; ++a) {
      for (int k = 0; k < nb; ++k) {
        unit[k] = 1.0;
        dphi_vol[(n * cdim + a) * nb + k] = basis->eval_grad_expand(a, eta, unit);
        unit[k] = 0.0;
      }
    }
  }
  for (int d = 0; d < cdim; ++d) {
    for (int side = 0; side < 2; ++side) {
      for (int s = 0; s < nsn; ++s) {
        double eta[3];
        for (int k = 0, count = 0; k < cdim; ++k) {
          eta[k] = k == d ? 2.0 * side - 1.0 : dgg->surf_ords[(cdim - 1) * s + count];
          count += k == d ? 0 : 1;
        }
        basis->eval(eta, &phi_surf[((d * 2 + side) * nsn + s) * nb]);
      }
    }
  }
}

// Projection of J Q, Q a constant Maxwell state, in the cell idx: q[m*nb + k].
static void
project_state(
  const struct gkyl_dg_geom *dgg, int nb, const double *phi_vol, const int *idx, const double *Q,
  double *q
)
{
  const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, idx);
  for (int m = 0; m < 8; ++m) {
    for (int k = 0; k < nb; ++k) {
      q[m * nb + k] = 0.0;
      for (long n = 0; n < dgg->vol_quad_range.volume; ++n) {
        q[m * nb + k] += dgg->vol_weights[n] * vg[n].Jc * Q[m] * phi_vol[n * nb + k];
      }
    }
  }
}

// Values of the 8 components of an expansion at a point, from the basis functions there.
static void
state_at(int nb, const double *q, const double *phi, double *qn)
{
  for (int m = 0; m < 8; ++m) {
    qn[m] = 0.0;
    for (int k = 0; k < nb; ++k) {
      qn[m] += q[m * nb + k] * phi[k];
    }
  }
}

// Free stream of Maxwell's equations on a mapped grid in flat space: the weak divergence of the
// flux of the projection of J Q, Q a constant state, from the records (the node flux contracted
// with J e^a_i at the volume nodes, the face flux of the frames prepared with the area of the
// face at the surface nodes, the states divided by the projected Jacobian), vanishes to round-off
// in every local cell, for the Lax and Roe solvers.
static void
check_free_stream(
  int cdim, const double *lower, const double *upper, const int *cells, evalf_t map,
  const char *name
)
{
  srand(11);
  double Q[8];
  for (int m = 0; m < 8; ++m) {
    Q[m] = rand_range(-1.0, 1.0);
  }
  const enum gkyl_maxwell_frame_rp rps[2] = {GKYL_MAXWELL_FRAME_RP_LAX, GKYL_MAXWELL_FRAME_RP_ROE};
  double c = 2.0, e_fact = 1.3, b_fact = 0.7;
  int max_order = cdim == 2 ? 3 : 2;
  for (int tensor = 0; tensor < 2; ++tensor) {
    for (int poly_order = 1 + tensor; poly_order <= max_order; ++poly_order) {
      struct gkyl_rect_grid grid;
      struct gkyl_range local, local_ext;
      make_grid_on(cdim, lower, upper, cells, &grid, &local, &local_ext);
      struct gkyl_basis basis;
      if (tensor) {
        gkyl_cart_modal_tensor(&basis, cdim, poly_order);
      } else {
        gkyl_cart_modal_serendip(&basis, cdim, poly_order);
      }
      int nb = basis.num_basis;
      struct gkyl_dg_geom *dgg = make_geom(&grid, &local_ext, poly_order, map, 0);
      struct gkyl_dg_metric_records *rec =
        gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
          .grid = &grid,
          .conf_basis = &basis,
          .range = &local_ext,
          .dg_geom = dgg,
        });
      int nsn = rec->num_surf_nodes, nvn = rec->num_vol_nodes;
      double *phi_vol = malloc(sizeof(double[nvn * nb]));
      double *dphi_vol = malloc(sizeof(double[nvn * cdim * nb]));
      double *phi_surf = malloc(sizeof(double[cdim * 2 * nsn * nb]));
      basis_at_nodes(&basis, dgg, phi_vol, dphi_vol, phi_surf);
      double *q_c = malloc(sizeof(double[8 * nb])), *q_l = malloc(sizeof(double[8 * nb]));
      double *q_u = malloc(sizeof(double[8 * nb]));
      double *res = malloc(sizeof(double[8 * nb])), *scale = malloc(sizeof(double[8 * nb]));

      for (int r = 0; r < 2; ++r) {
        double worst = 0.0;
        struct gkyl_range_iter iter;
        gkyl_range_iter_init(&iter, &local);
        while (gkyl_range_iter_next(&iter)) {
          for (int i = 0; i < 8 * nb; ++i) {
            res[i] = scale[i] = 0.0;
          }
          long loc = gkyl_range_idx(&local_ext, iter.idx);
          project_state(dgg, nb, phi_vol, iter.idx, Q, q_c);

          // Volume term: sum_a 2/dx_a sum_n w_n d_a phi_k J e^a_i F^i(rjac q).
          const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(rec->vol, loc);
          const struct gkyl_dg_map_vol *vmap = gkyl_array_cfetch(rec->vol_map, loc);
          for (int n = 0; n < nvn; ++n) {
            double qn[8], flux[3][8];
            state_at(nb, q_c, &phi_vol[n * nb], qn);
            for (int m = 0; m < 8; ++m) {
              qn[m] *= vmap[n].rjac;
            }
            gkyl_maxwell_node_flux(c, e_fact, b_fact, &metric[n], qn, flux);
            for (int a = 0; a < cdim; ++a) {
              for (int m = 0; m < 8; ++m) {
                double fa = 0.0;
                for (int i = 0; i < 3; ++i) {
                  fa += vmap[n].jac_dual[a][i] * flux[i][m];
                }
                for (int k = 0; k < nb; ++k) {
                  double t =
                    2.0 / grid.dx[a] * dgg->vol_weights[n] * dphi_vol[(n * cdim + a) * nb + k] * fa;
                  res[m * nb + k] += t;
                  scale[m * nb + k] += fabs(t);
                }
              }
            }
          }

          // Surface terms: the lower face of the cell (side 0) and that of its upper neighbour
          // (side 1), each with the states of the cells below and above it.
          for (int d = 0; d < cdim; ++d) {
            for (int side = 0; side < 2; ++side) {
              int idx_f[3], idx_l[3];
              gkyl_copy_int_arr(cdim, iter.idx, idx_f);
              idx_f[d] += side;
              gkyl_copy_int_arr(cdim, idx_f, idx_l);
              idx_l[d] -= 1;
              long loc_f = gkyl_range_idx(&local_ext, idx_f);
              project_state(dgg, nb, phi_vol, idx_l, Q, q_l);
              project_state(dgg, nb, phi_vol, idx_f, Q, q_u);
              const struct gkyl_gr_face_frame *frame = gkyl_array_cfetch(rec->face, loc_f);
              const struct gkyl_dg_map_face *fmap = gkyl_array_cfetch(rec->face_map, loc_f);
              for (int s = 0; s < nsn; ++s) {
                const struct gkyl_gr_face_frame *fr = &frame[d * nsn + s];
                struct gkyl_maxwell_frame_face face;
                gkyl_maxwell_frame_face_init(
                  e_fact, b_fact, fmap[d * nsn + s].area, fr->norm, fr->tau1, fr->tau2, fr->lenr,
                  fr->shift, &face
                );
                double ql[8], qr[8], fhat[8];
                state_at(nb, q_l, &phi_surf[((d * 2 + 1) * nsn + s) * nb], ql);
                state_at(nb, q_u, &phi_surf[((d * 2 + 0) * nsn + s) * nb], qr);
                for (int m = 0; m < 8; ++m) {
                  ql[m] *= fmap[d * nsn + s].rjac[0];
                  qr[m] *= fmap[d * nsn + s].rjac[1];
                }
                gkyl_maxwell_frame_face_flux(
                  gkyl_maxwell_frame_numerical_flux_func(rps[r]), 1.0, c, &face, ql, qr, fhat
                );
                const double *phi_c = &phi_surf[((d * 2 + side) * nsn + s) * nb];
                for (int m = 0; m < 8; ++m) {
                  for (int k = 0; k < nb; ++k) {
                    double t = 2.0 / grid.dx[d] * dgg->surf_weights[s] * phi_c[k] * fhat[m];
                    res[m * nb + k] += side == 1 ? -t : t;
                    scale[m * nb + k] += fabs(t);
                  }
                }
              }
            }
          }
          for (int i = 0; i < 8 * nb; ++i) {
            worst = fmax(worst, fabs(res[i]) / scale[i]);
          }
        }
        TEST_CHECK(worst < 1.0e-12);
        TEST_MSG(
          "%s, %s p%d, rp %d: largest relative residual %.3e", name, tensor ? "tensor" : "ser",
          poly_order, r, worst
        );
      }

      free(scale);
      free(res);
      free(q_u);
      free(q_l);
      free(q_c);
      free(phi_surf);
      free(dphi_vol);
      free(phi_vol);
      gkyl_dg_metric_records_release(rec);
      gkyl_dg_geom_release(dgg);
    }
  }
}

static void
test_mapped_free_stream(void)
{
  check_free_stream(
    2, (double[]){0.5, 0.0}, (double[]){1.5, 0.5 * M_PI}, (int[]){6, 5}, polar_map, "polar"
  );
  check_free_stream(
    2, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, (int[]){7, 6}, wavy2_map, "wavy 2D"
  );
  check_free_stream(
    3, (double[]){1.0, 0.6, 0.0}, (double[]){2.0, 1.4, 1.2}, (int[]){3, 4, 3}, sphere_map,
    "spherical shell"
  );
  check_free_stream(
    3, (double[]){0.0, 0.0, 0.0}, (double[]){1.0, 1.0, 1.0}, (int[]){4, 3, 4}, wavy3_map, "wavy 3D"
  );
}

// The records take the nodes of the geometry. With p + 1 Gauss-Legendre nodes per direction at
// p = 1 (2 per direction, with 3 Gauss-Lobatto nodes per direction of the curl form in 3D) they
// hold 2^(cdim-1) surface and 2^cdim volume nodes per cell, and the projection of the Jacobian of
// the map takes the Jacobian of the geometry at each volume node: the reciprocal rjac of a volume
// node is that of the Jacobian there, and J e^a_i is the Jacobian times the dual vector, on the
// wavy maps.
static void
test_mapped_geom_nodes(void)
{
  for (int cdim = 2; cdim <= 3; ++cdim) {
    struct gkyl_rect_grid grid;
    struct gkyl_range local, local_ext;
    make_grid_on(
      cdim, (double[]){0.0, 0.0, 0.0}, (double[]){1.0, 1.0, 1.0}, (int[]){5, 4, 3}, &grid, &local,
      &local_ext
    );
    struct gkyl_basis basis;
    gkyl_cart_modal_serendip(&basis, cdim, 1);
    struct gkyl_dg_geom *dgg = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
      .grid = &grid,
      .range = &local_ext,
      .nquad = 2,
      .ncurl = 3,
      .mapc2p = cdim == 2 ? wavy2_map : wavy3_map,
    });
    struct gkyl_dg_metric_records *rec =
      gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
        .grid = &grid,
        .conf_basis = &basis,
        .range = &local_ext,
        .dg_geom = dgg,
      });
    int nsn = cdim == 2 ? 2 : 4, nvn = cdim == 2 ? 4 : 8;
    TEST_CHECK(rec->is_mapped && rec->stride == 1 && rec->map_stride == 1);
    TEST_CHECK(rec->num_surf_nodes == nsn && rec->num_vol_nodes == nvn);

    double err_rjac = 0.0, err_dual = 0.0, err_area = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local_ext, iter.idx);
      const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
      const struct gkyl_dg_map_vol *vmap = gkyl_array_cfetch(rec->vol_map, loc);
      for (int n = 0; n < nvn; ++n) {
        err_rjac = fmax(err_rjac, fabs(vmap[n].rjac * vg[n].Jc - 1.0));
        for (int a = 0; a < 3; ++a) {
          for (int i = 0; i < 3; ++i) {
            err_dual = fmax(err_dual, fabs(vmap[n].jac_dual[a][i] - vg[n].Jc * vg[n].dual[a].x[i]));
          }
        }
      }
      for (int d = 0; d < cdim; ++d) {
        const struct gkyl_dg_surf_geom *sg = gkyl_dg_geom_get_surf(dgg, d, iter.idx);
        const struct gkyl_gr_face_frame *frame =
          gkyl_dg_metric_records_face_frames(rec->face, rec->stride, rec->num_surf_nodes, d, loc);
        const struct gkyl_dg_map_face *fmap = gkyl_dg_metric_records_face_map(
          rec->face_map, rec->map_stride, rec->num_surf_nodes, d, loc
        );
        for (int s = 0; s < nsn; ++s) {
          err_area = fmax(err_area, fabs(fmap[s].area - sg[s].area_elem));
          err_area = fmax(err_area, fabs(frame[s].lenr - sg[s].area_elem));
        }
      }
    }
    TEST_CHECK(err_rjac < 1.0e-13);
    TEST_MSG("%dx: largest |rjac Jc - 1| %.3e", cdim, err_rjac);
    TEST_CHECK(err_dual == 0.0);
    TEST_CHECK(err_area < 1.0e-14);
    TEST_MSG("%dx: largest difference of the area element %.3e", cdim, err_area);

    gkyl_dg_metric_records_release(rec);
    gkyl_dg_geom_release(dgg);
  }
}

// A number of surface nodes of its own. With 2 Gauss-Legendre nodes per direction in the volume
// and 3 or 5 per direction of a face (3 Gauss-Lobatto nodes per direction of the curl form), at
// p = 1 on the wavy maps, the records hold the triples and area elements of the geometry at its
// surface nodes and, on each side of a face, the reciprocal of the projection of the Jacobian by
// the volume nodes of that side's cell, traced to the surface node: the state J Q of a uniform Q
// over it is Q. The weak divergence of a uniform flux, from J e^a_i at the volume nodes and the
// normals and areas at the surface nodes, vanishes.
static void
test_mapped_surf_quad(void)
{
  for (int cdim = 2; cdim <= 3; ++cdim) {
    for (int num_surf_quad = 3; num_surf_quad <= 5; num_surf_quad += 2) {
      struct gkyl_rect_grid grid;
      struct gkyl_range local, local_ext;
      make_grid_on(
        cdim, (double[]){0.0, 0.0, 0.0}, (double[]){1.0, 1.0, 1.0}, (int[]){5, 4, 3}, &grid, &local,
        &local_ext
      );
      struct gkyl_basis basis;
      gkyl_cart_modal_serendip(&basis, cdim, 1);
      int nb = basis.num_basis;
      struct gkyl_dg_geom *dgg = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
        .grid = &grid,
        .range = &local_ext,
        .nquad = 2,
        .nquad_surf = num_surf_quad,
        .ncurl = 3,
        .mapc2p = cdim == 2 ? wavy2_map : wavy3_map,
      });
      struct gkyl_dg_metric_records *rec =
        gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
          .grid = &grid,
          .conf_basis = &basis,
          .range = &local_ext,
          .dg_geom = dgg,
        });
      int nsn = (int)pow(num_surf_quad, cdim - 1), nvn = (int)pow(2, cdim);
      TEST_CHECK(rec->num_quad == 2 && rec->num_surf_quad == num_surf_quad);
      TEST_CHECK(rec->num_surf_nodes == nsn && rec->num_vol_nodes == nvn);
      TEST_CHECK(dgg->surf_quad_range.volume == nsn && dgg->vol_quad_range.volume == nvn);

      double *phi_vol = malloc(sizeof(double[nvn * nb]));
      double *dphi_vol = malloc(sizeof(double[nvn * cdim * nb]));
      double *phi_surf = malloc(sizeof(double[cdim * 2 * nsn * nb]));
      basis_at_nodes(&basis, dgg, phi_vol, dphi_vol, phi_surf);

      const double flux[3] = {0.7, -1.3, 0.4};
      double err_frame = 0.0, err_area = 0.0, err_rjac = 0.0, err_div = 0.0;
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &local);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&local_ext, iter.idx);
        const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
        const struct gkyl_dg_map_vol *vmap = gkyl_array_cfetch(rec->vol_map, loc);
        double res[8] = {0.0}, scale[8] = {0.0};
        for (int d = 0; d < cdim; ++d) {
          int idx_l[3], idx_u[3];
          gkyl_copy_int_arr(cdim, iter.idx, idx_l);
          gkyl_copy_int_arr(cdim, iter.idx, idx_u);
          idx_l[d] -= 1;
          idx_u[d] += 1;
          long loc_u = gkyl_range_idx(&local_ext, idx_u);
          const struct gkyl_dg_vol_geom *vg_l = gkyl_dg_geom_get_vol(dgg, idx_l);
          const struct gkyl_dg_surf_geom *sg = gkyl_dg_geom_get_surf(dgg, d, iter.idx);
          const struct gkyl_gr_face_frame *frame =
            gkyl_dg_metric_records_face_frames(rec->face, rec->stride, rec->num_surf_nodes, d, loc);
          const struct gkyl_gr_face_frame *frame_u = gkyl_dg_metric_records_face_frames(
            rec->face, rec->stride, rec->num_surf_nodes, d, loc_u
          );
          const struct gkyl_dg_map_face *fmap = gkyl_dg_metric_records_face_map(
            rec->face_map, rec->map_stride, rec->num_surf_nodes, d, loc
          );
          for (int s = 0; s < nsn; ++s) {
            const double *phi_lo = &phi_surf[((d * 2 + 0) * nsn + s) * nb];
            const double *phi_up = &phi_surf[((d * 2 + 1) * nsn + s) * nb];
            for (int i = 0; i < 3; ++i) {
              err_frame = fmax(err_frame, fabs(frame[s].norm[i] - sg[s].norm.x[i]));
              err_frame = fmax(err_frame, fabs(frame[s].tau1[i] - sg[s].tau1.x[i]));
              err_frame = fmax(err_frame, fabs(frame[s].tau2[i] - sg[s].tau2.x[i]));
            }
            err_area = fmax(err_area, fabs(frame[s].lenr - sg[s].area_elem));
            err_area = fmax(err_area, fabs(fmap[s].area - sg[s].area_elem));

            // Projection of J by the volume nodes of the cell and of the cell below the face, at
            // the surface node.
            double jac_c = 0.0, jac_l = 0.0;
            for (int n = 0; n < nvn; ++n) {
              for (int k = 0; k < nb; ++k) {
                double wphi = dgg->vol_weights[n] * phi_vol[n * nb + k];
                jac_c += wphi * vg[n].Jc * phi_lo[k];
                jac_l += wphi * vg_l[n].Jc * phi_up[k];
              }
            }
            err_rjac = fmax(err_rjac, fabs(fmap[s].rjac[1] * jac_c - 1.0));
            err_rjac = fmax(err_rjac, fabs(fmap[s].rjac[0] * jac_l - 1.0));

            // Flux of the uniform field through the lower face of the cell and through that of
            // its upper neighbor.
            double flux_lo = 0.0, flux_up = 0.0;
            for (int i = 0; i < 3; ++i) {
              flux_lo += frame[s].lenr * frame[s].norm[i] * flux[i];
              flux_up += frame_u[s].lenr * frame_u[s].norm[i] * flux[i];
            }
            for (int k = 0; k < nb; ++k) {
              double term_lo = 2.0 / grid.dx[d] * dgg->surf_weights[s] * phi_lo[k] * flux_lo;
              double term_up = 2.0 / grid.dx[d] * dgg->surf_weights[s] * phi_up[k] * flux_up;
              res[k] += term_lo - term_up;
              scale[k] += fabs(term_lo) + fabs(term_up);
            }
          }
          for (int n = 0; n < nvn; ++n) {
            double flux_a = 0.0;
            for (int i = 0; i < 3; ++i) {
              flux_a += vmap[n].jac_dual[d][i] * flux[i];
            }
            for (int k = 0; k < nb; ++k) {
              res[k] +=
                2.0 / grid.dx[d] * dgg->vol_weights[n] * dphi_vol[(n * cdim + d) * nb + k] * flux_a;
            }
          }
        }
        for (int k = 0; k < nb; ++k) {
          err_div = fmax(err_div, fabs(res[k]) / scale[k]);
        }
      }
      TEST_CHECK(err_frame < 1.0e-14);
      TEST_MSG("%dx, %d surface nodes: triple off by %.3e", cdim, num_surf_quad, err_frame);
      TEST_CHECK(err_area < 1.0e-14);
      TEST_MSG("%dx, %d surface nodes: area element off by %.3e", cdim, num_surf_quad, err_area);
      TEST_CHECK(err_rjac < 1.0e-13);
      TEST_MSG(
        "%dx, %d surface nodes: largest |rjac Pi(J) - 1| %.3e", cdim, num_surf_quad, err_rjac
      );
      TEST_CHECK(err_div < 1.0e-12);
      TEST_MSG(
        "%dx, %d surface nodes: divergence of a uniform flux %.3e", cdim, num_surf_quad, err_div
      );

      free(phi_surf);
      free(dphi_vol);
      free(phi_vol);
      gkyl_dg_metric_records_release(rec);
      gkyl_dg_geom_release(dgg);
    }
  }
}

// The records of a position map with a number of surface nodes of its own: with 2 nodes per
// direction in the volume and 3 per direction of a face they hold, at every surface node of a
// face, the reciprocal of the Jacobian of the cell on each side and the area element of the face
// (the product of the Jacobians of the directions along it); in 1x a face is one node.
static void
test_pos_map_surf_quad(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    struct gkyl_rect_grid grid;
    struct gkyl_range local, local_ext;
    make_grid_on(
      cdim, (double[]){0.0, 0.0, 0.0}, (double[]){1.0, 1.0, 1.0}, (int[]){5, 4, 3}, &grid, &local,
      &local_ext
    );
    struct gkyl_basis basis;
    gkyl_cart_modal_serendip(&basis, cdim, 1);
    struct sep_map_ctx map = {
      .ndim = cdim,
      .shift = {0.3, -0.2, 0.5},
      .scale = {1.4, 0.8, 1.1},
      .bend = {0.3, 0.2, -0.1},
    };
    struct gkyl_array *jacob = sep_jacob_pos(&map, &grid, &local_ext);
    struct gkyl_dg_metric_records *rec =
      gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
        .grid = &grid,
        .conf_basis = &basis,
        .range = &local_ext,
        .num_surf_quad = 3,
        .jacob_pos = jacob,
        .c2p_func = sep_c2p,
        .c2p_func_ctx = &map,
      });
    int nsn = (int)pow(3, cdim - 1);
    TEST_CHECK(!rec->is_mapped && rec->map_stride == 1);
    TEST_CHECK(rec->num_quad == 2 && rec->num_surf_quad == 3);
    TEST_CHECK(rec->num_surf_nodes == nsn && rec->num_vol_nodes == (int)pow(2, cdim));

    double err_rjac = 0.0, err_area = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local_ext, iter.idx);
      const double *jac_c = gkyl_array_cfetch(jacob, loc);
      for (int d = 0; d < cdim; ++d) {
        int idx_l[3];
        gkyl_copy_int_arr(cdim, iter.idx, idx_l);
        idx_l[d] -= 1;
        const double *jac_l = gkyl_array_cfetch(jacob, gkyl_range_idx(&local_ext, idx_l));
        double tot_c = 1.0, tot_l = 1.0, area = 1.0;
        for (int k = 0; k < cdim; ++k) {
          tot_c *= jac_c[2 * k];
          tot_l *= jac_l[2 * k];
          area *= k == d ? 1.0 : jac_c[2 * k];
        }
        const struct gkyl_gr_face_frame *frame =
          gkyl_dg_metric_records_face_frames(rec->face, rec->stride, rec->num_surf_nodes, d, loc);
        const struct gkyl_dg_map_face *fmap = gkyl_dg_metric_records_face_map(
          rec->face_map, rec->map_stride, rec->num_surf_nodes, d, loc
        );
        for (int s = 0; s < nsn; ++s) {
          err_rjac = fmax(err_rjac, fabs(fmap[s].rjac[1] * tot_c - 1.0));
          err_rjac = fmax(err_rjac, fabs(fmap[s].rjac[0] * tot_l - 1.0));
          err_area = fmax(err_area, fabs(fmap[s].area / area - 1.0));
          err_area = fmax(err_area, fabs(frame[s].lenr / area - 1.0));
        }
      }
    }
    TEST_CHECK(err_rjac < 1.0e-13);
    TEST_MSG("%dx: largest |rjac J - 1| %.3e", cdim, err_rjac);
    TEST_CHECK(err_area < 1.0e-13);
    TEST_MSG("%dx: area element off by %.3e", cdim, err_area);

    gkyl_dg_metric_records_release(rec);
    gkyl_array_release(jacob);
  }
}

// Largest departure of a frame from orthonormality in a metric, and of its normal, lenr and shift
// from gamma^{dir,i} / sqrt(gamma^{dir,dir}), alpha sqrt(gamma^{dir,dir}) and beta^dir: the frame of
// gkyl_gr_metric_point_face_frame for the direction dir.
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
  for (int i = 0; i < 3; ++i) {
    err = fmax(err, fabs(frame->norm[i] - inv[dir][i] / sqrt(inv[dir][dir])));
  }
  err = fmax(err, fabs(frame->lenr - mp->lapse * sqrt(inv[dir][dir])));
  err = fmax(err, fabs(frame->shift[0] - mp->shift[dir]));
  return err;
}

// Records of a Kerr black hole on the grid without a map: at the nodes of the faces and at the cell
// centers, the frames of the spacetime there, and at the centers also that of the coordinate
// directions; at the volume nodes, its metric and, with the terms of a fluid, the metric with the
// gradient of the slab and the frame of the coordinate directions. With the terms of a fluid the
// lenr and shift of the frames of the faces carry sqrt(gamma) of the node.
static void
test_spacetime(void)
{
  struct gkyl_gr_spacetime *st = make_blackhole();
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int poly_order = 1; poly_order <= 2; ++poly_order) {
      struct gkyl_rect_grid grid;
      struct gkyl_range local_ext;
      make_grid(cdim, &grid, &local_ext);
      struct gkyl_basis basis;
      gkyl_cart_modal_serendip(&basis, cdim, poly_order);
      int nsn = (int)pow(poly_order + 1, cdim - 1), nvn = (int)pow(poly_order + 1, cdim);
      struct gkyl_gr_spacetime_eval_ctx eval_ctx = {.spacetime = st, .ndim = cdim};
      struct gkyl_dg_metric_records *rec[2];
      for (int k = 0; k < 2; ++k) {
        rec[k] = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
          .grid = &grid,
          .conf_basis = &basis,
          .range = &local_ext,
          .metric_func = gkyl_gr_spacetime_eval_metric_point,
          .metric_ctx = &eval_ctx,
          .with_center = true,
          .with_fluid_terms = k == 1,
        });
        TEST_CHECK(rec[k]->stride == 1);
        TEST_CHECK(rec[k]->num_surf_nodes == nsn && rec[k]->num_vol_nodes == nvn);
      }
      TEST_CHECK(rec[0]->node_geom == 0);
      TEST_CHECK(rec[1]->node_geom->size == local_ext.volume);
      check_unmapped_terms(rec[0]);

      double err_face = 0.0, err_metric = 0.0, err_node = 0.0, err_frame = 0.0, err_center = 0.0;
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &local_ext);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&local_ext, iter.idx);
        double xmid[3] = {0.0}, x[3];
        gkyl_rect_grid_cell_center(&grid, iter.idx, xmid);
        struct gkyl_gr_metric_point mp;
        for (int k = 0; k < 2; ++k) {
          const struct gkyl_gr_face_frame *frame = gkyl_array_cfetch(rec[k]->face, loc);
          const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(rec[k]->vol, loc);
          const struct gkyl_gr_face_frame *center = gkyl_array_cfetch(rec[k]->center, loc);
          for (int d = 0; d < cdim; ++d) {
            for (int s = 0; s < nsn; ++s) {
              node_position(poly_order + 1, &grid, xmid, d, s, x);
              gkyl_gr_spacetime_metric_point(st, 0.0, x[0], x[1], x[2], &mp);
              double inv[3][3], area = k == 1 ? sqrt(gkyl_gr_metric_point_inv(&mp, inv)) : 1.0;
              struct gkyl_gr_face_frame unit = frame[d * nsn + s];
              unit.lenr = unit.lenr / area;
              for (int i = 0; i < 3; ++i) {
                unit.shift[i] = unit.shift[i] / area;
              }
              err_face = fmax(err_face, frame_error(&mp, &unit, d));
            }
            gkyl_gr_spacetime_metric_point(st, 0.0, xmid[0], xmid[1], xmid[2], &mp);
            err_center = fmax(err_center, frame_error(&mp, &center[d], d));
          }
          err_center = fmax(err_center, frame_error(&mp, &center[cdim], 0));
          for (int n = 0; n < nvn; ++n) {
            node_position(poly_order + 1, &grid, xmid, cdim, n, x);
            gkyl_gr_spacetime_metric_point(st, 0.0, x[0], x[1], x[2], &mp);
            err_metric = fmax(err_metric, node_metric_error(&mp, &metric[n]));
          }
        }
        const struct gkyl_gr_node_geom *node = gkyl_array_cfetch(rec[1]->node_geom, loc);
        for (int n = 0; n < nvn; ++n) {
          node_position(poly_order + 1, &grid, xmid, cdim, n, x);
          gkyl_gr_spacetime_metric_point(st, 0.0, x[0], x[1], x[2], &mp);
          gkyl_gr_metric_point_slab(cdim, &mp);
          err_node = fmax(
            err_node,
            max_abs_diff(
              sizeof(mp) / sizeof(double), (const double *)&node[n].metric, (const double *)&mp
            )
          );
          err_frame = fmax(err_frame, frame_error(&mp, &node[n].frame, 0));
        }
      }
      TEST_CHECK(err_face < 1.0e-13);
      TEST_MSG("frames of the faces, %dx p%d: %.3e", cdim, poly_order, err_face);
      TEST_CHECK(err_metric < 1.0e-14);
      TEST_MSG("metric of the volume nodes, %dx p%d: %.3e", cdim, poly_order, err_metric);
      TEST_CHECK(err_node < 1.0e-14);
      TEST_MSG("gradient at the volume nodes, %dx p%d: %.3e", cdim, poly_order, err_node);
      TEST_CHECK(err_frame < 1.0e-13);
      TEST_MSG("frames of the volume nodes, %dx p%d: %.3e", cdim, poly_order, err_frame);
      TEST_CHECK(err_center < 1.0e-13);
      TEST_MSG("frames of the cell centers, %dx p%d: %.3e", cdim, poly_order, err_center);

      gkyl_dg_metric_records_release(rec[0]);
      gkyl_dg_metric_records_release(rec[1]);
    }
  }
  gkyl_gr_spacetime_release(st);
}

// Frames of the cell centers of mapped grids:
// - of an affine map with non-orthogonal tangents in the spacetime of a Kerr black hole, that of
//   gkyl_gr_metric_point_face_frame for the metric at the image of the center and the triple of the
//   faces of the geometry, which is the same at every node;
// - of the polar map in flat space, the radial and azimuthal directions at the angle of the center
//   with lenr 1.
static void
test_mapped_center(void)
{
  struct gkyl_gr_spacetime *st = make_blackhole();
  for (int cdim = 1; cdim <= 3; ++cdim) {
    struct gkyl_rect_grid grid;
    struct gkyl_range local_ext;
    make_grid(cdim, &grid, &local_ext);
    struct gkyl_basis basis;
    gkyl_cart_modal_serendip(&basis, cdim, 1);
    struct gkyl_dg_geom *dgg = make_geom(&grid, &local_ext, 1, affine_map, &cdim);
    struct gkyl_gr_spacetime_eval_ctx eval_ctx = {.spacetime = st, .ndim = cdim};
    struct gkyl_dg_metric_records *rec =
      gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
        .grid = &grid,
        .conf_basis = &basis,
        .range = &local_ext,
        .dg_geom = dgg,
        .metric_func = gkyl_gr_spacetime_eval_metric_point,
        .metric_ctx = &eval_ctx,
        .with_center = true,
      });
    double err = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      double xmid[3] = {0.0}, x[3] = {0.0};
      gkyl_rect_grid_cell_center(&grid, iter.idx, xmid);
      affine_map(0.0, xmid, x, &cdim);
      struct gkyl_gr_metric_point mp;
      gkyl_gr_spacetime_metric_point(st, 0.0, x[0], x[1], x[2], &mp);
      const struct gkyl_gr_face_frame *center =
        gkyl_array_cfetch(rec->center, gkyl_range_idx(&local_ext, iter.idx));
      for (int d = 0; d < cdim; ++d) {
        const struct gkyl_dg_surf_geom *sg = gkyl_dg_geom_get_surf(dgg, d, iter.idx);
        struct gkyl_gr_face_frame frame;
        gkyl_gr_metric_point_face_frame(&mp, sg->norm.x, sg->tau1.x, sg->tau2.x, &frame);
        err = fmax(
          err, max_abs_diff(
                 sizeof(frame) / sizeof(double), (const double *)&center[d], (const double *)&frame
               )
        );
      }
    }
    TEST_CHECK(err < 1.0e-12);
    TEST_MSG("affine map in a black hole spacetime, %dx: %.3e", cdim, err);
    gkyl_dg_metric_records_release(rec);
    gkyl_dg_geom_release(dgg);
  }
  gkyl_gr_spacetime_release(st);

  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  make_grid_on(
    2, (double[]){0.5, 0.0}, (double[]){1.5, 0.5 * M_PI}, (int[]){4, 5}, &grid, &local, &local_ext
  );
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 2, 1);
  struct gkyl_dg_geom *dgg = make_geom(&grid, &local_ext, 1, polar_map, 0);
  struct gkyl_dg_metric_records *rec =
    gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
      .grid = &grid,
      .conf_basis = &basis,
      .range = &local_ext,
      .dg_geom = dgg,
      .with_center = true,
    });
  double err = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    double xmid[2];
    gkyl_rect_grid_cell_center(&grid, iter.idx, xmid);
    const struct gkyl_gr_face_frame *center =
      gkyl_array_cfetch(rec->center, gkyl_range_idx(&local_ext, iter.idx));
    const double norm[2][3] = {
      {cos(xmid[1]), sin(xmid[1]), 0.0}, {-sin(xmid[1]), cos(xmid[1]), 0.0}
    };
    for (int d = 0; d < 2; ++d) {
      err = fmax(err, max_abs_diff(3, center[d].norm, norm[d]));
      err = fmax(err, fabs(center[d].lenr - 1.0));
    }
  }
  TEST_CHECK(err < 1.0e-12);
  TEST_MSG("polar map: %.3e", err);
  gkyl_dg_metric_records_release(rec);
  gkyl_dg_geom_release(dgg);
}

// The volume nodes of the records are in the node order of gkyl_dg_conf_nodal: the node values of
// the expansion of x in a cell are the positions of the nodes whose metric the records hold, which
// the lapse of the Kerr hole identifies along the x axis.
static void
test_node_order(void)
{
  struct gkyl_gr_spacetime *st = make_blackhole();
  struct gkyl_rect_grid grid;
  struct gkyl_range local_ext;
  make_grid(1, &grid, &local_ext);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, 1);
  struct gkyl_gr_spacetime_eval_ctx eval_ctx = {.spacetime = st, .ndim = 1};
  struct gkyl_dg_metric_records *rec =
    gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
      .grid = &grid,
      .conf_basis = &basis,
      .range = &local_ext,
      .metric_func = gkyl_gr_spacetime_eval_metric_point,
      .metric_ctx = &eval_ctx,
    });
  int idx[1] = {2};
  double xc[1], f[2], fn[2];
  gkyl_rect_grid_cell_center(&grid, idx, xc);
  // Expansion of x in the cell.
  f[0] = xc[0] * sqrt(2.0);
  f[1] = 0.5 * grid.dx[0] * sqrt(2.0 / 3.0);
  dg_conf_nodal_conf_to_nodal_1x_ser_p1(f, fn);
  const struct gkyl_gr_node_metric *metric =
    gkyl_array_cfetch(rec->vol, gkyl_range_idx(&local_ext, idx));
  for (int n = 0; n < 2; ++n) {
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(st, 0.0, fn[n], 0.0, 0.0, &mp);
    TEST_CHECK(fabs(metric[n].lapse - mp.lapse) < 1.0e-14);
  }
  TEST_CHECK(fn[0] < fn[1]);
  gkyl_dg_metric_records_release(rec);
  gkyl_gr_spacetime_release(st);
}

// Records of the metric function of the Minkowski spacetime: the frames of the faces and of the
// cell centers are those of the uniform records, the flat triples with lenr 1 and no shift, to the
// last bit in 1x and 2x; in 3x the flat normals are unit vectors only to round-off, and the frame
// normalises them. The frames of the volume nodes are the coordinate triple.
static void
test_minkowski(void)
{
  struct gkyl_gr_spacetime *st = gkyl_gr_minkowski_new(false);
  for (int cdim = 1; cdim <= 3; ++cdim) {
    struct gkyl_rect_grid grid;
    struct gkyl_range local_ext;
    make_grid(cdim, &grid, &local_ext);
    struct gkyl_basis basis;
    gkyl_cart_modal_serendip(&basis, cdim, 1);
    int nsn = (int)pow(2, cdim - 1), nvn = (int)pow(2, cdim);
    struct gkyl_gr_spacetime_eval_ctx eval_ctx = {.spacetime = st, .ndim = cdim};
    struct gkyl_dg_metric_records *rec =
      gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
        .grid = &grid,
        .conf_basis = &basis,
        .range = &local_ext,
        .metric_func = gkyl_gr_spacetime_eval_metric_point,
        .metric_ctx = &eval_ctx,
        .with_center = true,
        .with_fluid_terms = true,
      });
    struct gkyl_wave_geom *wg = gkyl_wave_geom_new(&grid, &local_ext, 0, 0, false);
    double tol = cdim < 3 ? 0.0 : 4.0e-16;
    bool is_same = true;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local_ext, iter.idx);
      const struct gkyl_wave_cell_geom *flat = gkyl_wave_geom_get(wg, iter.idx);
      const struct gkyl_gr_face_frame *frame = gkyl_array_cfetch(rec->face, loc);
      const struct gkyl_gr_face_frame *center = gkyl_array_cfetch(rec->center, loc);
      const struct gkyl_gr_node_geom *node = gkyl_array_cfetch(rec->node_geom, loc);
      for (int n = 0; n < nvn; ++n) {
        for (int i = 0; i < 3; ++i) {
          is_same = is_same && node[n].frame.norm[i] == (i == 0 ? 1.0 : 0.0) &&
                    node[n].frame.tau1[i] == (i == 1 ? 1.0 : 0.0) &&
                    node[n].frame.tau2[i] == (i == 2 ? 1.0 : 0.0);
        }
      }
      for (int dir = 0; dir < cdim; ++dir) {
        for (int r = 0; r <= nsn; ++r) {
          // The surface nodes of the face, then the center.
          const struct gkyl_gr_face_frame *fr = r < nsn ? &frame[dir * nsn + r] : &center[dir];
          for (int i = 0; i < 3; ++i) {
            is_same = is_same && fabs(fr->norm[i] - flat->norm[dir][i]) <= tol &&
                      fabs(fr->tau1[i] - flat->tau1[dir][i]) <= tol &&
                      fabs(fr->tau2[i] - flat->tau2[dir][i]) <= tol && fr->shift[i] == 0.0;
          }
          is_same = is_same && fabs(fr->lenr - 1.0) <= tol;
        }
      }
    }
    TEST_CHECK(is_same);
    TEST_MSG("Minkowski spacetime, %dx", cdim);
    gkyl_wave_geom_release(wg);
    gkyl_dg_metric_records_release(rec);
  }
  gkyl_gr_spacetime_release(st);
}

// Metric of the mask test: that of a Schwarzschild hole in Cartesian Kerr-Schild coordinates
// (ctx: a struct mask_metric_ctx); it counts its calls and keeps the smallest radius it is read
// at.
struct mask_metric_ctx {
  struct gkyl_gr_spacetime_eval_ctx eval_ctx;
  long num_calls;
  double r_min;
};

static void
mask_metric(double t, const double *xn, double *fout, void *ctx)
{
  struct mask_metric_ctx *mc = ctx;
  mc->num_calls += 1;
  mc->r_min = fmin(mc->r_min, sqrt(xn[0] * xn[0] + xn[1] * xn[1]));
  gkyl_gr_spacetime_eval_metric_point(t, xn, fout, &mc->eval_ctx);
}

// With a mask the metric is read at the volume nodes of the live cells and on the faces of the
// live cells only: their records are those without a mask bit for bit, the other nodes have the
// records of flat space, and no point inside of the block of excised cells is read.
static void
test_mask(void)
{
  // A 2x grid around a hole at the origin, which is a corner of four cells; the block of the
  // 4 x 4 cells around it is excised, and holds the horizon (radius 2 M = 0.5).
  int cells[] = {8, 8}, nghost[] = {1, 1};
  double lower[] = {-2.0, -2.0}, upper[] = {2.0, 2.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 2, 1);
  struct gkyl_gr_spacetime *hole = gkyl_gr_blackhole_new(false, 0.25, 0.0, 0.0, 0.0, 0.0);

  struct gkyl_array *indicator = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    bool is_excised = iter.idx[0] >= 3 && iter.idx[0] <= 6 && iter.idx[1] >= 3 && iter.idx[1] <= 6;
    double *ind = gkyl_array_fetch(indicator, gkyl_range_idx(&local_ext, iter.idx));
    ind[0] = is_excised ? 0.0 : 2.0;
  }
  struct gkyl_dg_array_mask *mask = gkyl_dg_array_mask_new((struct gkyl_dg_array_mask_inp){
    .type = GKYL_DG_ARRAY_MASK_C0_GREATER,
    .threshold = 0.5,
    .conf_rng = &local_ext,
    .conf_rng_ext = &local_ext,
  });
  gkyl_dg_array_mask_advance(mask, indicator);

  struct gkyl_dg_metric_records *rec[2];
  struct mask_metric_ctx mc[2];
  for (int with_mask = 0; with_mask < 2; ++with_mask) {
    mc[with_mask] =
      (struct mask_metric_ctx){.eval_ctx = {.spacetime = hole, .ndim = 2}, .r_min = 100.0};
    rec[with_mask] = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
      .grid = &grid,
      .conf_basis = &basis,
      .range = &local_ext,
      .metric_func = mask_metric,
      .metric_ctx = &mc[with_mask],
      .mask = with_mask ? mask : 0,
      .with_center = true,
      .with_fluid_terms = true,
    });
  }
  // Without a mask the nodes next to the hole are read; with it nothing inside the ring of the
  // rim cells is: the nodes of the faces of the block are at least 1 from the origin.
  TEST_CHECK(mc[0].r_min < 0.3);
  TEST_CHECK(mc[1].r_min >= 1.0);
  TEST_CHECK(mc[1].num_calls < mc[0].num_calls);

  int nvn = rec[0]->num_vol_nodes, nsn = rec[0]->num_surf_nodes;
  size_t vol_sz = sizeof(struct gkyl_gr_node_metric[nvn]);
  size_t face_sz = sizeof(struct gkyl_gr_face_frame[nsn]);
  int num_live = 0, num_excised = 0, num_rim_faces = 0, num_flat_faces = 0;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    bool is_live;
    gkyl_dg_array_mask_eval_idx(mask, iter.idx, &is_live);
    const struct gkyl_gr_node_metric *vol_plain = gkyl_array_cfetch(rec[0]->vol, loc);
    const struct gkyl_gr_node_metric *vol_mask = gkyl_array_cfetch(rec[1]->vol, loc);
    if (is_live) {
      TEST_CHECK(memcmp(vol_plain, vol_mask, vol_sz) == 0);
      TEST_CHECK(
        memcmp(
          gkyl_array_cfetch(rec[0]->node_geom, loc), gkyl_array_cfetch(rec[1]->node_geom, loc),
          sizeof(struct gkyl_gr_node_geom[nvn])
        ) == 0
      );
      num_live += 1;
    } else {
      for (int n = 0; n < nvn; ++n) {
        TEST_CHECK(vol_mask[n].lapse == 1.0 && vol_mask[n].sqrt_det == 1.0);
        TEST_CHECK(vol_mask[n].shift[0] == 0.0 && vol_mask[n].metric[0] == 1.0);
        TEST_CHECK(vol_plain[n].lapse < 1.0);
      }
      num_excised += 1;
    }
    for (int d = 0; d < 2; ++d) {
      // The lower face in direction d: read when the cell or the cell below it is live.
      bool is_live_l = is_live;
      if (iter.idx[d] > local_ext.lower[d]) {
        int idx_l[2] = {iter.idx[0], iter.idx[1]};
        idx_l[d] -= 1;
        gkyl_dg_array_mask_eval_idx(mask, idx_l, &is_live_l);
      }
      const struct gkyl_gr_face_frame *face_plain =
        gkyl_dg_metric_records_face_frames(rec[0]->face, rec[0]->stride, nsn, d, loc);
      const struct gkyl_gr_face_frame *face_mask =
        gkyl_dg_metric_records_face_frames(rec[1]->face, rec[1]->stride, nsn, d, loc);
      if (is_live || is_live_l) {
        TEST_CHECK(memcmp(face_plain, face_mask, face_sz) == 0);
        num_rim_faces += !is_live || !is_live_l;
      } else {
        // flat space on a unit grid cell: no shift, and the frame of the coordinate directions
        for (int s = 0; s < nsn; ++s) {
          TEST_CHECK(face_mask[s].shift[0] == 0.0 && face_mask[s].norm[d] == 1.0);
          TEST_CHECK(face_plain[s].shift[0] != 0.0 || face_plain[s].shift[1] != 0.0);
        }
        num_flat_faces += 1;
      }
    }
  }
  TEST_CHECK(num_excised == 16 && num_live == local_ext.volume - 16);
  // 4 faces on each of the four sides of the block; 12 faces in each direction inside of it
  TEST_CHECK(num_rim_faces == 16 && num_flat_faces == 24);

  for (int i = 0; i < 2; ++i) {
    gkyl_dg_metric_records_release(rec[i]);
  }
  gkyl_dg_array_mask_release(mask);
  gkyl_array_release(indicator);
  gkyl_gr_spacetime_release(hole);
}

TEST_LIST = {
  {"uniform", test_uniform},
  {"frames_and_metric", test_frames_and_metric},
  {"spacetime", test_spacetime},
  {"node_order", test_node_order},
  {"minkowski", test_minkowski},
  {"map_sources", test_map_sources},
  {"map_sources_separable", test_map_sources_separable},
  {"mapped_affine_fv", test_mapped_affine_fv},
  {"mapped_free_stream", test_mapped_free_stream},
  {"mapped_geom_nodes", test_mapped_geom_nodes},
  {"mapped_surf_quad", test_mapped_surf_quad},
  {"pos_map_surf_quad", test_pos_map_surf_quad},
  {"mapped_center", test_mapped_center},
  {"mask", test_mask},
  {NULL, NULL}
};

#include <acutest.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_spacetime_eval.h>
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

// The terms of the map of a grid without a map in every element of the records: unit reciprocals
// of the Jacobian and J e^a_i the identity.
static void
check_unmapped_terms(const struct gkyl_dg_metric_records *rec)
{
  TEST_CHECK(!rec->is_mapped);
  TEST_CHECK(rec->map_stride == 0);
  TEST_CHECK(rec->num_face_map_rec == 1 && rec->num_vol_map_rec == 1);
  TEST_CHECK(rec->face_map->size == 1 && rec->vol_map->size == 1);
  const struct gkyl_dg_map_face *fmap = gkyl_array_cfetch(rec->face_map, 0);
  for (int d = 0; d < rec->cdim; ++d) {
    TEST_CHECK(fmap[d].rjac[0] == 1.0 && fmap[d].rjac[1] == 1.0 && fmap[d].area == 1.0);
  }
  const struct gkyl_dg_map_vol *vmap = gkyl_array_cfetch(rec->vol_map, 0);
  TEST_CHECK(vmap->rjac == 1.0);
  for (int a = 0; a < 3; ++a) {
    for (int i = 0; i < 3; ++i) {
      TEST_CHECK(vmap->jac_dual[a][i] == (a == i ? 1.0 : 0.0));
    }
  }
}

// Uniform records: one face element holding the flat triple of each direction with lapse and lenr
// 1 and no shift, and one volume record with the identity metric.
static void
test_uniform(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int poly_order = 1; poly_order <= 2; ++poly_order) {
      struct gkyl_rect_grid grid;
      struct gkyl_range local_ext;
      make_grid(cdim, &grid, &local_ext);
      struct gkyl_basis basis;
      gkyl_cart_modal_serendip(&basis, cdim, poly_order);
      struct gkyl_dg_metric_records *rec =
        gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
          .grid = &grid,
          .conf_basis = &basis,
          .range = &local_ext,
          .with_center = true,
        });
      TEST_CHECK(rec->stride == 0);
      TEST_CHECK(rec->node_geom == 0);
      TEST_CHECK(rec->center->size == 1);
      TEST_CHECK(rec->num_face_rec == 1);
      TEST_CHECK(rec->num_vol_rec == 1);
      TEST_CHECK(rec->num_surf_nodes == (int)pow(poly_order + 1, cdim - 1));
      TEST_CHECK(rec->num_vol_nodes == (int)pow(poly_order + 1, cdim));
      TEST_CHECK(rec->face->size == 1);
      TEST_CHECK(rec->vol->size == 1);

      struct gkyl_wave_geom *wg = gkyl_wave_geom_new(&grid, &local_ext, 0, 0, false);
      const struct gkyl_wave_cell_geom *flat = gkyl_wave_geom_get(wg, local_ext.lower);
      const struct gkyl_gr_face_frame *frame = gkyl_array_cfetch(rec->face, 0);
      for (int dir = 0; dir < cdim; ++dir) {
        for (int i = 0; i < 3; ++i) {
          TEST_CHECK(frame[dir].norm[i] == flat->norm[dir][i]);
          TEST_CHECK(frame[dir].tau1[i] == flat->tau1[dir][i]);
          TEST_CHECK(frame[dir].tau2[i] == flat->tau2[dir][i]);
          TEST_CHECK(frame[dir].shift[i] == 0.0);
        }
        TEST_CHECK(frame[dir].lapse == 1.0);
        TEST_CHECK(frame[dir].lenr == 1.0);
      }
      // The frames of the cell centers are those of the faces.
      const struct gkyl_gr_face_frame *center = gkyl_array_cfetch(rec->center, 0);
      TEST_CHECK(memcmp(center, frame, cdim * sizeof(struct gkyl_gr_face_frame)) == 0);
      gkyl_wave_geom_release(wg);

      const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(rec->vol, 0);
      const double ident[6] = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0};
      TEST_CHECK(metric->lapse == 1.0);
      TEST_CHECK(metric->sqrt_det == 1.0);
      for (int i = 0; i < 3; ++i) {
        TEST_CHECK(metric->shift[i] == 0.0);
      }
      check_unmapped_terms(rec);
      for (int c = 0; c < 6; ++c) {
        TEST_CHECK(metric->metric[c] == ident[c]);
        TEST_CHECK(metric->metric_inv[c] == ident[c]);
      }
      gkyl_dg_metric_records_release(rec);
    }
  }
}

// Random geometry at num_nodes nodes, in the layout of the node arrays (value c of node n at
// n + num_nodes c): a metric with diagonal in [1, 2] and off-diagonal in [-0.45, 0.45] (a
// non-orthogonal chart, positive definite by diagonal dominance), its inverse and sqrt(det), lapse
// in [0.5, 1.5], shift in [-0.3, 0.3].
static void
random_geom(
  int num_nodes, double *lapse, double *shift, double *h_ij, double *h_ij_inv, double *det_h
)
{
  const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  for (int n = 0; n < num_nodes; ++n) {
    double g[3][3];
    for (int i = 0; i < 3; ++i) {
      g[i][i] = rand_range(1.0, 2.0);
      for (int j = i + 1; j < 3; ++j) {
        g[i][j] = g[j][i] = rand_range(-0.45, 0.45);
      }
    }
    double cof[3][3];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        int i1 = (i + 1) % 3, i2 = (i + 2) % 3, j1 = (j + 1) % 3, j2 = (j + 2) % 3;
        cof[i][j] = g[i1][j1] * g[i2][j2] - g[i1][j2] * g[i2][j1];
      }
    }
    double det = g[0][0] * cof[0][0] + g[0][1] * cof[0][1] + g[0][2] * cof[0][2];
    for (int c = 0; c < 6; ++c) {
      h_ij[c * num_nodes + n] = g[comp[c][0]][comp[c][1]];
      h_ij_inv[c * num_nodes + n] = cof[comp[c][1]][comp[c][0]] / det;
    }
    det_h[n] = sqrt(det);
    lapse[n] = rand_range(0.5, 1.5);
    for (int i = 0; i < 3; ++i) {
      shift[i * num_nodes + n] = rand_range(-0.3, 0.3);
    }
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
  return gkyl_maxwell_frame_face_flux(rp_type, tau, c, &face, ql, qr, flux);
}

// Records of a random geometry. The fluxes through the frames of the records agree to round-off
// with the fluxes through the frames of the cyclic triple (e_d, e_(d+1), e_(d+2)) of each face,
// for the Lax and Roe solvers, c = 2 and random states; the volume records hold the values of the
// node arrays.
static void
test_frames_and_metric(void)
{
  srand(5);
  const int ncomp[5] = {1, 3, 6, 6, 1};
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int poly_order = 1; poly_order <= 2; ++poly_order) {
      struct gkyl_rect_grid grid;
      struct gkyl_range local_ext;
      make_grid(cdim, &grid, &local_ext);
      struct gkyl_basis basis;
      gkyl_cart_modal_serendip(&basis, cdim, poly_order);
      int nsn = (int)pow(poly_order + 1, cdim - 1), nvn = (int)pow(poly_order + 1, cdim);

      // Node arrays: k = 0..4 for lapse, shift, h_ij, h_ij_inv, det_h; block d < cdim for the
      // surface nodes of direction d, block cdim for the volume nodes.
      struct gkyl_array *arr[4][5];
      struct gkyl_surf_and_vol_node_arrays nodes[5];
      for (int k = 0; k < 5; ++k) {
        nodes[k] = (struct gkyl_surf_and_vol_node_arrays){0};
        for (int d = 0; d <= cdim; ++d) {
          int nn = d < cdim ? nsn : nvn;
          arr[d][k] = gkyl_array_new(GKYL_DOUBLE, ncomp[k] * nn, local_ext.volume);
        }
        nodes[k].nodal_arr_surf_x_host = arr[0][k];
        nodes[k].nodal_arr_surf_y_host = cdim > 1 ? arr[1][k] : 0;
        nodes[k].nodal_arr_surf_z_host = cdim > 2 ? arr[2][k] : 0;
        nodes[k].nodal_arr_vol_host = arr[cdim][k];
      }
      for (long loc = 0; loc < local_ext.volume; ++loc) {
        for (int d = 0; d <= cdim; ++d) {
          int nn = d < cdim ? nsn : nvn;
          double *v[5];
          for (int k = 0; k < 5; ++k) {
            v[k] = gkyl_array_fetch(arr[d][k], loc);
          }
          random_geom(nn, v[0], v[1], v[2], v[3], v[4]);
        }
      }

      struct gkyl_dg_metric_records *rec =
        gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
          .grid = &grid,
          .conf_basis = &basis,
          .range = &local_ext,
          .lapse = &nodes[0],
          .shift = &nodes[1],
          .h_ij = &nodes[2],
          .h_ij_inv = &nodes[3],
          .det_h = &nodes[4],
        });
      TEST_CHECK(rec->stride == 1);
      TEST_CHECK(rec->num_face_rec == nsn);
      TEST_CHECK(rec->num_vol_rec == nvn);
      TEST_CHECK(rec->face->size == local_ext.volume);
      TEST_CHECK(rec->vol->size == local_ext.volume);
      check_unmapped_terms(rec);

      const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
      const enum gkyl_maxwell_frame_rp rps[2] = {
        GKYL_MAXWELL_FRAME_RP_LAX, GKYL_MAXWELL_FRAME_RP_ROE
      };
      double c = 2.0, e_fact = 1.3, b_fact = 0.7;
      for (long loc = 0; loc < local_ext.volume; ++loc) {
        const struct gkyl_gr_face_frame *frame = gkyl_array_cfetch(rec->face, loc);
        for (int dir = 0; dir < cdim; ++dir) {
          const double *lapse = gkyl_array_cfetch(arr[dir][0], loc);
          const double *shift = gkyl_array_cfetch(arr[dir][1], loc);
          const double *h_ij = gkyl_array_cfetch(arr[dir][2], loc);
          for (int n = 0; n < nsn; ++n) {
            struct gkyl_gr_metric_point mp = {0};
            mp.lapse = lapse[n];
            for (int i = 0; i < 3; ++i) {
              mp.shift[i] = shift[i * nsn + n];
            }
            for (int cc = 0; cc < 6; ++cc) {
              int i = comp[cc][0], j = comp[cc][1];
              mp.metric[i][j] = mp.metric[j][i] = h_ij[cc * nsn + n];
            }
            double norm[3] = {0.0}, tau1[3] = {0.0}, tau2[3] = {0.0};
            norm[dir] = 1.0;
            tau1[(dir + 1) % 3] = 1.0;
            tau2[(dir + 2) % 3] = 1.0;
            struct gkyl_gr_face_frame cyc;
            gkyl_gr_metric_point_face_frame(&mp, norm, tau1, tau2, &cyc);

            const struct gkyl_gr_face_frame *fr = &frame[dir * nsn + n];
            TEST_CHECK(fr->lapse == cyc.lapse);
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
        const double *lapse = gkyl_array_cfetch(arr[cdim][0], loc);
        const double *shift = gkyl_array_cfetch(arr[cdim][1], loc);
        const double *h_ij = gkyl_array_cfetch(arr[cdim][2], loc);
        const double *h_ij_inv = gkyl_array_cfetch(arr[cdim][3], loc);
        const double *det_h = gkyl_array_cfetch(arr[cdim][4], loc);
        for (int n = 0; n < nvn; ++n) {
          TEST_CHECK(metric[n].lapse == lapse[n]);
          TEST_CHECK(metric[n].sqrt_det == det_h[n]);
          for (int i = 0; i < 3; ++i) {
            TEST_CHECK(metric[n].shift[i] == shift[i * nvn + n]);
          }
          for (int cc = 0; cc < 6; ++cc) {
            TEST_CHECK(metric[n].metric[cc] == h_ij[cc * nvn + n]);
            TEST_CHECK(metric[n].metric_inv[cc] == h_ij_inv[cc * nvn + n]);
          }
        }
      }

      gkyl_dg_metric_records_release(rec);
      for (int k = 0; k < 5; ++k) {
        for (int d = 0; d <= cdim; ++d) {
          gkyl_array_release(arr[d][k]);
        }
      }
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

static double
max_abs_diff(int n, const double *a, const double *b)
{
  double err = 0.0;
  for (int i = 0; i < n; ++i) {
    err = fmax(err, fabs(a[i] - b[i]));
  }
  return err;
}

// Records of the identity map: the frames of the uniform records with lenr 1 and no shift, the
// metric of the Minkowski spacetime, and J e^a_i and the reciprocals of the Jacobian the identity
// and 1, to round-off.
static void
test_mapped_identity(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int poly_order = 1; poly_order <= 2; ++poly_order) {
      struct gkyl_rect_grid grid;
      struct gkyl_range local_ext;
      make_grid(cdim, &grid, &local_ext);
      struct gkyl_basis basis;
      gkyl_cart_modal_serendip(&basis, cdim, poly_order);
      int nsn = (int)pow(poly_order + 2, cdim - 1), nvn = (int)pow(poly_order + 2, cdim);
      struct gkyl_dg_metric_records *rec_u =
        gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
          .grid = &grid,
          .conf_basis = &basis,
          .range = &local_ext,
        });
      struct gkyl_dg_geom *dgg = make_geom(&grid, &local_ext, poly_order, 0, 0);
      struct gkyl_dg_metric_records *rec =
        gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
          .grid = &grid,
          .conf_basis = &basis,
          .range = &local_ext,
          .dg_geom = dgg,
        });
      TEST_CHECK(rec->is_mapped && rec->stride == 1 && rec->map_stride == 1);
      TEST_CHECK(rec->num_face_rec == nsn && rec->num_face_map_rec == nsn);
      TEST_CHECK(rec->num_vol_rec == nvn && rec->num_vol_map_rec == nvn);
      TEST_CHECK(rec->face->size == local_ext.volume);
      TEST_CHECK(rec->face_map->size == local_ext.volume);
      TEST_CHECK(rec->vol_map->size == local_ext.volume);

      const struct gkyl_gr_face_frame *frame_u = gkyl_array_cfetch(rec_u->face, 0);
      const struct gkyl_gr_node_metric *flat = gkyl_array_cfetch(rec_u->vol, 0);
      double err = 0.0;
      for (long loc = 0; loc < local_ext.volume; ++loc) {
        const struct gkyl_gr_face_frame *frame = gkyl_array_cfetch(rec->face, loc);
        const struct gkyl_dg_map_face *fmap = gkyl_array_cfetch(rec->face_map, loc);
        for (int dir = 0; dir < cdim; ++dir) {
          for (int s = 0; s < nsn; ++s) {
            const struct gkyl_gr_face_frame *fr = &frame[dir * nsn + s];
            TEST_CHECK(fr->lapse == 1.0);
            err = fmax(err, max_abs_diff(3, fr->norm, frame_u[dir].norm));
            err = fmax(err, max_abs_diff(3, fr->tau1, frame_u[dir].tau1));
            err = fmax(err, max_abs_diff(3, fr->tau2, frame_u[dir].tau2));
            err = fmax(err, max_abs_diff(3, fr->shift, frame_u[dir].shift));
            err = fmax(err, fabs(fr->lenr - 1.0));
            err = fmax(err, fabs(fmap[dir * nsn + s].rjac[0] - 1.0));
            err = fmax(err, fabs(fmap[dir * nsn + s].rjac[1] - 1.0));
            err = fmax(err, fabs(fmap[dir * nsn + s].area - 1.0));
          }
        }
        const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(rec->vol, loc);
        const struct gkyl_dg_map_vol *vmap = gkyl_array_cfetch(rec->vol_map, loc);
        for (int n = 0; n < nvn; ++n) {
          TEST_CHECK(memcmp(&metric[n], flat, sizeof(*flat)) == 0);
          for (int a = 0; a < 3; ++a) {
            for (int i = 0; i < 3; ++i) {
              err = fmax(err, fabs(vmap[n].jac_dual[a][i] - (a == i ? 1.0 : 0.0)));
            }
          }
          err = fmax(err, fabs(vmap[n].rjac - 1.0));
        }
      }
      TEST_CHECK(err < 1.0e-12);
      TEST_MSG("identity map, %dx p%d: largest error %.3e", cdim, poly_order, err);

      gkyl_dg_metric_records_release(rec);
      gkyl_dg_geom_release(dgg);
      gkyl_dg_metric_records_release(rec_u);
    }
  }
}

// Values of the metric of a spacetime at a point, in the layout of the node arrays: lapse, shift,
// h_ij, h_ij_inv, det_h of node n of num_nodes at v[k] + n + num_nodes c.
static void
spacetime_node_values(
  const struct gkyl_gr_spacetime *st, const double *x, int num_nodes, int n, double *v[5]
)
{
  const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  struct gkyl_gr_metric_point mp;
  gkyl_gr_spacetime_metric_point(st, 0.0, x[0], x[1], x[2], &mp);
  double inv[3][3];
  double det = gkyl_gr_metric_point_inv(&mp, inv);
  v[0][n] = mp.lapse;
  for (int i = 0; i < 3; ++i) {
    v[1][i * num_nodes + n] = mp.shift[i];
  }
  for (int c = 0; c < 6; ++c) {
    v[2][c * num_nodes + n] = mp.metric[comp[c][0]][comp[c][1]];
    v[3][c * num_nodes + n] = inv[comp[c][0]][comp[c][1]];
  }
  v[4][n] = sqrt(det);
}

// Records of the identity map in the spacetime of a Kerr black hole against the records of the
// node arrays of the same spacetime at the nodes of the grid (those of a basis of one order more,
// which have the p + 2 nodes per direction of the mapped records): equal to round-off.
static void
test_mapped_spacetime(void)
{
  struct gkyl_gr_spacetime *st = make_blackhole();
  const int ncomp[5] = {1, 3, 6, 6, 1};
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int poly_order = 1; poly_order <= 2; ++poly_order) {
      struct gkyl_rect_grid grid;
      struct gkyl_range local_ext;
      make_grid(cdim, &grid, &local_ext);
      struct gkyl_basis basis;
      gkyl_cart_modal_serendip(&basis, cdim, poly_order);
      struct gkyl_basis basis_n;
      gkyl_cart_modal_serendip(&basis_n, cdim, poly_order + 1);
      int nsn = (int)pow(poly_order + 2, cdim - 1), nvn = (int)pow(poly_order + 2, cdim);
      struct gkyl_dg_geom *dgg = make_geom(&grid, &local_ext, poly_order, 0, 0);

      // Node arrays of the spacetime at the nodes of the grid: block d < cdim for the surface
      // nodes of the lower faces of direction d, block cdim for the volume nodes.
      struct gkyl_array *arr[4][5];
      struct gkyl_surf_and_vol_node_arrays nodes[5];
      for (int k = 0; k < 5; ++k) {
        nodes[k] = (struct gkyl_surf_and_vol_node_arrays){0};
        for (int d = 0; d <= cdim; ++d) {
          arr[d][k] =
            gkyl_array_new(GKYL_DOUBLE, ncomp[k] * (d < cdim ? nsn : nvn), local_ext.volume);
        }
        nodes[k].nodal_arr_surf_x_host = arr[0][k];
        nodes[k].nodal_arr_surf_y_host = cdim > 1 ? arr[1][k] : 0;
        nodes[k].nodal_arr_surf_z_host = cdim > 2 ? arr[2][k] : 0;
        nodes[k].nodal_arr_vol_host = arr[cdim][k];
      }
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &local_ext);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&local_ext, iter.idx);
        double xmid[3] = {0.0};
        gkyl_rect_grid_cell_center(&grid, iter.idx, xmid);
        for (int d = 0; d <= cdim; ++d) {
          int nn = d < cdim ? nsn : nvn;
          double *v[5];
          for (int k = 0; k < 5; ++k) {
            v[k] = gkyl_array_fetch(arr[d][k], loc);
          }
          for (int n = 0; n < nn; ++n) {
            double x[3] = {0.0, 0.0, 0.0};
            for (int k = 0, count = 0; k < cdim; ++k) {
              double eta = d < cdim ? (k == d ? -1.0 : dgg->surf_ords[(cdim - 1) * n + count]) :
                                      dgg->vol_ords[cdim * n + k];
              count += k == d ? 0 : 1;
              x[k] = xmid[k] + 0.5 * grid.dx[k] * eta;
            }
            spacetime_node_values(st, x, nn, n, v);
          }
        }
      }

      struct gkyl_dg_metric_records *rec_n =
        gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
          .grid = &grid,
          .conf_basis = &basis_n,
          .range = &local_ext,
          .lapse = &nodes[0],
          .shift = &nodes[1],
          .h_ij = &nodes[2],
          .h_ij_inv = &nodes[3],
          .det_h = &nodes[4],
        });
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

      double err = 0.0;
      for (long loc = 0; loc < local_ext.volume; ++loc) {
        const struct gkyl_gr_face_frame *frame = gkyl_array_cfetch(rec->face, loc);
        const struct gkyl_gr_face_frame *frame_n = gkyl_array_cfetch(rec_n->face, loc);
        for (int r = 0; r < cdim * nsn; ++r) {
          err = fmax(err, max_abs_diff(3, frame[r].norm, frame_n[r].norm));
          err = fmax(err, max_abs_diff(3, frame[r].tau1, frame_n[r].tau1));
          err = fmax(err, max_abs_diff(3, frame[r].tau2, frame_n[r].tau2));
          err = fmax(err, max_abs_diff(3, frame[r].shift, frame_n[r].shift));
          err = fmax(err, fabs(frame[r].lapse - frame_n[r].lapse));
          err = fmax(err, fabs(frame[r].lenr - frame_n[r].lenr));
        }
        const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(rec->vol, loc);
        const struct gkyl_gr_node_metric *metric_n = gkyl_array_cfetch(rec_n->vol, loc);
        for (int n = 0; n < nvn; ++n) {
          err = fmax(err, fabs(metric[n].lapse - metric_n[n].lapse));
          err = fmax(err, fabs(metric[n].sqrt_det - metric_n[n].sqrt_det));
          err = fmax(err, max_abs_diff(3, metric[n].shift, metric_n[n].shift));
          err = fmax(err, max_abs_diff(6, metric[n].metric, metric_n[n].metric));
          err = fmax(err, max_abs_diff(6, metric[n].metric_inv, metric_n[n].metric_inv));
        }
      }
      TEST_CHECK(err < 1.0e-12);
      TEST_MSG(
        "identity map in a black hole spacetime, %dx p%d: largest error %.3e", cdim, poly_order, err
      );

      gkyl_dg_metric_records_release(rec);
      gkyl_dg_metric_records_release(rec_n);
      for (int k = 0; k < 5; ++k) {
        for (int d = 0; d <= cdim; ++d) {
          gkyl_array_release(arr[d][k]);
        }
      }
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
                gkyl_maxwell_frame_face_flux(rps[r], 1.0, c, &face, ql, qr, fhat);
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
    TEST_CHECK(rec->num_face_rec == nsn && rec->num_face_map_rec == nsn);
    TEST_CHECK(rec->num_vol_rec == nvn && rec->num_vol_map_rec == nvn);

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
          gkyl_dg_metric_records_face_frames(rec->face, rec->stride, rec->num_face_rec, d, loc);
        const struct gkyl_dg_map_face *fmap = gkyl_dg_metric_records_face_map(
          rec->face_map, rec->map_stride, rec->num_face_map_rec, d, loc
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

// Position of node n of block d of a cell with center xmid (d < cdim: the surface nodes of its
// lower face of direction d; d = cdim: its volume nodes), in the node order of a geometry with the
// same nodes per direction.
static void
node_position(
  const struct gkyl_dg_geom *dgg, const struct gkyl_rect_grid *grid, const double *xmid, int d,
  int n, double x[3]
)
{
  int cdim = grid->ndim;
  for (int k = 0; k < 3; ++k) {
    x[k] = 0.0;
  }
  for (int k = 0, count = 0; k < cdim; ++k) {
    double eta = d < cdim ? (k == d ? -1.0 : dgg->surf_ords[(cdim - 1) * n + count]) :
                            dgg->vol_ords[cdim * n + k];
    count += k == d ? 0 : 1;
    x[k] = xmid[k] + 0.5 * grid->dx[k] * eta;
  }
}

// Records of the metric function of a Kerr black hole on the grid without a map:
// - equal to the records of the node arrays of the same spacetime at the same nodes;
// - at the volume nodes, the metric of the spacetime with the gradient of the slab, and the
//   frame of the coordinate directions;
// - at the cell centers, the frames of the spacetime there, which the records of the node arrays
//   with the same metric function also hold.
static void
test_sampled(void)
{
  struct gkyl_gr_spacetime *st = make_blackhole();
  const int ncomp[5] = {1, 3, 6, 6, 1};
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int poly_order = 1; poly_order <= 2; ++poly_order) {
      struct gkyl_rect_grid grid;
      struct gkyl_range local_ext;
      make_grid(cdim, &grid, &local_ext);
      struct gkyl_basis basis;
      gkyl_cart_modal_serendip(&basis, cdim, poly_order);
      int nsn = (int)pow(poly_order + 1, cdim - 1), nvn = (int)pow(poly_order + 1, cdim);
      // Geometry with the p + 1 nodes per direction of the records, for the positions of the nodes.
      struct gkyl_dg_geom *dgg = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
        .grid = &grid,
        .range = &local_ext,
        .nquad = poly_order + 1,
        .ncurl = poly_order + 2,
      });

      // Node arrays of the spacetime at the nodes of the grid: block d < cdim for the surface
      // nodes of the lower faces of direction d, block cdim for the volume nodes.
      struct gkyl_array *arr[4][5];
      struct gkyl_surf_and_vol_node_arrays nodes[5];
      for (int k = 0; k < 5; ++k) {
        nodes[k] = (struct gkyl_surf_and_vol_node_arrays){0};
        for (int d = 0; d <= cdim; ++d) {
          arr[d][k] =
            gkyl_array_new(GKYL_DOUBLE, ncomp[k] * (d < cdim ? nsn : nvn), local_ext.volume);
        }
        nodes[k].nodal_arr_surf_x_host = arr[0][k];
        nodes[k].nodal_arr_surf_y_host = cdim > 1 ? arr[1][k] : 0;
        nodes[k].nodal_arr_surf_z_host = cdim > 2 ? arr[2][k] : 0;
        nodes[k].nodal_arr_vol_host = arr[cdim][k];
      }
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &local_ext);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&local_ext, iter.idx);
        double xmid[3] = {0.0};
        gkyl_rect_grid_cell_center(&grid, iter.idx, xmid);
        for (int d = 0; d <= cdim; ++d) {
          int nn = d < cdim ? nsn : nvn;
          double *v[5];
          for (int k = 0; k < 5; ++k) {
            v[k] = gkyl_array_fetch(arr[d][k], loc);
          }
          for (int n = 0; n < nn; ++n) {
            double x[3];
            node_position(dgg, &grid, xmid, d, n, x);
            spacetime_node_values(st, x, nn, n, v);
          }
        }
      }

      struct gkyl_gr_spacetime_eval_ctx eval_ctx = {.spacetime = st, .ndim = cdim};
      struct gkyl_dg_metric_records *rec_n =
        gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
          .grid = &grid,
          .conf_basis = &basis,
          .range = &local_ext,
          .lapse = &nodes[0],
          .shift = &nodes[1],
          .h_ij = &nodes[2],
          .h_ij_inv = &nodes[3],
          .det_h = &nodes[4],
          .metric_func = gkyl_gr_spacetime_eval_metric_point,
          .metric_ctx = &eval_ctx,
          .with_center = true,
        });
      struct gkyl_dg_metric_records *rec =
        gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
          .grid = &grid,
          .conf_basis = &basis,
          .range = &local_ext,
          .metric_func = gkyl_gr_spacetime_eval_metric_point,
          .metric_ctx = &eval_ctx,
          .with_center = true,
        });
      TEST_CHECK(rec->stride == 1 && rec->num_face_rec == nsn && rec->num_vol_rec == nvn);
      TEST_CHECK(rec->node_geom->size == local_ext.volume);
      TEST_CHECK(rec_n->node_geom == 0);
      check_unmapped_terms(rec);

      double err_rec = 0.0, err_metric = 0.0, err_frame = 0.0, err_center = 0.0;
      bool same_center = true;
      gkyl_range_iter_init(&iter, &local_ext);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&local_ext, iter.idx);
        const struct gkyl_gr_face_frame *frame = gkyl_array_cfetch(rec->face, loc);
        const struct gkyl_gr_face_frame *frame_n = gkyl_array_cfetch(rec_n->face, loc);
        for (int r = 0; r < cdim * nsn; ++r) {
          err_rec = fmax(err_rec, max_abs_diff(3, frame[r].norm, frame_n[r].norm));
          err_rec = fmax(err_rec, max_abs_diff(3, frame[r].tau1, frame_n[r].tau1));
          err_rec = fmax(err_rec, max_abs_diff(3, frame[r].tau2, frame_n[r].tau2));
          err_rec = fmax(err_rec, max_abs_diff(3, frame[r].shift, frame_n[r].shift));
          err_rec = fmax(err_rec, fabs(frame[r].lapse - frame_n[r].lapse));
          err_rec = fmax(err_rec, fabs(frame[r].lenr - frame_n[r].lenr));
        }
        const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(rec->vol, loc);
        const struct gkyl_gr_node_metric *metric_n = gkyl_array_cfetch(rec_n->vol, loc);
        const struct gkyl_gr_node_geom *node = gkyl_array_cfetch(rec->node_geom, loc);
        double xmid[3] = {0.0};
        gkyl_rect_grid_cell_center(&grid, iter.idx, xmid);
        for (int n = 0; n < nvn; ++n) {
          err_rec = fmax(err_rec, fabs(metric[n].lapse - metric_n[n].lapse));
          err_rec = fmax(err_rec, fabs(metric[n].sqrt_det - metric_n[n].sqrt_det));
          err_rec = fmax(err_rec, max_abs_diff(3, metric[n].shift, metric_n[n].shift));
          err_rec = fmax(err_rec, max_abs_diff(6, metric[n].metric, metric_n[n].metric));
          err_rec = fmax(err_rec, max_abs_diff(6, metric[n].metric_inv, metric_n[n].metric_inv));

          double x[3];
          node_position(dgg, &grid, xmid, cdim, n, x);
          struct gkyl_gr_metric_point mp;
          gkyl_gr_spacetime_metric_point(st, 0.0, x[0], x[1], x[2], &mp);
          gkyl_gr_metric_point_slab(cdim, &mp);
          err_metric = fmax(
            err_metric,
            max_abs_diff(
              sizeof(mp) / sizeof(double), (const double *)&node[n].metric, (const double *)&mp
            )
          );
          err_frame = fmax(err_frame, frame_error(&mp, &node[n].frame, 0));
        }
        const struct gkyl_gr_face_frame *center = gkyl_array_cfetch(rec->center, loc);
        const struct gkyl_gr_face_frame *center_n = gkyl_array_cfetch(rec_n->center, loc);
        struct gkyl_gr_metric_point mp_c;
        gkyl_gr_spacetime_metric_point(st, 0.0, xmid[0], xmid[1], xmid[2], &mp_c);
        for (int dir = 0; dir < cdim; ++dir) {
          err_center = fmax(err_center, frame_error(&mp_c, &center[dir], dir));
        }
        same_center = same_center &&
                      memcmp(center, center_n, cdim * sizeof(struct gkyl_gr_face_frame)) == 0;
      }
      TEST_CHECK(err_rec < 1.0e-14);
      TEST_MSG(
        "against the node arrays, %dx p%d: largest difference %.3e", cdim, poly_order, err_rec
      );
      TEST_CHECK(err_metric < 1.0e-14);
      TEST_MSG("metric of the volume nodes, %dx p%d: %.3e", cdim, poly_order, err_metric);
      TEST_CHECK(err_frame < 1.0e-13);
      TEST_MSG("frames of the volume nodes, %dx p%d: %.3e", cdim, poly_order, err_frame);
      TEST_CHECK(err_center < 1.0e-13);
      TEST_MSG("frames of the cell centers, %dx p%d: %.3e", cdim, poly_order, err_center);
      TEST_CHECK(same_center);

      gkyl_dg_metric_records_release(rec);
      gkyl_dg_metric_records_release(rec_n);
      for (int k = 0; k < 5; ++k) {
        for (int d = 0; d <= cdim; ++d) {
          gkyl_array_release(arr[d][k]);
        }
      }
      gkyl_dg_geom_release(dgg);
    }
  }
  gkyl_gr_spacetime_release(st);
}

// The volume nodes of the records are in the node order of gkyl_dg_conf_nodal: the node values of
// the expansion of x in a cell are the positions of the nodes whose metric the records hold, which
// the lapse of the Kerr hole identifies along the x axis.
static void
test_sampled_node_order(void)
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
  const struct gkyl_gr_node_geom *node =
    gkyl_array_cfetch(rec->node_geom, gkyl_range_idx(&local_ext, idx));
  for (int n = 0; n < 2; ++n) {
    struct gkyl_gr_metric_point mp;
    gkyl_gr_spacetime_metric_point(st, 0.0, fn[n], 0.0, 0.0, &mp);
    TEST_CHECK(fabs(node[n].metric.lapse - mp.lapse) < 1.0e-14);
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
test_sampled_flat(void)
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

TEST_LIST = {
  {"uniform", test_uniform},
  {"frames_and_metric", test_frames_and_metric},
  {"sampled", test_sampled},
  {"sampled_node_order", test_sampled_node_order},
  {"sampled_flat", test_sampled_flat},
  {"mapped_identity", test_mapped_identity},
  {"mapped_spacetime", test_mapped_spacetime},
  {"mapped_affine_fv", test_mapped_affine_fv},
  {"mapped_free_stream", test_mapped_free_stream},
  {"mapped_geom_nodes", test_mapped_geom_nodes},
  {NULL, NULL}
};

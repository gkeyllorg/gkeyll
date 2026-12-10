#include <acutest.h>
#include <math.h>
#include <stdlib.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_gr_metric_point.h>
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
        });
      TEST_CHECK(rec->stride == 0);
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
      gkyl_wave_geom_release(wg);

      const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(rec->vol, 0);
      const double ident[6] = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0};
      TEST_CHECK(metric->lapse == 1.0);
      TEST_CHECK(metric->sqrt_det == 1.0);
      for (int i = 0; i < 3; ++i) {
        TEST_CHECK(metric->shift[i] == 0.0);
      }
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
    e_fact, b_fact, frame->norm, frame->tau1, frame->tau2, frame->lenr, frame->shift, &face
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

TEST_LIST = {{"uniform", test_uniform}, {"frames_and_metric", test_frames_and_metric}, {NULL, NULL}};

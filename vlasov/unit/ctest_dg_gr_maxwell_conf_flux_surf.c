#include <acutest.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_gr_maxwell_conf_flux_surf.h>
#include <gkyl_dg_gr_maxwell_conf_flux_surf_priv.h>
#include <gkyl_rect_decomp.h>

// Largest number of surface nodes (3x p2) and of field components times basis functions.
#define MAX_NODES 9
#define MAX_COEFF (8 * GR_MAXWELL_MAX_CONF_BASIS)

static double
rand_range(double lo, double hi)
{
  return lo + (hi - lo) * rand() / (double)RAND_MAX;
}

// Kernel tables by basis (0: serendipity, 1: tensor) and direction.
static const gkyl_lax_flux_kern_list *lax_tbl[2][3] = {
  {ser_lax_flux_x_kernels, ser_lax_flux_y_kernels, ser_lax_flux_z_kernels},
  {ten_lax_flux_x_kernels, ten_lax_flux_y_kernels, ten_lax_flux_z_kernels}
};
static const gkyl_dg_gr_maxwell_alpha_quad_kern_list *alpha_tbl[2][3] = {
  {ser_dg_gr_maxwell_alpha_quad_x_kernels, ser_dg_gr_maxwell_alpha_quad_y_kernels,
   ser_dg_gr_maxwell_alpha_quad_z_kernels},
  {ten_dg_gr_maxwell_alpha_quad_x_kernels, ten_dg_gr_maxwell_alpha_quad_y_kernels,
   ten_dg_gr_maxwell_alpha_quad_z_kernels}
};
static const gkyl_gr_maxwell_flux_surf_kern_list *frame_tbl[2][3] = {
  {ser_gr_maxwell_flux_surf_x_kernels, ser_gr_maxwell_flux_surf_y_kernels,
   ser_gr_maxwell_flux_surf_z_kernels},
  {ten_gr_maxwell_flux_surf_x_kernels, ten_gr_maxwell_flux_surf_y_kernels,
   ten_gr_maxwell_flux_surf_z_kernels}
};

// Geometry at the surface nodes of a face, in the layout of the node arrays: lapse, shift
// [x, y, z], metric and inverse metric [xx, xy, xz, yy, yz, zz], and sqrt(det(gamma)).
struct face_geom {
  double lapse[MAX_NODES];
  double shift[3 * MAX_NODES];
  double h_ij[6 * MAX_NODES];
  double h_ij_inv[6 * MAX_NODES];
  double det_h[MAX_NODES];
};

// Set the metric at node n from a symmetric matrix, with its inverse and sqrt(det).
static void
set_metric(struct face_geom *geo, int num_nodes, int n, const double g[3][3])
{
  const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  double c00 = g[1][1] * g[2][2] - g[1][2] * g[2][1];
  double c01 = g[1][2] * g[2][0] - g[1][0] * g[2][2];
  double c02 = g[1][0] * g[2][1] - g[1][1] * g[2][0];
  double det = g[0][0] * c00 + g[0][1] * c01 + g[0][2] * c02;
  double inv[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      // Cofactor of g[j][i] over the determinant.
      int i1 = (j + 1) % 3, i2 = (j + 2) % 3, j1 = (i + 1) % 3, j2 = (i + 2) % 3;
      inv[i][j] = (g[i1][j1] * g[i2][j2] - g[i1][j2] * g[i2][j1]) / det;
    }
  }
  for (int c = 0; c < 6; ++c) {
    geo->h_ij[c * num_nodes + n] = g[comp[c][0]][comp[c][1]];
    geo->h_ij_inv[c * num_nodes + n] = inv[comp[c][0]][comp[c][1]];
  }
  geo->det_h[n] = sqrt(det);
}

// Random metric at every node: diagonal in [0.5, 2] and off-diagonal in [-0.2, 0.2] (positive
// definite by diagonal dominance), lapse in [0.5, 1.5], shift components in [-0.3, 0.3].
static void
random_geom(struct face_geom *geo, int num_nodes)
{
  for (int n = 0; n < num_nodes; ++n) {
    double g[3][3];
    for (int i = 0; i < 3; ++i) {
      g[i][i] = rand_range(0.5, 2.0);
      for (int j = i + 1; j < 3; ++j) {
        g[i][j] = g[j][i] = rand_range(-0.2, 0.2);
      }
    }
    set_metric(geo, num_nodes, n, g);
    geo->lapse[n] = rand_range(0.5, 1.5);
    for (int i = 0; i < 3; ++i) {
      geo->shift[i * num_nodes + n] = rand_range(-0.3, 0.3);
    }
  }
}

// Frames of the faces of direction dir at the nodes, from the geometry of the nodes, with the
// frame builder of the updater (one cell; the same geometry in every direction).
static void
face_frames(
  int cdim, int dir, int num_nodes, const struct face_geom *geo, struct gkyl_gr_face_frame *frames
)
{
  int lower[3] = {0}, upper[3] = {0};
  struct gkyl_range range;
  gkyl_range_init(&range, cdim, lower, upper);
  struct gkyl_array *lapse_arr = gkyl_array_new(GKYL_DOUBLE, num_nodes, 1);
  struct gkyl_array *shift_arr = gkyl_array_new(GKYL_DOUBLE, 3 * num_nodes, 1);
  struct gkyl_array *h_ij_arr = gkyl_array_new(GKYL_DOUBLE, 6 * num_nodes, 1);
  memcpy(lapse_arr->data, geo->lapse, num_nodes * sizeof(double));
  memcpy(shift_arr->data, geo->shift, 3 * num_nodes * sizeof(double));
  memcpy(h_ij_arr->data, geo->h_ij, 6 * num_nodes * sizeof(double));
  struct gkyl_surf_and_vol_node_arrays lapse = {0}, shift = {0}, h_ij = {0};
  lapse.nodal_arr_surf_x_host = lapse.nodal_arr_surf_y_host = lapse.nodal_arr_surf_z_host =
    lapse_arr;
  shift.nodal_arr_surf_x_host = shift.nodal_arr_surf_y_host = shift.nodal_arr_surf_z_host =
    shift_arr;
  h_ij.nodal_arr_surf_x_host = h_ij.nodal_arr_surf_y_host = h_ij.nodal_arr_surf_z_host = h_ij_arr;
  struct gkyl_array *frame_arr =
    gkyl_array_new(GKYL_USER, cdim * num_nodes * sizeof(struct gkyl_gr_face_frame), 1);
  conf_flux_surf_face_frames(cdim, num_nodes, &range, &lapse, &shift, &h_ij, frame_arr);
  const struct gkyl_gr_face_frame *all = gkyl_array_cfetch(frame_arr, 0);
  for (int n = 0; n < num_nodes; ++n) {
    frames[n] = all[dir * num_nodes + n];
  }
  gkyl_array_release(frame_arr);
  gkyl_array_release(h_ij_arr);
  gkyl_array_release(shift_arr);
  gkyl_array_release(lapse_arr);
}

// Old path: fluxes and speeds at the nodes in coordinates, then the nodal Lax flux. Returns the
// CFL rate; the flux of direction dir is in its block of out.
static double
coord_lax_flux(
  int bidx, int dir, int cdim, int poly_order, const gkyl_dg_gr_maxwell_inp *meq, const double *dxv,
  const double *jacob_pos_l, const double *jacob_pos_r, const struct face_geom *geo,
  const double *field_l, const double *field_r, double *out
)
{
  double w[3] = {0.0};
  double flux_l[8 * MAX_NODES] = {0.0}, flux_r[8 * MAX_NODES] = {0.0};
  double alpha_quad[MAX_NODES] = {0.0};
  alpha_tbl[bidx][dir][cdim - 1].kernels[poly_order](
    meq, w, dxv, 0, jacob_pos_l, jacob_pos_r, geo->lapse, geo->shift, geo->h_ij, geo->h_ij_inv,
    geo->det_h, field_l, field_r, field_l, field_r, flux_l, flux_r, alpha_quad
  );
  return lax_tbl[bidx][dir][cdim - 1].kernels[poly_order](
    dxv, 0, jacob_pos_l, jacob_pos_r, geo->det_h, flux_l, flux_r, alpha_quad, field_l, field_r,
    field_l, field_r, out
  );
}

// Jump q_r - q_l of the states at the nodes (each divided by the position-map Jacobian of its
// cell), from the nodal Lax kernel with zero fluxes and a speed of 2: its output is -(q_r - q_l).
static void
node_jump(
  int bidx, int dir, int cdim, int poly_order, const double *dxv, const double *jacob_pos_l,
  const double *jacob_pos_r, const struct face_geom *geo, const double *field_l,
  const double *field_r, double *jump
)
{
  double zero_flux[8 * MAX_NODES] = {0.0};
  double speed[MAX_NODES];
  for (int n = 0; n < MAX_NODES; ++n) {
    speed[n] = 2.0;
  }
  double out[3 * 8 * MAX_NODES] = {0.0};
  lax_tbl[bidx][dir][cdim - 1].kernels[poly_order](
    dxv, 0, jacob_pos_l, jacob_pos_r, geo->det_h, zero_flux, zero_flux, speed, field_l, field_r,
    field_l, field_r, out
  );
  int num_nodes = (int)pow(poly_order + 1, cdim - 1);
  for (int i = 0; i < 8 * num_nodes; ++i) {
    jump[i] = -out[8 * dir * num_nodes + i];
  }
}

static void
make_basis(struct gkyl_basis *basis, int bidx, int cdim, int poly_order)
{
  if (bidx == 0) {
    gkyl_cart_modal_serendip(basis, cdim, poly_order);
  } else {
    gkyl_cart_modal_tensor(basis, cdim, poly_order);
  }
}

// Random cell data of one face: the fields of the two cells and their position-map Jacobians
// (cell constants, in the block of direction dir).
static void
random_cells(
  int num_basis, int dir, int poly_order, double *field_l, double *field_r, double *jacob_pos_l,
  double *jacob_pos_r
)
{
  for (int k = 0; k < 8 * num_basis; ++k) {
    field_l[k] = rand_range(-1.0, 1.0);
    field_r[k] = rand_range(-1.0, 1.0);
  }
  for (int k = 0; k < 3 * (poly_order + 1); ++k) {
    jacob_pos_l[k] = jacob_pos_r[k] = 1.0;
  }
  jacob_pos_l[(poly_order + 1) * dir] = rand_range(0.5, 2.0);
  jacob_pos_r[(poly_order + 1) * dir] = rand_range(0.5, 2.0);
}

// The Lax flux in the frame of each face is the Lax flux of the coordinate kernels, with the same
// CFL rate, for random states, metrics and position-map Jacobians.
static void
test_lax_equals_coord(void)
{
  srand(11);
  gkyl_dg_gr_maxwell_inp meq = {
    .chi = 1.3,
    .gamma = 0.7,
    .K_phi = 0.0,
    .K_psi = 0.0,
    .rp_type = GKYL_MAXWELL_FRAME_RP_LAX,
  };
  for (int bidx = 0; bidx < 2; ++bidx) {
    for (int cdim = 1; cdim <= 3; ++cdim) {
      for (int poly_order = 1; poly_order <= 2; ++poly_order) {
        struct gkyl_basis basis;
        make_basis(&basis, bidx, cdim, poly_order);
        int num_nodes = (int)pow(poly_order + 1, cdim - 1);
        double dxv[3] = {0.3, 0.2, 0.5};
        for (int dir = 0; dir < cdim; ++dir) {
          for (int trial = 0; trial < 4; ++trial) {
            double field_l[MAX_COEFF], field_r[MAX_COEFF], jacob_pos_l[9], jacob_pos_r[9];
            random_cells(
              basis.num_basis, dir, poly_order, field_l, field_r, jacob_pos_l, jacob_pos_r
            );
            struct face_geom geo;
            random_geom(&geo, num_nodes);

            struct gkyl_gr_face_frame frames[MAX_NODES];
            face_frames(cdim, dir, num_nodes, &geo, frames);
            double out_coord[3 * 8 * MAX_NODES] = {0.0}, out_frame[3 * 8 * MAX_NODES] = {0.0};
            double cfl_coord = coord_lax_flux(
              bidx, dir, cdim, poly_order, &meq, dxv, jacob_pos_l, jacob_pos_r, &geo, field_l,
              field_r, out_coord
            );
            double cfl_frame = frame_tbl[bidx][dir][cdim - 1].kernels[poly_order](
              &meq, dxv, jacob_pos_l, jacob_pos_r, frames, field_l, field_r, out_frame
            );
            TEST_CHECK(fabs(cfl_frame - cfl_coord) < 1.0e-13 * cfl_coord);
            TEST_MSG(
              "cfl %d %dx p%d dir %d: %.16e %.16e", bidx, cdim, poly_order, dir, cfl_frame,
              cfl_coord
            );
            for (int i = 0; i < 3 * 8 * num_nodes; ++i) {
              double tol = 1.0e-13 * fmax(1.0, fabs(out_coord[i]));
              TEST_CHECK(fabs(out_frame[i] - out_coord[i]) < tol);
              TEST_MSG(
                "flux %d %dx p%d dir %d i %d: %.16e %.16e", bidx, cdim, poly_order, dir, i,
                out_frame[i], out_coord[i]
              );
            }
          }
        }
      }
    }
  }
}

// Upwind flux in a conformally flat metric gamma_ij = s^2 delta_ij with lapse alpha and a shift b
// along the normal (s, alpha, b differ from node to node). The coordinate equations then split:
// D^n with phi and B^n with psi travel at -+chi/s and -+gamma/s, and the tangential pairs at
// -b +- alpha/s, with characteristics D^t1 +- B^t2 and D^t2 -+ B^t1 (t1, t2 the tangential
// directions following the normal cyclically), as in flat space. |A| of each pair gives the upwind
// dissipation, and the upwind flux is the Lax flux plus (smax - |A|)/2 times the jump. With equal
// states the two fluxes agree.
static void
test_upwind_conformal(void)
{
  srand(23);
  double chi = 1.3, gam = 0.7;
  gkyl_dg_gr_maxwell_inp meq_lax = {
    .chi = chi,
    .gamma = gam,
    .K_phi = 0.0,
    .K_psi = 0.0,
    .rp_type = GKYL_MAXWELL_FRAME_RP_LAX,
  };
  gkyl_dg_gr_maxwell_inp meq_up = meq_lax;
  meq_up.rp_type = GKYL_MAXWELL_FRAME_RP_ROE;
  for (int bidx = 0; bidx < 2; ++bidx) {
    for (int cdim = 1; cdim <= 3; ++cdim) {
      for (int poly_order = 1; poly_order <= 2; ++poly_order) {
        struct gkyl_basis basis;
        make_basis(&basis, bidx, cdim, poly_order);
        int num_nodes = (int)pow(poly_order + 1, cdim - 1);
        double dxv[3] = {0.3, 0.2, 0.5};
        for (int dir = 0; dir < cdim; ++dir) {
          int t1 = (dir + 1) % 3, t2 = (dir + 2) % 3;
          double field_l[MAX_COEFF], field_r[MAX_COEFF], jacob_pos_l[9], jacob_pos_r[9];
          random_cells(basis.num_basis, dir, poly_order, field_l, field_r, jacob_pos_l, jacob_pos_r);
          struct face_geom geo;
          double s[MAX_NODES], b[MAX_NODES];
          for (int n = 0; n < num_nodes; ++n) {
            s[n] = rand_range(0.6, 1.8);
            b[n] = rand_range(-0.8, 0.8);
            double g[3][3] = {{0.0}};
            for (int i = 0; i < 3; ++i) {
              g[i][i] = s[n] * s[n];
            }
            set_metric(&geo, num_nodes, n, g);
            geo.lapse[n] = rand_range(0.5, 1.5);
            for (int i = 0; i < 3; ++i) {
              geo.shift[i * num_nodes + n] = i == dir ? b[n] : 0.0;
            }
          }

          struct gkyl_gr_face_frame frames[MAX_NODES];
          face_frames(cdim, dir, num_nodes, &geo, frames);
          double out_lax[3 * 8 * MAX_NODES] = {0.0}, out_up[3 * 8 * MAX_NODES] = {0.0};
          double cfl_lax = frame_tbl[bidx][dir][cdim - 1].kernels[poly_order](
            &meq_lax, dxv, jacob_pos_l, jacob_pos_r, frames, field_l, field_r, out_lax
          );
          double cfl_up = frame_tbl[bidx][dir][cdim - 1].kernels[poly_order](
            &meq_up, dxv, jacob_pos_l, jacob_pos_r, frames, field_l, field_r, out_up
          );
          TEST_CHECK(cfl_up == cfl_lax);

          double jump[8 * MAX_NODES];
          node_jump(
            bidx, dir, cdim, poly_order, dxv, jacob_pos_l, jacob_pos_r, &geo, field_l, field_r, jump
          );
          const double *flux_lax = &out_lax[8 * dir * num_nodes];
          const double *flux_up = &out_up[8 * dir * num_nodes];
          for (int n = 0; n < num_nodes; ++n) {
            double a = geo.lapse[n] / s[n];
            double c_phi = chi / s[n], c_psi = gam / s[n];
            double smax = fmax(fmax(c_phi, c_psi), a + fabs(b[n]));
            double dq[8], diss[8];
            for (int c = 0; c < 8; ++c) {
              dq[c] = jump[c * num_nodes + n];
            }
            diss[dir] = c_phi * dq[dir];
            diss[6] = c_phi * dq[6];
            diss[3 + dir] = c_psi * dq[3 + dir];
            diss[7] = c_psi * dq[7];
            double mu_p = fabs(a - b[n]), mu_m = fabs(-a - b[n]);
            double wp = mu_p * (dq[t1] + dq[3 + t2]), wm = mu_m * (dq[t1] - dq[3 + t2]);
            double vp = mu_p * (dq[t2] - dq[3 + t1]), vm = mu_m * (dq[t2] + dq[3 + t1]);
            diss[t1] = 0.5 * (wp + wm);
            diss[3 + t2] = 0.5 * (wp - wm);
            diss[t2] = 0.5 * (vp + vm);
            diss[3 + t1] = 0.5 * (vm - vp);
            for (int c = 0; c < 8; ++c) {
              double ref = flux_lax[c * num_nodes + n] + 0.5 * (smax * dq[c] - diss[c]);
              TEST_CHECK(fabs(flux_up[c * num_nodes + n] - ref) < 1.0e-13 * fmax(1.0, fabs(ref)));
              TEST_MSG(
                "upwind %d %dx p%d dir %d node %d comp %d: %.16e %.16e", bidx, cdim, poly_order,
                dir, n, c, flux_up[c * num_nodes + n], ref
              );
            }
          }

          // Equal states: a constant field and equal Jacobians.
          for (int k = 0; k < 8 * basis.num_basis; ++k) {
            field_r[k] = field_l[k] = k % basis.num_basis == 0 ? field_l[k] : 0.0;
          }
          jacob_pos_r[(poly_order + 1) * dir] = jacob_pos_l[(poly_order + 1) * dir];
          frame_tbl[bidx][dir][cdim - 1].kernels[poly_order](
            &meq_lax, dxv, jacob_pos_l, jacob_pos_r, frames, field_l, field_r, out_lax
          );
          frame_tbl[bidx][dir][cdim - 1].kernels[poly_order](
            &meq_up, dxv, jacob_pos_l, jacob_pos_r, frames, field_l, field_r, out_up
          );
          for (int i = 0; i < 8 * num_nodes; ++i) {
            TEST_CHECK(fabs(flux_up[i] - flux_lax[i]) < 1.0e-14 * fmax(1.0, fabs(flux_lax[i])));
          }
        }
      }
    }
  }
}

// Lapse at node n of the face that the cell idx owns (its lower face) in either direction. Its
// irregular pattern puts the larger lapse of a cell on its lower face in some cells and on its
// upper face in others, in the last cells of each direction too.
static double
cfl_lapse(const int *idx, int n)
{
  return 1.0 + 0.5 * ((7 * idx[0] * idx[0] + 3 * idx[1] + idx[0] * idx[1]) % 5) + 0.1 * n;
}

// The CFL rate of a cell is the sum over the directions of the larger of the rates of its two
// faces. With a flat metric, zero shift and a lapse above chi and gamma, the rate of a face is
// (2p+1) max(lapse) / dx.
static void
test_cfl_face_max(void)
{
  int cdim = 2, poly_order = 1, num_nodes = poly_order + 1;
  int cells[] = {3, 4}, nghost[] = {1, 1};
  double lower[] = {0.0, 0.0}, upper[] = {1.0, 2.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, poly_order);

  struct gkyl_vlasov_position_map_inp pmap_inp[GKYL_MAX_CDIM] = {{0}};
  struct gkyl_vlasov_position_map *pos_map =
    gkyl_vlasov_position_map_new(&grid, &local, &local_ext, &basis, pmap_inp, false);

  // Lapse, shift, metric, inverse metric and sqrt(det) at the surface nodes of each direction.
  const int ncomp[5] = {1, 3, 6, 6, 1};
  struct gkyl_array *geo[2][5];
  struct gkyl_surf_and_vol_node_arrays nodes[5] = {{0}};
  for (int k = 0; k < 5; ++k) {
    for (int dir = 0; dir < cdim; ++dir) {
      geo[dir][k] = gkyl_array_new(GKYL_DOUBLE, ncomp[k] * num_nodes, local_ext.volume);
      gkyl_array_clear(geo[dir][k], 0.0);
    }
    nodes[k].nodal_arr_surf_x = nodes[k].nodal_arr_surf_x_host = geo[0][k];
    nodes[k].nodal_arr_surf_y = nodes[k].nodal_arr_surf_y_host = geo[1][k];
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    for (int dir = 0; dir < cdim; ++dir) {
      double *lapse = gkyl_array_fetch(geo[dir][0], loc);
      double *h_ij = gkyl_array_fetch(geo[dir][2], loc);
      double *h_ij_inv = gkyl_array_fetch(geo[dir][3], loc);
      double *det_h = gkyl_array_fetch(geo[dir][4], loc);
      for (int n = 0; n < num_nodes; ++n) {
        lapse[n] = cfl_lapse(iter.idx, n);
        // Components xx, yy, zz of the layout [xx, xy, xz, yy, yz, zz].
        const int diag[3] = {0, 3, 5};
        for (int d = 0; d < 3; ++d) {
          h_ij[diag[d] * num_nodes + n] = h_ij_inv[diag[d] * num_nodes + n] = 1.0;
        }
        det_h[n] = 1.0;
      }
    }
  }

  struct gkyl_array *field_con = gkyl_array_new(GKYL_DOUBLE, 8 * basis.num_basis, local_ext.volume);
  struct gkyl_array *field_no_J_con =
    gkyl_array_new(GKYL_DOUBLE, 8 * basis.num_basis, local_ext.volume);
  struct gkyl_array *rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  struct gkyl_array *flux = gkyl_array_new(GKYL_DOUBLE, cdim * 8 * num_nodes, local_ext.volume);
  gkyl_array_clear(field_con, 0.0);
  gkyl_array_clear(field_no_J_con, 0.0);
  gkyl_array_clear(rate_surf, 0.0);

  int theta_pole[GKYL_MAX_CDIM] = {0};
  const enum gkyl_maxwell_frame_rp rp_types[2] = {
    GKYL_MAXWELL_FRAME_RP_LAX, GKYL_MAXWELL_FRAME_RP_ROE
  };
  for (int r = 0; r < 2; ++r) {
    struct gkyl_dg_gr_maxwell_conf_flux_surf_inp inp = {
      .conf_grid = &grid,
      .conf_basis = &basis,
      .pos_map = pos_map,
      .field_id = GKYL_FIELD_GR_D_B,
      .theta_pole_lo = theta_pole,
      .theta_pole_up = theta_pole,
      .chi = 0.5,
      .gamma = 0.5,
      .rp_type = rp_types[r],
      .conf_range_ext = &local_ext,
      .lapse = &nodes[0],
      .shift = &nodes[1],
      .h_ij = &nodes[2],
      .use_gpu = false,
    };
    struct gkyl_dg_gr_maxwell_conf_flux_surf *up = gkyl_dg_gr_maxwell_conf_flux_surf_inew(&inp);
    gkyl_array_clear(cflrate, 0.0);
    gkyl_dg_gr_maxwell_conf_flux_surf_advance(
      up, &local, &local_ext, &nodes[0], &nodes[1], &nodes[2], &nodes[3], &nodes[4], field_con,
      field_no_J_con, rate_surf, cflrate, flux
    );

    // Last cells of a direction whose larger rate is on the lower or on the upper face.
    int last_lower = 0, last_upper = 0;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      double expected = 0.0;
      for (int dir = 0; dir < cdim; ++dir) {
        int face_up[2] = {iter.idx[0], iter.idx[1]};
        face_up[dir] += 1;
        double lapse_lo = cfl_lapse(iter.idx, num_nodes - 1);
        double lapse_up = cfl_lapse(face_up, num_nodes - 1);
        expected += (2 * poly_order + 1) * fmax(lapse_lo, lapse_up) / grid.dx[dir];
        if (iter.idx[dir] == local.upper[dir]) {
          last_lower += lapse_lo > lapse_up;
          last_upper += lapse_up > lapse_lo;
        }
      }
      const double *rate = gkyl_array_cfetch(cflrate, gkyl_range_idx(&local, iter.idx));
      TEST_CHECK(fabs(rate[0] - expected) < 1.0e-14 * expected);
      TEST_MSG("rp %d cell (%d, %d): %.16e %.16e", r, iter.idx[0], iter.idx[1], rate[0], expected);
    }
    TEST_CHECK(last_lower > 0 && last_upper > 0);
    gkyl_dg_gr_maxwell_conf_flux_surf_release(up);
  }

  gkyl_array_release(flux);
  gkyl_array_release(cflrate);
  gkyl_array_release(rate_surf);
  gkyl_array_release(field_no_J_con);
  gkyl_array_release(field_con);
  for (int k = 0; k < 5; ++k) {
    for (int dir = 0; dir < cdim; ++dir) {
      gkyl_array_release(geo[dir][k]);
    }
  }
  gkyl_vlasov_position_map_release(pos_map);
}

TEST_LIST = {
  {"lax_equals_coord", test_lax_equals_coord},
  {"upwind_conformal", test_upwind_conformal},
  {"cfl_face_max", test_cfl_face_max},
  {NULL, NULL}
};

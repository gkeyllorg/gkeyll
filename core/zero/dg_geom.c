#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_geom_priv.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_math.h>
#include <gkyl_util.h>

static bool
dg_geom_is_cu_dev(const struct gkyl_dg_geom *dgg)
{
  return GKYL_IS_CU_ALLOC(dgg->flags);
}

void
gkyl_dg_geom_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_geom *dgg = container_of(ref, struct gkyl_dg_geom, ref_count);

  for (int d = 0; d < dgg->range.ndim; ++d) {
    gkyl_array_release(dgg->surf_geom[d]);
  }

  gkyl_array_release(dgg->vol_geom);

  if (!dg_geom_is_cu_dev(dgg)) {
    gkyl_free(dgg->vol_weights);
    gkyl_free(dgg->vol_ords);

    gkyl_free(dgg->surf_weights);
    gkyl_free(dgg->surf_ords);
  }

  if (dg_geom_is_cu_dev(dgg)) {
    gkyl_cu_free(dgg->on_dev);
  }

  gkyl_free(dgg);
}

// Physical coordinates at the computational coordinates xc: mapc2p, or the identity without one.
// Only the first ndim components are used.
static void
dg_geom_eval_map(evalf_t mapc2p, void *ctx, int ndim, const double *xc, double *xp)
{
  for (int c = 0; c < 3; ++c) {
    xp[c] = 0.0;
  }
  if (mapc2p) {
    mapc2p(0.0, xc, xp, ctx);
  } else {
    for (int d = 0; d < ndim; ++d) {
      xp[d] = xc[d];
    }
  }
}

// Range of the multi-indices of ndim directions with num_per_dir values (0, ..., num_per_dir - 1)
// in each direction.
static void
dg_geom_tensor_range_init(struct gkyl_range *range, int ndim, int num_per_dir)
{
  int shape[GKYL_MAX_CDIM];
  for (int d = 0; d < ndim; ++d) {
    shape[d] = num_per_dir;
  }
  gkyl_range_init_from_shape(range, ndim, shape);
}

// Vertex data of the map at the vertex xv. corner_range is the range of the multi-indices with
// values 0 and 1 in each of the ndim directions; num_der is its volume. For each physical
// component c < ndim and each multi-index alpha of corner_range, with linear index a, the
// derivative of X_c of order alpha[d] in computational direction d is stored at
// vd[c * num_der + a]. The derivatives are fourth-order central differences of the map with step
// 0.1 dx, nested for the mixed derivatives, so the map is evaluated on the 5^ndim points
// xv + (k - 2) 0.1 dx, k = 0, ..., 4 in each direction.
static void
dg_geom_vertex_data(
  int ndim, const double *dx, evalf_t mapc2p, void *ctx, const struct gkyl_range *corner_range,
  const double *xv, double *vd
)
{
  const double w_val[5] = {0.0, 0.0, 1.0, 0.0, 0.0};
  const double w_der[5] = {1.0, -8.0, 0.0, 8.0, -1.0}; // times 1 / (12 step)
  // fd_weights[d][m][k]: weight of stencil point k in direction d for the derivative of order m
  double step[GKYL_MAX_CDIM], fd_weights[GKYL_MAX_CDIM][2][5];
  for (int d = 0; d < ndim; ++d) {
    step[d] = 0.1 * dx[d];
    for (int k = 0; k < 5; ++k) {
      fd_weights[d][0][k] = w_val[k];
      fd_weights[d][1][k] = w_der[k] / (12.0 * step[d]);
    }
  }
  long num_der = corner_range->volume;
  for (long i = 0; i < ndim * num_der; ++i) {
    vd[i] = 0.0;
  }

  struct gkyl_range stencil_range;
  dg_geom_tensor_range_init(&stencil_range, ndim, 5);
  struct gkyl_range_iter stencil_iter, der_iter;
  gkyl_range_iter_init(&stencil_iter, &stencil_range);
  while (gkyl_range_iter_next(&stencil_iter)) {
    double xc[GKYL_MAX_CDIM], xp[3];
    for (int d = 0; d < ndim; ++d) {
      xc[d] = xv[d] + (stencil_iter.idx[d] - 2) * step[d];
    }
    dg_geom_eval_map(mapc2p, ctx, ndim, xc, xp);

    gkyl_range_iter_init(&der_iter, corner_range);
    while (gkyl_range_iter_next(&der_iter)) {
      double weight = 1.0;
      for (int d = 0; d < ndim; ++d) {
        weight *= fd_weights[d][der_iter.idx[d]][stencil_iter.idx[d]];
      }
      long a = gkyl_range_idx(corner_range, der_iter.idx);
      for (int c = 0; c < ndim; ++c) {
        vd[c * num_der + a] += weight * xp[c];
      }
    }
  }
}

// Data vd of the vertex with linear index v of a cell (dg_geom_vertex_data) in units of the
// reference cell [-1, 1]^ndim, each derivative in direction d scaled by dx[d] / 2, stored in the
// cell data cvd at cvd[(v * ndim + c) * num_der + a].
static void
dg_geom_cell_vertex(
  int ndim, const double *dx, const struct gkyl_range *corner_range, long v, const double *vd,
  double *cvd
)
{
  long num_der = corner_range->volume;
  struct gkyl_range_iter der_iter;
  gkyl_range_iter_init(&der_iter, corner_range);
  while (gkyl_range_iter_next(&der_iter)) {
    double scale = 1.0;
    for (int d = 0; d < ndim; ++d) {
      scale *= der_iter.idx[d] == 1 ? 0.5 * dx[d] : 1.0;
    }
    long a = gkyl_range_idx(corner_range, der_iter.idx);
    for (int c = 0; c < ndim; ++c) {
      cvd[(v * ndim + c) * num_der + a] = scale * vd[c * num_der + a];
    }
  }
}

// Vertex data of the cell idx in units of the reference cell [-1, 1]^ndim: each derivative in
// direction d is scaled by dx[d] / 2. The vertices of the cell are the multi-indices of
// corner_range (0 for the lower and 1 for the upper vertex in each direction): the data of the
// vertex with linear index v is stored at cvd[(v * ndim + c) * num_der + a], as in
// dg_geom_vertex_data.
static void
dg_geom_cell_data(
  int ndim, const double *dx, const struct gkyl_range *corner_range,
  const struct gkyl_range *vrange, const struct gkyl_array *vdata, const int *idx, double *cvd
)
{
  struct gkyl_range_iter vert_iter;
  gkyl_range_iter_init(&vert_iter, corner_range);
  while (gkyl_range_iter_next(&vert_iter)) {
    int vidx[GKYL_MAX_CDIM];
    for (int d = 0; d < ndim; ++d) {
      vidx[d] = idx[d] + vert_iter.idx[d];
    }
    const double *vd = gkyl_array_cfetch(vdata, gkyl_range_idx(vrange, vidx));
    long v = gkyl_range_idx(corner_range, vert_iter.idx);
    dg_geom_cell_vertex(ndim, dx, corner_range, v, vd, cvd);
  }
}

// Cubic Hermite functions on [-1, 1] and their derivatives at t: h[s][b] multiplies the value
// (b = 0) or the derivative (b = 1) at the lower (s = 0) or upper (s = 1) end.
static void
dg_geom_hermite_1d(double t, double h[2][2], double dh[2][2])
{
  h[0][0] = 0.25 * (1.0 - t) * (1.0 - t) * (2.0 + t);
  h[1][0] = 0.25 * (1.0 + t) * (1.0 + t) * (2.0 - t);
  h[0][1] = 0.25 * (1.0 - t) * (1.0 - t) * (1.0 + t);
  h[1][1] = -0.25 * (1.0 + t) * (1.0 + t) * (1.0 - t);
  dh[0][0] = -0.75 * (1.0 - t * t);
  dh[1][0] = 0.75 * (1.0 - t * t);
  dh[0][1] = -0.25 * (1.0 - t) * (1.0 + 3.0 * t);
  dh[1][1] = -0.25 * (1.0 + t) * (1.0 - 3.0 * t);
}

// Tensor-product cubic Hermite interpolant of the cell data cvd (dg_geom_cell_data) at the
// reference coordinates eta: x[c] = X_c and dxde[k][c] = d X_c / d eta_k.
static void
dg_geom_cubic_eval(
  int ndim, const struct gkyl_range *corner_range, const double *cvd, const double *eta,
  double x[3], double dxde[3][3]
)
{
  double herm[GKYL_MAX_CDIM][2][2], dherm[GKYL_MAX_CDIM][2][2];
  for (int d = 0; d < ndim; ++d) {
    dg_geom_hermite_1d(eta[d], herm[d], dherm[d]);
  }
  for (int c = 0; c < 3; ++c) {
    x[c] = 0.0;
    for (int k = 0; k < 3; ++k) {
      dxde[k][c] = 0.0;
    }
  }

  long num_der = corner_range->volume;
  struct gkyl_range_iter vert_iter, der_iter;
  gkyl_range_iter_init(&vert_iter, corner_range);
  while (gkyl_range_iter_next(&vert_iter)) {
    long v = gkyl_range_idx(corner_range, vert_iter.idx);

    gkyl_range_iter_init(&der_iter, corner_range);
    while (gkyl_range_iter_next(&der_iter)) {
      long a = gkyl_range_idx(corner_range, der_iter.idx);
      // Hermite function of the vertex and the derivative orders, and its derivatives
      double fac = 1.0, dfac[GKYL_MAX_CDIM];
      for (int k = 0; k < ndim; ++k) {
        dfac[k] = 1.0;
      }
      for (int d = 0; d < ndim; ++d) {
        int side = vert_iter.idx[d], order = der_iter.idx[d];
        fac *= herm[d][side][order];
        for (int k = 0; k < ndim; ++k) {
          dfac[k] *= k == d ? dherm[d][side][order] : herm[d][side][order];
        }
      }
      for (int c = 0; c < ndim; ++c) {
        double val = cvd[(v * ndim + c) * num_der + a];
        x[c] += fac * val;
        for (int k = 0; k < ndim; ++k) {
          dxde[k][c] += dfac[k] * val;
        }
      }
    }
  }
}

// Position x of the cubic at eta and its tangent vectors e_k = d x / d xi_k (computational
// coordinates xi): from the cubic for k < ndim, the unit vector of direction k otherwise.
static void
dg_geom_tangents(
  int ndim, const double *dx, const struct gkyl_range *corner_range, const double *cvd,
  const double *eta, struct gkyl_vec3 *x, struct gkyl_vec3 tang[3]
)
{
  double dxde[3][3];
  dg_geom_cubic_eval(ndim, corner_range, cvd, eta, x->x, dxde);
  for (int k = 0; k < 3; ++k) {
    for (int c = 0; c < 3; ++c) {
      tang[k].x[c] = k < ndim ? 2.0 / dx[k] * dxde[k][c] : (c == k ? 1.0 : 0.0);
    }
  }
}

// Lagrange polynomials l[a] of the n nodes, and their derivatives dl[a], at t.
static void
dg_geom_lagrange(int n, const double *nodes, double t, double *l, double *dl)
{
  for (int a = 0; a < n; ++a) {
    double p = 1.0, dp = 0.0;
    for (int b = 0; b < n; ++b) {
      if (b != a) {
        double fac = (t - nodes[b]) / (nodes[a] - nodes[b]);
        dp = dp * fac + p / (nodes[a] - nodes[b]);
        p *= fac;
      }
    }
    l[a] = p;
    dl[a] = dp;
  }
}

// 3D only. Curl potential at the Gauss-Lobatto nodes of the cell, the multi-indices of curl_range
// (ordinates curl_ords): at the node of linear index L, curl_pot[(L * 3 + n) * 3 + j] =
// (1/2) (X_l d X_m / d xi_j - X_m d X_l / d xi_j) with (n, m, l) cyclic, component n of
// -(1/2) X x d X / d xi_j: under a rotation of the map it rotates as a vector.
static void
dg_geom_curl_potential(
  const struct gkyl_range *corner_range, const struct gkyl_range *curl_range,
  const double *curl_ords, const double *dx, const double *cvd, double *curl_pot
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, curl_range);
  while (gkyl_range_iter_next(&iter)) {
    long L = gkyl_range_idx(curl_range, iter.idx);
    double eta[3] = {curl_ords[iter.idx[0]], curl_ords[iter.idx[1]], curl_ords[iter.idx[2]]};
    double x[3], dxde[3][3];
    dg_geom_cubic_eval(3, corner_range, cvd, eta, x, dxde);
    for (int n = 0; n < 3; ++n) {
      int m = (n + 1) % 3, l = (n + 2) % 3;
      for (int j = 0; j < 3; ++j) {
        curl_pot[(L * 3 + n) * 3 + j] = (x[l] * dxde[j][m] - x[m] * dxde[j][l]) / dx[j];
      }
    }
  }
}

// 3D only. J e^i at eta by the invariant curl form: (J e^i)_n = -(d_j I(G_nk) - d_k I(G_nj)),
// (i, j, k) cyclic, with G the curl potential (dg_geom_curl_potential), I the interpolant on the
// Gauss-Lobatto nodes and d_j = d / d xi_j.
static struct gkyl_vec3
dg_geom_curl_metric(
  const struct gkyl_range *curl_range, const double *curl_ords, const double *dx,
  const double *curl_pot, const double *eta, int i
)
{
  int ncurl = gkyl_range_shape(curl_range, 0);
  double lag[3][8], dlag[3][8]; // at most 8 Gauss-Lobatto nodes
  for (int d = 0; d < 3; ++d) {
    dg_geom_lagrange(ncurl, curl_ords, eta[d], lag[d], dlag[d]);
  }
  int j = (i + 1) % 3, k = (i + 2) % 3;

  struct gkyl_vec3 Ja = gkyl_vec3_zeros();
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, curl_range);
  while (gkyl_range_iter_next(&iter)) {
    long L = gkyl_range_idx(curl_range, iter.idx);
    // d/d eta_j and d/d eta_k of the Lagrange product of node L
    double dj = 1.0, dk = 1.0;
    for (int d = 0; d < 3; ++d) {
      dj *= d == j ? dlag[d][iter.idx[d]] : lag[d][iter.idx[d]];
      dk *= d == k ? dlag[d][iter.idx[d]] : lag[d][iter.idx[d]];
    }
    for (int n = 0; n < 3; ++n) {
      Ja.x[n] -= 2.0 / dx[j] * dj * curl_pot[(L * 3 + n) * 3 + k] -
                 2.0 / dx[k] * dk * curl_pot[(L * 3 + n) * 3 + j];
    }
  }
  return Ja;
}

// J e^i at eta: the cross product of the cubic's tangents in 1D and 2D, the curl form in 3D.
static struct gkyl_vec3
dg_geom_metric(
  int ndim, const struct gkyl_range *curl_range, const double *curl_ords, const double *dx,
  const double *curl_pot, const struct gkyl_vec3 tang[3], const double *eta, int i
)
{
  if (ndim == 3) {
    return dg_geom_curl_metric(curl_range, curl_ords, dx, curl_pot, eta, i);
  }
  return gkyl_vec3_cross(tang[(i + 1) % 3], tang[(i + 2) % 3]);
}

// Reference coordinates eta of surface node q of the lower face normal to direction d: -1 in
// direction d and the surface ordinates of the node in the other directions, in order.
static void
dg_geom_surf_eta(const struct gkyl_dg_geom *dgg, int d, long q, double *eta)
{
  int ndim = dgg->range.ndim;
  const double *surf_ords = &dgg->surf_ords[(ndim - 1) * q];
  for (int k = 0; k < d; ++k) {
    eta[k] = surf_ords[k];
  }
  eta[d] = -1.0;
  for (int k = d + 1; k < ndim; ++k) {
    eta[k] = surf_ords[k - 1];
  }
}

// Direction k of the tangent e_k from which tau1 is made on the lower face normal to direction d,
// dg_geom_tau1_dir[ndim - 1][d]: the edge direction from which gkyl_wave_geom makes tau1 on that
// face. In 1D e_1; in 2D e_1 and e_0 on the faces normal to directions 0 and 1; in 3D e_1, e_2
// and e_0 on the faces normal to directions 0, 1 and 2.
static const int dg_geom_tau1_dir[3][3] = {{1}, {1, 0}, {1, 2, 0}};

// Frame of a surface node, as gkyl_wave_geom makes the frame of a face: from J e^d at the node
// (jac_dual) and the tangent e_k of dg_geom_tau1_dir (tang), the normal J e^d / |J e^d|, tau1 the
// tangent projected on the face and normalized, tau2 = norm x tau1, and the area element |J e^d|.
static void
dg_geom_face_frame(struct gkyl_vec3 jac_dual, struct gkyl_vec3 tang, struct gkyl_dg_surf_geom *sg)
{
  double area = gkyl_vec3_len(jac_dual);
  struct gkyl_vec3 norm = gkyl_vec3_scale(1.0 / area, jac_dual);
  double tang_n = gkyl_vec3_dot(tang, norm);
  struct gkyl_vec3 tau1 = gkyl_vec3_norm(gkyl_vec3_sub(tang, gkyl_vec3_scale(tang_n, norm)));
  sg->area_elem = area;
  sg->norm = norm;
  sg->tau1 = tau1;
  sg->tau2 = gkyl_vec3_cross(norm, tau1);
}

// Geometry at the volume and surface quadrature nodes of every cell of the range, from the C^1
// cubic interpolant of mapc2p.
static void
dg_geom_populate(struct gkyl_dg_geom *dgg, const struct gkyl_dg_geom_inp *inp)
{
  const struct gkyl_rect_grid *grid = inp->grid;
  const double *dx = grid->dx;
  int ndim = dgg->range.ndim;
  int ncurl = inp->ncurl > 0 ? inp->ncurl : inp->nquad + 1;
  assert(ncurl <= 8); // the Gauss-Lobatto tables hold at most 8 nodes
  const double *curl_ords = gkyl_gauss_lobatto_ordinates[ncurl];

  struct gkyl_range corner_range, curl_range;
  dg_geom_tensor_range_init(&corner_range, ndim, 2);
  dg_geom_tensor_range_init(&curl_range, 3, ncurl);

  // vertex data on the vertices of the range
  int vlo[GKYL_MAX_CDIM], vup[GKYL_MAX_CDIM];
  for (int d = 0; d < ndim; ++d) {
    vlo[d] = dgg->range.lower[d];
    vup[d] = dgg->range.upper[d] + 1;
  }
  struct gkyl_range vrange;
  gkyl_range_init(&vrange, ndim, vlo, vup);
  struct gkyl_array *vdata = gkyl_array_new(GKYL_DOUBLE, ndim * corner_range.volume, vrange.volume);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &vrange);
  while (gkyl_range_iter_next(&iter)) {
    double xv[GKYL_MAX_CDIM];
    gkyl_rect_grid_ll_node(grid, iter.idx, xv);
    dg_geom_vertex_data(
      ndim, dx, inp->mapc2p, inp->ctx, &corner_range, xv,
      gkyl_array_fetch(vdata, gkyl_range_idx(&vrange, iter.idx))
    );
  }

  double cvd[8 * 3 * 8]; // 2^3 vertices, 3 components, 2^3 derivative orders
  double *curl_pot = gkyl_malloc(sizeof(double[9]) * curl_range.volume);

  gkyl_range_iter_init(&iter, &dgg->range);
  while (gkyl_range_iter_next(&iter)) {
    dg_geom_cell_data(ndim, dx, &corner_range, &vrange, vdata, iter.idx, cvd);
    if (ndim == 3) {
      dg_geom_curl_potential(&corner_range, &curl_range, curl_ords, dx, cvd, curl_pot);
    }
    long loc = gkyl_range_idx(&dgg->range, iter.idx);

    struct gkyl_dg_vol_geom *vg = gkyl_array_fetch(dgg->vol_geom, loc);
    for (long q = 0; q < dgg->vol_quad_range.volume; ++q) {
      const double *eta = &dgg->vol_ords[ndim * q];

      struct gkyl_vec3 tang[3];
      dg_geom_tangents(ndim, dx, &corner_range, cvd, eta, &vg[q].x, tang);
      double Jc = gkyl_vec3_triple(tang[0], tang[1], tang[2]);
      for (int i = 0; i < 3; ++i) {
        struct gkyl_vec3 jac_dual =
          dg_geom_metric(ndim, &curl_range, curl_ords, dx, curl_pot, tang, eta, i);
        vg[q].tang[i] = tang[i];
        vg[q].dual[i] = gkyl_vec3_scale(1.0 / Jc, jac_dual);
      }
      vg[q].Jc = Jc;
    }

    for (int d = 0; d < ndim; ++d) {
      struct gkyl_dg_surf_geom *sg = gkyl_array_fetch(dgg->surf_geom[d], loc);
      for (long q = 0; q < dgg->surf_quad_range.volume; ++q) {
        double eta[GKYL_MAX_CDIM];
        dg_geom_surf_eta(dgg, d, q, eta);

        struct gkyl_vec3 tang[3];
        dg_geom_tangents(ndim, dx, &corner_range, cvd, eta, &sg[q].x, tang);
        struct gkyl_vec3 jac_dual =
          dg_geom_metric(ndim, &curl_range, curl_ords, dx, curl_pot, tang, eta, d);
        dg_geom_face_frame(jac_dual, tang[dg_geom_tau1_dir[ndim - 1][d]], &sg[q]);
      }
    }
  }

  gkyl_free(curl_pot);
  gkyl_array_release(vdata);
}

void
gkyl_dg_geom_map_cell_set(
  struct gkyl_dg_geom_map_cell *cell, const struct gkyl_rect_grid *grid, evalf_t mapc2p, void *ctx,
  const int *idx
)
{
  int ndim = grid->ndim;
  struct gkyl_range corner_range;
  dg_geom_tensor_range_init(&corner_range, ndim, 2);

  struct gkyl_range_iter vert_iter;
  gkyl_range_iter_init(&vert_iter, &corner_range);
  while (gkyl_range_iter_next(&vert_iter)) {
    int vidx[GKYL_MAX_CDIM];
    for (int d = 0; d < ndim; ++d) {
      vidx[d] = idx[d] + vert_iter.idx[d];
    }
    double xv[GKYL_MAX_CDIM], vd[3 * 8];
    gkyl_rect_grid_ll_node(grid, vidx, xv);
    dg_geom_vertex_data(ndim, grid->dx, mapc2p, ctx, &corner_range, xv, vd);
    long v = gkyl_range_idx(&corner_range, vert_iter.idx);
    dg_geom_cell_vertex(ndim, grid->dx, &corner_range, v, vd, cell->cvd);
  }
  for (int d = 0; d < ndim; ++d) {
    cell->idx[d] = idx[d];
  }
  cell->is_set = true;
}

void
gkyl_dg_geom_map_cell_eval(
  const struct gkyl_dg_geom_map_cell *cell, const struct gkyl_rect_grid *grid, const double *eta,
  struct gkyl_vec3 *x, struct gkyl_vec3 tang[3]
)
{
  struct gkyl_range corner_range;
  dg_geom_tensor_range_init(&corner_range, grid->ndim, 2);
  *x = (struct gkyl_vec3){{0.0, 0.0, 0.0}};
  dg_geom_tangents(grid->ndim, grid->dx, &corner_range, cell->cvd, eta, x, tang);
}

struct gkyl_dg_geom *
gkyl_dg_geom_new(const struct gkyl_dg_geom_inp *inp)
{
  struct gkyl_dg_geom *dgg = gkyl_malloc(sizeof *dgg);

  dgg->range = *inp->range;

  int ndim = dgg->range.ndim;
  int shape[GKYL_MAX_CDIM];
  for (int d = 0; d < ndim; ++d) {
    shape[d] = inp->nquad;
  }

  // NOTE: surfaces are ndim-1 objects
  gkyl_range_init_from_shape(&dgg->surf_quad_range, ndim - 1, shape);
  gkyl_range_init_from_shape(&dgg->vol_quad_range, ndim, shape);

  for (int d = 0; d < ndim; ++d) {
    dgg->surf_geom[d] = gkyl_array_new(
      GKYL_USER, sizeof(struct gkyl_dg_surf_geom[dgg->surf_quad_range.volume]), dgg->range.volume
    );
  }

  dgg->vol_geom = gkyl_array_new(
    GKYL_USER, sizeof(struct gkyl_dg_vol_geom[dgg->vol_quad_range.volume]), dgg->range.volume
  );

  // compute surface and volume quadrature weights & ordinates
  long nsq = dgg->surf_quad_range.volume;
  dgg->surf_weights = gkyl_malloc(sizeof(double) * nsq);
  dgg->surf_ords = gkyl_malloc(sizeof(double) * nsq * (ndim - 1));
  gkyl_ndim_ordinates_weights(ndim - 1, dgg->surf_ords, dgg->surf_weights, inp->nquad);

  long nvq = dgg->vol_quad_range.volume;
  dgg->vol_weights = gkyl_malloc(sizeof(double) * nvq);
  dgg->vol_ords = gkyl_malloc(sizeof(double) * nvq * ndim);
  gkyl_ndim_ordinates_weights(ndim, dgg->vol_ords, dgg->vol_weights, inp->nquad);

  if (!inp->skip_geometry_creation) {
    dg_geom_populate(dgg, inp);
  }

  dgg->flags = 0;
  GKYL_CLEAR_CU_ALLOC(dgg->flags);
  dgg->ref_count = gkyl_ref_count_init(gkyl_dg_geom_free);
  dgg->on_dev = dgg; // CPU eqn obj points to itself

  return dgg;
}

struct gkyl_dg_geom *
gkyl_dg_geom_new_from_host(
  const struct gkyl_dg_geom_inp *inp, struct gkyl_dg_geom *up_host, bool use_gpu
)
{
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    return gkyl_dg_geom_cu_dev_new_from_host(inp, up_host);
  }
#endif
  return up_host;
}

// Basis functions at the volume nodes of the geometry: phi[n*num_basis + k] (host array, freed
// by the caller).
static double *
dg_geom_basis_at_vol_nodes(const struct gkyl_dg_geom *dgg, const struct gkyl_basis *basis)
{
  int ndim = basis->ndim, nb = basis->num_basis;
  long nvn = dgg->vol_quad_range.volume;
  assert(dgg->range.ndim == ndim);
  double *phi = gkyl_malloc(sizeof(double[nvn * nb]));
  for (long n = 0; n < nvn; ++n) {
    basis->eval(&dgg->vol_ords[ndim * n], &phi[n * nb]);
  }
  return phi;
}

// Expansion of a function on the basis from its values at the volume nodes (f[n*stride]), by the
// Gauss-Legendre quadrature of the nodes, with the weights of the nodes times wfac[n].
static void
dg_geom_proj_nodal(
  const struct gkyl_dg_geom *dgg, int nb, const double *phi, const double *wfac, const double *f,
  int stride, double *out
)
{
  long nvn = dgg->vol_quad_range.volume;
  for (int k = 0; k < nb; ++k) {
    out[k] = 0.0;
  }
  for (long n = 0; n < nvn; ++n) {
    double wf = dgg->vol_weights[n] * wfac[n] * f[n * stride];
    for (int k = 0; k < nb; ++k) {
      out[k] += wf * phi[n * nb + k];
    }
  }
}

// Value at volume node n of an expansion on the basis.
static double
dg_geom_eval_nodal(int nb, const double *phi, long n, const double *f)
{
  double sum = 0.0;
  for (int k = 0; k < nb; ++k) {
    sum += f[k] * phi[n * nb + k];
  }
  return sum;
}

void
gkyl_dg_geom_proj_jac(
  const struct gkyl_dg_geom *dgg, const struct gkyl_basis *basis, const struct gkyl_range *range,
  double tm, evalf_t func, void *ctx, int num_ret_vals, struct gkyl_array *out
)
{
  int nb = basis->num_basis;
  long nvn = dgg->vol_quad_range.volume;
  double *phi = dg_geom_basis_at_vol_nodes(dgg, basis);
  double *jc = gkyl_malloc(sizeof(double[nvn]));
  // Zeroed: the values that func does not set are zero (as in gkyl_proj_on_basis).
  double *fn = gkyl_calloc(nvn * num_ret_vals, sizeof(double));

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    for (long n = 0; n < nvn; ++n) {
      jc[n] = vg[n].Jc;
      func(tm, vg[n].x.x, &fn[n * num_ret_vals], ctx);
    }
    double *out_c = gkyl_array_fetch(out, gkyl_range_idx(range, iter.idx));
    for (int c = 0; c < num_ret_vals; ++c) {
      dg_geom_proj_nodal(dgg, nb, phi, jc, &fn[c], num_ret_vals, &out_c[c * nb]);
    }
  }
  gkyl_free(fn);
  gkyl_free(jc);
  gkyl_free(phi);
}

// Values pj at num_nodes nodes of the projection of the Jacobian, Pi(J), in the cell whose geometry
// at the volume nodes is vg: the projection by the quadrature of the volume nodes (phi: the basis
// at the volume nodes), evaluated with phi_out, the basis at the nodes of pj (jc: scratch of a
// value per volume node, ones: 1 at every volume node, jac: scratch of an expansion).
static void
dg_geom_proj_jac_at_nodes(
  const struct gkyl_dg_geom *dgg, int nb, const double *phi, const struct gkyl_dg_vol_geom *vg,
  double *jc, const double *ones, double *jac, long num_nodes, const double *phi_out, double *pj
)
{
  long nvn = dgg->vol_quad_range.volume;
  for (long n = 0; n < nvn; ++n) {
    jc[n] = vg[n].Jc;
  }
  dg_geom_proj_nodal(dgg, nb, phi, jc, ones, 1, jac);
  for (long n = 0; n < num_nodes; ++n) {
    pj[n] = dg_geom_eval_nodal(nb, phi_out, n, jac);
  }
}

// Multiply (power = 1) or divide (power = -1) fields by the projection of the Jacobian at the
// volume nodes.
static void
dg_geom_scale_jac(
  const struct gkyl_dg_geom *dgg, const struct gkyl_basis *basis, const struct gkyl_range *range,
  int num_comp, int power, const struct gkyl_array *in, struct gkyl_array *out
)
{
  int nb = basis->num_basis;
  long nvn = dgg->vol_quad_range.volume;
  double *phi = dg_geom_basis_at_vol_nodes(dgg, basis);
  double *jc = gkyl_malloc(sizeof(double[nvn]));
  double *ones = gkyl_malloc(sizeof(double[nvn]));
  double *fac = gkyl_malloc(sizeof(double[nvn]));
  double *fn = gkyl_malloc(sizeof(double[nvn]));
  double *jac = gkyl_malloc(sizeof(double[nb]));
  for (long n = 0; n < nvn; ++n) {
    ones[n] = 1.0;
  }

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    dg_geom_proj_jac_at_nodes(dgg, nb, phi, vg, jc, ones, jac, nvn, phi, fac);
    for (long n = 0; n < nvn; ++n) {
      fac[n] = power > 0 ? fac[n] : 1.0 / fac[n];
    }
    long loc = gkyl_range_idx(range, iter.idx);
    const double *in_c = gkyl_array_cfetch(in, loc);
    double *out_c = gkyl_array_fetch(out, loc);
    for (int c = 0; c < num_comp; ++c) {
      for (long n = 0; n < nvn; ++n) {
        fn[n] = dg_geom_eval_nodal(nb, phi, n, &in_c[c * nb]);
      }
      dg_geom_proj_nodal(dgg, nb, phi, fac, fn, 1, &out_c[c * nb]);
    }
  }
  gkyl_free(jac);
  gkyl_free(fn);
  gkyl_free(fac);
  gkyl_free(ones);
  gkyl_free(jc);
  gkyl_free(phi);
}

void
gkyl_dg_geom_proj_jac_nodal(
  const struct gkyl_dg_geom *dgg, const struct gkyl_basis *basis, const struct gkyl_range *range,
  int nquad, struct gkyl_array *out
)
{
  int ndim = basis->ndim, nb = basis->num_basis;
  long nvn = dgg->vol_quad_range.volume;
  // the nodes of the output: the tensor Gauss-Legendre nodes of nquad points per direction
  int shape[GKYL_MAX_CDIM];
  for (int d = 0; d < ndim; ++d) {
    shape[d] = nquad;
  }
  struct gkyl_range out_quad_range;
  gkyl_range_init_from_shape(&out_quad_range, ndim, shape);
  long num_nodes = out_quad_range.volume;
  assert(out->ncomp == num_nodes);
  double *ords = gkyl_malloc(sizeof(double[ndim * num_nodes]));
  double *weights = gkyl_malloc(sizeof(double[num_nodes]));
  gkyl_ndim_ordinates_weights(ndim, ords, weights, nquad);
  double *phi_out = gkyl_malloc(sizeof(double[num_nodes * nb]));
  for (long n = 0; n < num_nodes; ++n) {
    basis->eval(&ords[ndim * n], &phi_out[n * nb]);
  }
  double *phi = dg_geom_basis_at_vol_nodes(dgg, basis);
  double *jc = gkyl_malloc(sizeof(double[nvn]));
  double *ones = gkyl_malloc(sizeof(double[nvn]));
  double *jac = gkyl_malloc(sizeof(double[nb]));
  for (long n = 0; n < nvn; ++n) {
    ones[n] = 1.0;
  }

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    double *out_c = gkyl_array_fetch(out, gkyl_range_idx(range, iter.idx));
    dg_geom_proj_jac_at_nodes(dgg, nb, phi, vg, jc, ones, jac, num_nodes, phi_out, out_c);
  }
  gkyl_free(jac);
  gkyl_free(ones);
  gkyl_free(jc);
  gkyl_free(phi);
  gkyl_free(phi_out);
  gkyl_free(weights);
  gkyl_free(ords);
}

void
gkyl_dg_geom_divide_jac(
  const struct gkyl_dg_geom *dgg, const struct gkyl_basis *basis, const struct gkyl_range *range,
  int num_comp, const struct gkyl_array *in, struct gkyl_array *out
)
{
  dg_geom_scale_jac(dgg, basis, range, num_comp, -1, in, out);
}

void
gkyl_dg_geom_rescale_jac(
  const struct gkyl_dg_geom *dgg, const struct gkyl_basis *basis, const struct gkyl_range *range,
  int num_comp, const struct gkyl_array *in, struct gkyl_array *out
)
{
  dg_geom_scale_jac(dgg, basis, range, num_comp, 1, in, out);
}

struct gkyl_dg_geom *
gkyl_dg_geom_acquire(const struct gkyl_dg_geom *dgg)
{
  gkyl_ref_count_inc(&dgg->ref_count);
  return (struct gkyl_dg_geom *)dgg;
}

void
gkyl_dg_geom_write(const struct gkyl_dg_geom *dgg, const char *fname)
{
}

void
gkyl_dg_geom_release(const struct gkyl_dg_geom *dgg)
{
  gkyl_ref_count_dec(&dgg->ref_count);
}

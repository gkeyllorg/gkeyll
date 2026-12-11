#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array.h>
#include <gkyl_dg_geom.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_math.h>
#include <gkyl_util.h>

static bool
dg_geom_is_cu_dev(const struct gkyl_dg_geom *dgg)
{
  return GKYL_IS_CU_ALLOC(dgg->flags);
}

void
dg_geom_free(const struct gkyl_ref_count *ref)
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

// Vertex data of the map at the vertex xv: for each physical component c < ndim and each alpha in
// {0,1}^ndim (bit d set: one derivative in computational direction d), the derivative
// d^alpha X_c, stored at vd[c * 2^ndim + alpha]. The derivatives are fourth-order central
// differences of the map with step 0.1 dx, nested for the mixed derivatives, so the map is
// evaluated on the 5^ndim points xv + (k - 2) 0.1 dx, k = 0, ..., 4 in each direction.
static void
dg_geom_vertex_data(
  int ndim, const double *dx, evalf_t mapc2p, void *ctx, const double *xv, double *vd
)
{
  const double w_val[5] = {0.0, 0.0, 1.0, 0.0, 0.0};
  const double w_der[5] = {1.0, -8.0, 0.0, 8.0, -1.0}; // times 1 / (12 h)
  int nder = 1 << ndim, npts = 1;
  double h[GKYL_MAX_CDIM];
  for (int d = 0; d < ndim; ++d) {
    h[d] = 0.1 * dx[d];
    npts *= 5;
  }
  for (int i = 0; i < ndim * nder; ++i) {
    vd[i] = 0.0;
  }

  for (int p = 0; p < npts; ++p) {
    int k[GKYL_MAX_CDIM], r = p;
    for (int d = ndim - 1; d >= 0; --d) {
      k[d] = r % 5;
      r /= 5;
    }
    double xc[GKYL_MAX_CDIM], xp[3];
    for (int d = 0; d < ndim; ++d) {
      xc[d] = xv[d] + (k[d] - 2) * h[d];
    }
    dg_geom_eval_map(mapc2p, ctx, ndim, xc, xp);

    for (int a = 0; a < nder; ++a) {
      double w = 1.0;
      for (int d = 0; d < ndim; ++d) {
        w *= ((a >> d) & 1) ? w_der[k[d]] / (12.0 * h[d]) : w_val[k[d]];
      }
      for (int c = 0; c < ndim; ++c) {
        vd[c * nder + a] += w * xp[c];
      }
    }
  }
}

// Vertex data of the cell idx in units of the reference cell [-1, 1]^ndim: each derivative in
// direction d is scaled by dx[d] / 2. Stored at cvd[(v * ndim + c) * 2^ndim + alpha], with bit d of
// v set for the upper vertex in direction d.
static void
dg_geom_cell_data(
  int ndim, const double *dx, const struct gkyl_range *vrange, const struct gkyl_array *vdata,
  const int *idx, double *cvd
)
{
  int nder = 1 << ndim;
  for (int v = 0; v < nder; ++v) {
    int vidx[GKYL_MAX_CDIM];
    for (int d = 0; d < ndim; ++d) {
      vidx[d] = idx[d] + ((v >> d) & 1);
    }
    const double *vd = gkyl_array_cfetch(vdata, gkyl_range_idx(vrange, vidx));
    for (int c = 0; c < ndim; ++c) {
      for (int a = 0; a < nder; ++a) {
        double scale = 1.0;
        for (int d = 0; d < ndim; ++d) {
          scale *= ((a >> d) & 1) ? 0.5 * dx[d] : 1.0;
        }
        cvd[(v * ndim + c) * nder + a] = scale * vd[c * nder + a];
      }
    }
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

// Tensor-product cubic Hermite interpolant of the cell data cvd at the reference coordinates eta:
// x[c] = X_c and dxde[k][c] = d X_c / d eta_k.
static void
dg_geom_cubic_eval(int ndim, const double *cvd, const double *eta, double x[3], double dxde[3][3])
{
  double h[GKYL_MAX_CDIM][2][2], dh[GKYL_MAX_CDIM][2][2];
  for (int d = 0; d < ndim; ++d) {
    dg_geom_hermite_1d(eta[d], h[d], dh[d]);
  }
  for (int c = 0; c < 3; ++c) {
    x[c] = 0.0;
    for (int k = 0; k < 3; ++k) {
      dxde[k][c] = 0.0;
    }
  }

  int nder = 1 << ndim;
  for (int v = 0; v < nder; ++v) {
    for (int a = 0; a < nder; ++a) {
      double f = 1.0, g[GKYL_MAX_CDIM];
      for (int k = 0; k < ndim; ++k) {
        g[k] = 1.0;
      }
      for (int d = 0; d < ndim; ++d) {
        int s = (v >> d) & 1, b = (a >> d) & 1;
        f *= h[d][s][b];
        for (int k = 0; k < ndim; ++k) {
          g[k] *= k == d ? dh[d][s][b] : h[d][s][b];
        }
      }
      for (int c = 0; c < ndim; ++c) {
        double val = cvd[(v * ndim + c) * nder + a];
        x[c] += f * val;
        for (int k = 0; k < ndim; ++k) {
          dxde[k][c] += g[k] * val;
        }
      }
    }
  }
}

// Position x of the cubic at eta and its tangent vectors e_k = d x / d xi_k (computational
// coordinates xi): from the cubic for k < ndim, the unit vector of direction k otherwise.
static void
dg_geom_tangents(
  int ndim, const double *dx, const double *cvd, const double *eta, struct gkyl_vec3 *x,
  struct gkyl_vec3 tang[3]
)
{
  double dxde[3][3];
  dg_geom_cubic_eval(ndim, cvd, eta, x->x, dxde);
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

// 3D only. G at the nl^3 Gauss-Lobatto nodes of the cell: G[(L * 3 + n) * 3 + j] = X_l d X_m /
// d xi_j with (n, m, l) cyclic.
static void
dg_geom_curl_potential(int nl, const double *lob, const double *dx, const double *cvd, double *G)
{
  for (int L = 0; L < nl * nl * nl; ++L) {
    double eta[3] = {lob[L / (nl * nl)], lob[(L / nl) % nl], lob[L % nl]};
    double x[3], dxde[3][3];
    dg_geom_cubic_eval(3, cvd, eta, x, dxde);
    for (int n = 0; n < 3; ++n) {
      int m = (n + 1) % 3, l = (n + 2) % 3;
      for (int j = 0; j < 3; ++j) {
        G[(L * 3 + n) * 3 + j] = x[l] * 2.0 / dx[j] * dxde[j][m];
      }
    }
  }
}

// 3D only. J e^i at eta by the conservative curl form: (J e^i)_n = -(d_j I(G_nk) - d_k I(G_nj)),
// (i, j, k) cyclic, with I the interpolant on the Gauss-Lobatto nodes and d_j = d / d xi_j.
static struct gkyl_vec3
dg_geom_curl_metric(
  int nl, const double *lob, const double *dx, const double *G, const double *eta, int i
)
{
  double l[3][8], dl[3][8]; // at most 8 Gauss-Lobatto nodes
  for (int d = 0; d < 3; ++d) {
    dg_geom_lagrange(nl, lob, eta[d], l[d], dl[d]);
  }
  int j = (i + 1) % 3, k = (i + 2) % 3;

  struct gkyl_vec3 Ja = gkyl_vec3_zeros();
  for (int L = 0; L < nl * nl * nl; ++L) {
    int a[3] = {L / (nl * nl), (L / nl) % nl, L % nl};
    // d/d eta_j and d/d eta_k of the Lagrange product of node L
    double dj = 1.0, dk = 1.0;
    for (int d = 0; d < 3; ++d) {
      dj *= d == j ? dl[d][a[d]] : l[d][a[d]];
      dk *= d == k ? dl[d][a[d]] : l[d][a[d]];
    }
    for (int n = 0; n < 3; ++n) {
      Ja.x[n] -=
        2.0 / dx[j] * dj * G[(L * 3 + n) * 3 + k] - 2.0 / dx[k] * dk * G[(L * 3 + n) * 3 + j];
    }
  }
  return Ja;
}

// J e^i at eta: the cross product of the cubic's tangents in 1D and 2D, the curl form in 3D.
static struct gkyl_vec3
dg_geom_metric(
  int ndim, int nl, const double *lob, const double *dx, const double *G,
  const struct gkyl_vec3 tang[3], const double *eta, int i
)
{
  if (ndim == 3) {
    return dg_geom_curl_metric(nl, lob, dx, G, eta, i);
  }
  return gkyl_vec3_cross(tang[(i + 1) % 3], tang[(i + 2) % 3]);
}

// Geometry at the volume and surface quadrature nodes of every cell of the range, from the C^1
// cubic interpolant of mapc2p.
static void
dg_geom_populate(struct gkyl_dg_geom *dgg, const struct gkyl_dg_geom_inp *inp)
{
  const struct gkyl_rect_grid *grid = inp->grid;
  const double *dx = grid->dx;
  int ndim = dgg->range.ndim, nder = 1 << ndim;
  int nl = inp->ncurl > 0 ? inp->ncurl : inp->nquad + 1;
  assert(nl <= 8); // the Gauss-Lobatto tables hold at most 8 nodes
  const double *lob = gkyl_gauss_lobatto_ordinates[nl];

  // vertex data on the vertices of the range
  int vlo[GKYL_MAX_CDIM], vup[GKYL_MAX_CDIM];
  for (int d = 0; d < ndim; ++d) {
    vlo[d] = dgg->range.lower[d];
    vup[d] = dgg->range.upper[d] + 1;
  }
  struct gkyl_range vrange;
  gkyl_range_init(&vrange, ndim, vlo, vup);
  struct gkyl_array *vdata = gkyl_array_new(GKYL_DOUBLE, ndim * nder, vrange.volume);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &vrange);
  while (gkyl_range_iter_next(&iter)) {
    double xv[GKYL_MAX_CDIM];
    gkyl_rect_grid_ll_node(grid, iter.idx, xv);
    dg_geom_vertex_data(
      ndim, dx, inp->mapc2p, inp->ctx, xv,
      gkyl_array_fetch(vdata, gkyl_range_idx(&vrange, iter.idx))
    );
  }

  double cvd[8 * 3 * 8];
  double *G = gkyl_malloc(sizeof(double[9]) * nl * nl * nl);

  gkyl_range_iter_init(&iter, &dgg->range);
  while (gkyl_range_iter_next(&iter)) {
    dg_geom_cell_data(ndim, dx, &vrange, vdata, iter.idx, cvd);
    if (ndim == 3) {
      dg_geom_curl_potential(nl, lob, dx, cvd, G);
    }
    long loc = gkyl_range_idx(&dgg->range, iter.idx);

    struct gkyl_dg_vol_geom *vg = gkyl_array_fetch(dgg->vol_geom, loc);
    for (long q = 0; q < dgg->vol_quad_range.volume; ++q) {
      const double *eta = &dgg->vol_ords[ndim * q];

      struct gkyl_vec3 tang[3];
      dg_geom_tangents(ndim, dx, cvd, eta, &vg[q].x, tang);
      double Jc = gkyl_vec3_triple(tang[0], tang[1], tang[2]);
      for (int i = 0; i < 3; ++i) {
        vg[q].tang[i] = tang[i];
        vg[q].dual[i] =
          gkyl_vec3_scale(1.0 / Jc, dg_geom_metric(ndim, nl, lob, dx, G, tang, eta, i));
      }
      vg[q].Jc = Jc;
    }

    for (int d = 0; d < ndim; ++d) {
      // tangent along which tau1 lies, as in the wave geometry
      int t = ndim == 2 ? 1 - d : (d + 1) % 3;
      struct gkyl_dg_surf_geom *sg = gkyl_array_fetch(dgg->surf_geom[d], loc);
      for (long q = 0; q < dgg->surf_quad_range.volume; ++q) {
        // the lower face, with the surface ordinates in the other directions in order
        double eta[GKYL_MAX_CDIM];
        for (int k = 0, count = 0; k < ndim; ++k) {
          eta[k] = k == d ? -1.0 : dgg->surf_ords[(ndim - 1) * q + count];
          count += k == d ? 0 : 1;
        }

        struct gkyl_vec3 tang[3];
        dg_geom_tangents(ndim, dx, cvd, eta, &sg[q].x, tang);
        struct gkyl_vec3 Ja = dg_geom_metric(ndim, nl, lob, dx, G, tang, eta, d);
        double area = gkyl_vec3_len(Ja);
        struct gkyl_vec3 norm = gkyl_vec3_scale(1.0 / area, Ja);
        struct gkyl_vec3 tau1 =
          gkyl_vec3_norm(gkyl_vec3_sub(tang[t], gkyl_vec3_scale(gkyl_vec3_dot(tang[t], norm), norm))
          );
        sg[q].area_elem = area;
        sg[q].norm = norm;
        sg[q].tau1 = tau1;
        sg[q].tau2 = gkyl_vec3_cross(norm, tau1);
      }
    }
  }

  gkyl_free(G);
  gkyl_array_release(vdata);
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
  dgg->ref_count = gkyl_ref_count_init(dg_geom_free);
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
    for (long n = 0; n < nvn; ++n) {
      jc[n] = vg[n].Jc;
    }
    dg_geom_proj_nodal(dgg, nb, phi, jc, ones, 1, jac);
    for (long n = 0; n < nvn; ++n) {
      double pj = dg_geom_eval_nodal(nb, phi, n, jac);
      fac[n] = power > 0 ? pj : 1.0 / pj;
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

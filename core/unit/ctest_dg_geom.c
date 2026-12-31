#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_geom.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_math.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

#include <math.h>
#include <string.h>

// Maps and their exact tangents e_k = dx/dxi_k: tang[k][c].
struct test_map {
  void (*map)(double t, const double *xc, double *xp, void *ctx);
  void (*tang)(const double *xc, double tang[3][3]);
};

// affine maps with non-orthogonal tangents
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

// polar map on (r, theta)
static void
polar_map(double t, const double *xc, double *xp, void *ctx)
{
  xp[0] = xc[0] * cos(xc[1]);
  xp[1] = xc[0] * sin(xc[1]);
}

static void
polar_tang(const double *xc, double tang[3][3])
{
  double r = xc[0], th = xc[1];
  double e[3][3] = {{cos(th), sin(th), 0.0}, {-r * sin(th), r * cos(th), 0.0}, {0.0, 0.0, 1.0}};
  memcpy(tang, e, sizeof(e));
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

static void
sphere_tang(const double *xc, double tang[3][3])
{
  double r = xc[0], th = xc[1], ph = xc[2];
  double e[3][3] = {
    {sin(th) * cos(ph), sin(th) * sin(ph), cos(th)},
    {r * cos(th) * cos(ph), r * cos(th) * sin(ph), -r * sin(th)},
    {-r * sin(th) * sin(ph), r * sin(th) * cos(ph), 0.0}
  };
  memcpy(tang, e, sizeof(e));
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

static struct gkyl_dg_geom *
mk_geom(
  int ndim, const double *lower, const double *upper, const int *cells, int nquad, int ncurl,
  void (*map)(double, const double *, double *, void *), void *ctx, struct gkyl_rect_grid *grid,
  struct gkyl_range *local, struct gkyl_range *local_ext
)
{
  gkyl_rect_grid_init(grid, ndim, lower, upper, cells);
  int nghost[GKYL_MAX_CDIM] = {1, 1, 1};
  gkyl_create_grid_ranges(grid, nghost, local_ext, local);
  struct gkyl_dg_geom_inp inp = {
    .grid = grid,
    .range = local_ext,
    .nquad = nquad,
    .ncurl = ncurl,
    .mapc2p = map,
    .ctx = ctx,
  };
  return gkyl_dg_geom_new(&inp);
}

// Computational coordinates of the point eta of cell idx.
static void
comp_coords(const struct gkyl_rect_grid *grid, const int *idx, const double *eta, double *xc)
{
  double xmid[GKYL_MAX_CDIM];
  gkyl_rect_grid_cell_center(grid, idx, xmid);
  for (int d = 0; d < grid->ndim; ++d) {
    xc[d] = xmid[d] + 0.5 * grid->dx[d] * eta[d];
  }
}

// Reference coordinates of surface node q of the lower face perpendicular to d.
static void
surf_eta(const struct gkyl_dg_geom *dgg, int ndim, int d, long q, double *eta)
{
  const double *surf_ords = &dgg->surf_ords[(ndim - 1) * q];
  for (int k = 0; k < d; ++k) {
    eta[k] = surf_ords[k];
  }
  eta[d] = -1.0;
  for (int k = d + 1; k < ndim; ++k) {
    eta[k] = surf_ords[k - 1];
  }
}

// Frames (norm, tau1, tau2) of gkyl_wave_geom on a Cartesian grid: wave_frame[ndim - 1][d] on the
// faces normal to direction d.
static const double wave_frame[3][3][3][3] = {
  {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}},
  {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {{0, 1, 0}, {1, 0, 0}, {0, 0, -1}}},
  {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
   {{0, 1, 0}, {0, 0, 1}, {1, 0, 0}},
   {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}}}
};

// Direction k of the edge e_k of a face from which gkyl_wave_geom makes tau1:
// wave_tau1_dir[ndim - 1][d] on the faces normal to direction d.
static const int wave_tau1_dir[3][3] = {{1}, {1, 0}, {1, 2, 0}};

static double
vec_err(struct gkyl_vec3 a, const double *b)
{
  return fmax(fabs(a.x[0] - b[0]), fmax(fabs(a.x[1] - b[1]), fabs(a.x[2] - b[2])));
}

// Geometry from exact tangents: J and J e^i.
static void
exact_geom(int ndim, double tang[3][3], double *J, double Ja[3][3])
{
  struct gkyl_vec3 e[3];
  for (int k = 0; k < 3; ++k) {
    e[k] = gkyl_vec3_new(tang[k][0], tang[k][1], tang[k][2]);
  }
  *J = gkyl_vec3_triple(e[0], e[1], e[2]);
  for (int i = 0; i < 3; ++i) {
    struct gkyl_vec3 c = gkyl_vec3_cross(e[(i + 1) % 3], e[(i + 2) % 3]);
    for (int n = 0; n < 3; ++n) {
      Ja[i][n] = c.x[n];
    }
  }
}

// Largest errors over the local cells against the exact map and tangents: tangents, J
// (relative), duals, normals (all relative to the largest tangent) and positions of the volume
// and surface nodes.
static void
geom_errors(
  const struct gkyl_dg_geom *dgg, const struct gkyl_rect_grid *grid, const struct gkyl_range *local,
  void (*map)(double, const double *, double *, void *),
  void (*tangf)(const double *, double[3][3]), double err[5]
)
{
  int ndim = grid->ndim;
  for (int k = 0; k < 5; ++k) {
    err[k] = 0.0;
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, local);
  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    for (long q = 0; q < dgg->vol_quad_range.volume; ++q) {
      double xc[3], xp[3] = {0.0, 0.0, 0.0}, tang[3][3], J, Ja[3][3];
      comp_coords(grid, iter.idx, &dgg->vol_ords[ndim * q], xc);
      map(0.0, xc, xp, 0);
      err[4] = fmax(err[4], vec_err(vg[q].x, xp));
      tangf(xc, tang);
      exact_geom(ndim, tang, &J, Ja);
      double tmax = 0.0;
      for (int k = 0; k < ndim; ++k) {
        tmax = fmax(
          tmax, sqrt(tang[k][0] * tang[k][0] + tang[k][1] * tang[k][1] + tang[k][2] * tang[k][2])
        );
      }
      for (int k = 0; k < 3; ++k) {
        err[0] = fmax(err[0], vec_err(vg[q].tang[k], tang[k]) / tmax);
        double dual[3] = {Ja[k][0] / J, Ja[k][1] / J, Ja[k][2] / J};
        err[2] = fmax(err[2], vec_err(vg[q].dual[k], dual) * tmax);
      }
      err[1] = fmax(err[1], fabs(vg[q].Jc - J) / fabs(J));
    }
    for (int d = 0; d < ndim; ++d) {
      const struct gkyl_dg_surf_geom *sg = gkyl_dg_geom_get_surf(dgg, d, iter.idx);
      for (long q = 0; q < dgg->surf_quad_range.volume; ++q) {
        double eta[3], xc[3], xp[3] = {0.0, 0.0, 0.0}, tang[3][3], J, Ja[3][3];
        surf_eta(dgg, ndim, d, q, eta);
        comp_coords(grid, iter.idx, eta, xc);
        map(0.0, xc, xp, 0);
        err[4] = fmax(err[4], vec_err(sg[q].x, xp));
        tangf(xc, tang);
        exact_geom(ndim, tang, &J, Ja);
        double len = sqrt(Ja[d][0] * Ja[d][0] + Ja[d][1] * Ja[d][1] + Ja[d][2] * Ja[d][2]);
        double norm[3] = {Ja[d][0] / len, Ja[d][1] / len, Ja[d][2] / len};
        err[3] = fmax(err[3], vec_err(sg[q].norm, norm));
        err[3] = fmax(err[3], fabs(sg[q].area_elem - len) / len);
      }
    }
  }
}

// Legendre polynomial of degree m and its derivative at t.
static void
legendre(int m, double t, double *p, double *dp)
{
  double p0 = 1.0, p1 = t, d0 = 0.0, d1 = 1.0;
  if (m == 0) {
    *p = 1.0;
    *dp = 0.0;
    return;
  }
  for (int k = 2; k <= m; ++k) {
    double p2 = ((2 * k - 1) * t * p1 - (k - 1) * p0) / k;
    double d2 = d0 + (2 * k - 1) * p1;
    p0 = p1;
    p1 = p2;
    d0 = d1;
    d1 = d2;
  }
  *p = p1;
  *dp = d1;
}

// Discrete metric identity (free stream) in the weak form of degree p: for every tensor Legendre
// test function phi of degree p in each direction and every physical component n,
//   sum_d [ int_faces phi J e^d_n - int_cell d_d phi J e^d_n ] = 0
// with Gauss-Legendre quadrature on the stored nodes. Returns the largest residual over the local
// cells relative to the sum over the faces of |phi J e^d_n|.
static double
free_stream_residual(
  const struct gkyl_dg_geom *dgg, const struct gkyl_rect_grid *grid, const struct gkyl_range *local,
  int p
)
{
  int ndim = grid->ndim, nphi = 1;
  for (int d = 0; d < ndim; ++d) {
    nphi *= p + 1;
  }
  double worst = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, local);
  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    for (int f = 0; f < nphi; ++f) {
      int m[3] = {0, 0, 0};
      for (int d = ndim - 1, r = f; d >= 0; --d) {
        m[d] = r % (p + 1);
        r /= p + 1;
      }
      for (int n = 0; n < 3; ++n) {
        double res = 0.0, scale = 0.0;
        for (int d = 0; d < ndim; ++d) {
          // the factor of the reference cell common to the face and volume terms of direction d
          double fac = 1.0;
          for (int k = 0; k < ndim; ++k) {
            fac *= k == d ? 1.0 : 0.5 * grid->dx[k];
          }
          int up[3] = {iter.idx[0], ndim > 1 ? iter.idx[1] : 0, ndim > 2 ? iter.idx[2] : 0};
          up[d] += 1;
          const struct gkyl_dg_surf_geom *sl = gkyl_dg_geom_get_surf(dgg, d, iter.idx);
          const struct gkyl_dg_surf_geom *su = gkyl_dg_geom_get_surf(dgg, d, up);
          for (long q = 0; q < dgg->surf_quad_range.volume; ++q) {
            double eta[3], phil = 1.0, phiu = 1.0;
            surf_eta(dgg, ndim, d, q, eta);
            for (int k = 0; k < ndim; ++k) {
              double pk, dpk;
              legendre(m[k], k == d ? -1.0 : eta[k], &pk, &dpk);
              phil *= pk;
              legendre(m[k], k == d ? 1.0 : eta[k], &pk, &dpk);
              phiu *= pk;
            }
            double w = dgg->surf_weights[q];
            double jl = sl[q].area_elem * sl[q].norm.x[n], ju = su[q].area_elem * su[q].norm.x[n];
            res += fac * w * (phiu * ju - phil * jl);
            scale += fac * w * (fabs(phiu * ju) + fabs(phil * jl));
          }
          for (long q = 0; q < dgg->vol_quad_range.volume; ++q) {
            const double *eta = &dgg->vol_ords[ndim * q];
            double dphi = 1.0;
            for (int k = 0; k < ndim; ++k) {
              double pk, dpk;
              legendre(m[k], eta[k], &pk, &dpk);
              dphi *= k == d ? dpk : pk;
            }
            res -= fac * dgg->vol_weights[q] * dphi * vg[q].Jc * vg[q].dual[d].x[n];
          }
        }
        if (scale > 0.0) {
          worst = fmax(worst, fabs(res) / scale);
        }
      }
    }
  }
  return worst;
}

static void
check_identity(int ndim, int nquad)
{
  double lower[3] = {-0.5, 0.25, 1.0}, upper[3] = {1.5, 1.0, 2.5};
  int cells[3] = {4, 3, 2};
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_dg_geom *dgg =
    mk_geom(ndim, lower, upper, cells, nquad, 0, 0, 0, &grid, &local, &local_ext);

  double err = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    for (long q = 0; q < dgg->vol_quad_range.volume; ++q) {
      double xc[3] = {0.0, 0.0, 0.0};
      comp_coords(&grid, iter.idx, &dgg->vol_ords[ndim * q], xc);
      err = fmax(err, vec_err(vg[q].x, xc));
      err = fmax(err, fabs(vg[q].Jc - 1.0));
      for (int k = 0; k < 3; ++k) {
        double ek[3] = {k == 0, k == 1, k == 2};
        err = fmax(err, vec_err(vg[q].tang[k], ek));
        err = fmax(err, vec_err(vg[q].dual[k], ek));
      }
    }
    for (int d = 0; d < ndim; ++d) {
      const double(*frame)[3] = wave_frame[ndim - 1][d];
      const struct gkyl_dg_surf_geom *sg = gkyl_dg_geom_get_surf(dgg, d, iter.idx);
      for (long q = 0; q < dgg->surf_quad_range.volume; ++q) {
        double eta[3], xc[3] = {0.0, 0.0, 0.0};
        surf_eta(dgg, ndim, d, q, eta);
        comp_coords(&grid, iter.idx, eta, xc);
        err = fmax(err, vec_err(sg[q].x, xc));
        err = fmax(err, fabs(sg[q].area_elem - 1.0));
        err = fmax(err, vec_err(sg[q].norm, frame[0]));
        err = fmax(err, vec_err(sg[q].tau1, frame[1]));
        err = fmax(err, vec_err(sg[q].tau2, frame[2]));
      }
    }
  }
  TEST_CHECK(err < 1.0e-12);
  TEST_MSG("identity map, %dD, nquad %d: largest error %.3e", ndim, nquad, err);
  gkyl_dg_geom_release(dgg);
}

void
test_dg_geom_identity(void)
{
  for (int ndim = 1; ndim <= 3; ++ndim) {
    for (int nquad = 2; nquad <= 4; ++nquad) {
      check_identity(ndim, nquad);
    }
  }
}

static void
check_affine(int ndim, int nquad)
{
  double lower[3] = {-0.5, 0.25, 1.0}, upper[3] = {1.5, 1.0, 2.5};
  int cells[3] = {4, 3, 3};
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_dg_geom *dgg =
    mk_geom(ndim, lower, upper, cells, nquad, 0, affine_map, &ndim, &grid, &local, &local_ext);

  double tang[3][3] = {{0.0}};
  for (int k = 0; k < 3; ++k) {
    for (int c = 0; c < 3; ++c) {
      tang[k][c] = k < ndim ? (c < ndim ? aff[c][k] : 0.0) : (c == k ? 1.0 : 0.0);
    }
  }
  double J, Ja[3][3];
  exact_geom(ndim, tang, &J, Ja);

  double err = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    for (long q = 0; q < dgg->vol_quad_range.volume; ++q) {
      double xc[3], xp[3] = {0.0, 0.0, 0.0};
      comp_coords(&grid, iter.idx, &dgg->vol_ords[ndim * q], xc);
      affine_map(0.0, xc, xp, &ndim);
      err = fmax(err, vec_err(vg[q].x, xp));
      err = fmax(err, fabs(vg[q].Jc - J));
      for (int k = 0; k < 3; ++k) {
        double dual[3] = {Ja[k][0] / J, Ja[k][1] / J, Ja[k][2] / J};
        err = fmax(err, vec_err(vg[q].tang[k], tang[k]));
        err = fmax(err, vec_err(vg[q].dual[k], dual));
      }
    }
    for (int d = 0; d < ndim; ++d) {
      double len = sqrt(Ja[d][0] * Ja[d][0] + Ja[d][1] * Ja[d][1] + Ja[d][2] * Ja[d][2]);
      double norm[3] = {Ja[d][0] / len, Ja[d][1] / len, Ja[d][2] / len};
      // The faces are parallelograms that contain the edge e_k from which gkyl_wave_geom makes
      // tau1: tau1 = e_k / |e_k|.
      const double *et = tang[wave_tau1_dir[ndim - 1][d]];
      double et_len = sqrt(et[0] * et[0] + et[1] * et[1] + et[2] * et[2]);
      double tau1[3] = {et[0] / et_len, et[1] / et_len, et[2] / et_len};
      struct gkyl_vec3 tau2 = gkyl_vec3_cross(
        gkyl_vec3_new(norm[0], norm[1], norm[2]), gkyl_vec3_new(tau1[0], tau1[1], tau1[2])
      );
      const struct gkyl_dg_surf_geom *sg = gkyl_dg_geom_get_surf(dgg, d, iter.idx);
      for (long q = 0; q < dgg->surf_quad_range.volume; ++q) {
        double eta[3], xc[3], xp[3] = {0.0, 0.0, 0.0};
        surf_eta(dgg, ndim, d, q, eta);
        comp_coords(&grid, iter.idx, eta, xc);
        affine_map(0.0, xc, xp, &ndim);
        err = fmax(err, vec_err(sg[q].x, xp));
        err = fmax(err, fabs(sg[q].area_elem - len));
        err = fmax(err, vec_err(sg[q].norm, norm));
        err = fmax(err, vec_err(sg[q].tau1, tau1));
        err = fmax(err, vec_err(sg[q].tau2, tau2.x));
      }
    }
  }
  TEST_CHECK(err < 1.0e-12);
  TEST_MSG("affine map, %dD, nquad %d: largest error %.3e", ndim, nquad, err);
  gkyl_dg_geom_release(dgg);
}

void
test_dg_geom_affine(void)
{
  for (int ndim = 1; ndim <= 3; ++ndim) {
    for (int nquad = 2; nquad <= 4; ++nquad) {
      check_affine(ndim, nquad);
    }
  }
}

// The stored ordinates are the tensor products of the Gauss-Legendre nodes, in the order of the
// quadrature ranges.
void
test_dg_geom_ordinates(void)
{
  for (int ndim = 2; ndim <= 3; ++ndim) {
    double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
    int cells[3] = {2, 2, 2}, nquad = 3;
    struct gkyl_rect_grid grid;
    struct gkyl_range local, local_ext;
    struct gkyl_dg_geom *dgg =
      mk_geom(ndim, lower, upper, cells, nquad, 0, 0, 0, &grid, &local, &local_ext);
    const double node[3] = {-sqrt(0.6), 0.0, sqrt(0.6)};
    double err = 0.0;
    struct gkyl_range_iter qiter;
    gkyl_range_iter_init(&qiter, &dgg->vol_quad_range);
    while (gkyl_range_iter_next(&qiter)) {
      const double *ords = gkyl_dg_geom_vol_quad_ords(dgg, qiter.idx);
      for (int d = 0; d < ndim; ++d) {
        err = fmax(err, fabs(ords[d] - node[qiter.idx[d] - dgg->vol_quad_range.lower[d]]));
      }
    }
    gkyl_range_iter_init(&qiter, &dgg->surf_quad_range);
    while (gkyl_range_iter_next(&qiter)) {
      const double *ords = gkyl_dg_geom_surf_quad_ords(dgg, qiter.idx);
      for (int d = 0; d < ndim - 1; ++d) {
        err = fmax(err, fabs(ords[d] - node[qiter.idx[d] - dgg->surf_quad_range.lower[d]]));
      }
    }
    TEST_CHECK(err < 1.0e-15);
    TEST_MSG("%dD ordinates: largest error %.3e", ndim, err);
    gkyl_dg_geom_release(dgg);
  }
}

static void
check_free_stream(
  int ndim, const double *lower, const double *upper, const int *cells,
  void (*map)(double, const double *, double *, void *), const char *name
)
{
  for (int nquad = 2; nquad <= 4; ++nquad) {
    struct gkyl_rect_grid grid;
    struct gkyl_range local, local_ext;
    struct gkyl_dg_geom *dgg =
      mk_geom(ndim, lower, upper, cells, nquad, 0, map, 0, &grid, &local, &local_ext);
    double res = free_stream_residual(dgg, &grid, &local, nquad - 1);
    TEST_CHECK(res < 1.0e-12);
    TEST_MSG("%s, nquad %d: free-stream residual %.3e", name, nquad, res);
    gkyl_dg_geom_release(dgg);
  }
  // The geometry of the Maxwell solve of a mapped grid: p + 2 nodes per direction, and as many
  // Gauss-Lobatto nodes per direction of the curl form, against test functions of degree p.
  for (int p = 1; p <= 2; ++p) {
    struct gkyl_rect_grid grid;
    struct gkyl_range local, local_ext;
    struct gkyl_dg_geom *dgg =
      mk_geom(ndim, lower, upper, cells, p + 2, p + 2, map, 0, &grid, &local, &local_ext);
    double res = free_stream_residual(dgg, &grid, &local, p);
    TEST_CHECK(res < 1.0e-12);
    TEST_MSG("%s, nquad = ncurl = %d: free-stream residual %.3e", name, p + 2, res);
    gkyl_dg_geom_release(dgg);
  }
}

void
test_dg_geom_free_stream(void)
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

// A geometry with a number of surface nodes of its own (nquad_surf): its volume records are those
// of the geometry with the same nquad, its surface records and surface quadrature those of the
// geometry whose nquad is nquad_surf, with the same Gauss-Lobatto nodes of the curl form, bit for
// bit, and the discrete metric identity holds between its volume and surface nodes.
static void
check_nquad_surf(
  int ndim, const double *lower, const double *upper, const int *cells,
  void (*map)(double, const double *, double *, void *), const char *name
)
{
  int nquad = 2, ncurl = 3;
  for (int nquad_surf = 3; nquad_surf <= 5; nquad_surf += 2) {
    struct gkyl_rect_grid grid;
    struct gkyl_range local, local_ext;
    struct gkyl_dg_geom *dgg_vol =
      mk_geom(ndim, lower, upper, cells, nquad, ncurl, map, 0, &grid, &local, &local_ext);
    struct gkyl_dg_geom *dgg_surf =
      mk_geom(ndim, lower, upper, cells, nquad_surf, ncurl, map, 0, &grid, &local, &local_ext);
    struct gkyl_dg_geom *dgg = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
      .grid = &grid,
      .range = &local_ext,
      .nquad = nquad,
      .nquad_surf = nquad_surf,
      .ncurl = ncurl,
      .mapc2p = map,
    });

    long nvn = dgg->vol_quad_range.volume, nsn = dgg->surf_quad_range.volume;
    TEST_CHECK(nvn == dgg_vol->vol_quad_range.volume && nsn == dgg_surf->surf_quad_range.volume);
    TEST_CHECK(gkyl_range_shape(&dgg->vol_quad_range, 0) == nquad);
    TEST_CHECK(gkyl_range_shape(&dgg->surf_quad_range, 0) == nquad_surf);
    TEST_CHECK(memcmp(dgg->vol_ords, dgg_vol->vol_ords, sizeof(double[nvn * ndim])) == 0);
    TEST_CHECK(memcmp(dgg->vol_weights, dgg_vol->vol_weights, sizeof(double[nvn])) == 0);
    TEST_CHECK(memcmp(dgg->surf_ords, dgg_surf->surf_ords, sizeof(double[nsn * (ndim - 1)])) == 0);
    TEST_CHECK(memcmp(dgg->surf_weights, dgg_surf->surf_weights, sizeof(double[nsn])) == 0);

    long num_diff = 0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      const void *vol = gkyl_dg_geom_get_vol(dgg, iter.idx);
      const void *vol_ref = gkyl_dg_geom_get_vol(dgg_vol, iter.idx);
      num_diff += memcmp(vol, vol_ref, sizeof(struct gkyl_dg_vol_geom[nvn])) != 0;
      for (int d = 0; d < ndim; ++d) {
        const void *surf = gkyl_dg_geom_get_surf(dgg, d, iter.idx);
        const void *surf_ref = gkyl_dg_geom_get_surf(dgg_surf, d, iter.idx);
        num_diff += memcmp(surf, surf_ref, sizeof(struct gkyl_dg_surf_geom[nsn])) != 0;
      }
    }
    TEST_CHECK(num_diff == 0);
    TEST_MSG("%s, nquad_surf %d: %ld blocks of records differ", name, nquad_surf, num_diff);

    double res = free_stream_residual(dgg, &grid, &local, 1);
    TEST_CHECK(res < 1.0e-12);
    TEST_MSG("%s, nquad_surf %d: free-stream residual %.3e", name, nquad_surf, res);

    gkyl_dg_geom_release(dgg);
    gkyl_dg_geom_release(dgg_surf);
    gkyl_dg_geom_release(dgg_vol);
  }
}

void
test_dg_geom_nquad_surf(void)
{
  check_nquad_surf(
    2, (double[]){0.5, 0.0}, (double[]){1.5, 0.5 * M_PI}, (int[]){6, 5}, polar_map, "polar"
  );
  check_nquad_surf(
    2, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, (int[]){7, 6}, wavy2_map, "wavy 2D"
  );
  check_nquad_surf(
    3, (double[]){1.0, 0.6, 0.0}, (double[]){2.0, 1.4, 1.2}, (int[]){3, 4, 3}, sphere_map,
    "spherical shell"
  );
  check_nquad_surf(
    3, (double[]){0.0, 0.0, 0.0}, (double[]){1.0, 1.0, 1.0}, (int[]){4, 3, 4}, wavy3_map, "wavy 3D"
  );
}

// A map followed by a rigid motion of the physical space: a rotation, then a translation.
struct rotated_map {
  void (*map)(double t, const double *xc, double *xp, void *ctx);
  double rot[3][3];
  double shift[3];
};

static void
rotated_map_eval(double t, const double *xc, double *xp, void *ctx)
{
  const struct rotated_map *rm = ctx;
  double x[3] = {0.0, 0.0, 0.0};
  rm->map(t, xc, x, 0);
  for (int i = 0; i < 3; ++i) {
    xp[i] = rm->rot[i][0] * x[0] + rm->rot[i][1] * x[1] + rm->rot[i][2] * x[2] + rm->shift[i];
  }
}

// Largest difference between b and the rotation of a.
static double
rot_err(const double rot[3][3], struct gkyl_vec3 a, struct gkyl_vec3 b)
{
  double err = 0.0;
  for (int i = 0; i < 3; ++i) {
    double r = rot[i][0] * a.x[0] + rot[i][1] * a.x[1] + rot[i][2] * a.x[2];
    err = fmax(err, fabs(b.x[i] - r));
  }
  return err;
}

// The geometry of a map moved rigidly is the moved geometry of the map, to round-off: tangents,
// duals and the vectors of the face frames are rotated, positions rotated and translated, the
// Jacobian and the area elements are the same. In 3D this needs the invariant curl form and
// Gauss-Lobatto nodes of the curl form that differentiate the cubic of the map exactly at the
// nodes of the geometry: 4 per direction, or 3 with 2 Gauss-Legendre nodes per direction.
static void
check_rotation(
  int ndim, const double *lower, const double *upper, const int *cells, int nquad, int ncurl,
  void (*map)(double, const double *, double *, void *), const double rot[3][3],
  const double *shift, const char *name
)
{
  struct rotated_map rm = {.map = map};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      rm.rot[i][j] = rot[i][j];
    }
    rm.shift[i] = i < ndim ? shift[i] : 0.0;
  }
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_dg_geom *dgg =
    mk_geom(ndim, lower, upper, cells, nquad, ncurl, map, 0, &grid, &local, &local_ext);
  struct gkyl_dg_geom *dgg_rot = mk_geom(
    ndim, lower, upper, cells, nquad, ncurl, rotated_map_eval, &rm, &grid, &local, &local_ext
  );

  double err = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    const struct gkyl_dg_vol_geom *vg_rot = gkyl_dg_geom_get_vol(dgg_rot, iter.idx);
    for (long q = 0; q < dgg->vol_quad_range.volume; ++q) {
      struct gkyl_vec3 x_rot = gkyl_vec3_new(
        vg_rot[q].x.x[0] - rm.shift[0], vg_rot[q].x.x[1] - rm.shift[1],
        vg_rot[q].x.x[2] - rm.shift[2]
      );
      err = fmax(err, rot_err(rot, vg[q].x, x_rot));
      err = fmax(err, fabs(vg_rot[q].Jc - vg[q].Jc));
      for (int k = 0; k < ndim; ++k) {
        err = fmax(err, rot_err(rot, vg[q].tang[k], vg_rot[q].tang[k]));
        err = fmax(err, rot_err(rot, vg[q].dual[k], vg_rot[q].dual[k]));
      }
    }
    for (int d = 0; d < ndim; ++d) {
      const struct gkyl_dg_surf_geom *sg = gkyl_dg_geom_get_surf(dgg, d, iter.idx);
      const struct gkyl_dg_surf_geom *sg_rot = gkyl_dg_geom_get_surf(dgg_rot, d, iter.idx);
      for (long q = 0; q < dgg->surf_quad_range.volume; ++q) {
        struct gkyl_vec3 x_rot = gkyl_vec3_new(
          sg_rot[q].x.x[0] - rm.shift[0], sg_rot[q].x.x[1] - rm.shift[1],
          sg_rot[q].x.x[2] - rm.shift[2]
        );
        err = fmax(err, rot_err(rot, sg[q].x, x_rot));
        err = fmax(err, fabs(sg_rot[q].area_elem - sg[q].area_elem));
        err = fmax(err, rot_err(rot, sg[q].norm, sg_rot[q].norm));
        err = fmax(err, rot_err(rot, sg[q].tau1, sg_rot[q].tau1));
        err = fmax(err, rot_err(rot, sg[q].tau2, sg_rot[q].tau2));
      }
    }
  }
  TEST_CHECK(err < 1.0e-12);
  TEST_MSG("%s, nquad %d, ncurl %d: largest error %.3e", name, nquad, ncurl, err);
  gkyl_dg_geom_release(dgg);
  gkyl_dg_geom_release(dgg_rot);
}

void
test_dg_geom_rotation(void)
{
  // A rotation in the plane (2D), and one about an axis that is not a coordinate axis (3D).
  double ang = 0.7,
         rot2[3][3] = {{cos(ang), -sin(ang), 0.0}, {sin(ang), cos(ang), 0.0}, {0.0, 0.0, 1.0}};
  double ax[3] = {0.3, -0.5, 0.8}, ax_len = sqrt(0.09 + 0.25 + 0.64), rot3[3][3];
  for (int i = 0; i < 3; ++i) {
    ax[i] /= ax_len;
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      int k = 3 - i - j;
      double cross = i == j ? 0.0 : ((j - i + 3) % 3 == 1 ? -ax[k] : ax[k]);
      rot3[i][j] =
        cos(ang) * (i == j ? 1.0 : 0.0) + sin(ang) * cross + (1.0 - cos(ang)) * ax[i] * ax[j];
    }
  }
  // The node counts of the fluid solve (2, with 3 Gauss-Lobatto nodes of the curl form in 3D) and
  // of the Maxwell solve at p = 1 and 2 (p + 2, with 4 Gauss-Lobatto nodes of the curl form).
  int nquad[3] = {2, 3, 4}, ncurl[3] = {3, 4, 4};
  double shift[3] = {0.7, -1.3, 0.4};
  for (int c = 0; c < 3; ++c) {
    check_rotation(
      2, (double[]){0.5, 0.0}, (double[]){1.5, 0.5 * M_PI}, (int[]){6, 5}, nquad[c], ncurl[c],
      polar_map, rot2, shift, "polar"
    );
    check_rotation(
      2, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, (int[]){7, 6}, nquad[c], ncurl[c], wavy2_map,
      rot2, shift, "wavy 2D"
    );
    check_rotation(
      3, (double[]){1.0, 0.6, 0.0}, (double[]){2.0, 1.4, 1.2}, (int[]){3, 4, 3}, nquad[c], ncurl[c],
      sphere_map, rot3, shift, "spherical shell"
    );
    check_rotation(
      3, (double[]){0.0, 0.0, 0.0}, (double[]){1.0, 1.0, 1.0}, (int[]){4, 3, 4}, nquad[c], ncurl[c],
      wavy3_map, rot3, shift, "wavy 3D"
    );
  }
}

// Convergence against the exact geometry at the quadrature nodes, from 4 to 8 cells per
// direction: polar map (2D) and spherical shell sector (3D), nquad 3.
static void
check_convergence(
  int ndim, const double *lower, const double *upper, int nquad,
  void (*map)(double, const double *, double *, void *),
  void (*tangf)(const double *, double[3][3]), const double order_min[5], const char *name
)
{
  double err[2][5];
  int ncell = 4;
  for (int r = 0; r < 2; ++r) {
    int cells[3] = {ncell, ncell, ncell};
    struct gkyl_rect_grid grid;
    struct gkyl_range local, local_ext;
    struct gkyl_dg_geom *dgg =
      mk_geom(ndim, lower, upper, cells, nquad, 0, map, 0, &grid, &local, &local_ext);
    geom_errors(dgg, &grid, &local, map, tangf, err[r]);
    gkyl_dg_geom_release(dgg);
    ncell *= 2;
  }
  const char *qname[5] = {"tangents", "J", "duals", "normals", "positions"};
  for (int k = 0; k < 5; ++k) {
    double order = log2(err[0][k] / err[1][k]);
    TEST_CHECK(order > order_min[k]);
    TEST_MSG(
      "%s, nquad %d, %s: errors %.3e, %.3e, order %.2f", name, nquad, qname[k], err[0][k],
      err[1][k], order
    );
  }
}

void
test_dg_geom_convergence(void)
{
  check_convergence(
    2, (double[]){0.5, 0.0}, (double[]){1.5, 0.5 * M_PI}, 3, polar_map, polar_tang,
    (double[]){2.8, 3.8, 2.8, 2.8, 3.8}, "polar"
  );
  check_convergence(
    3, (double[]){1.0, 0.6, 0.0}, (double[]){2.0, 1.4, 1.2}, 3, sphere_map, sphere_tang,
    (double[]){2.8, 3.8, 2.8, 2.8, 3.8}, "spherical shell"
  );
}

// A uniform field (2 components).
static void
uniform_field(double t, const double *xp, double *fout, void *ctx)
{
  fout[0] = 0.7;
  fout[1] = -1.3;
}

static void
unit_field(double t, const double *xp, double *fout, void *ctx)
{
  fout[0] = 1.0;
}

// The projections with the Jacobian of the geometry, on a basis of nquad - 1 = p: a uniform field
// projected with the Jacobian and divided by it is uniform to round-off; with the tensor basis,
// rescaling undoes the division of random fields to round-off; a component that the function does
// not set projects to zero; the projection of 1 sums to the area of the mapped domain (polar map,
// exact area pi/2).
static void
check_proj_jac(
  int ndim, const double *lower, const double *upper, const int *cells, int poly_order, bool tensor,
  void (*map)(double, const double *, double *, void *), double area, const char *name
)
{
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_dg_geom *dgg =
    mk_geom(ndim, lower, upper, cells, poly_order + 1, 0, map, 0, &grid, &local, &local_ext);
  struct gkyl_basis basis;
  if (tensor) {
    gkyl_cart_modal_tensor(&basis, ndim, poly_order);
  } else {
    gkyl_cart_modal_serendip(&basis, ndim, poly_order);
  }
  int nb = basis.num_basis;
  double c0 = pow(2.0, 0.5 * ndim); // coefficient of the first basis function for the value 1

  struct gkyl_array *jq = gkyl_array_new(GKYL_DOUBLE, 2 * nb, local_ext.volume);
  struct gkyl_array *q = gkyl_array_new(GKYL_DOUBLE, 2 * nb, local_ext.volume);
  gkyl_dg_geom_proj_jac(dgg, &basis, &local, 0.0, uniform_field, 0, 2, jq);
  gkyl_dg_geom_divide_jac(dgg, &basis, &local, 2, jq, q);
  double err = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    const double *q_c = gkyl_array_cfetch(q, gkyl_range_idx(&local, iter.idx));
    const double val[2] = {0.7, -1.3};
    for (int c = 0; c < 2; ++c) {
      for (int k = 0; k < nb; ++k) {
        err = fmax(err, fabs(q_c[c * nb + k] - (k == 0 ? val[c] * c0 : 0.0)));
      }
    }
  }
  TEST_CHECK(err < 1.0e-13);
  TEST_MSG("%s, p %d: uniform field, largest error %.3e", name, poly_order, err);

  if (tensor) {
    srand(5);
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      double *jq_c = gkyl_array_fetch(jq, gkyl_range_idx(&local, iter.idx));
      for (int k = 0; k < 2 * nb; ++k) {
        jq_c[k] = 2.0 * rand() / (double)RAND_MAX - 1.0;
      }
    }
    struct gkyl_array *jq2 = gkyl_array_new(GKYL_DOUBLE, 2 * nb, local_ext.volume);
    gkyl_dg_geom_divide_jac(dgg, &basis, &local, 2, jq, q);
    gkyl_dg_geom_rescale_jac(dgg, &basis, &local, 2, q, jq2);
    double err_inv = 0.0;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local, iter.idx);
      const double *a = gkyl_array_cfetch(jq, loc), *b = gkyl_array_cfetch(jq2, loc);
      for (int k = 0; k < 2 * nb; ++k) {
        err_inv = fmax(err_inv, fabs(a[k] - b[k]));
      }
    }
    TEST_CHECK(err_inv < 1.0e-13);
    TEST_MSG("%s, p %d: rescaled division, largest error %.3e", name, poly_order, err_inv);
    gkyl_array_release(jq2);
  }

  // A function that sets the first of two components only: the second projects to zero.
  gkyl_dg_geom_proj_jac(dgg, &basis, &local, 0.0, unit_field, 0, 2, jq);
  double unset = 0.0;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    const double *jq_c = gkyl_array_cfetch(jq, gkyl_range_idx(&local, iter.idx));
    for (int k = 0; k < nb; ++k) {
      unset = fmax(unset, fabs(jq_c[nb + k]));
    }
  }
  TEST_CHECK(unset == 0.0);
  TEST_MSG("%s, p %d: component not set, largest coefficient %.3e", name, poly_order, unset);

  if (area > 0.0) {
    struct gkyl_array *jac = gkyl_array_new(GKYL_DOUBLE, nb, local_ext.volume);
    gkyl_dg_geom_proj_jac(dgg, &basis, &local, 0.0, unit_field, 0, 1, jac);
    double sum = 0.0, half_vol = 1.0;
    for (int d = 0; d < ndim; ++d) {
      half_vol *= 0.5 * grid.dx[d];
    }
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      const double *jac_c = gkyl_array_cfetch(jac, gkyl_range_idx(&local, iter.idx));
      sum += half_vol * jac_c[0] * c0;
    }
    double rel = fabs(sum - area) / area;
    TEST_CHECK(rel < 1.0e-5);
    TEST_MSG(
      "%s, p %d: area %.15e, exact %.15e, relative error %.3e", name, poly_order, sum, area, rel
    );
    gkyl_array_release(jac);
  }

  // The node values of Pi(J) are the values of the projection of 1 at the Gauss-Legendre nodes of
  // the volume (nquad of the geometry) and of one node fewer and one more per direction; at the
  // volume nodes, with the tensor basis (as many nodes per direction as basis functions), those of
  // the Jacobian.
  struct gkyl_array *jac1 = gkyl_array_new(GKYL_DOUBLE, nb, local_ext.volume);
  gkyl_dg_geom_proj_jac(dgg, &basis, &local, 0.0, unit_field, 0, 1, jac1);
  int nquad = gkyl_range_shape(&dgg->vol_quad_range, 0);
  for (int nq = nquad - 1; nq <= nquad + 1; ++nq) {
    long num_nodes = (long)pow(nq, ndim);
    struct gkyl_array *pj = gkyl_array_new(GKYL_DOUBLE, num_nodes, local_ext.volume);
    gkyl_dg_geom_proj_jac_nodal(dgg, &basis, &local, nq, pj);
    double ords[ndim * num_nodes], weights[num_nodes];
    gkyl_ndim_ordinates_weights(ndim, ords, weights, nq);
    double phi[nb];
    double err_val = 0.0, err_jc = 0.0;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local, iter.idx);
      const double *pj_c = gkyl_array_cfetch(pj, loc), *jac1_c = gkyl_array_cfetch(jac1, loc);
      const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
      for (long n = 0; n < num_nodes; ++n) {
        basis.eval(&ords[ndim * n], phi);
        double val = 0.0;
        for (int k = 0; k < nb; ++k) {
          val += jac1_c[k] * phi[k];
        }
        err_val = fmax(err_val, fabs(pj_c[n] - val) / fabs(val));
        if (nq == nquad) {
          err_jc = fmax(err_jc, fabs(pj_c[n] - vg[n].Jc) / fabs(vg[n].Jc));
        }
      }
    }
    TEST_CHECK(err_val < 1.0e-14);
    TEST_MSG(
      "%s, p %d, %d nodes per direction: node values of Pi(J), largest relative error %.3e", name,
      poly_order, nq, err_val
    );
    if (tensor && nq == nquad) {
      TEST_CHECK(err_jc < 1.0e-13);
      TEST_MSG(
        "%s, p %d: node values against J, largest relative error %.3e", name, poly_order, err_jc
      );
    }
    gkyl_array_release(pj);
  }
  gkyl_array_release(jac1);

  gkyl_array_release(q);
  gkyl_array_release(jq);
  gkyl_dg_geom_release(dgg);
}

void
test_dg_geom_proj_jac(void)
{
  for (int p = 1; p <= 3; ++p) {
    for (int tensor = 0; tensor < 2; ++tensor) {
      check_proj_jac(
        2, (double[]){0.5, 0.0}, (double[]){1.5, 0.5 * M_PI}, (int[]){12, 10}, p, tensor, polar_map,
        0.5 * M_PI, "polar"
      );
      check_proj_jac(
        2, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, (int[]){7, 6}, p, tensor, wavy2_map, 0.0,
        "wavy 2D"
      );
    }
  }
  for (int p = 1; p <= 2; ++p) {
    for (int tensor = 0; tensor < 2; ++tensor) {
      check_proj_jac(
        3, (double[]){0.0, 0.0, 0.0}, (double[]){1.0, 1.0, 1.0}, (int[]){4, 3, 4}, p, tensor,
        wavy3_map, 1.0, "wavy 3D"
      );
    }
  }
}

// The cubic of the map in one cell (gkyl_dg_geom_map_cell_set, _eval): at the volume nodes of
// every cell of the extended range the position and the tangents are those the geometry object
// stores (the same cubic, bit for bit), and at a point of a face the tangents of the two cells
// agree (the cubic is C^1).
void
test_dg_geom_map_cell(void)
{
  double lower[] = {0.5, 0.0}, upper[] = {1.5, 0.5 * M_PI};
  int cells[] = {6, 5}, nquad = 2;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_dg_geom *dgg =
    mk_geom(2, lower, upper, cells, nquad, 0, polar_map, 0, &grid, &local, &local_ext);

  bool is_same = true;
  double jump = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    struct gkyl_dg_geom_map_cell cell = {0};
    gkyl_dg_geom_map_cell_set(&cell, &grid, polar_map, 0, iter.idx);
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    for (long q = 0; q < dgg->vol_quad_range.volume; ++q) {
      struct gkyl_vec3 x, tang[3];
      gkyl_dg_geom_map_cell_eval(&cell, &grid, &dgg->vol_ords[2 * q], &x, tang);
      for (int c = 0; c < 3; ++c) {
        is_same = is_same && x.x[c] == vg[q].x.x[c];
        for (int k = 0; k < 3; ++k) {
          is_same = is_same && tang[k].x[c] == vg[q].tang[k].x[c];
        }
      }
    }
    // The upper face of this cell along each direction and the lower face of the next cell.
    for (int d = 0; d < 2; ++d) {
      if (iter.idx[d] < local_ext.upper[d]) {
        int idx_up[2] = {iter.idx[0], iter.idx[1]};
        idx_up[d] += 1;
        struct gkyl_dg_geom_map_cell cell_up = {0};
        gkyl_dg_geom_map_cell_set(&cell_up, &grid, polar_map, 0, idx_up);
        double eta_lo[2] = {0.3, 0.3}, eta_up[2] = {0.3, 0.3};
        eta_lo[d] = 1.0;
        eta_up[d] = -1.0;
        struct gkyl_vec3 x_lo, x_up, tang_lo[3], tang_up[3];
        gkyl_dg_geom_map_cell_eval(&cell, &grid, eta_lo, &x_lo, tang_lo);
        gkyl_dg_geom_map_cell_eval(&cell_up, &grid, eta_up, &x_up, tang_up);
        for (int c = 0; c < 2; ++c) {
          jump = fmax(jump, fabs(x_lo.x[c] - x_up.x[c]));
          for (int k = 0; k < 2; ++k) {
            jump = fmax(jump, fabs(tang_lo[k].x[c] - tang_up[k].x[c]));
          }
        }
      }
    }
  }
  TEST_CHECK(is_same);
  TEST_CHECK(jump < 1.0e-13);
  TEST_MSG("jump of the position and the tangents of the cubic across faces: %g", jump);
  gkyl_dg_geom_release(dgg);
}

TEST_LIST = {
  {"dg_geom_identity", test_dg_geom_identity},
  {"dg_geom_affine", test_dg_geom_affine},
  {"dg_geom_ordinates", test_dg_geom_ordinates},
  {"dg_geom_free_stream", test_dg_geom_free_stream},
  {"dg_geom_nquad_surf", test_dg_geom_nquad_surf},
  {"dg_geom_rotation", test_dg_geom_rotation},
  {"dg_geom_convergence", test_dg_geom_convergence},
  {"dg_geom_proj_jac", test_dg_geom_proj_jac},
  {"dg_geom_map_cell", test_dg_geom_map_cell},
  {NULL, NULL}
};

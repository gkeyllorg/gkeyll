#include <assert.h>
#include <math.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_gr_spacetime_eval.h>
#include <gkyl_math.h>
#include <gkyl_util.h>

static void
dg_metric_records_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_metric_records *rec = container_of(ref, struct gkyl_dg_metric_records, ref_count);
  struct gkyl_array *arrs[] = {rec->face,      rec->vol,    rec->face_map,  rec->vol_map,
                               rec->node_geom, rec->center, rec->chart_src, rec->press_fac};
  for (int i = 0; i < (int)(sizeof(arrs) / sizeof(arrs[0])); ++i) {
    if (arrs[i]) {
      gkyl_array_release(arrs[i]);
    }
  }
  gkyl_free(rec);
}

// Components xx, xy, xz, yy, yz, zz of a symmetric tensor.
static const int dg_metric_records_comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};

// Metric of the Minkowski spacetime in the Cartesian chart.
static const struct gkyl_gr_metric_point dg_metric_records_flat = {
  .lapse = 1.0,
  .metric = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
};

// Quadrature nodes of a cell (the volume nodes, num_quad per direction, and the surface nodes of a
// face in the coordinates along it, num_surf_quad per direction), and at them the basis functions: at the volume nodes with their derivatives along
// each direction, and at the surface nodes of the lower (side 0) and upper (side 1) faces of each
// direction.
struct dg_metric_records_quad {
  int cdim, num_basis;
  int num_surf_nodes, num_vol_nodes;
  double *vol_ords, *vol_weights; // Volume node n at vol_ords[cdim n].
  double *surf_ords, *surf_weights; // Surface node s at surf_ords[(cdim - 1) s].
  double *phi_vol; // Function k at volume node n: [n num_basis + k].
  double *dphi_vol; // Its derivative along a: [(a num_vol_nodes + n) num_basis + k].
  double *phi_surf; // Function k at node s of side of direction d:
  // [((2 d + side) num_surf_nodes + s) num_basis + k].
};

// Reference coordinates of surface node s of a face normal to direction d (side 0: the lower face,
// 1: the upper face).
static void
dg_metric_records_surf_eta(
  const struct dg_metric_records_quad *quad, int d, int side, int s, double *eta
)
{
  for (int k = 0, count = 0; k < quad->cdim; ++k) {
    eta[k] = k == d ? 2.0 * side - 1.0 : quad->surf_ords[(quad->cdim - 1) * s + count];
    count += k == d ? 0 : 1;
  }
}

static struct dg_metric_records_quad
dg_metric_records_quad_new(const struct gkyl_basis *basis, int num_quad, int num_surf_quad)
{
  int cdim = basis->ndim, nb = basis->num_basis;
  int nsn = (int)pow(num_surf_quad, cdim - 1), nvn = (int)pow(num_quad, cdim);
  struct dg_metric_records_quad quad = {
    .cdim = cdim,
    .num_basis = nb,
    .num_surf_nodes = nsn,
    .num_vol_nodes = nvn,
    .vol_ords = gkyl_malloc(sizeof(double[nvn * cdim])),
    .vol_weights = gkyl_malloc(sizeof(double[nvn])),
    .surf_ords = gkyl_malloc(sizeof(double[nsn * cdim])),
    .surf_weights = gkyl_malloc(sizeof(double[nsn])),
    .phi_vol = gkyl_malloc(sizeof(double[nvn * nb])),
    .dphi_vol = gkyl_malloc(sizeof(double[cdim * nvn * nb])),
    .phi_surf = gkyl_malloc(sizeof(double[cdim * 2 * nsn * nb])),
  };
  gkyl_ndim_ordinates_weights(cdim, quad.vol_ords, quad.vol_weights, num_quad);
  gkyl_ndim_ordinates_weights(cdim - 1, quad.surf_ords, quad.surf_weights, num_surf_quad);

  double *unit = gkyl_malloc(sizeof(double[nb]));
  for (int n = 0; n < nvn; ++n) {
    const double *eta = &quad.vol_ords[cdim * n];
    basis->eval(eta, &quad.phi_vol[n * nb]);
    for (int k = 0; k < nb; ++k) {
      for (int m = 0; m < nb; ++m) {
        unit[m] = m == k ? 1.0 : 0.0;
      }
      for (int a = 0; a < cdim; ++a) {
        quad.dphi_vol[(a * nvn + n) * nb + k] = basis->eval_grad_expand(a, eta, unit);
      }
    }
  }
  gkyl_free(unit);
  for (int d = 0; d < cdim; ++d) {
    for (int side = 0; side < 2; ++side) {
      for (int s = 0; s < nsn; ++s) {
        double eta[GKYL_MAX_CDIM];
        dg_metric_records_surf_eta(&quad, d, side, s, eta);
        basis->eval(eta, &quad.phi_surf[((d * 2 + side) * nsn + s) * nb]);
      }
    }
  }
  return quad;
}

static void
dg_metric_records_quad_release(struct dg_metric_records_quad *quad)
{
  gkyl_free(quad->vol_ords);
  gkyl_free(quad->vol_weights);
  gkyl_free(quad->surf_ords);
  gkyl_free(quad->surf_weights);
  gkyl_free(quad->phi_vol);
  gkyl_free(quad->dphi_vol);
  gkyl_free(quad->phi_surf);
}

// Jacobian of the position map in each direction in a cell, where it is constant (1 beyond cdim
// and for the identity), and their product.
static double
dg_metric_records_pos_jac(
  const struct gkyl_dg_metric_records_inp *inp, const int *idx, double jac[3]
)
{
  int cdim = inp->conf_basis->ndim;
  for (int d = 0; d < 3; ++d) {
    jac[d] = 1.0;
  }
  if (inp->jacob_pos) {
    const double *jacob = gkyl_array_cfetch(inp->jacob_pos, gkyl_range_idx(inp->range, idx));
    int num = inp->jacob_pos->ncomp / cdim;
    for (int d = 0; d < cdim; ++d) {
      jac[d] = jacob[d * num];
    }
  }
  return jac[0] * jac[1] * jac[2];
}

// Physical position of the point of a cell with center xc at the reference coordinates eta (the
// components beyond cdim 0).
static struct gkyl_vec3
dg_metric_records_position(
  const struct gkyl_dg_metric_records_inp *inp, const double *xc, const double *eta
)
{
  int cdim = inp->conf_basis->ndim;
  double xcomp[GKYL_MAX_DIM] = {0.0}, xphys[GKYL_MAX_DIM] = {0.0};
  for (int d = 0; d < cdim; ++d) {
    xcomp[d] = 0.5 * inp->grid->dx[d] * eta[d] + xc[d];
  }
  if (inp->c2p_func) {
    inp->c2p_func(xcomp, xphys, inp->c2p_func_ctx);
  } else {
    gkyl_copy_double_arr(cdim, xcomp, xphys);
  }
  return gkyl_vec3_new(xphys[0], cdim > 1 ? xphys[1] : 0.0, cdim > 2 ? xphys[2] : 0.0);
}

// Geometry of the position map at the nodes of a cell: the structs of gkyl_dg_geom at the volume
// nodes (vol), and at the surface nodes of the lower faces, direction by direction (surf).
static void
dg_metric_records_pos_map_cell(
  const struct gkyl_dg_metric_records_inp *inp, const struct dg_metric_records_quad *quad,
  const int *idx, struct gkyl_dg_vol_geom *vol, struct gkyl_dg_surf_geom *surf
)
{
  int cdim = quad->cdim, nsn = quad->num_surf_nodes;
  double xc[GKYL_MAX_CDIM], jac[3];
  gkyl_rect_grid_cell_center(inp->grid, idx, xc);

  struct gkyl_dg_vol_geom cell = {.Jc = dg_metric_records_pos_jac(inp, idx, jac)};
  for (int a = 0; a < 3; ++a) {
    cell.tang[a] = gkyl_vec3_zeros();
    cell.tang[a].x[a] = jac[a];
  }
  struct gkyl_vec3 jac_dual[3];
  for (int a = 0; a < 3; ++a) {
    jac_dual[a] = gkyl_vec3_cross(cell.tang[(a + 1) % 3], cell.tang[(a + 2) % 3]);
    cell.dual[a] = gkyl_vec3_scale(1.0 / cell.Jc, jac_dual[a]);
  }
  for (int n = 0; n < quad->num_vol_nodes; ++n) {
    vol[n] = cell;
    vol[n].x = dg_metric_records_position(inp, xc, &quad->vol_ords[cdim * n]);
  }
  for (int d = 0; d < cdim; ++d) {
    for (int s = 0; s < nsn; ++s) {
      double eta[GKYL_MAX_CDIM];
      dg_metric_records_surf_eta(quad, d, 0, s, eta);
      gkyl_dg_geom_surf_frame(cdim, d, jac_dual[d], cell.tang, &surf[d * nsn + s]);
      surf[d * nsn + s].x = dg_metric_records_position(inp, xc, eta);
    }
  }
}

// The same for the map of a gkyl_dg_geom.
static void
dg_metric_records_dg_geom_cell(
  const struct gkyl_dg_geom *dgg, const struct dg_metric_records_quad *quad, const int *idx,
  struct gkyl_dg_vol_geom *vol, struct gkyl_dg_surf_geom *surf
)
{
  int nsn = quad->num_surf_nodes;
  memcpy(vol, gkyl_dg_geom_get_vol(dgg, idx), sizeof(struct gkyl_dg_vol_geom[quad->num_vol_nodes]));
  for (int d = 0; d < quad->cdim; ++d) {
    memcpy(
      &surf[d * nsn], gkyl_dg_geom_get_surf(dgg, d, idx), sizeof(struct gkyl_dg_surf_geom[nsn])
    );
  }
}

// Metric at the physical position x.
static struct gkyl_gr_metric_point
dg_metric_records_metric_at(const struct gkyl_dg_metric_records_inp *inp, struct gkyl_vec3 x)
{
  struct gkyl_gr_metric_point mp = dg_metric_records_flat;
  if (inp->metric_func) {
    double vals[GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM];
    inp->metric_func(0.0, x.x, vals, inp->metric_ctx);
    memcpy(&mp, vals, sizeof(mp));
  }
  if (!gkyl_gr_metric_point_is_regular(&mp)) {
    gkyl_exit("gkyl_dg_metric_records: the grid, with its ghost layer, reaches a point where the "
              "lapse of the spacetime is not positive. Boyer-Lindquist and quasi-isotropic "
              "coordinates end on the horizon: keep the ghost layer outside of it.");
  }
  return mp;
}

// sqrt(det gamma_ij) of a metric point.
static double
dg_metric_records_sqrt_det(const struct gkyl_gr_metric_point *mp)
{
  double inv[3][3];
  return sqrt(gkyl_gr_metric_point_inv(mp, inv));
}

// Lapse, shift, spatial metric, inverse metric and sqrt(det gamma_ij) of a metric point.
static struct gkyl_gr_node_metric
dg_metric_records_node_metric(const struct gkyl_gr_metric_point *mp)
{
  struct gkyl_gr_node_metric metric = {.lapse = mp->lapse};
  double inv[3][3];
  metric.sqrt_det = sqrt(gkyl_gr_metric_point_inv(mp, inv));
  for (int i = 0; i < 3; ++i) {
    metric.shift[i] = mp->shift[i];
  }
  for (int c = 0; c < 6; ++c) {
    int i = dg_metric_records_comp[c][0], j = dg_metric_records_comp[c][1];
    metric.metric[c] = mp->metric[i][j];
    metric.metric_inv[c] = inv[i][j];
  }
  return metric;
}

static double
dg_metric_records_dot(int n, const double *a, const double *b)
{
  double sum = 0.0;
  for (int k = 0; k < n; ++k) {
    sum += a[k] * b[k];
  }
  return sum;
}

// Whether J in the terms of the map is the Jacobian of the map times sqrt(det gamma_ij): the state
// of the fluid carries it.
static bool
dg_metric_records_carries_sqrt_det(const struct gkyl_dg_metric_records_inp *inp)
{
  return inp->map_with_sqrt_det || inp->with_fluid_terms;
}

// Records of the volume nodes of the cell at loc from the geometry of the map there (vol), and the
// expansion of J in the cell (jac_c): its value at the first node (the last entry) and the
// projection of the difference from it, so that a constant J has exactly its value everywhere.
static void
dg_metric_records_vol_nodes(
  const struct gkyl_dg_metric_records_inp *inp, const struct dg_metric_records_quad *quad,
  const struct gkyl_dg_vol_geom *vol, long loc, struct gkyl_dg_metric_records *rec, double *jac_c
)
{
  int cdim = quad->cdim, nvn = quad->num_vol_nodes, nb = quad->num_basis;
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
  struct gkyl_gr_node_metric *metric = gkyl_array_fetch(rec->vol, rec->stride * loc);
  struct gkyl_dg_map_vol *vmap = gkyl_array_fetch(rec->vol_map, rec->map_stride * loc);
  struct gkyl_gr_node_geom *node =
    rec->node_geom ? gkyl_array_fetch(rec->node_geom, rec->stride * loc) : 0;
  struct gkyl_dg_chart_source *src =
    rec->chart_src ? gkyl_array_fetch(rec->chart_src, rec->stride * loc) : 0;

  for (int k = 0; k < nb; ++k) {
    jac_c[k] = 0.0;
  }
  for (int n = 0; n < nvn; ++n) {
    struct gkyl_gr_metric_point mp = dg_metric_records_metric_at(inp, vol[n].x);
    metric[n] = dg_metric_records_node_metric(&mp);
    double jac_n = vol[n].Jc * (dg_metric_records_carries_sqrt_det(inp) ? metric[n].sqrt_det : 1.0);
    for (int a = 0; a < 3; ++a) {
      for (int i = 0; i < 3; ++i) {
        vmap[n].jac_dual[a][i] = jac_n * vol[n].dual[a].x[i];
      }
    }
    if (n == 0) {
      jac_c[nb] = jac_n;
    }
    for (int k = 0; k < nb; ++k) {
      jac_c[k] += quad->vol_weights[n] * (jac_n - jac_c[nb]) * quad->phi_vol[n * nb + k];
    }
    if (src) {
      for (int i = 0; i < 3; ++i) {
        for (int c = 0; c < 6; ++c) {
          src[n].dmetric[i][c] =
            mp.dmetric[i][dg_metric_records_comp[c][0]][dg_metric_records_comp[c][1]];
        }
      }
    }
    if (node) {
      node[n].metric = mp;
      gkyl_gr_metric_point_slab(cdim, &node[n].metric);
      gkyl_gr_metric_point_face_frame(&node[n].metric, ex, ey, ez, &node[n].frame);
    }
  }
  for (int n = 0; n < nvn; ++n) {
    vmap[n].rjac = 1.0 / (jac_c[nb] + dg_metric_records_dot(nb, jac_c, &quad->phi_vol[n * nb]));
  }
}

// Records of the surface nodes of the lower faces of the cell at loc from the geometry of the map
// there (surf), and, where face_press is given, the flux alpha J e^d_i of a unit pressure at rest
// through each node, with J the Jacobian of the map times sqrt(det gamma_ij) (cdim blocks of
// num_surf_nodes triples). On an axis of the chart sqrt(det gamma_ij) vanishes and the inverse
// metric is not finite: the face has lenr 0 and no state is formed there.
static void
dg_metric_records_surf_nodes(
  const struct gkyl_dg_metric_records_inp *inp, const struct dg_metric_records_quad *quad,
  const struct gkyl_dg_surf_geom *surf, long loc, struct gkyl_dg_metric_records *rec,
  double *face_press
)
{
  bool carries_sqrt_det = dg_metric_records_carries_sqrt_det(inp);
  struct gkyl_gr_face_frame *frame = gkyl_array_fetch(rec->face, rec->stride * loc);
  struct gkyl_dg_map_face *fmap = gkyl_array_fetch(rec->face_map, rec->map_stride * loc);
  for (int f = 0; f < quad->cdim * quad->num_surf_nodes; ++f) {
    struct gkyl_gr_metric_point mp = dg_metric_records_metric_at(inp, surf[f].x);
    double sqrt_det = dg_metric_records_sqrt_det(&mp);
    gkyl_gr_metric_point_face_frame(&mp, surf[f].norm.x, surf[f].tau1.x, surf[f].tau2.x, &frame[f]);
    fmap[f].area = surf[f].area_elem;
    double fac = surf[f].area_elem * (carries_sqrt_det ? sqrt_det : 1.0);
    frame[f].lenr = carries_sqrt_det && !(sqrt_det > 0.0) ? 0.0 : fac * frame[f].lenr;
    for (int i = 0; i < 3; ++i) {
      frame[f].shift[i] *= fac;
    }
    if (face_press) {
      for (int i = 0; i < 3; ++i) {
        face_press[3 * f + i] = mp.lapse * surf[f].area_elem * sqrt_det * surf[f].norm.x[i];
      }
    }
  }
}

// Frames of the center of a cell from the geometry of the map at its volume nodes (vol): for each
// direction that of the metric at the mean position of the nodes and the triple of the mean J e^d
// and tangent vectors of the map, and last that of the metric there and the coordinate directions.
static void
dg_metric_records_center(
  const struct gkyl_dg_metric_records_inp *inp, const struct dg_metric_records_quad *quad,
  const struct gkyl_dg_vol_geom *vol, struct gkyl_gr_face_frame *frame
)
{
  double vol_ref = 0.0;
  for (int n = 0; n < quad->num_vol_nodes; ++n) {
    vol_ref += quad->vol_weights[n];
  }
  struct gkyl_vec3 x = gkyl_vec3_zeros(), jac_dual[3], tang[3];
  for (int a = 0; a < 3; ++a) {
    jac_dual[a] = tang[a] = gkyl_vec3_zeros();
  }
  for (int n = 0; n < quad->num_vol_nodes; ++n) {
    double wgt = quad->vol_weights[n] / vol_ref;
    x = gkyl_vec3_add(x, gkyl_vec3_scale(wgt, vol[n].x));
    for (int a = 0; a < 3; ++a) {
      jac_dual[a] = gkyl_vec3_add(jac_dual[a], gkyl_vec3_scale(wgt * vol[n].Jc, vol[n].dual[a]));
      tang[a] = gkyl_vec3_add(tang[a], gkyl_vec3_scale(wgt, vol[n].tang[a]));
    }
  }
  struct gkyl_gr_metric_point mp = dg_metric_records_metric_at(inp, x);
  for (int d = 0; d < quad->cdim; ++d) {
    struct gkyl_dg_surf_geom sg;
    gkyl_dg_geom_surf_frame(quad->cdim, d, jac_dual[d], tang, &sg);
    gkyl_gr_metric_point_face_frame(&mp, sg.norm.x, sg.tau1.x, sg.tau2.x, &frame[d]);
  }
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
  gkyl_gr_metric_point_face_frame(&mp, ex, ey, ez, &frame[quad->cdim]);
}

// Reciprocal of the trace of the expansion of J of a cell (dg_metric_records_vol_nodes) at a
// surface node, where the basis functions are phi: 0 where J carries sqrt(det gamma_ij) and its
// trace is not positive.
static double
dg_metric_records_rtrace(
  const struct gkyl_dg_metric_records_inp *inp, int nb, const double *jac_c, const double *phi
)
{
  double rjac = 1.0 / (jac_c[nb] + dg_metric_records_dot(nb, jac_c, phi));
  bool is_set = !dg_metric_records_carries_sqrt_det(inp) || (rjac > 0.0 && isfinite(rjac));
  return is_set ? rjac : 0.0;
}

// Reciprocals of the traces of J (jac, its expansion in every cell of range) at the surface nodes
// of the lower faces of a cell, from the cell below the face and from the cell; on a face without
// a cell below it in range, the trace from the cell on both sides.
static void
dg_metric_records_face_traces(
  const struct gkyl_dg_metric_records_inp *inp, const struct dg_metric_records_quad *quad,
  const struct gkyl_range *range, const int *idx, const struct gkyl_array *jac,
  struct gkyl_dg_metric_records *rec
)
{
  int nsn = quad->num_surf_nodes, nb = quad->num_basis;
  long loc = gkyl_range_idx(range, idx);
  struct gkyl_dg_map_face *fmap = gkyl_array_fetch(rec->face_map, rec->map_stride * loc);
  const double *jac_c = gkyl_array_cfetch(jac, loc);
  for (int d = 0; d < quad->cdim; ++d) {
    int idx_l[GKYL_MAX_CDIM];
    gkyl_copy_int_arr(quad->cdim, idx, idx_l);
    idx_l[d] -= 1;
    bool has_lower = gkyl_range_contains_idx(range, idx_l);
    const double *jac_l = has_lower ? gkyl_array_cfetch(jac, gkyl_range_idx(range, idx_l)) : 0;
    const double *phi_lo = &quad->phi_surf[(d * 2 + 0) * nsn * nb];
    const double *phi_up = &quad->phi_surf[(d * 2 + 1) * nsn * nb];
    for (int s = 0; s < nsn; ++s) {
      int f = d * nsn + s;
      double rjac_c = dg_metric_records_rtrace(inp, nb, jac_c, &phi_lo[s * nb]);
      fmap[f].rjac[1] = rjac_c;
      fmap[f].rjac[0] = has_lower ? dg_metric_records_rtrace(inp, nb, jac_l, &phi_up[s * nb]) :
                                    rjac_c;
    }
  }
}

// Weak divergence of a unit pressure at rest at the volume nodes of a cell that has an upper
// neighbor in range in every direction: for the momentum of index i, minus the expansion (press,
// num_vol_nodes triples) with the coefficients
//   sum_a (2/dx_a) [sum_n w_n A^a_i(n) d_a phi_k(n)
//                   - sum_s w_s (A^a_i(up, s) phi_k(up, s) - A^a_i(lo, s) phi_k(lo, s))]
// on the basis functions phi_k, with A^a_i = alpha J sqrt(det gamma_ij) e^a_i at the volume nodes
// n and at the surface nodes s of the lower (lo) and upper (up) faces of direction a (face_press,
// dg_metric_records_surf_nodes). A^a_i enters through its difference from its value at the first
// volume node, since the sums of a constant cancel.
static void
dg_metric_records_weak_press(
  const struct gkyl_dg_metric_records_inp *inp, const struct dg_metric_records_quad *quad,
  const struct gkyl_range *range, const int *idx, const struct gkyl_dg_metric_records *rec,
  const struct gkyl_array *face_press, double *rhs, double *press
)
{
  int cdim = quad->cdim, nb = quad->num_basis;
  int nsn = quad->num_surf_nodes, nvn = quad->num_vol_nodes;
  long loc = gkyl_range_idx(range, idx);
  const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(rec->vol, rec->stride * loc);
  const struct gkyl_dg_map_vol *vmap = gkyl_array_cfetch(rec->vol_map, rec->map_stride * loc);
  const double *press_lo = gkyl_array_cfetch(face_press, loc);
  for (int m = 0; m < 3 * nvn; ++m) {
    press[m] = 0.0;
  }
  for (int a = 0; a < cdim; ++a) {
    int idx_up[GKYL_MAX_CDIM];
    gkyl_copy_int_arr(cdim, idx, idx_up);
    idx_up[a] += 1;
    const double *press_up = gkyl_array_cfetch(face_press, gkyl_range_idx(range, idx_up));
    double rdx = 2.0 / inp->grid->dx[a];
    for (int i = 0; i < 3; ++i) {
      double ref = metric[0].lapse * vmap[0].jac_dual[a][i];
      for (int k = 0; k < nb; ++k) {
        rhs[k] = 0.0;
      }
      for (int n = 0; n < nvn; ++n) {
        double val = quad->vol_weights[n] * (metric[n].lapse * vmap[n].jac_dual[a][i] - ref);
        for (int k = 0; k < nb; ++k) {
          rhs[k] += val * quad->dphi_vol[(a * nvn + n) * nb + k];
        }
      }
      for (int s = 0; s < nsn; ++s) {
        double val_lo = quad->surf_weights[s] * (press_lo[3 * (a * nsn + s) + i] - ref);
        double val_up = quad->surf_weights[s] * (press_up[3 * (a * nsn + s) + i] - ref);
        const double *phi_lo = &quad->phi_surf[((a * 2 + 0) * nsn + s) * nb];
        const double *phi_up = &quad->phi_surf[((a * 2 + 1) * nsn + s) * nb];
        for (int k = 0; k < nb; ++k) {
          rhs[k] -= val_up * phi_up[k] - val_lo * phi_lo[k];
        }
      }
      for (int n = 0; n < nvn; ++n) {
        press[3 * n + i] -= rdx * dg_metric_records_dot(nb, rhs, &quad->phi_vol[n * nb]);
      }
    }
  }
}

// Pressure factors of a cell from the weak divergence of a unit pressure at rest at its volume
// nodes (press): that of chart_src as it is, and that of a relativistic fluid (press_fac of the
// records) times rjac of the terms of the map, minus the gradient d_i (alpha sqrt(gamma)) /
// sqrt(gamma) of the node.
static void
dg_metric_records_press_fac(
  const struct dg_metric_records_quad *quad, long loc, const double *press,
  struct gkyl_dg_metric_records *rec
)
{
  if (rec->chart_src) {
    struct gkyl_dg_chart_source *src = gkyl_array_fetch(rec->chart_src, rec->stride * loc);
    for (int n = 0; n < quad->num_vol_nodes; ++n) {
      for (int i = 0; i < 3; ++i) {
        src[n].press_fac[i] = press[3 * n + i];
      }
    }
  }
  if (rec->press_fac) {
    const struct gkyl_dg_map_vol *vmap = gkyl_array_cfetch(rec->vol_map, rec->map_stride * loc);
    const struct gkyl_gr_node_geom *node = gkyl_array_cfetch(rec->node_geom, rec->stride * loc);
    double *pfac = gkyl_array_fetch(rec->press_fac, rec->stride * loc);
    for (int n = 0; n < quad->num_vol_nodes; ++n) {
      // As the source of the node has it: alpha gamma^jk d_i gamma_jk / 2 + d_i alpha, with
      // gamma^jk from the legs of the frame.
      const struct gkyl_gr_metric_point *mp = &node[n].metric;
      const struct gkyl_gr_face_frame *fr = &node[n].frame;
      for (int i = 0; i < 3; ++i) {
        double trace = 0.0;
        for (int j = 0; j < 3; ++j) {
          for (int k = 0; k < 3; ++k) {
            double inv =
              fr->norm[j] * fr->norm[k] + fr->tau1[j] * fr->tau1[k] + fr->tau2[j] * fr->tau2[k];
            trace += inv * mp->dmetric[i][j][k];
          }
        }
        pfac[3 * n + i] =
          press[3 * n + i] * vmap[n].rjac - (0.5 * mp->lapse * trace + mp->dlapse[i]);
      }
    }
  }
}

// Which nodes of the cell with index idx take the Minkowski metric in place of that of
// metric_func (the mask of the input): its volume nodes and its center when it is excised, and
// the nodes of its lower face in a direction when the cell below it is excised too (a cell on the
// lower edge of range: when it is excised).
static void
dg_metric_records_flat_nodes(
  const struct gkyl_dg_metric_records_inp *inp, const struct gkyl_range *range, const int *idx,
  bool *is_flat_vol, bool *is_flat_face
)
{
  int cdim = range->ndim;
  bool is_live = true;
  if (inp->mask) {
    gkyl_dg_array_mask_eval_idx(inp->mask, idx, &is_live);
  }
  *is_flat_vol = !is_live;
  for (int d = 0; d < cdim; ++d) {
    bool is_live_l = is_live;
    if (inp->mask && idx[d] > range->lower[d]) {
      int idx_l[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, idx, idx_l);
      idx_l[d] -= 1;
      gkyl_dg_array_mask_eval_idx(inp->mask, idx_l, &is_live_l);
    }
    is_flat_face[d] = !is_live && !is_live_l;
  }
}

// Records of the surface nodes of an excised cell at loc: as dg_metric_records_surf_nodes, with the
// Minkowski metric in place of that of metric_func on the faces of the directions with
// is_flat_face. (A function of its own: the records of the other cells are those of
// dg_metric_records_surf_nodes to the last bit with and without a mask.)
static void
dg_metric_records_surf_nodes_excised(
  const struct gkyl_dg_metric_records_inp *inp, const struct dg_metric_records_quad *quad,
  const struct gkyl_dg_surf_geom *surf, long loc, const bool *is_flat_face,
  struct gkyl_dg_metric_records *rec, double *face_press
)
{
  bool carries_sqrt_det = dg_metric_records_carries_sqrt_det(inp);
  struct gkyl_gr_face_frame *frame = gkyl_array_fetch(rec->face, rec->stride * loc);
  struct gkyl_dg_map_face *fmap = gkyl_array_fetch(rec->face_map, rec->map_stride * loc);
  for (int f = 0; f < quad->cdim * quad->num_surf_nodes; ++f) {
    struct gkyl_gr_metric_point mp = dg_metric_records_flat;
    if (!is_flat_face[f / quad->num_surf_nodes]) {
      mp = dg_metric_records_metric_at(inp, surf[f].x);
    }
    double sqrt_det = dg_metric_records_sqrt_det(&mp);
    gkyl_gr_metric_point_face_frame(&mp, surf[f].norm.x, surf[f].tau1.x, surf[f].tau2.x, &frame[f]);
    fmap[f].area = surf[f].area_elem;
    double fac = surf[f].area_elem * (carries_sqrt_det ? sqrt_det : 1.0);
    frame[f].lenr = carries_sqrt_det && !(sqrt_det > 0.0) ? 0.0 : fac * frame[f].lenr;
    for (int i = 0; i < 3; ++i) {
      frame[f].shift[i] *= fac;
    }
    if (face_press) {
      for (int i = 0; i < 3; ++i) {
        face_press[3 * f + i] = mp.lapse * surf[f].area_elem * sqrt_det * surf[f].norm.x[i];
      }
    }
  }
}

// Fill the host arrays of the records in the cells of range (one cell when all cells share their
// records).
static void
dg_metric_records_fill(
  const struct gkyl_dg_metric_records_inp *inp, const struct gkyl_range *range,
  struct gkyl_dg_metric_records *rec
)
{
  struct dg_metric_records_quad quad =
    dg_metric_records_quad_new(inp->conf_basis, rec->num_quad, rec->num_surf_quad);
  int cdim = quad.cdim, nb = quad.num_basis;
  int nsn = quad.num_surf_nodes, nvn = quad.num_vol_nodes;
  bool has_press = rec->chart_src || rec->press_fac;
  struct gkyl_array *jac = gkyl_array_new(GKYL_DOUBLE, nb + 1, range->volume);
  struct gkyl_array *face_press =
    has_press ? gkyl_array_new(GKYL_DOUBLE, 3 * cdim * nsn, range->volume) : 0;
  struct gkyl_dg_vol_geom *vol = gkyl_malloc(sizeof(struct gkyl_dg_vol_geom[nvn]));
  struct gkyl_dg_surf_geom *surf = gkyl_malloc(sizeof(struct gkyl_dg_surf_geom[cdim * nsn]));

  // The input without its metric_func: the Minkowski metric, for the nodes of excised cells that
  // no live cell reads (dg_metric_records_flat_nodes).
  struct gkyl_dg_metric_records_inp inp_flat = *inp;
  inp_flat.metric_func = 0;

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    if (inp->dg_geom) {
      dg_metric_records_dg_geom_cell(inp->dg_geom, &quad, iter.idx, vol, surf);
    } else {
      dg_metric_records_pos_map_cell(inp, &quad, iter.idx, vol, surf);
    }
    bool is_flat_vol, is_flat_face[GKYL_MAX_CDIM];
    dg_metric_records_flat_nodes(inp, range, iter.idx, &is_flat_vol, is_flat_face);
    const struct gkyl_dg_metric_records_inp *inp_vol = is_flat_vol ? &inp_flat : inp;
    dg_metric_records_vol_nodes(inp_vol, &quad, vol, loc, rec, gkyl_array_fetch(jac, loc));
    if (is_flat_vol) {
      dg_metric_records_surf_nodes_excised(
        inp, &quad, surf, loc, is_flat_face, rec, has_press ? gkyl_array_fetch(face_press, loc) : 0
      );
    } else {
      dg_metric_records_surf_nodes(
        inp, &quad, surf, loc, rec, has_press ? gkyl_array_fetch(face_press, loc) : 0
      );
    }
    if (rec->center) {
      dg_metric_records_center(
        inp_vol, &quad, vol, gkyl_array_fetch(rec->center, rec->stride * loc)
      );
    }
  }

  double *rhs = gkyl_malloc(sizeof(double[nb]));
  double *press = gkyl_malloc(sizeof(double[3 * nvn]));
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    dg_metric_records_face_traces(inp, &quad, range, iter.idx, jac, rec);
    bool has_upper = has_press;
    for (int d = 0; d < cdim; ++d) {
      has_upper = has_upper && iter.idx[d] < range->upper[d];
    }
    if (has_upper) {
      dg_metric_records_weak_press(inp, &quad, range, iter.idx, rec, face_press, rhs, press);
      dg_metric_records_press_fac(&quad, gkyl_range_idx(range, iter.idx), press, rec);
    }
  }

  gkyl_free(press);
  gkyl_free(rhs);
  gkyl_free(surf);
  gkyl_free(vol);
  if (face_press) {
    gkyl_array_release(face_press);
  }
  gkyl_array_release(jac);
  dg_metric_records_quad_release(&quad);
}

// Host array of num_elem elements of esz bytes, zeroed, or 0 without is_held.
static struct gkyl_array *
dg_metric_records_mkarr(bool is_held, size_t esz, long num_elem)
{
  if (!is_held) {
    return 0;
  }
  struct gkyl_array *arr = gkyl_array_new(GKYL_USER, esz, num_elem);
  memset(arr->data, 0, esz * num_elem);
  return arr;
}

// Replace a host array of the records (or 0) by its device copy.
static void
dg_metric_records_to_dev(struct gkyl_array **arr)
{
  if (*arr) {
    struct gkyl_array *arr_ho = *arr;
    *arr = gkyl_array_cu_dev_new(GKYL_USER, arr_ho->esznc, arr_ho->size);
    gkyl_array_copy(*arr, arr_ho);
    gkyl_array_release(arr_ho);
  }
}

struct gkyl_dg_metric_records *
gkyl_dg_metric_records_new(const struct gkyl_dg_metric_records_inp *inp)
{
  int cdim = inp->conf_basis->ndim;
  const struct gkyl_dg_geom *dgg = inp->dg_geom;
  int num_quad_def = dgg ? gkyl_range_shape(&dgg->vol_quad_range, 0) :
                           inp->conf_basis->poly_order + 1;
  // A face of a 1D grid is a point: its node count per direction is that of the volume.
  int num_surf_quad_def = dgg && cdim > 1 ? gkyl_range_shape(&dgg->surf_quad_range, 0) : 0;
  if (dgg) {
    assert(dgg->range.ndim == cdim && !inp->jacob_pos);
    assert(inp->num_quad == 0 || inp->num_quad == num_quad_def);
    assert(
      inp->num_surf_quad == 0 || num_surf_quad_def == 0 || inp->num_surf_quad == num_surf_quad_def
    );
    for (int d = 0; d < cdim; ++d) {
      assert(dgg->range.lower[d] <= inp->range->lower[d]);
      assert(dgg->range.upper[d] >= inp->range->upper[d]);
    }
  }
  assert(!dg_metric_records_carries_sqrt_det(inp) || inp->metric_func);

  struct gkyl_dg_metric_records *rec = gkyl_malloc(sizeof(*rec));
  rec->cdim = cdim;
  rec->is_mapped = dgg != 0;
  rec->num_quad = inp->num_quad > 0 ? inp->num_quad : num_quad_def;
  rec->num_surf_quad = num_surf_quad_def > 0 ?
                         num_surf_quad_def :
                         (inp->num_surf_quad > 0 ? inp->num_surf_quad : rec->num_quad);
  rec->num_surf_nodes = (int)pow(rec->num_surf_quad, cdim - 1);
  rec->num_vol_nodes = (int)pow(rec->num_quad, cdim);

  // One element for all cells where the records are the same in every cell: the terms of the
  // identity map without sqrt(det gamma_ij), and with them the metric of flat space.
  bool is_identity = !dgg && !inp->jacob_pos;
  rec->stride = is_identity && !inp->metric_func ? 0 : 1;
  rec->map_stride = is_identity && !dg_metric_records_carries_sqrt_det(inp) ? 0 : 1;
  struct gkyl_range range = *inp->range;
  if (rec->stride == 0) {
    gkyl_range_init(&range, cdim, inp->range->lower, inp->range->lower);
  }
  long num_elem = range.volume, num_map_elem = rec->map_stride == 0 ? 1 : range.volume;

  int nfn = cdim * rec->num_surf_nodes, nvn = rec->num_vol_nodes;
  rec->face = dg_metric_records_mkarr(true, sizeof(struct gkyl_gr_face_frame[nfn]), num_elem);
  rec->vol = dg_metric_records_mkarr(true, sizeof(struct gkyl_gr_node_metric[nvn]), num_elem);
  rec->face_map = dg_metric_records_mkarr(true, sizeof(struct gkyl_dg_map_face[nfn]), num_map_elem);
  rec->vol_map = dg_metric_records_mkarr(true, sizeof(struct gkyl_dg_map_vol[nvn]), num_map_elem);
  rec->node_geom =
    dg_metric_records_mkarr(inp->with_fluid_terms, sizeof(struct gkyl_gr_node_geom[nvn]), num_elem);
  rec->center = dg_metric_records_mkarr(
    inp->with_center, sizeof(struct gkyl_gr_face_frame[cdim + 1]), num_elem
  );
  rec->chart_src = dg_metric_records_mkarr(
    inp->map_with_sqrt_det, sizeof(struct gkyl_dg_chart_source[nvn]), num_elem
  );
  rec->press_fac =
    dg_metric_records_mkarr(inp->with_fluid_terms, sizeof(double[3 * nvn]), num_elem);

  dg_metric_records_fill(inp, &range, rec);

  if (inp->use_gpu) {
    struct gkyl_array **arrs[] = {&rec->face,      &rec->vol,    &rec->face_map,  &rec->vol_map,
                                  &rec->node_geom, &rec->center, &rec->chart_src, &rec->press_fac};
    for (int i = 0; i < (int)(sizeof(arrs) / sizeof(arrs[0])); ++i) {
      dg_metric_records_to_dev(arrs[i]);
    }
  }
  rec->ref_count = gkyl_ref_count_init(dg_metric_records_free);
  return rec;
}

struct gkyl_dg_metric_records *
gkyl_dg_metric_records_acquire(const struct gkyl_dg_metric_records *rec)
{
  gkyl_ref_count_inc(&rec->ref_count);
  return (struct gkyl_dg_metric_records *)rec;
}

void
gkyl_dg_metric_records_release(const struct gkyl_dg_metric_records *rec)
{
  gkyl_ref_count_dec(&rec->ref_count);
}

#include <assert.h>
#include <math.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_gr_spacetime_eval.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>

static void
dg_metric_records_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_metric_records *rec = container_of(ref, struct gkyl_dg_metric_records, ref_count);
  gkyl_array_release(rec->face);
  gkyl_array_release(rec->vol);
  gkyl_array_release(rec->face_map);
  gkyl_array_release(rec->vol_map);
  if (rec->node_geom) {
    gkyl_array_release(rec->node_geom);
  }
  if (rec->center) {
    gkyl_array_release(rec->center);
  }
  if (rec->chart_src) {
    gkyl_array_release(rec->chart_src);
  }
  if (rec->face_dens) {
    gkyl_array_release(rec->face_dens);
  }
  if (rec->press_fac) {
    gkyl_array_release(rec->press_fac);
  }
  gkyl_free(rec);
}

// Metric of the Minkowski spacetime in the Cartesian chart.
static const struct gkyl_gr_node_metric dg_metric_records_flat = {
  .lapse = 1.0,
  .metric = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0},
  .metric_inv = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0},
  .sqrt_det = 1.0,
};

// Terms of the map at a volume node and at a surface node of a grid without a map.
static const struct gkyl_dg_map_vol dg_metric_records_unmapped_vol = {
  .jac_dual = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
  .rjac = 1.0,
};
static const struct gkyl_dg_map_face dg_metric_records_unmapped_face = {
  .rjac = {1.0, 1.0},
  .area = 1.0,
};

// Host array of the values at the surface nodes of the faces of direction dir.
static const struct gkyl_array *
dg_metric_records_surf_host(const struct gkyl_surf_and_vol_node_arrays *arr, int dir)
{
  return dir == 0 ? arr->nodal_arr_surf_x_host :
                    (dir == 1 ? arr->nodal_arr_surf_y_host : arr->nodal_arr_surf_z_host);
}

// Lapse, shift and spatial metric of node n of a cell from the values at its num_nodes nodes
// (value c of node n at n + num_nodes c; the metric in the order xx, xy, xz, yy, yz, zz).
static void
dg_metric_records_metric_point(
  const double *lapse, const double *shift, const double *h_ij, int num_nodes, int n,
  struct gkyl_gr_metric_point *mp
)
{
  const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  *mp = (struct gkyl_gr_metric_point){0};
  mp->lapse = lapse[n];
  for (int i = 0; i < 3; ++i) {
    mp->shift[i] = shift[i * num_nodes + n];
  }
  for (int c = 0; c < 6; ++c) {
    int i = comp[c][0], j = comp[c][1];
    mp->metric[i][j] = mp->metric[j][i] = h_ij[c * num_nodes + n];
  }
}

// Metric of the metric function of the input at the physical position x.
static void
dg_metric_records_metric_at(
  const struct gkyl_dg_metric_records_inp *inp, const double *x, struct gkyl_gr_metric_point *mp
)
{
  double vals[GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM];
  inp->metric_func(0.0, x, vals, inp->metric_ctx);
  memcpy(mp, vals, sizeof(*mp));
}

// Lapse, shift, spatial metric, inverse metric and sqrt(det gamma_ij) of a metric point.
static void
dg_metric_records_node_metric(
  const struct gkyl_gr_metric_point *mp, struct gkyl_gr_node_metric *metric
)
{
  const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  double inv[3][3];
  double det = gkyl_gr_metric_point_inv(mp, inv);
  metric->lapse = mp->lapse;
  for (int i = 0; i < 3; ++i) {
    metric->shift[i] = mp->shift[i];
  }
  for (int c = 0; c < 6; ++c) {
    metric->metric[c] = mp->metric[comp[c][0]][comp[c][1]];
    metric->metric_inv[c] = inv[comp[c][0]][comp[c][1]];
  }
  metric->sqrt_det = sqrt(det);
}

// Whether the terms of a mapped grid carry sqrt(det gamma_ij) of the metric: with
// map_with_sqrt_det, and with with_fluid_terms on a mapped grid (a fluid whose state carries
// sqrt(gamma)).
static bool
dg_metric_records_carries_sqrt_det(const struct gkyl_dg_metric_records_inp *inp)
{
  return inp->map_with_sqrt_det || (inp->dg_geom && inp->with_fluid_terms);
}

// sqrt(det gamma_ij) of the metric function at the physical position x when the terms of the map
// carry it, 1 otherwise: the factor of the Jacobian of the map in the terms of the map.
static double
dg_metric_records_map_sqrt_det(const struct gkyl_dg_metric_records_inp *inp, const double *x)
{
  if (!dg_metric_records_carries_sqrt_det(inp)) {
    return 1.0;
  }
  struct gkyl_gr_metric_point mp;
  dg_metric_records_metric_at(inp, x, &mp);
  double inv[3][3];
  return sqrt(gkyl_gr_metric_point_inv(&mp, inv));
}

// Frame of a surface node of a mapped grid: that of the metric of the metric function at the
// position of the node and the triple of the geometry (the triple itself, with lapse and lenr 1
// and no shift, without a metric function), with lenr and shift times the area element (and
// times sqrt(det gamma_ij) when the terms of the map carry it). On an axis of the chart, where
// the inverse metric is not finite, the frame is not: the face has lenr 0 and no state is formed
// there.
static void
dg_metric_records_mapped_face(
  const struct gkyl_dg_metric_records_inp *inp, const struct gkyl_dg_surf_geom *sg,
  struct gkyl_gr_face_frame *frame
)
{
  if (inp->metric_func) {
    struct gkyl_gr_metric_point mp;
    dg_metric_records_metric_at(inp, sg->x.x, &mp);
    gkyl_gr_metric_point_face_frame(&mp, sg->norm.x, sg->tau1.x, sg->tau2.x, frame);
  } else {
    *frame = (struct gkyl_gr_face_frame){.lapse = 1.0, .lenr = 1.0};
    for (int i = 0; i < 3; ++i) {
      frame->norm[i] = sg->norm.x[i];
      frame->tau1[i] = sg->tau1.x[i];
      frame->tau2[i] = sg->tau2.x[i];
    }
  }
  double sqrt_det = dg_metric_records_map_sqrt_det(inp, sg->x.x);
  frame->lenr *= sg->area_elem;
  frame->lenr *= sqrt_det;
  for (int i = 0; i < 3; ++i) {
    frame->shift[i] *= sg->area_elem;
    frame->shift[i] *= sqrt_det;
  }
  if (dg_metric_records_carries_sqrt_det(inp) && !(sqrt_det > 0.0)) {
    frame->lenr = 0.0;
  }
}

// Metric of a volume node of a mapped grid: that of the metric function at the position of the
// node, or that of the Minkowski spacetime in the Cartesian chart without a metric function.
static void
dg_metric_records_mapped_metric(
  const struct gkyl_dg_metric_records_inp *inp, const struct gkyl_dg_vol_geom *vg,
  struct gkyl_gr_node_metric *metric
)
{
  if (!inp->metric_func) {
    *metric = dg_metric_records_flat;
    return;
  }
  struct gkyl_gr_metric_point mp;
  dg_metric_records_metric_at(inp, vg->x.x, &mp);
  dg_metric_records_node_metric(&mp, metric);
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

// Right side of the weak divergence of a unit pressure at rest in a cell that has an upper
// neighbor in range in every direction: for the momentum of index i, on basis function k,
//   sum_a (2/dx_a) [sum_n w_n J e^a_i(n) d_a phi_k(n)
//                   - sum_s w_s (F^a_i(up, s) phi_k(up, s) - F^a_i(lo, s) phi_k(lo, s))],
// with J e^a_i the jac_dual of vmap (the terms of the map of the cell at its volume nodes, or
// those times a factor of the nodes) and F^a_i = lenr conorm_i the flux of the frame of the
// surface node s of the lower (lo) and upper (up) faces of direction a, conorm the reciprocal of
// the normal of the frame. dphi_vol holds the derivatives of the basis functions along each
// direction at the volume nodes, phi_surf the basis functions at the surface nodes of the lower
// and upper faces of each direction. rhs has 3 blocks of num_basis coefficients.
static void
dg_metric_records_weak_div_cell(
  const struct gkyl_dg_metric_records_inp *inp, const struct gkyl_range *range, const int *idx,
  int nsn, int nvn, const double *dphi_vol, const double *phi_surf, const struct gkyl_array *face,
  const struct gkyl_dg_map_vol *vmap, double *rhs
)
{
  const struct gkyl_dg_geom *dgg = inp->dg_geom;
  int cdim = inp->conf_basis->ndim, nb = inp->conf_basis->num_basis;
  const struct gkyl_gr_face_frame *frame_lo = gkyl_array_cfetch(face, gkyl_range_idx(range, idx));
  for (int m = 0; m < 3 * nb; ++m) {
    rhs[m] = 0.0;
  }
  for (int a = 0; a < cdim; ++a) {
    double rdx = 2.0 / inp->grid->dx[a];
    for (int n = 0; n < nvn; ++n) {
      for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < nb; ++k) {
          rhs[i * nb + k] +=
            rdx * dgg->vol_weights[n] * vmap[n].jac_dual[a][i] * dphi_vol[(a * nvn + n) * nb + k];
        }
      }
    }
    int idx_up[GKYL_MAX_CDIM];
    gkyl_copy_int_arr(cdim, idx, idx_up);
    idx_up[a] += 1;
    const struct gkyl_gr_face_frame *frame_up =
      gkyl_array_cfetch(face, gkyl_range_idx(range, idx_up));
    for (int side = 0; side < 2; ++side) {
      const struct gkyl_gr_face_frame *frame = side == 0 ? frame_lo : frame_up;
      double sign = side == 0 ? 1.0 : -1.0;
      for (int s = 0; s < nsn; ++s) {
        const struct gkyl_gr_face_frame *fr = &frame[a * nsn + s];
        const double *phi = &phi_surf[((a * 2 + side) * nsn + s) * nb];
        // A face on an axis of the chart (lenr 0, frame not finite) carries no flux.
        double conorm[3] = {0.0, 0.0, 0.0}, cotau1[3], cotau2[3];
        if (fr->lenr > 0.0) {
          gkyl_gr_metric_point_recip_triple(fr->norm, fr->tau1, fr->tau2, conorm, cotau1, cotau2);
        }
        for (int i = 0; i < 3; ++i) {
          double flux = fr->lenr * conorm[i];
          for (int k = 0; k < nb; ++k) {
            rhs[i * nb + k] += sign * rdx * dgg->surf_weights[s] * flux * phi[k];
          }
        }
      }
    }
  }
}

// Whether a cell has an upper neighbor in range in every direction.
static bool
dg_metric_records_has_upper(const struct gkyl_range *range, const int *idx)
{
  bool has_upper = true;
  for (int a = 0; a < range->ndim; ++a) {
    has_upper = has_upper && idx[a] < range->upper[a];
  }
  return has_upper;
}

// Gradient of the metric and pressure factor at the volume nodes (struct gkyl_dg_chart_source)
// of the cells of range, from the frames of the faces and the terms of the map of the records.
// The pressure factor is the expansion, at the volume nodes, with minus the coefficients of the
// weak divergence of a unit pressure at rest (dg_metric_records_weak_div_cell with the terms of
// the map of the records). phi_vol holds the basis functions at the volume nodes.
static void
dg_metric_records_chart_source(
  const struct gkyl_dg_metric_records_inp *inp, const struct gkyl_range *range, int nsn, int nvn,
  const double *phi_vol, const double *dphi_vol, const double *phi_surf,
  const struct gkyl_array *face, const struct gkyl_array *vol_map, struct gkyl_array *chart_src
)
{
  const struct gkyl_dg_geom *dgg = inp->dg_geom;
  int nb = inp->conf_basis->num_basis;
  const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};

  double *rhs = gkyl_malloc(sizeof(double[3 * nb]));
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    struct gkyl_dg_chart_source *src = gkyl_array_fetch(chart_src, loc);
    for (int n = 0; n < nvn; ++n) {
      struct gkyl_gr_metric_point mp;
      dg_metric_records_metric_at(inp, vg[n].x.x, &mp);
      for (int i = 0; i < 3; ++i) {
        for (int c = 0; c < 6; ++c) {
          src[n].dmetric[i][c] = mp.dmetric[i][comp[c][0]][comp[c][1]];
        }
        src[n].press_fac[i] = 0.0;
      }
    }
    if (!dg_metric_records_has_upper(range, iter.idx)) {
      continue;
    }
    dg_metric_records_weak_div_cell(
      inp, range, iter.idx, nsn, nvn, dphi_vol, phi_surf, face, gkyl_array_cfetch(vol_map, loc), rhs
    );
    for (int n = 0; n < nvn; ++n) {
      for (int i = 0; i < 3; ++i) {
        src[n].press_fac[i] = -dg_metric_records_dot(nb, &rhs[i * nb], &phi_vol[n * nb]);
      }
    }
  }
  gkyl_free(rhs);
}

// Geometry of the volume nodes of a mapped grid for a fluid that works at points (struct
// gkyl_gr_node_geom): the metric of the metric function at the position of each node with the
// gradient of the slab with cdim coordinates (gkyl_gr_metric_point_slab), and the frame of
// gkyl_gr_metric_point_face_frame for the triple of the coordinate directions of the chart.
static void
dg_metric_records_mapped_node_geom(
  const struct gkyl_dg_metric_records_inp *inp, const struct gkyl_range *range, int nvn,
  struct gkyl_array *node_geom
)
{
  int cdim = inp->conf_basis->ndim;
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(inp->dg_geom, iter.idx);
    struct gkyl_gr_node_geom *node = gkyl_array_fetch(node_geom, gkyl_range_idx(range, iter.idx));
    for (int n = 0; n < nvn; ++n) {
      dg_metric_records_metric_at(inp, vg[n].x.x, &node[n].metric);
      gkyl_gr_metric_point_slab(cdim, &node[n].metric);
      gkyl_gr_metric_point_face_frame(&node[n].metric, ex, ey, ez, &node[n].frame);
    }
  }
}

// Pressure factor of a fluid whose state carries sqrt(gamma) on a mapped grid (press_fac of the
// records), at the volume nodes of the cells of range: for each momentum component i,
// G_i rjac - (alpha gamma^jk d_i gamma_jk / 2 + d_i alpha), with G_i the expansion, at the node,
// with minus the coefficients of the weak divergence of a unit pressure at rest whose flux carries
// the lapse (dg_metric_records_weak_div_cell with the terms of the map times the lapse at the
// volume nodes; the frames of the faces carry it in lenr) and rjac the reciprocal of the projection
// of J sqrt(gamma)
// at the node. The momentum source that gains p/rjac times it cancels the flux terms of a uniform
// pressure p. Set in the cells that have an upper neighbor in range in every direction (0 in the
// others).
static void
dg_metric_records_mapped_fluid_terms(
  const struct gkyl_dg_metric_records_inp *inp, const struct gkyl_range *range, int nsn, int nvn,
  const double *phi_vol, const double *dphi_vol, const double *phi_surf,
  const struct gkyl_array *face, const struct gkyl_array *vol_map,
  const struct gkyl_array *node_geom, struct gkyl_array *press_fac
)
{
  int nb = inp->conf_basis->num_basis;
  double *rhs = gkyl_malloc(sizeof(double[3 * nb]));
  // The terms of the map of a cell times the lapse at its volume nodes.
  struct gkyl_dg_map_vol *vmap_lapse = gkyl_malloc(sizeof(struct gkyl_dg_map_vol[nvn]));
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const struct gkyl_gr_node_geom *node = gkyl_array_cfetch(node_geom, loc);
    const struct gkyl_dg_map_vol *vmap = gkyl_array_cfetch(vol_map, loc);
    double *pfac = gkyl_array_fetch(press_fac, loc);
    for (int m = 0; m < 3 * nvn; ++m) {
      pfac[m] = 0.0;
    }
    if (!dg_metric_records_has_upper(range, iter.idx)) {
      continue;
    }
    for (int n = 0; n < nvn; ++n) {
      vmap_lapse[n] = vmap[n];
      for (int a = 0; a < 3; ++a) {
        for (int i = 0; i < 3; ++i) {
          vmap_lapse[n].jac_dual[a][i] *= node[n].metric.lapse;
        }
      }
    }
    dg_metric_records_weak_div_cell(
      inp, range, iter.idx, nsn, nvn, dphi_vol, phi_surf, face, vmap_lapse, rhs
    );
    for (int n = 0; n < nvn; ++n) {
      // d_i (alpha sqrt(gamma)) / sqrt(gamma) at the node, as the source of the node has it:
      // alpha gamma^jk d_i gamma_jk / 2 + d_i alpha, with gamma^jk from the legs of the frame.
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
        double weak = -dg_metric_records_dot(nb, &rhs[i * nb], &phi_vol[n * nb]);
        pfac[3 * n + i] = weak * vmap[n].rjac - (0.5 * mp->lapse * trace + mp->dlapse[i]);
      }
    }
  }
  gkyl_free(vmap_lapse);
  gkyl_free(rhs);
}

// Records of a mapped grid from its geometry and the spacetime, in every cell of range, with the
// gradient of the metric and the pressure factor of a chart (chart_src), and the geometry of the
// volume nodes and the pressure factor of a fluid whose state carries sqrt(gamma) (node_geom and
// press_fac), where those arrays are given (0 otherwise).
static void
dg_metric_records_mapped(
  const struct gkyl_dg_metric_records_inp *inp, const struct gkyl_range *range, int nsn, int nvn,
  struct gkyl_array *face, struct gkyl_array *vol, struct gkyl_array *face_map,
  struct gkyl_array *vol_map, struct gkyl_array *chart_src, struct gkyl_array *node_geom,
  struct gkyl_array *press_fac
)
{
  const struct gkyl_dg_geom *dgg = inp->dg_geom;
  const struct gkyl_basis *basis = inp->conf_basis;
  int cdim = basis->ndim, nb = basis->num_basis;
  assert(dgg->range.ndim == cdim);
  assert(dgg->vol_quad_range.volume == nvn && dgg->surf_quad_range.volume == nsn);
  for (int d = 0; d < cdim; ++d) {
    assert(dgg->range.lower[d] <= range->lower[d] && dgg->range.upper[d] >= range->upper[d]);
  }

  // Basis functions at the volume nodes, and at the surface nodes of the lower (side 0) and upper
  // (side 1) faces of each direction.
  double *phi_vol = gkyl_malloc(sizeof(double[nvn * nb]));
  for (int n = 0; n < nvn; ++n) {
    basis->eval(&dgg->vol_ords[cdim * n], &phi_vol[n * nb]);
  }
  double *phi_surf = gkyl_malloc(sizeof(double[cdim * 2 * nsn * nb]));
  for (int d = 0; d < cdim; ++d) {
    for (int side = 0; side < 2; ++side) {
      for (int s = 0; s < nsn; ++s) {
        double eta[GKYL_MAX_CDIM];
        for (int k = 0, count = 0; k < cdim; ++k) {
          eta[k] = k == d ? 2.0 * side - 1.0 : dgg->surf_ords[(cdim - 1) * s + count];
          count += k == d ? 0 : 1;
        }
        basis->eval(eta, &phi_surf[((d * 2 + side) * nsn + s) * nb]);
      }
    }
  }

  // Projection of the Jacobian on the basis in every cell.
  struct gkyl_array *jac = gkyl_array_new(GKYL_DOUBLE, nb, range->volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    double *jac_c = gkyl_array_fetch(jac, gkyl_range_idx(range, iter.idx));
    for (int k = 0; k < nb; ++k) {
      jac_c[k] = 0.0;
    }
    for (int n = 0; n < nvn; ++n) {
      double jac_n = vg[n].Jc * dg_metric_records_map_sqrt_det(inp, vg[n].x.x);
      for (int k = 0; k < nb; ++k) {
        jac_c[k] += dgg->vol_weights[n] * jac_n * phi_vol[n * nb + k];
      }
    }
  }

  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const double *jac_c = gkyl_array_cfetch(jac, loc);

    struct gkyl_gr_face_frame *frame = gkyl_array_fetch(face, loc);
    struct gkyl_dg_map_face *fmap = gkyl_array_fetch(face_map, loc);
    for (int d = 0; d < cdim; ++d) {
      const struct gkyl_dg_surf_geom *sg = gkyl_dg_geom_get_surf(dgg, d, iter.idx);
      int idx_l[GKYL_MAX_CDIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_l);
      idx_l[d] -= 1;
      bool has_lower = gkyl_range_contains_idx(range, idx_l);
      const double *jac_l = has_lower ? gkyl_array_cfetch(jac, gkyl_range_idx(range, idx_l)) : 0;
      for (int s = 0; s < nsn; ++s) {
        dg_metric_records_mapped_face(inp, &sg[s], &frame[d * nsn + s]);
        const double *phi_lo = &phi_surf[((d * 2 + 0) * nsn + s) * nb];
        const double *phi_up = &phi_surf[((d * 2 + 1) * nsn + s) * nb];
        double rjac = 1.0 / dg_metric_records_dot(nb, jac_c, phi_lo);
        fmap[d * nsn + s].rjac[1] = rjac;
        fmap[d * nsn + s].rjac[0] = has_lower ? 1.0 / dg_metric_records_dot(nb, jac_l, phi_up) :
                                                rjac;
        fmap[d * nsn + s].area = sg[s].area_elem;
        for (int side = 0; side < 2; ++side) {
          if (dg_metric_records_carries_sqrt_det(inp) &&
              !(fmap[d * nsn + s].rjac[side] > 0.0 && isfinite(fmap[d * nsn + s].rjac[side]))) {
            fmap[d * nsn + s].rjac[side] = 0.0;
          }
        }
      }
    }

    const struct gkyl_dg_vol_geom *vg = gkyl_dg_geom_get_vol(dgg, iter.idx);
    struct gkyl_gr_node_metric *metric = gkyl_array_fetch(vol, loc);
    struct gkyl_dg_map_vol *vmap = gkyl_array_fetch(vol_map, loc);
    for (int n = 0; n < nvn; ++n) {
      dg_metric_records_mapped_metric(inp, &vg[n], &metric[n]);
      double jac_n = vg[n].Jc * dg_metric_records_map_sqrt_det(inp, vg[n].x.x);
      for (int a = 0; a < 3; ++a) {
        for (int i = 0; i < 3; ++i) {
          vmap[n].jac_dual[a][i] = jac_n * vg[n].dual[a].x[i];
        }
      }
      vmap[n].rjac = 1.0 / dg_metric_records_dot(nb, jac_c, &phi_vol[n * nb]);
    }
  }

  // Derivatives of the basis functions along each direction at the volume nodes.
  double *dphi_vol = gkyl_malloc(sizeof(double[cdim * nvn * nb]));
  double *unit = gkyl_malloc(sizeof(double[nb]));
  for (int a = 0; a < cdim; ++a) {
    for (int n = 0; n < nvn; ++n) {
      for (int k = 0; k < nb; ++k) {
        for (int m = 0; m < nb; ++m) {
          unit[m] = m == k ? 1.0 : 0.0;
        }
        dphi_vol[(a * nvn + n) * nb + k] =
          basis->eval_grad_expand(a, &dgg->vol_ords[cdim * n], unit);
      }
    }
  }
  gkyl_free(unit);

  if (chart_src) {
    dg_metric_records_chart_source(
      inp, range, nsn, nvn, phi_vol, dphi_vol, phi_surf, face, vol_map, chart_src
    );
  }
  if (node_geom) {
    dg_metric_records_mapped_node_geom(inp, range, nvn, node_geom);
  }
  if (press_fac) {
    dg_metric_records_mapped_fluid_terms(
      inp, range, nsn, nvn, phi_vol, dphi_vol, phi_surf, face, vol_map, node_geom, press_fac
    );
  }

  gkyl_array_release(jac);
  gkyl_free(dphi_vol);
  gkyl_free(phi_surf);
  gkyl_free(phi_vol);
}

// The records array: the host array, or on the GPU a device copy of it (the host array is then
// released).
static struct gkyl_array *
dg_metric_records_to_dev(struct gkyl_array *arr_ho, bool use_gpu)
{
  if (!use_gpu) {
    return arr_ho;
  }
  struct gkyl_array *arr = gkyl_array_cu_dev_new(GKYL_USER, arr_ho->esznc, arr_ho->size);
  gkyl_array_copy(arr, arr_ho);
  gkyl_array_release(arr_ho);
  return arr;
}

// Records of the grid without a map from the node arrays of the input, in every cell of range.
static void
dg_metric_records_unmapped_nodes(
  const struct gkyl_dg_metric_records_inp *inp, const struct gkyl_range *range,
  const struct gkyl_wave_geom *wg, int nsn, int nvn, struct gkyl_array *face_ho,
  struct gkyl_array *vol_ho
)
{
  int cdim = inp->conf_basis->ndim;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const struct gkyl_wave_cell_geom *flat = gkyl_wave_geom_get(wg, iter.idx);

    struct gkyl_gr_face_frame *frame = gkyl_array_fetch(face_ho, loc);
    for (int dir = 0; dir < cdim; ++dir) {
      const double *lapse_n = gkyl_array_cfetch(dg_metric_records_surf_host(inp->lapse, dir), loc);
      const double *shift_n = gkyl_array_cfetch(dg_metric_records_surf_host(inp->shift, dir), loc);
      const double *h_ij_n = gkyl_array_cfetch(dg_metric_records_surf_host(inp->h_ij, dir), loc);
      for (int n = 0; n < nsn; ++n) {
        struct gkyl_gr_metric_point mp;
        dg_metric_records_metric_point(lapse_n, shift_n, h_ij_n, nsn, n, &mp);
        gkyl_gr_metric_point_face_frame(
          &mp, flat->norm[dir], flat->tau1[dir], flat->tau2[dir], &frame[dir * nsn + n]
        );
      }
    }

    const double *lapse_v = gkyl_array_cfetch(inp->lapse->nodal_arr_vol_host, loc);
    const double *shift_v = gkyl_array_cfetch(inp->shift->nodal_arr_vol_host, loc);
    const double *h_ij_v = gkyl_array_cfetch(inp->h_ij->nodal_arr_vol_host, loc);
    const double *h_ij_inv_v = gkyl_array_cfetch(inp->h_ij_inv->nodal_arr_vol_host, loc);
    const double *det_h_v = gkyl_array_cfetch(inp->det_h->nodal_arr_vol_host, loc);
    struct gkyl_gr_node_metric *metric = gkyl_array_fetch(vol_ho, loc);
    for (int n = 0; n < nvn; ++n) {
      metric[n].lapse = lapse_v[n];
      for (int i = 0; i < 3; ++i) {
        metric[n].shift[i] = shift_v[i * nvn + n];
      }
      for (int c = 0; c < 6; ++c) {
        metric[n].metric[c] = h_ij_v[c * nvn + n];
        metric[n].metric_inv[c] = h_ij_inv_v[c * nvn + n];
      }
      metric[n].sqrt_det = det_h_v[n];
    }
  }
}

// Metric point of node n of a cell from the samples of the metric function at its num_nodes nodes
// (value c of node n at n + num_nodes c).
static void
dg_metric_records_sample_point(
  const double *samples, int num_nodes, int n, struct gkyl_gr_metric_point *mp
)
{
  double vals[GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM];
  for (int c = 0; c < GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM; ++c) {
    vals[c] = samples[n + num_nodes * c];
  }
  memcpy(mp, vals, sizeof(*mp));
}

// Records of the grid without a map from the metric function at the physical positions of the
// nodes, in every cell of range: the frames of the surface nodes, and at the volume nodes the
// metric and the geometry of a solver at points (the metric with the gradient of the slab, and the
// frame of the coordinate directions).
static void
dg_metric_records_unmapped_sampled(
  const struct gkyl_dg_metric_records_inp *inp, const struct gkyl_range *range,
  const struct gkyl_wave_geom *wg, int nsn, int nvn, struct gkyl_array *face_ho,
  struct gkyl_array *vol_ho, struct gkyl_array *node_geom_ho, struct gkyl_array *face_val
)
{
  int cdim = inp->conf_basis->ndim;
  struct gkyl_dg_gr_maxwell_surf_and_vol_nodes *sampler =
    gkyl_dg_gr_maxwell_surf_and_vol_nodes_inew(&(struct gkyl_dg_gr_maxwell_surf_and_vol_nodes_inp){
      .polyorder = inp->conf_basis->poly_order,
      .grid = inp->grid,
      .basis = inp->conf_basis,
      .num_ret_vals = GKYL_GR_SPACETIME_EVAL_METRIC_POINT_NUM,
      .eval = inp->metric_func,
      .ctx = inp->metric_ctx,
      .c2p_func = inp->c2p_func,
      .c2p_func_ctx = inp->c2p_func_ctx,
    });
  struct gkyl_surf_and_vol_node_arrays *samples =
    gkyl_surf_and_vol_node_arrays_new(sampler, range->volume, false);
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_advance(sampler, 0.0, range, samples);

  // Triple of the coordinate directions, for the frames of the volume nodes.
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const struct gkyl_wave_cell_geom *flat = gkyl_wave_geom_get(wg, iter.idx);

    struct gkyl_gr_face_frame *frame = gkyl_array_fetch(face_ho, loc);
    for (int dir = 0; dir < cdim; ++dir) {
      const double *samples_d = gkyl_array_cfetch(dg_metric_records_surf_host(samples, dir), loc);
      for (int n = 0; n < nsn; ++n) {
        struct gkyl_gr_metric_point mp;
        dg_metric_records_sample_point(samples_d, nsn, n, &mp);
        gkyl_gr_metric_point_face_frame(
          &mp, flat->norm[dir], flat->tau1[dir], flat->tau2[dir], &frame[dir * nsn + n]
        );
        if (face_val) {
          // sqrt(gamma) and the lapse of the node; the determinant vanishes on an axis of a chart.
          double *val = gkyl_array_fetch(face_val, loc);
          const double(*g)[3] = mp.metric;
          double det = g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1]) -
                       g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0]) +
                       g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]);
          val[(dir * nsn + n) * 2] = sqrt(fmax(det, 0.0));
          val[(dir * nsn + n) * 2 + 1] = mp.lapse;
        }
      }
    }

    const double *samples_v = gkyl_array_cfetch(samples->nodal_arr_vol_host, loc);
    struct gkyl_gr_node_metric *metric = gkyl_array_fetch(vol_ho, loc);
    struct gkyl_gr_node_geom *node = gkyl_array_fetch(node_geom_ho, loc);
    for (int n = 0; n < nvn; ++n) {
      dg_metric_records_sample_point(samples_v, nvn, n, &node[n].metric);
      dg_metric_records_node_metric(&node[n].metric, &metric[n]);
      gkyl_gr_metric_point_slab(cdim, &node[n].metric);
      gkyl_gr_metric_point_face_frame(&node[n].metric, ex, ey, ez, &node[n].frame);
    }
  }
  gkyl_surf_and_vol_node_arrays_release(samples);
  gkyl_dg_gr_maxwell_surf_and_vol_nodes_release(sampler);
}

// Frames of the cell centers of range on the grid without a map: those of the metric function at
// the physical position of the center and the triple of the lower face of the cell in each
// direction.
static void
dg_metric_records_unmapped_center(
  const struct gkyl_dg_metric_records_inp *inp, const struct gkyl_range *range,
  const struct gkyl_wave_geom *wg, struct gkyl_array *center_ho
)
{
  int cdim = inp->conf_basis->ndim;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    double xc[GKYL_MAX_CDIM] = {0.0}, xp[GKYL_MAX_CDIM] = {0.0};
    gkyl_rect_grid_cell_center(inp->grid, iter.idx, xc);
    if (inp->c2p_func) {
      inp->c2p_func(xc, xp, inp->c2p_func_ctx);
    } else {
      gkyl_copy_double_arr(cdim, xc, xp);
    }
    struct gkyl_gr_metric_point mp;
    dg_metric_records_metric_at(inp, xp, &mp);
    const struct gkyl_wave_cell_geom *flat = gkyl_wave_geom_get(wg, iter.idx);
    struct gkyl_gr_face_frame *frame = gkyl_array_fetch(center_ho, gkyl_range_idx(range, iter.idx));
    for (int dir = 0; dir < cdim; ++dir) {
      gkyl_gr_metric_point_face_frame(
        &mp, flat->norm[dir], flat->tau1[dir], flat->tau2[dir], &frame[dir]
      );
    }
  }
}

// face_dens and press_fac (struct gkyl_dg_metric_records) of the cells of range, at polynomial
// order 1, from sqrt(gamma) and the lapse at the surface nodes of the lower faces (face_val: per
// cell, cdim blocks of nsn pairs) and the records of the volume nodes. The expansion of
// sqrt(gamma) of a cell takes its values at the volume nodes, so its trace at a surface node is
// trace_near times the value of the volume node next to the face plus trace_far times that of
// the other node of the line. The right side of the momentum of index i for a unit pressure at
// rest is, on basis function k,
//   (2 / (J_i dx_i)) [sum_n A(n) d_i phi_k(n) - sum_s (A(up, s) phi_k(up, s) - A(lo, s) phi_k(lo, s))],
// with A = alpha sqrt(gamma) at the volume nodes n and at the surface nodes s of the lower (lo)
// and upper (up) faces of direction i (unit weights), and g_i is the expansion with minus these
// coefficients at the volume nodes. A enters through its difference from its value at the first
// volume node, which the sums of a constant cancel exactly. The pressure factor is set in the
// cells that have an upper neighbor in range in every direction (0 in the others), and face_dens
// of a face without a cell below it in range takes the cell itself on both sides.
static void
dg_metric_records_fluid_terms(
  const struct gkyl_dg_metric_records_inp *inp, const struct gkyl_range *range, int nsn, int nvn,
  const struct gkyl_array *face_val, const struct gkyl_array *vol,
  const struct gkyl_array *node_geom, struct gkyl_array *face_dens, struct gkyl_array *press_fac
)
{
  const struct gkyl_basis *basis = inp->conf_basis;
  int cdim = basis->ndim, nb = basis->num_basis;
  assert(basis->poly_order == 1);
  const double *ords = gkyl_gauss_ordinates[2];
  const double trace_near = 0.5 * (1.0 + sqrt(3.0)), trace_far = 1.0 - trace_near;

  // Volume nodes: the tensor product of the nodes of each direction, the first direction
  // slowest; surface nodes of direction d: the same without d.
  int shape[GKYL_MAX_CDIM], shape_surf[GKYL_MAX_CDIM];
  for (int d = 0; d < GKYL_MAX_CDIM; ++d) {
    shape[d] = 2;
    shape_surf[d] = cdim > 1 ? 2 : 1;
  }
  struct gkyl_range vol_nodes, surf_nodes;
  gkyl_range_init_from_shape(&vol_nodes, cdim, shape);
  gkyl_range_init_from_shape(&surf_nodes, cdim > 1 ? cdim - 1 : 1, shape_surf);
  assert(vol_nodes.volume == nvn && surf_nodes.volume == nsn);

  // Basis functions and their derivatives at the volume nodes; basis functions at the surface
  // nodes of the lower (side 0) and upper (side 1) faces of each direction; and the volume nodes
  // of the line of each surface node, next to the lower face (0) and next to the upper face (1).
  double *phi_vol = gkyl_malloc(sizeof(double[nvn * nb]));
  double *dphi_vol = gkyl_malloc(sizeof(double[cdim * nvn * nb]));
  double *phi_surf = gkyl_malloc(sizeof(double[cdim * 2 * nsn * nb]));
  int *line = gkyl_malloc(sizeof(int[cdim * nsn * 2]));
  double *unit = gkyl_malloc(sizeof(double[nb]));
  struct gkyl_range_iter node_iter;
  gkyl_range_iter_init(&node_iter, &vol_nodes);
  while (gkyl_range_iter_next(&node_iter)) {
    long n = gkyl_range_idx(&vol_nodes, node_iter.idx);
    double eta[GKYL_MAX_CDIM];
    for (int k = 0; k < cdim; ++k) {
      eta[k] = ords[node_iter.idx[k]];
    }
    basis->eval(eta, &phi_vol[n * nb]);
    for (int a = 0; a < cdim; ++a) {
      for (int k = 0; k < nb; ++k) {
        for (int m = 0; m < nb; ++m) {
          unit[m] = m == k ? 1.0 : 0.0;
        }
        dphi_vol[(a * nvn + n) * nb + k] = basis->eval_grad_expand(a, eta, unit);
      }
    }
  }
  for (int d = 0; d < cdim; ++d) {
    gkyl_range_iter_init(&node_iter, &surf_nodes);
    while (gkyl_range_iter_next(&node_iter)) {
      long s = gkyl_range_idx(&surf_nodes, node_iter.idx);
      for (int side = 0; side < 2; ++side) {
        double eta[GKYL_MAX_CDIM];
        int idx_vol[GKYL_MAX_CDIM];
        for (int k = 0, count = 0; k < cdim; ++k) {
          eta[k] = k == d ? 2.0 * side - 1.0 : ords[node_iter.idx[count]];
          idx_vol[k] = k == d ? side : node_iter.idx[count];
          count += k == d ? 0 : 1;
        }
        basis->eval(eta, &phi_surf[((d * 2 + side) * nsn + s) * nb]);
        line[(d * nsn + s) * 2 + side] = (int)gkyl_range_idx(&vol_nodes, idx_vol);
      }
    }
  }
  gkyl_free(unit);

  double *rhs = gkyl_malloc(sizeof(double[nb]));
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(vol, loc);
    const struct gkyl_gr_node_geom *node = gkyl_array_cfetch(node_geom, loc);
    const double *val_lo = gkyl_array_cfetch(face_val, loc);
    double *dens = gkyl_array_fetch(face_dens, loc);
    double *pfac = gkyl_array_fetch(press_fac, loc);
    const double *jacob = inp->jacob_pos ? gkyl_array_cfetch(inp->jacob_pos, loc) : 0;

    bool has_upper = true;
    for (int d = 0; d < cdim; ++d) {
      has_upper = has_upper && iter.idx[d] < range->upper[d];
      int idx_nb[GKYL_MAX_CDIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_nb);
      idx_nb[d] -= 1;
      const struct gkyl_gr_node_metric *metric_l =
        gkyl_range_contains_idx(range, idx_nb) ?
          gkyl_array_cfetch(vol, gkyl_range_idx(range, idx_nb)) :
          0;
      for (int s = 0; s < nsn; ++s) {
        int n_lo = line[(d * nsn + s) * 2], n_up = line[(d * nsn + s) * 2 + 1];
        double rtrace_c =
          1.0 / (trace_near * metric[n_lo].sqrt_det + trace_far * metric[n_up].sqrt_det);
        double rtrace_l = metric_l ? 1.0 / (trace_near * metric_l[n_up].sqrt_det +
                                            trace_far * metric_l[n_lo].sqrt_det) :
                                     rtrace_c;
        double sqrt_det = val_lo[(d * nsn + s) * 2];
        dens[(d * nsn + s) * 2] = rtrace_l > 0.0 && isfinite(rtrace_l) ? sqrt_det * rtrace_l : 0.0;
        dens[(d * nsn + s) * 2 + 1] = rtrace_c > 0.0 && isfinite(rtrace_c) ? sqrt_det * rtrace_c :
                                                                             0.0;
      }
    }

    for (int m = 0; m < 3 * nvn; ++m) {
      pfac[m] = 0.0;
    }
    if (!has_upper) {
      continue;
    }
    double dens_ref = node[0].metric.lapse * metric[0].sqrt_det;
    for (int i = 0; i < cdim; ++i) {
      int idx_up[GKYL_MAX_CDIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_up);
      idx_up[i] += 1;
      const double *val_up = gkyl_array_cfetch(face_val, gkyl_range_idx(range, idx_up));
      double rdx = 2.0 / ((jacob ? jacob[2 * i] : 1.0) * inp->grid->dx[i]);
      for (int k = 0; k < nb; ++k) {
        rhs[k] = 0.0;
      }
      for (int n = 0; n < nvn; ++n) {
        double dens_n = node[n].metric.lapse * metric[n].sqrt_det - dens_ref;
        for (int k = 0; k < nb; ++k) {
          rhs[k] += dens_n * dphi_vol[(i * nvn + n) * nb + k];
        }
      }
      for (int s = 0; s < nsn; ++s) {
        double dens_lo = val_lo[(i * nsn + s) * 2] * val_lo[(i * nsn + s) * 2 + 1] - dens_ref;
        double dens_up = val_up[(i * nsn + s) * 2] * val_up[(i * nsn + s) * 2 + 1] - dens_ref;
        const double *phi_lo = &phi_surf[((i * 2 + 0) * nsn + s) * nb];
        const double *phi_up = &phi_surf[((i * 2 + 1) * nsn + s) * nb];
        for (int k = 0; k < nb; ++k) {
          rhs[k] -= dens_up * phi_up[k] - dens_lo * phi_lo[k];
        }
      }
      for (int n = 0; n < nvn; ++n) {
        // d_i (alpha sqrt(gamma)) / sqrt(gamma) at the node, as the source of the node has it:
        // alpha gamma^jk d_i gamma_jk / 2 + d_i alpha, with gamma^jk from the legs of the frame.
        const struct gkyl_gr_metric_point *mp = &node[n].metric;
        const struct gkyl_gr_face_frame *fr = &node[n].frame;
        double trace = 0.0;
        for (int j = 0; j < 3; ++j) {
          for (int k = 0; k < 3; ++k) {
            double inv =
              fr->norm[j] * fr->norm[k] + fr->tau1[j] * fr->tau1[k] + fr->tau2[j] * fr->tau2[k];
            trace += inv * mp->dmetric[i][j][k];
          }
        }
        double weak = -rdx * dg_metric_records_dot(nb, rhs, &phi_vol[n * nb]);
        pfac[3 * n + i] = weak / metric[n].sqrt_det - (0.5 * mp->lapse * trace + mp->dlapse[i]);
      }
    }
  }
  gkyl_free(rhs);
  gkyl_free(line);
  gkyl_free(phi_surf);
  gkyl_free(dphi_vol);
  gkyl_free(phi_vol);
}

// Records of the grid without a map: uniform, or from the node arrays or the metric function of
// the input in every cell of range, with the frames of the cell centers (center_ho, or 0); the
// terms of the map are those of one element (unit reciprocals of the Jacobian and areas, and
// J e^a_i the identity).
static void
dg_metric_records_unmapped(
  const struct gkyl_dg_metric_records_inp *inp, const struct gkyl_range *range, bool is_uniform,
  int nsn, int nvn, struct gkyl_array *face_ho, struct gkyl_array *vol_ho,
  struct gkyl_array *node_geom_ho, struct gkyl_array *center_ho, struct gkyl_array *face_map_ho,
  struct gkyl_array *vol_map_ho, struct gkyl_array *face_dens_ho, struct gkyl_array *press_fac_ho
)
{
  int cdim = inp->conf_basis->ndim;
  struct gkyl_dg_map_face *fmap = gkyl_array_fetch(face_map_ho, 0);
  for (int d = 0; d < cdim; ++d) {
    fmap[d] = dg_metric_records_unmapped_face;
  }
  struct gkyl_dg_map_vol *vmap = gkyl_array_fetch(vol_map_ho, 0);
  *vmap = dg_metric_records_unmapped_vol;

  // Triples of the faces in the Cartesian chart, as the finite-volume solvers build them.
  struct gkyl_range wg_range = *range;
  struct gkyl_wave_geom *wg = gkyl_wave_geom_new(inp->grid, &wg_range, 0, 0, false);

  if (is_uniform) {
    // Minkowski spacetime in the Cartesian chart: the triple of each direction, with lenr 1 and
    // no shift, on the faces and at the cell centers; the identity metric at the volume nodes.
    struct gkyl_gr_metric_point mp = {0};
    mp.lapse = 1.0;
    for (int i = 0; i < 3; ++i) {
      mp.metric[i][i] = 1.0;
    }
    const struct gkyl_wave_cell_geom *flat = gkyl_wave_geom_get(wg, range->lower);
    struct gkyl_gr_face_frame *frame = gkyl_array_fetch(face_ho, 0);
    for (int dir = 0; dir < cdim; ++dir) {
      gkyl_gr_metric_point_face_frame(
        &mp, flat->norm[dir], flat->tau1[dir], flat->tau2[dir], &frame[dir]
      );
    }
    if (center_ho) {
      struct gkyl_gr_face_frame *frame_c = gkyl_array_fetch(center_ho, 0);
      for (int dir = 0; dir < cdim; ++dir) {
        frame_c[dir] = frame[dir];
      }
    }
    struct gkyl_gr_node_metric *metric = gkyl_array_fetch(vol_ho, 0);
    *metric = dg_metric_records_flat;
  } else {
    if (node_geom_ho) {
      struct gkyl_array *face_val =
        face_dens_ho ? gkyl_array_new(GKYL_DOUBLE, cdim * nsn * 2, range->volume) : 0;
      dg_metric_records_unmapped_sampled(
        inp, range, wg, nsn, nvn, face_ho, vol_ho, node_geom_ho, face_val
      );
      if (face_dens_ho) {
        dg_metric_records_fluid_terms(
          inp, range, nsn, nvn, face_val, vol_ho, node_geom_ho, face_dens_ho, press_fac_ho
        );
        gkyl_array_release(face_val);
      }
    } else {
      dg_metric_records_unmapped_nodes(inp, range, wg, nsn, nvn, face_ho, vol_ho);
    }
    if (center_ho) {
      dg_metric_records_unmapped_center(inp, range, wg, center_ho);
    }
  }
  gkyl_wave_geom_release(wg);
}

struct gkyl_dg_metric_records *
gkyl_dg_metric_records_new(const struct gkyl_dg_metric_records_inp *inp)
{
  struct gkyl_dg_metric_records *rec = gkyl_malloc(sizeof(*rec));

  int cdim = inp->conf_basis->ndim;
  int poly_order = inp->conf_basis->poly_order;
  bool is_mapped = inp->dg_geom != 0;
  rec->cdim = cdim;
  rec->is_mapped = is_mapped;
  // Gauss-Legendre nodes per direction: those of the geometry on a mapped grid, p + 1 without a
  // map.
  int num_nodes_dir = is_mapped ? gkyl_range_shape(&inp->dg_geom->vol_quad_range, 0) :
                                  poly_order + 1;
  rec->num_surf_nodes = (int)pow(num_nodes_dir, cdim - 1);
  rec->num_vol_nodes = (int)pow(num_nodes_dir, cdim);

  bool has_nodes = inp->lapse != 0;
  assert(
    has_nodes ? inp->shift && inp->h_ij && inp->h_ij_inv && inp->det_h :
                !inp->shift && !inp->h_ij && !inp->h_ij_inv && !inp->det_h
  );
  assert(!(is_mapped && has_nodes));
  // The frames of the cell centers exist on a grid without a map, and with the node arrays they
  // take the metric function.
  assert(!inp->with_center || (!is_mapped && (!has_nodes || inp->metric_func)));
  bool is_uniform = !is_mapped && !has_nodes && !inp->metric_func;
  bool is_sampled = !is_mapped && !has_nodes && inp->metric_func;
  rec->stride = is_uniform ? 0 : 1;
  rec->num_face_rec = is_uniform ? 1 : rec->num_surf_nodes;
  rec->num_vol_rec = is_uniform ? 1 : rec->num_vol_nodes;
  long num_elem = is_uniform ? 1 : inp->range->volume;
  rec->map_stride = is_mapped ? 1 : 0;
  rec->num_face_map_rec = is_mapped ? rec->num_surf_nodes : 1;
  rec->num_vol_map_rec = is_mapped ? rec->num_vol_nodes : 1;
  long num_map_elem = is_mapped ? inp->range->volume : 1;

  struct gkyl_array *face_ho = gkyl_array_new(
    GKYL_USER, cdim * rec->num_face_rec * sizeof(struct gkyl_gr_face_frame), num_elem
  );
  struct gkyl_array *vol_ho =
    gkyl_array_new(GKYL_USER, rec->num_vol_rec * sizeof(struct gkyl_gr_node_metric), num_elem);
  struct gkyl_array *face_map_ho = gkyl_array_new(
    GKYL_USER, cdim * rec->num_face_map_rec * sizeof(struct gkyl_dg_map_face), num_map_elem
  );
  struct gkyl_array *vol_map_ho =
    gkyl_array_new(GKYL_USER, rec->num_vol_map_rec * sizeof(struct gkyl_dg_map_vol), num_map_elem);
  // The geometry of the volume nodes of a solver that works at points: from the metric function
  // on a grid without a map and without node arrays, and for a fluid whose state carries
  // sqrt(gamma) on a mapped grid.
  bool is_mapped_fluid = is_mapped && inp->with_fluid_terms;
  struct gkyl_array *node_geom_ho =
    is_sampled || is_mapped_fluid ?
      gkyl_array_new(GKYL_USER, rec->num_vol_rec * sizeof(struct gkyl_gr_node_geom), num_elem) :
      0;
  struct gkyl_array *center_ho =
    inp->with_center ?
      gkyl_array_new(GKYL_USER, cdim * sizeof(struct gkyl_gr_face_frame), num_elem) :
      0;
  // The terms of the map carry sqrt(det gamma_ij) on a mapped grid with a metric function.
  assert(!inp->map_with_sqrt_det || (is_mapped && inp->metric_func));
  struct gkyl_array *chart_src_ho =
    inp->map_with_sqrt_det ?
      gkyl_array_new(GKYL_USER, rec->num_vol_rec * sizeof(struct gkyl_dg_chart_source), num_elem) :
      0;
  // The terms of a fluid whose state carries sqrt(gamma) come from the metric function, on a grid
  // without a map (face_dens and press_fac) or on a mapped grid (press_fac; the reciprocals of the
  // terms of the map take the place of face_dens).
  assert(!inp->with_fluid_terms || is_sampled || (is_mapped && inp->metric_func));
  struct gkyl_array *face_dens_ho =
    inp->with_fluid_terms && !is_mapped ?
      gkyl_array_new(GKYL_DOUBLE, cdim * rec->num_face_rec * 2, num_elem) :
      0;
  struct gkyl_array *press_fac_ho =
    inp->with_fluid_terms ? gkyl_array_new(GKYL_DOUBLE, rec->num_vol_rec * 3, num_elem) : 0;

  if (is_mapped) {
    dg_metric_records_mapped(
      inp, inp->range, rec->num_surf_nodes, rec->num_vol_nodes, face_ho, vol_ho, face_map_ho,
      vol_map_ho, chart_src_ho, node_geom_ho, press_fac_ho
    );
  } else {
    dg_metric_records_unmapped(
      inp, inp->range, is_uniform, rec->num_surf_nodes, rec->num_vol_nodes, face_ho, vol_ho,
      node_geom_ho, center_ho, face_map_ho, vol_map_ho, face_dens_ho, press_fac_ho
    );
  }

  rec->face = dg_metric_records_to_dev(face_ho, inp->use_gpu);
  rec->vol = dg_metric_records_to_dev(vol_ho, inp->use_gpu);
  rec->face_map = dg_metric_records_to_dev(face_map_ho, inp->use_gpu);
  rec->vol_map = dg_metric_records_to_dev(vol_map_ho, inp->use_gpu);
  rec->node_geom = node_geom_ho ? dg_metric_records_to_dev(node_geom_ho, inp->use_gpu) : 0;
  rec->center = center_ho ? dg_metric_records_to_dev(center_ho, inp->use_gpu) : 0;
  rec->chart_src = chart_src_ho ? dg_metric_records_to_dev(chart_src_ho, inp->use_gpu) : 0;
  rec->face_dens = face_dens_ho ? dg_metric_records_to_dev(face_dens_ho, inp->use_gpu) : 0;
  rec->press_fac = press_fac_ho ? dg_metric_records_to_dev(press_fac_ho, inp->use_gpu) : 0;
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

#include <assert.h>
#include <float.h>
#include <math.h>

#include <gkyl_math.h>
#include <gkyl_vlasov_chart_geom.h>

void
gkyl_vlasov_chart_geom_map_eval(
  struct gkyl_vlasov_chart_geom_ctx *geom_ctx, const double *xn, struct gkyl_vec3 *x,
  struct gkyl_vec3 tang[3]
)
{
  assert(geom_ctx->mapc2p);
  const struct gkyl_rect_grid *grid = geom_ctx->map_grid;
  int ndim = grid->ndim;

  // Cell of the point and its reference coordinates in it.
  int idx[GKYL_MAX_CDIM];
  double center[GKYL_MAX_CDIM], eta[GKYL_MAX_CDIM];
  bool is_cell = geom_ctx->map_cell.is_set;
  for (int d = 0; d < ndim; ++d) {
    idx[d] = (int)floor((xn[d] - grid->lower[d]) / grid->dx[d]) + 1;
    is_cell = is_cell && idx[d] == geom_ctx->map_cell.idx[d];
  }
  if (!is_cell) {
    gkyl_dg_geom_map_cell_set(
      &geom_ctx->map_cell, grid, geom_ctx->mapc2p, geom_ctx->mapc2p_ctx, idx
    );
  }
  gkyl_rect_grid_cell_center(grid, idx, center);
  for (int d = 0; d < ndim; ++d) {
    eta[d] = 2.0 * (xn[d] - center[d]) / grid->dx[d];
  }
  gkyl_dg_geom_map_cell_eval(&geom_ctx->map_cell, grid, eta, x, tang);
}

// Metric of the context at the computational coordinates xn of a mapped grid, in the basis of the
// computational coordinates, without derivatives: the lapse, and the shift and the spatial metric
// of the chart taken through the tangent vectors of the cubic interpolant of the map,
// h_ij = t_i^k t_j^l gamma_kl and beta^k = beta^i t_i^k.
static void
chart_geom_mapped_metric_point(
  struct gkyl_vlasov_chart_geom_ctx *geom_ctx, double t, const double *xn,
  struct gkyl_gr_metric_point *mp
)
{
  struct gkyl_vec3 pos, tang[3];
  gkyl_vlasov_chart_geom_map_eval(geom_ctx, xn, &pos, tang);

  struct gkyl_gr_metric_point mp_chart;
  gkyl_chart_metric_point_dirs(&geom_ctx->chart_ctx, t, pos.x, &mp_chart);

  *mp = (struct gkyl_gr_metric_point){.lapse = mp_chart.lapse};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 3; ++k) {
        for (int l = 0; l < 3; ++l) {
          mp->metric[i][j] += tang[i].x[k] * mp_chart.metric[k][l] * tang[j].x[l];
        }
      }
    }
  }
  // Reciprocal vectors of the tangents: beta^i = beta^k (dual_i)_k.
  double jac = gkyl_vec3_triple(tang[0], tang[1], tang[2]);
  struct gkyl_vec3 dual[3] = {
    gkyl_vec3_cross(tang[1], tang[2]), gkyl_vec3_cross(tang[2], tang[0]),
    gkyl_vec3_cross(tang[0], tang[1])
  };
  for (int i = 0; i < 3; ++i) {
    for (int k = 0; k < 3; ++k) {
      mp->shift[i] += mp_chart.shift[k] * dual[i].x[k] / jac;
    }
  }
}

// Metric of the context at xn in the order of its directions, without the derivatives along the
// directions the grid does not carry.
static void
chart_geom_metric_point(
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx, double t, const double *xn,
  struct gkyl_gr_metric_point *mp
)
{
  if (geom_ctx->mapc2p) {
    // The cubic of the cell of the last point is kept in the context.
    chart_geom_mapped_metric_point((struct gkyl_vlasov_chart_geom_ctx *)geom_ctx, t, xn, mp);
    return;
  }
  gkyl_chart_metric_point_dirs(&geom_ctx->chart_ctx, t, xn, mp);
  gkyl_gr_metric_point_slab(geom_ctx->chart_ctx.ndim, mp);
}

void
gkyl_vlasov_chart_geom_eval_vierbein(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx = ctx;
  int vdim = geom_ctx->vdim;
  struct gkyl_gr_metric_point mp;
  chart_geom_metric_point(geom_ctx, t, xn, &mp);
  double vierb[3][3], vierb_inv[3][3];
  gkyl_gr_metric_point_triad(vdim, &mp, vierb, vierb_inv);
  for (int i = 0; i < vdim; ++i) {
    for (int a = 0; a < vdim; ++a) {
      fout[i * vdim + a] = vierb[i][a];
    }
  }
}

void
gkyl_vlasov_chart_geom_eval_vierbein_inv(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx = ctx;
  int vdim = geom_ctx->vdim;
  struct gkyl_gr_metric_point mp;
  chart_geom_metric_point(geom_ctx, t, xn, &mp);
  double vierb[3][3], vierb_inv[3][3];
  gkyl_gr_metric_point_triad(vdim, &mp, vierb, vierb_inv);
  for (int a = 0; a < vdim; ++a) {
    for (int i = 0; i < vdim; ++i) {
      fout[a * vdim + i] = vierb_inv[a][i];
    }
  }
}

void
gkyl_vlasov_chart_geom_eval_vierbein_gradient(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx = ctx;
  assert(!geom_ctx->mapc2p);
  int vdim = geom_ctx->vdim;
  struct gkyl_gr_metric_point mp;
  chart_geom_metric_point(geom_ctx, t, xn, &mp);
  double vierb[3][3], vierb_inv[3][3], dvierb[3][3][3];
  gkyl_gr_metric_point_triad(vdim, &mp, vierb, vierb_inv);
  gkyl_gr_metric_point_triad_grad(vdim, &mp, vierb, vierb_inv, dvierb);
  for (int k = 0; k < vdim; ++k) {
    for (int i = 0; i < vdim; ++i) {
      for (int a = 0; a < vdim; ++a) {
        fout[vdim * vdim * k + i * vdim + a] = dvierb[k][i][a];
      }
    }
  }
}

void
gkyl_vlasov_chart_geom_eval_triad_gr_hamil(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx = ctx;
  int cdim = geom_ctx->chart_ctx.ndim, vdim = geom_ctx->vdim;
  struct gkyl_gr_metric_point mp;
  chart_geom_metric_point(geom_ctx, t, xn, &mp);
  double vierb[3][3], vierb_inv[3][3];
  gkyl_gr_metric_point_triad(vdim, &mp, vierb, vierb_inv);
  double mom_sq = 0.0, mom_shift = 0.0;
  for (int a = 0; a < vdim; ++a) {
    double mom = xn[cdim + a], shift_leg = 0.0;
    for (int i = 0; i < vdim; ++i) {
      shift_leg += vierb[i][a] * mp.shift[i];
    }
    mom_sq += mom * mom;
    mom_shift += mom * shift_leg;
  }
  fout[0] = mp.lapse * sqrt(1.0 + mom_sq) - mom_shift;
}

void
gkyl_vlasov_chart_geom_eval_h_ij(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx = ctx;
  int vdim = geom_ctx->vdim;
  struct gkyl_gr_metric_point mp;
  chart_geom_metric_point(geom_ctx, t, xn, &mp);
  for (int i = 0, c = 0; i < vdim; ++i) {
    for (int j = i; j < vdim; ++j, ++c) {
      fout[c] = mp.metric[i][j];
    }
  }
}

void
gkyl_vlasov_chart_geom_eval_h_ij_inv(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx = ctx;
  int vdim = geom_ctx->vdim;
  struct gkyl_gr_metric_point mp;
  chart_geom_metric_point(geom_ctx, t, xn, &mp);
  double inv[3][3];
  gkyl_mat3_block_inv(vdim, mp.metric, inv);
  for (int i = 0, c = 0; i < vdim; ++i) {
    for (int j = i; j < vdim; ++j, ++c) {
      fout[c] = inv[i][j];
    }
  }
}

void
gkyl_vlasov_chart_geom_eval_sqrt_det_h(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx = ctx;
  struct gkyl_gr_metric_point mp;
  chart_geom_metric_point(geom_ctx, t, xn, &mp);
  double inv[3][3];
  fout[0] = sqrt(gkyl_mat3_block_inv(geom_ctx->vdim, mp.metric, inv));
}

// h^ij p_i p_j and beta^i p_i at a point of phase space, and the lapse.
static void
chart_geom_canonical_terms(
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx, double t, const double *xn, double *mom_sq,
  double *mom_shift, double *lapse
)
{
  int cdim = geom_ctx->chart_ctx.ndim, vdim = geom_ctx->vdim;
  struct gkyl_gr_metric_point mp;
  chart_geom_metric_point(geom_ctx, t, xn, &mp);
  double inv[3][3];
  gkyl_mat3_block_inv(vdim, mp.metric, inv);
  *mom_sq = *mom_shift = 0.0;
  for (int i = 0; i < vdim; ++i) {
    *mom_shift += mp.shift[i] * xn[cdim + i];
    for (int j = 0; j < vdim; ++j) {
      *mom_sq += inv[i][j] * xn[cdim + i] * xn[cdim + j];
    }
  }
  *lapse = mp.lapse;
}

void
gkyl_vlasov_chart_geom_eval_canonical_hamil(double t, const double *xn, double *fout, void *ctx)
{
  double mom_sq, mom_shift, lapse;
  chart_geom_canonical_terms(ctx, t, xn, &mom_sq, &mom_shift, &lapse);
  fout[0] = 0.5 * mom_sq - mom_shift;
}

void
gkyl_vlasov_chart_geom_eval_canonical_gr_hamil(double t, const double *xn, double *fout, void *ctx)
{
  double mom_sq, mom_shift, lapse;
  chart_geom_canonical_terms(ctx, t, xn, &mom_sq, &mom_shift, &lapse);
  fout[0] = lapse * sqrt(1.0 + mom_sq) - mom_shift;
}

void
gkyl_vlasov_chart_geom_eval_shift_cov(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx = ctx;
  int vdim = geom_ctx->vdim;
  struct gkyl_gr_metric_point mp;
  chart_geom_metric_point(geom_ctx, t, xn, &mp);
  for (int i = 0; i < vdim; ++i) {
    fout[i] = 0.0;
    for (int j = 0; j < vdim; ++j) {
      fout[i] += mp.metric[i][j] * mp.shift[j];
    }
  }
}

void
gkyl_vlasov_chart_geom_eval_shift_potential(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx = ctx;
  int vdim = geom_ctx->vdim;
  struct gkyl_gr_metric_point mp;
  chart_geom_metric_point(geom_ctx, t, xn, &mp);
  double shift_sq = 0.0;
  for (int i = 0; i < vdim; ++i) {
    for (int j = 0; j < vdim; ++j) {
      shift_sq += mp.metric[i][j] * mp.shift[i] * mp.shift[j];
    }
  }
  fout[0] = -0.5 * shift_sq;
}

double
gkyl_vlasov_chart_geom_shift_off_surface(
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx, double t, const double *xn
)
{
  struct gkyl_gr_metric_point mp;
  chart_geom_metric_point(geom_ctx, t, xn, &mp);
  double off = 0.0;
  for (int i = geom_ctx->vdim; i < 3; ++i) {
    off = fmax(off, fabs(mp.shift[i]) * sqrt(mp.metric[i][i]));
  }
  return off;
}

double
gkyl_vlasov_chart_geom_wall_mixing(
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx, int dir, double t, const double *xn
)
{
  int vdim = geom_ctx->vdim;
  struct gkyl_gr_metric_point mp;
  chart_geom_metric_point(geom_ctx, t, xn, &mp);
  double inv[3][3];
  gkyl_mat3_block_inv(vdim, mp.metric, inv);
  double mixing = 0.0, shift_sq = 0.0;
  for (int i = 0; i < vdim; ++i) {
    if (i != dir) {
      mixing = fmax(mixing, fabs(inv[dir][i]) / sqrt(inv[dir][dir] * inv[i][i]));
    }
    for (int j = 0; j < vdim; ++j) {
      shift_sq += mp.metric[i][j] * mp.shift[i] * mp.shift[j];
    }
  }
  // Cosine of the angle between the shift and the normal (zero without a shift).
  return fmax(mixing, fabs(mp.shift[dir]) / sqrt(inv[dir][dir] * shift_sq + DBL_MIN));
}

void
gkyl_vlasov_chart_geom_wall_point(
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx, bool is_triad, bool is_rel, double t,
  const double *xn, double mom_metric[3][3], double shift[3]
)
{
  int vdim = geom_ctx->vdim;
  struct gkyl_gr_metric_point mp;
  chart_geom_metric_point(geom_ctx, t, xn, &mp);
  double lapse = is_rel ? mp.lapse : 1.0;
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      mom_metric[a][b] = a == b ? 1.0 : 0.0;
    }
    shift[a] = 0.0;
  }
  if (is_triad) {
    double vierb[3][3], vierb_inv[3][3];
    gkyl_gr_metric_point_triad(vdim, &mp, vierb, vierb_inv);
    for (int a = 0; a < vdim; ++a) {
      for (int i = 0; i < vdim; ++i) {
        shift[a] += vierb[i][a] * mp.shift[i] / lapse;
      }
    }
  } else {
    double inv[3][3];
    gkyl_mat3_block_inv(vdim, mp.metric, inv);
    for (int i = 0; i < vdim; ++i) {
      for (int j = 0; j < vdim; ++j) {
        mom_metric[i][j] = inv[i][j];
      }
      shift[i] = mp.shift[i] / lapse;
    }
  }
}

double
gkyl_vlasov_chart_geom_triad_wall_mixing(
  const struct gkyl_vlasov_chart_geom_ctx *geom_ctx, int dir, double t, const double *xn
)
{
  int vdim = geom_ctx->vdim;
  struct gkyl_gr_metric_point mp;
  chart_geom_metric_point(geom_ctx, t, xn, &mp);
  double vierb[3][3], vierb_inv[3][3], inv[3][3];
  gkyl_gr_metric_point_triad(vdim, &mp, vierb, vierb_inv);
  gkyl_mat3_block_inv(vdim, mp.metric, inv);
  double mixing = 0.0;
  for (int i = 0; i < vdim; ++i) {
    if (i != dir) {
      mixing = fmax(mixing, fabs(vierb[i][dir]) * sqrt(inv[i][i]));
    }
  }
  return mixing;
}

// Metric of the species of a stationary context at xn, its triad and sqrt(h), the determinant of
// the triad.
static double
chart_geom_stationary_triad(
  const struct gkyl_vlasov_chart_geom_stationary_ctx *stat_ctx, double t, const double *xn,
  struct gkyl_gr_metric_point *mp, double vierb[3][3]
)
{
  double vierb_inv[3][3], sqrt_det = 1.0;
  chart_geom_metric_point(stat_ctx->geom_ctx, t, xn, mp);
  gkyl_gr_metric_point_triad(stat_ctx->geom_ctx->vdim, mp, vierb, vierb_inv);
  for (int i = 0; i < stat_ctx->geom_ctx->vdim; ++i) {
    sqrt_det *= vierb[i][i];
  }
  return sqrt_det;
}

void
gkyl_vlasov_chart_geom_eval_triad_gr_stationary_distf(
  double t, const double *xn, double *fout, void *ctx
)
{
  const struct gkyl_vlasov_chart_geom_stationary_ctx *stat_ctx = ctx;
  int cdim = stat_ctx->geom_ctx->chart_ctx.ndim, vdim = stat_ctx->geom_ctx->vdim;
  struct gkyl_gr_metric_point mp;
  double vierb[3][3], rot[3];
  double sqrt_det = chart_geom_stationary_triad(stat_ctx, t, xn, &mp, vierb);
  gkyl_gr_stationary_eval_rot(t, xn, rot, stat_ctx->stationary);

  // Per unit mass: H = alpha sqrt(1 + p_a p_a) - p_i beta^i and L = p_i psi^i, p_i = e_i^a p_a.
  double mom_sq = 0.0, mom_shift = 0.0, ang_mom = 0.0;
  for (int a = 0; a < vdim; ++a) {
    double mom = xn[cdim + a];
    mom_sq += mom * mom;
    for (int i = 0; i < vdim; ++i) {
      mom_shift += mom * vierb[i][a] * mp.shift[i];
      ang_mom += mom * vierb[i][a] * rot[i];
    }
  }
  double hamil = mp.lapse * sqrt(1.0 + mom_sq) - mom_shift;
  double mass = stat_ctx->mass;
  fout[0] = sqrt_det * pow(mass, vdim) *
            gkyl_gr_stationary_distf(stat_ctx->stationary, mass * hamil, mass * ang_mom);
}

void
gkyl_vlasov_chart_geom_eval_triad_gr_stationary_density(
  double t, const double *xn, double *fout, void *ctx
)
{
  const struct gkyl_vlasov_chart_geom_stationary_ctx *stat_ctx = ctx;
  struct gkyl_gr_metric_point mp;
  double vierb[3][3], lte[5];
  double sqrt_det = chart_geom_stationary_triad(stat_ctx, t, xn, &mp, vierb);
  gkyl_gr_stationary_eval_lte(t, xn, lte, stat_ctx->stationary);
  fout[0] = sqrt_det * lte[0];
}

void
gkyl_vlasov_chart_geom_eval_triad_gr_stationary_drift(
  double t, const double *xn, double *fout, void *ctx
)
{
  const struct gkyl_vlasov_chart_geom_stationary_ctx *stat_ctx = ctx;
  int vdim = stat_ctx->geom_ctx->vdim;
  struct gkyl_gr_metric_point mp;
  double vierb[3][3], lte[5];
  chart_geom_stationary_triad(stat_ctx, t, xn, &mp, vierb);
  gkyl_gr_stationary_eval_lte(t, xn, lte, stat_ctx->stationary);
  double vel_time = gkyl_gr_metric_point_four_vel_time(&mp, &lte[1]);
  for (int a = 0; a < vdim; ++a) {
    fout[a] = 0.0;
    for (int i = 0; i < vdim; ++i) {
      fout[a] += (lte[1 + i] + mp.shift[i] * vel_time) * vierb[i][a];
    }
  }
}

void
gkyl_vlasov_chart_geom_eval_triad_gr_stationary_temp(
  double t, const double *xn, double *fout, void *ctx
)
{
  const struct gkyl_vlasov_chart_geom_stationary_ctx *stat_ctx = ctx;
  double lte[5];
  gkyl_gr_stationary_eval_lte(t, xn, lte, stat_ctx->stationary);
  fout[0] = lte[4];
}

#include <math.h>

#include <gkyl_chart.h>

// Metric of the spacetime of the context in its chart at xn, in the order of the directions of
// the caller, with the coordinates the grid does not carry at their held or symmetry values.
static void
chart_eval_metric_point(double t, const double *xn, void *ctx, struct gkyl_gr_metric_point *mp)
{
  const struct gkyl_chart_metric_ctx *chart_ctx = ctx;
  gkyl_chart_metric_point_dirs(chart_ctx, t, xn, mp);
}

void
gkyl_chart_eval_lapse(double t, const double *xn, double *fout, void *ctx)
{
  struct gkyl_gr_metric_point mp;
  chart_eval_metric_point(t, xn, ctx, &mp);
  fout[0] = mp.lapse;
}

void
gkyl_chart_eval_shift(double t, const double *xn, double *fout, void *ctx)
{
  struct gkyl_gr_metric_point mp;
  chart_eval_metric_point(t, xn, ctx, &mp);
  for (int i = 0; i < 3; ++i) {
    fout[i] = mp.shift[i];
  }
}

void
gkyl_chart_eval_metric(double t, const double *xn, double *fout, void *ctx)
{
  struct gkyl_gr_metric_point mp;
  chart_eval_metric_point(t, xn, ctx, &mp);
  fout[0] = mp.metric[0][0];
  fout[1] = mp.metric[0][1];
  fout[2] = mp.metric[0][2];
  fout[3] = mp.metric[1][1];
  fout[4] = mp.metric[1][2];
  fout[5] = mp.metric[2][2];
}

void
gkyl_chart_eval_metric_inv(double t, const double *xn, double *fout, void *ctx)
{
  struct gkyl_gr_metric_point mp;
  chart_eval_metric_point(t, xn, ctx, &mp);
  double inv[3][3];
  gkyl_gr_metric_point_inv(&mp, inv);
  fout[0] = inv[0][0];
  fout[1] = inv[0][1];
  fout[2] = inv[0][2];
  fout[3] = inv[1][1];
  fout[4] = inv[1][2];
  fout[5] = inv[2][2];
}

void
gkyl_chart_eval_sqrt_det(double t, const double *xn, double *fout, void *ctx)
{
  struct gkyl_gr_metric_point mp;
  chart_eval_metric_point(t, xn, ctx, &mp);
  double inv[3][3];
  fout[0] = sqrt(gkyl_gr_metric_point_inv(&mp, inv));
}

void
gkyl_chart_eval_div_metric_inv(double t, const double *xn, double *fout, void *ctx)
{
  struct gkyl_gr_metric_point mp;
  chart_eval_metric_point(t, xn, ctx, &mp);
  gkyl_gr_metric_point_slab(((const struct gkyl_chart_metric_ctx *)ctx)->ndim, &mp);
  double inv[3][3];
  gkyl_gr_metric_point_inv(&mp, inv);

  // d_j gamma^ij = -gamma^ia (d_j gamma_ab) gamma^bj and
  // d_j ln sqrt(gamma) = gamma^ab (d_j gamma_ab)/2.
  for (int i = 0; i < 3; ++i) {
    fout[i] = 0.0;
    for (int j = 0; j < 3; ++j) {
      double dlog = 0.0, dinv = 0.0;
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          dlog += 0.5 * inv[a][b] * mp.dmetric[j][a][b];
          dinv -= inv[i][a] * mp.dmetric[j][a][b] * inv[b][j];
        }
      }
      fout[i] += dinv + inv[i][j] * dlog;
    }
  }
}

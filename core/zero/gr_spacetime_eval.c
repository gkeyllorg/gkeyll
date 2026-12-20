#include <math.h>
#include <string.h>

#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_spacetime_eval.h>

// Metric of the spacetime of the context at xn.
static void
gr_spacetime_eval_metric_point(
  double t, const double *xn, void *ctx, struct gkyl_gr_metric_point *metric_point
)
{
  const struct gkyl_gr_spacetime_eval_ctx *eval_ctx = ctx;
  double xc[3] = {0.0, 0.0, 0.0};
  for (int i = 0; i < eval_ctx->ndim; ++i) {
    xc[i] = xn[i];
  }
  gkyl_gr_spacetime_metric_point(eval_ctx->spacetime, t, xc[0], xc[1], xc[2], metric_point);
}

void
gkyl_gr_spacetime_eval_lapse(double t, const double *xn, double *fout, void *ctx)
{
  struct gkyl_gr_metric_point metric_point;
  gr_spacetime_eval_metric_point(t, xn, ctx, &metric_point);
  fout[0] = metric_point.lapse;
}

void
gkyl_gr_spacetime_eval_shift(double t, const double *xn, double *fout, void *ctx)
{
  struct gkyl_gr_metric_point metric_point;
  gr_spacetime_eval_metric_point(t, xn, ctx, &metric_point);
  for (int i = 0; i < 3; ++i) {
    fout[i] = metric_point.shift[i];
  }
}

void
gkyl_gr_spacetime_eval_metric(double t, const double *xn, double *fout, void *ctx)
{
  struct gkyl_gr_metric_point metric_point;
  gr_spacetime_eval_metric_point(t, xn, ctx, &metric_point);
  fout[0] = metric_point.metric[0][0];
  fout[1] = metric_point.metric[0][1];
  fout[2] = metric_point.metric[0][2];
  fout[3] = metric_point.metric[1][1];
  fout[4] = metric_point.metric[1][2];
  fout[5] = metric_point.metric[2][2];
}

void
gkyl_gr_spacetime_eval_metric_inv(double t, const double *xn, double *fout, void *ctx)
{
  struct gkyl_gr_metric_point metric_point;
  gr_spacetime_eval_metric_point(t, xn, ctx, &metric_point);
  double inv[3][3];
  gkyl_gr_metric_point_inv(&metric_point, inv);
  fout[0] = inv[0][0];
  fout[1] = inv[0][1];
  fout[2] = inv[0][2];
  fout[3] = inv[1][1];
  fout[4] = inv[1][2];
  fout[5] = inv[2][2];
}

void
gkyl_gr_spacetime_eval_sqrt_det(double t, const double *xn, double *fout, void *ctx)
{
  struct gkyl_gr_metric_point metric_point;
  gr_spacetime_eval_metric_point(t, xn, ctx, &metric_point);
  double inv[3][3];
  fout[0] = sqrt(gkyl_gr_metric_point_inv(&metric_point, inv));
}

void
gkyl_gr_spacetime_eval_div_metric_inv(double t, const double *xn, double *fout, void *ctx)
{
  struct gkyl_gr_metric_point metric_point;
  gr_spacetime_eval_metric_point(t, xn, ctx, &metric_point);
  gkyl_gr_metric_point_slab(((const struct gkyl_gr_spacetime_eval_ctx *)ctx)->ndim, &metric_point);
  double inv[3][3];
  gkyl_gr_metric_point_inv(&metric_point, inv);

  // d_j gamma^ij = -gamma^ia (d_j gamma_ab) gamma^bj and
  // d_j ln sqrt(gamma) = gamma^ab (d_j gamma_ab)/2.
  for (int i = 0; i < 3; ++i) {
    fout[i] = 0.0;
    for (int j = 0; j < 3; ++j) {
      double dlog = 0.0, dinv = 0.0;
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          dlog += 0.5 * inv[a][b] * metric_point.dmetric[j][a][b];
          dinv -= inv[i][a] * metric_point.dmetric[j][a][b] * inv[b][j];
        }
      }
      fout[i] += dinv + inv[i][j] * dlog;
    }
  }
}

void
gkyl_gr_spacetime_eval_metric_point(double t, const double *xn, double *fout, void *ctx)
{
  struct gkyl_gr_metric_point metric_point;
  gr_spacetime_eval_metric_point(t, xn, ctx, &metric_point);
  memcpy(fout, &metric_point, sizeof(metric_point));
}

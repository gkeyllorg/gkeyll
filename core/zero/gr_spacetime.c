#include <math.h>

#include <gkyl_alloc_flags_priv.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_math.h>

void
gkyl_gr_spacetime_point_spatial_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spatial_metric_tensor
)
{
  struct gkyl_gr_metric_point metric_point;
  spacetime->metric_point_func(spacetime, t, x, y, z, &metric_point);

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      (*spatial_metric_tensor)[i][j] = metric_point.metric[i][j];
    }
  }
}

void
gkyl_gr_spacetime_point_spacetime_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spacetime_metric_tensor
)
{
  struct gkyl_gr_metric_point metric_point;
  spacetime->metric_point_func(spacetime, t, x, y, z, &metric_point);

  (*spacetime_metric_tensor)[0][0] = -(metric_point.lapse * metric_point.lapse);
  for (int i = 0; i < 3; i++) {
    double cov_shift = 0.0;
    for (int j = 0; j < 3; j++) {
      cov_shift += metric_point.metric[i][j] * metric_point.shift[j];
      (*spacetime_metric_tensor)[i + 1][j + 1] = metric_point.metric[i][j];
    }
    (*spacetime_metric_tensor)[0][0] += cov_shift * metric_point.shift[i];
    (*spacetime_metric_tensor)[0][i + 1] = cov_shift;
    (*spacetime_metric_tensor)[i + 1][0] = cov_shift;
  }
}

void
gkyl_gr_spacetime_point_lapse_function(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *lapse_function
)
{
  struct gkyl_gr_metric_point metric_point;
  spacetime->metric_point_func(spacetime, t, x, y, z, &metric_point);

  *lapse_function = metric_point.lapse;
}

void
gkyl_gr_spacetime_point_shift_vector(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double **shift_vector
)
{
  struct gkyl_gr_metric_point metric_point;
  spacetime->metric_point_func(spacetime, t, x, y, z, &metric_point);

  for (int i = 0; i < 3; i++) {
    (*shift_vector)[i] = metric_point.shift[i];
  }
}

void
gkyl_gr_spacetime_spatial_inv_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spatial_inv_metric_tensor
)
{
  double metric[3][3], inv[3][3];
  double *metric_rows[3] = {metric[0], metric[1], metric[2]};
  double **metric_ptr = metric_rows;
  spacetime->spatial_metric_tensor_func(spacetime, t, x, y, z, &metric_ptr);

  gkyl_mat3_block_inv(3, metric, inv);
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      (*spatial_inv_metric_tensor)[i][j] = inv[i][j];
    }
  }
}

void
gkyl_gr_spacetime_spacetime_inv_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spacetime_inv_metric_tensor
)
{
  double inv[3][3], shift[3], lapse;
  double *inv_rows[3] = {inv[0], inv[1], inv[2]};
  double **inv_ptr = inv_rows;
  double *shift_ptr = shift;
  spacetime->spatial_inv_metric_tensor_func(spacetime, t, x, y, z, &inv_ptr);
  spacetime->lapse_function_func(spacetime, t, x, y, z, &lapse);
  spacetime->shift_vector_func(spacetime, t, x, y, z, &shift_ptr);

  (*spacetime_inv_metric_tensor)[0][0] = -1.0 / (lapse * lapse);
  for (int i = 0; i < 3; i++) {
    (*spacetime_inv_metric_tensor)[0][i + 1] = shift[i] / (lapse * lapse);
    (*spacetime_inv_metric_tensor)[i + 1][0] = shift[i] / (lapse * lapse);

    for (int j = 0; j < 3; j++) {
      (*spacetime_inv_metric_tensor)[i + 1][j + 1] =
        inv[i][j] - (shift[i] * shift[j]) / (lapse * lapse);
    }
  }
}

void
gkyl_gr_spacetime_spatial_metric_det(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *spatial_metric_det
)
{
  double metric[3][3];
  double *metric_rows[3] = {metric[0], metric[1], metric[2]};
  double **metric_ptr = metric_rows;
  spacetime->spatial_metric_tensor_func(spacetime, t, x, y, z, &metric_ptr);

  *spatial_metric_det =
    (metric[0][0] * ((metric[1][1] * metric[2][2]) - (metric[2][1] * metric[1][2]))) -
    (metric[0][1] * ((metric[1][0] * metric[2][2]) - (metric[1][2] * metric[2][0]))) +
    (metric[0][2] * ((metric[1][0] * metric[2][1]) - (metric[1][1] * metric[2][0])));
}

void
gkyl_gr_spacetime_spacetime_metric_det(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *spacetime_metric_det
)
{
  double spatial_metric_det, lapse;
  spacetime->spatial_metric_det_func(spacetime, t, x, y, z, &spatial_metric_det);
  spacetime->lapse_function_func(spacetime, t, x, y, z, &lapse);

  *spacetime_metric_det = -(lapse * lapse) * spatial_metric_det;
}

void
gkyl_gr_spacetime_zero_shift_vector(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double **shift_vector
)
{
  for (int i = 0; i < 3; i++) {
    (*shift_vector)[i] = 0.0;
  }
}

void
gkyl_gr_spacetime_zero_extrinsic_curvature_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double ***extrinsic_curvature_tensor
)
{
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      (*extrinsic_curvature_tensor)[i][j] = 0.0;
    }
  }
}

void
gkyl_gr_spacetime_extrinsic_curvature_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double ***extrinsic_curvature_tensor
)
{
  double lapse, shift[3], metric[3][3], shift_der[3][3], christoffel[3][3][3];
  double *shift_ptr = shift;
  double *metric_rows[3], *shift_der_rows[3], *christoffel_rows[3][3], **christoffel_planes[3];
  for (int i = 0; i < 3; i++) {
    metric_rows[i] = metric[i];
    shift_der_rows[i] = shift_der[i];
    christoffel_planes[i] = christoffel_rows[i];
    for (int j = 0; j < 3; j++) {
      christoffel_rows[i][j] = christoffel[i][j];
    }
  }
  double **metric_ptr = metric_rows, **shift_der_ptr = shift_der_rows;
  double ***christoffel_ptr = christoffel_planes;

  spacetime->lapse_function_func(spacetime, t, x, y, z, &lapse);
  spacetime->shift_vector_func(spacetime, t, x, y, z, &shift_ptr);
  spacetime->spatial_metric_tensor_func(spacetime, t, x, y, z, &metric_ptr);
  spacetime->shift_vector_der_func(spacetime, t, x, y, z, dx, dy, dz, &shift_der_ptr);
  spacetime->spatial_christoffel_func(spacetime, t, x, y, z, dx, dy, dz, &christoffel_ptr);

  // D_i beta^j, then D_i beta_j.
  double shift_cov_der[3][3], shift_lower_cov_der[3][3];
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      shift_cov_der[i][j] = shift_der[i][j];
      for (int k = 0; k < 3; k++) {
        shift_cov_der[i][j] += christoffel[j][i][k] * shift[k];
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      shift_lower_cov_der[i][j] = 0.0;
      for (int k = 0; k < 3; k++) {
        shift_lower_cov_der[i][j] += metric[j][k] * shift_cov_der[i][k];
      }
    }
  }

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      (*extrinsic_curvature_tensor)[i][j] =
        -(1.0 / (2.0 * lapse)) * (shift_lower_cov_der[j][i] + shift_lower_cov_der[i][j]);
    }
  }
}

void
gkyl_gr_spacetime_conformal_factor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *conformal_factor
)
{
  double spatial_metric_det;
  spacetime->spatial_metric_det_func(spacetime, t, x, y, z, &spatial_metric_det);

  *conformal_factor = pow(spatial_metric_det, 1.0 / 12.0);
}

void
gkyl_gr_spacetime_bssn_conformal_factor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *bssn_conformal_factor
)
{
  double spatial_metric_det;
  spacetime->spatial_metric_det_func(spacetime, t, x, y, z, &spatial_metric_det);

  *bssn_conformal_factor = 1.0 / pow(spatial_metric_det, 1.0 / 6.0);
}

bool
gkyl_gr_spacetime_is_cu_dev(const struct gkyl_gr_spacetime *spacetime)
{
  return GKYL_IS_CU_ALLOC(spacetime->flags);
}

struct gkyl_gr_spacetime *
gkyl_gr_spacetime_acquire(const struct gkyl_gr_spacetime *spacetime)
{
  gkyl_ref_count_inc(&spacetime->ref_count);

  return (struct gkyl_gr_spacetime *)spacetime;
}

void
gkyl_gr_spacetime_release(const struct gkyl_gr_spacetime *spacetime)
{
  gkyl_ref_count_dec(&spacetime->ref_count);
}
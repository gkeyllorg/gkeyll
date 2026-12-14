#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_gr_schwarzschild.h>
#include <gkyl_gr_spacetime_diff.h>

// Radius r from the hole and the unit radial covector n_i = X^i / r, with (X, Y, Z) the position
// relative to the hole.
static double
schwarzschild_radial(
  const struct gkyl_gr_spacetime *spacetime, const double x, const double y, const double z,
  double *normal
)
{
  const struct gr_schwarzschild *schwarzschild =
    container_of(spacetime, struct gr_schwarzschild, spacetime);
  double pos[3] = {x - schwarzschild->pos_x, y - schwarzschild->pos_y, z - schwarzschild->pos_z};
  double rad = sqrt((pos[0] * pos[0]) + (pos[1] * pos[1]) + (pos[2] * pos[2]));
  for (int i = 0; i < 3; i++) {
    normal[i] = pos[i] / rad;
  }
  return rad;
}

static void
schwarzschild_spatial_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spatial_metric_tensor
)
{
  const struct gr_schwarzschild *schwarzschild =
    container_of(spacetime, struct gr_schwarzschild, spacetime);
  double normal[3];
  double rad = schwarzschild_radial(spacetime, x, y, z, normal);
  double radial = (2.0 * schwarzschild->mass) / (rad - (2.0 * schwarzschild->mass));

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      (*spatial_metric_tensor)[i][j] = (i == j ? 1.0 : 0.0) + (radial * normal[i] * normal[j]);
    }
  }
}

static void
schwarzschild_spacetime_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spacetime_metric_tensor
)
{
  double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; i++) {
    spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
  }
  schwarzschild_spatial_metric_tensor(spacetime, t, x, y, z, &spatial_metric);
  double lapse_function;
  spacetime->lapse_function_func(spacetime, t, x, y, z, &lapse_function);

  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      (*spacetime_metric_tensor)[i][j] = 0.0;
    }
  }
  (*spacetime_metric_tensor)[0][0] = -(lapse_function * lapse_function);
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      (*spacetime_metric_tensor)[i + 1][j + 1] = spatial_metric[i][j];
    }
  }

  for (int i = 0; i < 3; i++) {
    gkyl_free(spatial_metric[i]);
  }
  gkyl_free(spatial_metric);
}

static void
schwarzschild_spatial_inv_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spatial_inv_metric_tensor
)
{
  double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; i++) {
    spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
  }

  schwarzschild_spatial_metric_tensor(spacetime, t, x, y, z, &spatial_metric);
  double spatial_metric_det =
    (spatial_metric[0][0] * ((spatial_metric[1][1] * spatial_metric[2][2]) -
                             (spatial_metric[2][1] * spatial_metric[1][2]))) -
    (spatial_metric[0][1] * ((spatial_metric[1][0] * spatial_metric[2][2]) -
                             (spatial_metric[1][2] * spatial_metric[2][0]))) +
    (spatial_metric[0][2] * ((spatial_metric[1][0] * spatial_metric[2][1]) -
                             (spatial_metric[1][1] * spatial_metric[2][0])));

  double trace = 0.0;
  for (int i = 0; i < 3; i++) {
    trace += spatial_metric[i][i];
  }

  double **spatial_metric_sq = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; i++) {
    spatial_metric_sq[i] = gkyl_malloc(sizeof(double[3]));
  }

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      spatial_metric_sq[i][j] = 0.0;
    }
  }

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 3; k++) {
        spatial_metric_sq[i][j] += spatial_metric[i][k] * spatial_metric[k][j];
      }
    }
  }

  double sq_trace = 0.0;
  for (int i = 0; i < 3; i++) {
    sq_trace += spatial_metric_sq[i][i];
  }

  double **euclidean_metric = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; i++) {
    euclidean_metric[i] = gkyl_malloc(sizeof(double[3]));
  }

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      if (i == j) {
        euclidean_metric[i][j] = 1.0;
      } else {
        euclidean_metric[i][j] = 0.0;
      }
    }
  }

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      (*spatial_inv_metric_tensor)[i][j] =
        (1.0 / spatial_metric_det) *
        ((0.5 * ((trace * trace) - sq_trace) * euclidean_metric[i][j]) -
         (trace * spatial_metric[i][j]) + spatial_metric_sq[i][j]);
    }
  }

  for (int i = 0; i < 3; i++) {
    gkyl_free(spatial_metric[i]);
    gkyl_free(spatial_metric_sq[i]);
    gkyl_free(euclidean_metric[i]);
  }
  gkyl_free(spatial_metric);
  gkyl_free(spatial_metric_sq);
  gkyl_free(euclidean_metric);
}

static void
schwarzschild_spacetime_inv_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spacetime_inv_metric_tensor
)
{
  double **inv_spatial_metric = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; i++) {
    inv_spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
  }

  schwarzschild_spatial_inv_metric_tensor(spacetime, t, x, y, z, &inv_spatial_metric);

  double lapse_function;
  double *shift_vector = gkyl_malloc(sizeof(double[3]));
  schwarzschild_lapse_function(spacetime, t, x, y, z, &lapse_function);
  schwarzschild_shift_vector(spacetime, t, x, y, z, &shift_vector);

  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      (*spacetime_inv_metric_tensor)[i][j] = 0.0;
    }
  }

  (*spacetime_inv_metric_tensor)[0][0] = -1.0 / (lapse_function * lapse_function);
  for (int i = 0; i < 3; i++) {
    (*spacetime_inv_metric_tensor)[0][i + 1] = shift_vector[i] / (lapse_function * lapse_function);
    (*spacetime_inv_metric_tensor)[i + 1][0] = shift_vector[i] / (lapse_function * lapse_function);

    for (int j = 0; j < 3; j++) {
      (*spacetime_inv_metric_tensor)[i + 1][j + 1] =
        inv_spatial_metric[i][j] -
        (shift_vector[i] * shift_vector[j]) / (lapse_function * lapse_function);
    }
  }

  for (int i = 0; i < 3; i++) {
    gkyl_free(inv_spatial_metric[i]);
  }
  gkyl_free(inv_spatial_metric);
  gkyl_free(shift_vector);
}

static void
schwarzschild_spatial_metric_det(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *spatial_metric_det
)
{
  double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
  for (int i = 0; i < 3; i++) {
    spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
  }

  schwarzschild_spatial_metric_tensor(spacetime, t, x, y, z, &spatial_metric);

  *spatial_metric_det = (spatial_metric[0][0] * ((spatial_metric[1][1] * spatial_metric[2][2]) -
                                                 (spatial_metric[2][1] * spatial_metric[1][2]))) -
                        (spatial_metric[0][1] * ((spatial_metric[1][0] * spatial_metric[2][2]) -
                                                 (spatial_metric[1][2] * spatial_metric[2][0]))) +
                        (spatial_metric[0][2] * ((spatial_metric[1][0] * spatial_metric[2][1]) -
                                                 (spatial_metric[1][1] * spatial_metric[2][0])));

  for (int i = 0; i < 3; i++) {
    gkyl_free(spatial_metric[i]);
  }
  gkyl_free(spatial_metric);
}

static void
schwarzschild_spacetime_metric_det(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *spacetime_metric_det
)
{
  double spatial_metric_det;
  double lapse_function;
  schwarzschild_spatial_metric_det(spacetime, t, x, y, z, &spatial_metric_det);
  schwarzschild_lapse_function(spacetime, t, x, y, z, &lapse_function);

  *spacetime_metric_det = -(lapse_function * lapse_function) * spatial_metric_det;
}

static void
schwarzschild_spatial_metric_tensor_der(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double ****spatial_metric_tensor_der
)
{
  gkyl_gr_spatial_metric_tensor_diff(spacetime, t, x, y, z, dx, dy, dz, spatial_metric_tensor_der);
}

static void
schwarzschild_spacetime_metric_tensor_der(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double ****spacetime_metric_tensor_der
)
{
  gkyl_gr_spacetime_metric_tensor_diff(
    spacetime, t, x, y, z, dt, dx, dy, dz, spacetime_metric_tensor_der
  );
}

static void
schwarzschild_lapse_function(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *lapse_function
)
{
  const struct gr_schwarzschild *schwarzschild =
    container_of(spacetime, struct gr_schwarzschild, spacetime);
  double normal[3];
  double rad = schwarzschild_radial(spacetime, x, y, z, normal);

  *lapse_function = sqrt(1.0 - ((2.0 * schwarzschild->mass) / rad));
}

static void
schwarzschild_shift_vector(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double **shift_vector
)
{
  for (int i = 0; i < 3; i++) {
    (*shift_vector)[i] = 0.0;
  }
}

static void
schwarzschild_lapse_function_der(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double **lapse_function_der
)
{
  gkyl_gr_lapse_function_diff(spacetime, t, x, y, z, dx, dy, dz, lapse_function_der);
}

static void
schwarzschild_shift_vector_der(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ***shift_vector_der
)
{
  gkyl_gr_shift_vector_diff(spacetime, t, x, y, z, dx, dy, dz, shift_vector_der);
}

static void
schwarzschild_spatial_christoffel(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ****spatial_christoffel
)
{
  gkyl_gr_spatial_christoffel_fd(spacetime, t, x, y, z, dx, dy, dz, spatial_christoffel);
}

static void
schwarzschild_spacetime_christoffel(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double ****spacetime_christoffel
)
{
  gkyl_gr_spacetime_christoffel_fd(spacetime, t, x, y, z, dt, dx, dy, dz, spacetime_christoffel);
}

static void
schwarzschild_spatial_riemann_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double *****spatial_riemann_tensor
)
{
  gkyl_gr_spatial_riemann_tensor_fd(spacetime, t, x, y, z, dx, dy, dz, spatial_riemann_tensor);
}

static void
schwarzschild_spacetime_riemann_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double *****spacetime_riemann_tensor
)
{
  gkyl_gr_spacetime_riemann_tensor_fd(
    spacetime, t, x, y, z, dt, dx, dy, dz, spacetime_riemann_tensor
  );
}

static void
schwarzschild_spatial_ricci_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ***spatial_ricci_tensor
)
{
  gkyl_gr_spatial_ricci_tensor_fd(spacetime, t, x, y, z, dx, dy, dz, spatial_ricci_tensor);
}

static void
schwarzschild_spacetime_ricci_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double ***spacetime_ricci_tensor
)
{
  gkyl_gr_spacetime_ricci_tensor_fd(spacetime, t, x, y, z, dt, dx, dy, dz, spacetime_ricci_tensor);
}

static void
schwarzschild_spatial_ricci_scalar(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double *spatial_ricci_scalar
)
{
  gkyl_gr_spatial_ricci_scalar_fd(spacetime, t, x, y, z, dx, dy, dz, spatial_ricci_scalar);
}

static void
schwarzschild_spacetime_ricci_scalar(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double *spacetime_ricci_scalar
)
{
  gkyl_gr_spacetime_ricci_scalar_fd(spacetime, t, x, y, z, dt, dx, dy, dz, spacetime_ricci_scalar);
}

static void
schwarzschild_spatial_weyl_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double *****spatial_weyl_tensor
)
{
  gkyl_gr_spatial_weyl_tensor_fd(spacetime, t, x, y, z, dx, dy, dz, spatial_weyl_tensor);
}

static void
schwarzschild_spacetime_weyl_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double *****spacetime_weyl_tensor
)
{
  gkyl_gr_spacetime_weyl_tensor_fd(spacetime, t, x, y, z, dt, dx, dy, dz, spacetime_weyl_tensor);
}

static void
schwarzschild_extrinsic_curvature_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double ***extrinsic_curvature_tensor
)
{
  // A static metric without a shift: the slices of constant time have no extrinsic curvature.
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      (*extrinsic_curvature_tensor)[i][j] = 0.0;
    }
  }
}

static void
schwarzschild_conformal_factor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *conformal_factor
)
{
  double spatial_metric_det;
  schwarzschild_spatial_metric_det(spacetime, t, x, y, z, &spatial_metric_det);

  *conformal_factor = pow(spatial_metric_det, 1.0 / 12.0);
}

static void
schwarzschild_bssn_conformal_factor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *bssn_conformal_factor
)
{
  double spatial_metric_det;
  schwarzschild_spatial_metric_det(spacetime, t, x, y, z, &spatial_metric_det);

  *bssn_conformal_factor = 1.0 / pow(spatial_metric_det, 1.0 / 6.0);
}

static void
schwarzschild_conformal_factor_der(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double **conformal_factor_der
)
{
  gkyl_gr_conformal_factor_diff(spacetime, t, x, y, z, dx, dy, dz, conformal_factor_der);
}

static void
schwarzschild_bssn_conformal_factor_der(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double **bssn_conformal_factor_der
)
{
  gkyl_gr_bssn_conformal_factor_diff(spacetime, t, x, y, z, dx, dy, dz, bssn_conformal_factor_der);
}

static void
schwarzschild_conformal_factor_der2(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ***conformal_factor_der2
)
{
  gkyl_gr_conformal_factor_diff2(spacetime, t, x, y, z, dx, dy, dz, conformal_factor_der2);
}

static void
schwarzschild_bssn_conformal_factor_der2(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double ***bssn_conformal_factor_der2
)
{
  gkyl_gr_bssn_conformal_factor_diff2(spacetime, t, x, y, z, dx, dy, dz, bssn_conformal_factor_der2);
}

static void
schwarzschild_excision_region(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, bool *in_excision_region
)
{
  const struct gr_schwarzschild *schwarzschild =
    container_of(spacetime, struct gr_schwarzschild, spacetime);
  double normal[3];
  double rad = schwarzschild_radial(spacetime, x, y, z, normal);

  // The coordinates are singular on the horizon r = 2 M and cover its exterior only.
  *in_excision_region = rad <= 2.0 * schwarzschild->mass;
}

// Schwarzschild coordinates in Cartesian-like form: with f = 1 - 2 M / r and n_i = X^i / r,
// alpha = sqrt(f), beta^i = 0 and gamma_ij = delta_ij + (1 / f - 1) n_i n_j, which is
// dr^2 / f + r^2 (dtheta^2 + sin^2(theta) dphi^2) in the spherical coordinates of (X, Y, Z).
// Derivatives are analytic: d_k r = n_k and d_k n_i = (delta_ki - n_k n_i) / r.
static void
schwarzschild_metric_point(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, struct gkyl_gr_metric_point *metric_point
)
{
  const struct gr_schwarzschild *schwarzschild =
    container_of(spacetime, struct gr_schwarzschild, spacetime);
  double mass = schwarzschild->mass;
  double normal[3];
  double rad = schwarzschild_radial(spacetime, x, y, z, normal);

  double lapse = sqrt(1.0 - ((2.0 * mass) / rad));
  // 1 / f - 1 and its derivative along r.
  double radial = (2.0 * mass) / (rad - (2.0 * mass));
  double dradial = -(2.0 * mass) / ((rad - (2.0 * mass)) * (rad - (2.0 * mass)));

  metric_point->lapse = lapse;
  for (int i = 0; i < 3; i++) {
    metric_point->shift[i] = 0.0;
    // Upper triangle, mirrored, so the metric is symmetric to the last bit.
    for (int j = i; j < 3; j++) {
      metric_point->metric[i][j] = (i == j ? 1.0 : 0.0) + (radial * normal[i] * normal[j]);
      metric_point->metric[j][i] = metric_point->metric[i][j];
    }
  }
  for (int k = 0; k < 3; k++) {
    metric_point->dlapse[k] = (mass / (rad * rad * lapse)) * normal[k];
    for (int i = 0; i < 3; i++) {
      metric_point->dshift[k][i] = 0.0;
      for (int j = i; j < 3; j++) {
        double dnormal_i = ((k == i ? 1.0 : 0.0) - (normal[k] * normal[i])) / rad;
        double dnormal_j = ((k == j ? 1.0 : 0.0) - (normal[k] * normal[j])) / rad;
        metric_point->dmetric[k][i][j] =
          (dradial * normal[k] * normal[i] * normal[j]) +
          (radial * ((dnormal_i * normal[j]) + (normal[i] * dnormal_j)));
        metric_point->dmetric[k][j][i] = metric_point->dmetric[k][i][j];
      }
    }
  }
}

void
gkyl_gr_schwarzschild_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_gr_spacetime *base = container_of(ref, struct gkyl_gr_spacetime, ref_count);

  if (gkyl_gr_spacetime_is_cu_dev(base)) {
    // Free inner on_dev object.
    struct gr_schwarzschild *gr_schwarzschild =
      container_of(base->on_dev, struct gr_schwarzschild, spacetime);
    gkyl_cu_free(gr_schwarzschild);
  }

  struct gr_schwarzschild *gr_schwarzschild =
    container_of(base, struct gr_schwarzschild, spacetime);
  gkyl_free(gr_schwarzschild);
}

struct gkyl_gr_spacetime *
gkyl_gr_schwarzschild_new(bool use_gpu, double mass, double pos_x, double pos_y, double pos_z)
{
  return gkyl_gr_schwarzschild_inew(&(struct gkyl_gr_schwarzschild_inp){
    .use_gpu = use_gpu,
    .mass = mass,
    .pos_x = pos_x,
    .pos_y = pos_y,
    .pos_z = pos_z,
  });
}

struct gkyl_gr_spacetime *
gkyl_gr_schwarzschild_inew(const struct gkyl_gr_schwarzschild_inp *inp)
{
  struct gr_schwarzschild *gr_schwarzschild = gkyl_malloc(sizeof(struct gr_schwarzschild));

  gr_schwarzschild->mass = inp->mass;

  gr_schwarzschild->pos_x = inp->pos_x;
  gr_schwarzschild->pos_y = inp->pos_y;
  gr_schwarzschild->pos_z = inp->pos_z;

  gr_schwarzschild->spacetime.spatial_metric_tensor_func = schwarzschild_spatial_metric_tensor;
  gr_schwarzschild->spacetime.spacetime_metric_tensor_func = schwarzschild_spacetime_metric_tensor;

  gr_schwarzschild->spacetime.spatial_inv_metric_tensor_func =
    schwarzschild_spatial_inv_metric_tensor;
  gr_schwarzschild->spacetime.spacetime_inv_metric_tensor_func =
    schwarzschild_spacetime_inv_metric_tensor;

  gr_schwarzschild->spacetime.spatial_metric_det_func = schwarzschild_spatial_metric_det;
  gr_schwarzschild->spacetime.spacetime_metric_det_func = schwarzschild_spacetime_metric_det;

  gr_schwarzschild->spacetime.spatial_metric_tensor_der_func =
    schwarzschild_spatial_metric_tensor_der;
  gr_schwarzschild->spacetime.spacetime_metric_tensor_der_func =
    schwarzschild_spacetime_metric_tensor_der;

  gr_schwarzschild->spacetime.lapse_function_func = schwarzschild_lapse_function;
  gr_schwarzschild->spacetime.shift_vector_func = schwarzschild_shift_vector;

  gr_schwarzschild->spacetime.lapse_function_der_func = schwarzschild_lapse_function_der;
  gr_schwarzschild->spacetime.shift_vector_der_func = schwarzschild_shift_vector_der;

  gr_schwarzschild->spacetime.spatial_christoffel_func = schwarzschild_spatial_christoffel;
  gr_schwarzschild->spacetime.spacetime_christoffel_func = schwarzschild_spacetime_christoffel;

  gr_schwarzschild->spacetime.spatial_riemann_tensor_func = schwarzschild_spatial_riemann_tensor;
  gr_schwarzschild->spacetime.spacetime_riemann_tensor_func =
    schwarzschild_spacetime_riemann_tensor;

  gr_schwarzschild->spacetime.spatial_ricci_tensor_func = schwarzschild_spatial_ricci_tensor;
  gr_schwarzschild->spacetime.spacetime_ricci_tensor_func = schwarzschild_spacetime_ricci_tensor;

  gr_schwarzschild->spacetime.spatial_ricci_scalar_func = schwarzschild_spatial_ricci_scalar;
  gr_schwarzschild->spacetime.spacetime_ricci_scalar_func = schwarzschild_spacetime_ricci_scalar;

  gr_schwarzschild->spacetime.spatial_weyl_tensor_func = schwarzschild_spatial_weyl_tensor;
  gr_schwarzschild->spacetime.spacetime_weyl_tensor_func = schwarzschild_spacetime_weyl_tensor;

  gr_schwarzschild->spacetime.extrinsic_curvature_tensor_func =
    schwarzschild_extrinsic_curvature_tensor;

  gr_schwarzschild->spacetime.conformal_factor_func = schwarzschild_conformal_factor;
  gr_schwarzschild->spacetime.bssn_conformal_factor_func = schwarzschild_bssn_conformal_factor;

  gr_schwarzschild->spacetime.conformal_factor_der_func = schwarzschild_conformal_factor_der;
  gr_schwarzschild->spacetime.bssn_conformal_factor_der_func =
    schwarzschild_bssn_conformal_factor_der;

  gr_schwarzschild->spacetime.conformal_factor_der2_func = schwarzschild_conformal_factor_der2;
  gr_schwarzschild->spacetime.bssn_conformal_factor_der2_func =
    schwarzschild_bssn_conformal_factor_der2;

  gr_schwarzschild->spacetime.excision_region_func = schwarzschild_excision_region;
  gr_schwarzschild->spacetime.metric_point_func = schwarzschild_metric_point;

  gr_schwarzschild->spacetime.flags = 0;
  GKYL_CLEAR_CU_ALLOC(gr_schwarzschild->spacetime.flags);
  gr_schwarzschild->spacetime.ref_count = gkyl_ref_count_init(gkyl_gr_schwarzschild_free);
  gr_schwarzschild->spacetime.on_dev =
    &gr_schwarzschild->spacetime; // On the CPU, the spacetime object points to itself.

  return &gr_schwarzschild->spacetime;
}

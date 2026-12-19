#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_chart.h>
#include <gkyl_gr_boyer_lindquist.h>
#include <gkyl_gr_spacetime_diff.h>

struct gr_boyer_lindquist {
  struct gkyl_gr_spacetime spacetime; // Base spacetime object.

  double mass; // Mass of the black hole.
  double mspin; // a = M spin, the angular momentum per unit mass.
  double pos[3]; // Position of the black hole.
  double excision_radius; // Boyer-Lindquist radius of the surface of the excision region.
};

static void
boyer_lindquist_excision_region(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, bool *in_excision_region
)
{
  const struct gr_boyer_lindquist *boyer_lindquist =
    container_of(spacetime, struct gr_boyer_lindquist, spacetime);
  double pos[3] = {
    x - boyer_lindquist->pos[0], y - boyer_lindquist->pos[1], z - boyer_lindquist->pos[2]
  };
  double chart_pos[3];
  gkyl_chart_from_cart(GKYL_CHART_SPHEROIDAL, boyer_lindquist->mspin, pos, chart_pos);

  *in_excision_region = chart_pos[0] <= boyer_lindquist->excision_radius;
}

// With (X, Y, Z) the position relative to the hole, a = M spin, r the root of
// r^4 - (X^2 + Y^2 + Z^2 - a^2) r^2 - a^2 Z^2 = 0 and sin^2(theta) = (X^2 + Y^2) / (r^2 + a^2), the
// Boyer-Lindquist spatial metric differs from the flat metric of (X, Y, Z) by
// (Sigma / Delta - 1) dr^2 + (2 M r a^2 / Sigma) m^2 + 2 a dr m, m = sin^2(theta) dphi. In
// components, d_i r = (r X, r Y, (r + a^2 / r) Z) / Sigma and
// m_i = ((-Y, X, 0) + a sin^2(theta) d_i r) / (r^2 + a^2), both regular on the axis. The shift is
// beta^phi (-Y, X, 0). Derivatives are analytic.
static void
boyer_lindquist_metric_point(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, struct gkyl_gr_metric_point *metric_point
)
{
  const struct gr_boyer_lindquist *boyer_lindquist =
    container_of(spacetime, struct gr_boyer_lindquist, spacetime);
  double mass = boyer_lindquist->mass;
  double mspin = boyer_lindquist->mspin;
  double mspin_sq = mspin * mspin;
  double pos[3] = {
    x - boyer_lindquist->pos[0], y - boyer_lindquist->pos[1], z - boyer_lindquist->pos[2]
  };

  double axis_sq = (pos[0] * pos[0]) + (pos[1] * pos[1]);
  double diff = axis_sq + (pos[2] * pos[2]) - mspin_sq;
  // Sigma = 2 r^2 - (X^2 + Y^2 + Z^2 - a^2).
  double sigma = sqrt((diff * diff) + (4.0 * mspin_sq * (pos[2] * pos[2])));
  double rad_sq = 0.5 * (diff + sigma);
  double rad = sqrt(rad_sq);
  double sum = rad_sq + mspin_sq;
  double sin_sq = axis_sq / sum;
  double delta = sum - (2.0 * mass * rad);
  double area = (sum * sum) - (mspin_sq * delta * sin_sq);

  // d_i r and d_k d_i r.
  double drad[3] = {
    (rad * pos[0]) / sigma, (rad * pos[1]) / sigma, ((rad + (mspin_sq / rad)) * pos[2]) / sigma
  };
  double dsin_sq[3], dsigma[3], ddelta[3], darea[3], ddrad[3][3];
  for (int k = 0; k < 3; k++) {
    dsin_sq[k] = ((k < 2 ? 2.0 * pos[k] : 0.0) - (2.0 * sin_sq * rad * drad[k])) / sum;
    dsigma[k] = (2.0 * rad * drad[k]) - (mspin_sq * dsin_sq[k]);
    ddelta[k] = 2.0 * (rad - mass) * drad[k];
    darea[k] =
      (4.0 * rad * sum * drad[k]) - (mspin_sq * ((ddelta[k] * sin_sq) + (delta * dsin_sq[k])));
    for (int i = 0; i < 2; i++) {
      double dnum = (drad[k] * pos[i]) + (k == i ? rad : 0.0);
      ddrad[k][i] = (dnum - (drad[i] * dsigma[k])) / sigma;
    }
    double dnum =
      ((1.0 - (mspin_sq / rad_sq)) * drad[k] * pos[2]) + (k == 2 ? rad + (mspin_sq / rad) : 0.0);
    ddrad[k][2] = (dnum - (drad[2] * dsigma[k])) / sigma;
  }

  // The rotation (-Y, X, 0) and the covector m_i, with their derivatives.
  double rot[3] = {-pos[1], pos[0], 0.0};
  double drot[3][3] = {{0.0, 1.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
  double azim[3], dazim[3][3];
  for (int i = 0; i < 3; i++) {
    azim[i] = (rot[i] + (mspin * sin_sq * drad[i])) / sum;
  }
  for (int k = 0; k < 3; k++) {
    for (int i = 0; i < 3; i++) {
      double dnum = drot[k][i] + (mspin * ((dsin_sq[k] * drad[i]) + (sin_sq * ddrad[k][i])));
      dazim[k][i] = (dnum - (2.0 * azim[i] * rad * drad[k])) / sum;
    }
  }

  // Sigma / Delta - 1 and 2 M r a^2 / Sigma.
  double coef_rad = ((2.0 * mass * rad) - (mspin_sq * sin_sq)) / delta;
  double coef_azim = (2.0 * mass * rad * mspin_sq) / sigma;
  double lapse = sqrt((sigma * delta) / area);
  // 1 - alpha^2 = 2 M r (r^2 + a^2) / A.
  double potential = (2.0 * mass * rad * sum) / area;
  double shift_phi = -(2.0 * mass * mspin * rad) / area;

  metric_point->lapse = lapse;
  for (int i = 0; i < 3; i++) {
    metric_point->shift[i] = shift_phi * rot[i];
    // Upper triangle, mirrored, so the metric is symmetric to the last bit.
    for (int j = i; j < 3; j++) {
      metric_point->metric[i][j] = (i == j ? 1.0 : 0.0) + (coef_rad * drad[i] * drad[j]) +
                                   (coef_azim * azim[i] * azim[j]) +
                                   (mspin * ((drad[i] * azim[j]) + (azim[i] * drad[j])));
      metric_point->metric[j][i] = metric_point->metric[i][j];
    }
  }
  for (int k = 0; k < 3; k++) {
    double dcoef_rad =
      ((2.0 * mass * drad[k]) - (mspin_sq * dsin_sq[k]) - (coef_rad * ddelta[k])) / delta;
    double dcoef_azim = ((2.0 * mass * mspin_sq * drad[k]) - (coef_azim * dsigma[k])) / sigma;
    double dshift_phi = -((2.0 * mass * mspin * drad[k]) + (shift_phi * darea[k])) / area;
    double dpotential =
      potential * ((drad[k] / rad) + ((2.0 * rad * drad[k]) / sum) - (darea[k] / area));

    metric_point->dlapse[k] = -dpotential / (2.0 * lapse);
    for (int i = 0; i < 3; i++) {
      metric_point->dshift[k][i] = (dshift_phi * rot[i]) + (shift_phi * drot[k][i]);
      for (int j = i; j < 3; j++) {
        metric_point->dmetric[k][i][j] =
          (dcoef_rad * drad[i] * drad[j]) +
          (coef_rad * ((ddrad[k][i] * drad[j]) + (drad[i] * ddrad[k][j]))) +
          (dcoef_azim * azim[i] * azim[j]) +
          (coef_azim * ((dazim[k][i] * azim[j]) + (azim[i] * dazim[k][j]))) +
          (mspin * ((ddrad[k][i] * azim[j]) + (drad[i] * dazim[k][j]) + (dazim[k][i] * drad[j]) +
                    (azim[i] * ddrad[k][j])));
        metric_point->dmetric[k][j][i] = metric_point->dmetric[k][i][j];
      }
    }
  }
}

// The Cartesian-like coordinates are those of the spheroidal chart with parameter a, whose
// (r, theta, phi) are the Boyer-Lindquist ones, and the time is the Boyer-Lindquist time: the
// ingoing Kerr time and angle have dt_Kerr = dt + (2 M r / Delta) dr and
// dphi_Kerr = dphi + (a / Delta) dr.
static void
boyer_lindquist_hole_point(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, struct gkyl_gr_hole_point *hole_point
)
{
  const struct gr_boyer_lindquist *boyer_lindquist =
    container_of(spacetime, struct gr_boyer_lindquist, spacetime);
  double mass = boyer_lindquist->mass;
  double mspin = boyer_lindquist->mspin;
  double pos[3] = {
    x - boyer_lindquist->pos[0], y - boyer_lindquist->pos[1], z - boyer_lindquist->pos[2]
  };
  double chart_pos[3], cart_pos[3], jac[3][3], jac_inv[3][3], hess[3][3][3];
  gkyl_chart_from_cart(GKYL_CHART_SPHEROIDAL, mspin, pos, chart_pos);
  gkyl_chart_to_cart(GKYL_CHART_SPHEROIDAL, mspin, chart_pos, cart_pos, jac, jac_inv, hess);

  double rad = chart_pos[0];
  double delta = (rad * rad) - (2.0 * mass * rad) + (mspin * mspin);

  *hole_point = (struct gkyl_gr_hole_point){
    .mass = mass,
    .mspin = mspin,
    .rad = rad,
    .theta = chart_pos[1],
    .rot = {-pos[1], pos[0], 0.0},
  };
  hole_point->jac[0][0] = 1.0;
  for (int j = 0; j < 3; j++) {
    hole_point->jac[0][j + 1] = ((2.0 * mass * rad) / delta) * jac_inv[0][j];
    hole_point->jac[1][j + 1] = jac_inv[0][j];
    hole_point->jac[2][j + 1] = jac_inv[1][j];
    hole_point->jac[3][j + 1] = jac_inv[2][j] + ((mspin / delta) * jac_inv[0][j]);
  }
}

void
gkyl_gr_boyer_lindquist_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_gr_spacetime *base = container_of(ref, struct gkyl_gr_spacetime, ref_count);

  if (gkyl_gr_spacetime_is_cu_dev(base)) {
    // Free inner on_dev object.
    struct gr_boyer_lindquist *gr_boyer_lindquist =
      container_of(base->on_dev, struct gr_boyer_lindquist, spacetime);
    gkyl_cu_free(gr_boyer_lindquist);
  }

  struct gr_boyer_lindquist *gr_boyer_lindquist =
    container_of(base, struct gr_boyer_lindquist, spacetime);
  gkyl_free(gr_boyer_lindquist);
}

struct gkyl_gr_spacetime *
gkyl_gr_boyer_lindquist_new(
  bool use_gpu, double mass, double spin, double pos_x, double pos_y, double pos_z
)
{
  return gkyl_gr_boyer_lindquist_inew(&(struct gkyl_gr_boyer_lindquist_inp){
    .use_gpu = use_gpu,
    .mass = mass,
    .spin = spin,
    .pos_x = pos_x,
    .pos_y = pos_y,
    .pos_z = pos_z,
  });
}

struct gkyl_gr_spacetime *
gkyl_gr_boyer_lindquist_inew(const struct gkyl_gr_boyer_lindquist_inp *inp)
{
  assert(fabs(inp->spin) <= 1.0);

  struct gr_boyer_lindquist *gr_boyer_lindquist = gkyl_malloc(sizeof(struct gr_boyer_lindquist));

  gr_boyer_lindquist->mass = inp->mass;
  gr_boyer_lindquist->mspin = inp->mass * inp->spin;

  gr_boyer_lindquist->pos[0] = inp->pos_x;
  gr_boyer_lindquist->pos[1] = inp->pos_y;
  gr_boyer_lindquist->pos[2] = inp->pos_z;

  double rad_horizon = inp->mass * (1.0 + sqrt(1.0 - (inp->spin * inp->spin)));
  gr_boyer_lindquist->excision_radius = inp->excision_radius > 0.0 ? inp->excision_radius :
                                                                     rad_horizon;

  gr_boyer_lindquist->spacetime.spatial_metric_tensor_func =
    gkyl_gr_spacetime_point_spatial_metric_tensor;
  gr_boyer_lindquist->spacetime.spacetime_metric_tensor_func =
    gkyl_gr_spacetime_point_spacetime_metric_tensor;

  gr_boyer_lindquist->spacetime.spatial_inv_metric_tensor_func =
    gkyl_gr_spacetime_spatial_inv_metric_tensor;
  gr_boyer_lindquist->spacetime.spacetime_inv_metric_tensor_func =
    gkyl_gr_spacetime_spacetime_inv_metric_tensor;

  gr_boyer_lindquist->spacetime.spatial_metric_det_func = gkyl_gr_spacetime_spatial_metric_det;
  gr_boyer_lindquist->spacetime.spacetime_metric_det_func = gkyl_gr_spacetime_spacetime_metric_det;

  gr_boyer_lindquist->spacetime.spatial_metric_tensor_der_func = gkyl_gr_spatial_metric_tensor_diff;
  gr_boyer_lindquist->spacetime.spacetime_metric_tensor_der_func =
    gkyl_gr_spacetime_metric_tensor_diff;

  gr_boyer_lindquist->spacetime.lapse_function_func = gkyl_gr_spacetime_point_lapse_function;
  gr_boyer_lindquist->spacetime.shift_vector_func = gkyl_gr_spacetime_point_shift_vector;

  gr_boyer_lindquist->spacetime.lapse_function_der_func = gkyl_gr_lapse_function_diff;
  gr_boyer_lindquist->spacetime.shift_vector_der_func = gkyl_gr_shift_vector_diff;

  gr_boyer_lindquist->spacetime.spatial_christoffel_func = gkyl_gr_spatial_christoffel_fd;
  gr_boyer_lindquist->spacetime.spacetime_christoffel_func = gkyl_gr_spacetime_christoffel_fd;

  gr_boyer_lindquist->spacetime.spatial_riemann_tensor_func = gkyl_gr_spatial_riemann_tensor_fd;
  gr_boyer_lindquist->spacetime.spacetime_riemann_tensor_func = gkyl_gr_spacetime_riemann_tensor_fd;

  gr_boyer_lindquist->spacetime.spatial_ricci_tensor_func = gkyl_gr_spatial_ricci_tensor_fd;
  gr_boyer_lindquist->spacetime.spacetime_ricci_tensor_func = gkyl_gr_spacetime_ricci_tensor_fd;

  gr_boyer_lindquist->spacetime.spatial_ricci_scalar_func = gkyl_gr_spatial_ricci_scalar_fd;
  gr_boyer_lindquist->spacetime.spacetime_ricci_scalar_func = gkyl_gr_spacetime_ricci_scalar_fd;

  gr_boyer_lindquist->spacetime.spatial_weyl_tensor_func = gkyl_gr_spatial_weyl_tensor_fd;
  gr_boyer_lindquist->spacetime.spacetime_weyl_tensor_func = gkyl_gr_spacetime_weyl_tensor_fd;

  gr_boyer_lindquist->spacetime.extrinsic_curvature_tensor_func =
    gkyl_gr_spacetime_extrinsic_curvature_tensor;

  gr_boyer_lindquist->spacetime.conformal_factor_func = gkyl_gr_spacetime_conformal_factor;
  gr_boyer_lindquist->spacetime.bssn_conformal_factor_func =
    gkyl_gr_spacetime_bssn_conformal_factor;

  gr_boyer_lindquist->spacetime.conformal_factor_der_func = gkyl_gr_conformal_factor_diff;
  gr_boyer_lindquist->spacetime.bssn_conformal_factor_der_func = gkyl_gr_bssn_conformal_factor_diff;

  gr_boyer_lindquist->spacetime.conformal_factor_der2_func = gkyl_gr_conformal_factor_diff2;
  gr_boyer_lindquist->spacetime.bssn_conformal_factor_der2_func =
    gkyl_gr_bssn_conformal_factor_diff2;

  gr_boyer_lindquist->spacetime.excision_region_func = boyer_lindquist_excision_region;
  gr_boyer_lindquist->spacetime.metric_point_func = boyer_lindquist_metric_point;
  gr_boyer_lindquist->spacetime.hole_point_func = boyer_lindquist_hole_point;

  gr_boyer_lindquist->spacetime.flags = 0;
  GKYL_CLEAR_CU_ALLOC(gr_boyer_lindquist->spacetime.flags);
  gr_boyer_lindquist->spacetime.ref_count = gkyl_ref_count_init(gkyl_gr_boyer_lindquist_free);
  gr_boyer_lindquist->spacetime.on_dev =
    &gr_boyer_lindquist->spacetime; // On the CPU, the spacetime object points to itself.

  return &gr_boyer_lindquist->spacetime;
}

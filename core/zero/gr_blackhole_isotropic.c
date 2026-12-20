#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_chart.h>
#include <gkyl_gr_blackhole_isotropic.h>
#include <gkyl_gr_spacetime_diff.h>

struct gr_blackhole_isotropic {
  struct gkyl_gr_spacetime spacetime; // Base spacetime object.

  double mass; // Mass of the black hole.
  double mspin; // a = M spin, the angular momentum per unit mass.
  double pos[3]; // Position of the black hole.
  double excision_radius; // Quasi-isotropic radius of the surface of the excision region.
};

static void
blackhole_isotropic_excision_region(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, bool *in_excision_region
)
{
  const struct gr_blackhole_isotropic *blackhole_isotropic =
    container_of(spacetime, struct gr_blackhole_isotropic, spacetime);
  double pos[3] = {
    x - blackhole_isotropic->pos[0], y - blackhole_isotropic->pos[1],
    z - blackhole_isotropic->pos[2]
  };
  double iso_rad = sqrt((pos[0] * pos[0]) + (pos[1] * pos[1]) + (pos[2] * pos[2]));

  *in_excision_region = iso_rad <= blackhole_isotropic->excision_radius;
}

// With (X, Y, Z) the position relative to the hole, rho its length, a = M spin,
// r = rho + M + (M^2 - a^2) / (4 rho) and sin^2(theta) = (X^2 + Y^2) / rho^2:
// gamma_ij = (Sigma / rho^2) delta_ij + a^2 (1 + 2 M r / Sigma) P_i P_j / rho^4 with
// P = (-Y, X, 0), alpha = sqrt(Delta) sqrt(Sigma / A) with sqrt(Delta) = rho - (M^2 - a^2) /
// (4 rho), negative inside the horizon, and beta^i = -(2 M a r / A) P^i. Derivatives are analytic.
static void
blackhole_isotropic_metric_point(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, struct gkyl_gr_metric_point *metric_point
)
{
  const struct gr_blackhole_isotropic *blackhole_isotropic =
    container_of(spacetime, struct gr_blackhole_isotropic, spacetime);
  double mass = blackhole_isotropic->mass;
  double mspin = blackhole_isotropic->mspin;
  double mspin_sq = mspin * mspin;
  double pos[3] = {
    x - blackhole_isotropic->pos[0], y - blackhole_isotropic->pos[1],
    z - blackhole_isotropic->pos[2]
  };

  double axis_sq = (pos[0] * pos[0]) + (pos[1] * pos[1]);
  double iso_rad_sq = axis_sq + (pos[2] * pos[2]);
  double iso_rad = sqrt(iso_rad_sq);
  double horizon_sq = 0.25 * ((mass * mass) - mspin_sq);
  double rad = iso_rad + mass + (horizon_sq / iso_rad);
  double root_delta = iso_rad - (horizon_sq / iso_rad);
  double sin_sq = axis_sq / iso_rad_sq;
  double sum = (rad * rad) + mspin_sq;
  double sigma = sum - (mspin_sq * sin_sq);
  double delta = root_delta * root_delta;
  double area = (sum * sum) - (mspin_sq * delta * sin_sq);

  double rot[3] = {-pos[1], pos[0], 0.0};
  double drot[3][3] = {{0.0, 1.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};

  double conf = sigma / iso_rad_sq;
  double coef_azim = (mspin_sq * (1.0 + ((2.0 * mass * rad) / sigma))) / (iso_rad_sq * iso_rad_sq);
  double root_ratio = sqrt(sigma / area);
  double lapse = root_delta * root_ratio;
  // 1 - alpha^2 = 2 M r (r^2 + a^2) / A.
  double potential = (2.0 * mass * rad * sum) / area;
  // r / rho.
  double rad_ratio = 1.0 + (mass / iso_rad) + (horizon_sq / iso_rad_sq);
  double shift_phi = -(2.0 * mass * mspin * rad) / area;

  metric_point->lapse = lapse;
  for (int i = 0; i < 3; i++) {
    metric_point->shift[i] = shift_phi * rot[i];
    // Upper triangle, mirrored, so the metric is symmetric to the last bit.
    for (int j = i; j < 3; j++) {
      metric_point->metric[i][j] = (i == j ? conf : 0.0) + (coef_azim * rot[i] * rot[j]);
      metric_point->metric[j][i] = metric_point->metric[i][j];
    }
  }
  for (int k = 0; k < 3; k++) {
    double diso_rad = pos[k] / iso_rad;
    double drad = (root_delta / iso_rad) * diso_rad;
    double droot_delta = (1.0 + (horizon_sq / iso_rad_sq)) * diso_rad;
    double dsin_sq =
      ((k < 2 ? 2.0 * pos[k] : 0.0) - (2.0 * sin_sq * iso_rad * diso_rad)) / iso_rad_sq;
    double dsigma = (2.0 * rad * drad) - (mspin_sq * dsin_sq);
    double ddelta = 2.0 * root_delta * droot_delta;
    double darea = (4.0 * rad * sum * drad) - (mspin_sq * ((ddelta * sin_sq) + (delta * dsin_sq)));
    // Sigma / rho^2 = (r / rho)^2 + a^2 cos^2(theta) / rho^2.
    double drad_ratio = -((mass + ((2.0 * horizon_sq) / iso_rad)) / iso_rad_sq) * diso_rad;
    double dconf =
      (2.0 * rad_ratio * drad_ratio) -
      ((mspin_sq * (dsin_sq + ((2.0 * (1.0 - sin_sq) * diso_rad) / iso_rad))) / iso_rad_sq);
    // The derivative of the potential over sqrt(Delta), which every term of it carries.
    double dpotential =
      potential *
      (((diso_rad / iso_rad) * ((1.0 / rad) + ((2.0 * rad) / sum) - ((4.0 * rad * sum) / area))) +
       ((mspin_sq * ((2.0 * droot_delta * sin_sq) + (root_delta * dsin_sq))) / area));
    double dcoef_azim =
      ((2.0 * mass * mspin_sq * ((drad / sigma) - ((rad * dsigma) / (sigma * sigma)))) /
       (iso_rad_sq * iso_rad_sq)) -
      ((4.0 * coef_azim * diso_rad) / iso_rad);
    double dshift_phi = -((2.0 * mass * mspin * drad) + (shift_phi * darea)) / area;

    metric_point->dlapse[k] = -dpotential / (2.0 * root_ratio);
    for (int i = 0; i < 3; i++) {
      metric_point->dshift[k][i] = (dshift_phi * rot[i]) + (shift_phi * drot[k][i]);
      for (int j = i; j < 3; j++) {
        metric_point->dmetric[k][i][j] =
          (i == j ? dconf : 0.0) + (dcoef_azim * rot[i] * rot[j]) +
          (coef_azim * ((drot[k][i] * rot[j]) + (rot[i] * drot[k][j])));
        metric_point->dmetric[k][j][i] = metric_point->dmetric[k][i][j];
      }
    }
  }
}

// (rho, theta, phi) are the spherical coordinates of the Cartesian-like ones; theta, phi and the
// time are the Boyer-Lindquist ones, and dr = (1 - (M^2 - a^2) / (4 rho^2)) drho. The ingoing Kerr
// time and angle have dt_Kerr = dt + (2 M r / Delta) dr and dphi_Kerr = dphi + (a / Delta) dr.
static void
blackhole_isotropic_hole_point(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, struct gkyl_gr_hole_point *hole_point
)
{
  const struct gr_blackhole_isotropic *blackhole_isotropic =
    container_of(spacetime, struct gr_blackhole_isotropic, spacetime);
  double mass = blackhole_isotropic->mass;
  double mspin = blackhole_isotropic->mspin;
  double pos[3] = {
    x - blackhole_isotropic->pos[0], y - blackhole_isotropic->pos[1],
    z - blackhole_isotropic->pos[2]
  };
  double chart_pos[3], cart_pos[3], jac[3][3], jac_inv[3][3], hess[3][3][3];
  gkyl_chart_from_cart(GKYL_CHART_SPH, 0.0, pos, chart_pos);
  gkyl_chart_to_cart(GKYL_CHART_SPH, 0.0, chart_pos, cart_pos, jac, jac_inv, hess);

  double iso_rad = chart_pos[0];
  double horizon_sq = 0.25 * ((mass * mass) - (mspin * mspin));
  double rad = iso_rad + mass + (horizon_sq / iso_rad);
  double drad = 1.0 - (horizon_sq / (iso_rad * iso_rad));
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
    hole_point->jac[0][j + 1] = ((2.0 * mass * rad) / delta) * drad * jac_inv[0][j];
    hole_point->jac[1][j + 1] = drad * jac_inv[0][j];
    hole_point->jac[2][j + 1] = jac_inv[1][j];
    hole_point->jac[3][j + 1] = jac_inv[2][j] + ((mspin / delta) * drad * jac_inv[0][j]);
  }
}

void
gkyl_gr_blackhole_isotropic_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_gr_spacetime *base = container_of(ref, struct gkyl_gr_spacetime, ref_count);

  if (gkyl_gr_spacetime_is_cu_dev(base)) {
    // Free inner on_dev object.
    struct gr_blackhole_isotropic *gr_blackhole_isotropic =
      container_of(base->on_dev, struct gr_blackhole_isotropic, spacetime);
    gkyl_cu_free(gr_blackhole_isotropic);
  }

  struct gr_blackhole_isotropic *gr_blackhole_isotropic =
    container_of(base, struct gr_blackhole_isotropic, spacetime);
  gkyl_free(gr_blackhole_isotropic);
}

struct gkyl_gr_spacetime *
gkyl_gr_blackhole_isotropic_new(
  bool use_gpu, double mass, double spin, double pos_x, double pos_y, double pos_z
)
{
  return gkyl_gr_blackhole_isotropic_inew(&(struct gkyl_gr_blackhole_isotropic_inp){
    .use_gpu = use_gpu,
    .mass = mass,
    .spin = spin,
    .pos_x = pos_x,
    .pos_y = pos_y,
    .pos_z = pos_z,
  });
}

struct gkyl_gr_spacetime *
gkyl_gr_blackhole_isotropic_inew(const struct gkyl_gr_blackhole_isotropic_inp *inp)
{
  assert(fabs(inp->spin) <= 1.0);

  struct gr_blackhole_isotropic *gr_blackhole_isotropic =
    gkyl_malloc(sizeof(struct gr_blackhole_isotropic));

  gr_blackhole_isotropic->mass = inp->mass;
  gr_blackhole_isotropic->mspin = inp->mass * inp->spin;

  gr_blackhole_isotropic->pos[0] = inp->pos_x;
  gr_blackhole_isotropic->pos[1] = inp->pos_y;
  gr_blackhole_isotropic->pos[2] = inp->pos_z;

  double rad_horizon = 0.5 * inp->mass * sqrt(1.0 - (inp->spin * inp->spin));
  gr_blackhole_isotropic->excision_radius = inp->excision_radius > 0.0 ? inp->excision_radius :
                                                                         rad_horizon;

  gr_blackhole_isotropic->spacetime.spatial_metric_tensor_func =
    gkyl_gr_spacetime_point_spatial_metric_tensor;
  gr_blackhole_isotropic->spacetime.spacetime_metric_tensor_func =
    gkyl_gr_spacetime_point_spacetime_metric_tensor;

  gr_blackhole_isotropic->spacetime.spatial_inv_metric_tensor_func =
    gkyl_gr_spacetime_spatial_inv_metric_tensor;
  gr_blackhole_isotropic->spacetime.spacetime_inv_metric_tensor_func =
    gkyl_gr_spacetime_spacetime_inv_metric_tensor;

  gr_blackhole_isotropic->spacetime.spatial_metric_det_func = gkyl_gr_spacetime_spatial_metric_det;
  gr_blackhole_isotropic->spacetime.spacetime_metric_det_func =
    gkyl_gr_spacetime_spacetime_metric_det;

  gr_blackhole_isotropic->spacetime.spatial_metric_tensor_der_func =
    gkyl_gr_spatial_metric_tensor_diff;
  gr_blackhole_isotropic->spacetime.spacetime_metric_tensor_der_func =
    gkyl_gr_spacetime_metric_tensor_diff;

  gr_blackhole_isotropic->spacetime.lapse_function_func = gkyl_gr_spacetime_point_lapse_function;
  gr_blackhole_isotropic->spacetime.shift_vector_func = gkyl_gr_spacetime_point_shift_vector;

  gr_blackhole_isotropic->spacetime.lapse_function_der_func = gkyl_gr_lapse_function_diff;
  gr_blackhole_isotropic->spacetime.shift_vector_der_func = gkyl_gr_shift_vector_diff;

  gr_blackhole_isotropic->spacetime.spatial_christoffel_func = gkyl_gr_spatial_christoffel_fd;
  gr_blackhole_isotropic->spacetime.spacetime_christoffel_func = gkyl_gr_spacetime_christoffel_fd;

  gr_blackhole_isotropic->spacetime.spatial_riemann_tensor_func = gkyl_gr_spatial_riemann_tensor_fd;
  gr_blackhole_isotropic->spacetime.spacetime_riemann_tensor_func =
    gkyl_gr_spacetime_riemann_tensor_fd;

  gr_blackhole_isotropic->spacetime.spatial_ricci_tensor_func = gkyl_gr_spatial_ricci_tensor_fd;
  gr_blackhole_isotropic->spacetime.spacetime_ricci_tensor_func = gkyl_gr_spacetime_ricci_tensor_fd;

  gr_blackhole_isotropic->spacetime.spatial_ricci_scalar_func = gkyl_gr_spatial_ricci_scalar_fd;
  gr_blackhole_isotropic->spacetime.spacetime_ricci_scalar_func = gkyl_gr_spacetime_ricci_scalar_fd;

  gr_blackhole_isotropic->spacetime.spatial_weyl_tensor_func = gkyl_gr_spatial_weyl_tensor_fd;
  gr_blackhole_isotropic->spacetime.spacetime_weyl_tensor_func = gkyl_gr_spacetime_weyl_tensor_fd;

  gr_blackhole_isotropic->spacetime.extrinsic_curvature_tensor_func =
    gkyl_gr_spacetime_extrinsic_curvature_tensor;

  gr_blackhole_isotropic->spacetime.conformal_factor_func = gkyl_gr_spacetime_conformal_factor;
  gr_blackhole_isotropic->spacetime.bssn_conformal_factor_func =
    gkyl_gr_spacetime_bssn_conformal_factor;

  gr_blackhole_isotropic->spacetime.conformal_factor_der_func = gkyl_gr_conformal_factor_diff;
  gr_blackhole_isotropic->spacetime.bssn_conformal_factor_der_func =
    gkyl_gr_bssn_conformal_factor_diff;

  gr_blackhole_isotropic->spacetime.conformal_factor_der2_func = gkyl_gr_conformal_factor_diff2;
  gr_blackhole_isotropic->spacetime.bssn_conformal_factor_der2_func =
    gkyl_gr_bssn_conformal_factor_diff2;

  gr_blackhole_isotropic->spacetime.excision_region_func = blackhole_isotropic_excision_region;
  gr_blackhole_isotropic->spacetime.metric_point_func = blackhole_isotropic_metric_point;
  gr_blackhole_isotropic->spacetime.hole_point_func = blackhole_isotropic_hole_point;

  gr_blackhole_isotropic->spacetime.flags = 0;
  GKYL_CLEAR_CU_ALLOC(gr_blackhole_isotropic->spacetime.flags);
  gr_blackhole_isotropic->spacetime.ref_count =
    gkyl_ref_count_init(gkyl_gr_blackhole_isotropic_free);
  gr_blackhole_isotropic->spacetime.on_dev =
    &gr_blackhole_isotropic->spacetime; // On the CPU, the spacetime object points to itself.

  return &gr_blackhole_isotropic->spacetime;
}

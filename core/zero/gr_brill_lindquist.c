#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_gr_brill_lindquist.h>
#include <gkyl_gr_spacetime_diff.h>

// Coefficient alpha_a of hole a (mass mass_a) in the conformal factor 1 + sum_i alpha_i / r_i of the
// spatial metric, with the other hole of mass mass_b at the distance radial_12.
static double
brill_lindquist_alpha(double mass_a, double mass_b, double radial_12)
{
  return -(0.25 * ((2.0 * radial_12) + mass_b - mass_a)) +
         ((0.25 * radial_12) * sqrt(
                                 4.0 + ((4.0 / radial_12) * (mass_a + mass_b)) +
                                 (((mass_a - mass_b) / radial_12) * (mass_a - mass_b) / radial_12)
                               ));
}

double
brill_lindquist_phi(
  const struct gkyl_gr_spacetime *spacetime, const double x, const double y, const double z
)
{
  const struct gr_brill_lindquist *brill_lindquist =
    container_of(spacetime, struct gr_brill_lindquist, spacetime);

  double mass1 = brill_lindquist->mass1;
  double mass2 = brill_lindquist->mass2;

  double pos_x1 = brill_lindquist->pos_x1;
  double pos_y1 = brill_lindquist->pos_y1;
  double pos_z1 = brill_lindquist->pos_z1;

  double pos_x2 = brill_lindquist->pos_x2;
  double pos_y2 = brill_lindquist->pos_y2;
  double pos_z2 = brill_lindquist->pos_z2;

  double radial_12 = sqrt(
    ((pos_x1 - pos_x2) * (pos_x1 - pos_x2)) + ((pos_y1 - pos_y2) * (pos_y1 - pos_y2)) +
    ((pos_z1 - pos_z2) * (pos_z1 - pos_z2))
  );
  double radial_1 = sqrt(
    ((x - pos_x1) * (x - pos_x1)) + ((y - pos_y1) * (y - pos_y1)) + ((z - pos_z1) * (z - pos_z1))
  );
  double radial_2 = sqrt(
    ((x - pos_x2) * (x - pos_x2)) + ((y - pos_y2) * (y - pos_y2)) + ((z - pos_z2) * (z - pos_z2))
  );

  double alpha1 = brill_lindquist_alpha(mass1, mass2, radial_12);
  double alpha2 = brill_lindquist_alpha(mass2, mass1, radial_12);

  return 8.0 * ((alpha1 / radial_1) + (alpha2 / radial_2));
}

double
brill_lindquist_psi(
  const struct gkyl_gr_spacetime *spacetime, const double x, const double y, const double z
)
{
  const struct gr_brill_lindquist *brill_lindquist =
    container_of(spacetime, struct gr_brill_lindquist, spacetime);

  double mass1 = brill_lindquist->mass1;
  double mass2 = brill_lindquist->mass2;

  double pos_x1 = brill_lindquist->pos_x1;
  double pos_y1 = brill_lindquist->pos_y1;
  double pos_z1 = brill_lindquist->pos_z1;

  double pos_x2 = brill_lindquist->pos_x2;
  double pos_y2 = brill_lindquist->pos_y2;
  double pos_z2 = brill_lindquist->pos_z2;

  double radial_12 = sqrt(
    ((pos_x1 - pos_x2) * (pos_x1 - pos_x2)) + ((pos_y1 - pos_y2) * (pos_y1 - pos_y2)) +
    ((pos_z1 - pos_z2) * (pos_z1 - pos_z2))
  );
  double radial_1 = sqrt(
    ((x - pos_x1) * (x - pos_x1)) + ((y - pos_y1) * (y - pos_y1)) + ((z - pos_z1) * (z - pos_z1))
  );
  double radial_2 = sqrt(
    ((x - pos_x2) * (x - pos_x2)) + ((y - pos_y2) * (y - pos_y2)) + ((z - pos_z2) * (z - pos_z2))
  );

  double alpha1 = brill_lindquist_alpha(mass1, mass2, radial_12);
  double alpha2 = brill_lindquist_alpha(mass2, mass1, radial_12);

  double beta1 = alpha1 * ((radial_12 + alpha1 - alpha2) / (radial_12 + alpha1 + alpha2));
  double beta2 = alpha2 * ((radial_12 + alpha2 - alpha1) / (radial_12 + alpha1 + alpha2));

  return 8.0 * ((beta1 / radial_1) + (beta2 / radial_2));
}

static void
brill_lindquist_spatial_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spatial_metric_tensor
)
{
  double phi = brill_lindquist_phi(spacetime, x, y, z);

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      if (i == j) {
        (*spatial_metric_tensor)[i][j] = (1.0 + (0.125 * phi)) * (1.0 + (0.125 * phi)) *
                                         (1.0 + (0.125 * phi)) * (1.0 + (0.125 * phi));
      } else {
        (*spatial_metric_tensor)[i][j] = 0.0;
      }
    }
  }
}

static void
brill_lindquist_spacetime_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spacetime_metric_tensor
)
{
  double phi = brill_lindquist_phi(spacetime, x, y, z);
  double psi = brill_lindquist_psi(spacetime, x, y, z);

  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      if (i == j) {
        if (i == 0) {
          (*spacetime_metric_tensor)[i][j] = -((1.0 - (0.125 * psi)) / (1.0 + (0.125 * phi))) *
                                             ((1.0 - (0.125 * psi)) / (1.0 + (0.125 * phi)));
        } else {
          (*spacetime_metric_tensor)[i][j] = (1.0 + (0.125 * phi)) * (1.0 + (0.125 * phi)) *
                                             (1.0 + (0.125 * phi)) * (1.0 + (0.125 * phi));
        }
      } else {
        (*spacetime_metric_tensor)[i][j] = 0.0;
      }
    }
  }
}

static void
brill_lindquist_lapse_function(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *lapse_function
)
{
  double phi = brill_lindquist_phi(spacetime, x, y, z);
  double psi = brill_lindquist_psi(spacetime, x, y, z);

  // With phi = 8 sum_i alpha_i / r_i and psi = 8 sum_i beta_i / r_i, the lapse is
  // (1 - sum_i beta_i / r_i) / (1 + sum_i alpha_i / r_i), the denominator being the conformal
  // factor of the spatial metric (1 + phi / 8)^4 delta_ij; for one hole of mass m (alpha_1 = beta_1
  // = m / 2) it is the isotropic Schwarzschild lapse (1 - m / 2r) / (1 + m / 2r).
  *lapse_function = (1.0 - (0.125 * psi)) / (1.0 + (0.125 * phi));
}

static void
brill_lindquist_excision_region(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, bool *in_excision_region
)
{
  const struct gr_brill_lindquist *brill_lindquist =
    container_of(spacetime, struct gr_brill_lindquist, spacetime);

  double mass1 = brill_lindquist->mass1;
  double mass2 = brill_lindquist->mass2;

  double pos_x1 = brill_lindquist->pos_x1;
  double pos_y1 = brill_lindquist->pos_y1;
  double pos_z1 = brill_lindquist->pos_z1;

  double pos_x2 = brill_lindquist->pos_x2;
  double pos_y2 = brill_lindquist->pos_y2;
  double pos_z2 = brill_lindquist->pos_z2;

  double r1 = sqrt(
    ((x - pos_x1) * (x - pos_x1)) + ((y - pos_y1) * (y - pos_y1)) + ((z - pos_z1) * (z - pos_z1))
  );
  double r2 = sqrt(
    ((x - pos_x2) * (x - pos_x2)) + ((y - pos_y2) * (y - pos_y2)) + ((z - pos_z2) * (z - pos_z2))
  );

  *in_excision_region = (r1 <= brill_lindquist->excision_radius1) ||
                        (r2 <= brill_lindquist->excision_radius2);
}

// Spacing of the differences of the metric-point derivatives.
#define GR_BRILL_LINDQUIST_DIFF_SPACING 1.0e-4

static void
brill_lindquist_metric_point(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, struct gkyl_gr_metric_point *metric_point
)
{
  gkyl_gr_metric_point_diff(spacetime, t, x, y, z, GR_BRILL_LINDQUIST_DIFF_SPACING, metric_point);
}

void
gkyl_gr_brill_lindquist_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_gr_spacetime *base = container_of(ref, struct gkyl_gr_spacetime, ref_count);

  if (gkyl_gr_spacetime_is_cu_dev(base)) {
    // Free inner on_dev object.
    struct gr_brill_lindquist *gr_brill_lindquist =
      container_of(base->on_dev, struct gr_brill_lindquist, spacetime);
    gkyl_cu_free(gr_brill_lindquist);
  }

  struct gr_brill_lindquist *gr_brill_lindquist =
    container_of(base, struct gr_brill_lindquist, spacetime);
  gkyl_free(gr_brill_lindquist);
}

struct gkyl_gr_spacetime *
gkyl_gr_brill_lindquist_new(
  bool use_gpu, double mass1, double mass2, double pos_x1, double pos_y1, double pos_z1,
  double pos_x2, double pos_y2, double pos_z2
)
{
  return gkyl_gr_brill_lindquist_inew(&(struct gkyl_gr_brill_lindquist_inp){
    .use_gpu = use_gpu,
    .mass1 = mass1,
    .mass2 = mass2,
    .pos_x1 = pos_x1,
    .pos_y1 = pos_y1,
    .pos_z1 = pos_z1,
    .pos_x2 = pos_x2,
    .pos_y2 = pos_y2,
    .pos_z2 = pos_z2,
  });
}

struct gkyl_gr_spacetime *
gkyl_gr_brill_lindquist_inew(const struct gkyl_gr_brill_lindquist_inp *inp)
{
  struct gr_brill_lindquist *gr_brill_lindquist = gkyl_malloc(sizeof(struct gr_brill_lindquist));

  gr_brill_lindquist->mass1 = inp->mass1;
  gr_brill_lindquist->mass2 = inp->mass2;

  gr_brill_lindquist->pos_x1 = inp->pos_x1;
  gr_brill_lindquist->pos_y1 = inp->pos_y1;
  gr_brill_lindquist->pos_z1 = inp->pos_z1;

  gr_brill_lindquist->pos_x2 = inp->pos_x2;
  gr_brill_lindquist->pos_y2 = inp->pos_y2;
  gr_brill_lindquist->pos_z2 = inp->pos_z2;

  // By default each hole's excision radius is alpha_i / (1 + alpha_j / d), d the separation: the
  // throat of (1 + alpha_j / d) + alpha_i / r_i, the conformal factor near hole i. For one hole it
  // is the horizon m / 2; for two it approximates the mean coordinate radius of the minimal surface
  // (the horizon of this time-symmetric slice).
  double radial_12 = sqrt(
    ((inp->pos_x1 - inp->pos_x2) * (inp->pos_x1 - inp->pos_x2)) +
    ((inp->pos_y1 - inp->pos_y2) * (inp->pos_y1 - inp->pos_y2)) +
    ((inp->pos_z1 - inp->pos_z2) * (inp->pos_z1 - inp->pos_z2))
  );
  double alpha1 = brill_lindquist_alpha(inp->mass1, inp->mass2, radial_12);
  double alpha2 = brill_lindquist_alpha(inp->mass2, inp->mass1, radial_12);
  gr_brill_lindquist->excision_radius1 =
    inp->excision_radius1 > 0.0 ? inp->excision_radius1 : alpha1 / (1.0 + (alpha2 / radial_12));
  gr_brill_lindquist->excision_radius2 =
    inp->excision_radius2 > 0.0 ? inp->excision_radius2 : alpha2 / (1.0 + (alpha1 / radial_12));

  gr_brill_lindquist->spacetime.spatial_metric_tensor_func = brill_lindquist_spatial_metric_tensor;
  gr_brill_lindquist->spacetime.spacetime_metric_tensor_func =
    brill_lindquist_spacetime_metric_tensor;

  gr_brill_lindquist->spacetime.spatial_inv_metric_tensor_func =
    gkyl_gr_spacetime_spatial_inv_metric_tensor;
  gr_brill_lindquist->spacetime.spacetime_inv_metric_tensor_func =
    gkyl_gr_spacetime_spacetime_inv_metric_tensor;

  gr_brill_lindquist->spacetime.spatial_metric_det_func = gkyl_gr_spacetime_spatial_metric_det;
  gr_brill_lindquist->spacetime.spacetime_metric_det_func = gkyl_gr_spacetime_spacetime_metric_det;

  gr_brill_lindquist->spacetime.spatial_metric_tensor_der_func = gkyl_gr_spatial_metric_tensor_diff;
  gr_brill_lindquist->spacetime.spacetime_metric_tensor_der_func =
    gkyl_gr_spacetime_metric_tensor_diff;

  gr_brill_lindquist->spacetime.lapse_function_func = brill_lindquist_lapse_function;
  gr_brill_lindquist->spacetime.shift_vector_func = gkyl_gr_spacetime_zero_shift_vector;

  gr_brill_lindquist->spacetime.lapse_function_der_func = gkyl_gr_lapse_function_diff;
  gr_brill_lindquist->spacetime.shift_vector_der_func = gkyl_gr_shift_vector_diff;

  gr_brill_lindquist->spacetime.spatial_christoffel_func = gkyl_gr_spatial_christoffel_fd;
  gr_brill_lindquist->spacetime.spacetime_christoffel_func = gkyl_gr_spacetime_christoffel_fd;

  gr_brill_lindquist->spacetime.spatial_riemann_tensor_func = gkyl_gr_spatial_riemann_tensor_fd;
  gr_brill_lindquist->spacetime.spacetime_riemann_tensor_func = gkyl_gr_spacetime_riemann_tensor_fd;

  gr_brill_lindquist->spacetime.spatial_ricci_tensor_func = gkyl_gr_spatial_ricci_tensor_fd;
  gr_brill_lindquist->spacetime.spacetime_ricci_tensor_func = gkyl_gr_spacetime_ricci_tensor_fd;

  gr_brill_lindquist->spacetime.spatial_ricci_scalar_func = gkyl_gr_spatial_ricci_scalar_fd;
  gr_brill_lindquist->spacetime.spacetime_ricci_scalar_func = gkyl_gr_spacetime_ricci_scalar_fd;

  gr_brill_lindquist->spacetime.spatial_weyl_tensor_func = gkyl_gr_spatial_weyl_tensor_fd;
  gr_brill_lindquist->spacetime.spacetime_weyl_tensor_func = gkyl_gr_spacetime_weyl_tensor_fd;

  gr_brill_lindquist->spacetime.extrinsic_curvature_tensor_func =
    gkyl_gr_spacetime_zero_extrinsic_curvature_tensor;

  gr_brill_lindquist->spacetime.conformal_factor_func = gkyl_gr_spacetime_conformal_factor;
  gr_brill_lindquist->spacetime.bssn_conformal_factor_func =
    gkyl_gr_spacetime_bssn_conformal_factor;

  gr_brill_lindquist->spacetime.conformal_factor_der_func = gkyl_gr_conformal_factor_diff;
  gr_brill_lindquist->spacetime.bssn_conformal_factor_der_func = gkyl_gr_bssn_conformal_factor_diff;

  gr_brill_lindquist->spacetime.conformal_factor_der2_func = gkyl_gr_conformal_factor_diff2;
  gr_brill_lindquist->spacetime.bssn_conformal_factor_der2_func =
    gkyl_gr_bssn_conformal_factor_diff2;

  gr_brill_lindquist->spacetime.excision_region_func = brill_lindquist_excision_region;
  gr_brill_lindquist->spacetime.metric_point_func = brill_lindquist_metric_point;
  gr_brill_lindquist->spacetime.hole_point_func = 0;

  gr_brill_lindquist->spacetime.flags = 0;
  GKYL_CLEAR_CU_ALLOC(gr_brill_lindquist->spacetime.flags);
  gr_brill_lindquist->spacetime.ref_count = gkyl_ref_count_init(gkyl_gr_brill_lindquist_free);
  gr_brill_lindquist->spacetime.on_dev =
    &gr_brill_lindquist->spacetime; // On the CPU, the spacetime object points to itself.

  return &gr_brill_lindquist->spacetime;
}
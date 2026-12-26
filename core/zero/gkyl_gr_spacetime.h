#pragma once

#include <gkyl_evalf_def.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_ref_count.h>
#include <gkyl_util.h>

// Spacetime gauge choices.
enum gkyl_spacetime_gauge {
  GKYL_STATIC_GAUGE = 0, // Default.
  GKYL_BLACKHOLE_COLLAPSE_GAUGE
};

// Dynamic spacetime slicing condition.
enum gkyl_spacetime_slicing {
  GKYL_GEODESIC_SLICING = 0, // Default.
  GKYL_HARMONIC_SLICING,
  GKYL_1PLUSLOG_SLICING
};

// Dynamic spacetime evolution system.
enum gkyl_spacetime_evolution {
  GKYL_RICCI_EVOLUTION = 0, // Default.
  GKYL_EINSTEIN_EVOLUTION,
  GKYL_Z4_EVOLUTION // Z4: the Ricci evolution with the scalar Theta of the Z4 vector evolved.
};

// Dynamic spacetime shift condition.
enum gkyl_spacetime_shift_condition {
  GKYL_HELD_SHIFT = 0, // Default: the shift and its derivatives have zero flux and source.
  GKYL_GAMMA_DRIVER_SHIFT // Integrated Gamma-driver.
};

// Forward declare the spacetime struct, for use in future function pointers.
struct gkyl_gr_spacetime;

// Function pointer to compute the rank-2 spatial metric tensor at a given point in spacetime.
typedef void (*gr_spatial_metric_tensor_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spatial_metric_tensor
);

// Function pointer to compute the rank-2 spacetime metric tensor at a given point in spacetime.
typedef void (*gr_spacetime_metric_tensor_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spacetime_metric_tensor
);

// Function pointer to compute the rank-2 inverse spatial metric tensor at a given point in spacetime.
typedef void (*gr_spatial_inv_metric_tensor_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spatial_inv_metric_tensor
);

// Function pointer to compute the rank-2 inverse spacetime metric tensor at a given point in spacetime.
typedef void (*gr_spacetime_inv_metric_tensor_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spacetime_inv_metric_tensor
);

// Function pointer to compute the (scalar) spatial metric determinant at a given point in spacetime.
typedef void (*gr_spatial_metric_det_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *spatial_metric_det
);

// Function pointer to compute the (scalar) spacetime metric determinant at a given point in spacetime.
typedef void (*gr_spacetime_metric_det_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *spacetime_metric_det
);

// Function pointer to compute the rank-3 (spatial) partial derivative of the spatial metric tensor at a given point in spacetime.
typedef void (*gr_spatial_metric_tensor_der_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double ****spatial_metric_tensor_der
);

// Function pointer to compute the rank-3 (spacetime) partial derivative of the spacetime metric tensor at a given point in spacetime.
typedef void (*gr_spacetime_metric_tensor_der_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double ****spacetime_metric_tensor_der
);

// Function pointer to compute the (scalar) lapse function at a given point in spacetime.
typedef void (*gr_lapse_function_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *lapse_function
);

// Function pointer to compute the rank-1 shift vector at a given point in spacetime.
typedef void (*gr_shift_vector_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double **shift_vector
);

// Function pointer to compute the rank-1 (spatial) partial derivative of the lapse function at a given point in spacetime.
typedef void (*gr_lapse_function_der_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double **lapse_function_der
);

// Function pointer to compute the rank-2 (spatial) partial derivative of the shift vector at a given point in spacetime.
typedef void (*gr_shift_vector_der_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ***shift_vector_der
);

// Function pointer to compute the rank-3 (spatial) Christoffel symbols at a given point in spacetime.
typedef void (*gr_spatial_christoffel_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ****spatial_christoffel
);

// Function pointer to compute the rank-3 (spacetime) Christoffel symbols at a given point in spacetime.
typedef void (*gr_spacetime_christoffel_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double ****spacetime_christoffel
);

// Function pointer to compute the rank-4 (spatial) Riemann curvature tensor at a given point in spacetime.
typedef void (*gr_spatial_riemann_tensor_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double *****spatial_riemann_tensor
);

// Function pointer to compute the rank-4 (spacetime) Riemann curvature tensor at a given point in spacetime.
typedef void (*gr_spacetime_riemann_tensor_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double *****spacetime_riemann_tensor
);

// Function pointer to compute the rank-2 (spatial) Ricci curvature tensor at a given point in spacetime.
typedef void (*gr_spatial_ricci_tensor_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ***spatial_ricci_tensor
);

// Function pointer to compute the rank-2 (spacetime) Ricci curvature tensor at a given point in spacetime.
typedef void (*gr_spacetime_ricci_tensor_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double ***spacetime_ricci_tensor
);

// Function pointer to compute the (spatial) Ricci scalar curvature at a given point in spacetime.
typedef void (*gr_spatial_ricci_scalar_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double *spatial_ricci_scalar
);

// Function pointer to compute the (spacetime) Ricci scalar curvature at a given point in spacetime.
typedef void (*gr_spacetime_ricci_scalar_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double *spacetime_ricci_scalar
);

// Function pointer to compute the rank-4 (spatial) Weyl curvature tensor at a given point in spacetime.
typedef void (*gr_spatial_weyl_tensor_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double *****spatial_weyl_tensor
);

// Function pointer to compute the rank-4 (spacetime) Weyl curvature tensor at a given point in spacetime.
typedef void (*gr_spacetime_weyl_tensor_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double *****spacetime_weyl_tensor
);

// Function pointer to compute the rank-2 extrinsic curvature tensor at a given point in spacetime.
typedef void (*gr_extrinsic_curvature_tensor_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double ***extrinsic_curvature_tensor
);

// Function pointer to compute the conformal factor at a given point in spacetime.
typedef void (*gr_conformal_factor_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *conformal_factor
);

// Function pointer to compute the BSSN conformal factor at a given point in spacetime.
typedef void (*gr_bssn_conformal_factor_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *bssn_conformal_factor
);

// Function pointer to compute the rank-1 (spatial) partial derivative of the conformal factor function at a given point in spacetime.
typedef void (*gr_conformal_factor_der_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double **conformal_factor_der
);

// Function pointer to compute the rank-1 (spatial) partial derivative of the BSSN conformal factor function at a given point in spacetime.
typedef void (*gr_bssn_conformal_factor_der_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double **bssn_conformal_factor_der
);

// Function pointer to compute the rank-2 (spatial) second partial derivative of the conformal factor function at a given point in spacetime.
typedef void (*gr_conformal_factor_der2_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ***conformal_factor_der2
);

// Function pointer to compute the rank-2 (spatial) second partial derivative of the BSSN conformal factor function at a given point in spacetime.
typedef void (*gr_bssn_conformal_factor_der2_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double ***bssn_conformal_factor_der2
);

// Function pointer to determine whether a given point in spacetime lies inside an excision region.
typedef void (*gr_excision_region_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, bool *in_excision_region
);

// Function pointer to compute the lapse, shift and spatial metric, with their first spatial derivatives, at a given point in spacetime.
typedef void (*gr_metric_point_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, struct gkyl_gr_metric_point *metric_point
);

// The black hole of a spacetime as a point sees it: its mass and spin, the radius and polar angle
// of the point in the coordinates of Boyer and Lindquist, the derivatives of the ingoing Kerr
// coordinates (t, r, theta, phi) along the coordinates (t, x, y, z) of the spacetime, and the
// generator of the rotations about the axis of the hole. The ingoing Kerr coordinates are those
// of the Kerr-Schild form of the metric and are regular on the horizon; their r and theta are the
// Boyer-Lindquist ones, and with Delta = r^2 - 2 M r + a^2 their time and angle differ from the
// Boyer-Lindquist ones by dt = dt_BL + (2 M r / Delta) dr and dphi = dphi_BL + (a / Delta) dr. A
// covector with the ingoing Kerr components w_mu has the components w_mu jac[mu][nu] in the
// coordinates of the spacetime. On the axis of the hole the derivatives of theta and phi that
// have no limit are zero.
struct gkyl_gr_hole_point {
  double mass; // M.
  double mspin; // a = M spin, the angular momentum per unit mass.
  double rad; // Boyer-Lindquist r.
  double theta; // Boyer-Lindquist theta.
  double jac[4][4]; // jac[mu][nu] = d x_Kerr^mu / d x^nu.
  double rot[3]; // d/dphi in the spatial coordinates of the spacetime.
};

// Function pointer to compute the black hole of a spacetime as a given point sees it.
typedef void (*gr_hole_point_t)(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, struct gkyl_gr_hole_point *hole_point
);

struct gkyl_gr_spacetime {
  gr_spatial_metric_tensor_t spatial_metric_tensor_func; // Function to compute spatial metric tensor.
  gr_spacetime_metric_tensor_t
    spacetime_metric_tensor_func; // Function to compute spacetime metric tensor.

  gr_spatial_inv_metric_tensor_t
    spatial_inv_metric_tensor_func; // Function to compute inverse spatial metric tensor.
  gr_spacetime_inv_metric_tensor_t
    spacetime_inv_metric_tensor_func; // Function to compute inverse spacetime metric tensor.

  gr_spatial_metric_det_t spatial_metric_det_func; // Function to compute spatial metric determinant.
  gr_spacetime_metric_det_t
    spacetime_metric_det_func; // Function to compute spacetime metric determinant.

  gr_spatial_metric_tensor_der_t
    spatial_metric_tensor_der_func; // Function to compute partial derivative of spatial metric tensor.
  gr_spacetime_metric_tensor_der_t
    spacetime_metric_tensor_der_func; // Function to compute partial derivative of spacetime metric tensor.

  gr_lapse_function_t lapse_function_func; // Function to compute lapse function.
  gr_shift_vector_t shift_vector_func; // Function to compute shift vector.

  gr_lapse_function_der_t
    lapse_function_der_func; // Function to compute partial derivative of lapse function.
  gr_shift_vector_der_t
    shift_vector_der_func; // Function to compute partial derivative of shift vector.

  gr_spatial_christoffel_t
    spatial_christoffel_func; // Function to compute spatial Christoffel symbols.
  gr_spacetime_christoffel_t
    spacetime_christoffel_func; // Function to compute spacetime Christoffel symbols.

  gr_spatial_riemann_tensor_t
    spatial_riemann_tensor_func; // Function to compute spatial Riemann curvature tensor.
  gr_spacetime_riemann_tensor_t
    spacetime_riemann_tensor_func; // Function to compute spacetime Riemann curvature tensor.

  gr_spatial_ricci_tensor_t
    spatial_ricci_tensor_func; // Function to compute spatial Ricci curvature tensor.
  gr_spacetime_ricci_tensor_t
    spacetime_ricci_tensor_func; // Function to compute spacetime Ricci curvature tensor.

  gr_spatial_ricci_scalar_t
    spatial_ricci_scalar_func; // Function to compute spatial Ricci scalar curvature.
  gr_spacetime_ricci_scalar_t
    spacetime_ricci_scalar_func; // Function to compute spacetime Ricci scalar curvature.

  gr_spatial_weyl_tensor_t
    spatial_weyl_tensor_func; // Function to compute spatial Weyl curvature tensor.
  gr_spacetime_weyl_tensor_t
    spacetime_weyl_tensor_func; // Function to compute spacetime Weyl curvature tensor.

  gr_extrinsic_curvature_tensor_t
    extrinsic_curvature_tensor_func; // Function to compute extrinsic curvature tensor.

  gr_conformal_factor_t conformal_factor_func; // Function to compute conformal factor.
  gr_bssn_conformal_factor_t bssn_conformal_factor_func; // Function to compute BSSN conformal factor.

  gr_conformal_factor_der_t
    conformal_factor_der_func; // Function to compute partial derivative of conformal factor.
  gr_bssn_conformal_factor_der_t
    bssn_conformal_factor_der_func; // Function to compute partial derivative of BSSN conformal factor.

  gr_conformal_factor_der2_t
    conformal_factor_der2_func; // Function to compute second partial derivative of conformal factor.
  gr_bssn_conformal_factor_der2_t
    bssn_conformal_factor_der2_func; // Function to compute second partial derivative of BSSN conformal factor.

  gr_excision_region_t
    excision_region_func; // Function to determine whether point lies within excision region.
  gr_metric_point_t
    metric_point_func; // Function to compute lapse, shift, spatial metric and their derivatives.
  // Function to compute the black hole as a point sees it (NULL unless the spacetime is that of
  // one stationary black hole).
  gr_hole_point_t hole_point_func;

  uint32_t flags;
  struct gkyl_ref_count ref_count; // Reference count.
  struct gkyl_gr_spacetime *on_dev; // Pointer to itself, or device
};

/**
 * Spatial metric tensor from the metric point of the spacetime. A gr_spatial_metric_tensor_t for
 * spacetimes that define their metric through metric_point_func.
 *
 * @param spacetime Base spacetime object.
 * @param t Time coordinate.
 * @param x Spatial coordinate (x-direction).
 * @param y Spatial coordinate (y-direction).
 * @param z Spatial coordinate (z-direction).
 * @param spatial_metric_tensor Rank-2 spatial metric tensor (output).
 */
void gkyl_gr_spacetime_point_spatial_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spatial_metric_tensor
);

/**
 * Spacetime metric tensor from the metric point of the spacetime: g_tt = -alpha^2 + beta_k beta^k,
 * g_ti = beta_i and g_ij = gamma_ij. A gr_spacetime_metric_tensor_t for spacetimes that define
 * their metric through metric_point_func.
 *
 * @param spacetime Base spacetime object.
 * @param t Time coordinate.
 * @param x Spatial coordinate (x-direction).
 * @param y Spatial coordinate (y-direction).
 * @param z Spatial coordinate (z-direction).
 * @param spacetime_metric_tensor Rank-2 spacetime metric tensor (output).
 */
void gkyl_gr_spacetime_point_spacetime_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spacetime_metric_tensor
);

/**
 * Lapse function from the metric point of the spacetime. A gr_lapse_function_t for spacetimes
 * that define their metric through metric_point_func.
 *
 * @param spacetime Base spacetime object.
 * @param t Time coordinate.
 * @param x Spatial coordinate (x-direction).
 * @param y Spatial coordinate (y-direction).
 * @param z Spatial coordinate (z-direction).
 * @param lapse_function Lapse function (output).
 */
void gkyl_gr_spacetime_point_lapse_function(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *lapse_function
);

/**
 * Shift vector from the metric point of the spacetime. A gr_shift_vector_t for spacetimes that
 * define their metric through metric_point_func.
 *
 * @param spacetime Base spacetime object.
 * @param t Time coordinate.
 * @param x Spatial coordinate (x-direction).
 * @param y Spatial coordinate (y-direction).
 * @param z Spatial coordinate (z-direction).
 * @param shift_vector Rank-1 shift vector (output).
 */
void gkyl_gr_spacetime_point_shift_vector(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double **shift_vector
);

/**
 * Inverse spatial metric tensor, by inverting the spatial metric tensor of the spacetime. A
 * gr_spatial_inv_metric_tensor_t for spacetimes without a closed form of the inverse.
 *
 * @param spacetime Base spacetime object.
 * @param t Time coordinate.
 * @param x Spatial coordinate (x-direction).
 * @param y Spatial coordinate (y-direction).
 * @param z Spatial coordinate (z-direction).
 * @param spatial_inv_metric_tensor Rank-2 inverse spatial metric tensor (output).
 */
void gkyl_gr_spacetime_spatial_inv_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spatial_inv_metric_tensor
);

/**
 * Inverse spacetime metric tensor from the lapse, the shift and the inverse spatial metric of
 * the spacetime: g^tt = -1 / alpha^2, g^ti = beta^i / alpha^2 and
 * g^ij = gamma^ij - beta^i beta^j / alpha^2. A gr_spacetime_inv_metric_tensor_t.
 *
 * @param spacetime Base spacetime object.
 * @param t Time coordinate.
 * @param x Spatial coordinate (x-direction).
 * @param y Spatial coordinate (y-direction).
 * @param z Spatial coordinate (z-direction).
 * @param spacetime_inv_metric_tensor Rank-2 inverse spacetime metric tensor (output).
 */
void gkyl_gr_spacetime_spacetime_inv_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spacetime_inv_metric_tensor
);

/**
 * Determinant of the spatial metric tensor of the spacetime. A gr_spatial_metric_det_t.
 *
 * @param spacetime Base spacetime object.
 * @param t Time coordinate.
 * @param x Spatial coordinate (x-direction).
 * @param y Spatial coordinate (y-direction).
 * @param z Spatial coordinate (z-direction).
 * @param spatial_metric_det Spatial metric determinant (output).
 */
void gkyl_gr_spacetime_spatial_metric_det(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *spatial_metric_det
);

/**
 * Determinant of the spacetime metric tensor, -alpha^2 det(gamma_ij), from the lapse and the
 * spatial metric determinant of the spacetime. A gr_spacetime_metric_det_t.
 *
 * @param spacetime Base spacetime object.
 * @param t Time coordinate.
 * @param x Spatial coordinate (x-direction).
 * @param y Spatial coordinate (y-direction).
 * @param z Spatial coordinate (z-direction).
 * @param spacetime_metric_det Spacetime metric determinant (output).
 */
void gkyl_gr_spacetime_spacetime_metric_det(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *spacetime_metric_det
);

/**
 * Shift vector of a spacetime without shift: zero. A gr_shift_vector_t.
 *
 * @param spacetime Base spacetime object.
 * @param t Time coordinate.
 * @param x Spatial coordinate (x-direction).
 * @param y Spatial coordinate (y-direction).
 * @param z Spatial coordinate (z-direction).
 * @param shift_vector Rank-1 shift vector (output).
 */
void gkyl_gr_spacetime_zero_shift_vector(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double **shift_vector
);

/**
 * Extrinsic curvature tensor of a static spacetime without shift: zero. A
 * gr_extrinsic_curvature_tensor_t.
 *
 * @param spacetime Base spacetime object.
 * @param t Time coordinate.
 * @param x Spatial coordinate (x-direction).
 * @param y Spatial coordinate (y-direction).
 * @param z Spatial coordinate (z-direction).
 * @param dx Spatial coordinate spacing (x-direction).
 * @param dy Spatial coordinate spacing (y-direction).
 * @param dz Spatial coordinate spacing (z-direction).
 * @param extrinsic_curvature_tensor Rank-2 extrinsic curvature tensor (output).
 */
void gkyl_gr_spacetime_zero_extrinsic_curvature_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double ***extrinsic_curvature_tensor
);

/**
 * Extrinsic curvature tensor of a stationary spacetime from the covariant derivative of its
 * shift, -(D_i beta_j + D_j beta_i) / (2 alpha), with the lapse, shift, spatial metric, shift
 * derivative and spatial Christoffel symbols of the spacetime. A
 * gr_extrinsic_curvature_tensor_t; every extrinsic_curvature_tensor_func has this sign, the
 * opposite of gkyl_gr_metric_point_extrinsic_curvature.
 *
 * @param spacetime Base spacetime object.
 * @param t Time coordinate.
 * @param x Spatial coordinate (x-direction).
 * @param y Spatial coordinate (y-direction).
 * @param z Spatial coordinate (z-direction).
 * @param dx Spatial coordinate spacing (x-direction).
 * @param dy Spatial coordinate spacing (y-direction).
 * @param dz Spatial coordinate spacing (z-direction).
 * @param extrinsic_curvature_tensor Rank-2 extrinsic curvature tensor (output).
 */
void gkyl_gr_spacetime_extrinsic_curvature_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double ***extrinsic_curvature_tensor
);

/**
 * Conformal factor det(gamma_ij)^(1/12) from the spatial metric determinant of the spacetime.
 * A gr_conformal_factor_t.
 *
 * @param spacetime Base spacetime object.
 * @param t Time coordinate.
 * @param x Spatial coordinate (x-direction).
 * @param y Spatial coordinate (y-direction).
 * @param z Spatial coordinate (z-direction).
 * @param conformal_factor Conformal factor (output).
 */
void gkyl_gr_spacetime_conformal_factor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *conformal_factor
);

/**
 * BSSN conformal factor det(gamma_ij)^(-1/6) from the spatial metric determinant of the
 * spacetime. A gr_bssn_conformal_factor_t.
 *
 * @param spacetime Base spacetime object.
 * @param t Time coordinate.
 * @param x Spatial coordinate (x-direction).
 * @param y Spatial coordinate (y-direction).
 * @param z Spatial coordinate (z-direction).
 * @param bssn_conformal_factor BSSN conformal factor (output).
 */
void gkyl_gr_spacetime_bssn_conformal_factor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *bssn_conformal_factor
);

/**
* Compute the lapse, shift and spatial metric, with their first spatial derivatives, at a given point in spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param metric_point Lapse, shift, spatial metric and their first spatial derivatives (output).
*/
GKYL_CU_DH static inline void
gkyl_gr_spacetime_metric_point(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, struct gkyl_gr_metric_point *metric_point
)
{
  spacetime->metric_point_func(spacetime, t, x, y, z, metric_point);
}

/**
 * Compute the mass and spin of the black hole of a spacetime, the Boyer-Lindquist radius and polar
 * angle of a given point, the derivatives of the ingoing Kerr coordinates along those of the
 * spacetime, and the generator of the rotations about the axis of the hole. The spacetime must be
 * that of one stationary black hole (hole_point_func not NULL).
 *
 * @param spacetime Base spacetime object.
 * @param t Time coordinate.
 * @param x Spatial coordinate (x-direction).
 * @param y Spatial coordinate (y-direction).
 * @param z Spatial coordinate (z-direction).
 * @param hole_point Mass, spin, Boyer-Lindquist radius and polar angle, derivatives of the
 *   ingoing Kerr coordinates and generator of the rotations (output).
 */
GKYL_CU_DH static inline void
gkyl_gr_spacetime_hole_point(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, struct gkyl_gr_hole_point *hole_point
)
{
  spacetime->hole_point_func(spacetime, t, x, y, z, hole_point);
}

/**
* Check whether the spacetime is on device.
*
* @param spacetime Spacetime to check.
* @return Whether the spacetime is on device.
*/
bool gkyl_gr_spacetime_is_cu_dev(const struct gkyl_gr_spacetime *spacetime);

/**
* Acquire pointer to the spacetime object. Delete using the release() method.
*
* @param spacetime Spacetime object.
* @return Acquired spacetime object pointer.
*/
struct gkyl_gr_spacetime *gkyl_gr_spacetime_acquire(const struct gkyl_gr_spacetime *spacetime);

/**
* Delete spacetime object.
*
* @param spacetime Spacetime object to delete.
*/
void gkyl_gr_spacetime_release(const struct gkyl_gr_spacetime *spacetime);
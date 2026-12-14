#pragma once

#include <math.h>
#include <gkyl_array.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

// A black hole without spin in Schwarzschild coordinates, written in the Cartesian-like coordinates
// (X, Y, Z) = r (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta)) of the areal radius r: the
// lapse is sqrt(1 - 2 M / r), there is no shift, and the spatial metric is dr^2 / (1 - 2 M / r) +
// r^2 (dtheta^2 + sin^2(theta) dphi^2). The same spacetime as gkyl_gr_blackhole without spin, on
// other slices of constant time; the coordinates are singular on the horizon r = 2 M and cover its
// exterior only.
struct gr_schwarzschild {
  struct gkyl_gr_spacetime spacetime; // Base spacetime object.

  double mass; // Mass of the black hole.

  double pos_x; // Position of the black hole (x-direction).
  double pos_y; // Position of the black hole (y-direction).
  double pos_z; // Position of the black hole (z-direction).
};

// Input context, packaged as a struct.
struct gkyl_gr_schwarzschild_inp {
  bool use_gpu; // Whether the spacetime object is on the host (false) or the device (true).

  double mass; // Mass of the black hole.

  double pos_x; // Position of the black hole (x-direction).
  double pos_y; // Position of the black hole (y-direction).
  double pos_z; // Position of the black hole (z-direction).
};

/**
* Compute the rank-2 spatial metric tensor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param spatial_metric_tensor Rank-2 spatial metric tensor (output).
*/
GKYL_CU_D static void schwarzschild_spatial_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spatial_metric_tensor
);

/**
* Compute the rank-2 spacetime metric tensor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordiante (y-direction).
* @param z Spatial coordinate (z-direction).
* @param spacetime_metric_tensor Rank-2 spacetime metric tensor (output).
*/
GKYL_CU_D static void schwarzschild_spacetime_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spacetime_metric_tensor
);

/**
* Compute the rank-2 inverse spatial metric tensor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param spatial_inv_metric_tensor Rank-2 inverse spatial metric tensor (output).
*/
GKYL_CU_D static void schwarzschild_spatial_inv_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spatial_inv_metric_tensor
);

/**
* Compute the rank-2 inverse spacetime metric tensor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param spacetime_inv_metric_tensor Rank-2 inverse spacetime metric tensor (output).
*/
GKYL_CU_D static void schwarzschild_spacetime_inv_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spacetime_inv_metric_tensor
);

/**
* Compute the (scalar) spatial metric determinant at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param spatial_metric_det Spatial metric determinant (output).
*/
GKYL_CU_D static void schwarzschild_spatial_metric_det(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *spatial_metric_det
);

/**
* Compute the (scalar) spacetime metric determinant at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param spacetime_metric_det Spacetime metric determinant (output).
*/
GKYL_CU_D static void schwarzschild_spacetime_metric_det(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *spacetime_metric_det
);

/**
* Compute the rank-3 (spatial) partial derivative of the spatial metric tensor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param spatial_metric_tensor_der Rank-3 partial derivative of the spatial metric tensor (output).
*/
GKYL_CU_D static void schwarzschild_spatial_metric_tensor_der(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double ****spatial_metric_tensor_der
);

/**
* Compute the rank-3 (spacetime) partial derivative of the spacetime metric tensor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dt Time coordinate spacing.
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param spacetime_metric_tensor_der Rank-3 partial derivative of the spacetime metric tensor (output).
*/
GKYL_CU_D static void schwarzschild_spacetime_metric_tensor_der(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double ****spacetime_metric_tensor_der
);

/**
* Compute the (scalar) lapse function at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param lapse_function Lapse function (output).
*/
GKYL_CU_D static void schwarzschild_lapse_function(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *lapse_function
);

/**
* Compute the rank-1 shift vector at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param shift_vector Rank-1 shift vector (output).
*/
GKYL_CU_D static void schwarzschild_shift_vector(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double **shift_vector
);

/**
* Compute the rank-1 (spatial) partial derivative of the lapse function at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param lapse_function_der Rank-1 partial derivative of the lapse function (output).
*/
GKYL_CU_D static void schwarzschild_lapse_function_der(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double **lapse_function_der
);

/**
* Compute the rank-2 (spatial) partial derivative of the shift vector at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param shift_vector_der Rank-2 partial derivative of the shift vector (output).
*/
GKYL_CU_D static void schwarzschild_shift_vector_der(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ***shift_vector_der
);

/**
* Compute the rank-3 (spatial) Christoffel symbols at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param spatial_christoffel Rank-3 spatial Christoffel symbols (output).
*/
GKYL_CU_D static void schwarzschild_spatial_christoffel(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ****spatial_christoffel
);

/**
* Compute the rank-3 (spacetime) Christoffel symbols at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dt Time coordinate spacing.
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param spacetime_christoffel Rank-3 spacetime Christoffel symbols (output).
*/
GKYL_CU_D static void schwarzschild_spacetime_christoffel(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double ****spacetime_christoffel
);

/**
* Compute the rank-4 (spatial) Riemann curvature tensor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param spatial_riemann_tensor Rank-4 spatial Riemann curvature tensor (output).
*/
GKYL_CU_D static void schwarzschild_spatial_riemann_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double *****spatial_riemann_tensor
);

/**
* Compute the rank-4 (spacetime) Riemann curvature tensor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dt Time coordinate spacing.
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param spacetime_riemann_tensor Rank-4 spacetime Riemann curvature tensor (output).
*/
GKYL_CU_D static void schwarzschild_spacetime_riemann_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double *****spacetime_riemann_tensor
);

/**
* Compute the rank-2 (spatial) Ricci curvature tensor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param spatial_ricci_tensor Rank-2 spatial Ricci curvature tensor (output).
*/
GKYL_CU_D static void schwarzschild_spatial_ricci_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ***spatial_ricci_tensor
);

/**
* Compute the rank-2 (spacetime) Ricci curvature tensor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dt Time coordinate spacing.
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param spacetime_ricci_tensor Rank-2 spacetime Ricci curvature tensor (output).
*/
GKYL_CU_D static void schwarzschild_spacetime_ricci_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double ***spacetime_ricci_tensor
);

/**
* Compute the (spatial) Ricci scalar curvature at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param spatial_ricci_scalar Spatial Ricci scalar curvature (output).
*/
GKYL_CU_D static void schwarzschild_spatial_ricci_scalar(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double *spatial_ricci_scalar
);

/**
* Compute the (spacetime) Ricci scalar curvature at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dt Time coordinate spacing.
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param spacetime_ricci_tensor Spacetime Ricci scalar curvature (output).
*/
GKYL_CU_D static void schwarzschild_spacetime_ricci_scalar(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double *spacetime_ricci_scalar
);

/**
* Compute the rank-4 (spatial) Weyl curvature tensor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param spatial_weyl_tensor Rank-4 spatial Weyl curvature tensor (output).
*/
GKYL_CU_D static void schwarzschild_spatial_weyl_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double *****spatial_weyl_tensor
);

/**
* Compute the rank-4 (spacetime) Weyl curvature tensor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dt Time coordinate spacing.
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param spacetime_weyl_tensor Rank-4 spacetime Weyl curvature tensor (output).
*/
GKYL_CU_D static void schwarzschild_spacetime_weyl_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dt, const double dx, const double dy, const double dz,
  double *****spacetime_weyl_tensor
);

/**
* Compute the rank-2 extrinsic curvature tensor at a given point in a black hole spacetime.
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
GKYL_CU_D static void schwarzschild_extrinsic_curvature_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double ***extrinsic_curvature_tensor
);

/**
* Compute the conformal factor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param conformal_factor Conformal factor (output).
*/
GKYL_CU_D static void schwarzschild_conformal_factor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *conformal_factor
);

/**
* Compute the BSSN conformal factor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param bssn_conformal_factor BSSN conformal factor (output).
*/
GKYL_CU_D static void schwarzschild_bssn_conformal_factor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *bssn_conformal_factor
);

/**
* Compute the rank-1 (spatial) partial derivative of the conformal factor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param conformal_factor_der Rank-1 partial derivative of the conformal factor (output).
*/
GKYL_CU_D static void schwarzschild_conformal_factor_der(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double **conformal_factor_der
);

/**
* Compute the rank-1 (spatial) partial derivative of the BSSN conformal factor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param bssn_conformal_factor_der Rank-1 partial derivative of the BSSN conformal factor (output).
*/
GKYL_CU_D static void schwarzschild_bssn_conformal_factor_der(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double **bssn_conformal_factor_der
);

/**
* Compute the rank-2 (spatial) second partial derivative of the conformal factor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param conformal_factor_der2 Rank-2 second partial derivative of the conformal factor (output).
*/
GKYL_CU_D static void schwarzschild_conformal_factor_der2(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz, double ***conformal_factor_der2
);

/**
* Compute the rank-2 (spatial) second partial derivative of the BSSN conformal factor at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @param bssn_conformal_factor_der2 Rank-2 second partial derivative of the BSSN conformal factor (output).
*/
GKYL_CU_D static void schwarzschild_bssn_conformal_factor_der2(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double ***bssn_conformal_factor_der2
);

/**
* Determine whether a given point in a black hole spacetime lies within an excision region.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param in_excision_region Whether the point lies in an excision region (output).
*/
GKYL_CU_D static void schwarzschild_excision_region(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, bool *in_excision_region
);

/**
* Free black hole spacetime object.
*
* @param ref Reference counter for black hole spacetime.
*/
void gkyl_gr_schwarzschild_free(const struct gkyl_ref_count *ref);

/**
* Create a new spacetime object of a black hole in Schwarzschild coordinates.
*
* @param use_gpu Whether the spacetime object is on the host (false) or the device (true).
* @param mass Mass of the black hole.
* @param pos_x Position of the black hole (x-direction).
* @param pos_y Position of the black hole (y-direction).
* @param pos_z Position of the black hole (z-direction).
* @return Pointer to the black hole spacetime object.
*/
struct gkyl_gr_spacetime *gkyl_gr_schwarzschild_new(
  bool use_gpu, double mass, double pos_x, double pos_y, double pos_z
);

/**
* Create a new black hole spacetime object, from an input context struct.
*
* @param inp Input context struct.
* @return Pointer to the black hole spacetime object.
*/
struct gkyl_gr_spacetime *gkyl_gr_schwarzschild_inew(const struct gkyl_gr_schwarzschild_inp *inp);
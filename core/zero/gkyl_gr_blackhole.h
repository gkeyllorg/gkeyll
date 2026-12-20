#pragma once

#include <math.h>
#include <gkyl_array.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

struct gr_blackhole {
  struct gkyl_gr_spacetime spacetime; // Base spacetime object.

  double mass; // Mass of the black hole.
  double spin; // Spin of the black hole.

  double pos_x; // Position of the black hole (x-direction).
  double pos_y; // Position of the black hole (y-direction).
  double pos_z; // Position of the black hole (z-direction).

  double excision_radius; // Kerr-Schild radius of the surface of the excision region.
};

// Input context, packaged as a struct.
struct gkyl_gr_blackhole_inp {
  bool use_gpu; // Whether the spacetime object is on the host (false) or the device (true).

  double mass; // Mass of the black hole.
  double spin; // Spin of the black hole.

  double pos_x; // Position of the black hole (x-direction).
  double pos_y; // Position of the black hole (y-direction).
  double pos_z; // Position of the black hole (z-direction).

  // Kerr-Schild radius of the surface of the excision region (0: the outer horizon).
  double excision_radius;
};

/**
* Compute the scalar quantity V appearing in the generalized Kerr-Schild form of the metric, at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @return The Kerr-Schild scalar V.
*/
double blackhole_kerrschildscalar(
  const struct gkyl_gr_spacetime *spacetime, const double x, const double y, const double z
);

/**
* Compute the spatial (co)vector quantity l appearing in the generalized Kerr-Schild form of the metric, at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @return The spatial Kerr-Schild (co)vector l.
*/
double *blackhole_kerrschildvector(
  const struct gkyl_gr_spacetime *spacetime, const double x, const double y, const double z
);

/**
* Compute the spacetime (co)vector quantity l appearing in the generalized Kerr-Schild form of the metric, at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @return The spacetime Kerr-Schild (co)vector l.
*/
double *blackhole_kerrschildvector_spacetime(
  const struct gkyl_gr_spacetime *spacetime, const double x, const double y, const double z
);

/**
* Compute the rank-1 (spatial) partial derivative of the scalar quantity V appearing in the generalized Kerr-Schild form of the metric,
* at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @return The rank-1 (spatial) partial derivative of the Kerr-Schild scalar V.
*/
double *blackhole_kerrschildscalar_der(
  const struct gkyl_gr_spacetime *spacetime, const double x, const double y, const double z,
  const double dx, const double dy, const double dz
);

/**
* Compute the rank-2 (spatial) partial derivative of the (co)vector quantity l appearing in the generalized Kerr-Schild form of the metric,
* at a given point in a black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param dx Spatial coordinate spacing (x-direction).
* @param dy Spatial coordinate spacing (y-direction).
* @param dz Spatial coordinate spacing (z-direction).
* @return The rank-2 (spatial) partial derivative of the (spatial) Kerr-Schild (co)vector l.
*/
double **blackhole_kerrschildvector_der(
  const struct gkyl_gr_spacetime *spacetime, const double x, const double y, const double z,
  const double dx, const double dy, const double dz
);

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
GKYL_CU_D static void blackhole_spatial_metric_tensor(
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
GKYL_CU_D static void blackhole_spacetime_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spacetime_metric_tensor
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
GKYL_CU_D static void blackhole_lapse_function(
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
GKYL_CU_D static void blackhole_shift_vector(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double **shift_vector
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
GKYL_CU_D static void blackhole_extrinsic_curvature_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, const double dx, const double dy, const double dz,
  double ***extrinsic_curvature_tensor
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
GKYL_CU_D static void blackhole_excision_region(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, bool *in_excision_region
);

/**
* Free black hole spacetime object.
*
* @param ref Reference counter for black hole spacetime.
*/
void gkyl_gr_blackhole_free(const struct gkyl_ref_count *ref);

/**
* Create a new black hole spacetime object.
*
* @param use_gpu Whether the spacetime object is on the host (false) or the device (true).
* @return Pointer to the black hole spacetime object.
*/
struct gkyl_gr_spacetime *gkyl_gr_blackhole_new(
  bool use_gpu, double mass, double spin, double pos_x, double pos_y, double pos_z
);

/**
* Create a new black hole spacetime object, from an input context struct.
*
* @param inp Input context struct.
* @return Pointer to the black hole spacetime object.
*/
struct gkyl_gr_spacetime *gkyl_gr_blackhole_inew(const struct gkyl_gr_blackhole_inp *inp);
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
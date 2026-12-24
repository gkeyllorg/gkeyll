#pragma once

#include <math.h>
#include <gkyl_array.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

struct gr_brill_lindquist {
  struct gkyl_gr_spacetime spacetime; // Base spacetime object.

  double mass1; // Mass of the first black hole.
  double mass2; // Mass of the second black hole.

  double pos_x1; // Position of the first black hole (x-direction).
  double pos_y1; // Position of the first black hole (y-direction).
  double pos_z1; // Position of the first black hole (z-direction).

  double pos_x2; // Position of the second black hole (x-direction).
  double pos_y2; // Position of the second black hole (y-direction).
  double pos_z2; // Position of the second black hole (z-direction).

  double excision_radius1; // Radius of the excision region about the first black hole.
  double excision_radius2; // Radius of the excision region about the second black hole.
};

// Input context, packaged as a struct.
struct gkyl_gr_brill_lindquist_inp {
  bool use_gpu; // Whether the spacetime object is on the host (false) or the device (true).

  double mass1; // Mass of the first black hole.
  double mass2; // Mass of the second black hole.

  double pos_x1; // Position of the first black hole (x-direction).
  double pos_y1; // Position of the first black hole (y-direction).
  double pos_z1; // Position of the first black hole (z-direction).

  double pos_x2; // Position of the second black hole (x-direction).
  double pos_y2; // Position of the second black hole (y-direction).
  double pos_z2; // Position of the second black hole (z-direction).

  // Coordinate radius of the excision region about the first black hole (0: its horizon).
  double excision_radius1;
  // Coordinate radius of the excision region about the second black hole (0: its horizon).
  double excision_radius2;
};

/**
* Compute the scalar quantity phi appearing in the Brill-Lindquist form of the metric, at a given point in a binary black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @return The Brill-Lindquist scalar phi.
*/
double brill_lindquist_phi(
  const struct gkyl_gr_spacetime *spacetime, const double x, const double y, const double z
);

/**
* Compute the scalar quantity psi appearing in the Brill-Lindquist form of the metric, at a given point in a binary black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @return The Brill-Lindquist scalar psi.
*/
double brill_lindquist_psi(
  const struct gkyl_gr_spacetime *spacetime, const double x, const double y, const double z
);

/**
* Compute the rank-2 spatial metric tensor at a given point in a Brill-Lindquist binary black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param spatial_metric_tensor Rank-2 spatial metric tensor (output).
*/
GKYL_CU_D static void brill_lindquist_spatial_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spatial_metric_tensor
);

/**
* Compute the rank-2 spacetime metric tensor at a given point in a Brill-Lindquist binary black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordiante (y-direction).
* @param z Spatial coordinate (z-direction).
* @param spacetime_metric_tensor Rank-2 spacetime metric tensor (output).
*/
GKYL_CU_D static void brill_lindquist_spacetime_metric_tensor(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double ***spacetime_metric_tensor
);

/**
* Compute the (scalar) lapse function at a given point in a Brill-Lindquist binary black hole spacetime.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param lapse_function Lapse function (output).
*/
GKYL_CU_D static void brill_lindquist_lapse_function(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, double *lapse_function
);

/**
* Determine whether a given point in a Brill-Lindquist binary black hole spacetime lies within an excision region.
*
* @param spacetime Base spacetime object.
* @param t Time coordinate.
* @param x Spatial coordinate (x-direction).
* @param y Spatial coordinate (y-direction).
* @param z Spatial coordinate (z-direction).
* @param in_excision_region Whether the point lies in an excision region (output).
*/
GKYL_CU_D static void brill_lindquist_excision_region(
  const struct gkyl_gr_spacetime *spacetime, const double t, const double x, const double y,
  const double z, bool *in_excision_region
);

/**
* Free Brill-Lindquist binary black hole spacetime object.
*
* @param ref Reference counter for Brill-Lindquist binary black hole spacetime.
*/
void gkyl_gr_brill_lindquist_free(const struct gkyl_ref_count *ref);

/**
* Create a new Brill-Lindquist binary black hole spacetime object.
*
* @param use_gpu Whether the spacetime object is on the host (false) or the device (true).
* @param mass1 Mass of the first black hole.
* @param mass2 Mass of the second black hole.
* @param pos_x1 Position of the first black hole (x-direction).
* @param pos_y1 Position of the first black hole (y-direction).
* @param pos_z1 Position of the first black hole (z-direction).
* @param pos_x2 Position of the second black hole (x-direction).
* @param pos_y2 Position of the second black hole (y-direction).
* @param pos_z2 Position of the second black hole (z-direction).
* @return Pointer to the Brill-Lindquist binary black hole spacetime object.
*/
struct gkyl_gr_spacetime *gkyl_gr_brill_lindquist_new(
  bool use_gpu, double mass1, double mass2, double pos_x1, double pos_y1, double pos_z1,
  double pos_x2, double pos_y2, double pos_z2
);

/**
* Create a new Brill-Lindquist binary black hole spacetime object, from an input context struct.
*
* @param inp Input context struct.
* @return Pointer to the Brill-Lindquist binary black hole spacetime object.
*/
struct gkyl_gr_spacetime *gkyl_gr_brill_lindquist_inew(const struct gkyl_gr_brill_lindquist_inp *inp
);
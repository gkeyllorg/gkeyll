#pragma once

#include <gkyl_gr_spacetime.h>

// A black hole in Boyer-Lindquist coordinates (t, r, theta, phi), written in the Cartesian-like
// coordinates X + i Y = (r + i a) exp(i phi) sin(theta), Z = r cos(theta) of the spheroidal chart
// with parameter a = M spin, which therefore pulls the metric back to (r, theta, phi). With
// Sigma = r^2 + a^2 cos^2(theta), Delta = r^2 - 2 M r + a^2 and
// A = (r^2 + a^2)^2 - a^2 Delta sin^2(theta): alpha^2 = Sigma Delta / A, beta^phi = -2 M a r / A
// and the spatial metric is (Sigma / Delta) dr^2 + Sigma dtheta^2 +
// (A sin^2(theta) / Sigma) dphi^2. Without spin these are Schwarzschild coordinates. The same
// spacetime as gkyl_gr_blackhole on other slices of constant time; the coordinates are singular on
// the horizon r = M + sqrt(M^2 - a^2) and cover its exterior only.

// Input context, packaged as a struct.
struct gkyl_gr_boyer_lindquist_inp {
  bool use_gpu; // Whether the spacetime object is on the host (false) or the device (true).

  double mass; // Mass of the black hole.
  double spin; // Spin of the black hole, in units of its mass (between -1 and 1).

  double pos_x; // Position of the black hole (x-direction).
  double pos_y; // Position of the black hole (y-direction).
  double pos_z; // Position of the black hole (z-direction).

  // Boyer-Lindquist radius of the surface of the excision region (0: the horizon).
  double excision_radius;
};

/**
 * Free black hole spacetime object.
 *
 * @param ref Reference counter for black hole spacetime.
 */
void gkyl_gr_boyer_lindquist_free(const struct gkyl_ref_count *ref);

/**
 * Create a new spacetime object of a black hole in Boyer-Lindquist coordinates, excised inside its
 * horizon.
 *
 * @param use_gpu Whether the spacetime object is on the host (false) or the device (true).
 * @param mass Mass of the black hole.
 * @param spin Spin of the black hole, in units of its mass.
 * @param pos_x Position of the black hole (x-direction).
 * @param pos_y Position of the black hole (y-direction).
 * @param pos_z Position of the black hole (z-direction).
 * @return Pointer to the black hole spacetime object.
 */
struct gkyl_gr_spacetime *gkyl_gr_boyer_lindquist_new(
  bool use_gpu, double mass, double spin, double pos_x, double pos_y, double pos_z
);

/**
 * Create a new spacetime object of a black hole in Boyer-Lindquist coordinates, from an input
 * context struct.
 *
 * @param inp Input context struct.
 * @return Pointer to the black hole spacetime object.
 */
struct gkyl_gr_spacetime *gkyl_gr_boyer_lindquist_inew(const struct gkyl_gr_boyer_lindquist_inp *inp
);

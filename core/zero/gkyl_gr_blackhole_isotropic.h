#pragma once

#include <gkyl_gr_spacetime.h>

// A black hole in quasi-isotropic coordinates (t, rho, theta, phi), written in the Cartesian-like
// coordinates (X, Y, Z) = rho (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta)). The
// Boyer-Lindquist radius is r = rho (1 + (M + a) / (2 rho)) (1 + (M - a) / (2 rho)), a = M spin,
// and theta, phi and the time are the Boyer-Lindquist ones. The lapse and the shift beta^phi are
// those of gkyl_gr_boyer_lindquist, and the spatial metric is
// (Sigma / rho^2) (drho^2 + rho^2 dtheta^2) + (A sin^2(theta) / Sigma) dphi^2. Without spin the
// lapse is (1 - M / (2 rho)) / (1 + M / (2 rho)) and the spatial metric is
// (1 + M / (2 rho))^4 times the flat one. The lapse vanishes on the horizon
// rho = sqrt(M^2 - a^2) / 2.

// Input context, packaged as a struct.
struct gkyl_gr_blackhole_isotropic_inp {
  bool use_gpu; // Whether the spacetime object is on the host (false) or the device (true).

  double mass; // Mass of the black hole.
  double spin; // Spin of the black hole, in units of its mass (between -1 and 1).

  double pos_x; // Position of the black hole (x-direction).
  double pos_y; // Position of the black hole (y-direction).
  double pos_z; // Position of the black hole (z-direction).

  // Quasi-isotropic radius of the surface of the excision region (0: the horizon).
  double excision_radius;
};

/**
 * Free black hole spacetime object.
 *
 * @param ref Reference counter for black hole spacetime.
 */
void gkyl_gr_blackhole_isotropic_free(const struct gkyl_ref_count *ref);

/**
 * Create a new spacetime object of a black hole in quasi-isotropic coordinates, excised inside its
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
struct gkyl_gr_spacetime *gkyl_gr_blackhole_isotropic_new(
  bool use_gpu, double mass, double spin, double pos_x, double pos_y, double pos_z
);

/**
 * Create a new spacetime object of a black hole in quasi-isotropic coordinates, from an input
 * context struct.
 *
 * @param inp Input context struct.
 * @return Pointer to the black hole spacetime object.
 */
struct gkyl_gr_spacetime *gkyl_gr_blackhole_isotropic_inew(
  const struct gkyl_gr_blackhole_isotropic_inp *inp
);

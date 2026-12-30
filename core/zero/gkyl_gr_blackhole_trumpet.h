#pragma once

#include <gkyl_gr_spacetime.h>

// A Schwarzschild black hole on the stationary slice of the 1+log slicing condition
// d_t alpha = beta^k d_k alpha - 2 alpha K (the 1+log trumpet), in isotropic coordinates
// (X, Y, Z) = r (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta)). With R the areal radius
// and f = 1 - 2 M / R, the lapse is the root of alpha^2 - f = C^2 exp(alpha) / R^4 that passes
// through the critical point R_c = (3 + sqrt(10)) M / 4, alpha_c = sqrt(10) - 3, where
// C^2 = M R_c^3 exp(-alpha_c) / 2; the larger root for R > R_c, the smaller for R < R_c. The
// spatial metric is (R / r)^2 delta_ij, with dR/dr = alpha R / r and R / r -> 1 at infinity, and the
// shift is beta^i = sqrt(alpha^2 - f) X^i / R. The slice reaches from spatial infinity to the
// throat R = R_0, f + C^2 / R_0^4 = 0, at r = 0, where the lapse vanishes. The lapse is positive
// everywhere; the horizon R = 2 M lies at a finite isotropic radius.

// Input context, packaged as a struct.
struct gkyl_gr_blackhole_trumpet_inp {
  bool use_gpu; // Whether the spacetime object is on the host (false) or the device (true).

  double mass; // Mass of the black hole.

  double pos_x; // Position of the black hole (x-direction).
  double pos_y; // Position of the black hole (y-direction).
  double pos_z; // Position of the black hole (z-direction).

  // Isotropic radius of the surface of the excision region (0: the horizon).
  double excision_radius;
};

/**
 * Free black hole spacetime object.
 *
 * @param ref Reference counter for black hole spacetime.
 */
void gkyl_gr_blackhole_trumpet_free(const struct gkyl_ref_count *ref);

/**
 * Create a new spacetime object of a Schwarzschild black hole on the stationary 1+log trumpet
 * slice, in isotropic coordinates, excised inside its horizon.
 *
 * @param use_gpu Whether the spacetime object is on the host (false) or the device (true).
 * @param mass Mass of the black hole.
 * @param pos_x Position of the black hole (x-direction).
 * @param pos_y Position of the black hole (y-direction).
 * @param pos_z Position of the black hole (z-direction).
 * @return Pointer to the black hole spacetime object.
 */
struct gkyl_gr_spacetime *gkyl_gr_blackhole_trumpet_new(
  bool use_gpu, double mass, double pos_x, double pos_y, double pos_z
);

/**
 * Create a new spacetime object of a Schwarzschild black hole on the stationary 1+log trumpet
 * slice, in isotropic coordinates, from an input context struct.
 *
 * @param inp Input context struct.
 * @return Pointer to the black hole spacetime object.
 */
struct gkyl_gr_spacetime *gkyl_gr_blackhole_trumpet_inew(
  const struct gkyl_gr_blackhole_trumpet_inp *inp
);

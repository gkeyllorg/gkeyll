#pragma once

#include <gkyl_gen_miller_eqdsk.h>

// Shaping parameters of the flux surface with Miller minor radius r.
struct gen_miller_shape {
  double kappa, delta, a_shift; // Elongation, triangularity, and Shafranov shift amplitude.
  double eta; // Arcsine of the triangularity [rad].
  double rdkappa, rdeta, rda_shift; // Radial derivatives r*d/dr of kappa, eta, and a_shift.
};

/**
 * Evaluate the shaping profiles and their radial derivatives at a minor radius.
 * Derivatives are second-order finite differences, central in the interior and
 * one-sided at the outer edge of the radial coverage. Beyond that edge the shape is
 * frozen at its edge value, so that the callbacks are never evaluated outside [0,r_max].
 *
 * @param inp Miller geometry input.
 * @param radius Nonnegative Miller minor radius [m].
 * @param r_max Outer edge of the radial coverage [m]; DBL_MAX if unknown.
 * @param shape Output shaping parameters.
 * @return True on success, false for an invalid radius, nonfinite shaping, kappa<=0, or
 * |delta|>=1.
 */
bool gen_miller_resolve_shape(
  const struct gkyl_gen_miller_eqdsk_inp *inp, double radius, double r_max,
  struct gen_miller_shape *shape
);

/**
 * Invert the surface map: find the Miller minor radius and poloidal angle of a point.
 * Bisects in the surface label r, for which nested surfaces give a monotone criterion.
 *
 * @param inp Miller geometry input.
 * @param r_max Outer edge of the radial coverage [m], beyond which the shape is frozen. With
 * DBL_MAX the surfaces are marched outwards from the axis, and the profiles may be evaluated
 * slightly beyond the point.
 * @param Rmajor Cylindrical major radius [m].
 * @param Zvert Vertical coordinate [m].
 * @param rtheta Output minor radius [m] and poloidal angle in [-pi,pi] [rad].
 * @return True on success, false if the point is not reached by nested surfaces.
 */
bool gen_miller_rtheta_at_RZ(
  const struct gkyl_gen_miller_eqdsk_inp *inp, double r_max, double Rmajor, double Zvert,
  double rtheta[2]
);

/**
 * Resolve flux or normalized-radius endpoints for either EQDSK flux orientation.
 * Uses signed flux differences; the axis and zero-width domains are excluded.
 *
 * @param type PSI_POL or RHO_POL representation; other values fail.
 * @param bounds Non-NULL finite, numerically increasing input endpoints.
 * @param psi_axis Magnetic-axis flux [Wb/rad].
 * @param psi_lcfs LCFS flux [Wb/rad], distinct from psi_axis.
 * @param psi_bounds Non-NULL output endpoints, sorted numerically; valid on success.
 * @return True on success, false for invalid or unrepresentable bounds.
 */
bool gen_miller_flux_bounds(
  enum gkyl_gk_geometry_coord_type type, const double bounds[2], double psi_axis, double psi_lcfs,
  double psi_bounds[2]
);

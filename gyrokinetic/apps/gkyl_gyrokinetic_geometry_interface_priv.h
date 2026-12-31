#pragma once

#include <gkyl_gk_block_geom.h>
#include <gkyl_efit.h>

struct gkyl_gyrokinetic_app;

// Field order in an interface sample; vector components use (R, phi, Z).
enum gk_geometry_interface_field {
  GKYL_GK_GEO_INTERFACE_POINTWISE_VALID, // One for a usable p1 sample, zero otherwise.
  GKYL_GK_GEO_INTERFACE_POINTWISE_R, // Major radius of the sampled position, in metres.
  GKYL_GK_GEO_INTERFACE_POINTWISE_Z, // Vertical coordinate of the sampled position, in metres.
  GKYL_GK_GEO_INTERFACE_POINTWISE_PHI, // Toroidal angle of the sampled position, in radians.
  GKYL_GK_GEO_INTERFACE_POINTWISE_PSI_REQUESTED, // Flux requested by the radial position map, in Wb/radian.
  GKYL_GK_GEO_INTERFACE_POINTWISE_PSI_EVALUATED, // Equilibrium flux evaluated at the sampled R-Z position.
  GKYL_GK_GEO_INTERFACE_POINTWISE_PSI_RESIDUAL, // Evaluated minus requested flux, in Wb/radian.
  GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_R, // Cylindrical R component of the radial coordinate tangent.
  GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_PHI, // Cylindrical phi component of the radial coordinate tangent.
  GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_Z, // Cylindrical Z component of the radial coordinate tangent.
  GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_R, // Cylindrical R component of the poloidal coordinate tangent.
  GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_PHI, // Cylindrical phi component of the poloidal coordinate tangent.
  GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_Z, // Cylindrical Z component of the poloidal coordinate tangent.
  GKYL_GK_GEO_INTERFACE_POINTWISE_JACOBIAN_SIGNED, // Signed coordinate Jacobian at the sample.
  GKYL_GK_GEO_INTERFACE_POINTWISE_JACOBIAN_ABS, // Production Jacobian magnitude at the sample.
  GKYL_GK_GEO_INTERFACE_POINTWISE_NUM_FIELDS // Number of doubles in one interface record; not a sampled quantity.
};

// Measurements on one pair of interface samples.
struct gk_geometry_interface_mismatch {
  bool local_valid; // Whether the local record is marked usable.
  bool partner_valid; // Whether the partner record is marked usable.
  bool local_abs_signed_consistent; // Local production Jacobian agrees with the signed magnitude.
  bool partner_abs_signed_consistent; // Partner production Jacobian agrees with the signed magnitude.
  bool objective_sample_valid; // Tangent norms, Jacobians and computed objective terms are usable.
  bool geometry_constraints_valid; // Position, flux and Jacobian-consistency constraints passed.
  double position; // R-Z distance between the two samples, in metres.
  double position_scale; // max(1 m, hypot(R,Z) on either side), for position tolerance.
  double local_flux_residual; // Local evaluated minus requested flux, in Wb/radian.
  double partner_flux_residual; // Partner evaluated minus requested flux, in Wb/radian.
  double requested_flux_mismatch; // Absolute difference of requested flux labels, in Wb/radian.
  double local_signed_j; // Signed Jacobian in the local record.
  double local_abs_j; // Production Jacobian magnitude in the local record.
  double partner_signed_j; // Signed partner Jacobian after conversion to the local convention.
  double partner_abs_j; // Production partner Jacobian magnitude, unchanged by orientation conversion.
  double epsi_rz; // Normalized squared radial-tangent mismatch in the R-Z plane.
  double epsi_phi_raw; // Normalized squared radial-tangent phi mismatch; diagnostic only.
  double etheta_direction; // Poloidal-tangent R-Z direction mismatch, 2(1-cos(angle)).
  double etheta_magnitude; // Squared log ratio of poloidal-tangent R-Z magnitudes.
  double etheta_phi_raw; // Normalized squared poloidal-tangent phi mismatch; diagnostic only.
  double jacobian_magnitude; // Squared logarithm of the absolute-Jacobian ratio.
};

/**
 * Check the existing finite-value/sentinel bound used by interface diagnostics.
 *
 * @param val Sample value.
 * @return True when its absolute value is below 1e300.
 */
bool gk_geometry_interface_value_is_set(double val);

/**
 * Decode the lower/upper side of an oriented connection.
 *
 * @param edge Oriented topology edge.
 * @return Zero for lower, one for upper, or -1 for a physical boundary.
 */
int gk_geometry_interface_edge_index(enum gkyl_oriented_edge edge);

/**
 * Decode the tangential orientation of a connection.
 *
 * @param edge Oriented topology edge.
 * @return +1 or -1 for a connection, or zero for a physical boundary.
 */
int gk_geometry_interface_orientation(enum gkyl_oriented_edge edge);

/**
 * Express a partner sample in the local same-direction 2x convention.
 *
 * @param interface_dir Face-normal configuration direction.
 * @param orient_sign Tangential orientation, +1 or -1.
 * @param native Input partner record, GKYL_GK_GEO_INTERFACE_POINTWISE_NUM_FIELDS entries.
 * @param canonical Output transformed record of the same length.
 */
void gk_geometry_interface_canonicalize(
  int interface_dir, int orient_sign, const double *native, double *canonical
);

/**
 * Compute an integer power for tensor face-node indexing.
 *
 * @param base Integer base.
 * @param exponent Nonnegative exponent.
 * @return Base raised to the exponent.
 */
int gk_geometry_interface_int_pow(int base, int exponent);

/**
 * Sample the selected equilibrium and physical tangents on a geometry face.
 *
 * @param sbapp Borrowed single-block app, with host-accessible position map.
 * @param efit Borrowed equilibrium for the block.
 * @param use_cubics Whether the map uses cubic flux.
 * @param dir Face-normal configuration direction.
 * @param surf_idx Local surface-node index.
 * @param mc2p_nodal_fd Host position stencil array.
 * @param dxdz_nodal Host Cartesian tangent array.
 * @param jacobgeo_signed_nodal Host signed Jacobian array.
 * @param jacobgeo_nodal Host production Jacobian array.
 * @param record Output record of GKYL_GK_GEO_INTERFACE_POINTWISE_NUM_FIELDS doubles.
 */
void gk_geometry_interface_fill_record(
  const struct gkyl_gyrokinetic_app *sbapp, const struct gkyl_efit *efit, bool use_cubics, int dir,
  const int *surf_idx, const struct gkyl_array *mc2p_nodal_fd, const struct gkyl_array *dxdz_nodal,
  const struct gkyl_array *jacobgeo_signed_nodal, const struct gkyl_array *jacobgeo_nodal,
  double *record
);

/**
 * Determine whether a physical reference edge participates in a relaxed X-point cut.
 *
 * @param bgi Borrowed block declaration.
 * @param edge Physical lower/upper reference edge, zero or one.
 * @return True when the declared geometry enables that X-point cut.
 */
bool gk_geometry_interface_xptcut_active(const struct gkyl_gk_block_geom_info *bgi, int edge);

/**
 * Check whether two block types describe a supported X-point cut pair.
 *
 * @param local Local tokamak block type.
 * @param partner Partner tokamak block type.
 * @return True for a compatible pair.
 */
bool gk_geometry_interface_xptcut_pair(enum gkyl_tok_geo_type local, enum gkyl_tok_geo_type partner);

/**
 * Choose one deterministic owner of an interface for reporting/search.
 *
 * @param bid Local block ID.
 * @param dir Local face-normal direction.
 * @param edge Local edge index.
 * @param partner_bid Partner block ID.
 * @param partner_dir Partner face-normal direction.
 * @param partner_edge Partner edge index.
 * @return True if the local endpoint is lexicographically first.
 */
bool gk_geometry_interface_is_owner(
  int bid, int dir, int edge, int partner_bid, int partner_dir, int partner_edge
);

/**
 * Measure geometry agreement and objective terms without writing diagnostics.
 *
 * @param local Local interface record.
 * @param partner Partner record already expressed in the local convention.
 * @return Per-sample validity, constraints and mismatch terms.
 */
struct gk_geometry_interface_mismatch gk_geometry_interface_measure(
  const double *local, const double *partner
);

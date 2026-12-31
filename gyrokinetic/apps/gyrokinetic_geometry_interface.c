#include <gkyl_gyrokinetic_geometry_interface_priv.h>
#include <gkyl_gyrokinetic_priv.h>
#include <gkyl_efit.h>
#include <gkyl_dg_basis_ops.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

// Shared in-memory interface measurements for diagnostics and X-point cut optimization.
// These routines neither write files nor own solver or optimizer state.

bool
gk_geometry_interface_value_is_set(double val)
{
  union {
    double d;
    uint64_t u;
  } bits = {.d = val};
  union {
    double d;
    uint64_t u;
  } huge = {.d = 1.0e300};
  uint64_t abs_bits = bits.u & UINT64_C(0x7fffffffffffffff);
  return abs_bits < huge.u;
}

int
gk_geometry_interface_edge_index(enum gkyl_oriented_edge edge)
{
  switch (edge) {
    case GKYL_LOWER_POSITIVE:
    case GKYL_LOWER_NEGATIVE:
      return 0;
    case GKYL_UPPER_POSITIVE:
    case GKYL_UPPER_NEGATIVE:
      return 1;
    case GKYL_PHYSICAL:
      return -1;
  }
  return -1;
}

int
gk_geometry_interface_orientation(enum gkyl_oriented_edge edge)
{
  switch (edge) {
    case GKYL_LOWER_POSITIVE:
    case GKYL_UPPER_POSITIVE:
      return 1;
    case GKYL_LOWER_NEGATIVE:
    case GKYL_UPPER_NEGATIVE:
      return -1;
    case GKYL_PHYSICAL:
      return 0;
  }
  return 0;
}

// Canonical partner convention for a same-direction 2D connection:
//
//   local lower -> partner upper     local upper -> partner lower
//   positive: (cell,q) -> (cell,q), orientation sign +1
//   negative: (cell,q) -> (Ncell-1-cell,p-q), orientation sign -1
//
// Lower/upper selects the partner face but does not negate the coordinate
// derivative.  A negative connection reverses the one tangential logical
// coordinate.  Thus a psi-normal interface reverses partner e_theta, while a
// theta-normal interface reverses partner e_psi.  In either case the partner
// signed Jacobian receives the same orientation sign; |J| is unchanged.
void
gk_geometry_interface_canonicalize(
  int interface_dir, int orient_sign, const double *native, double *canonical
)
{
  memcpy(canonical, native, sizeof(double[GKYL_GK_GEO_INTERFACE_POINTWISE_NUM_FIELDS]));
  if (orient_sign >= 0) {
    return;
  }

  int first = interface_dir == 0 ? GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_R :
                                   GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_R;
  int last = interface_dir == 0 ? GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_Z :
                                  GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_Z;
  for (int f = first; f <= last; ++f) {
    canonical[f] = -canonical[f];
  }
  canonical[GKYL_GK_GEO_INTERFACE_POINTWISE_JACOBIAN_SIGNED] =
    -canonical[GKYL_GK_GEO_INTERFACE_POINTWISE_JACOBIAN_SIGNED];
}

int
gk_geometry_interface_int_pow(int base, int exponent)
{
  int result = 1;
  for (int i = 0; i < exponent; ++i) {
    result *= base;
  }
  return result;
}

// Evaluate the same equilibrium representation selected by tok_geo.c.  In
// particular, do not use the cubic interpolant when the map was constructed
// from the quadratic/DG representation.
static double
pointwise_eval_psi(const struct gkyl_efit *efit, bool use_cubics, double R, double Z)
{
  if (!efit || !gk_geometry_interface_value_is_set(R) || !gk_geometry_interface_value_is_set(Z)) {
    return 0.0;
  }

  if (use_cubics) {
    double xn[2] = {R, Z}, psi = 0.0;
    efit->evf->eval_cubic(0.0, xn, &psi, efit->evf->ctx);
    return psi;
  }

  int idx[2];
  idx[0] = GKYL_MIN2(
    efit->rzlocal.upper[0],
    GKYL_MAX2(
      efit->rzlocal.lower[0],
      efit->rzlocal.lower[0] + (int)floor((R - efit->rzgrid.lower[0]) / efit->rzgrid.dx[0])
    )
  );
  idx[1] = GKYL_MIN2(
    efit->rzlocal.upper[1],
    GKYL_MAX2(
      efit->rzlocal.lower[1],
      efit->rzlocal.lower[1] + (int)floor((Z - efit->rzgrid.lower[1]) / efit->rzgrid.dx[1])
    )
  );
  long loc = gkyl_range_idx(&efit->rzlocal, idx);
  const double *coeffs = gkyl_array_cfetch(efit->psizr, loc);
  double xc[2], eta[2];
  gkyl_rect_grid_cell_center(&efit->rzgrid, idx, xc);
  eta[0] = (R - xc[0]) / (0.5 * efit->rzgrid.dx[0]);
  eta[1] = (Z - xc[1]) / (0.5 * efit->rzgrid.dx[1]);
  return efit->rzbasis.eval_expand(eta, coeffs);
}

// Recover the radial logical coordinate used by gkyl_tok_geo_calc_surface.
// The current surface-node construction is reliable for p1, which is also
// the polynomial order used by the multiblock X-point cases diagnosed here.
static double
pointwise_requested_psi(const struct gkyl_gyrokinetic_app *sbapp, int dir, const int *surf_idx)
{
  int poly_order = sbapp->basis.poly_order;
  if (poly_order != 1) {
    return 0.0;
  }

  double dx = sbapp->grid.dx[0];
  double logical_lower =
    sbapp->grid.lower[0] + (sbapp->local.lower[0] - sbapp->global.lower[0]) * dx;
  double logical_psi;
  if (dir == 0) {
    int node = surf_idx[0] - sbapp->gk_geom->nrange_surf[dir].lower[0];
    logical_psi = logical_lower + node * dx;
  } else {
    int node = surf_idx[0] - sbapp->gk_geom->nrange_surf[dir].lower[0];
    int cell = node / 2, quad_node = node % 2;
    double eta = quad_node == 0 ? -1.0 / sqrt(3.0) : 1.0 / sqrt(3.0);
    logical_psi = logical_lower + (cell + 0.5 * (1.0 + eta)) * dx;
  }

  double requested_psi = 0.0;
  sbapp->position_map->maps[0](0.0, &logical_psi, &requested_psi, sbapp->position_map->ctxs[0]);
  return requested_psi;
}

void
gk_geometry_interface_fill_record(
  const struct gkyl_gyrokinetic_app *sbapp, const struct gkyl_efit *efit, bool use_cubics, int dir,
  const int *surf_idx, const struct gkyl_array *mc2p_nodal_fd, const struct gkyl_array *dxdz_nodal,
  const struct gkyl_array *jacobgeo_signed_nodal, const struct gkyl_array *jacobgeo_nodal,
  double *record
)
{
  long loc = gkyl_range_idx(&sbapp->gk_geom->nrange_surf[dir], surf_idx);
  const double *position = gkyl_array_cfetch(mc2p_nodal_fd, loc);
  const double *tangents = gkyl_array_cfetch(dxdz_nodal, loc);
  const double *jacobian_signed = gkyl_array_cfetch(jacobgeo_signed_nodal, loc);
  const double *jacobian_abs = gkyl_array_cfetch(jacobgeo_nodal, loc);

  double R = position[0], Z = position[1], phi = position[2];
  double cos_phi = cos(phi), sin_phi = sin(phi);
  double requested_psi = pointwise_requested_psi(sbapp, dir, surf_idx);
  double evaluated_psi = pointwise_eval_psi(efit, use_cubics, R, Z);

  record[GKYL_GK_GEO_INTERFACE_POINTWISE_R] = R;
  record[GKYL_GK_GEO_INTERFACE_POINTWISE_Z] = Z;
  record[GKYL_GK_GEO_INTERFACE_POINTWISE_PHI] = phi;
  record[GKYL_GK_GEO_INTERFACE_POINTWISE_PSI_REQUESTED] = requested_psi;
  record[GKYL_GK_GEO_INTERFACE_POINTWISE_PSI_EVALUATED] = evaluated_psi;
  record[GKYL_GK_GEO_INTERFACE_POINTWISE_PSI_RESIDUAL] = evaluated_psi - requested_psi;

  // dxdz_nodal stores Cartesian e_psi in components 0:2 and Cartesian
  // e_theta in components 6:8.  Rotate those physical vectors to the
  // cylindrical basis at the stored phi before writing them.
  record[GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_R] = cos_phi * tangents[0] + sin_phi * tangents[1];
  record[GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_PHI] = -sin_phi * tangents[0] + cos_phi * tangents[1];
  record[GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_Z] = tangents[2];
  record[GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_R] = cos_phi * tangents[6] + sin_phi * tangents[7];
  record[GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_PHI] =
    -sin_phi * tangents[6] + cos_phi * tangents[7];
  record[GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_Z] = tangents[8];
  record[GKYL_GK_GEO_INTERFACE_POINTWISE_JACOBIAN_SIGNED] = jacobian_signed[0];
  record[GKYL_GK_GEO_INTERFACE_POINTWISE_JACOBIAN_ABS] = jacobian_abs[0];

  bool valid = sbapp->basis.poly_order == 1;
  for (int f = GKYL_GK_GEO_INTERFACE_POINTWISE_R; f < GKYL_GK_GEO_INTERFACE_POINTWISE_NUM_FIELDS;
       ++f) {
    valid = valid && gk_geometry_interface_value_is_set(record[f]);
  }
  record[GKYL_GK_GEO_INTERFACE_POINTWISE_VALID] = valid ? 1.0 : 0.0;
}

bool
gk_geometry_interface_xptcut_active(const struct gkyl_gk_block_geom_info *bgi, int edge)
{
  if (bgi->geometry.geometry_id != GKYL_GEOMETRY_TOKAMAK) {
    return false;
  }
  if (edge != 0 && edge != 1) {
    return false;
  }
  const struct gkyl_tok_geo_grid_inp *inp = &bgi->geometry.tok_grid_info;
  if (!inp->straight_xpt_ray || !inp->relaxed_xptcut) {
    return false;
  }

  switch (inp->ftype) {
    // Double-null lower-X-point-adjacent single-X-point cut ftypes.
    case GKYL_GEOMETRY_TOKAMAK_PF_LO_R:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO:
      return edge == 1;
    case GKYL_GEOMETRY_TOKAMAK_PF_LO_L:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO:
      return edge == 0;
    // Double-null upper-X-point-adjacent single-X-point cut ftypes.
    case GKYL_GEOMETRY_TOKAMAK_PF_UP_R:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP:
      return edge == 0;
    case GKYL_GEOMETRY_TOKAMAK_PF_UP_L:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP:
      return edge == 1;
    // Double-null blocks adjacent to both X-points (one edge each).
    case GKYL_GEOMETRY_TOKAMAK_CORE_L:
    case GKYL_GEOMETRY_TOKAMAK_CORE_R:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID:
      return true;
    // Self-periodic single-null core: both edges are the same
    // X-point-adjacent periodic wrap (see tok_relax_xptcut_point's
    // uniform-weight handling of this ftype).
    case GKYL_GEOMETRY_TOKAMAK_CORE:
      return true;
    default:
      return false;
  }
}

bool
gk_geometry_interface_xptcut_pair(enum gkyl_tok_geo_type local, enum gkyl_tok_geo_type partner)
{
  return ((local == GKYL_GEOMETRY_TOKAMAK_CORE_L && partner == GKYL_GEOMETRY_TOKAMAK_CORE_R) ||
          (local == GKYL_GEOMETRY_TOKAMAK_CORE_R && partner == GKYL_GEOMETRY_TOKAMAK_CORE_L)) ||
         (local == GKYL_GEOMETRY_TOKAMAK_CORE && partner == GKYL_GEOMETRY_TOKAMAK_CORE) ||
         ((local == GKYL_GEOMETRY_TOKAMAK_PF_LO_R && partner == GKYL_GEOMETRY_TOKAMAK_PF_LO_L) ||
          (local == GKYL_GEOMETRY_TOKAMAK_PF_LO_L && partner == GKYL_GEOMETRY_TOKAMAK_PF_LO_R)) ||
         ((local == GKYL_GEOMETRY_TOKAMAK_PF_UP_R && partner == GKYL_GEOMETRY_TOKAMAK_PF_UP_L) ||
          (local == GKYL_GEOMETRY_TOKAMAK_PF_UP_L && partner == GKYL_GEOMETRY_TOKAMAK_PF_UP_R)) ||
         ((local == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO &&
           partner == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID) ||
          (local == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID &&
           partner == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO)) ||
         ((local == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID &&
           partner == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP) ||
          (local == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP &&
           partner == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID)) ||
         ((local == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID &&
           partner == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO) ||
          (local == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO &&
           partner == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID)) ||
         ((local == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP &&
           partner == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID) ||
          (local == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID &&
           partner == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP));
}

bool
gk_geometry_interface_is_owner(
  int bid, int dir, int edge, int partner_bid, int partner_dir, int partner_edge
)
{
  if (bid != partner_bid) {
    return bid < partner_bid;
  }
  if (dir != partner_dir) {
    return dir < partner_dir;
  }
  return edge < partner_edge;
}

struct gk_geometry_interface_mismatch
gk_geometry_interface_measure(const double *local, const double *partner)
{
  struct gk_geometry_interface_mismatch mismatch = {0};
  mismatch.local_valid = local[GKYL_GK_GEO_INTERFACE_POINTWISE_VALID] == 1.0;
  mismatch.partner_valid = partner[GKYL_GK_GEO_INTERFACE_POINTWISE_VALID] == 1.0;
  if (!mismatch.local_valid || !mismatch.partner_valid) {
    return mismatch;
  }

  double dr = local[GKYL_GK_GEO_INTERFACE_POINTWISE_R] - partner[GKYL_GK_GEO_INTERFACE_POINTWISE_R];
  double dz = local[GKYL_GK_GEO_INTERFACE_POINTWISE_Z] - partner[GKYL_GK_GEO_INTERFACE_POINTWISE_Z];
  mismatch.position = hypot(dr, dz);
  mismatch.position_scale = fmax(
    1.0,
    fmax(
      hypot(local[GKYL_GK_GEO_INTERFACE_POINTWISE_R], local[GKYL_GK_GEO_INTERFACE_POINTWISE_Z]),
      hypot(partner[GKYL_GK_GEO_INTERFACE_POINTWISE_R], partner[GKYL_GK_GEO_INTERFACE_POINTWISE_Z])
    )
  );
  mismatch.local_flux_residual = local[GKYL_GK_GEO_INTERFACE_POINTWISE_PSI_RESIDUAL];
  mismatch.partner_flux_residual = partner[GKYL_GK_GEO_INTERFACE_POINTWISE_PSI_RESIDUAL];
  mismatch.requested_flux_mismatch = fabs(
    local[GKYL_GK_GEO_INTERFACE_POINTWISE_PSI_REQUESTED] -
    partner[GKYL_GK_GEO_INTERFACE_POINTWISE_PSI_REQUESTED]
  );

  mismatch.local_signed_j = local[GKYL_GK_GEO_INTERFACE_POINTWISE_JACOBIAN_SIGNED];
  mismatch.local_abs_j = local[GKYL_GK_GEO_INTERFACE_POINTWISE_JACOBIAN_ABS];
  mismatch.partner_signed_j = partner[GKYL_GK_GEO_INTERFACE_POINTWISE_JACOBIAN_SIGNED];
  mismatch.partner_abs_j = partner[GKYL_GK_GEO_INTERFACE_POINTWISE_JACOBIAN_ABS];
  mismatch.local_abs_signed_consistent =
    mismatch.local_abs_j > 0.0 && mismatch.local_signed_j != 0.0 &&
    fabs(mismatch.local_abs_j - fabs(mismatch.local_signed_j)) <=
      1e-12 * fmax(1.0, mismatch.local_abs_j);
  mismatch.partner_abs_signed_consistent =
    mismatch.partner_abs_j > 0.0 && mismatch.partner_signed_j != 0.0 &&
    fabs(mismatch.partner_abs_j - fabs(mismatch.partner_signed_j)) <=
      1e-12 * fmax(1.0, mismatch.partner_abs_j);

  double local_epsi = hypot(
    local[GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_R], local[GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_Z]
  );
  double partner_epsi = hypot(
    partner[GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_R], partner[GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_Z]
  );
  double epsi_scale = hypot(local_epsi, partner_epsi) / sqrt(2.0);
  double local_etheta = hypot(
    local[GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_R], local[GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_Z]
  );
  double partner_etheta = hypot(
    partner[GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_R],
    partner[GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_Z]
  );
  double etheta_scale = hypot(local_etheta, partner_etheta) / sqrt(2.0);
  mismatch.objective_sample_valid =
    gkyl_is_dfinite(epsi_scale) && epsi_scale > 0.0 && gkyl_is_dfinite(etheta_scale) &&
    etheta_scale > 0.0 && gkyl_is_dfinite(local_etheta) && local_etheta > 0.0 &&
    gkyl_is_dfinite(partner_etheta) && partner_etheta > 0.0 &&
    gkyl_is_dfinite(mismatch.local_abs_j) && mismatch.local_abs_j > 0.0 &&
    gkyl_is_dfinite(mismatch.partner_abs_j) && mismatch.partner_abs_j > 0.0;
  if (mismatch.objective_sample_valid) {
    double depsi_r = local[GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_R] -
                     partner[GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_R];
    double depsi_z = local[GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_Z] -
                     partner[GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_Z];
    double depsi_phi = local[GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_PHI] -
                       partner[GKYL_GK_GEO_INTERFACE_POINTWISE_EPSI_PHI];
    double depsi_r_normalized = depsi_r / epsi_scale;
    double depsi_z_normalized = depsi_z / epsi_scale;
    double depsi_phi_normalized = depsi_phi / epsi_scale;
    mismatch.epsi_rz =
      depsi_r_normalized * depsi_r_normalized + depsi_z_normalized * depsi_z_normalized;
    mismatch.epsi_phi_raw = depsi_phi_normalized * depsi_phi_normalized;

    double cos_angle = (local[GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_R] / local_etheta) *
                         (partner[GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_R] / partner_etheta) +
                       (local[GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_Z] / local_etheta) *
                         (partner[GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_Z] / partner_etheta);
    cos_angle = fmax(-1.0, fmin(1.0, cos_angle));
    mismatch.etheta_direction = 2.0 * (1.0 - cos_angle);
    double log_etheta_ratio = log(local_etheta) - log(partner_etheta);
    mismatch.etheta_magnitude = log_etheta_ratio * log_etheta_ratio;
    double detheta_phi = local[GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_PHI] -
                         partner[GKYL_GK_GEO_INTERFACE_POINTWISE_ETHETA_PHI];
    double detheta_phi_normalized = detheta_phi / etheta_scale;
    mismatch.etheta_phi_raw = detheta_phi_normalized * detheta_phi_normalized;
    double log_j_ratio = log(mismatch.local_abs_j) - log(mismatch.partner_abs_j);
    mismatch.jacobian_magnitude = log_j_ratio * log_j_ratio;
    mismatch.objective_sample_valid =
      gkyl_is_dfinite(mismatch.epsi_rz) && gkyl_is_dfinite(mismatch.epsi_phi_raw) &&
      gkyl_is_dfinite(mismatch.etheta_direction) && gkyl_is_dfinite(mismatch.etheta_magnitude) &&
      gkyl_is_dfinite(mismatch.etheta_phi_raw) && gkyl_is_dfinite(mismatch.jacobian_magnitude);
  }

  double flux_scale = fmax(
    1.0, fmax(
           fabs(local[GKYL_GK_GEO_INTERFACE_POINTWISE_PSI_REQUESTED]),
           fabs(partner[GKYL_GK_GEO_INTERFACE_POINTWISE_PSI_REQUESTED])
         )
  );
  mismatch.geometry_constraints_valid =
    mismatch.position <= 1e-10 * mismatch.position_scale &&
    fabs(mismatch.local_flux_residual) <= 1e-10 * flux_scale &&
    fabs(mismatch.partner_flux_residual) <= 1e-10 * flux_scale &&
    mismatch.requested_flux_mismatch <= 1e-12 * flux_scale &&
    mismatch.local_abs_signed_consistent && mismatch.partner_abs_signed_consistent;
  return mismatch;
}

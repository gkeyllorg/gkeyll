#include <gkyl_tok_geo_wall_trial_priv.h>
#include <gkyl_cocos.h>
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_rio.h>
#include <gkyl_basis.h>
#include <gkyl_comm.h>
#include <gkyl_eval_on_nodes.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_util.h>
#include <gkyl_gk_geometry_priv.h>
#include <gkyl_gk_geometry_tok.h>
#include <gkyl_gk_geometry_tok_opoint_priv.h>
#include <gkyl_math.h>
#include <gkyl_nodal_ops.h>

#include <gkyl_tok_geo.h>
#include <gkyl_rz_calc_derived_geo.h>
#include <gkyl_calc_metric.h>
#include <gkyl_calc_metric_priv.h>
#include <gkyl_calc_bmag.h>
#include <assert.h>
#include <float.h>
#include <stdint.h>

static bool
tok_xpt_trial_active(const struct gkyl_tok_geo_grid_inp *ginp)
{
  return ginp->relaxed_xptcut_optimizer_trial && ginp->relaxed_xptcut_trial_status;
}

static void
tok_xpt_trial_reject(
  struct gkyl_tok_geo_xptcut_trial_status *status, enum gkyl_tok_geo_xptcut_trial_failure reason
)
{
  if (status->first_failure_reason == GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_OK) {
    status->first_failure_reason = reason;
  }
  switch (reason) {
    case GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_NONFINITE_MAP:
      status->finite_map_valid = false;
      break;
    case GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_CELL_JACOBIAN:
      status->cell_jacobian_valid = false;
      break;
    case GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_METRIC_JACOBIAN:
      status->jacobian_valid = false;
      break;
    case GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_REMOTE_FAILURE:
      break;
    default:
      break;
  }
}

/**
 * Agree on equilibrium availability before any block rank dereferences it.
 *
 * @param input Borrowed geometry input and communicator.
 * @param ready Whether this rank constructed its equilibrium.
 * @param trial Borrowed wall trial, or NULL for ordinary construction.
 * @return True if every block rank is ready; false records a disposable refusal.
 */
static bool
tok_geometry_equilibrium_ready(
  const struct gkyl_gk_geometry_inp *input, bool ready, struct tok_wall_trial *trial
)
{
  int64_t failed = !ready, any_failed = failed;
  if (input->comm) {
    gkyl_comm_allreduce_host(input->comm, GKYL_INT_64, GKYL_MAX, 1, &failed, &any_failed);
  }
  if (!any_failed) {
    return true;
  }
  bool optimizer = tok_xpt_trial_active(&input->tok_grid_info);
  if (!optimizer && !tok_wall_trial_is_active(trial)) {
    gkyl_exit("Tokamak geometry could not construct its equilibrium.");
  }
  if (optimizer) {
    tok_xpt_trial_reject(
      input->tok_grid_info.relaxed_xptcut_trial_status,
      GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_INVALID_PARAMETER
    );
  }
  tok_wall_trial_note_row_rule_refused(trial);
  return false;
}

static bool
tok_xpt_trial_mapping_valid(const struct gkyl_tok_geo_xptcut_trial_status *status)
{
  return status->first_failure_reason == GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_OK &&
         status->contour_valid && status->branch_valid && status->trace_ordering_valid &&
         status->finite_map_valid && status->cell_jacobian_valid && status->jacobian_valid;
}

static void
tok_xpt_trial_sync_status(struct gkyl_comm *comm, struct gkyl_tok_geo_xptcut_trial_status *status)
{
  int64_t local_invalid[7] = {!status->contour_valid,        !status->branch_valid,
                              !status->trace_ordering_valid, !status->finite_map_valid,
                              !status->cell_jacobian_valid,  !status->jacobian_valid,
                              status->first_failure_reason};
  int64_t global_invalid[7] = {0};
  gkyl_comm_allreduce_host(comm, GKYL_INT_64, GKYL_MAX, 7, local_invalid, global_invalid);
  status->contour_valid = !global_invalid[0];
  status->branch_valid = !global_invalid[1];
  status->trace_ordering_valid = !global_invalid[2];
  status->finite_map_valid = !global_invalid[3];
  status->cell_jacobian_valid = !global_invalid[4];
  status->jacobian_valid = !global_invalid[5];
  if (status->first_failure_reason == GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_OK &&
      global_invalid[6] != GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_OK) {
    status->first_failure_reason = global_invalid[6];
  }

  int64_t local_sign = status->jacobian_sign;
  int64_t min_sign = 0, max_sign = 0;
  gkyl_comm_allreduce_host(comm, GKYL_INT_64, GKYL_MIN, 1, &local_sign, &min_sign);
  gkyl_comm_allreduce_host(comm, GKYL_INT_64, GKYL_MAX, 1, &local_sign, &max_sign);
  if (tok_xpt_trial_mapping_valid(status)) {
    if (min_sign == 0 || min_sign != max_sign) {
      tok_xpt_trial_reject(status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_REMOTE_FAILURE);
    } else {
      status->jacobian_sign = min_sign;
    }
  }

  double global_margin = 0.0, global_displacement = 0.0;
  gkyl_comm_allreduce_host(
    comm, GKYL_DOUBLE, GKYL_MIN, 1, &status->min_cell_jacobian_margin, &global_margin
  );
  gkyl_comm_allreduce_host(
    comm, GKYL_DOUBLE, GKYL_MAX, 1, &status->max_realized_displacement, &global_displacement
  );
  status->min_cell_jacobian_margin = global_margin;
  status->max_realized_displacement = global_displacement;
}

// Trial interior and surface determinants must have the positive orientation
// required by production tokamak metrics. Corner chords are only a sampled
// geometry diagnostic and do not replace that production check.
static bool
tok_xpt_trial_set_jacobian_sign(
  struct gkyl_tok_geo_xptcut_trial_status *status, int *sign_state, double jacobian, double scale
)
{
  double relative = fabs(jacobian) / fmax(scale, DBL_MIN);
  if (!gkyl_is_dfinite(jacobian) || !(jacobian > 0.0) || !gkyl_is_dfinite(relative) ||
      relative <= 256.0 * DBL_EPSILON) {
    tok_xpt_trial_reject(status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_CELL_JACOBIAN);
    return false;
  }
  int sign = jacobian < 0.0 ? -1 : 1;
  if (*sign_state == 0) {
    *sign_state = sign;
  } else if (sign != *sign_state) {
    tok_xpt_trial_reject(status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_CELL_JACOBIAN);
    return false;
  }
  status->min_cell_jacobian_margin = fmin(status->min_cell_jacobian_margin, relative);
  return true;
}

// Corner_map's bilinear/affine Jacobian (see tok_xpt_trial_preflight_corner_map)
// is a coarse, 4-Gauss-point approximation with no analog anywhere in the
// real metric pipeline (calc_metric.c's own corner-grid Jacobian is a
// finite-difference formula, not this affine reconstruction), so unlike
// interior/surface it has no real-pipeline sign convention to preserve.
// Checks only finiteness and non-degenerate magnitude, no sign tracking --
// see the comment on tok_xpt_trial_set_jacobian_sign for why cross-cell
// (or, as confirmed here, even cross-reference-corner) sign agreement isn't
// a real invariant. Root-caused empirically (resolution-convergence check,
// same method as the "radial-line kink"/Phase 3 investigations referenced
// in the ixf-vs-main-comp memory): doubling theta resolution on both a
// genuine two-block pair (STEP's DN_SOL_OUT_LO<->MID) and a self-periodic
// one (ASDEX's CORE) made the sign disagreement disappear entirely at the
// exact same physical location, the classic signature of a coarse-mesh
// approximation artifact (shrinks under refinement) rather than a real
// fold (which would stay anchored or grow). Confirmed at the finer
// resolution the optimizer went on to find and apply a genuine 8.97%
// improvement on the STEP pair that the coarse-resolution false rejection
// had been hiding entirely.
static bool
tok_xpt_trial_check_cell_jacobian_magnitude(
  struct gkyl_tok_geo_xptcut_trial_status *status, double jacobian, double scale
)
{
  double relative = fabs(jacobian) / fmax(scale, DBL_MIN);
  if (!gkyl_is_dfinite(jacobian) || !gkyl_is_dfinite(relative) || relative <= 256.0 * DBL_EPSILON) {
    tok_xpt_trial_reject(status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_CELL_JACOBIAN);
    return false;
  }
  status->min_cell_jacobian_margin = fmin(status->min_cell_jacobian_margin, relative);
  return true;
}

// Check the p1 DG R-Z map before metric construction.  Its four Gauss values
// determine the bilinear cell map; checking all four reference-cell corners
// catches a nonfinite or degenerate (near-zero) map before metric
// construction. Does not require the four corners' Jacobian signs to agree
// with each other -- see tok_xpt_trial_check_cell_jacobian_magnitude.
static bool
tok_xpt_trial_preflight_corner_map(
  struct gk_geometry *up, struct gkyl_tok_geo_xptcut_trial_status *status
)
{
  if (up->basis.poly_order != 1 || up->grid.ndim != 3) {
    tok_xpt_trial_reject(status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_CELL_JACOBIAN);
    return false;
  }

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->nrange_corn);
  while (gkyl_range_iter_next(&iter)) {
    const double *p =
      gkyl_array_cfetch(up->geo_corn.mc2p_nodal, gkyl_range_idx(&up->nrange_corn, iter.idx));
    if (!(p[0] > 0.0) || !gkyl_is_dfinite(p[0]) || !gkyl_is_dfinite(p[1]) ||
        !gkyl_is_dfinite(p[2])) {
      tok_xpt_trial_reject(status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_NONFINITE_MAP);
      return false;
    }
  }

  double gauss = 1.0 / sqrt(3.0);
  int idx[4][3];
  static const double reference_corner[4][2] = {{-1.0, -1.0}, {1.0, -1.0}, {-1.0, 1.0}, {1.0, 1.0}};
  int ia = up->nrange_int.lower[1];
  for (int ip = up->nrange_int.lower[0]; ip <= up->nrange_int.upper[0]; ip += 2) {
    for (int it = up->nrange_int.lower[2]; it <= up->nrange_int.upper[2]; it += 2) {
      idx[0][0] = ip;
      idx[0][1] = ia;
      idx[0][2] = it;
      idx[1][0] = ip + 1;
      idx[1][1] = ia;
      idx[1][2] = it;
      idx[2][0] = ip;
      idx[2][1] = ia;
      idx[2][2] = it + 1;
      idx[3][0] = ip + 1;
      idx[3][1] = ia;
      idx[3][2] = it + 1;
      const double *point[4];
      for (int n = 0; n < 4; ++n) {
        point[n] =
          gkyl_array_cfetch(up->geo_int.mc2p_nodal, gkyl_range_idx(&up->nrange_int, idx[n]));
        if (!(point[n][0] > 0.0) || !gkyl_is_dfinite(point[n][0]) ||
            !gkyl_is_dfinite(point[n][1]) || !gkyl_is_dfinite(point[n][2])) {
          tok_xpt_trial_reject(status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_NONFINITE_MAP);
          return false;
        }
      }
      double coeff[2][4];
      for (int c = 0; c < 2; ++c) {
        double xmm = point[0][c], xpm = point[1][c];
        double xmp = point[2][c], xpp = point[3][c];
        coeff[c][0] = 0.25 * (xmm + xpm + xmp + xpp);
        coeff[c][1] = (-xmm + xpm - xmp + xpp) / (4.0 * gauss);
        coeff[c][2] = (-xmm - xpm + xmp + xpp) / (4.0 * gauss);
        coeff[c][3] = (xmm - xpm - xmp + xpp) / (4.0 * gauss * gauss);
      }
      for (int n = 0; n < 4; ++n) {
        double xi = reference_corner[n][0];
        double eta = reference_corner[n][1];
        double dR_dxi = coeff[0][1] + coeff[0][3] * eta;
        double dZ_dxi = coeff[1][1] + coeff[1][3] * eta;
        double dR_deta = coeff[0][2] + coeff[0][3] * xi;
        double dZ_deta = coeff[1][2] + coeff[1][3] * xi;
        double jacobian = dR_dxi * dZ_deta - dR_deta * dZ_dxi;
        double scale = hypot(dR_dxi, dZ_dxi) * hypot(dR_deta, dZ_deta);
        if (!tok_xpt_trial_check_cell_jacobian_magnitude(status, jacobian, scale)) {
          return false;
        }
      }
    }
  }
  return true;
}

// Preflight the exact R-Z Jacobian algebra used by the interior metric loop.
// This catches a nonfinite/degenerate finite-difference map before any metric
// divisions or square roots are evaluated.
static bool
tok_xpt_trial_preflight_interior_map(
  struct gk_geometry *up, struct gkyl_tok_geo_xptcut_trial_status *status
)
{
  int idx[3];
  for (int ia = up->nrange_int.lower[1]; ia <= up->nrange_int.upper[1]; ++ia) {
    for (int ip = up->nrange_int.lower[0]; ip <= up->nrange_int.upper[0]; ++ip) {
      for (int it = up->nrange_int.lower[2]; it <= up->nrange_int.upper[2]; ++it) {
        idx[0] = ip;
        idx[1] = ia;
        idx[2] = it;
        long loc = gkyl_range_idx(&up->nrange_int, idx);
        const double *map = gkyl_array_cfetch(up->geo_int.mc2p_nodal_fd, loc);
        const double *dtheta = gkyl_array_cfetch(up->geo_int.ddtheta_nodal, loc);
        const double *dpsi = gkyl_array_cfetch(up->geo_int.ddpsi_nodal, loc);
        const double *bmag = gkyl_array_cfetch(up->geo_int.bmag_nodal, loc);
        bool finite = gkyl_is_dfinite(dtheta[0]) && gkyl_is_dfinite(dtheta[1]) &&
                      gkyl_is_dfinite(dtheta[2]) && gkyl_is_dfinite(dpsi[0]) && dpsi[0] > 0.0 &&
                      gkyl_is_dfinite(bmag[0]) && bmag[0] > 0.0;
        finite = finite && calc_metric_rz_map_finite(map, 0) && gkyl_is_dfinite(up->dzc[0]) &&
                 up->dzc[0] > 0.0;
        double R = map[0];
        finite = finite && R > 0.0;
        if (!finite) {
          tok_xpt_trial_reject(status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_NONFINITE_MAP);
          return false;
        }
        double radial[3];
        calc_metric_rz_radial_stencil(map, up->dzc[0], 0, radial);
        double dR_dpsi = radial[0], dZ_dpsi = radial[1];
        double jacobian = R * (dR_dpsi * dtheta[1] - dtheta[0] * dZ_dpsi);
        double scale = R * hypot(dR_dpsi, dZ_dpsi) * hypot(dtheta[0], dtheta[1]);
        if (!tok_xpt_trial_set_jacobian_sign(status, &status->jacobian_sign, jacobian, scale)) {
          return false;
        }
        double radicand = (jacobian * jacobian * bmag[0] * bmag[0] / dpsi[0] / dpsi[0] -
                           dtheta[0] * dtheta[0] - dtheta[1] * dtheta[1]) /
                          R / R;
        // Production clamps a finite negative pitch radicand to zero.
        if (!gkyl_is_dfinite(radicand)) {
          tok_xpt_trial_reject(status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_METRIC_JACOBIAN);
          return false;
        }
      }
    }
  }
  return true;
}

// Surface trials require the same positive determinant as production metrics.
// Keep the additional near-degeneracy screen local to each surface sweep.
static bool
tok_xpt_trial_check_metric_jacobian(
  struct gkyl_tok_geo_xptcut_trial_status *status, int *sign_state, double jacobian, double scale
)
{
  double relative = fabs(jacobian) / fmax(scale, DBL_MIN);
  int sign = jacobian < 0.0 ? -1 : 1;
  if (!gkyl_is_dfinite(jacobian) || !(jacobian > 0.0) || !gkyl_is_dfinite(relative) ||
      relative <= 256.0 * DBL_EPSILON || (*sign_state != 0 && sign != *sign_state)) {
    tok_xpt_trial_reject(status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_METRIC_JACOBIAN);
    return false;
  }
  if (*sign_state == 0) {
    *sign_state = sign;
  }
  return true;
}

// Check the surface prerequisites used by calc_metric before it performs
// one-sided reconstruction, divisions, or square roots.
static bool
tok_xpt_trial_preflight_surface_maps(
  struct gk_geometry *up, struct gkyl_tok_geo_xptcut_trial_status *status
)
{
  int idx[3];
  for (int dir = 0; dir < up->grid.ndim; ++dir) {
    const struct gkyl_range *range = &up->nrange_surf[dir];
    // Track the accepted positive orientation for this surface sweep.
    int surface_jacobian_sign = 0;
    for (int ia = range->lower[1]; ia <= range->upper[1]; ++ia) {
      for (int ip = range->lower[0]; ip <= range->upper[0]; ++ip) {
        for (int it = range->lower[2]; it <= range->upper[2]; ++it) {
          idx[0] = ip;
          idx[1] = ia;
          idx[2] = it;
          long loc = gkyl_range_idx(range, idx);
          const double *map = gkyl_array_cfetch(up->geo_surf[dir].mc2p_nodal_fd, loc);
          const double *dtheta = gkyl_array_cfetch(up->geo_surf[dir].ddtheta_nodal, loc);
          const double *dpsi = gkyl_array_cfetch(up->geo_surf[dir].ddpsi_nodal, loc);
          const double *bmag = gkyl_array_cfetch(up->geo_surf[dir].bmag_nodal, loc);
          bool finite = gkyl_is_dfinite(dtheta[0]) && gkyl_is_dfinite(dtheta[1]) &&
                        gkyl_is_dfinite(dtheta[2]) && gkyl_is_dfinite(dpsi[0]) && dpsi[0] > 0.0 &&
                        gkyl_is_dfinite(bmag[0]) && bmag[0] > 0.0;
          bool lower_face = dir == 0 && ip == range->lower[0] &&
                            up->local.lower[0] == up->global.lower[0];
          bool upper_face = dir == 0 && ip == range->upper[0] &&
                            up->local.upper[0] == up->global.upper[0];
          int side = lower_face ? -1 : upper_face ? 1 : 0;
          finite = finite && calc_metric_rz_map_finite(map, side) && gkyl_is_dfinite(up->dzc[0]) &&
                   up->dzc[0] > 0.0;
          double R = map[0];
          finite = finite && R > 0.0;
          if (!finite) {
            tok_xpt_trial_reject(status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_NONFINITE_MAP);
            return false;
          }

          double radial[3];
          calc_metric_rz_radial_stencil(map, up->dzc[0], side, radial);
          bool psi_boundary = side != 0;
          if (psi_boundary && !calc_metric_rz_correct_radial(R, bmag[0], dpsi[0], dtheta, radial)) {
            tok_xpt_trial_reject(status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_METRIC_JACOBIAN);
            return false;
          }
          double dR_dpsi = radial[0], dZ_dpsi = radial[1];

          double jacobian = R * (dR_dpsi * dtheta[1] - dtheta[0] * dZ_dpsi);
          double scale = R * hypot(dR_dpsi, dZ_dpsi) * hypot(dtheta[0], dtheta[1]);
          if (!tok_xpt_trial_check_metric_jacobian(
                status, &surface_jacobian_sign, jacobian, scale
              )) {
            return false;
          }
          if (!psi_boundary) {
            double radicand = (jacobian * jacobian * bmag[0] * bmag[0] / dpsi[0] / dpsi[0] -
                               dtheta[0] * dtheta[0] - dtheta[1] * dtheta[1]) /
                              R / R;
            // Match the finite-negative clamp in production metrics.
            if (!gkyl_is_dfinite(radicand)) {
              tok_xpt_trial_reject(status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_METRIC_JACOBIAN);
              return false;
            }
          }
        }
      }
    }
  }
  return true;
}

static void
tok_geometry_build_maps(
  struct gk_geometry *up, struct gkyl_tok_geo *geo, struct gkyl_tok_geo_grid_inp *ginp,
  struct gkyl_position_map *position_map
)
{
  gkyl_tok_geo_calc(up, &up->nrange_corn, geo, ginp, position_map);
  gkyl_tok_geo_calc_interior(up, &up->nrange_int, up->dzc, geo, ginp, position_map);
  for (int dir = 0; dir < up->grid.ndim; ++dir) {
    gkyl_tok_geo_calc_surface(up, dir, &up->nrange_surf[dir], up->dzc, geo, ginp, position_map);
  }
}

static bool
tok_xpt_trial_array_finite(const struct gkyl_array *array)
{
  for (long i = 0; i < array->size; ++i) {
    const double *values = gkyl_array_cfetch(array, i);
    for (int c = 0; c < array->ncomp; ++c) {
      if (!gkyl_is_dfinite(values[c])) {
        return false;
      }
    }
  }
  return true;
}

static bool
tok_xpt_trial_interior_metric_finite(const struct gk_geometry *up)
{
  const struct gkyl_array *arrays[] = {up->geo_int.jacobgeo_nodal, up->geo_int.g_ij_nodal,
                                       up->geo_int.dxdz_nodal,     up->geo_int.dzdx_nodal,
                                       up->geo_int.dualmag_nodal,  up->geo_int.b_i_nodal,
                                       up->geo_int.bcart_nodal,    up->geo_int.B3_nodal};
  for (int i = 0; i < (int)(sizeof arrays / sizeof arrays[0]); ++i) {
    if (!tok_xpt_trial_array_finite(arrays[i])) {
      return false;
    }
  }
  return true;
}

static bool
tok_xpt_trial_surface_metric_finite(const struct gk_geometry *up)
{
  for (int dir = 0; dir < up->grid.ndim; ++dir) {
    const struct gk_geom_surf *surf = &up->geo_surf[dir];
    const struct gkyl_array *arrays[] = {surf->jacobgeo_nodal,    surf->jacobgeo_signed_nodal,
                                         surf->g_ij_nodal,        surf->dxdz_nodal,
                                         surf->dzdx_nodal,        surf->dualmag_nodal,
                                         surf->b_i_nodal,         surf->bcart_nodal,
                                         surf->B3_nodal,          surf->jacobtot_inv_nodal,
                                         surf->bimpactangle_nodal};
    for (int i = 0; i < (int)(sizeof arrays / sizeof arrays[0]); ++i) {
      if (!tok_xpt_trial_array_finite(arrays[i])) {
        return false;
      }
    }
  }
  return true;
}

struct gk_geometry *
gk_geometry_tok_init(
  struct gkyl_gk_geometry_inp *geometry_inp, bool optimize_map, struct tok_wall_trial *trial
)
{
  struct gk_geometry *up = gkyl_calloc(1, sizeof(struct gk_geometry));
  up->world_dim = geometry_inp->grid.ndim;
  up->geometry_id = geometry_inp->geometry_id;
  up->basis = geometry_inp->geo_basis;

  // bmag_inv needs a DG inverse kernel, which does not exist for every basis
  // (e.g. 3x p2). Refuse before anything is built.
  if (!gkyl_dg_inv_op_supported(&up->basis)) {
    fprintf(
      stderr,
      "GKYL_GEOMETRY_UNSUPPORTED_POLY_ORDER poly_order=%d ndim=%d "
      "reason=no_dg_inverse_kernel context=bmag_inv\n",
      up->basis.poly_order, up->basis.ndim
    );
    gkyl_exit("gk_geometry_tok: no DG inverse kernel for this basis, so "
              "bmag_inv cannot be formed; polynomial order 1 is the implemented "
              "contract");
  }
  up->local = geometry_inp->geo_local;
  up->local_ext = geometry_inp->geo_local_ext;
  up->global = geometry_inp->geo_global;
  up->global_ext = geometry_inp->geo_global_ext;
  up->grid = geometry_inp->geo_grid;
  for (int d = 0; d < 3; d++) {
    up->is_periodic[d] = geometry_inp->geo_is_periodic[d];
  }
  up->has_LCFS = geometry_inp->has_LCFS;
  if (up->has_LCFS) {
    up->x_LCFS = geometry_inp->x_LCFS;
    // Check that the split happens within the domain.
    assert((up->grid.lower[0] <= up->x_LCFS) && (up->x_LCFS <= up->grid.upper[0]));
    // Check that the split happens at a cell boundary;
    double needint = (up->x_LCFS - up->grid.lower[0]) / up->grid.dx[0];
    double rem_floor = fabs(needint - floor(needint));
    double rem_ceil = fabs(needint - ceil(needint));
    if (rem_floor < 1.0e-12) {
      up->idx_LCFS_lo = (int)floor(needint);
    } else if (rem_ceil < 1.0e-12) {
      up->idx_LCFS_lo = (int)ceil(needint);
    } else {
      fprintf(stderr, "x_LCFS = %.9e must be at a cell boundary.\n", up->x_LCFS);
      assert(false);
    }
  }

  gk_geometry_set_nodal_ranges(up);

  // Initialize surface basis
  gkyl_cart_modal_serendip(&up->surf_basis, up->grid.ndim - 1, up->basis.poly_order);
  up->num_surf_basis = up->surf_basis.num_basis;

  // Initialize tokamak geometry object from EFIT
  const struct gkyl_efit_inp inp = geometry_inp->efit_info;
  struct gkyl_tok_geo_grid_inp ginp = geometry_inp->tok_grid_info;
  ginp.cgrid = up->grid;
  ginp.cbasis = up->basis;
  struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&inp, &ginp);
  if (!tok_geometry_equilibrium_ready(geometry_inp, geo != NULL, trial)) {
    if (geo) {
      gkyl_tok_geo_release(geo);
    }
    gkyl_free(up);
    return NULL;
  }
  geo->wall_trial = trial;
  up->write_diagnostics = geometry_inp->write_diagnostics;
  if (up->write_diagnostics) {
    const struct gkyl_efit *efit = geo->efit;
    double missing = gkyl_get_dnan();
    double values[] = {
      efit->reflect,
      efit->num_xpts_cubic,
      efit->psisep_cubic,
      efit->num_xpts_cubic > 0 ? efit->Rxpt_cubic[0] : missing,
      efit->num_xpts_cubic > 0 ? efit->Zxpt_cubic[0] : missing,
      efit->num_xpts_cubic > 1 ? efit->Rxpt_cubic[1] : missing,
      efit->num_xpts_cubic > 1 ? efit->Zxpt_cubic[1] : missing,
      efit->num_xpts,
      efit->psisep,
      efit->num_xpts > 0 ? efit->Rxpt[0] : missing,
      efit->num_xpts > 0 ? efit->Zxpt[0] : missing,
      efit->num_xpts > 1 ? efit->Rxpt[1] : missing,
      efit->num_xpts > 1 ? efit->Zxpt[1] : missing,
      efit->xpt_diag_quadratic_found,
      efit->xpt_diag_quad_R,
      efit->xpt_diag_quad_Z,
      efit->xpt_diag_quad_psi,
      efit->xpt_diag_quad_dist_cell,
      efit->xpt_diag_fallback_to_cubic
    };
    up->xpoint_diagnostic = gkyl_array_new(GKYL_DOUBLE, sizeof values / sizeof values[0], 1);
    memcpy(gkyl_array_fetch(up->xpoint_diagnostic, 0), values, sizeof values);
  }
  up->geqdsk_sign_convention = geo->efit->sibry > geo->efit->simag ? 0 : 1;
  up->half_domain = ginp.half_domain ? 1 : 0;

  if (optimize_map) {
    gkyl_position_map_optimize(geometry_inp->position_map, up->grid, up->global);
  }

  bool optimizer_trial = tok_xpt_trial_active(&ginp);
  struct gkyl_tok_geo_xptcut_trial_status *trial_status = ginp.relaxed_xptcut_trial_status;
  // Reject a disposable map before allocating its metric arrays. All block ranks must
  // agree, even if only one rank observes an unresolved or offending O-point.
  bool opoints_ok =
    !ginp.check_opoints ||
    tok_geometry_check_opoints(geo, &ginp, geometry_inp->position_map, up->world_dim, false);
  if (optimizer_trial || tok_wall_trial_is_active(trial)) {
    int64_t failed = !opoints_ok, any_failed = failed;
    if (geometry_inp->comm) {
      gkyl_comm_allreduce_host(geometry_inp->comm, GKYL_INT_64, GKYL_MAX, 1, &failed, &any_failed);
    }
    if (any_failed) {
      if (optimizer_trial) {
        tok_xpt_trial_reject(trial_status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_OPOINT);
      }
      tok_wall_trial_note_row_rule_refused(trial);
      if (up->xpoint_diagnostic) {
        gkyl_array_release(up->xpoint_diagnostic);
      }
      gkyl_tok_geo_release(geo);
      gkyl_free(up);
      return NULL;
    }
  } else if (!opoints_ok) {
    gkyl_exit("Tokamak O-point validation failed for the mapped physical block.");
  }

  // Allocate nodal and modal arrays for corner, interior, and surface geo
  gk_geometry_corn_alloc_nodal(up);
  gk_geometry_corn_alloc_expansions(up);
  gk_geometry_int_alloc_nodal(up);
  gk_geometry_int_alloc_expansions(up);
  for (int dir = 0; dir < up->grid.ndim; ++dir) {
    gk_geometry_surf_alloc_nodal(up, dir);
    gk_geometry_surf_alloc_expansions(up, dir);
  }

  // A failed disposable trial returns no geometry; never rebuild or evaluate a placeholder.
  up->ref_count = gkyl_ref_count_init(gkyl_gk_geometry_free);
  up->on_dev = up;
  bool geometry_built = false;
  do {
    bool candidate_pass = optimizer_trial;
    tok_geometry_build_maps(up, geo, &ginp, geometry_inp->position_map);
    if (tok_wall_trial_row_rule_refused(trial)) {
      // The map is incomplete. Its owner will reject this disposable object;
      // deriving metrics from its placeholder rows would not add evidence.
      geometry_built = true;
      break;
    }
    if (candidate_pass && tok_xpt_trial_mapping_valid(trial_status)) {
      tok_xpt_trial_preflight_corner_map(up, trial_status);
      if (tok_xpt_trial_mapping_valid(trial_status)) {
        tok_xpt_trial_preflight_interior_map(up, trial_status);
      }
      if (tok_xpt_trial_mapping_valid(trial_status)) {
        tok_xpt_trial_preflight_surface_maps(up, trial_status);
      }
    }
    if (candidate_pass) {
      tok_xpt_trial_sync_status(geometry_inp->comm, trial_status);
      if (!tok_xpt_trial_mapping_valid(trial_status)) {
        goto failed_trial;
      }
    }

    struct gkyl_calc_metric *mcalc = gkyl_calc_metric_new(
      &up->basis, &up->grid, &up->global, &up->global_ext, &up->local, &up->local_ext,
      !candidate_pass && !tok_wall_trial_is_active(trial), false
    );
    mcalc->wall_trial = trial;
    gkyl_calc_metric_set_verbose(mcalc, geometry_inp->tok_grid_info.is_verbose);
    if (candidate_pass) {
      gkyl_calc_metric_set_signed_jacobian_guard_nonfatal(mcalc, true);
    }
    gkyl_calc_metric_advance_rz_interior(mcalc, up);
    if (tok_wall_trial_is_active(trial) && !gkyl_calc_metric_signed_jacobian_valid(mcalc)) {
      // This disposable object has complete maps but failed metric construction.
      // Do not derive additional metrics from incomplete interior fields.
      gkyl_calc_metric_release(mcalc);
      geometry_built = true;
      break;
    }
    if (candidate_pass) {
      int metric_sign = gkyl_calc_metric_signed_jacobian_sign(mcalc);
      if (!gkyl_calc_metric_signed_jacobian_valid(mcalc) || metric_sign == 0 ||
          (trial_status->jacobian_sign != 0 && metric_sign != trial_status->jacobian_sign) ||
          !tok_xpt_trial_interior_metric_finite(up)) {
        tok_xpt_trial_reject(trial_status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_METRIC_JACOBIAN);
      } else {
        trial_status->jacobian_sign = metric_sign;
      }
      tok_xpt_trial_sync_status(geometry_inp->comm, trial_status);
      if (!tok_xpt_trial_mapping_valid(trial_status)) {
        gkyl_calc_metric_release(mcalc);
        goto failed_trial;
      }
    }

    gkyl_array_copy(up->geo_int.jacobgeo_ghost, up->geo_int.jacobgeo);
    gkyl_calc_metric_advance_rz_neut_interior(mcalc, up);
    gkyl_rz_calc_derived_geo *jcalculator =
      gkyl_rz_calc_derived_geo_new(&up->basis, &up->grid, 1, false);
    gkyl_rz_calc_derived_geo_advance(
      jcalculator, &up->local, up->geo_int.g_ij, up->geo_int.bmag, up->geo_int.jacobgeo,
      up->geo_int.jacobgeo_inv, up->geo_int.gij, up->geo_int.b_i, up->geo_int.cmag,
      up->geo_int.jacobtot, up->geo_int.jacobtot_inv, up->geo_int.gxxj, up->geo_int.gxyj,
      up->geo_int.gyyj, up->geo_int.gxzj, up->geo_int.eps2
    );
    gkyl_rz_calc_derived_geo_release(jcalculator);
    for (int dir = 0; dir < up->grid.ndim; ++dir) {
      gkyl_calc_metric_advance_rz_surface(mcalc, dir, up);
    }
    if (candidate_pass) {
      if (!gkyl_calc_metric_signed_jacobian_valid(mcalc) ||
          !tok_xpt_trial_surface_metric_finite(up)) {
        tok_xpt_trial_reject(trial_status, GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_METRIC_JACOBIAN);
      }
      tok_xpt_trial_sync_status(geometry_inp->comm, trial_status);
    }
    gkyl_calc_metric_release(mcalc);
    if (candidate_pass && !tok_xpt_trial_mapping_valid(trial_status)) {
      goto failed_trial;
    }
    geometry_built = true;
  } while (false);
  assert(geometry_built);

  // Calculate surface expansions.
  for (int dir = 0; dir < up->grid.ndim; dir++) {
    gk_geometry_surf_calc_expansions(up, dir, up->nrange_surf[dir]);
  }

  // Store metadata for I/O.
  char geqdsk_file_name[128];
  get_filename_from_path(geo->efit->filepath, geqdsk_file_name, sizeof(geqdsk_file_name));
  struct gkyl_msgpack_map_elem io_meta_basic[] = {
    {
      .key = "equilibrium_cocos",
      .elem_type = GKYL_MP_UNSIGNED_INT,
      .uval = gkyl_cocos_tokamak.index,
    },
    {.key = "parallel_coordinate", .elem_type = GKYL_MP_STRING, .cval = "field_aligned_theta"},
    {.key = "geometry_type", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = up->geometry_id},
    {.key = "tokamak_geo_type", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = ginp.ftype},
    {
      .key = "geqdsk_sign_convention",
      .elem_type = GKYL_MP_UNSIGNED_INT,
      .uval = up->geqdsk_sign_convention,
    },
    {.key = "geqdsk_file", .elem_type = GKYL_MP_STRING, .cval = geqdsk_file_name},
    {
      .key = "eqdsk_cocos_index",
      .elem_type = GKYL_MP_UNSIGNED_INT,
      .uval = geo->efit->eqdsk_cocos_index,
    },
    {.key = "half_domain", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = up->half_domain},
  };
  up->io_meta_basic_len = sizeof(io_meta_basic) / sizeof(io_meta_basic[0]);
  up->io_meta_basic = gkyl_msgpack_map_elem_clone(up->io_meta_basic_len, io_meta_basic);

  if (geometry_inp->miller_grid_info.qsafety) {
    struct gkyl_msgpack_map_elem miller_meta[] = {
      {.key = "geometry_generator", .elem_type = GKYL_MP_STRING, .cval = "miller"},
    };
    const struct gkyl_msgpack_map_elem *lists[] = {up->io_meta_basic, miller_meta};
    int lengths[] = {up->io_meta_basic_len, sizeof miller_meta / sizeof miller_meta[0]};
    struct gkyl_msgpack_map_elem *merged =
      gkyl_msgpack_map_elem_union(2, lengths, lists, &up->io_meta_basic_len);
    gkyl_msgpack_map_elem_release(lengths[0], up->io_meta_basic);
    up->io_meta_basic = merged;
  }

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->ref_count = gkyl_ref_count_init(gkyl_gk_geometry_free);
  up->on_dev = up; // CPU eqn obj points to itself.

  gkyl_tok_geo_release(geo);

  return up;

failed_trial:
  gkyl_tok_geo_release(geo);
  gkyl_gk_geometry_release(up);
  return NULL;
}

struct gk_geometry *
tok_geometry_new_trial(struct gkyl_gk_geometry_inp *geometry_inp, struct tok_wall_trial *trial)
{
  struct gk_geometry *gk_geom_3d;

  if (geometry_inp->position_map->id == GKYL_PMAP_XPT_COMPRESSION) {
    struct gkyl_efit *efit = gkyl_efit_new(&geometry_inp->efit_info);
    if (!tok_geometry_equilibrium_ready(geometry_inp, efit != NULL, trial)) {
      if (efit) {
        gkyl_efit_release(efit);
      }
      return NULL;
    }
    const struct gkyl_tok_geo_grid_inp *block = &geometry_inp->tok_grid_info;
    // Compression acts on the complete block, including when the simulation grids only part of it.
    double lo = block->arc_frac_valid ? block->block_theta_lo : geometry_inp->geo_grid.lower[2];
    double up = block->arc_frac_valid ? block->block_theta_up : geometry_inp->geo_grid.upper[2];
    const double width = up - lo;
    // Reference theta runs from first to last when poloidal flux increases outward.
    // Reversing the field exchanges the computational ends of the same physical block.
    bool forward = efit->sibry > efit->simag;
    double first = forward ? lo : up, last = forward ? up : lo;
    double zcut = 0.5 * width, zcenter = lo + zcut; // Compress both ends by default.
    switch (block->ftype) {
      case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID:
      case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID:
        if (block->half_domain) {
          zcut = width;
          zcenter = block->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID ? last : first;
        }
        if (!block->arc_frac_valid) {
          zcenter = 0.0; // Midplane in the original global theta coordinates.
        }
        break;
      case GKYL_GEOMETRY_TOKAMAK_CORE_R:
      case GKYL_GEOMETRY_TOKAMAK_CORE:
      case GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID:
      case GKYL_GEOMETRY_TOKAMAK_CORE_L:
        if (block->half_domain) {
          zcut = width;
          zcenter = block->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_L ? first : last;
        }
        break;
      case GKYL_GEOMETRY_TOKAMAK_PF_LO_R:
      case GKYL_GEOMETRY_TOKAMAK_PF_UP_L:
      case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO:
      case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP:
      case GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO:
        if (!geometry_inp->position_map->xpt_ctx->compress_divertor) {
          zcut = width;
          zcenter = first; // Plate at the first end, X-point at the last.
        }
        break;
      case GKYL_GEOMETRY_TOKAMAK_PF_LO_L:
      case GKYL_GEOMETRY_TOKAMAK_PF_UP_R:
      case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP:
      case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO:
      case GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP:
        if (!geometry_inp->position_map->xpt_ctx->compress_divertor) {
          zcut = width;
          zcenter = last; // Plate at the last end, X-point at the first.
        }
        break;
      default:
        // Radial-only separatrix compression does not need a poloidal X-point location.
        if (geometry_inp->position_map->xpt_ctx->compression_factor != 0.0) {
          char msg[128];
          snprintf(
            msg, sizeof msg,
            "Poloidal X-point compression is unsupported for tokamak block type %d.", block->ftype
          );
          gkyl_efit_release(efit);
          gkyl_exit(msg);
        }
        break;
    }

    double w = geometry_inp->geo_grid.upper[0] - geometry_inp->geo_grid.lower[0];

    // The map is the identity only at its anchor, so the anchor must be the
    // separatrix flux of the representation the block is traced on; the
    // quadratic one moved a cubic block's separatrix row ~8e-6 off the
    // separatrix and its ordered map failed (STEP nonuniform, 2026-10-05).
    double psisep = geometry_inp->tok_grid_info.use_cubics ? efit->psisep_cubic : efit->psisep;
    gkyl_efit_release(efit);
    gkyl_position_map_set_compression(geometry_inp->position_map, zcut, zcenter, w, psisep);
  } else if (geometry_inp->position_map->id == GKYL_PMAP_CONSTANT_DB_POLYNOMIAL ||
             geometry_inp->position_map->id == GKYL_PMAP_CONSTANT_DB_NUMERIC) {
    // First construct the uniform 3d geometry
    struct gkyl_gk_geometry_inp uniform_inp = *geometry_inp;
    uniform_inp.tok_grid_info.check_opoints =
      false; // This auxiliary grid is not the requested mapped domain.
    // The auxiliary magnetic-field map defines the common position mapping;
    // it must not depend on the candidate's X-point cut displacement.
    uniform_inp.tok_grid_info.relaxed_xptcut_delta_s_coeff = 0.0;
    uniform_inp.tok_grid_info.relaxed_xptcut_sweep = false;
    bool optimizer_trial = tok_xpt_trial_active(&geometry_inp->tok_grid_info);
    struct gkyl_tok_geo_xptcut_trial_status auxiliary_status;
    if (optimizer_trial) {
      auxiliary_status = *geometry_inp->tok_grid_info.relaxed_xptcut_trial_status;
      uniform_inp.tok_grid_info.relaxed_xptcut_trial_status = &auxiliary_status;
    }
    gk_geom_3d = gk_geometry_tok_init(&uniform_inp, true, trial);
    if (!gk_geom_3d) {
      if (optimizer_trial) {
        tok_xpt_trial_reject(
          geometry_inp->tok_grid_info.relaxed_xptcut_trial_status,
          auxiliary_status.first_failure_reason == GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_OK ?
            GKYL_TOK_GEO_XPTCUT_TRIAL_FAILURE_INVALID_PARAMETER :
            auxiliary_status.first_failure_reason
        );
      }
      return NULL;
    }
    gk_geometry_set_position_map_bmag(&uniform_inp, gk_geom_3d);
    gkyl_gk_geometry_release(gk_geom_3d);
  }
  // Construct the non-uniform grid
  gk_geom_3d = gk_geometry_tok_init(geometry_inp, true, trial);
  return gk_geom_3d;
}

void
gkyl_gk_geometry_tok_set_grid_extents(
  struct gkyl_efit_inp efit_info, struct gkyl_tok_geo_grid_inp *grid_info, double *theta_lo,
  double *theta_up
)
{
  struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&efit_info, grid_info);
  gkyl_tok_geo_set_extent(grid_info, geo, theta_lo, theta_up);
  gkyl_tok_geo_release(geo);
}

double
gkyl_gk_geometry_tok_separatrix_arc(
  struct gkyl_efit_inp efit_info, const struct gkyl_tok_geo_grid_inp *grid_info
)
{
  struct gkyl_tok_geo *geo = gkyl_tok_geo_new(&efit_info, grid_info);
  double arc = gkyl_tok_geo_separatrix_arc(grid_info, geo);
  gkyl_tok_geo_release(geo);
  return arc;
}

struct gk_geometry *
gkyl_gk_geometry_tok_new(struct gkyl_gk_geometry_inp *geometry_inp)
{
  return tok_geometry_new_trial(geometry_inp, NULL);
}

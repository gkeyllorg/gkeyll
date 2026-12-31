#include <gkyl_cocos.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_rio.h>
#include <assert.h>
#include <gkyl_basis.h>
#include <gkyl_math.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_nodal_ops.h>
#include <gkyl_position_map.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_priv.h>
#include <gkyl_tok_geo_optional_priv.h>
#include <gkyl_tok_geo_wall_target_priv.h>
#include <gkyl_dg_bin_ops.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/**
 * Evaluate the active equilibrium flux at a point in the poloidal plane.
 *
 * @param geo Tokamak equilibrium and its active DG or cubic flux representation.
 * @param R Major radius [m].
 * @param Z Vertical coordinate [m].
 * @return Poloidal flux at (R, Z), or NaN for nonfinite coordinates.
 */
double
tok_eval_psi_rz(const struct gkyl_tok_geo *geo, double R, double Z)
{
  // Plate callbacks can fail before the root scan has a bracket. Reject their
  // nonfinite coordinates before either interpolator converts them to cell indices.
  if (!tok_geo_finite(R) || !tok_geo_finite(Z)) {
    return gkyl_get_dnan();
  }
  double rz[] = {R, Z};
  if (geo->use_cubics) {
    double psi;
    geo->efit->evf->eval_cubic(0.0, rz, &psi, geo->efit->evf->ctx);
    return psi;
  }
  int idx[2];
  for (int d = 0; d < 2; ++d) {
    idx[d] = GKYL_MAX2(geo->rzlocal.lower[d], get_idx(d, rz[d], &geo->rzgrid, &geo->rzlocal));
  }
  double xc[2], eta[2];
  gkyl_rect_grid_cell_center(&geo->rzgrid, idx, xc);
  for (int d = 0; d < 2; ++d) {
    eta[d] = (rz[d] - xc[d]) / (0.5 * geo->rzgrid.dx[d]);
  }
  const double *coeff = gkyl_array_cfetch(geo->psiRZ, gkyl_range_idx(&geo->rzlocal, idx));
  return geo->rzbasis.eval_expand(eta, coeff);
}

double
tok_plate_psi_func(double s, void *ctx)
{
  const struct plate_ctx *gc = ctx;
  double RZ[2];
  tok_plate_coords(gc, s, RZ);
  return tok_eval_psi_rz(gc->geo, RZ[0], RZ[1]) - gc->psi_curr;
}

// Function to pass to root-finder to find Z location for given arc-length
double
tok_arc_length_func(double Z, void *ctx)
{
  struct arc_length_ctx *actx = ctx;
  double rclose = actx->rclose, zmin = actx->zmin, arcL = actx->arcL;
  double zmax = actx->zmax;
  double ival = 0.0;

  if (actx->ftype == GKYL_GEOMETRY_TOKAMAK_CORE) {
    if (actx->right == true) {
      double *arc_memo = actx->arc_memo_right;
      ival = tok_integrate_psi_contour_memo(actx, zmin, Z, rclose, true, false, arc_memo) - arcL;
    } else {
      double *arc_memo = actx->arc_memo_left;
      ival = tok_integrate_psi_contour_memo(actx, Z, zmax, rclose, true, false, arc_memo) - arcL +
             actx->arcL_right;
    }
  }

  else if (actx->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_L ||
           actx->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_R) {
    if (actx->pre == true) {
      ival = actx->arcL_start -
             tok_integrate_psi_contour_memo(actx, zmin, Z, rclose, false, false, NULL) - arcL;
    } else if (actx->right == true) {
      double *arc_memo = actx->arc_memo_right;
      ival = tok_integrate_psi_contour_memo(actx, zmin, Z, rclose, true, false, arc_memo) - arcL +
             actx->arcL_start;
    } else {
      double *arc_memo = actx->arc_memo_left;
      ival = tok_integrate_psi_contour_memo(actx, Z, zmax, rclose, true, false, arc_memo) - arcL +
             actx->arcL_right + actx->arcL_start;
    }
  }

  else if (actx->ftype == GKYL_GEOMETRY_TOKAMAK_PF_LO_L ||
           actx->ftype == GKYL_GEOMETRY_TOKAMAK_PF_LO_R) {
    if (actx->right == true) {
      double *arc_memo = actx->arc_memo_right;
      ival = tok_integrate_psi_contour_memo(actx, zmin, Z, rclose, true, false, arc_memo) - arcL;
    } else {
      double *arc_memo = actx->arc_memo_left;
      ival = tok_integrate_psi_contour_memo(actx, Z, zmax, rclose, true, false, arc_memo) - arcL +
             actx->arcL_right;
    }
  }

  else if (actx->ftype == GKYL_GEOMETRY_TOKAMAK_PF_UP_L ||
           actx->ftype == GKYL_GEOMETRY_TOKAMAK_PF_UP_R) {
    if (actx->right == false) {
      double *arc_memo = actx->arc_memo_left;
      ival = tok_integrate_psi_contour_memo(actx, Z, zmax, rclose, true, false, arc_memo) - arcL;
    } else {
      double *arc_memo = actx->arc_memo_right;
      ival = tok_integrate_psi_contour_memo(actx, zmin, Z, rclose, true, false, arc_memo) - arcL +
             actx->arcL_left;
    }
  }

  else if ((actx->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT) ||
           (actx->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO) ||
           (actx->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID) ||
           (actx->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP)) {
    double *arc_memo = actx->arc_memo;
    ival = tok_integrate_psi_contour_memo(actx, zmin, Z, rclose, true, false, arc_memo) - arcL;
  } else if ((actx->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN) ||
             (actx->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO) ||
             (actx->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID) ||
             (actx->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP)) {
    double *arc_memo = actx->arc_memo;
    ival = tok_integrate_psi_contour_memo(actx, Z, zmax, rclose, true, false, arc_memo) - arcL;
  }

  else if (actx->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL ||
           actx->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO ||
           actx->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID ||
           actx->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP) {
    if (actx->right == true) {
      double *arc_memo = actx->arc_memo_right;
      ival = tok_integrate_psi_contour_memo(actx, zmin, Z, rclose, false, false, arc_memo) - arcL;
    } else {
      double *arc_memo = actx->arc_memo_left;
      ival = tok_integrate_psi_contour_memo(actx, Z, zmax, rclose, false, false, arc_memo) - arcL +
             actx->arcL_right;
    }
  }

  else if (actx->ftype == GKYL_GEOMETRY_TOKAMAK_IWL) {
    if (actx->q3) {
      double *arc_memo = actx->arc_memo;
      ival = tok_integrate_psi_contour_memo(actx, Z, zmax, rclose, false, false, arc_memo) - arcL;
    } else if (actx->q4) {
      double *arc_memo = actx->arc_memo;
      ival = tok_integrate_psi_contour_memo(actx, zmin, Z, rclose, false, false, arc_memo) - arcL +
             actx->arcL_q3;
    } else if (actx->q1) {
      double *arc_memo = actx->arc_memo;
      ival =
        tok_integrate_psi_contour_memo(actx, actx->geo->zmaxis, Z, rclose, false, false, arc_memo) -
        arcL + actx->arcL_q3 + actx->arcL_q4;
    } else {
      double *arc_memo = actx->arc_memo;
      ival = tok_integrate_psi_contour_memo(actx, Z, zmax, rclose, false, false, arc_memo) - arcL +
             actx->arcL_q3 + actx->arcL_q4 + actx->arcL_q1;
    }
  }

  return ival;
}

struct gkyl_qr_res
tok_arc_root(struct arc_length_ctx *ctx, double flo, double fhi)
{
  double tol = 16 * DBL_EPSILON * fabs(ctx->arcL_tot);
  // Only snap roundoff when it would otherwise lose an endpoint bracket.
  if ((flo > 0 && fhi > 0) || (flo < 0 && fhi < 0)) {
    if (fabs(flo) <= fabs(fhi) && fabs(flo) <= tol) {
      flo = 0;
    } else if (fabs(fhi) <= tol) {
      fhi = 0;
    }
  }
  struct gkyl_qr_res root = gkyl_ridders(
    tok_arc_length_func, ctx, ctx->zmin, ctx->zmax, flo, fhi, ctx->geo->root_param.max_iter, 1e-10
  );
  bool in_range = gkyl_is_dfinite(root.res) && root.res >= ctx->zmin && root.res <= ctx->zmax;
  if (in_range && root.status == 1) {
    // Check the last Ridders height, then bisect the remaining bracket if its arc is inaccurate.
    double arc_tol = ctx->geo->quad_param.eps * fabs(ctx->arcL_tot) + tol;
    double lo = ctx->zmin, hi = ctx->zmax, z = root.res;
    for (int i = 0; i <= ctx->geo->root_param.max_iter; ++i) {
      double residual = tok_arc_length_func(z, ctx);
      ++root.nevals;
      if (!gkyl_is_dfinite(residual)) {
        break;
      }
      if (fabs(residual) <= arc_tol) {
        root.res = z;
        root.error = residual == 0 ? 0 : fmax(z - lo, hi - z);
        root.status = 0;
        return root;
      }
      if ((residual > 0) == (flo > 0)) {
        lo = z;
      } else {
        hi = z;
      }
      z = 0.5 * (lo + hi);
      if (z == lo || z == hi) {
        break;
      }
    }
  }
  if (!in_range || root.status) {
    fprintf(
      stderr,
      "Cannot invert tokamak arc for block %d at psi %.16g: Z=[%.16g, %.16g], residuals %.16g, %.16g.\n",
      ctx->ftype, ctx->psi, ctx->zmin, ctx->zmax, flo, fhi
    );
    gkyl_exit("Invalid tokamak arc-length root.");
  }
  return root;
}

static void tok_prepare_face_heights(struct arc_length_ctx *row);

// Once contour's end points and branch (i.e. left or right branch of psi) are
// chosen, this function verifies traversal against the local flux gradient on a regular branch.
// This includes private-flux contours: a global outward-flux flag alone is not a
// sufficient check of their selected branch. The probe does not alter the map context.
void
tok_verify_contour_orientation(struct gkyl_tok_geo_grid_inp *inp, struct arc_length_ctx *ctx)
{
  // The probe borrows these buffers. Prepare them on their owning context so
  // a first DG integration cannot allocate buffers that are lost with the copy.
  if (!ctx->geo->use_cubics) {
    tok_prepare_face_heights(ctx);
  }
  struct arc_length_ctx probe = *ctx;
  double close, flo, fhi;
  tok_set_ridders(inp, &probe, probe.psi, 0.371 * probe.arcL_tot, &close, &flo, &fhi);
  struct gkyl_qr_res root = tok_arc_root(&probe, flo, fhi);
  double radius[4], slope[4], tangent_R[4], tangent_Z[4];
  int count =
    gkyl_tok_geo_R_psiZ(probe.geo, probe.psi, root.res, 4, radius, slope, tangent_R, tangent_Z);
  if (!count) {
    fprintf(stderr, "TOKAMAK: cannot determine contour orientation.\n");
    abort();
  }
  double field_Z = choose_closest(close, radius, tangent_Z, count);
  int reference_Z_sign = probe.right ? 1 : -1;
  if (reference_Z_sign * probe.geo->theta_orientation * field_Z <= 0) {
    fprintf(
      stderr, "TOKAMAK: contour branch orientation disagrees with flux (block %d, psi=%g).\n",
      inp->ftype, probe.psi
    );
    abort();
  }
}

/**
 * Evaluate the signed toroidal field function F and optionally its flux derivative.
 * Outside the EFIT profile grid, extend F at the boundary flux as a constant.
 *
 * @param geo Equilibrium supplying the flux profiles and boundary flux.
 * @param psi Requested poloidal flux.
 * @param fpolprime Output dF/dpsi, or NULL to evaluate only F.
 * @return Signed F = R B_phi [T m].
 */
double
tok_fpol_at_psi(const struct gkyl_tok_geo *geo, double psi, double *fpolprime)
{
  bool outside = psi < geo->fgrid.lower[0] || psi > geo->fgrid.upper[0];
  double psi_fpol = outside ? geo->sibry : psi;
  int idx = fmin(
    geo->frange.lower[0] + (int)floor((psi_fpol - geo->fgrid.lower[0]) / geo->fgrid.dx[0]),
    geo->frange.upper[0]
  );
  long loc = gkyl_range_idx(&geo->frange, &idx);
  double center;
  gkyl_rect_grid_cell_center(&geo->fgrid, &idx, &center);
  double eta = (psi_fpol - center) / (geo->fgrid.dx[0] * 0.5);
  if (fpolprime) {
    *fpolprime = outside ? 0.0 :
                           geo->fbasis.eval_expand(&eta, gkyl_array_cfetch(geo->fpolprimedg, loc));
  }
  return geo->fbasis.eval_expand(&eta, gkyl_array_cfetch(geo->fpoldg, loc));
}

// Function to calculate phi given alpha
double
phi_func(double alpha_curr, double Z, void *ctx)
{
  struct arc_length_ctx *actx = ctx;
  double *arc_memo = actx->arc_memo;
  double psi = actx->psi, rclose = actx->rclose, zmin = actx->zmin, zmax = actx->zmax;

  // alpha labels a field line. Reference locations may differ between blocks;
  // the oriented integral must nevertheless give B dot grad(alpha) = 0.
  double ival = 0;
  double phi_ref = 0.0;
  if (actx->ftype == GKYL_GEOMETRY_TOKAMAK_CORE) { // phi = alpha at outboard midplane
    if (actx->right == true) {
      if (Z < actx->zmaxis) {
        ival = -integrate_phi_along_psi_contour_memo(
          actx->geo, psi, Z, actx->zmaxis, rclose, false, false, arc_memo
        );
      } else {
        ival = integrate_phi_along_psi_contour_memo(
          actx->geo, psi, actx->zmaxis, Z, rclose, false, false, arc_memo
        );
      }
    } else {
      ival = integrate_phi_along_psi_contour_memo(
        actx->geo, psi, Z, actx->zmax, rclose, false, false, arc_memo
      );
      phi_ref = actx->phi_right;
    }
  } else if (actx->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_L) { // alpha = phi at inboard midplane
    if (Z < actx->zmaxis) {
      ival = integrate_phi_along_psi_contour_memo(
        actx->geo, psi, Z, actx->zmaxis, rclose, false, false, arc_memo
      );
    } else {
      ival = -integrate_phi_along_psi_contour_memo(
        actx->geo, psi, actx->zmaxis, Z, rclose, false, false, arc_memo
      );
    }
  }

  else if (actx->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_R) { // alpha = phi at outboard midplane
    if (Z < actx->zmaxis) {
      ival = -integrate_phi_along_psi_contour_memo(
        actx->geo, psi, Z, actx->zmaxis, rclose, false, false, arc_memo
      );
    } else {
      ival = integrate_phi_along_psi_contour_memo(
        actx->geo, psi, actx->zmaxis, Z, rclose, false, false, arc_memo
      );
    }
  }

  else if ((actx->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT) ||
           (actx->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID
           )) { // alpha = phi at outboard midplane
    if (Z < actx->zmaxis) {
      ival = -integrate_phi_along_psi_contour_memo(
        actx->geo, psi, Z, actx->zmaxis, rclose, false, false, arc_memo
      );
    } else {
      ival = integrate_phi_along_psi_contour_memo(
        actx->geo, psi, actx->zmaxis, Z, rclose, false, false, arc_memo
      );
    }
  } else if (actx->ftype ==
             GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO) { // alpha = phi at lower plate and increases towards xpt
    ival =
      integrate_phi_along_psi_contour_memo(actx->geo, psi, zmin, Z, rclose, false, false, arc_memo);
  } else if (actx->ftype ==
             GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP) { //alpha = phi at upper plate and decreases towards xpt
    ival = -integrate_phi_along_psi_contour_memo(
      actx->geo, psi, Z, zmax, rclose, false, false, arc_memo
    );
  }
  if ((actx->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN) ||
      (actx->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID)) { // alpha = phi at inboard midplane
    if (Z < actx->zmaxis) {
      ival = integrate_phi_along_psi_contour_memo(
        actx->geo, psi, Z, actx->zmaxis, rclose, false, false, arc_memo
      );
    } else {
      ival = -integrate_phi_along_psi_contour_memo(
        actx->geo, psi, actx->zmaxis, Z, rclose, false, false, arc_memo
      );
    }
  } else if (actx->ftype ==
             GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO) { // alpha = phi at lower plate and decreases towards xpt
    ival = -integrate_phi_along_psi_contour_memo(
      actx->geo, psi, zmin, Z, rclose, false, false, arc_memo
    );
  } else if (actx->ftype ==
             GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP) { // alpha = phi at upper plate and increases towards xpt
    ival =
      integrate_phi_along_psi_contour_memo(actx->geo, psi, Z, zmax, rclose, false, false, arc_memo);
  } else if (actx->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL ||
             actx->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID) {
    // alpha = phi at outboard midplane
    if (actx->right == true) {
      if (Z < actx->zmaxis) {
        ival = -integrate_phi_along_psi_contour_memo(
          actx->geo, psi, Z, actx->zmaxis, rclose, false, false, arc_memo
        );
      } else {
        ival = integrate_phi_along_psi_contour_memo(
          actx->geo, psi, actx->zmaxis, Z, rclose, false, false, arc_memo
        );
      }
    } else {
      ival = integrate_phi_along_psi_contour_memo(
        actx->geo, psi, Z, actx->zmax, rclose, false, false, arc_memo
      );
      phi_ref = actx->phi_right;
    }
  } else if (actx->ftype ==
             GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO) { //alpha = phi at outer plate and increases towards xpt
    ival =
      integrate_phi_along_psi_contour_memo(actx->geo, psi, zmin, Z, rclose, false, false, arc_memo);
  } else if (actx->ftype ==
             GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP) { //alpha = phi at inner plate and decreases towards xpt
    ival = -integrate_phi_along_psi_contour_memo(
      actx->geo, psi, zmin, Z, rclose, false, false, arc_memo
    );
  } else if (actx->ftype ==
             GKYL_GEOMETRY_TOKAMAK_PF_LO_R) { // alpha = phi at outer plate and increases towards xpt
    ival =
      integrate_phi_along_psi_contour_memo(actx->geo, psi, zmin, Z, rclose, false, false, arc_memo);
  } else if (actx->ftype ==
             GKYL_GEOMETRY_TOKAMAK_PF_LO_L) { //alpha = phi at inner plate and decreases towards xpt
    ival = -integrate_phi_along_psi_contour_memo(
      actx->geo, psi, zmin, Z, rclose, false, false, arc_memo
    );
  } else if (actx->ftype ==
             GKYL_GEOMETRY_TOKAMAK_PF_UP_R) { // alpha = phi at outer plate and decreases towards Xpt
    ival = -integrate_phi_along_psi_contour_memo(
      actx->geo, psi, Z, zmax, rclose, false, false, arc_memo
    );
  } else if (actx->ftype ==
             GKYL_GEOMETRY_TOKAMAK_PF_UP_L) { // alpha = phi at inner plate and increases towards xpt
    ival =
      integrate_phi_along_psi_contour_memo(actx->geo, psi, Z, zmax, rclose, false, false, arc_memo);
  } else if (actx->ftype == GKYL_GEOMETRY_TOKAMAK_IWL) {
    // phi = alpha at outboard midplane
    if (actx->right == true) {
      if (Z < actx->zmaxis) {
        ival = -integrate_phi_along_psi_contour_memo(
          actx->geo, psi, Z, actx->zmaxis, rclose, false, false, arc_memo
        );
      } else {
        ival = integrate_phi_along_psi_contour_memo(
          actx->geo, psi, actx->zmaxis, Z, rclose, false, false, arc_memo
        );
      }
    } else {
      if (Z < actx->zmaxis) {
        ival = -integrate_phi_along_psi_contour_memo(
          actx->geo, psi, actx->zmin, Z, rclose, false, false, arc_memo
        );
        phi_ref = -actx->phi_right;
      } else {
        ival = integrate_phi_along_psi_contour_memo(
          actx->geo, psi, Z, actx->zmax, rclose, false, false, arc_memo
        );
        phi_ref = actx->phi_right;
      }
    }
  }
  ival *= tok_fpol_at_psi(actx->geo, psi, NULL);
  return alpha_curr + actx->geo->theta_orientation * ival + phi_ref;
}

/**
 * Integrate closed-contour winding through both vertical turning points.
 *
 * @param ctx Flux, turning heights and branch reference radii of the closed row.
 * @return Signed COCOS 3 safety factor, or NaN if tracing or phase integration fails.
 */
static double
tok_closed_qprofile(const struct arc_length_ctx *ctx)
{
  const struct gkyl_tok_geo *geo = ctx->geo;
  double roots[16], slopes[16], gr[16], gz[16];
  int nr = gkyl_tok_geo_R_psiZ(geo, ctx->psi, geo->zmaxis, 16, roots, slopes, gr, gz);
  if (nr < 1) {
    return gkyl_get_dnan();
  }
  double anchor = choose_closest(ctx->rright, roots, roots, nr);
  double r[TOK_SEP_TRACE_N], z[TOK_SEP_TRACE_N];
  if (!tok_ext_build_closed_core_trace(
        geo, ctx->psi, ctx->zmin, ctx->zmax, TOK_SEP_TRACE_N, anchor, geo->zmaxis, r, z
      )) {
    return gkyl_get_dnan();
  }

  double phase = 0, fpol = tok_fpol_at_psi(geo, ctx->psi, NULL);
  for (int i = 1; i < TOK_SEP_TRACE_N; ++i) {
    double increment;
    if (!tok_phi_integral(
          geo, ctx->psi, fpol, (double[]){r[i - 1], z[i - 1]}, (double[]){r[i], z[i]}, &increment
        )) {
      return gkyl_get_dnan();
    }
    phase += increment;
  }
  return geo->theta_orientation * phase / (2 * M_PI);
}

// Signed q on closed contours; full-connection toroidal winding on open contours.
double
tok_qprofile_func(void *ctx)
{
  struct arc_length_ctx *actx = ctx;
  const struct gkyl_tok_geo *geo = actx->geo;
  int num_xpts = geo->use_cubics ? geo->efit->num_xpts_cubic : geo->efit->num_xpts;
  if (num_xpts > 0 && actx->psi == geo->psisep) {
    return gkyl_get_dnan();
  }

  // The endpoint context spans the complete branch, even for split blocks.
  // Integrals are positive arc integrals; COCOS supplies the sign below.
  double integral = 0;
  switch (actx->ftype) {
    case GKYL_GEOMETRY_TOKAMAK_CORE:
    case GKYL_GEOMETRY_TOKAMAK_CORE_L:
    case GKYL_GEOMETRY_TOKAMAK_CORE_R:
      return tok_closed_qprofile(actx);
    case GKYL_GEOMETRY_TOKAMAK_IWL:
      integral = integrate_phi_along_psi_contour_memo(
        geo, actx->psi, actx->zmin, actx->zmax, actx->rright, false, false, NULL
      );
      if (geo->theta_orientation * (actx->psi - geo->sibry) <= 0) {
        integral += integrate_phi_along_psi_contour_memo(
          geo, actx->psi, actx->zmin, actx->zmax, actx->rleft, false, false, NULL
        );
      } else {
        integral +=
          integrate_phi_along_psi_contour_memo(
            geo, actx->psi, actx->zmin_iwl_plate, actx->zmax, actx->rleft, false, false, NULL
          ) +
          integrate_phi_along_psi_contour_memo(
            geo, actx->psi, actx->zmin, actx->zmax_iwl_plate, actx->rleft, false, false, NULL
          );
      }
      break;
    case GKYL_GEOMETRY_TOKAMAK_LSN_SOL:
    case GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO:
    case GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID:
    case GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP:
    case GKYL_GEOMETRY_TOKAMAK_PF_LO_L:
    case GKYL_GEOMETRY_TOKAMAK_PF_LO_R:
      integral = integrate_phi_along_psi_contour_memo(
                   geo, actx->psi, actx->zmin_right, actx->zmax, actx->rright, false, false, NULL
                 ) +
                 integrate_phi_along_psi_contour_memo(
                   geo, actx->psi, actx->zmin_left, actx->zmax, actx->rleft, false, false, NULL
                 );
      break;
    case GKYL_GEOMETRY_TOKAMAK_PF_UP_L:
    case GKYL_GEOMETRY_TOKAMAK_PF_UP_R:
      integral = integrate_phi_along_psi_contour_memo(
                   geo, actx->psi, actx->zmin, actx->zmax_right, actx->rright, false, false, NULL
                 ) +
                 integrate_phi_along_psi_contour_memo(
                   geo, actx->psi, actx->zmin, actx->zmax_left, actx->rleft, false, false, NULL
                 );
      break;
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP:
      integral = integrate_phi_along_psi_contour_memo(
        geo, actx->psi, actx->zmin, actx->zmax, actx->rclose, false, false, NULL
      );
      break;
    default:
      return gkyl_get_dnan();
  }
  double fpol = tok_fpol_at_psi(geo, actx->psi, NULL);
  return geo->theta_orientation * fpol * integral / (2 * M_PI);
}

void
gkyl_tok_geo_calc_qprofile(
  struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp,
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *basis, struct gkyl_array *qprofile
)
{
  assert(grid->ndim == 1 && basis->ndim == 1);

  struct gkyl_tok_geo_grid_inp ginp = *inp;
  geo->rleft = inp->rleft;
  geo->rright = inp->rright;
  geo->rmin = inp->rmin;
  geo->rmax = inp->rmax;
  geo->inexact_roots = inp->inexact_roots;
  int nz = geo->use_cubics ? geo->rzgrid_cubic.cells[1] : geo->rzgrid.cells[1];

  double *memo = gkyl_malloc(3 * nz * sizeof(double));

  struct arc_length_ctx actx = {
    .geo = geo,
    .ftype = inp->ftype,
    .zmaxis = geo->zmaxis,
    .arc_memo = memo,
    .arc_memo_left = memo + nz,
    .arc_memo_right = memo + 2 * nz,
  };
  struct plate_ctx pctx = {.geo = geo};
  int nquad = basis->poly_order + 1;
  gkyl_array_clear(qprofile, 0.0);

  for (int cell = 0; cell < grid->cells[0]; ++cell) {
    double *coeff = gkyl_array_fetch(qprofile, cell);
    for (int node = 0; node < nquad; ++node) {
      double eta = gkyl_gauss_ordinates[nquad][node];
      double psi = grid->lower[0] + (cell + 0.5 * (1 + eta)) * grid->dx[0];

      tok_find_endpoints(
        &ginp, geo, &actx, &pctx, psi, 0.0, actx.arc_memo, actx.arc_memo_left, actx.arc_memo_right
      );

      double qval = tok_qprofile_func(&actx), values[basis->num_basis];
      basis->eval(&eta, values);

      for (int k = 0; k < basis->num_basis; ++k) {
        coeff[k] += gkyl_gauss_weights[nquad][node] * qval * values[k];
      }
    }
  }
  gkyl_free(actx.dg_pieces);
  gkyl_free(actx.face_z);
  gkyl_free(memo);
}

double
gkyl_tok_geo_calc_Cy(
  struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp,
  const struct gkyl_rect_grid *grid, int poly_order, double psi_ref
)
{
  assert(psi_ref >= grid->lower[0] && psi_ref <= grid->upper[0]);

  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, poly_order);

  struct gkyl_array *profile = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, grid->cells[0]);
  gkyl_tok_geo_calc_qprofile(geo, inp, grid, &basis, profile);

  int cell = fmin((int)((psi_ref - grid->lower[0]) / grid->dx[0]), grid->cells[0] - 1);
  double eta = 2 * (psi_ref - grid->lower[0]) / grid->dx[0] - 2 * cell - 1;
  double qref = basis.eval_expand(&eta, gkyl_array_cfetch(profile, cell));
  gkyl_array_release(profile);

  double roots[16], slope[16], tangent_R[16], tangent_Z[16];
  int nroots =
    gkyl_tok_geo_R_psiZ(geo, psi_ref, geo->zmaxis, 16, roots, slope, tangent_R, tangent_Z);

  double Raxis = geo->efit->rmaxis, Romp = HUGE_VAL;
  for (int i = 0; i < nroots; ++i) {
    if (roots[i] > Raxis && roots[i] < Romp) {
      Romp = roots[i];
    }
  }
  return (Romp - Raxis) / fabs(qref);
}

// Toroidal advance per unit mapped theta on a legacy arc-length contour.
double
tok_dphidtheta_func(double Z, void *ctx)
{
  struct arc_length_ctx *actx = ctx;
  struct contour_ctx cctx = {.geo = actx->geo, .psi = actx->psi, .last_R = actx->rclose};
  double integrand = dphidtheta_integrand(Z, &cctx);
  return integrand * tok_fpol_at_psi(actx->geo, actx->psi, NULL) * actx->arcL_tot / 2 / M_PI;
}

// Supply derivatives of the field-aligned contour map, including the position-map chain rule.
void
tok_contour_derivatives(
  double Zvert, double tangent_R, double tangent_Z, double dTheta_dtheta,
  struct arc_length_ctx *ctx, double deriv[3]
)
{
  double norm = hypot(tangent_R, tangent_Z);
  assert(norm > 0 && dTheta_dtheta > 0);
  double scale = ctx->arcL_tot / (2 * M_PI) * dTheta_dtheta;
  deriv[0] = tangent_R / norm * scale;
  deriv[1] = tangent_Z / norm * scale;
  deriv[2] = tok_dphidtheta_func(Zvert, ctx) * dTheta_dtheta;
}

double
tok_bmag_func(double r_curr, double Z, void *ctx)
{
  struct arc_length_ctx *actx = ctx;
  double Bphi = tok_fpol_at_psi(actx->geo, actx->psi, NULL) / r_curr;
  double Br = 0.0, Bz = 0.0, bmag = 0.0;

  if (actx->geo->use_cubics) {
    double xn[2] = {r_curr, Z};
    double fout[3];
    actx->geo->efit->evf->eval_cubic_wgrad(0.0, xn, fout, actx->geo->efit->evf->ctx);
    double dpsidR = fout[1];
    double dpsidZ = fout[2];

    Br = actx->geo->cocos_psi_factor * dpsidZ / r_curr;
    Bz = -actx->geo->cocos_psi_factor * dpsidR / r_curr;
  } else {
    int rzidx[2];
    int idxtemp = actx->geo->rzlocal.lower[0] +
                  (int)floor((r_curr - actx->geo->rzgrid.lower[0]) / actx->geo->rzgrid.dx[0]);
    idxtemp = GKYL_MIN2(idxtemp, actx->geo->rzlocal.upper[0]);
    idxtemp = GKYL_MAX2(idxtemp, actx->geo->rzlocal.lower[0]);
    rzidx[0] = idxtemp;
    idxtemp = actx->geo->rzlocal.lower[1] +
              (int)floor((Z - actx->geo->rzgrid.lower[1]) / actx->geo->rzgrid.dx[1]);
    idxtemp = GKYL_MIN2(idxtemp, actx->geo->rzlocal.upper[1]);
    idxtemp = GKYL_MAX2(idxtemp, actx->geo->rzlocal.lower[1]);
    rzidx[1] = idxtemp;

    long loc = gkyl_range_idx((&actx->geo->rzlocal), rzidx);
    const double *psih = gkyl_array_cfetch(actx->geo->psiRZ, loc);

    double xc[2];
    gkyl_rect_grid_cell_center((&actx->geo->rzgrid), rzidx, xc);
    double x = (r_curr - xc[0]) / (actx->geo->rzgrid.dx[0] * 0.5);
    double y = (Z - xc[1]) / (actx->geo->rzgrid.dx[1] * 0.5);

    double grad[2];
    tok_eval_dg_flux_derivs(
      actx->geo->rzbasis.poly_order, psih, (double[]){x, y}, actx->geo->rzgrid.dx, grad, NULL
    );
    double dpsidR = grad[0], dpsidZ = grad[1];
    Br = actx->geo->cocos_psi_factor * dpsidZ / r_curr;
    Bz = -actx->geo->cocos_psi_factor * dpsidR / r_curr;
  }
  bmag = sqrt(Br * Br + Bz * Bz + Bphi * Bphi);
  return bmag;
}

void
tok_curlbhat_func(double psi, double r_curr, double Z, double phi, double *curlbhat, void *ctx)
{
  struct arc_length_ctx *actx = ctx;
  double fpolprime;
  double fpol = tok_fpol_at_psi(actx->geo, psi, &fpolprime);
  double Bphi = fpol / r_curr;

  // Now calculate psi's various derivatives
  double Br = 0.0, Bz = 0.0, bmag = 0.0;
  double dpsidR = 0.0, dpsidZ = 0.0;
  double d2psidR2 = 0.0, d2psidZ2 = 0.0, d2psidRdZ = 0.0;
  double dBdR = 0.0, dBdZ = 0.0;
  double dBrdR = 0.0, dBrdZ = 0.0;
  double dBzdR = 0.0, dBzdZ = 0.0;

  if (actx->geo->use_cubics) {
    double xn[2] = {r_curr, Z};
    double fout[4];
    actx->geo->efit->evf->eval_cubic_wgrad(0.0, xn, fout, actx->geo->efit->evf->ctx);
    dpsidR = fout[1];
    dpsidZ = fout[2];
    actx->geo->efit->evf->eval_cubic_wgrad2(0.0, xn, fout, actx->geo->efit->evf->ctx);
    d2psidR2 = fout[1];
    d2psidZ2 = fout[2];
    d2psidRdZ = fout[3];
  } else {
    int rzidx[2];
    int idxtemp = actx->geo->rzlocal.lower[0] +
                  (int)floor((r_curr - actx->geo->rzgrid.lower[0]) / actx->geo->rzgrid.dx[0]);
    idxtemp = GKYL_MIN2(idxtemp, actx->geo->rzlocal.upper[0]);
    idxtemp = GKYL_MAX2(idxtemp, actx->geo->rzlocal.lower[0]);
    rzidx[0] = idxtemp;
    idxtemp = actx->geo->rzlocal.lower[1] +
              (int)floor((Z - actx->geo->rzgrid.lower[1]) / actx->geo->rzgrid.dx[1]);
    idxtemp = GKYL_MIN2(idxtemp, actx->geo->rzlocal.upper[1]);
    idxtemp = GKYL_MAX2(idxtemp, actx->geo->rzlocal.lower[1]);
    rzidx[1] = idxtemp;

    long loc = gkyl_range_idx((&actx->geo->rzlocal), rzidx);
    const double *psih = gkyl_array_cfetch(actx->geo->psiRZ, loc);

    double xc[2];
    gkyl_rect_grid_cell_center((&actx->geo->rzgrid), rzidx, xc);
    double x = (r_curr - xc[0]) / (actx->geo->rzgrid.dx[0] * 0.5);
    double y = (Z - xc[1]) / (actx->geo->rzgrid.dx[1] * 0.5);

    double grad[2], hess[3];
    tok_eval_dg_flux_derivs(
      actx->geo->rzbasis.poly_order, psih, (double[]){x, y}, actx->geo->rzgrid.dx, grad, hess
    );
    dpsidR = grad[0];
    dpsidZ = grad[1];
    d2psidR2 = hess[0];
    d2psidZ2 = hess[1];
    d2psidRdZ = hess[2];
  }

  Br = actx->geo->cocos_psi_factor * dpsidZ / r_curr;
  Bz = -actx->geo->cocos_psi_factor * dpsidR / r_curr;
  bmag = sqrt(Br * Br + Bz * Bz + Bphi * Bphi);

  dBrdR = actx->geo->cocos_psi_factor * d2psidRdZ / r_curr - Br / r_curr;
  dBrdZ = actx->geo->cocos_psi_factor * d2psidZ2 / r_curr;
  dBzdR = -actx->geo->cocos_psi_factor * d2psidR2 / r_curr - Bz / r_curr;
  dBzdZ = -actx->geo->cocos_psi_factor * d2psidRdZ / r_curr;

  double dFdR = fpolprime * dpsidR;
  double dFdZ = fpolprime * dpsidZ;
  dBdR =
    1 / bmag * (Br * dBrdR + Bz * dBzdR + fpol / r_curr * (dFdR / r_curr - fpol / r_curr / r_curr));
  dBdZ = 1 / bmag * (Br * dBrdZ + Bz * dBzdZ + fpol / r_curr * dFdZ / r_curr);

  // Get contravariant R-Z-phi components of curlbhat (upperscript components on tangent basis).
  double polar_comp[3] = {0.0};
  polar_comp[0] = -dFdZ / (bmag * r_curr) + dBdZ * fpol / (bmag * bmag * r_curr); // R component ^1
  polar_comp[1] = (dBrdZ - dBzdR) / (bmag * r_curr) +
                  (dBdR * Bz - dBdZ * Br) / (bmag * bmag * r_curr); // Phi component ^2
  polar_comp[2] = dFdR / (bmag * r_curr) - dBdR * fpol / (bmag * bmag * r_curr);

  // Convert to cartesian
  curlbhat[0] = polar_comp[0] * cos(phi) - polar_comp[1] * sin(phi) * r_curr;
  curlbhat[1] = polar_comp[0] * sin(phi) + polar_comp[1] * cos(phi) * r_curr;
  curlbhat[2] = polar_comp[2];
}

/**
 * Build a conservative enclosure of psi over every RZ cell.
 *
 * R_psiZ finds the R values where psi(R,Z) = psi0 along one Z row by solving a
 * small polynomial in each R cell of that row. The scan is O(cells in the row)
 * and does not stop early, because a row normally holds fewer crossings than
 * the caller's root budget -- so every cell is solved even though psi in almost
 * all of them is nowhere near psi0. The cost therefore tracks the equilibrium
 * file's radial resolution rather than the grid being built, and on a finely
 * resolved equilibrium that scan dominates the whole geometry build.
 *
 * psi inside a cell is the modal expansion sum_i c_i b_i with b_0 constant, so
 *
 * psi(x) in [c_0 b_0 - S, c_0 b_0 + S],   S = sum_{i>0} |c_i| max|b_i|,
 *
 * which encloses psi by the triangle inequality. A cell whose enclosure
 * excludes psi0 cannot contain a root, so it is skipped without being solved.
 * The enclosure is widened before use, keeping the filter conservative: a cell
 * wrongly kept only costs the solve that would have happened anyway, whereas a
 * cell wrongly dropped would lose a root.
 *
 * @param basis Tensor Legendre basis used to expand the poloidal flux in each R-Z cell.
 * @param psi Array of modal flux coefficients indexed by local.
 * @param local Range of equilibrium cells to bound.
 * @param cell_out Output array of lower and upper flux bounds per cell. Release with gkyl_array_release.
 * @param block_out Output lower and upper bounds per radial block, grouped by Z row. Free with gkyl_free.
 * @param bsz_out Output number of radial cells per block, except for a possibly shorter final block.
 * @param nblk_out Output number of radial blocks per Z row.
 */
static void
tok_psi_enclosure(
  const struct gkyl_basis *basis, const struct gkyl_array *psi, const struct gkyl_range *local,
  struct gkyl_array **cell_out, double **block_out, int *bsz_out, int *nblk_out
)
{
  int nb = basis->num_basis;
  // Each Legendre factor has |P_n(x)| <= 1 on [-1,1] and P_n(1) = 1.
  // Thus every tensor mode attains its maximum magnitude at the same corner.
  const double corner[2] = {1.0, 1.0};
  double bsup[nb];
  basis->eval(corner, bsup);
  const double b0 = bsup[0]; // Constant mode used for the cell mean.
  for (int k = 1; k < nb; ++k) {
    bsup[k] = fabs(bsup[k]);
  }

  struct gkyl_array *bounds = gkyl_array_new(GKYL_DOUBLE, 2, psi->size);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(local, iter.idx);
    const double *c = gkyl_array_cfetch(psi, loc);

    double mean = c[0] * b0;
    double spread = 0.0;
    for (int k = 1; k < nb; ++k) {
      spread += fabs(c[k]) * bsup[k];
    }

    // Widen. The root solve tolerates a marginally negative discriminant, so a
    // root can sit just outside the exact range of psi in the cell.
    spread = 2.0 * spread + 1.0e-12 * fabs(mean);

    double *b = gkyl_array_fetch(bounds, loc);
    b[0] = mean - spread;
    b[1] = mean + spread;
  }

  *cell_out = bounds;

  // Coarse level: enclose runs of neighbouring R cells so the scan can reject a
  // whole run with a single test. A two-level scan costs about nr/b + b tests
  // per row, which is smallest at b = sqrt(nr), so the run length follows the
  // row rather than being fixed.
  int rlo = local->lower[0], rup = local->upper[0];
  int zlo = local->lower[1], zup = local->upper[1];
  int nr = rup - rlo + 1, nz = zup - zlo + 1;
  int bsz = (int)(sqrt((double)nr) + 0.5);
  if (bsz < 1) {
    bsz = 1;
  }
  int nblk = (nr + bsz - 1) / bsz;

  double *blocks = gkyl_malloc(sizeof(double[2]) * (size_t)nz * nblk);
  for (int iz = zlo; iz <= zup; ++iz) {
    for (int ib = 0; ib < nblk; ++ib) {
      double lo = DBL_MAX, hi = -DBL_MAX;
      int i0 = rlo + ib * bsz, i1 = i0 + bsz - 1;
      if (i1 > rup) {
        i1 = rup;
      }
      for (int ir = i0; ir <= i1; ++ir) {
        int cidx[2] = {ir, iz};
        const double *cb = gkyl_array_cfetch(bounds, gkyl_range_idx(local, cidx));
        lo = fmin(lo, cb[0]);
        hi = fmax(hi, cb[1]);
      }
      double *b = blocks + 2 * ((size_t)(iz - zlo) * nblk + ib);
      b[0] = lo;
      b[1] = hi;
    }
  }
  *block_out = blocks;
  *bsz_out = bsz;
  *nblk_out = nblk;
}

/**
 * The tensor basis is symmetric under exchanging its two coordinates up to a
 * permutation of its functions: b_k(x, y) = b_t[k](y, x). The permutation is
 * found by evaluation rather than written out, so it follows the basis's own
 * ordering; if none exists cubic_transpose_ok stays false.
 *
 * @param geo Geometry receiving the cubic basis permutation and its validity flag.
 */
static void
tok_geo_cubic_transpose(struct gkyl_tok_geo *geo)
{
  const struct gkyl_basis *basis = &geo->rzbasis_cubic;
  geo->cubic_transpose_ok = false;
  if (basis->num_basis != 16 || basis->ndim != 2 || basis->eval == 0) {
    return;
  }

  // Two points with no symmetry of their own, so that distinct functions
  // cannot agree at both.
  const double pt[2][2] = {
    {0.3141592653589793, -0.7071067811865476}, {-0.5772156649015329, 0.6180339887498949}
  };
  double v[2][16], w[2][16];
  for (int s = 0; s < 2; ++s) {
    double z[2] = {pt[s][0], pt[s][1]}, zt[2] = {pt[s][1], pt[s][0]};
    basis->eval(z, v[s]);
    basis->eval(zt, w[s]);
  }
  int t[16];
  for (int k = 0; k < 16; ++k) {
    int best = 0;
    double dbest = DBL_MAX;
    for (int j = 0; j < 16; ++j) {
      double d = fabs(v[0][k] - w[0][j]) + fabs(v[1][k] - w[1][j]);
      if (d < dbest) {
        dbest = d;
        best = j;
      }
    }
    // The same polynomial evaluated twice: equal to a few roundings.
    if (dbest > 64.0 * DBL_EPSILON * fmax(1.0, fabs(v[0][k]) + fabs(v[1][k]))) {
      return;
    }
    t[k] = best;
  }
  for (int k = 0; k < 16; ++k) {
    if (t[t[k]] != k) {
      return; // an exchange of coordinates is an involution
    }
  }
  for (int k = 0; k < 16; ++k) {
    geo->cubic_transpose[k] = t[k];
  }
  geo->cubic_transpose_ok = true;
}

/**
 * Build the flux bounds used to skip cells during contour searches.
 *
 * @param geo Geometry being initialized. It owns the cell and block bounds and, for cubic flux,
 *    stores the basis permutation used by fixed-R searches.
 */
static void
tok_geo_calc_psi_cell_bounds(struct gkyl_tok_geo *geo)
{
  if (!geo->use_cubics) {
    if (geo->rzbasis.eval != 0 && geo->rzbasis.ndim == 2) {
      tok_psi_enclosure(
        &geo->rzbasis, geo->psiRZ, &geo->rzlocal, &geo->psi_cell_bounds, &geo->psi_block_bounds,
        &geo->psi_block_size, &geo->psi_num_blocks
      );
    }
  } else if (geo->rzbasis_cubic.eval != 0 && geo->rzbasis_cubic.ndim == 2) {
    tok_psi_enclosure(
      &geo->rzbasis_cubic, geo->psiRZ_cubic, &geo->rzlocal_cubic, &geo->psi_cell_bounds_cubic,
      &geo->psi_block_bounds_cubic, &geo->psi_block_size_cubic, &geo->psi_num_blocks_cubic
    );
    tok_geo_cubic_transpose(geo);
  }
}

struct gkyl_tok_geo *
gkyl_tok_geo_new(const struct gkyl_efit_inp *inp, const struct gkyl_tok_geo_grid_inp *ginp)
{
  struct gkyl_tok_geo *geo = gkyl_malloc(sizeof(*geo));
  *geo = (struct gkyl_tok_geo){};

  geo->efit = gkyl_efit_new(inp);
  if (!geo->efit) {
    gkyl_free(geo);
    return NULL;
  }
  const struct gkyl_cocos *cocos = &gkyl_cocos_tokamak;
  geo->cocos_psi_factor =
    cocos->sigma_RvarphiZ_cocos * cocos->sigma_Bp_cocos / pow(2 * M_PI, cocos->e_Bp_cocos);
  geo->theta_orientation = geo->efit->sibry > geo->efit->simag ? 1 : -1;

  geo->plate_spec = ginp->plate_spec;
  geo->plate_func_lower = ginp->plate_func_lower;
  geo->plate_func_upper = ginp->plate_func_upper;

  geo->extend_to_limiter = ginp->extend_to_limiter;
  for (int slot = 0; slot < 2; ++slot) {
    const struct gkyl_tok_geo_wall_target *target = &ginp->divertor_wall[slot];
    if (!target->num_segments && !target->segments) {
      continue;
    }
    if (!ginp->plate_spec || !(slot ? ginp->plate_func_upper : ginp->plate_func_lower) ||
        ginp->plate_func_lower == ginp->plate_func_upper ||
        !tok_wall_target_valid(geo->efit, target->num_segments, target->segments)) {
      fprintf(
        stderr, "TOK_GEO_DIVERTOR_TARGET_INVALID slot=%d count=%d\n", slot, target->num_segments
      );
      abort();
    }
    int *segments = gkyl_malloc(target->num_segments * sizeof(int));
    memcpy(segments, target->segments, target->num_segments * sizeof(int));
    geo->divertor_wall[slot] = (struct gkyl_tok_geo_wall_target){target->num_segments, segments};
    if (geo->extend_to_limiter && ginp->is_verbose) {
      fprintf(stdout, "TOK_GEO_DIVERTOR_TARGET slot=%d segments=", slot);
      for (int k = 0; k < target->num_segments; ++k) {
        fprintf(stdout, "%s%d", k ? "," : "", segments[k]);
      }
      fprintf(stdout, "\n");
    }
  }

  geo->rzbasis = geo->efit->rzbasis;
  geo->rzbasis_cubic = geo->efit->rzbasis_cubic;
  geo->rzgrid = geo->efit->rzgrid;
  geo->rzgrid_cubic = geo->efit->rzgrid_cubic;
  geo->psiRZ = gkyl_array_acquire(geo->efit->psizr);
  geo->psiRZ_cubic = gkyl_array_acquire(geo->efit->psizr_cubic);

  geo->num_rzbasis = geo->rzbasis.num_basis;
  geo->rzlocal = geo->efit->rzlocal;
  geo->rzlocal_ext = geo->efit->rzlocal_ext;
  geo->rzlocal_cubic = geo->efit->rzlocal_cubic;
  geo->rzlocal_cubic_ext = geo->efit->rzlocal_cubic_ext;
  geo->fgrid = geo->efit->fluxgrid;
  geo->fbasis = geo->efit->fluxbasis;
  geo->frange = geo->efit->fluxlocal;
  geo->frange_ext = geo->efit->fluxlocal_ext;
  geo->fpoldg = gkyl_array_acquire(geo->efit->fpolflux);
  geo->fpolprimedg = gkyl_array_acquire(geo->efit->fpolprimeflux);
  geo->qdg = gkyl_array_acquire(geo->efit->qflux);
  geo->sibry = geo->efit->sibry;
  geo->psisep = ginp->use_cubics ? geo->efit->psisep_cubic : geo->efit->psisep;
  geo->zmaxis = geo->efit->zmaxis;

  geo->is_verbose = ginp->is_verbose;
  geo->use_cubics = ginp->use_cubics;
  geo->use_hyperbolic_numbers = ginp->use_hyperbolic_numbers;
  geo->root_param.eps = ginp->root_param.eps > 0 ? ginp->root_param.eps : 1e-10;
  geo->root_param.max_iter = ginp->root_param.max_iter > 0 ? ginp->root_param.max_iter : 100;

  geo->quad_param.max_level = ginp->quad_param.max_levels > 0 ? ginp->quad_param.max_levels : 10;
  geo->quad_param.eps = ginp->quad_param.eps > 0 ? ginp->quad_param.eps : 1e-10;

  if (geo->use_cubics) {
    if (geo->use_hyperbolic_numbers) {
      geo->calc_roots = calc_RdR_p3_hyperbolic;
    } else {
      geo->calc_roots = calc_RdR_p3;
    }
    geo->calc_grad_psi = calc_grad_psi_p3;
  } else if (geo->efit->rzbasis.poly_order == 1) {
    geo->calc_roots = calc_RdR_p1;
    geo->calc_grad_psi = calc_grad_psi_p1;
  } else if (geo->efit->rzbasis.poly_order == 2) {
    geo->calc_roots = calc_RdR_p2_tensor_nrc;
    geo->calc_grad_psi = calc_grad_psi_p2_tensor;
  }

  geo->stat = (struct gkyl_tok_geo_stat){};
  tok_geo_calc_psi_cell_bounds(geo);

  return geo;
}

int
tok_geo_Z_psiR_cubic(const struct gkyl_tok_geo *geo, double psi, double R, int nmax, double *Z)
{
  int nr = 0;
  if (geo->cubic_transpose_ok) {
    const struct gkyl_rect_grid *g = &geo->rzgrid_cubic;
    const struct gkyl_range *rl = &geo->rzlocal_cubic;
    int ridx = GKYL_MIN2(
      rl->upper[0], GKYL_MAX2(rl->lower[0], rl->lower[0] + (int)floor((R - g->lower[0]) / g->dx[0]))
    );
    for (int iz = rl->lower[1]; iz <= rl->upper[1] && nr < nmax; ++iz) {
      int idx[2] = {ridx, iz};
      long loc = gkyl_range_idx(rl, idx);
      if (geo->psi_cell_bounds_cubic && R >= g->lower[0] && R <= g->upper[0]) {
        const double *pbound = gkyl_array_cfetch(geo->psi_cell_bounds_cubic, loc);
        if (psi < pbound[0] || psi > pbound[1]) {
          continue;
        }
      }
      const double *p = gkyl_array_cfetch(geo->psiRZ_cubic, loc);
      double pt[16];
      for (int k = 0; k < 16; ++k) {
        pt[k] = p[geo->cubic_transpose[k]];
      }

      double xc[2];
      gkyl_rect_grid_cell_center(g, idx, xc);
      double x = (R - xc[0]) / (0.5 * g->dx[0]);
      double c[4], yr[3];
      tok_p3_row_coeffs(pt, psi, x, c);
      int ncell = tok_cubic_cell_roots(c, tok_p3_coeff_err(p, psi, x), yr);
      for (int k = 0; k < ncell && nr < nmax; ++k) {
        Z[nr++] = xc[1] + 0.5 * g->dx[1] * yr[k];
      }
    }
    return nr;
  }

  // Without a basis permutation, bracket sign-changing roots by sampling in Z.
  const struct gkyl_rect_grid *grid = &geo->rzgrid_cubic;
  const int nsamp = 8 * grid->cells[1];
  double z0 = grid->lower[1], f0 = tok_eval_psi_rz(geo, R, z0) - psi;
  double previous = f0;
  for (int i = 1; i <= nsamp && nr < nmax; ++i) {
    double z1 = grid->lower[1] + (grid->upper[1] - grid->lower[1]) * i / nsamp;
    double f1 = tok_eval_psi_rz(geo, R, z1) - psi;
    if (f0 == 0.0 && f1 != 0.0) {
      if (i == 1) {
        double rz[] = {R, z0}, grad[4];
        geo->efit->evf->eval_cubic_wgrad(0.0, rz, grad, geo->efit->evf->ctx);
        if (grad[2] != 0.0) {
          Z[nr++] = z0;
        }
      } else if (previous != 0.0 && (previous < 0.0) != (f1 < 0.0)) {
        Z[nr++] = z0;
      }
    } else if (f0 != 0.0 && f1 != 0.0 && (f0 < 0.0) != (f1 < 0.0)) {
      double lo = z0, hi = z1;
      for (int n = 0; n < 64; ++n) {
        double mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi) {
          break;
        }
        double fm = tok_eval_psi_rz(geo, R, mid) - psi;
        if (fm == 0.0) {
          lo = hi = mid;
          break;
        }
        if ((f0 < 0.0) == (fm < 0.0)) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      Z[nr++] = 0.5 * (lo + hi);
    }
    previous = f0;
    z0 = z1;
    f0 = f1;
  }
  return nr;
}

/**
 * Find the DG contour heights at a fixed radial coordinate in one equilibrium-grid column.
 *
 * @param geo Tokamak geometry with linear or quadratic DG flux.
 * @param psi Target poloidal flux.
 * @param ridx Radial cell index of the column.
 * @param x Reference radial coordinate within that column.
 * @param nmax Maximum number of intersections to write.
 * @param Z Output intersection heights [m] in ascending order.
 * @return Number of heights written.
 */
static int
tok_dg_column_roots(
  const struct gkyl_tok_geo *geo, double psi, int ridx, double x, int nmax, double *Z
)
{
  int nr = 0;
  for (int iz = geo->rzlocal.lower[1]; iz <= geo->rzlocal.upper[1] && nr < nmax; ++iz) {
    int idx[2] = {ridx, iz};
    long loc = gkyl_range_idx(&geo->rzlocal, idx);
    const double *p = gkyl_array_cfetch(geo->psiRZ, loc);

    // Skip cells whose flux bounds exclude this level.
    if (geo->psi_cell_bounds && fabs(x) <= 1.0) {
      const double *pbound = gkyl_array_cfetch(geo->psi_cell_bounds, loc);
      if (psi < pbound[0] || psi > pbound[1]) {
        continue;
      }
    }

    double xc[2];
    gkyl_rect_grid_cell_center(&geo->rzgrid, idx, xc);
    double roots[2] = {0.0, 0.0};
    int ncell = 0;

    if (geo->rzbasis.poly_order == 1) {
      double den = 3.0 * p[3] * x + 1.732050807568877 * p[2];
      double num = (2.0 * psi - p[0]) - 1.732050807568877 * p[1] * x;
      if (den != 0.0) {
        roots[ncell++] = num / den;
      }
    } else {
      double a = 0.125 * (45.0 * p[8] * x * x + 23.2379000772445 * p[7] * x - 15.0 * p[8] +
                          13.41640786499874 * p[5]);
      double b = 0.125 * (23.2379000772445 * p[6] * x * x + 12.0 * p[3] * x -
                          7.745966692414834 * p[6] + 6.928203230275509 * p[2]);
      double c =
        0.125 * ((13.41640786499874 * p[4] - 15.0 * p[8]) * x * x +
                 (6.928203230275509 * p[1] - 7.745966692414834 * p[7]) * x + 5.0 * p[8] -
                 4.47213595499958 * p[4] - 4.47213595499958 * p[5] + 4.0 * (p[0] - 2.0 * psi));
      double coeff_scale = fmax(fabs(a), fmax(fabs(b), fabs(c)));
      if (fabs(a) <= 64.0 * DBL_EPSILON * coeff_scale) {
        if (fabs(b) > 64.0 * DBL_EPSILON * coeff_scale) {
          roots[ncell++] = -c / b;
        }
      } else {
        double disc = b * b - 4.0 * a * c;
        double disc_tol = 256.0 * DBL_EPSILON * (b * b + fabs(4.0 * a * c));
        if (disc >= -disc_tol) {
          disc = fmax(0.0, disc);
          double sd = sqrt(disc);
          if (sd == 0.0) {
            roots[ncell++] = -0.5 * b / a;
          } else {
            double q = -0.5 * (b + copysign(sd, b));
            roots[ncell++] = q / a;
            roots[ncell++] = c / q;
          }
        }
      }
    }

    if (ncell == 2 && roots[0] > roots[1]) {
      double tmp = roots[0];
      roots[0] = roots[1];
      roots[1] = tmp;
    }
    for (int k = 0; k < ncell && nr < nmax; ++k) {
      double y = roots[k];
      if (gkyl_is_dfinite(y) && y >= -1.0 - 2e-12 && y <= 1.0 + 2e-12) {
        double z = xc[1] + 0.5 * geo->rzgrid.dx[1] * fmin(1.0, fmax(-1.0, y));
        if (nr == 0 || fabs(z - Z[nr - 1]) > 8 * DBL_EPSILON * fmax(geo->rzgrid.dx[1], fabs(z))) {
          Z[nr++] = z;
        }
      }
    }
  }
  return nr;
}

/**
 * Find vertical intersections of a flux surface at fixed major radius.
 *
 * @param geo Tokamak geometry supplying the active flux representation.
 * @param psi Poloidal flux defining the surface.
 * @param R Major radius of the search line [m].
 * @param nmax Maximum number of intersections to write.
 * @param Z Output vertical coordinates [m], in ascending order, with capacity nmax.
 * @return Number of intersections written, or zero if none were found.
 */
int
tok_geo_Z_psiR(const struct gkyl_tok_geo *geo, double psi, double R, int nmax, double *Z)
{
  if (geo->use_cubics) {
    return tok_geo_Z_psiR_cubic(geo, psi, R, nmax, Z);
  }
  int idx[] = {
    GKYL_MAX2(geo->rzlocal.lower[0], get_idx(0, R, &geo->rzgrid, &geo->rzlocal)),
    geo->rzlocal.lower[1]
  };
  double xc[2];
  gkyl_rect_grid_cell_center(&geo->rzgrid, idx, xc);
  return tok_dg_column_roots(geo, psi, idx[0], (R - xc[0]) / (0.5 * geo->rzgrid.dx[0]), nmax, Z);
}

/**
 * Compare two finite crossing heights in ascending order.
 *
 * @param a First height [m].
 * @param b Second height [m].
 * @return Sign of the difference.
 */
static int
tok_compare_height(const void *a, const void *b)
{
  double za = *(const double *)a, zb = *(const double *)b;
  return (za > zb) - (za < zb);
}

/**
 * Cache the heights where this flux surface meets interior radial faces on either branch.
 *
 * @param row Flux surface and reusable buffer owned by the geometry pass.
 */
static void
tok_prepare_face_heights(struct arc_length_ctx *row)
{
  const struct gkyl_tok_geo *geo = row->geo;
  if (row->dg_pieces && row->face_psi == row->psi) {
    return;
  }
  size_t old_capacity = row->face_capacity;
  row->face_psi = row->psi;
  row->num_face_z = 0;
  int max_roots = geo->rzbasis.poly_order * geo->rzgrid.cells[1];
  for (int ir = geo->rzlocal.lower[0] + 1; ir <= geo->rzlocal.upper[0]; ++ir) {
    size_t needed = row->num_face_z + max_roots;
    if (needed > row->face_capacity) {
      row->face_capacity = GKYL_MAX2(needed, 2 * row->face_capacity);
      row->face_z = gkyl_realloc(row->face_z, row->face_capacity * sizeof(double));
    }
    // Use the left face of the right-hand cell exactly, independent of coordinate roundoff.
    row->num_face_z +=
      tok_dg_column_roots(geo, row->psi, ir, -1, max_roots, row->face_z + row->num_face_z);
  }
  if (row->num_face_z > 1) {
    qsort(row->face_z, row->num_face_z, sizeof(double), tok_compare_height);
  }
  // A crossing adds at most one integration interval to the original Z slabs.
  size_t nz = geo->rzgrid.cells[1];
  if (!row->dg_pieces || old_capacity != row->face_capacity) {
    row->dg_pieces =
      gkyl_realloc(row->dg_pieces, 2 * (nz + row->face_capacity) * sizeof *row->dg_pieces);
  }
  memset(row->dg_pieces, 0, 2 * (nz + row->num_face_z) * sizeof *row->dg_pieces);
}

/**
 * Measure a contour interval within one DG cell, retaining endpoint-singular quadrature at turns.
 *
 * @param ctx Contour branch, flux, and integrand evaluation counter.
 * @param lo Lower height [m].
 * @param hi Upper height [m].
 * @param level Number of subdivisions remaining for the Gauss rules.
 * @return Poloidal arc length [m].
 */
static double
tok_dg_piece_arc(struct contour_ctx *ctx, double lo, double hi, int level)
{
  // Interior Gauss nodes avoid sampling a neighboring cell's slope at a shared face.
  double mid = lo + 0.5 * (hi - lo), half = 0.5 * (hi - lo), coarse = 0, fine = 0;
  for (int i = 0; i < 4; ++i) {
    coarse += gkyl_gauss_weights[4][i] * contour_func(mid + half * gkyl_gauss_ordinates[4][i], ctx);
  }
  for (int i = 0; i < 8; ++i) {
    fine += gkyl_gauss_weights[8][i] * contour_func(mid + half * gkyl_gauss_ordinates[8][i], ctx);
  }
  if (fine > 0 && fabs(fine - coarse) <= ctx->geo->quad_param.eps * fine) {
    return half * fine;
  }
  if (fine > 0 && level > 0 && lo < mid && mid < hi) {
    return tok_dg_piece_arc(ctx, lo, mid, level - 1) + tok_dg_piece_arc(ctx, mid, hi, level - 1);
  }
  // dR/dZ can diverge at a turning point. Tanh-sinh resolves the endpoint in that case.
  return gkyl_dbl_exp(
           contour_func, ctx, lo, hi, ctx->geo->quad_param.max_level, ctx->geo->quad_param.eps
  )
    .res;
}

/**
 * Reuse a measured interval when the branch and both endpoints agree.
 *
 * @param ctx Flux surface and branch supplied to the arc integrand.
 * @param saved Entry for this branch and interval in the current row's partition.
 * @param lo Lower height [m].
 * @param hi Upper height [m].
 * @return Poloidal arc length [m].
 */
static double
tok_cached_piece_arc(struct contour_ctx *ctx, struct tok_dg_arc_piece *saved, double lo, double hi)
{
  if (saved->lo == lo && saved->hi == hi && saved->rclose == ctx->last_R) {
    return saved->length;
  }
  double length = tok_dg_piece_arc(ctx, lo, hi, ctx->geo->quad_param.max_level);
  // Prefer the full interval (possibly clipped by a plate or turn) over a trial subinterval.
  if (saved->lo == saved->hi || saved->rclose != ctx->last_R ||
      (lo <= saved->lo && hi >= saved->hi)) {
    *saved = (struct tok_dg_arc_piece){.lo = lo, .hi = hi, .rclose = ctx->last_R, .length = length};
  }
  return length;
}

double
tok_integrate_psi_contour_memo(
  struct arc_length_ctx *row, double zmin, double zmax, double rclose, bool use_memo,
  bool fill_memo, double *memo
)
{
  const struct gkyl_tok_geo *geo = row->geo;
  struct contour_ctx ctx = {.geo = geo, .psi = row->psi, .last_R = rclose};
  const struct gkyl_rect_grid *grid = geo->use_cubics ? &geo->rzgrid_cubic : &geo->rzgrid;
  const struct gkyl_range *local = geo->use_cubics ? &geo->rzlocal_cubic : &geo->rzlocal;
  if (!geo->use_cubics) {
    tok_prepare_face_heights(row);
  }
  size_t ncuts = geo->use_cubics ? 0 : row->num_face_z;
  // Start at the first crossing above zmin, including for short partial integrals during inversion.
  size_t cut = 0, end = ncuts;
  while (cut < end) {
    size_t mid = cut + (end - cut) / 2;
    if (row->face_z[mid] <= zmin) {
      cut = mid + 1;
    } else {
      end = mid;
    }
  }

  int izlo = local->lower[1], ilo = GKYL_MAX2(izlo, get_idx(1, zmin, grid, local));
  int iup = get_idx(1, zmax, grid, local);
  double total = 0;
  for (int i = ilo; i <= iup; ++i) {
    double lo = grid->lower[1] + (i - izlo) * grid->dx[1];
    double hi = grid->lower[1] + (i - izlo + 1) * grid->dx[1];
    double a = fmax(zmin, lo), b = fmin(zmax, hi);
    if (a >= b) {
      continue;
    }
    // Compare the clipped endpoints directly: subtracting the slab faces can round away from dz.
    if (use_memo && !fill_memo && a == lo && b == hi) {
      total += memo[i - izlo];
      continue;
    }

    // Each passed Z face or radial-face crossing advances one slot in the joint partition.
    size_t base = (rclose == row->rleft ? 0 : grid->cells[1] + ncuts) + i - izlo;
    double length = 0;
    while (cut < ncuts && row->face_z[cut] < b) {
      double z = row->face_z[cut];
      // Coincident crossings, slab boundaries and cuts from a cached slab add no interval.
      if (z > a) {
        length += tok_cached_piece_arc(&ctx, &row->dg_pieces[base + cut], a, z);
        a = z;
      }
      ++cut;
    }
    length +=
      geo->use_cubics ?
        gkyl_dbl_exp(contour_func, &ctx, a, b, geo->quad_param.max_level, geo->quad_param.eps).res :
        tok_cached_piece_arc(&ctx, &row->dg_pieces[base + cut], a, b);
    if (use_memo && fill_memo) {
      memo[i - izlo] = length;
    }
    total += length;
  }
  ((struct gkyl_tok_geo *)geo)->stat.nquad_cont_calls += ctx.ncall;
  return total;
}

/**
 * Select the crossing nearest the previous sample. If a scan fills the local
 * buffer, repeat it with room for all roots of the active grid along that line.
 *
 * @param geo Tokamak geometry supplying the active flux representation.
 * @param psi Poloidal flux of the contour being followed.
 * @param sweep_r True to hold R fixed and solve for Z, false to hold Z fixed and solve for R.
 * @param coord Fixed R or Z coordinate for this sample [m].
 * @param previous Value of the coordinate being solved for at the previous sample [m].
 * @param next Output coordinate of the nearest crossing [m], written on success.
 * @return True if a crossing was found.
 */
static bool
tok_nearest_contour_crossing(
  const struct gkyl_tok_geo *geo, double psi, bool sweep_r, double coord, double previous,
  double *next
)
{
  enum { local_capacity = 16 };
  double local[4 * local_capacity], *buffer = local;
  const struct gkyl_rect_grid *grid = geo->use_cubics ? &geo->rzgrid_cubic : &geo->rzgrid;
  // Reject out-of-grid plate coordinates before the root scan indexes an equilibrium cell.
  int dir = sweep_r ? 0 : 1;
  if (!gkyl_is_dfinite(coord) || coord < grid->lower[dir] || coord > grid->upper[dir]) {
    return false;
  }

  int max_roots = (geo->use_cubics ? 3 : geo->rzbasis.poly_order) * grid->cells[sweep_r ? 1 : 0];
  int capacity = local_capacity, nr;
  for (;;) {
    nr = sweep_r ? tok_geo_Z_psiR(geo, psi, coord, capacity, buffer) :
                   gkyl_tok_geo_R_psiZ(
                     geo, psi, coord, capacity, buffer, buffer + capacity, buffer + 2 * capacity,
                     buffer + 3 * capacity
                   );
    if (nr < capacity || capacity >= max_roots) {
      break;
    }
    capacity = max_roots;
    buffer = gkyl_malloc((sweep_r ? 1u : 4u) * capacity * sizeof *buffer);
  }
  if (nr > 0) {
    *next = choose_closest(previous, buffer, buffer, nr);
  }
  if (buffer != local) {
    gkyl_free(buffer);
  }
  return nr > 0;
}

// Use the nulls of the same reconstruction that supplies the contour roots.
int
tok_geo_xpts(const struct gkyl_tok_geo *geo, const double **r, const double **z)
{
  *r = geo->use_cubics ? geo->efit->Rxpt_cubic : geo->efit->Rxpt;
  *z = geo->use_cubics ? geo->efit->Zxpt_cubic : geo->efit->Zxpt;
  return geo->use_cubics ? geo->efit->num_xpts_cubic : geo->efit->num_xpts;
}

/**
 * Identify an X-point of the active separatrix reconstruction.
 *
 * @param geo Active equilibrium.
 * @param psi Flux of the requested row.
 * @param r Major radius of the point [m].
 * @param z Height of the point [m].
 * @return True at an X-point of the active flux reconstruction.
 */
static bool
tok_at_xpt(const struct gkyl_tok_geo *geo, double psi, double r, double z)
{
  if (!geo->efit || psi != geo->psisep) {
    return false;
  }
  const double *rx, *zx;
  int n = tok_geo_xpts(geo, &rx, &zx);
  for (int i = 0; i < n; ++i) {
    if (r == rx[i] && z == zx[i]) {
      return true;
    }
  }
  return false;
}

/**
 * Verify a long contour chord by following crossings in the original sweep direction.
 *
 * @param geo Equilibrium supplying the active flux reconstruction.
 * @param psi Poloidal flux of the contour.
 * @param sweep_r True to hold R fixed and solve for Z, false to hold Z fixed and solve for R.
 * @param a First sweep coordinate [m].
 * @param va Contour crossing at a [m].
 * @param b Last sweep coordinate [m].
 * @param vb Contour crossing at b [m].
 * @param limit Maximum distance between consecutive roots [m].
 * @param depth Number of bisections of the original interval.
 * @return True if intermediate roots connect the endpoints in steps within the limit.
 */
static bool
tok_resolve_contour_chord(
  const struct gkyl_tok_geo *geo, double psi, bool sweep_r, double a, double va, double b,
  double vb, double limit, int depth
)
{
  const double length = hypot(b - a, vb - va);
  if (length <= limit) {
    // At the saddle the two branches meet, and the line solve can miss the double root.
    // Elsewhere verify that approaching the endpoint actually selects its crossing.
    double end;
    if (tok_at_xpt(geo, psi, sweep_r ? b : vb, sweep_r ? vb : b) ||
        (tok_nearest_contour_crossing(geo, psi, sweep_r, b, va, &end) &&
         fabs(end - vb) <= 1e-8 * fmax(1., fabs(vb)))) {
      return true;
    }
  }
  double mid = a + 0.5 * (b - a), value;
  if (depth >= DBL_MANT_DIG || mid == a || mid == b ||
      !tok_nearest_contour_crossing(geo, psi, sweep_r, mid, va, &value) ||
      !gkyl_is_dfinite(value)) {
    return false;
  }
  double residual = tok_eval_psi_rz(geo, sweep_r ? mid : value, sweep_r ? value : mid) - psi;
  return gkyl_is_dfinite(residual) && fabs(residual) <= 1e-9 * fmax(1., fabs(psi)) &&
         tok_resolve_contour_chord(geo, psi, sweep_r, a, va, mid, value, limit, depth + 1) &&
         tok_resolve_contour_chord(geo, psi, sweep_r, mid, value, b, vb, limit, depth + 1);
}

bool
tok_build_contour_candidate(
  const struct gkyl_tok_geo *geo, double psi, bool param_is_r, double rfixed, double zfixed,
  double rx, double zx, int n, double *r, double *z, bool cluster_fixed_endpoint, bool refine,
  double *score
)
{
  const struct gkyl_rect_grid *grid = geo->use_cubics ? &geo->rzgrid_cubic : &geo->rzgrid;
  if (n < 3 || !gkyl_is_dfinite(psi) || !gkyl_is_dfinite(rfixed) || !gkyl_is_dfinite(zfixed) ||
      !gkyl_is_dfinite(rx) || !gkyl_is_dfinite(zx) || (param_is_r ? rfixed == rx : zfixed == zx) ||
      fmin(rfixed, rx) < grid->lower[0] || fmax(rfixed, rx) > grid->upper[0] ||
      fmin(zfixed, zx) < grid->lower[1] || fmax(zfixed, zx) > grid->upper[1]) {
    return false;
  }
  r[0] = rfixed;
  z[0] = zfixed;
  r[n - 1] = rx;
  z[n - 1] = zx;
  double total = 0.0, max_step = 0.0, ds = 0.0;
  for (int i = 0; i < n; ++i) {
    if (i > 0 && i < n - 1) {
      double f = i / (double)(n - 1);
      if (param_is_r) {
        // At a midplane R extremum, Z varies as the square root of the radial displacement.
        if (cluster_fixed_endpoint) {
          f *= f;
        }
        r[i] = rfixed + f * (rx - rfixed);
        if (!tok_nearest_contour_crossing(geo, psi, true, r[i], z[i - 1], &z[i])) {
          return false;
        }
      } else {
        z[i] = zfixed + f * (zx - zfixed);
        if (!tok_nearest_contour_crossing(geo, psi, false, z[i], r[i - 1], &r[i])) {
          return false;
        }
      }
    }
    if (!gkyl_is_dfinite(r[i]) || !gkyl_is_dfinite(z[i])) {
      return false;
    }
    double residual = tok_eval_psi_rz(geo, r[i], z[i]) - psi;
    if (!gkyl_is_dfinite(residual) || fabs(residual) > 1e-9 * fmax(1.0, fabs(psi))) {
      return false;
    }
    if (i > 0) {
      ds = hypot(r[i] - r[i - 1], z[i] - z[i - 1]);
      if (!(ds > 0.0) || !gkyl_is_dfinite(ds)) {
        return false;
      }
      total += ds;
      max_step = fmax(max_step, ds);
    }
  }
  // A branch jump can reach the right flux at every sample but leave a long chord.
  double mean = total / (n - 1);
  double cell_diag = hypot(grid->dx[0], grid->dx[1]);
  if (max_step > 16.0 * mean && max_step > 0.5 * cell_diag) {
    return false;
  }
  if (max_step > 2.0 * cell_diag) {
    if (!refine) {
      return false;
    }
    const double *coord = param_is_r ? r : z, *value = param_is_r ? z : r;
    for (int i = 1; i < n; ++i) {
      if (hypot(r[i] - r[i - 1], z[i] - z[i - 1]) > 2.0 * cell_diag &&
          !tok_resolve_contour_chord(
            geo, psi, param_is_r, coord[i - 1], value[i - 1], coord[i], value[i], 2.0 * cell_diag, 0
          )) {
        return false;
      }
    }
  }
  *score = (max_step + 4.0 * ds) / mean;
  return gkyl_is_dfinite(*score);
}

/**
 * Check that the height between the two radial roots agrees with the proposed turn.
 *
 * @param geo Equilibrium supplying the active flux reconstruction.
 * @param psi Poloidal flux of the row.
 * @param rin Inboard root at the proposed turn [m].
 * @param rout Outboard root at the proposed turn [m].
 * @param zturn Bracketed turning height [m].
 * @return True if the branches meet at this height.
 */
static bool
tok_branches_meet_at_turn(
  const struct gkyl_tok_geo *geo, double psi, double rin, double rout, double zturn
)
{
  double apex;
  return tok_nearest_contour_crossing(geo, psi, true, 0.5 * (rout + rin), zturn, &apex) &&
         fabs(apex - zturn) <= 2e-12 + 64 * DBL_EPSILON * fabs(zturn);
}

/**
 * Follow the inboard and outboard midplane crossings to their common vertical turning point.
 * Store the branches in opposite order on either side of the turn.
 *
 * @param geo Equilibrium with the block's inboard and outboard radial references.
 * @param psi Poloidal flux of the surface.
 * @param zturn Physical height of the requested turn [m].
 * @param nside Number of stations from the lower to the upper turn on one side.
 * @param turn Index of the requested turn, zero for lower and nside-1 for upper.
 * @param radius Output radii on the two branches [m], capacity 2*nside-1.
 * @param height Output heights on the two branches [m], capacity 2*nside-1.
 * @return True if both branches reach the same turning point.
 */
static bool
tok_trace_branches_to_turn(
  const struct gkyl_tok_geo *geo, double psi, double zturn, int nside, int turn, double *radius,
  double *height
)
{
  int mid = (nside - 1) / 2, last = 2 * (nside - 1);
  double inner = geo->rleft, outer = geo->rright;
  const struct gkyl_rect_grid *grid = geo->use_cubics ? &geo->rzgrid_cubic : &geo->rzgrid;
  double cell_diag = hypot(grid->dx[0], grid->dx[1]);
  int count = abs(turn - mid);
  double prev_z = geo->zmaxis;
  for (int k = 0; k <= count; ++k) {
    int i = mid + (turn > mid ? k : -k);
    // Cluster samples near the turn, where R varies as the square root of the distance in Z.
    double f = (count - k) / (double)count;
    double z = k == 0 ? geo->zmaxis : zturn + f * f * (geo->zmaxis - zturn);
    double rin, rout;
    if (!tok_nearest_contour_crossing(geo, psi, false, z, inner, &rin) ||
        !tok_nearest_contour_crossing(geo, psi, false, z, outer, &rout)) {
      return false;
    }
    if (k == 0 && !(rin < geo->efit->rmaxis && geo->efit->rmaxis < rout)) {
      return false;
    }
    if (k > 0 &&
        ((fabs(rin - inner) > 2 * cell_diag &&
          !tok_resolve_contour_chord(geo, psi, false, prev_z, inner, z, rin, 2 * cell_diag, 0)) ||
         (fabs(rout - outer) > 2 * cell_diag &&
          !tok_resolve_contour_chord(geo, psi, false, prev_z, outer, z, rout, 2 * cell_diag, 0)))) {
      return false;
    }
    if (k == count) {
      // A cropped branch pair also has two roots at its last Z. At a true turn
      // the height between the roots agrees with the bracketed extremum.
      if (!tok_branches_meet_at_turn(geo, psi, rin, rout, zturn)) {
        return false;
      }
      rin = rout;
    } else if (!(rin < rout)) {
      return false;
    }
    radius[i] = outer = rout;
    radius[last - i] = inner = rin;
    height[i] = height[last - i] = z;
    prev_z = z;
  }
  return true;
}

/**
 * Interpolate a reference path by chord length and project onto the flux surface.
 *
 * @param geo Tokamak equilibrium supplying contour crossings.
 * @param psi Poloidal flux of the surface.
 * @param br Reference radii [m].
 * @param bz Reference heights [m].
 * @param bs Cumulative reference chord lengths [m].
 * @param nb Number of reference nodes.
 * @param target Chord distance from the first node [m]. Closed paths may wrap by one revolution.
 * @param r Output major radius [m].
 * @param z Output height [m].
 * @return True if the interpolated point can be projected onto the local contour.
 */
static bool
tok_sample_trace_at_arc(
  const struct gkyl_tok_geo *geo, double psi, const double *br, const double *bz, const double *bs,
  int nb, double target, double *r, double *z
)
{
  double total = bs[nb - 1];
  if (target < 0) {
    target += total;
  }
  if (target >= total) {
    target -= total;
  }
  int lo = 0, hi = nb - 1;
  while (hi - lo > 1) {
    int mid = lo + (hi - lo) / 2;
    if (bs[mid] <= target) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  double w = (target - bs[lo]) / (bs[hi] - bs[lo]);
  double dr = br[hi] - br[lo], dz = bz[hi] - bz[lo];
  *r = br[lo] + w * dr;
  *z = bz[lo] + w * dz;
  // Hold the better-resolved coordinate fixed, including across a Z turning point.
  bool sweep_r = fabs(dr) > fabs(dz);
  double previous = sweep_r ? *z : *r;
  if (!tok_nearest_contour_crossing(
        geo, psi, sweep_r, sweep_r ? *r : *z, previous, sweep_r ? z : r
      ) ||
      fabs((sweep_r ? *z : *r) - previous) > bs[hi] - bs[lo]) {
    return false;
  }
  double residual = tok_eval_psi_rz(geo, *r, *z) - psi;
  return gkyl_is_dfinite(residual) && fabs(residual) <= 1e-9 * fmax(1.0, fabs(psi));
}

/**
 * Accumulate the chord lengths of a sampled contour in traversal order.
 *
 * @param n Number of stations in the contour.
 * @param r Major radii of the stations [m].
 * @param z Heights of the stations [m].
 * @param arc Output cumulative distances [m], starting at zero.
 * @return True if each station adds a finite, positive distance.
 */
static bool
tok_trace_chord_lengths(int n, const double *r, const double *z, double *arc)
{
  arc[0] = 0;
  for (int i = 1; i < n; ++i) {
    arc[i] = arc[i - 1] + hypot(r[i] - r[i - 1], z[i] - z[i - 1]);
    if (!gkyl_is_dfinite(arc[i]) || !(arc[i] > arc[i - 1])) {
      return false;
    }
  }
  return true;
}

/**
 * Build the closed core reference loop in geometric order, starting at the lower turn.
 *
 * @param geo Equilibrium with core branch references.
 * @param psi Flux of the regular surface.
 * @param zlo Lower turning height [m].
 * @param zup Upper turning height [m].
 * @param n Number of stations per branch.
 * @param br Output reference radii [m], length 2*n-1.
 * @param bz Output reference heights [m], length 2*n-1.
 * @param bs Output cumulative chord lengths [m], length 2*n-1.
 * @return True when both branches close and each chord has positive length.
 */
static bool
tok_closed_core_base(
  const struct gkyl_tok_geo *geo, double psi, double zlo, double zup, int n, double *br, double *bz,
  double *bs
)
{
  const struct gkyl_rect_grid *grid = geo->use_cubics ? &geo->rzgrid_cubic : &geo->rzgrid;
  if (!(grid->lower[1] <= zlo && zlo < geo->zmaxis && geo->zmaxis < zup && zup <= grid->upper[1]) ||
      !tok_trace_branches_to_turn(geo, psi, zlo, n, 0, br, bz) ||
      !tok_trace_branches_to_turn(geo, psi, zup, n, n - 1, br, bz)) {
    return false;
  }
  return tok_trace_chord_lengths(2 * n - 1, br, bz, bs);
}

/**
 * Locate a core block endpoint on its reference branch using the crossings at the endpoint height.
 *
 * @param geo Tokamak equilibrium.
 * @param psi Requested surface flux.
 * @param n Number of reference stations per branch.
 * @param br Reference loop radii [m].
 * @param bz Reference loop heights [m].
 * @param bs Cumulative chord lengths [m].
 * @param end Physical endpoint (R,Z) [m].
 * @param arc Output distance from the lower turn [m].
 * @return True if the endpoint belongs to this loop.
 */
static bool
tok_core_xptcut_arc(
  const struct gkyl_tok_geo *geo, double psi, int n, const double *br, const double *bz,
  const double *bs, const double end[2], double *arc
)
{
  const struct gkyl_rect_grid *grid = geo->use_cubics ? &geo->rzgrid_cubic : &geo->rzgrid;
  if (!gkyl_is_dfinite(end[0]) || !gkyl_is_dfinite(end[1]) || end[0] < grid->lower[0] ||
      end[0] > grid->upper[0] || end[1] < bz[0] || end[1] > bz[n - 1]) {
    return false;
  }
  double residual = tok_eval_psi_rz(geo, end[0], end[1]) - psi;
  if (!gkyl_is_dfinite(residual) || fabs(residual) > 1e-9 * fmax(1., fabs(psi))) {
    return false;
  }

  double best = DBL_MAX;
  for (int i = 0; i < 2 * n - 2; ++i) {
    if (end[1] < fmin(bz[i], bz[i + 1]) || end[1] > fmax(bz[i], bz[i + 1])) {
      continue;
    }
    double dr = br[i + 1] - br[i], dz = bz[i + 1] - bz[i], ds = bs[i + 1] - bs[i];
    double f = ((end[0] - br[i]) * dr + (end[1] - bz[i]) * dz) / (ds * ds);
    f = fmin(1., fmax(0., f));
    double rlin = br[i] + f * dr, zlin = bz[i] + f * dz, d = hypot(end[0] - rlin, end[1] - zlin);
    if (d >= best || d > ds) {
      continue;
    }
    // Check the branch in its better-conditioned coordinate near a turn.
    bool sweep_r = fabs(dr) > fabs(dz);
    double root;
    if (tok_nearest_contour_crossing(
          geo, psi, sweep_r, sweep_r ? end[0] : end[1], sweep_r ? zlin : rlin, &root
        ) &&
        fabs(root - end[sweep_r ? 1 : 0]) <= 1e-8 * fmax(1., fabs(root))) {
      best = d;
      *arc = bs[i] + f * ds;
    }
  }
  return best < DBL_MAX;
}

/**
 * Sample the directed arc between two cuts on a regular core loop.
 *
 * @param geo Equilibrium in the internal COCOS 3 convention.
 * @param psi Flux of the regular core surface.
 * @param zlo Lower turning height [m].
 * @param zup Upper turning height [m].
 * @param n Number of output stations including both endpoints.
 * @param first Starting X-point cut (R,Z) [m] for outward-increasing flux.
 * @param last Ending X-point cut (R,Z) [m] for outward-increasing flux, or NULL for a complete revolution.
 * @param r Output major radii [m].
 * @param z Output heights [m].
 * @return True when the cuts belong to the same loop and the directed arc can be sampled.
 */
static bool
tok_core_trace_between_xptcuts(
  const struct gkyl_tok_geo *geo, double psi, double zlo, double zup, int n, const double first[2],
  const double *last, double *r, double *z
)
{
  if (n < 5 || n > INT_MAX / 2 || !gkyl_is_dfinite(psi)) {
    return false;
  }
  int nb = 2 * n - 1;
  double *br = gkyl_malloc(3 * (size_t)nb * sizeof *br), *bz = br + nb, *bs = bz + nb;
  double start = 0, end = 0;
  bool ok = tok_closed_core_base(geo, psi, zlo, zup, n, br, bz, bs) &&
            tok_core_xptcut_arc(geo, psi, n, br, bz, bs, first, &start);
  if (ok && last) {
    ok = tok_core_xptcut_arc(geo, psi, n, br, bz, bs, last, &end);
  }
  if (ok) {
    double total = bs[nb - 1], arc = total;
    if (last) {
      arc = end - start;
      if (arc < 0) {
        arc += total;
      }
      ok = arc > 0 && arc < total;
    }
    // Reversing psi reverses traversal of the same physical segment.
    for (int i = 1; ok && i < n - 1; ++i) {
      double target = start + arc * i / (double)(n - 1);
      int k = geo->theta_orientation > 0 ? i : n - 1 - i;
      ok = tok_sample_trace_at_arc(geo, psi, br, bz, bs, nb, target, &r[k], &z[k]);
    }
    int a = geo->theta_orientation > 0 ? 0 : n - 1, b = n - 1 - a;
    r[a] = first[0];
    z[a] = first[1];
    r[b] = last ? last[0] : first[0];
    z[b] = last ? last[1] : first[1];
  }
  gkyl_free(br);
  return ok;
}

bool
tok_ext_build_closed_core_trace(
  const struct gkyl_tok_geo *geo, double psi, double zlo, double zup, int n, double rxptcut,
  double zxptcut, double *r, double *z
)
{
  return tok_core_trace_between_xptcuts(
    geo, psi, zlo, zup, n, (double[]){rxptcut, zxptcut}, NULL, r, z
  );
}

bool
tok_build_lsn_upper_trace(
  const struct gkyl_tok_geo *geo, double psi, double zup, int n, const double outer[2],
  const double inner[2], double *r, double *z
)
{
  const struct gkyl_rect_grid *grid = geo->use_cubics ? &geo->rzgrid_cubic : &geo->rzgrid;
  if (n < 5 || n > INT_MAX / 2 || !gkyl_is_dfinite(psi) ||
      !(zup > geo->zmaxis && zup <= grid->upper[1])) {
    return false;
  }
  int nb = 2 * n - 1, mid = (n - 1) / 2, first = mid, last = nb - 1 - mid;
  double *br = gkyl_malloc(3 * (size_t)nb * sizeof *br), *bz = br + nb, *bs = bz + nb;
  bool ok = tok_trace_branches_to_turn(geo, psi, zup, n, n - 1, br, bz);

  // Extend each midplane crossing down its own branch. Seeding at the midplane
  // also distinguishes the two paths when both ends coincide at the saddle.
  for (int side = 0; ok && side < 2; ++side) {
    const double *end = side ? inner : outer;
    int start = side ? last : first;
    if (end[1] == geo->zmaxis) {
      ok = fabs(br[start] - end[0]) <= 64 * DBL_EPSILON * fmax(1., fabs(end[0]));
      continue;
    }
    int offset = side ? last : 0;
    double score;
    ok = end[1] < geo->zmaxis && tok_build_contour_candidate(
                                   geo, psi, false, br[start], geo->zmaxis, end[0], end[1], mid + 1,
                                   br + offset, bz + offset, false, true, &score
                                 );
    // Close regular branches on the root reached from the preceding station.
    // At the separatrix the supplied saddle can be a double root in R.
    if (ok && psi != geo->psisep) {
      double crossing;
      ok = tok_nearest_contour_crossing(geo, psi, false, end[1], br[offset + mid - 1], &crossing) &&
           fabs(crossing - end[0]) <= 1e-8 * fmax(1., fabs(crossing));
    }
    if (side) {
      last = nb - 1;
    } else if (ok) {
      // The complete path starts at the outboard end and rises to the upper turn.
      first = 0;
      for (int i = 0; i < mid - i; ++i) {
        double rr = br[i], zz = bz[i];
        br[i] = br[mid - i];
        bz[i] = bz[mid - i];
        br[mid - i] = rr;
        bz[mid - i] = zz;
      }
    }
  }
  int count = last - first + 1;
  ok = ok && tok_trace_chord_lengths(count, br + first, bz + first, bs);
  if (ok) {
    // Sample equal arc fractions in the internal COCOS 3 field direction.
    for (int i = 1; ok && i < n - 1; ++i) {
      int idx = geo->theta_orientation > 0 ? i : n - 1 - i;
      ok = tok_sample_trace_at_arc(
        geo, psi, br + first, bz + first, bs, count, bs[count - 1] * i / (n - 1), &r[idx], &z[idx]
      );
    }
    int a = geo->theta_orientation > 0 ? 0 : n - 1, b = n - 1 - a;
    r[a] = outer[0];
    z[a] = outer[1];
    r[b] = inner[0];
    z[b] = inner[1];
  }
  gkyl_free(br);
  return ok;
}

double
gkyl_tok_geo_integrate_psi_contour(
  const struct gkyl_tok_geo *geo, double psi, double zmin, double zmax, double rclose
)
{
  struct arc_length_ctx row = {.geo = geo, .psi = psi};
  double length = tok_integrate_psi_contour_memo(&row, zmin, zmax, rclose, false, false, NULL);
  gkyl_free(row.dg_pieces);
  gkyl_free(row.face_z);
  return length;
}

int
gkyl_tok_geo_R_psiZ(
  const struct gkyl_tok_geo *geo, double psi, double Z, int nmaxroots, double *R, double *dRdZ,
  double *dR, double *dZ
)
{
  if (geo->use_cubics) {
    return R_psiZ_cubic(geo, psi, Z, nmaxroots, R, dRdZ, dR, dZ);
  } else {
    return R_psiZ(geo, psi, Z, nmaxroots, R, dRdZ, dR, dZ);
  }
}

bool
tok_init_core_ray(
  const struct gkyl_tok_geo *geo, bool upper, double psi_far, double zlo, double zup,
  struct tok_core_ray *ray
)
{
  const double *rx, *zx;
  int nx = tok_geo_xpts(geo, &rx, &zx);
  if (nx < (upper ? 2 : 1)) {
    return false;
  }
  double fraction = (psi_far - geo->efit->simag) / (geo->psisep - geo->efit->simag);
  if (!gkyl_is_dfinite(fraction) || !(fraction > 0 && fraction < 1)) {
    return false;
  }
  int index = nx > 1 && zx[0] > zx[1] ? !upper : upper;
  double rnull = rx[index], znull = zx[index];
  if (!gkyl_is_dfinite(rnull) || !gkyl_is_dfinite(znull)) {
    return false;
  }
  double null_residual = tok_eval_psi_rz(geo, rnull, znull) - geo->psisep;
  if (!gkyl_is_dfinite(null_residual) ||
      fabs(null_residual) > 1e-9 * fmax(1.0, fabs(geo->psisep))) {
    return false;
  }

  // Search only the corresponding half of the closed far surface. The starting
  // sample for the lower half wraps through zero at the bottom of the loop.
  enum { n = 257, last = 2 * (n - 1), mid = (n - 1) / 2 };
  double br[last + 1], bz[last + 1], bs[last + 1];
  if (!tok_closed_core_base(geo, psi_far, zlo, zup, n, br, bz, bs)) {
    return false;
  }
  int first = upper ? mid : -mid, final = upper ? last - mid : mid, best = first;
  double dmin = DBL_MAX, rf = 0, zf = 0;
  for (int j = first; j <= final; ++j) {
    int k = j < 0 ? j + last : j;
    double d = hypot(br[k] - rnull, bz[k] - znull);
    if (d < dmin) {
      best = j;
      dmin = d;
      rf = br[k];
      zf = bz[k];
    }
  }
  // Refine the closest point between the adjacent stations on the flux surface.
  int left = GKYL_MAX2(first, best - 1), right = GKYL_MIN2(final, best + 1);
  double lo = left < 0 ? bs[left + last] - bs[last] : bs[left];
  double hi = right < 0 ? bs[right + last] - bs[last] : bs[right];
  const double gr = 0.6180339887498948482;
  for (int iter = 0; iter < 64; ++iter) {
    double a = hi - gr * (hi - lo), b = lo + gr * (hi - lo);
    if (a >= b || a <= lo || b >= hi) {
      break;
    }
    double targets[] = {a, b}, dist[2];
    for (int j = 0; j < 2; ++j) {
      double rt, zt;
      if (!tok_sample_trace_at_arc(geo, psi_far, br, bz, bs, last + 1, targets[j], &rt, &zt)) {
        return false;
      }
      dist[j] = hypot(rt - rnull, zt - znull);
      if (dist[j] < dmin) {
        dmin = dist[j];
        rf = rt;
        zf = zt;
      }
    }
    if (dist[0] <= dist[1]) {
      hi = b;
    } else {
      lo = a;
    }
  }
  double far_residual = tok_eval_psi_rz(geo, rf, zf) - psi_far;
  if (!gkyl_is_dfinite(far_residual) || fabs(far_residual) > 1e-9 * fmax(1.0, fabs(psi_far))) {
    return false;
  }
  *ray = (struct tok_core_ray){.xpt = {rnull, znull}, .far = {rf, zf}, .psi_far = psi_far};
  return true;
}

bool
tok_core_ray_endpoint(
  const struct gkyl_tok_geo *geo, const struct tok_core_ray *ray, double psi, double end[2]
)
{
  double delta = ray->psi_far - geo->psisep, q = (psi - geo->psisep) / delta;
  if (!gkyl_is_dfinite(q) || q < 0 || q > 1) {
    return false;
  }
  if (psi == geo->psisep || psi == ray->psi_far) {
    memcpy(end, psi == geo->psisep ? ray->xpt : ray->far, 2 * sizeof *end);
    return true;
  }
  const int nsamp = 512;
  double dr = ray->far[0] - ray->xpt[0], dz = ray->far[1] - ray->xpt[1];
  double prev = (tok_eval_psi_rz(geo, ray->xpt[0], ray->xpt[1]) - geo->psisep) / delta;
  double min_before = fmin(0.0, prev), lo = 0, hi = 0;
  int crossings = 0, downward = 0;
  for (int i = 1; i <= nsamp; ++i) {
    double t = i / (double)nsamp;
    double value =
      (tok_eval_psi_rz(geo, ray->xpt[0] + t * dr, ray->xpt[1] + t * dz) - geo->psisep) / delta;
    if (!gkyl_is_dfinite(value)) {
      return false;
    }
    if (prev < q && value >= q) {
      if (crossings == 0) {
        lo = (i - 1) / (double)nsamp;
        hi = t;
      }
      ++crossings;
    }
    if (prev >= q && value < q) {
      ++downward;
    }
    if (!crossings) {
      min_before = fmin(min_before, value);
    }
    prev = value;
  }
  // Keep the crossing connected to the null when a small representation ripple
  // crosses the requested flux twice more. Reject a fold outside the flux band.
  if (!crossings || (crossings == 1 && downward) ||
      (crossings > 1 && min_before < -fmax(1e-13, 0.05 * q))) {
    return false;
  }
  for (int i = 0; i < 70; ++i) {
    double t = 0.5 * (lo + hi);
    if (t == lo || t == hi) {
      break;
    }
    double value =
      (tok_eval_psi_rz(geo, ray->xpt[0] + t * dr, ray->xpt[1] + t * dz) - geo->psisep) / delta;
    if (!gkyl_is_dfinite(value)) {
      return false;
    }
    if (value < q) {
      lo = t;
    } else {
      hi = t;
    }
  }
  double t = 0.5 * (lo + hi);
  end[0] = ray->xpt[0] + t * dr;
  end[1] = ray->xpt[1] + t * dz;
  double residual = tok_eval_psi_rz(geo, end[0], end[1]) - psi;
  return gkyl_is_dfinite(residual) && fabs(residual) <= 1e-9 * fmax(1., fabs(psi));
}

bool
tok_build_core_block_trace(
  const struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp,
  const struct tok_core_ray *lower, const struct tok_core_ray *upper, double psi, double zlo,
  double zup, int n, double *r, double *z
)
{
  bool right = inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_R;
  bool full = inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE;
  if (psi == geo->psisep) {
    // The lower saddle closes the separatrix. Both branches meet at the regular upper turn.
    return full && !inp->half_domain &&
           tok_build_lsn_upper_trace(geo, psi, zup, n, lower->xpt, lower->xpt, r, z);
  }
  if (!full && !right && inp->ftype != GKYL_GEOMETRY_TOKAMAK_CORE_L) {
    return false;
  }
  double low[2], other[2];
  if (!tok_core_ray_endpoint(geo, lower, psi, low)) {
    return false;
  }
  if (full) {
    return tok_ext_build_closed_core_trace(geo, psi, zlo, zup, n, low[0], low[1], r, z);
  }
  if (inp->half_domain) {
    other[1] = geo->zmaxis;
    if (!tok_nearest_contour_crossing(
          geo, psi, false, other[1], right ? geo->rright : geo->rleft, &other[0]
        )) {
      return false;
    }
  } else if (!upper || !tok_core_ray_endpoint(geo, upper, psi, other)) {
    return false;
  }
  return tok_core_trace_between_xptcuts(
    geo, psi, zlo, zup, n, right ? low : other, right ? other : low, r, z
  );
}

/**
 * Estimate flux evaluation roundoff from the target level and the active cell's modal variation.
 *
 * @param geo Equilibrium supplying the active cell's modal flux bounds, when available.
 * @param psi Requested poloidal flux.
 * @param r Major radius [m].
 * @param z Height [m].
 * @return Absolute residual tolerance in the units of the equilibrium.
 */
static double
tok_contour_flux_tol(const struct gkyl_tok_geo *geo, double psi, double r, double z)
{
  double tol = 4 * DBL_EPSILON * fabs(psi);
  const struct gkyl_array *bounds = geo->use_cubics ? geo->psi_cell_bounds_cubic :
                                                      geo->psi_cell_bounds;
  if (bounds) {
    const struct gkyl_rect_grid *grid = geo->use_cubics ? &geo->rzgrid_cubic : &geo->rzgrid;
    const struct gkyl_range *range = geo->use_cubics ? &geo->rzlocal_cubic : &geo->rzlocal;
    int idx[] = {
      GKYL_MAX2(range->lower[0], get_idx(0, r, grid, range)),
      GKYL_MAX2(range->lower[1], get_idx(1, z, grid, range))
    };
    const double *cell = gkyl_array_cfetch(bounds, gkyl_range_idx(range, idx));
    const struct gkyl_basis *basis = geo->use_cubics ? &geo->rzbasis_cubic : &geo->rzbasis;
    // The enclosure bounds the sum of the varying modes. Their evaluation error can
    // accumulate across the terms even when the requested flux is zero.
    double spread = 0.5 * cell[1] - 0.5 * cell[0];
    tol = fmax(tol, basis->num_basis * DBL_EPSILON * spread);
  }
  return tol;
}

/**
 * Intersect the local chord normal with the requested flux surface.
 *
 * @param geo Equilibrium supplying the active flux.
 * @param psi Requested flux.
 * @param r0 Radius of the starting point on the chord [m].
 * @param z0 Height of the starting point on the chord [m].
 * @param dr Radial chord component [m].
 * @param dz Vertical chord component [m].
 * @param r Output radius [m].
 * @param z Output height [m].
 * @return True if the local normal intersects the contour within half a chord.
 */
bool
tok_chord_normal_solve(
  const struct gkyl_tok_geo *geo, double psi, double r0, double z0, double dr, double dz, double *r,
  double *z
)
{
  const struct gkyl_rect_grid *grid = geo->use_cubics ? &geo->rzgrid_cubic : &geo->rzgrid;
  double residual = tok_eval_psi_rz(geo, r0, z0) - psi;
  double tol = tok_contour_flux_tol(geo, psi, r0, z0);
  if (!gkyl_is_dfinite(residual)) {
    return false;
  }
  if (fabs(residual) <= tol) {
    *r = r0;
    *z = z0;
    return true;
  }

  // Search both sides at each distance so a nearby branch wins over a distant one.
  double prev[2] = {residual, residual}, prev_step = 0;
  for (double step = 0.5 / 1024; step <= 0.5; step *= 2) {
    for (int side = 0; side < 2; ++side) {
      double sign = side ? -1. : 1.;
      double rr = r0 - sign * step * dz, zz = z0 + sign * step * dr;
      if (rr < grid->lower[0] || rr > grid->upper[0] || zz < grid->lower[1] ||
          zz > grid->upper[1]) {
        continue;
      }
      double value = tok_eval_psi_rz(geo, rr, zz) - psi;
      if (!gkyl_is_dfinite(value)) {
        return false;
      }
      if (fabs(value) <= tol) {
        *r = rr;
        *z = zz;
        return true;
      }
      if ((value < 0) != (prev[side] < 0)) {
        double a = sign * prev_step, b = sign * step, fa = prev[side], fb = value;
        // Use the flux change across the original bracket to convert coordinate roundoff
        // to flux units if the two sides become spatially indistinguishable.
        double chord = hypot(dr, dz);
        double slope = fabs(fb - fa) / (fabs(b - a) * chord);
        // Illinois regula falsi keeps the root bracketed at equilibrium-cell edges.
        int last = 0;
        for (int i = 0; i < 64; ++i) {
          double t = (a * fb - b * fa) / (fb - fa);
          if (!(t > fmin(a, b) && t < fmax(a, b))) {
            t = 0.5 * (a + b);
          }
          *r = r0 - t * dz;
          *z = z0 + t * dr;
          double f = tok_eval_psi_rz(geo, *r, *z) - psi;
          if (!gkyl_is_dfinite(f)) {
            return false;
          }
          if (fabs(f) <= tol) {
            return true;
          }
          double spatial_tol = 4 * DBL_EPSILON * fmax(1., fmax(fabs(*r), fabs(*z)));
          if (t == a || t == b || fabs(b - a) * chord <= spatial_tol) {
            return fabs(f) <= tol + slope * spatial_tol;
          }
          if ((f < 0) == (fa < 0)) {
            a = t;
            fa = f;
            if (last == -1) {
              fb *= 0.5;
            }
            last = -1;
          } else {
            b = t;
            fb = f;
            if (last == 1) {
              fa *= 0.5;
            }
            last = 1;
          }
        }
        return false;
      }
      prev[side] = value;
    }
    prev_step = step;
  }
  return false;
}

/**
 * Append an endpoint and accumulate its distance along the contour.
 *
 * @param row Trace owning the reusable point buffer.
 * @param r Endpoint radius [m].
 * @param z Endpoint height [m].
 * @param length Arc measured from the preceding endpoint [m].
 */
void
tok_append_arc(struct tok_flux_trace *row, double r, double z, double length)
{
  double arc = length;
  if (row->count) {
    arc += row->points[row->count - 1].arc;
    if (arc == row->points[row->count - 1].arc) {
      return;
    }
  }
  if (row->count == row->capacity) {
    row->capacity = row->capacity ? 2 * row->capacity : TOK_SEP_TRACE_N;
    row->points = gkyl_realloc(row->points, row->capacity * sizeof *row->points);
  }
  row->points[row->count++] = (struct tok_arc_point){.r = r, .z = z, .arc = arc};
}

/**
 * Locate a flux-contour crossing on an interior equilibrium-cell face crossed by the chord.
 *
 * @param geo Equilibrium supplying the active flux and its R-Z grid.
 * @param psi Requested flux.
 * @param start Starting (R,Z) coordinates [m].
 * @param end Ending (R,Z) coordinates [m].
 * @param chord Distance between the endpoints [m].
 * @param split Output (R,Z) coordinates of the crossing [m].
 * @return True if a crossing along the face lies inside the chord's bounding box.
 */
static bool
tok_contour_face_crossing(
  const struct gkyl_tok_geo *geo, double psi, const double start[2], const double end[2],
  double chord, double split[2]
)
{
  const struct gkyl_rect_grid *grid = geo->use_cubics ? &geo->rzgrid_cubic : &geo->rzgrid;
  for (int dir = 0; dir < 2; ++dir) {
    double lo = fmin(start[dir], end[dir]), hi = fmax(start[dir], end[dir]);
    if (lo == hi) {
      continue;
    }
    // Compare in physical coordinates as an endpoint may already lie on the face.
    int k = GKYL_MAX2(1, (int)floor((lo - grid->lower[dir]) / grid->dx[dir]));
    while (k < grid->cells[dir] && grid->lower[dir] + k * grid->dx[dir] <= lo) {
      ++k;
    }
    double face = grid->lower[dir] + k * grid->dx[dir];
    if (k >= grid->cells[dir] || face >= hi) {
      continue;
    }

    int along = 1 - dir;
    double t = (face - start[dir]) / (end[dir] - start[dir]);
    double guess = start[along] + t * (end[along] - start[along]);
    // Hold the face coordinate fixed and search along it within half a chord.
    bool found = dir == 0 ?
                   tok_chord_normal_solve(geo, psi, face, guess, chord, 0, &split[0], &split[1]) :
                   tok_chord_normal_solve(geo, psi, guess, face, 0, chord, &split[0], &split[1]);
    if (found && split[along] >= fmin(start[along], end[along]) &&
        split[along] <= fmax(start[along], end[along])) {
      return true;
    }
  }
  return false;
}

/**
 * Evaluate the COCOS 3 poloidal tangent (-psi_Z, psi_R) in the active reconstruction.
 *
 * @param geo Equilibrium and flux basis.
 * @param r Major radius [m].
 * @param z Height [m].
 * @param field Output R and Z components of R times the poloidal field.
 */
static void
tok_poloidal_tangent(const struct gkyl_tok_geo *geo, double r, double z, double field[2])
{
  const struct gkyl_rect_grid *grid = geo->use_cubics ? &geo->rzgrid_cubic : &geo->rzgrid;
  const struct gkyl_range *range = geo->use_cubics ? &geo->rzlocal_cubic : &geo->rzlocal;
  const struct gkyl_basis *basis = geo->use_cubics ? &geo->rzbasis_cubic : &geo->rzbasis;
  int idx[] = {get_idx(0, r, grid, range), get_idx(1, z, grid, range)};
  double xc[2];
  gkyl_rect_grid_cell_center(grid, idx, xc);
  double eta[] = {2 * (r - xc[0]) / grid->dx[0], 2 * (z - xc[1]) / grid->dx[1]};
  const double *coeffs =
    gkyl_array_cfetch(geo->use_cubics ? geo->psiRZ_cubic : geo->psiRZ, gkyl_range_idx(range, idx));
  field[0] = -2 * basis->eval_grad_expand(1, eta, coeffs) / grid->dx[1];
  field[1] = 2 * basis->eval_grad_expand(0, eta, coeffs) / grid->dx[0];
}

/**
 * Project a contour point along the local chord normal, allowing evaluation roundoff.
 *
 * @param geo Equilibrium supplying the flux and gradient.
 * @param psi Requested flux.
 * @param r0 Radius of the point on the chord [m].
 * @param z0 Height of the point on the chord [m].
 * @param dr Radial chord component [m].
 * @param dz Vertical chord component [m].
 * @param r Output radius [m].
 * @param z Output height [m].
 * @return True if the flux at the projected point agrees within floating-point resolution.
 */
static bool
tok_contour_project(
  const struct gkyl_tok_geo *geo, double psi, double r0, double z0, double dr, double dz, double *r,
  double *z
)
{
  *r = r0;
  *z = z0;
  if (tok_chord_normal_solve(geo, psi, r0, z0, dr, dz, r, z)) {
    return true;
  }

  // Even adjacent floating-point coordinates can straddle the requested flux on a steep branch.
  const struct gkyl_rect_grid *grid = geo->use_cubics ? &geo->rzgrid_cubic : &geo->rzgrid;
  if (!(*r >= grid->lower[0] && *r <= grid->upper[0] && *z >= grid->lower[1] && *z <= grid->upper[1]
      )) {
    return false;
  }
  double field[2];
  tok_poloidal_tangent(geo, *r, *z, field);
  // Cancellation in the modal sum can cost more than a few ulps near a saddle.
  const struct gkyl_basis *basis = geo->use_cubics ? &geo->rzbasis_cubic : &geo->rzbasis;
  double tol =
    fmax(tok_contour_flux_tol(geo, psi, *r, *z), DBL_EPSILON * basis->num_basis * fabs(psi));
  tol += 4 * DBL_EPSILON * (fabs(*r * field[1]) + fabs(*z * field[0]));
  return gkyl_is_dfinite(tol) && fabs(tok_eval_psi_rz(geo, *r, *z) - psi) <= tol;
}

// Two-point Gauss estimate for one chord projected onto a flux surface.
struct tok_phi_piece {
  double mid[2]; // Projected midpoint (R,Z) used to bisect the piece [m].
  double resolution; // Local contour position uncertainty [m].
  double angle; // Toroidal angle gained along the piece in the poloidal field direction [rad].
};

/**
 * Project the midpoint and the two Gauss nodes, and estimate the field-line angle on one piece.
 *
 * @param geo Equilibrium supplying the active flux and gradient.
 * @param psi Poloidal flux of the contour.
 * @param fpol Signed toroidal field function R B_phi on this surface.
 * @param a Starting (R,Z) coordinates [m].
 * @param b Ending (R,Z) coordinates [m].
 * @param piece Projected midpoint and two-point angle estimate.
 * @return True when all quadrature points can be evaluated on the contour.
 */
static bool
tok_phi_piece_eval(
  const struct gkyl_tok_geo *geo, double psi, double fpol, const double a[2], const double b[2],
  struct tok_phi_piece *piece
)
{
  double dr = b[0] - a[0], dz = b[1] - a[1], chord = hypot(dr, dz);
  if (!tok_contour_project(
        geo, psi, a[0] + 0.5 * dr, a[1] + 0.5 * dz, dr, dz, &piece->mid[0], &piece->mid[1]
      )) {
    return false;
  }
  double tangent[2];
  tok_poloidal_tangent(geo, piece->mid[0], piece->mid[1], tangent);
  double grad_mid = hypot(tangent[0], tangent[1]);
  piece->resolution = 4 * DBL_EPSILON * fmax(1., fmax(fabs(piece->mid[0]), fabs(piece->mid[1])));
  if (grad_mid > 0) {
    piece->resolution = fmax(
      piece->resolution, tok_contour_flux_tol(geo, psi, piece->mid[0], piece->mid[1]) / grad_mid
    );
  }
  double halves = hypot(piece->mid[0] - a[0], piece->mid[1] - a[1]) +
                  hypot(b[0] - piece->mid[0], b[1] - piece->mid[1]);
  double arc = halves + (halves - chord) / 3;
  double sum = 0;
  for (int k = 0; k < 2; ++k) {
    double t = 0.5 * (1 + gkyl_gauss_ordinates[2][k]), r, z, field[2];
    if (!tok_contour_project(geo, psi, a[0] + t * dr, a[1] + t * dz, dr, dz, &r, &z)) {
      return false;
    }
    tok_poloidal_tangent(geo, r, z, field);
    double grad = hypot(field[0], field[1]);
    if (!(r > 0 && grad > 0)) {
      return false;
    }
    sum += fpol / (r * grad);
  }
  piece->angle = 0.5 * arc * sum;
  return gkyl_is_dfinite(piece->angle);
}

/**
 * Refine the Gauss estimate until the two halves resolve the local toroidal angle.
 *
 * @param geo Equilibrium supplying the active flux and gradient.
 * @param psi Poloidal flux of the contour.
 * @param fpol Signed toroidal field function on the row.
 * @param a Starting (R,Z) coordinates [m].
 * @param b Ending (R,Z) coordinates [m].
 * @param whole Gauss estimate and midpoint on the parent piece.
 * @param depth Number of preceding bisections.
 * @param angle Output toroidal angle increment [rad].
 * @return True if the two subarcs can be integrated.
 */
static bool
tok_phi_integral_rec(
  const struct gkyl_tok_geo *geo, double psi, double fpol, const double a[2], const double b[2],
  const struct tok_phi_piece *whole, int depth, double *angle
)
{
  struct tok_phi_piece left, right;
  if (!tok_phi_piece_eval(geo, psi, fpol, a, whole->mid, &left) ||
      !tok_phi_piece_eval(geo, psi, fpol, whole->mid, b, &right)) {
    return false;
  }
  double halves = left.angle + right.angle, change = halves - whole->angle;
  if (fabs(change) <= sqrt(DBL_EPSILON) * fabs(halves) ||
      hypot(b[0] - a[0], b[1] - a[1]) <= whole->resolution || depth >= DBL_MANT_DIG ||
      (whole->mid[0] == a[0] && whole->mid[1] == a[1]) ||
      (whole->mid[0] == b[0] && whole->mid[1] == b[1])) {
    *angle = halves + change / 15;
    return gkyl_is_dfinite(*angle);
  }
  double x, y;
  if (!tok_phi_integral_rec(geo, psi, fpol, a, whole->mid, &left, depth + 1, &x) ||
      !tok_phi_integral_rec(geo, psi, fpol, whole->mid, b, &right, depth + 1, &y)) {
    return false;
  }
  *angle = x + y;
  return gkyl_is_dfinite(*angle);
}

bool
tok_phi_integral(
  const struct gkyl_tok_geo *geo, double psi, double fpol, const double a[2], const double b[2],
  double *angle
)
{
  if ((a[0] == b[0] && a[1] == b[1]) || fpol == 0) {
    *angle = 0;
    return true;
  }
  // A DG gradient can jump at a cell face. Keep each Gauss rule on its own side.
  double split[2];
  if (tok_contour_face_crossing(geo, psi, a, b, hypot(b[0] - a[0], b[1] - a[1]), split)) {
    double x, y;
    if (!tok_phi_integral(geo, psi, fpol, a, split, &x) ||
        !tok_phi_integral(geo, psi, fpol, split, b, &y)) {
      return false;
    }
    *angle = x + y;
    return gkyl_is_dfinite(*angle);
  }
  struct tok_phi_piece whole;
  return tok_phi_piece_eval(geo, psi, fpol, a, b, &whole) &&
         tok_phi_integral_rec(geo, psi, fpol, a, b, &whole, 0, angle);
}

/**
 * Bisect a contour piece and estimate its arc from the change in chord length.
 *
 * @param geo Equilibrium supplying the active flux.
 * @param psi Requested flux.
 * @param r0 Starting radius [m].
 * @param z0 Starting height [m].
 * @param r1 End radius [m].
 * @param z1 End height [m].
 * @param depth Number of subdivisions from the reference chord.
 * @param row Receives the refined stations in traversal order.
 * @return True if the midpoint projections succeeded.
 */
bool
tok_contour_leaves(
  const struct gkyl_tok_geo *geo, double psi, double r0, double z0, double r1, double z1, int depth,
  struct tok_flux_trace *row
)
{
  double dr = r1 - r0, dz = z1 - z0, chord = hypot(dr, dz);
  // Curvature can jump across a cell face. Measure the pieces on either side separately.
  double split[2];
  if (depth < DBL_MANT_DIG &&
      tok_contour_face_crossing(geo, psi, (double[]){r0, z0}, (double[]){r1, z1}, chord, split)) {
    return tok_contour_leaves(geo, psi, r0, z0, split[0], split[1], depth + 1, row) &&
           tok_contour_leaves(geo, psi, split[0], split[1], r1, z1, depth + 1, row);
  }
  double mr, mz;
  if (!tok_contour_project(geo, psi, r0 + 0.5 * dr, z0 + 0.5 * dz, dr, dz, &mr, &mz)) {
    return false;
  }
  double first = hypot(mr - r0, mz - z0), second = hypot(r1 - mr, z1 - mz), halves = first + second;
  double resolution = 4 * DBL_EPSILON * fmax(1., fmax(fabs(mr), fabs(mz)));
  if (chord <= resolution || depth >= DBL_MANT_DIG) {
    // The leading chord error falls by four on halving. Share its correction between the halves.
    double factor = halves > 0 ? 1 + (halves - chord) / (3 * halves) : 1;
    tok_append_arc(row, mr, mz, first * factor);
    tok_append_arc(row, r1, z1, second * factor);
    return true;
  }

  // A midpoint on the chord can hide an inflection. Check the two quarter points as well.
  // Limit the chord length to the grid spacing so these checks resolve cell-scale bends.
  const struct gkyl_rect_grid *grid = geo->use_cubics ? &geo->rzgrid_cubic : &geo->rzgrid;
  if (chord <= fmin(grid->dx[0], grid->dx[1]) && halves - chord <= sqrt(DBL_EPSILON) * halves) {
    double ar, az, br, bz;
    if (tok_contour_project(
          geo, psi, 0.5 * (r0 + mr), 0.5 * (z0 + mz), mr - r0, mz - z0, &ar, &az
        ) &&
        tok_contour_project(
          geo, psi, 0.5 * (mr + r1), 0.5 * (mz + z1), r1 - mr, z1 - mz, &br, &bz
        )) {
      double c1 = hypot(ar - r0, az - z0), c2 = hypot(mr - ar, mz - az);
      double c3 = hypot(br - mr, bz - mz), c4 = hypot(r1 - br, z1 - bz);
      double quarters = c1 + c2 + c3 + c4;
      if (quarters - halves <= sqrt(DBL_EPSILON) * quarters) {
        double factor = 1 + (quarters - halves) / (3 * quarters);
        tok_append_arc(row, ar, az, c1 * factor);
        tok_append_arc(row, mr, mz, c2 * factor);
        tok_append_arc(row, br, bz, c3 * factor);
        tok_append_arc(row, r1, z1, c4 * factor);
        return true;
      }
    }
  }
  return tok_contour_leaves(geo, psi, r0, z0, mr, mz, depth + 1, row) &&
         tok_contour_leaves(geo, psi, mr, mz, r1, z1, depth + 1, row);
}

/**
 * Refine the reference contour and accumulate arc length.
 *
 * @param geo Equilibrium supplying the flux representation.
 * @param psi Flux of the contour.
 * @param row Reference stations and reusable storage for the refined contour.
 * @return True if the contour has positive finite length.
 */
static bool
tok_try_measure_trace(const struct gkyl_tok_geo *geo, double psi, struct tok_flux_trace *row)
{
  row->count = 0;
  tok_append_arc(row, row->r[0], row->z[0], 0);
  row->s[0] = 0;
  for (int i = 1; i < row->n; ++i) {
    size_t start = row->count;
    if (!tok_contour_leaves(geo, psi, row->r[i - 1], row->z[i - 1], row->r[i], row->z[i], 0, row)) {
      // A local normal can miss the contour beside a saddle. Keep the original bracket there.
      row->count = start;
      tok_append_arc(
        row, row->r[i], row->z[i], hypot(row->r[i] - row->r[i - 1], row->z[i] - row->z[i - 1])
      );
    }
    row->s[i] = row->points[row->count - 1].arc;
  }
  return row->count >= 2 && gkyl_is_dfinite(row->s[row->n - 1]) && row->s[row->n - 1] > 0;
}

void
tok_measure_trace(const struct gkyl_tok_geo *geo, double psi, struct tok_flux_trace *row)
{
  if (!tok_try_measure_trace(geo, psi, row)) {
    gkyl_exit("Degenerate ordered flux contour.");
  }
}

/**
 * Identify the plate-to-plate lower-single-null SOL contour and its three segments.
 *
 * @param type Tokamak block type.
 * @return True when nodes use the LSN SOL arc from the outer strike to the inner strike.
 */
static bool
tok_is_lsn_sol(enum gkyl_tok_geo_type type)
{
  return type == GKYL_GEOMETRY_TOKAMAK_LSN_SOL || type == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO ||
         type == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID || type == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP;
}

/**
 * Extend the refined trace from its last point to the next known point on this branch.
 *
 * @param ctx Equilibrium and flux of the current row.
 * @param ref Radius selecting the inboard or outboard branch [m].
 * @param r End radius [m].
 * @param z End height [m].
 * @param row Refined trace, already seeded with the starting point.
 * @return True when the contour reaches the endpoint through each intervening grid height.
 */
static bool
tok_lsn_trace_span(
  const struct arc_length_ctx *ctx, double ref, double r, double z, struct tok_flux_trace *row
)
{
  const struct gkyl_tok_geo *geo = ctx->geo;
  const struct gkyl_rect_grid *grid = geo->use_cubics ? &geo->rzgrid_cubic : &geo->rzgrid;
  struct tok_arc_point prev = row->points[row->count - 1];
  // Visit grid heights in traversal order, leaving the two endpoints to their own solves.
  int step = z > prev.z ? 1 : -1;
  double cell = (prev.z - grid->lower[1]) / grid->dx[1];
  int face = step > 0 ? (int)floor(cell) + 1 : (int)ceil(cell) - 1;
  for (; face >= 0 && face <= grid->cells[1]; face += step) {
    double height = grid->lower[1] + face * grid->dx[1];
    if (step * (height - z) >= 0) {
      break;
    }
    if (step * (height - prev.z) <= 0) {
      continue;
    }
    double radius;
    if (!tok_nearest_contour_crossing(geo, ctx->psi, false, height, ref, &radius) ||
        !tok_contour_leaves(geo, ctx->psi, prev.r, prev.z, radius, height, 0, row)) {
      return false;
    }
    row->points[row->count - 1].phase_station = true;
    prev = row->points[row->count - 1];
  }
  if ((prev.r != r || prev.z != z) &&
      !tok_contour_leaves(geo, ctx->psi, prev.r, prev.z, r, z, 0, row)) {
    return false;
  }
  row->points[row->count - 1].phase_station = true;
  return true;
}

bool
tok_lsn_exact_row(const struct arc_length_ctx *ctx, struct tok_flux_trace *row)
{
  const struct gkyl_tok_geo *geo = ctx->geo;
  bool core = ctx->ftype == GKYL_GEOMETRY_TOKAMAK_CORE, sep = ctx->psi == geo->psisep;
  if (core && !sep) {
    return false;
  }
  if (!core && !(ctx->zmax > ctx->zmin_left && ctx->zmax > ctx->zmin_right)) {
    return false;
  }
  const double *rx, *zx;
  if (sep && (tok_geo_xpts(geo, &rx, &zx) < 1 || zx[0] >= geo->zmaxis || zx[0] >= ctx->zmax ||
              (!core && zx[0] < fmax(ctx->zmin_left, ctx->zmin_right)))) {
    return false;
  }

  // The closed core uses the segment between the SOL row's two visits to the lower saddle.
  // Both traverse the outboard branch first, cross the upper turn, and return on the inboard branch.
  row->n = sep && !core ? 6 : 4;
  int top = row->n / 2 - 1, last = row->n - 1;
  row->z[0] = ctx->zmin_right;
  row->z[top] = row->z[top + 1] = ctx->zmax;
  row->z[last] = ctx->zmin_left;
  int saddle = core ? 0 : 1;
  for (int i = 0; i < row->n; ++i) {
    if (sep && (i == saddle || i == last - saddle)) {
      row->r[i] = rx[0];
      row->z[i] = zx[0];
      continue;
    }
    if (!tok_nearest_contour_crossing(
          geo, ctx->psi, false, row->z[i], i <= top ? ctx->rright : ctx->rleft, &row->r[i]
        )) {
      return false;
    }
  }

  // A cropped upper bracket can still have two distant roots. Check that they meet at a turn.
  if (!tok_branches_meet_at_turn(geo, ctx->psi, row->r[top + 1], row->r[top], ctx->zmax)) {
    return false;
  }

  row->count = 0;
  row->s[0] = 0;
  tok_append_arc(row, row->r[0], row->z[0], 0);
  row->points[0].phase_station = true;
  for (int i = 1; i < row->n; ++i) {
    if (!tok_lsn_trace_span(ctx, i <= top ? ctx->rright : ctx->rleft, row->r[i], row->z[i], row)) {
      return false;
    }
    row->s[i] = row->points[row->count - 1].arc;
  }
  if (!core) {
    row->theta_lo = -M_PI;
    row->theta_up = M_PI;
  }
  row->fixed_first = geo->theta_orientation > 0;
  return row->s[top] > 0 && row->s[last] > row->s[top];
}

enum tok_ray_region { TOK_RAY_CORE, TOK_RAY_SOL, TOK_RAY_PF_LO, TOK_RAY_PF_UP };

// Prepared once per geometry pass; the row storage is reused for each radial stencil point.
struct tok_ray_map {
  // Every block on a full DN SOL branch uses the same lower and upper rays.
  struct tok_core_ray first, upper;
  struct tok_flux_trace row;
  enum tok_ray_region region;
  bool use_row;
  double
    plate_arc_fraction; // Arc fraction from the first plate to the first X-point on the separatrix.
  double block_theta[2]; // Bounds of this block for sampling its separatrix segment [rad].
  double core_arc_fraction; // First branch's share of the split-core separatrix chain.
  double upper_theta, phase_period; // Upper turn and signed toroidal winding of a closed core row.
};

/**
 * Measure the distance from the null to the selected far-surface crossing at a trial height.
 *
 * @param geo Active equilibrium.
 * @param ref SOL branch reference radius, or the X-point radius to search both PF legs [m].
 * @param z Trial height [m].
 * @param ray X-point and far flux, updated if the trial improves the far endpoint.
 * @param best Smallest distance found so far [m].
 * @return Distance to the X-point [m], or DBL_MAX if there is no crossing.
 */
static double
tok_leg_ray_distance(
  const struct gkyl_tok_geo *geo, double ref, double z, struct tok_core_ray *ray, double *best
)
{
  double r;
  if (!tok_nearest_contour_crossing(geo, ray->psi_far, false, z, ref, &r)) {
    return DBL_MAX;
  }
  double distance = hypot(r - ray->xpt[0], z - ray->xpt[1]);
  if (distance < *best) {
    *best = distance;
    ray->far[0] = r;
    ray->far[1] = z;
  }
  return distance;
}

/**
 * Select the outboard branch for a full or split double-null SOL block.
 *
 * @param type Tokamak block type.
 * @return True for the full outboard SOL or any of its three segments.
 */
static bool
tok_dn_sol_outboard(enum gkyl_tok_geo_type type)
{
  return type == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT || type == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO ||
         type == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID ||
         type == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP;
}

/**
 * Choose the point closest to the selected X-point on the far SOL or private-flux surface.
 *
 * @param geo Equilibrium supplying the contour crossings and magnetic-axis height.
 * @param inp Block with either fixed divertor heights or prescribed plates.
 * @param region SOL branch or private-flux pair to search.
 * @param ref Radius used to select the crossing at each height [m].
 * @param ray Selected X-point and far flux, receives the straight ray endpoint.
 * @return True if the far surface was found on the branch.
 */
static bool
tok_init_leg_ray(
  struct gkyl_tok_geo *geo, const struct gkyl_tok_geo_grid_inp *inp, enum tok_ray_region region,
  double ref, struct tok_core_ray *ray
)
{
  double zlo = inp->zmin, zhi = geo->zmaxis;
  if (region == TOK_RAY_PF_UP) {
    zlo = ray->xpt[1];
    zhi = geo->rzgrid.upper[1];
  } else if (region == TOK_RAY_PF_LO) {
    // Both blocks search the same two legs, regardless of which plate anchors their row.
    zlo = fmax(geo->rzgrid.lower[1], fmin(inp->zmin_left, inp->zmin_right));
    zhi = ray->xpt[1];
  } else if (!inp->half_domain) {
    // Full-domain neighbors search the same EFIT half-plane, independent of their plates.
    bool upper = ray->xpt[1] > geo->zmaxis;
    zlo = upper ? geo->zmaxis : geo->rzgrid.lower[1];
    zhi = upper ? geo->rzgrid.upper[1] : geo->zmaxis;
  } else if (geo->plate_spec) {
    struct plate_ctx pctx = {.geo = geo, .psi_curr = ray->psi_far};
    double rz[2];
    if (!tok_try_plate_point(&pctx, true, true, rz) ||
        !tok_plate_on_expected_leg(geo, rz, !tok_dn_sol_outboard(inp->ftype)) ||
        fabs(tok_eval_psi_rz(geo, rz[0], rz[1]) - ray->psi_far) >
          1e-9 * fmax(1., fabs(ray->psi_far))) {
      return false;
    }
    zlo = rz[1];
  }
  if (!(zlo < zhi)) {
    return false;
  }
  // Both incident blocks must minimize distance on the same far surface.
  int intervals = 4 * geo->rzgrid.cells[1];
  double dz = (zhi - zlo) / intervals, best = DBL_MAX;
  for (int i = 0; i <= intervals; ++i) {
    tok_leg_ray_distance(geo, ref, zlo + i * dz, ray, &best);
  }
  if (best == DBL_MAX) {
    return false;
  }
  // Refine between the neighboring sampled heights on this same branch.
  double lo = fmax(zlo, ray->far[1] - dz), hi = fmin(zhi, ray->far[1] + dz);
  for (int i = 0; i < 64; ++i) {
    double step = 0.6180339887498948482 * (hi - lo), a = hi - step, b = lo + step;
    if (a <= lo || b >= hi || a >= b) {
      break;
    }
    double da = tok_leg_ray_distance(geo, ref, a, ray, &best);
    double db = tok_leg_ray_distance(geo, ref, b, ray, &best);
    if (da <= db) {
      hi = b;
    } else {
      lo = a;
    }
  }
  return fabs(tok_eval_psi_rz(geo, ray->far[0], ray->far[1]) - ray->psi_far) <=
         1e-9 * fmax(1., fabs(ray->psi_far));
}

/**
 * Prepare the straight rays on the physical radial boundary farthest from the separatrix.
 *
 * @param inp Block type, computational bounds and turning-point brackets.
 * @param geo Tokamak equilibrium with the block's radial search bounds.
 * @param position_map Computational-to-physical flux map.
 * @return Owned ray mapping, or NULL for blocks using the default construction.
 */
static struct tok_ray_map *
tok_init_ray_map(
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo,
  struct gkyl_position_map *position_map
)
{
  bool split_core = inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_R ||
                    inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_L;
  bool closed_core = inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE && !inp->half_domain;
  bool core = split_core || closed_core;
  bool sol = tok_dn_sol_segment(inp) >= 0;
  bool upper_pf = inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_UP_R ||
                  inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_UP_L;
  bool pf = tok_pf_segment(inp->ftype) >= 0;
  if (!(inp->straight_xpt_ray && (core || sol || pf)) &&
      !(inp->straight_core_xpt_ray && split_core)) {
    return NULL;
  }
  const double *rx, *zx;
  int nx = tok_geo_xpts(geo, &rx, &zx);
  if (closed_core && (nx != 1 || !(zx[0] < geo->zmaxis))) {
    return NULL;
  }
  double lo, hi;
  position_map->maps[0](0., inp->cgrid.lower, &lo, position_map->ctxs[0]);
  position_map->maps[0](0., inp->cgrid.upper, &hi, position_map->ctxs[0]);
  double far = fabs(lo - geo->psisep) > fabs(hi - geo->psisep) ? lo : hi;
  double span = geo->psisep - geo->efit->simag;
  double frac = (far - geo->efit->simag) / span;
  bool valid_flux = sol ? frac > 1 : frac < 1 && (!core || frac > 0);
  if (!gkyl_is_dfinite(lo) || !gkyl_is_dfinite(hi) || !gkyl_is_dfinite(frac) || !valid_flux ||
      nx < (upper_pf || ((split_core || sol) && !inp->half_domain) ? 2 : 1)) {
    gkyl_exit("Cannot identify the far flux or required X-points for straight ray mapping.");
  }
  struct tok_ray_map *map = gkyl_calloc(1, sizeof *map);
  map->region = core ? TOK_RAY_CORE : TOK_RAY_SOL;
  if (!core) {
    int lower = nx > 1 && zx[1] < zx[0] ? 1 : 0;
    int xpt = upper_pf ? 1 - lower : lower;
    map->first = (struct tok_core_ray){.xpt = {rx[xpt], zx[xpt]}, .psi_far = far};
    if (pf) {
      map->region = upper_pf ? TOK_RAY_PF_UP : TOK_RAY_PF_LO;
      if (upper_pf ? zx[xpt] <= geo->zmaxis : zx[xpt] >= geo->zmaxis) {
        gkyl_exit("The private-flux X-point must lie on the block's side of the magnetic axis.");
      }
    }
    if (sol && !inp->half_domain) {
      if (!(zx[lower] < geo->zmaxis && zx[1 - lower] > geo->zmaxis)) {
        gkyl_exit("Full-domain double-null SOL rays require an X-point on each side of the axis.");
      }
      map->upper = (struct tok_core_ray){.xpt = {rx[1 - lower], zx[1 - lower]}, .psi_far = far};
    }
    double ref = pf ? rx[xpt] : (tok_dn_sol_outboard(inp->ftype) ? inp->rright : inp->rleft);
    if (!tok_init_leg_ray(geo, inp, map->region, ref, &map->first) ||
        (sol && !inp->half_domain && !tok_init_leg_ray(geo, inp, map->region, ref, &map->upper))) {
      gkyl_exit("Cannot locate the straight divertor ray on the far radial boundary.");
    }
  } else {
    double zlo = nx > 1 ? fmin(zx[0], zx[1]) : zx[0],
           zup = inp->zmax ? inp->zmax : (nx > 1 ? fmax(zx[0], zx[1]) : geo->rzgrid.upper[1]);
    tok_core_turning_points(geo, far, &zlo, &zup);
    if (!tok_init_core_ray(geo, false, far, zlo, zup, &map->first) ||
        (split_core && !inp->half_domain &&
         !tok_init_core_ray(geo, true, far, zlo, zup, &map->upper))) {
      gkyl_exit("Cannot locate the straight core ray on the far radial boundary.");
    }
  }
  map->row.fixed_first = true;
  if (sol) {
    map->plate_arc_fraction = tok_split_sol_extent(inp, geo, &map->row, map->block_theta);
  } else if (pf) {
    if (!(tok_pf_extent(inp, geo, &map->row, map->block_theta) > 0)) {
      gkyl_exit("Cannot measure the private-flux separatrix chain.");
    }
  } else {
    if (split_core) {
      map->core_arc_fraction = tok_split_core_extent(inp, geo, &map->row);
    } else {
      tok_geo_set_extent(inp, geo, &map->row.theta_lo, &map->row.theta_up);
    }
    map->block_theta[0] = map->row.theta_lo;
    map->block_theta[1] = map->row.theta_up;
  }
  map->row.n = TOK_SEP_TRACE_N;
  map->use_row = false;
  return map;
}

/**
 * Map a radial coordinate to flux, preserving the physical endpoints of a straight ray
 * when a grid-edge coordinate is reconstructed to roundoff.
 *
 * @param ctx Geometry pass and its optional straight ray.
 * @param position_map Computational-to-physical flux map.
 * @param x Computational radial coordinate.
 * @return Physical flux of the node or radial stencil point.
 */
static double
tok_node_flux(
  const struct arc_length_ctx *ctx, const struct gkyl_position_map *position_map, double x
)
{
  double psi;
  position_map->maps[0](0., &x, &psi, position_map->ctxs[0]);
  if (tok_is_lsn_sol(ctx->ftype) &&
      fabs(psi - ctx->geo->psisep) <= 8 * DBL_EPSILON * fabs(ctx->geo->psisep)) {
    return ctx->geo->psisep;
  }
  if (ctx->ray_map) {
    double far = ctx->ray_map->first.psi_far, sep = ctx->geo->psisep;
    double tol = 8 * DBL_EPSILON * fmax(fabs(far), fabs(sep));
    if (fabs(psi - sep) <= tol) {
      return sep;
    }
    if (fabs(psi - far) <= tol) {
      return far;
    }
  }
  return psi;
}

/**
 * Trace one flux segment from its fixed end to the interface.
 *
 * @param geo Equilibrium supplying the active separatrix flux.
 * @param psi Physical flux to trace.
 * @param rfixed Major radius at the fixed end [m].
 * @param zfixed Height at the fixed end [m].
 * @param rx Major radius at the interface [m].
 * @param zx Height at the interface [m].
 * @param midplane True when the fixed end is a midplane crossing.
 * @param n Number of samples, including both endpoints, at most TOK_SEP_TRACE_N.
 * @param r Output major radii [m].
 * @param z Output heights [m].
 * @param sweep_r Output flag selecting the R sweep over the Z sweep.
 * @return True if a continuous segment could be traced.
 */
static bool
tok_trace_segment(
  const struct gkyl_tok_geo *geo, double psi, double rfixed, double zfixed, double rx, double zx,
  bool midplane, int n, double *r, double *z, bool *sweep_r
)
{
  double rz[TOK_SEP_TRACE_N], zz[TOK_SEP_TRACE_N], score_r, score_z;
  // Prefer a resolved reference trace, including the clustered sweep at a midplane extremum.
  // If all three fail, check whether finer steps connect the same reference stations.
  for (int refine = 0; refine <= 1; ++refine) {
    bool ok_r = tok_build_contour_candidate(
      geo, psi, true, rfixed, zfixed, rx, zx, n, r, z, false, refine, &score_r
    );
    bool ok_z = tok_build_contour_candidate(
      geo, psi, false, rfixed, zfixed, rx, zx, n, rz, zz, false, refine, &score_z
    );
    if (!ok_r && !ok_z && midplane) {
      ok_r = tok_build_contour_candidate(
        geo, psi, true, rfixed, zfixed, rx, zx, n, r, z, true, refine, &score_r
      );
    }
    if (ok_r || ok_z) {
      *sweep_r = ok_r && (!ok_z || score_r <= score_z);
      if (!*sweep_r) {
        memcpy(r, rz, n * sizeof(double));
        memcpy(z, zz, n * sizeof(double));
      }
      return true;
    }
  }
  return false;
}

/**
 * Find the refined chord containing a cumulative poloidal arc.
 *
 * @param row Measured row with at least two points.
 * @param arc Distance from the first trace point [m].
 * @return Index of the starting point of the chord.
 */
static size_t
tok_arc_bracket(const struct tok_flux_trace *row, double arc)
{
  size_t lo = 0, hi = row->count - 1;
  while (hi - lo > 1) {
    size_t mid = lo + (hi - lo) / 2;
    if (row->points[mid].arc < arc) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

/**
 * Project the chord interpolant at a requested arc distance back onto the flux surface.
 *
 * @param geo Equilibrium supplying the flux and its contour.
 * @param psi Row flux.
 * @param a First of two consecutive points bracketing the requested arc.
 * @param target Cumulative poloidal arc from the start of the measured row [m].
 * @param r Output major radius, or the chord interpolant if projection fails [m].
 * @param z Output height, or the chord interpolant if projection fails [m].
 * @return True if the chord-normal projection succeeded.
 */
static bool
tok_arc_point_at(
  const struct gkyl_tok_geo *geo, double psi, const struct tok_arc_point *a, double target,
  double *r, double *z
)
{
  const struct tok_arc_point *b = a + 1;
  double w = (target - a->arc) / (b->arc - a->arc), dr = b->r - a->r, dz = b->z - a->z;
  double rlin = a->r + w * dr, zlin = a->z + w * dz;
  if (tok_chord_normal_solve(geo, psi, rlin, zlin, dr, dz, r, z)) {
    return true;
  }
  *r = rlin;
  *z = zlin;
  return false;
}

/**
 * Trace from a plate towards its ray crossing and store the leg at that end of the chain.
 *
 * @param geo Equilibrium used to trace the surface.
 * @param psi Flux of the requested row.
 * @param plate Strike coordinates (R,Z) [m].
 * @param crossing Ray intersection or separatrix X-point (R,Z) [m].
 * @param intervals Number of intervals from the plate to the crossing, at most half a row.
 * @param last True when the plate lies at the last reference point of the chain.
 * @param row Receives the points in chain order, with its reference count already set.
 * @return True if the entire leg was traced.
 */
static bool
tok_trace_plate_leg(
  const struct gkyl_tok_geo *geo, double psi, const double plate[2], const double crossing[2],
  int intervals, bool last, struct tok_flux_trace *row
)
{
  double r[TOK_SEP_TRACE_N / 2 + 1], z[TOK_SEP_TRACE_N / 2 + 1];
  bool sweep_r;
  if (!tok_trace_segment(
        geo, psi, plate[0], plate[1], crossing[0], crossing[1], false, intervals + 1, r, z, &sweep_r
      )) {
    return false;
  }
  for (int k = 0; k <= intervals; ++k) {
    int j = last ? row->n - 1 - k : k;
    row->r[j] = r[k];
    row->z[j] = z[k];
  }
  return true;
}

/**
 * Select a branch at a plate height or the magnetic midplane before applying the radial bounds.
 *
 * @param geo Equilibrium with the allowed radial search window.
 * @param psi Flux of the requested row.
 * @param z Height of the strike or midplane [m].
 * @param ref Reference radius selecting the block's branch [m].
 * @param r Output radius of the selected endpoint [m].
 * @return True if the requested crossing is available inside the radial window.
 */
static bool
tok_branch_radius(const struct gkyl_tok_geo *geo, double psi, double z, double ref, double *r)
{
  // Filtering first can leave only the crossing on the opposite branch.
  struct gkyl_tok_geo equilibrium = *geo;
  equilibrium.rmin = -DBL_MAX;
  equilibrium.rmax = DBL_MAX;
  return tok_nearest_contour_crossing(&equilibrium, psi, false, z, ref, r) && geo->rmin < *r &&
         *r < geo->rmax;
}

/**
 * Evaluate the gradient of the active equilibrium flux at a point in the poloidal plane.
 *
 * @param geo Tokamak equilibrium and its active DG or cubic flux representation.
 * @param R Major radius [m].
 * @param Z Vertical coordinate [m].
 * @param grad Output derivatives (dpsi/dR, dpsi/dZ).
 */
static void
tok_eval_psi_grad_rz(const struct gkyl_tok_geo *geo, double R, double Z, double grad[2])
{
  double rz[] = {R, Z};
  if (geo->use_cubics) {
    double flux[3];
    geo->efit->evf->eval_cubic_wgrad(0.0, rz, flux, geo->efit->evf->ctx);
    grad[0] = flux[1];
    grad[1] = flux[2];
    return;
  }
  int idx[2];
  double xc[2], eta[2];
  for (int d = 0; d < 2; ++d) {
    idx[d] = GKYL_MAX2(geo->rzlocal.lower[d], get_idx(d, rz[d], &geo->rzgrid, &geo->rzlocal));
  }
  gkyl_rect_grid_cell_center(&geo->rzgrid, idx, xc);
  for (int d = 0; d < 2; ++d) {
    eta[d] = (rz[d] - xc[d]) / (0.5 * geo->rzgrid.dx[d]);
  }
  const double *coeff = gkyl_array_cfetch(geo->psiRZ, gkyl_range_idx(&geo->rzlocal, idx));
  tok_eval_dg_flux_derivs(geo->rzbasis.poly_order, coeff, eta, geo->rzgrid.dx, grad, NULL);
}

bool
tok_plate_nearer_requested_crossing(
  const struct gkyl_tok_geo *geo, double psi, const double rz[2], double ref, double opposite_ref
)
{
  if (!(geo->rmin < rz[0] && rz[0] < geo->rmax)) {
    return false;
  }

  // DG cell jumps can give nearby roots on the same branch. Compare with the opposite branch
  // instead of requiring identical roots, and keep that comparison independent of the window.
  struct gkyl_tok_geo equilibrium = *geo;
  equilibrium.rmin = -DBL_MAX;
  equilibrium.rmax = DBL_MAX;
  double requested, opposite;
  return tok_nearest_contour_crossing(&equilibrium, psi, false, rz[1], ref, &requested) &&
         tok_nearest_contour_crossing(&equilibrium, psi, false, rz[1], opposite_ref, &opposite) &&
         fabs(rz[0] - requested) <= fabs(rz[0] - opposite);
}

bool
tok_plate_on_expected_leg(const struct gkyl_tok_geo *geo, const double rz[2], bool inboard)
{
  if (!(geo->rmin < rz[0] && rz[0] < geo->rmax)) {
    return false;
  }

  // A private-flux leg leads toward the X-point. An SOL leg leads past it and around the magnetic
  // axis, and can meet a tall plate beside or above the X-point. A separatrix strike also faces the
  // axis, so that roundoff in its flux cannot choose the reference or require an X-point. It is one
  // within the flux residual Gkeyll accepts for a point on a surface.
  bool upper = rz[1] > geo->zmaxis;
  double to_sol = geo->psisep > geo->efit->simag ? 1 : -1;
  double target[] = {geo->efit->rmaxis, geo->zmaxis};
  double on_separatrix = 1e-9 * fmax(1., fabs(geo->psisep));
  if (to_sol * (tok_eval_psi_rz(geo, rz[0], rz[1]) - geo->psisep) < -on_separatrix) {
    const double *rx, *zx;
    int nx = tok_geo_xpts(geo, &rx, &zx);
    if (nx < 1) {
      return false;
    }
    // Use the X-point on the strike's side of the midplane. If only the opposite one was kept,
    // mirror it about the magnetic axis, as a missing plate callback is.
    target[0] = rx[0];
    target[1] = upper == (zx[0] > geo->zmaxis) ? zx[0] : 2 * geo->zmaxis - zx[0];
    for (int i = 1; i < nx; ++i) {
      if (upper == (zx[i] > geo->zmaxis)) {
        target[0] = rx[i];
        target[1] = zx[i];
      }
    }
  }

  // Seen from the strike, facing that way, the SOL lies to the left of a lower inboard leg and to the
  // right of a lower outboard leg. An upper divertor is the mirror image. The flux also has crossings
  // at this height behind the wall, so distances to other crossings cannot decide this.
  double grad[2];
  tok_eval_psi_grad_rz(geo, rz[0], rz[1], grad);
  double sol_side = to_sol * ((target[0] - rz[0]) * grad[1] - (target[1] - rz[1]) * grad[0]);
  return inboard == upper ? sol_side < 0 : sol_side > 0;
}

bool
tok_try_set_sol_strikes(
  const struct gkyl_tok_geo_grid_inp *inp, const struct gkyl_tok_geo *geo,
  struct arc_length_ctx *ctx
)
{
  ctx->zmin = inp->zmin;
  ctx->zmax = inp->zmax;
  struct plate_ctx pctx = {.geo = geo, .psi_curr = ctx->psi};
  // The height-based integral uses both prescribed plates, including on a half domain.
  // With fixed heights the half-domain trace only needs the lower strike radius.
  bool need_upper = !inp->half_domain || geo->plate_spec;
  for (int side = 0; side < (need_upper ? 2 : 1); ++side) {
    double *r = side ? &ctx->rplate_upper : &ctx->rplate;
    double *z = side ? &ctx->zmax : &ctx->zmin;
    if (geo->plate_spec) {
      double rz[2];
      if (!tok_try_plate_point(&pctx, side == 0, inp->half_domain, rz)) {
        return false;
      }

      if (!tok_plate_on_expected_leg(geo, rz, !tok_dn_sol_outboard(inp->ftype))) {
        return false;
      }
      *r = rz[0];
      *z = rz[1];
    } else if (!tok_branch_radius(geo, ctx->psi, *z, ctx->rclose, r)) {
      return false;
    }
  }
  return true;
}

/**
 * Measure an ordered SOL chain from the lower plate to the midplane or upper plate.
 *
 * @param inp Block supplying the plate heights and half-domain selection.
 * @param geo Equilibrium for the requested flux.
 * @param ctx Flux, strike coordinates and branch radius on the requested surface.
 * @param ends Lower and upper ray crossings (X-points on the separatrix) in R,Z [m].
 * @param row Receives the measured stations in physical order from the lower strike.
 * @return Index of the lower crossing, or -1 on failure. The full chain's upper index is three times this index.
 */
static int
tok_sol_chain(
  const struct gkyl_tok_geo_grid_inp *inp, const struct gkyl_tok_geo *geo,
  const struct arc_length_ctx *ctx, const double ends[2][2], struct tok_flux_trace *row
)
{
  double psi = ctx->psi, rm;
  if (!tok_branch_radius(geo, psi, geo->zmaxis, ctx->rclose, &rm)) {
    return -1;
  }
  // Trace from each plate and from the midplane toward the crossing on that side.
  // Store the pieces in a common order for independent constructions by all incident blocks.
  int sides = inp->half_domain ? 1 : 2, intervals = (TOK_SEP_TRACE_N - 1) / (2 * sides);
  row->n = 2 * sides * intervals + 1;
  for (int side = 0; side < sides; ++side) {
    double plate[] = {side ? ctx->rplate_upper : ctx->rplate, side ? ctx->zmax : ctx->zmin};
    const double *end = ends[side];
    if (!tok_trace_plate_leg(geo, psi, plate, end, intervals, side == 1, row)) {
      return -1;
    }
    double r[TOK_SEP_TRACE_N / 2 + 1], z[TOK_SEP_TRACE_N / 2 + 1];
    bool sweep_r;
    int step = side ? -1 : 1;
    if (!tok_trace_segment(
          geo, psi, rm, geo->zmaxis, end[0], end[1], true, intervals + 1, r, z, &sweep_r
        )) {
      return -1;
    }
    int mid = 2 * intervals;
    for (int k = 0; k < intervals; ++k) {
      row->r[mid - step * k] = r[k];
      row->z[mid - step * k] = z[k];
    }
  }
  return tok_try_measure_trace(geo, psi, row) ? intervals : -1;
}

/**
 * Convert a block's measured arc fraction interval to COCOS 3 theta labels.
 *
 * @param from Fraction at the start of the block in physical chain order.
 * @param to Fraction at the end of the block in physical chain order.
 * @param midplane_end True for a half SOL chain ending at the midplane.
 * @param forward True if theta increases from the first plate.
 * @param row Receives theta bounds and traversal direction for sampling regular rows.
 * @param extent Receives the requested block's ordered theta bounds [rad].
 * @return True if the interval has positive width.
 */
static bool
tok_set_open_chain_theta(
  double from, double to, bool midplane_end, bool forward, struct tok_flux_trace *row,
  double extent[2]
)
{
  const double edge = M_PI - 1e-14, span = midplane_end ? edge : 2 * edge;
  double start = -edge + span * from, end = -edge + span * to;
  extent[0] = forward ? start : -end;
  extent[1] = forward ? end : -start;
  if (!(extent[0] < extent[1])) {
    return false;
  }

  // Half SOL rows retrace their segment. Plate-to-plate rows sample the full chain.
  row->theta_lo = midplane_end ? extent[0] : -edge;
  row->theta_up = midplane_end ? extent[1] : edge;
  row->fixed_first = forward;
  return true;
}

/**
 * Select the separatrix endpoints for a split core or double-null SOL branch.
 *
 * @param geo Equilibrium supplying the active X-points.
 * @param half_domain True to trace only to the lower X-point.
 * @param ends Lower and upper (R,Z) coordinates [m]. Only the first is used on a half grid.
 * @return True if the required X-points lie on the expected sides of the magnetic axis.
 */
static bool
tok_split_sep_ends(const struct gkyl_tok_geo *geo, bool half_domain, double ends[2][2])
{
  const double *rx, *zx;
  int nx = tok_geo_xpts(geo, &rx, &zx);
  if (nx < (half_domain ? 1 : 2)) {
    return false;
  }
  int lower = nx > 1 && zx[1] < zx[0] ? 1 : 0, upper = nx > 1 ? 1 - lower : lower;
  ends[0][0] = rx[lower];
  ends[0][1] = zx[lower];
  ends[1][0] = rx[upper];
  ends[1][1] = zx[upper];
  return zx[lower] < geo->zmaxis && (half_domain || geo->zmaxis < zx[upper]);
}

/**
 * Trace the SOL separatrix chain and measure the requested segment.
 *
 * @param inp Split SOL block configuration.
 * @param geo Active equilibrium.
 * @param row Reusable trace buffer.
 * @param extent Output theta bounds [rad].
 * @param lower_fraction Output fraction of the chain in the lower leg.
 * @return Segment length [m], or -1 on failure.
 */
static double
tok_sol_sep_arc(
  const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, struct tok_flux_trace *row,
  double extent[2], double *lower_fraction
)
{
  bool outer = tok_dn_sol_outboard(inp->ftype);
  struct arc_length_ctx sep = {.psi = geo->psisep, .rclose = outer ? inp->rright : inp->rleft};
  if (!tok_try_set_sol_strikes(inp, geo, &sep)) {
    return -1;
  }

  // Trace only the represented half on a plate-to-midplane chain.
  double ends[2][2];
  if (!tok_split_sep_ends(geo, inp->half_domain, ends)) {
    return -1;
  }
  int ix = tok_sol_chain(inp, geo, &sep, ends, row);
  if (ix < 0) {
    return -1;
  }
  double total = row->s[row->n - 1], first = row->s[ix] / total;
  double second = inp->half_domain ? 1 : row->s[3 * ix] / total;
  if (!(0 < first && first < second && (inp->half_domain || second < 1))) {
    return -1;
  }
  double cuts[] = {0, first, second, 1};
  int segment = tok_dn_sol_segment(inp);
  if (!tok_set_open_chain_theta(
        cuts[segment], cuts[segment + 1], inp->half_domain, outer == (geo->theta_orientation > 0),
        row, extent
      )) {
    return -1;
  }
  *lower_fraction = first;
  int station[] = {0, ix, inp->half_domain ? row->n - 1 : 3 * ix, row->n - 1};
  return row->s[station[segment + 1]] - row->s[station[segment]];
}

double
tok_split_sol_extent(
  const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, struct tok_flux_trace *row,
  double extent[2]
)
{
  double first;
  if (!(tok_sol_sep_arc(inp, geo, row, extent, &first) > 0)) {
    gkyl_exit("Cannot measure the double-null SOL separatrix chain.");
  }
  return first;
}

/**
 * Trace both private-flux legs to their common ray crossing in plate-callback order.
 *
 * @param inp Block supplying the inboard and outboard branch references.
 * @param geo Equilibrium supplying the separatrix and plate specification.
 * @param ctx Flux and plate strikes on the requested row.
 * @param crossing Common ray crossing, or the X-point on the separatrix (R,Z) [m].
 * @param upper True for a pair above the magnetic axis.
 * @param row Receives both legs in plate-callback order, with their cumulative poloidal arcs.
 * @return Index where the two legs meet, or -1 on failure.
 */
static int
tok_pf_chain(
  const struct gkyl_tok_geo_grid_inp *inp, const struct gkyl_tok_geo *geo,
  const struct arc_length_ctx *ctx, const double crossing[2], bool upper, struct tok_flux_trace *row
)
{
  double psi = ctx->psi;
  enum { half = (TOK_SEP_TRACE_N - 1) / 2 };
  row->n = 2 * half + 1;
  for (int side = 0; side < 2; ++side) {
    bool last = side == 1;
    bool outer = upper ? last : !last;
    double left_z = upper ? ctx->zmax_left : ctx->zmin_left;
    double right_z = upper ? ctx->zmax_right : ctx->zmin_right;
    double plate[] = {last ? ctx->rplate_upper : ctx->rplate, outer ? right_z : left_z};
    if (!geo->plate_spec &&
        !tok_branch_radius(geo, psi, plate[1], outer ? inp->rright : inp->rleft, &plate[0])) {
      return -1;
    }
    if (!tok_trace_plate_leg(geo, psi, plate, crossing, half, last, row)) {
      return -1;
    }
  }
  return tok_try_measure_trace(geo, psi, row) ? half : -1;
}

double
tok_pf_extent(
  const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, struct tok_flux_trace *row,
  double extent[2]
)
{
  bool upper = inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_UP_L ||
               inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_UP_R;
  const double *rx, *zx;
  int nx = tok_geo_xpts(geo, &rx, &zx);
  if (nx < (upper ? 2 : 1)) {
    return -1;
  }
  int lower = nx > 1 && zx[1] < zx[0] ? 1 : 0;
  int null = upper ? 1 - lower : lower;
  if (!(upper ? zx[null] > geo->zmaxis : zx[null] < geo->zmaxis)) {
    return -1;
  }

  // Both legs use the same strikes and X-point, including on a half-domain grid.
  struct arc_length_ctx sep = {.psi = geo->psisep};
  struct plate_ctx pctx = {.geo = geo};
  if (!tok_try_set_pf_plates(inp, &sep, &pctx, sep.psi, upper)) {
    return -1;
  }
  int ix = tok_pf_chain(inp, geo, &sep, (double[]){rx[null], zx[null]}, upper, row);
  if (ix < 0) {
    return -1;
  }
  double xptcut = row->s[ix] / row->s[row->n - 1];
  if (!(0 < xptcut && xptcut < 1)) {
    return -1;
  }
  bool first = tok_pf_segment(inp->ftype) == 0;
  if (!tok_set_open_chain_theta(
        first ? 0 : xptcut, first ? xptcut : 1, false, geo->theta_orientation > 0, row, extent
      )) {
    return -1;
  }
  return first ? row->s[ix] : row->s[row->n - 1] - row->s[ix];
}

/**
 * Trace a regular open flux row through its strikes and straight-ray crossings.
 *
 * @param inp Split SOL or private-flux block and computational extent.
 * @param geo Equilibrium used to compute the separatrix cuts.
 * @param ctx Current regular flux row and pass-owned mapping.
 */
static void
tok_prepare_open_chain(
  const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, struct arc_length_ctx *ctx
)
{
  struct tok_ray_map *map = ctx->ray_map;
  struct tok_flux_trace *row = &map->row;
  double ends[2][2];
  bool sol = map->region == TOK_RAY_SOL;
  if (!tok_core_ray_endpoint(geo, &map->first, ctx->psi, ends[0]) ||
      (sol && !inp->half_domain && !tok_core_ray_endpoint(geo, &map->upper, ctx->psi, ends[1]))) {
    gkyl_exit("Missing ray crossing on an open flux chain.");
  }
  int ix = sol ? tok_sol_chain(inp, geo, ctx, ends, row) :
                 tok_pf_chain(inp, geo, ctx, ends[0], map->region == TOK_RAY_PF_UP, row);
  if (ix < 0) {
    gkyl_exit("Cannot trace the open flux chain.");
  }
}

bool
tok_phase_in_bracket(
  const struct arc_length_ctx *ctx, const struct tok_flux_trace *row,
  const struct tok_phase_station *lo, const struct tok_phase_station *hi, const double rz[2],
  double *phi
)
{
  const struct tok_phase_station *ends[] = {lo, hi};
  for (int i = 0; i < 2; ++i) {
    if (rz[0] == ends[i]->rz[0] && rz[1] == ends[i]->rz[1]) {
      *phi = ends[i]->phi;
      return true;
    }
  }
  for (int i = 0; i < 2; ++i) {
    // Integrating out of a saddle would introduce a second, node-dependent logarithmic cutoff.
    double delta;
    if (!tok_at_xpt(ctx->geo, ctx->psi, ends[i]->rz[0], ends[i]->rz[1]) &&
        tok_phi_integral(ctx->geo, ctx->psi, ctx->phase_fpol, ends[i]->rz, rz, &delta)) {
      *phi = ends[i]->phi + ((i == 0) == row->fixed_first ? delta : -delta);
      return true;
    }
  }
  return false;
}

/**
 * Locate the phase reference at the magnetic-axis height on the selected branch.
 *
 * @param ctx Current row with phase measured from its first station.
 * @param row Ordered spatial trace.
 * @param n Number of phase stations.
 * @param outer Select the outboard midplane.
 * @param reference Output signed phase at the crossing [rad].
 * @return True when the crossing lies on this trace and can be integrated.
 */
static bool
tok_midplane_phase(
  const struct arc_length_ctx *ctx, const struct tok_flux_trace *row, size_t n, bool outer,
  double *reference
)
{
  double zmid = ctx->geo->zmaxis, seed = 0;
  const struct tok_phase_station *lo = NULL;
  for (size_t i = 1; i < n; ++i) {
    const double *a = ctx->phase[i - 1].rz, *b = ctx->phase[i].rz;
    if (zmid < fmin(a[1], b[1]) || zmid > fmax(a[1], b[1]) || a[1] == b[1]) {
      continue;
    }
    double radius = a[0] + (zmid - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
    if (!lo || (outer ? radius > seed : radius < seed)) {
      lo = &ctx->phase[i - 1];
      seed = radius;
    }
  }
  if (!lo || (outer ? seed <= ctx->geo->efit->rmaxis : seed >= ctx->geo->efit->rmaxis)) {
    return false;
  }
  const struct tok_phase_station *hi = lo + 1;
  if (lo->rz[1] == zmid || hi->rz[1] == zmid) {
    *reference = lo->rz[1] == zmid ? lo->phi : hi->phi;
    return true;
  }
  double cross[2], chord = hypot(hi->rz[0] - lo->rz[0], hi->rz[1] - lo->rz[1]);
  return tok_contour_project(ctx->geo, ctx->psi, seed, zmid, 0, chord, &cross[0], &cross[1]) &&
         tok_phase_in_bracket(ctx, row, lo, hi, cross, reference);
}

/**
 * Integrate once per flux row and shift the cumulative angle to the block's reference.
 *
 * @param ctx Geometry pass that owns the reusable phase buffer.
 * @param row Current ordered trace with measured arcs.
 * @param midplane Find the inboard or outboard crossing if the reference is interior.
 */
static void
tok_prepare_row_phase(struct arc_length_ctx *ctx, const struct tok_flux_trace *row, bool midplane)
{
  // LSN traces mark their grid-height crossings and turning points when measuring the arc.
  bool use_marked = row->points[0].phase_station;
  size_t n = row->n;
  if (use_marked) {
    n = 0;
    for (size_t j = 0; j < row->count; ++j) {
      n += row->points[j].phase_station;
    }
  }
  if (n > ctx->phase_capacity) {
    ctx->phase = gkyl_realloc(ctx->phase, n * sizeof *ctx->phase);
    ctx->phase_capacity = n;
  }
  ctx->phase_fpol = tok_fpol_at_psi(ctx->geo, ctx->psi, NULL);
  size_t j = 0;
  for (size_t i = 0; i < n; ++i) {
    struct tok_phase_station *s = &ctx->phase[i];
    if (use_marked) {
      while (!row->points[j].phase_station) {
        ++j;
      }
      const struct tok_arc_point *point = &row->points[j++];
      s->rz[0] = point->r;
      s->rz[1] = point->z;
      s->arc = point->arc;
    } else {
      s->rz[0] = row->r[i];
      s->rz[1] = row->z[i];
      s->arc = row->s[i];
    }
    s->phi = 0;
    if (i > 0) {
      double angle;
      if (!tok_phi_integral(ctx->geo, ctx->psi, ctx->phase_fpol, (s - 1)->rz, s->rz, &angle)) {
        if (ctx->geo->efit->is_verbose) {
          fprintf(
            stdout,
            "Cannot integrate tokamak block %d, psi %.16g, phase interval %zu. Using the Z integral.\n",
            ctx->ftype, ctx->psi, i
          );
        }
        return;
      }
      s->phi = (s - 1)->phi + (row->fixed_first ? angle : -angle);
    }
  }
  bool last_strike =
    ctx->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP ||
    (ctx->ray_map && ctx->ray_map->use_row &&
     (ctx->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP ||
      ctx->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP ||
      ctx->ftype == GKYL_GEOMETRY_TOKAMAK_PF_LO_L || ctx->ftype == GKYL_GEOMETRY_TOKAMAK_PF_UP_R));
  double reference = last_strike ? ctx->phase[n - 1].phi : 0;
  if (midplane && !tok_midplane_phase(
                    ctx, row, n,
                    ctx->ftype != GKYL_GEOMETRY_TOKAMAK_CORE_L &&
                      ctx->ftype != GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID,
                    &reference
                  )) {
    if (ctx->geo->efit->is_verbose) {
      fprintf(
        stdout,
        "Cannot locate midplane phase on tokamak block %d, psi %.16g. Using the Z integral.\n",
        ctx->ftype, ctx->psi
      );
    }
    return;
  }
  for (size_t i = 0; i < n; ++i) {
    ctx->phase[i].phi -= reference;
  }
  ctx->phase_count = n;
}

/**
 * Trace a full double-null branch from both endpoints through its common midplane crossing.
 *
 * @param inp Block topology and inboard/outboard radius references.
 * @param geo Active equilibrium.
 * @param psi Flux of the branch.
 * @param ends Lower and upper endpoint coordinates (R, Z) in metres, in physical height order.
 * @param row Output reference points in increasing COCOS 3 theta order.
 * @return True if both halves could be traced.
 */
static bool
tok_trace_midplane_row(
  const struct gkyl_tok_geo_grid_inp *inp, const struct gkyl_tok_geo *geo, double psi,
  const double ends[2][2], struct tok_flux_trace *row
)
{
  // Trace each half from the same midplane crossing to stay on this block's branch.
  bool right = inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_R ||
               inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID;
  double rm;
  if (!tok_branch_radius(geo, psi, geo->zmaxis, right ? inp->rright : inp->rleft, &rm)) {
    return false;
  }
  row->n = TOK_SEP_TRACE_N;
  row->fixed_first = true;
  int half = (row->n - 1) / 2;
  bool lower_first = right == (geo->theta_orientation > 0);
  for (int side = 0; side < 2; ++side) {
    double r[TOK_SEP_TRACE_N / 2 + 1], z[TOK_SEP_TRACE_N / 2 + 1];
    bool sweep_r;
    if (!tok_trace_segment(
          geo, psi, rm, geo->zmaxis, ends[side][0], ends[side][1], true, half + 1, r, z, &sweep_r
        )) {
      return false;
    }
    int step = (side == 0) == lower_first ? -1 : 1;
    for (int k = 0; k <= half; ++k) {
      row->r[half + step * k] = r[k];
      row->z[half + step * k] = z[k];
    }
  }
  return true;
}

/**
 * Pair a complete block's computational bounds with its assigned separatrix arc.
 *
 * @param inp Block configuration and arc fractions returned by the extent query.
 * @param orientation Sign of the outward flux change in the internal COCOS 3 convention.
 * @return Affine theta map, or the identity for a block with the original labeling.
 */
static struct tok_theta_map
tok_block_theta_map(const struct gkyl_tok_geo_grid_inp *inp, int orientation)
{
  double lo = inp->block_theta_lo, up = inp->block_theta_up;
  double frac_lo = inp->arc_frac_lo, frac_hi = inp->arc_frac_hi;
  // Compare in fraction space so the default labels retain their exact endpoints.
  if (!inp->arc_frac_valid || (frac_lo == ((orientation > 0 ? lo : -up) + M_PI) / (2 * M_PI) &&
                               frac_hi == ((orientation > 0 ? up : -lo) + M_PI) / (2 * M_PI))) {
    return (struct tok_theta_map){.slope = 1.0};
  }

  if (!(up > lo && frac_hi > frac_lo)) {
    gkyl_exit("Tokamak block theta and arc intervals must have positive width.");
  }
  return (struct tok_theta_map){
    .block_lo = lo,
    .contour_lo = orientation > 0 ? (2 * frac_lo - 1) * M_PI : (1 - 2 * frac_hi) * M_PI,
    .slope = (2 * M_PI) * (frac_hi - frac_lo) / (up - lo),
  };
}

/**
 * Convert a position-mapped theta label to the coordinate used for arc inversion and tracing.
 *
 * @param map Affine theta map for the complete block.
 * @param theta Position-mapped block coordinate [rad].
 * @return Coordinate on the reference contour [rad].
 */
static inline double
tok_contour_theta(const struct tok_theta_map *map, double theta)
{
  return map->contour_lo + (theta - map->block_lo) * map->slope;
}

/**
 * Identify the lower-turn X-point cut of a split core in reference theta coordinates.
 *
 * @param type Block topology.
 * @param orientation Sign of the outward flux change.
 * @param theta Position-mapped reference theta [rad].
 * @return True at the lower-turn X-point cut, including endpoint roundoff.
 */
static bool
tok_at_core_xptcut(enum gkyl_tok_geo_type type, int orientation, double theta)
{
  double reference = orientation * theta;
  double tolerance = 64 * DBL_EPSILON * M_PI;
  return (type == GKYL_GEOMETRY_TOKAMAK_CORE_R && fabs(reference + M_PI) <= tolerance) ||
         (type == GKYL_GEOMETRY_TOKAMAK_CORE_L && fabs(reference - M_PI) <= tolerance);
}

/**
 * Trace a block segment between its physical endpoints and reuse the separatrix on later visits.
 *
 * @param inp Block topology, branch reference radii and computational grid.
 * @param geo Equilibrium supplying the active separatrix flux, X-point and contour crossings.
 * @param ctx Current flux row and its physical endpoints. The geometry pass owns the cached trace.
 * @return True if the current row uses the ordered trace, false if it uses the full-contour mapper.
 */
static bool
tok_prepare_segment_trace(
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, struct arc_length_ctx *ctx
)
{
  bool leg_ray = ctx->ray_map && ctx->ray_map->region != TOK_RAY_CORE;
  bool regular = leg_ray && ctx->psi != geo->psisep;
  if (!leg_ray && ctx->psi != geo->psisep) {
    return false;
  }
  if (!regular && ctx->node_trace) {
    if (ctx->node_trace->n > 0) {
      tok_prepare_row_phase(ctx, ctx->node_trace, ctx->node_trace->through_midplane);
    }
    return ctx->node_trace->n > 0;
  }
  const double *rx, *zx;
  int nx = tok_geo_xpts(geo, &rx, &zx);
  int lower = nx > 1 && zx[1] < zx[0] ? 1 : 0, upper = 1 - lower;
  // Full-domain split cores and lower private-flux legs can also describe a single-null equilibrium.
  if (!leg_ray && !inp->half_domain &&
      (nx != 2 || !(zx[lower] < geo->zmaxis && geo->zmaxis < zx[upper]))) {
    return false;
  }
  bool outer, midplane, fixed_first;
  double zfixed, rfixed = ctx->rplate;
  int null_idx = lower;
  switch (inp->ftype) {
    case GKYL_GEOMETRY_TOKAMAK_CORE_R:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID:
      outer = true;
      midplane = true;
      fixed_first = false;
      zfixed = geo->zmaxis;
      break;
    case GKYL_GEOMETRY_TOKAMAK_CORE_L:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID:
      outer = false;
      midplane = true;
      fixed_first = true;
      zfixed = geo->zmaxis;
      break;
    case GKYL_GEOMETRY_TOKAMAK_PF_LO_R:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO:
      outer = true;
      midplane = false;
      fixed_first = true;
      zfixed = inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_LO_R ? ctx->zmin_right : ctx->zmin;
      break;
    case GKYL_GEOMETRY_TOKAMAK_PF_LO_L:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO:
      outer = false;
      midplane = false;
      fixed_first = false;
      if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_LO_L) {
        rfixed = ctx->rplate_upper;
      }
      zfixed = inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_LO_L ? ctx->zmin_left : ctx->zmin;
      break;
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP:
    case GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP:
      if (!leg_ray && inp->half_domain) {
        return false;
      }
      outer = inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP;
      midplane = false;
      fixed_first = !outer;
      null_idx = upper;
      rfixed = ctx->rplate_upper;
      zfixed = ctx->zmax;
      break;
    case GKYL_GEOMETRY_TOKAMAK_PF_UP_R:
    case GKYL_GEOMETRY_TOKAMAK_PF_UP_L:
      if (!leg_ray && inp->half_domain) {
        return false;
      }
      outer = inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_UP_R;
      midplane = false;
      fixed_first = !outer;
      null_idx = upper;
      rfixed = outer ? ctx->rplate_upper : ctx->rplate;
      zfixed = outer ? ctx->zmax_right : ctx->zmax_left;
      break;
    default:
      return false;
  }

  struct tok_flux_trace *trace = regular ? &ctx->ray_map->row : gkyl_calloc(1, sizeof *trace);
  if (!regular) {
    ctx->node_trace = trace;
    // Normalize by the physical segment even when the user grids only part of it.
    // A grid spanning more than this segment still needs the full-contour mapper.
    if (ctx->ray_map) {
      trace->theta_lo = ctx->ray_map->block_theta[0];
      trace->theta_up = ctx->ray_map->block_theta[1];
    } else {
      tok_geo_set_extent(inp, geo, &trace->theta_lo, &trace->theta_up);
    }
    const double tol = 64 * DBL_EPSILON * M_PI;
    if (tok_contour_theta(&ctx->theta_map, inp->cgrid.lower[2]) < trace->theta_lo - tol ||
        tok_contour_theta(&ctx->theta_map, inp->cgrid.upper[2]) > trace->theta_up + tol) {
      trace->n = 0;
      return false;
    }
  }
  if (midplane && !inp->half_domain) {
    const double ends[2][2] = {{rx[lower], zx[lower]}, {rx[upper], zx[upper]}};
    trace->through_midplane = true;
    if (!tok_trace_midplane_row(inp, geo, ctx->psi, ends, trace)) {
      gkyl_exit("Cannot trace the full double-null contour.");
    }
    tok_measure_trace(geo, ctx->psi, trace);
    tok_prepare_row_phase(ctx, trace, true);
    return true;
  }

  double end[2];
  // The SOL strike was already selected for this flux row.
  bool find_radius = midplane || (!geo->plate_spec && tok_pf_segment(inp->ftype) >= 0);
  if (nx < 1 ||
      (find_radius &&
       !tok_branch_radius(geo, ctx->psi, zfixed, outer ? inp->rright : inp->rleft, &rfixed))) {
    gkyl_exit("Cannot locate the endpoints of the contour segment.");
  }
  if (regular) {
    tok_prepare_open_chain(inp, geo, ctx);
    double target = ctx->ray_map->plate_arc_fraction * trace->s[trace->n - 1];
    size_t i = tok_arc_bracket(trace, target);
    if (!tok_arc_point_at(geo, ctx->psi, &trace->points[i], target, &end[0], &end[1])) {
      gkyl_exit("Cannot project the half-domain SOL arc cut onto its flux surface.");
    }
  } else {
    end[0] = rx[null_idx];
    end[1] = zx[null_idx];
  }
  const struct gkyl_rect_grid *grid = geo->use_cubics ? &geo->rzgrid_cubic : &geo->rzgrid;
  int n = GKYL_MIN2(TOK_SEP_TRACE_N, 16 * grid->cells[1] + 1);
  if (!tok_trace_segment(
        geo, ctx->psi, rfixed, zfixed, end[0], end[1], midplane, n, trace->r, trace->z,
        &trace->sweep_r
      )) {
    gkyl_exit("Cannot trace the block contour segment.");
  }
  trace->n = n;
  tok_measure_trace(geo, ctx->psi, trace);
  trace->fixed_first = geo->theta_orientation > 0 ? fixed_first : !fixed_first;
  // Both neighbors reference this segment to its first point (the plate or midplane),
  // including on the separatrix when only one block uses straight rays on its regular rows.
  tok_prepare_row_phase(ctx, trace, false);

  return true;
}

/**
 * Release the contour tracing and integration buffers owned by a geometry pass.
 *
 * @param ctx Geometry pass with optional ray and separatrix traces.
 */
static void
tok_release_node_traces(struct arc_length_ctx *ctx)
{
  if (ctx->ray_map) {
    gkyl_free(ctx->ray_map->row.points);
  }
  if (ctx->node_trace) {
    gkyl_free(ctx->node_trace->points);
  }
  gkyl_free(ctx->dg_pieces);
  gkyl_free(ctx->face_z);
  gkyl_free(ctx->phase);
  gkyl_free(ctx->ray_map);
  gkyl_free(ctx->node_trace);
}

/**
 * Reference the closed core phase to its outboard midplane. Locate the upper turn for the
 * Z-based phase evaluator if the contour integral could not be prepared.
 *
 * @param ctx Current core flux and phase buffer.
 * @param row Measured core row, in its stored traversal order.
 */
static void
tok_prepare_core_phase(struct arc_length_ctx *ctx, const struct tok_flux_trace *row)
{
  tok_prepare_row_phase(ctx, row, true);
  if (ctx->phase_count) {
    return;
  }

  int top = 0;
  for (int i = 1; i < row->n; ++i) {
    if (row->z[i] > row->z[top]) {
      top = i;
    }
  }
  double fraction = row->s[top] / row->s[row->n - 1];
  double width = row->theta_up - row->theta_lo;
  ctx->ray_map->upper_theta = row->fixed_first ? row->theta_lo + fraction * width :
                                                 row->theta_up - fraction * width;
  ctx->ray_map->phase_period = ctx->psi == ctx->geo->psisep ? 0 : 2 * M_PI * tok_qprofile_func(ctx);
}

/**
 * Measure one side of the split-core separatrix between its physical endpoints.
 *
 * @param inp Core branch, domain selection and radial references.
 * @param geo Active equilibrium and separatrix flux.
 * @param ends Lower and upper X-point coordinates [m]. Only the lower one is used on a half core.
 * @param row Reusable trace storage.
 * @return Poloidal length of the branch [m], or -1 on failure.
 */
static double
tok_core_sep_length(
  const struct gkyl_tok_geo_grid_inp *inp, const struct gkyl_tok_geo *geo, const double ends[2][2],
  struct tok_flux_trace *row
)
{
  if (inp->half_domain) {
    double rm, ref = inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_R ? inp->rright : inp->rleft;
    if (!tok_branch_radius(geo, geo->psisep, geo->zmaxis, ref, &rm)) {
      return -1;
    }
    row->n = TOK_SEP_TRACE_N;
    if (!tok_trace_segment(
          geo, geo->psisep, rm, geo->zmaxis, ends[0][0], ends[0][1], true, row->n, row->r, row->z,
          &row->sweep_r
        )) {
      return -1;
    }
  } else if (!tok_trace_midplane_row(inp, geo, geo->psisep, ends, row)) {
    return -1;
  }
  return tok_try_measure_trace(geo, geo->psisep, row) ? row->s[row->n - 1] : -1;
}

/**
 * Measure both core branches to determine the requested block's length and theta interval.
 *
 * @param inp Split-core block and its radial search window.
 * @param geo Equilibrium supplying the separatrix.
 * @param row Reusable trace storage. Receives the block's theta bounds on success.
 * @param fraction Optional output arc fraction of the first branch in chain order.
 * @return Poloidal length of the requested branch [m], or -1 if the pair cannot be sized.
 */
static double
tok_split_core_sep_arc(
  const struct gkyl_tok_geo_grid_inp *inp, const struct gkyl_tok_geo *geo,
  struct tok_flux_trace *row, double *fraction
)
{
  double ends[2][2];
  if (!tok_split_sep_ends(geo, inp->half_domain, ends)) {
    return -1;
  }
  struct gkyl_tok_geo_grid_inp branch = *inp;
  branch.ftype = GKYL_GEOMETRY_TOKAMAK_CORE_R;
  double right = tok_core_sep_length(&branch, geo, ends, row);
  branch.ftype = GKYL_GEOMETRY_TOKAMAK_CORE_L;
  double left = tok_core_sep_length(&branch, geo, ends, row);
  double total = right + left;
  if (!(right > 0 && left > 0 && gkyl_is_dfinite(total))) {
    return -1;
  }

  // Anchor the lower X-point at the wrap. A full core shares the upper X-point cut;
  // a half core has two separate ends at the inboard and outboard midplanes.
  const double edge = M_PI - 1e-14;
  double span = inp->half_domain ? M_PI : 2 * edge;
  double right_end = -edge + span * (right / total);
  double left_start = inp->half_domain ? edge - span * (left / total) : right_end;
  if (!(right_end > -edge && left_start < edge)) {
    return -1;
  }
  bool outboard = inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_R;
  double lo = outboard ? -edge : left_start, up = outboard ? right_end : edge;
  row->theta_lo = geo->theta_orientation > 0 ? lo : -up;
  row->theta_up = geo->theta_orientation > 0 ? up : -lo;
  if (fraction) {
    *fraction = (inp->half_domain ? left : right) / total;
  }
  return outboard ? right : left;
}

double
tok_split_core_extent(
  const struct gkyl_tok_geo_grid_inp *inp, const struct gkyl_tok_geo *geo,
  struct tok_flux_trace *row
)
{
  double fraction;
  if (tok_split_core_sep_arc(inp, geo, row, &fraction) < 0) {
    gkyl_exit("Cannot measure both branches of the split-core separatrix.");
  }
  return fraction;
}

/**
 * Trace the complete split-core chain through its ray crossings or fixed midplane ends.
 *
 * @param inp Split-core topology and domain selection.
 * @param ctx Regular flux row with its ray map and physical turning heights.
 * @param row Receives the reference stations and their refined poloidal arc lengths.
 * @return Index of the crossing between the two branches.
 */
static int
tok_measure_core_chain(
  const struct gkyl_tok_geo_grid_inp *inp, const struct arc_length_ctx *ctx,
  struct tok_flux_trace *row
)
{
  const struct tok_ray_map *map = ctx->ray_map;
  enum { half = (TOK_SEP_TRACE_N - 1) / 2 };
  // Build the regular reference loop once. The ray positions locate the cuts on that loop.
  enum { nbase = 2 * TOK_SEP_TRACE_N - 1 };
  double br[nbase], bz[nbase], bs[nbase];
  if (!tok_closed_core_base(ctx->geo, ctx->psi, ctx->zmin, ctx->zmax, TOK_SEP_TRACE_N, br, bz, bs)) {
    gkyl_exit("Cannot trace the split-core reference loop.");
  }
  double ends[3][2], arc[3];
  for (int e = 0; e < 3; ++e) {
    if (inp->half_domain && e != 1) {
      // The reference loop visits the outboard midplane first and the inboard one last.
      int mid = e == 0 ? 3 * half : half;
      ends[e][0] = br[mid];
      ends[e][1] = bz[mid];
      arc[e] = bs[mid];
    } else if (e == 2) {
      memcpy(ends[e], ends[0], sizeof ends[e]);
      arc[e] = arc[0];
    } else {
      const struct tok_core_ray *ray = e == 1 && !inp->half_domain ? &map->upper : &map->first;
      if (!tok_core_ray_endpoint(ctx->geo, ray, ctx->psi, ends[e]) ||
          !tok_core_xptcut_arc(ctx->geo, ctx->psi, TOK_SEP_TRACE_N, br, bz, bs, ends[e], &arc[e])) {
        gkyl_exit("Cannot locate the ray crossing on the split-core reference loop.");
      }
    }
  }

  // Include the exact crossings when measuring the two arcs. Chord lengths only seed the trace.
  row->n = 2 * half + 1;
  for (int side = 0; side < 2; ++side) {
    double span = arc[side + 1] - arc[side];
    if (span < 0) {
      span += bs[nbase - 1];
    }
    if (!(span > 0 && span < bs[nbase - 1])) {
      gkyl_exit("Coincident cuts on the split-core reference loop.");
    }
    int start_idx = side * half;
    row->r[start_idx] = ends[side][0];
    row->z[start_idx] = ends[side][1];
    for (int k = 1; k < half; ++k) {
      double target = arc[side] + span * k / half;
      if (!tok_sample_trace_at_arc(
            ctx->geo, ctx->psi, br, bz, bs, nbase, target, &row->r[start_idx + k],
            &row->z[start_idx + k]
          )) {
        gkyl_exit("Cannot sample the split-core reference loop.");
      }
    }
  }
  row->r[row->n - 1] = ends[2][0];
  row->z[row->n - 1] = ends[2][1];
  tok_measure_trace(ctx->geo, ctx->psi, row);
  return half;
}

/**
 * Place both split-core cuts at their separatrix arc fractions and sample this block's interval.
 *
 * @param inp Split core block with its radial references and domain selection.
 * @param ctx Regular flux row, turning heights and pass-owned ray map.
 */
static void
tok_prepare_split_core(const struct gkyl_tok_geo_grid_inp *inp, struct arc_length_ctx *ctx)
{
  struct tok_ray_map *map = ctx->ray_map;
  struct tok_flux_trace *row = &map->row;
  // The half chain runs from the inboard to the outboard midplane through the lower X-point cut.
  // The full loop starts at the lower ray and traverses the outboard branch first.
  bool first_right = !inp->half_domain;
  int crossing = tok_measure_core_chain(inp, ctx, row);
  double total = row->s[row->n - 1], share = map->core_arc_fraction * total;
  // On the closed loop, slide the two ray crossings by equal and opposite distances.
  // On the open half chain both midplane crossings stay fixed.
  double start = inp->half_domain ? 0 : 0.5 * (row->s[crossing] - share);
  double xptcut = start + share;
  bool first = (inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_R) == first_right;
  double lo = first ? start : xptcut, hi = first ? xptcut : total + start;

  bool forward = ctx->geo->theta_orientation > 0;
  // Sample in field order before reusing the refined arc buffer for this block's phase and metrics.
  for (int k = 0; k < TOK_SEP_TRACE_N; ++k) {
    double s = k == TOK_SEP_TRACE_N - 1 ? hi : lo + (hi - lo) * k / (TOK_SEP_TRACE_N - 1);
    int j = forward ? k : TOK_SEP_TRACE_N - 1 - k;
    if (s < 0) {
      s += total;
    } else if (s > total) {
      s -= total;
    }
    size_t idx = tok_arc_bracket(row, s);
    if (!tok_arc_point_at(ctx->geo, ctx->psi, &row->points[idx], s, &row->r[j], &row->z[j])) {
      gkyl_exit("Cannot project a split-core arc coordinate onto its surface.");
    }
  }
  row->fixed_first = true;
  row->n = TOK_SEP_TRACE_N;
  tok_measure_trace(ctx->geo, ctx->psi, row);
  tok_prepare_row_phase(ctx, row, true);
}

/**
 * Prepare the ordered row for an LSN SOL block, a straight ray or a shared separatrix.
 *
 * @param inp Block topology and geometry inputs.
 * @param geo Active equilibrium.
 * @param ctx Current flux row with its physical turning points.
 * @return True if node placement should sample an ordered row.
 */
static bool
tok_prepare_node_trace(
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, struct arc_length_ctx *ctx
)
{
  ctx->phase_count = 0;
  struct tok_ray_map *map = ctx->ray_map;
  if (tok_is_lsn_sol(inp->ftype)) {
    if (!ctx->node_trace) {
      ctx->node_trace = gkyl_calloc(1, sizeof *ctx->node_trace);
    }
    struct tok_flux_trace *row = ctx->node_trace;
    if (!tok_lsn_exact_row(ctx, row)) {
      return false;
    }
    ctx->arcL_right = row->s[row->n / 2 - 1];
    ctx->arcL_tot = row->s[row->n - 1];
    tok_prepare_row_phase(
      ctx, row,
      inp->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL || inp->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID
    );
    return true;
  }
  if (!map) {
    return tok_prepare_segment_trace(inp, geo, ctx);
  }
  bool pf = map->region == TOK_RAY_PF_LO || map->region == TOK_RAY_PF_UP;
  if ((pf || (map->region == TOK_RAY_SOL && !inp->half_domain)) && ctx->psi != geo->psisep) {
    map->use_row = true;
    tok_prepare_open_chain(inp, geo, ctx);
    bool middle = inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID ||
                  inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID;
    tok_prepare_row_phase(ctx, &map->row, middle);
    return true;
  }
  bool core_row = map->region == TOK_RAY_CORE && (!inp->half_domain || ctx->psi != geo->psisep);
  if (!core_row) {
    map->use_row = map->region != TOK_RAY_CORE && ctx->psi != geo->psisep;
    return tok_prepare_segment_trace(inp, geo, ctx);
  }
  map->use_row = true;
  struct tok_flux_trace *row = &map->row;
  bool closed_core = inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE;
  if (!closed_core && ctx->psi != geo->psisep) {
    tok_prepare_split_core(inp, ctx);
    return true;
  }
  if (closed_core && ctx->psi == geo->psisep && tok_lsn_exact_row(ctx, row)) {
    tok_prepare_core_phase(ctx, row);
    return true;
  }
  // Regular ray traces are stored in increasing theta. Restore their layout after a separatrix visit.
  row->fixed_first = true;
  row->n = TOK_SEP_TRACE_N;
  if (!closed_core) {
    double ends[2][2];
    if (!tok_core_ray_endpoint(geo, &map->first, ctx->psi, ends[0]) ||
        !tok_core_ray_endpoint(geo, &map->upper, ctx->psi, ends[1])) {
      gkyl_exit("Cannot intersect the flux row with its straight ray.");
    }
    if (!tok_trace_midplane_row(inp, geo, ctx->psi, ends, row)) {
      gkyl_exit("Cannot trace the full double-null contour.");
    }
  } else if (!tok_build_core_block_trace(
               geo, inp, &map->first, &map->upper, ctx->psi, ctx->zmin, ctx->zmax, row->n, row->r,
               row->z
             )) {
    fprintf(
      stderr, "Cannot trace straight core block %d at psi=%.17g (far %.17g, separatrix %.17g).\n",
      inp->ftype, ctx->psi, map->first.psi_far, geo->psisep
    );
    abort();
  }
  tok_measure_trace(geo, ctx->psi, row);
  if (closed_core) {
    tok_prepare_core_phase(ctx, row);
  } else {
    tok_prepare_row_phase(ctx, row, true);
  }
  return true;
}

/**
 * Locate a contour sample as a fraction of the ordered trace, snapping roundoff at the endpoints.
 *
 * @param row Ordered trace with its reference theta bounds and traversal direction.
 * @param theta Contour theta of the sample [rad].
 * @return Fraction measured from the first trace point.
 */
static inline double
tok_trace_fraction(const struct tok_flux_trace *row, double theta)
{
  double f = (row->fixed_first ? theta - row->theta_lo : row->theta_up - theta) /
             (row->theta_up - row->theta_lo);
  if (fabs(f) <= 64 * DBL_EPSILON) {
    return 0;
  }
  return fabs(1 - f) <= 64 * DBL_EPSILON ? 1 : f;
}

/**
 * Locate a node by poloidal arc length and project it back onto the selected flux contour.
 *
 * @param ctx Flux row with its prepared trace. Receives the local sweep direction.
 * @param theta Position-mapped poloidal coordinate [rad].
 * @param r Output major radius [m].
 * @param z Output vertical coordinate [m].
 * @param dcoord_dtheta Output derivative of the sweep coordinate (R or Z) with respect to mapped theta [m/rad].
 */
static void
tok_sample_node_trace(
  struct arc_length_ctx *ctx, double theta, double *r, double *z, double *dcoord_dtheta
)
{
  bool ray_row = ctx->ray_map && ctx->ray_map->use_row;
  const struct tok_flux_trace *t = ray_row ? &ctx->ray_map->row : ctx->node_trace;
  double width = t->theta_up - t->theta_lo, total = t->s[t->n - 1];
  double frac = tok_trace_fraction(t, theta);
  if (ray_row && (frac < -64 * DBL_EPSILON || frac > 1 + 64 * DBL_EPSILON)) {
    gkyl_exit("Mapped theta is outside the straight-ray block extent.");
  }
  double target = frac * total;
  bool lsn = tok_is_lsn_sol(ctx->ftype);
  // Block extents are offset from +/-pi by roundoff. Pin coincident strikes and saddles.
  int landmark = -1;
  if (lsn) {
    for (int i = 0; i < t->n; ++i) {
      if (fabs(target - t->s[i]) <= 64 * DBL_EPSILON * total) {
        landmark = i;
        target = t->s[i];
        break;
      }
    }
  }
  size_t lo = tok_arc_bracket(t, target);
  const struct tok_arc_point *a = &t->points[lo], *b = a + 1;
  double dr = b->r - a->r, dz = b->z - a->z, ds = b->arc - a->arc;
  ctx->trace_sweep_r = (ray_row || lsn || t->through_midplane) ? fabs(dr) > fabs(dz) : t->sweep_r;
  *dcoord_dtheta = (ctx->trace_sweep_r ? dr : dz) / ds * (t->fixed_first ? total : -total) / width;
  if (landmark >= 0 || frac <= 0 || frac >= 1) {
    int end = landmark >= 0 ? landmark : (frac <= 0 ? 0 : t->n - 1);
    *r = t->r[end];
    *z = t->z[end];
    return;
  }
  if (tok_arc_point_at(ctx->geo, ctx->psi, a, target, r, z)) {
    return;
  }
  if (!tok_nearest_contour_crossing(
        ctx->geo, ctx->psi, ctx->trace_sweep_r, ctx->trace_sweep_r ? *r : *z,
        ctx->trace_sweep_r ? *z : *r, ctx->trace_sweep_r ? z : r
      ) ||
      !gkyl_is_dfinite(*r) || !gkyl_is_dfinite(*z)) {
    gkyl_exit("Missing crossing while sampling an ordered tokamak contour.");
  }
  double residual = tok_eval_psi_rz(ctx->geo, *r, *z) - ctx->psi;
  if (!gkyl_is_dfinite(residual) || fabs(residual) > 1e-9 * fmax(1.0, fabs(ctx->psi))) {
    gkyl_exit("Cannot project an ordered tokamak node back onto its contour.");
  }
}

/**
 * Evaluate the unwrapped phase on a closed core row with its X-point cut on the lower X-point ray.
 *
 * @param alpha Toroidal angle at the outboard magnetic-axis midplane [rad].
 * @param r Node major radius [m].
 * @param z Node height [m].
 * @param theta Position-mapped poloidal coordinate of this copy of the node [rad].
 * @param ctx Current row and its two radial branches.
 * @return Toroidal phase continuous along the ordered row [rad].
 */
static double
tok_closed_core_phi(double alpha, double r, double z, double theta, struct arc_length_ctx *ctx)
{
  const struct gkyl_tok_geo *geo = ctx->geo;
  bool past_top = geo->theta_orientation * (theta - ctx->ray_map->upper_theta) > 0;
  // At the saddle the gradient vanishes. The two ends approach it on different branches.
  if (ctx->psi == geo->psisep && z <= geo->zmaxis) {
    ctx->right = !past_top;
  } else {
    double field[2];
    tok_poloidal_tangent(geo, r, z, field);
    ctx->right = geo->theta_orientation * field[1] >= 0;
  }
  ctx->rclose = ctx->right ? ctx->rright : ctx->rleft;
  double phi = phi_func(alpha, z, ctx);
  // phi_func wraps at the lower turn. Continue its phase to the actual X-point cut on this branch.
  if (z <= geo->zmaxis && ctx->right == past_top) {
    phi += past_top ? ctx->ray_map->phase_period : -ctx->ray_map->phase_period;
  }
  return phi;
}

/**
 * Evaluate the phase at the projected node using its arc-length bracket on the regular row.
 *
 * @param ctx Row with cumulative phase from the fixed plate or midplane.
 * @param r Node major radius [m].
 * @param z Node vertical coordinate [m].
 * @param theta Mapped poloidal coordinate [rad].
 * @return Toroidal angle relative to the block reference [rad].
 */
static double
tok_row_phase(const struct arc_length_ctx *ctx, double r, double z, double theta)
{
  const struct tok_flux_trace *row = ctx->ray_map && ctx->ray_map->use_row ? &ctx->ray_map->row :
                                                                             ctx->node_trace;
  size_t lo = 0, hi = ctx->phase_count - 1;
  double frac = tok_trace_fraction(row, theta);
  double target = frac * ctx->phase[hi].arc;
  while (hi - lo > 1) {
    size_t mid = lo + (hi - lo) / 2;
    if (ctx->phase[mid].arc < target) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const struct tok_phase_station *a = &ctx->phase[lo], *b = &ctx->phase[hi];
  if (target <= a->arc) {
    return a->phi;
  }
  if (target >= b->arc) {
    return b->phi;
  }
  double phi;
  if (tok_phase_in_bracket(ctx, row, a, b, (double[]){r, z}, &phi)) {
    return phi;
  }
  if (ctx->geo->efit->is_verbose) {
    fprintf(
      stdout, "Interpolating phase in tokamak block %d, psi %.16g, interval %zu.\n", ctx->ftype,
      ctx->psi, hi
    );
  }
  return a->phi + (target - a->arc) / (b->arc - a->arc) * (b->phi - a->phi);
}

/**
 * Evaluate the node phase from the block's reference plate or midplane along the selected contour.
 *
 * @param alpha Field-line label [rad].
 * @param r Node major radius [m].
 * @param z Node height [m].
 * @param theta Position-mapped poloidal coordinate [rad].
 * @param ctx Current block, flux row, and turning heights.
 * @return Unwrapped toroidal angle [rad].
 */
static double
tok_node_phi(double alpha, double r, double z, double theta, struct arc_length_ctx *ctx)
{
  if (ctx->phase_count) {
    return alpha + tok_row_phase(ctx, r, z, theta);
  }
  if (ctx->ray_map && ctx->ftype == GKYL_GEOMETRY_TOKAMAK_CORE) {
    return tok_closed_core_phi(alpha, r, z, theta, ctx);
  }
  if (!ctx->ray_map || ctx->ray_map->region == TOK_RAY_SOL || !ctx->ray_map->use_row ||
      ctx->psi == ctx->geo->psisep) {
    return phi_func(alpha, z, ctx);
  }
  bool outer = ctx->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_R ||
               ctx->ftype == GKYL_GEOMETRY_TOKAMAK_PF_LO_R ||
               ctx->ftype == GKYL_GEOMETRY_TOKAMAK_PF_UP_R;
  double field[2];
  tok_poloidal_tangent(ctx->geo, r, z, field);
  if ((field[1] * ctx->geo->theta_orientation >= 0) == outer) {
    return phi_func(alpha, z, ctx);
  }

  // This node lies beyond a turn. Integrate to the turn on the reference branch,
  // then back to the node on the other branch. Both pieces advance in the same direction.
  // An upper PF leg wraps under its contour, a lower PF leg wraps over it.
  bool upper_turn = ctx->ray_map->region == TOK_RAY_CORE ? z >= ctx->zmaxis :
                                                           ctx->ray_map->region == TOK_RAY_PF_LO;
  double turn = upper_turn ? ctx->zmax : ctx->zmin;
  double phase = phi_func(alpha, turn, ctx);
  double other = outer ? ctx->rleft : ctx->rright;
  double leg = integrate_phi_along_psi_contour_memo(
    ctx->geo, ctx->psi, fmin(turn, z), fmax(turn, z), other, false, false, NULL
  );
  double sign = (outer == upper_turn) ? 1.0 : -1.0;
  return phase +
         sign * ctx->geo->theta_orientation * tok_fpol_at_psi(ctx->geo, ctx->psi, NULL) * leg;
}

/**
 * Recover the field-aligned map derivatives from the sampled coordinate and the COCOS 3 field.
 *
 * @param ctx Flux row with the prepared trace that selects the R or Z sweep.
 * @param r Major radius of the regular contour node [m].
 * @param z Vertical coordinate of the node [m].
 * @param dcoord Derivative of the sweep coordinate with respect to computational theta [m/rad],
 *    including the position-map slope.
 * @param dTheta_dtheta Positive slope of the position map in theta.
 * @param deriv Output derivatives of (R, Z, phi) with respect to computational theta at fixed psi and alpha.
 */
static void
tok_trace_derivatives(
  const struct arc_length_ctx *ctx, double r, double z, double dcoord, double dTheta_dtheta,
  double deriv[3]
)
{
  const struct gkyl_tok_geo *geo = ctx->geo;
  double field[2];
  tok_poloidal_tangent(geo, r, z, field);
  double tr = field[0], tz = field[1];
  double scale = dcoord / (ctx->trace_sweep_r ? tr : tz);
  if (!gkyl_is_dfinite(scale) || !(scale > 0)) {
    gkyl_exit("Ordered contour tangent disagrees with the COCOS 3 field.");
  }
  // Node placement is uniform in measured arc, not in the local chord's
  // sweep coordinate. Use that same arc law for the tangent magnitude.
  const struct tok_flux_trace *row = ctx->ray_map && ctx->ray_map->use_row ? &ctx->ray_map->row :
                                                                             ctx->node_trace;
  scale = row->s[row->n - 1] / (row->theta_up - row->theta_lo) * dTheta_dtheta / hypot(tr, tz);
  deriv[0] = tr * scale;
  deriv[1] = tz * scale;
  deriv[2] = scale * tok_fpol_at_psi(geo, ctx->psi, NULL) / r;
}

/**
 * Locate a node on an ordered contour or by arc-length inversion on the full contour.
 *
 * @param inp Block topology and grid parameters used to select the contour branch.
 * @param geo Tokamak geometry supplying the root solver settings and accumulating its evaluation count.
 * @param ctx Current flux row, branch and arc-length integration data.
 * @param on_trace True to sample the prepared contour trace, false to invert the arc length.
 * @param theta Position-mapped poloidal coordinate for the ordered trace [rad].
 * @param arc Target arc length along the full contour for inversion [m].
 * @param rclose Output branch reference radius for arc-length inversion [m].
 * @param r Output major radius when sampling the ordered trace [m].
 * @param dcoord Output derivative of the sweep coordinate with respect to mapped theta on the trace [m/rad].
 * @return Vertical coordinate of the node [m].
 */
static double
tok_node_height(
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, struct arc_length_ctx *ctx,
  bool on_trace, double theta, double arc, double *rclose, double *r, double *dcoord
)
{
  if (on_trace) {
    if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_LO_R) {
      ctx->zmin = ctx->zmin_right;
    } else if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_LO_L) {
      ctx->zmin = ctx->zmin_left;
    } else if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_UP_R) {
      ctx->zmax = ctx->zmax_right;
    } else if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_UP_L) {
      ctx->zmax = ctx->zmax_left;
    }
    if (tok_is_lsn_sol(ctx->ftype)) {
      ctx->right = arc <= ctx->arcL_right;
      ctx->rclose = ctx->right ? ctx->rright : ctx->rleft;
      ctx->zmin = ctx->right ? ctx->zmin_right : ctx->zmin_left;
    }
    double z;
    tok_sample_node_trace(ctx, theta, r, &z, dcoord);
    return z;
  }
  double flo, fhi;
  tok_set_ridders(inp, ctx, ctx->psi, arc, rclose, &flo, &fhi);
  struct gkyl_qr_res res = tok_arc_root(ctx, flo, fhi);
  geo->stat.nroot_cont_calls += res.nevals;
  if (!geo->use_cubics && res.res > ctx->zmin && res.res < ctx->zmax) {
    // Equivalent theta labels can put the same node a few ulps to either side of a Z face.
    // Evaluate that node at the face so its one-sided DG tangent is reproducible.
    double origin = geo->rzgrid.lower[1], dz = geo->rzgrid.dx[1];
    double index = round((res.res - origin) / dz);
    double face = origin + index * dz;
    double tol = 8 * DBL_EPSILON * fmax(fabs(origin), fmax(fabs(res.res), dz));
    if (index > 0 && index < geo->rzgrid.cells[1] && face >= ctx->zmin && face <= ctx->zmax &&
        fabs(res.res - face) <= tol) {
      return face;
    }
  }
  return res.res;
}

/**
 * Select the nearest radial root at a given height and optionally pin a separatrix endpoint.
 *
 * @param geo Tokamak geometry supplying the active flux representation and X-points.
 * @param psi Requested poloidal flux.
 * @param z Vertical coordinate of the node [m].
 * @param rclose Reference radius used to select among radial roots [m].
 * @param pin_xpt True to use the active X-point radius at its exact separatrix flux and height.
 * @param r Output major radius [m].
 * @param tr Output radial component of the unnormalized contour tangent when a radial root is found.
 * @param tz Output vertical component of the same tangent when a radial root is found.
 */
static void
tok_node_radius(
  const struct gkyl_tok_geo *geo, double psi, double z, double rclose, bool pin_xpt, double *r,
  double *tr, double *tz
)
{
  double roots[4], slopes[4], dr[4], dz[4];
  int nr = gkyl_tok_geo_R_psiZ(geo, psi, z, 4, roots, slopes, dr, dz);
  if (nr > 0) {
    *r = choose_closest(rclose, roots, roots, nr);
    *tr = choose_closest(rclose, roots, dr, nr);
    *tz = choose_closest(rclose, roots, dz, nr);
  }
  if (pin_xpt && psi == geo->psisep) {
    const double *rx, *zx;
    int nx = tok_geo_xpts(geo, &rx, &zx);
    for (int k = 0; k < nx; ++k) {
      if (z == zx[k]) {
        *r = rx[k];
        return;
      }
    }
  }
  if (!nr) {
    fprintf(stderr, "Tokamak geometry has no radial root at psi=%.17g, Z=%.17g.\n", psi, z);
    abort();
  }
}

void
gkyl_tok_geo_calc(
  struct gk_geometry *up, struct gkyl_range *nrange, struct gkyl_tok_geo *geo,
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_position_map *position_map
)
{
  if (tok_optional_requested(inp)) {
    struct tok_optional_workspace *work = tok_optional_workspace_new(geo->wall_trial);
    tok_optional_calc(up, nrange, geo, inp, position_map, work);
    tok_optional_workspace_release(work);
    return;
  }
  const double *rxpt, *zxpt;
  const int num_xpts = tok_geo_xpts(geo, &rxpt, &zxpt);
  geo->rleft = inp->rleft;
  geo->rright = inp->rright;

  geo->inexact_roots = inp->inexact_roots;

  geo->rmax = inp->rmax;
  geo->rmin = inp->rmin;

  enum { PSI_IDX, AL_IDX, TH_IDX }; // arrangement of computational coordinates
  enum { X_IDX, Y_IDX, Z_IDX }; // arrangement of cartesian coordinates

  double rclose = inp->rclose;
  double rright = inp->rright;
  double rleft = inp->rleft;

  int nzcells;
  if (geo->use_cubics) {
    nzcells = geo->rzgrid_cubic.cells[1];
  } else {
    nzcells = geo->rzgrid.cells[1];
  }
  double *arc_memo = gkyl_malloc(sizeof(double[nzcells]));
  double *arc_memo_left = gkyl_malloc(sizeof(double[nzcells]));
  double *arc_memo_right = gkyl_malloc(sizeof(double[nzcells]));

  struct arc_length_ctx arc_ctx = {
    .geo = geo,
    .theta_map = tok_block_theta_map(inp, geo->theta_orientation),
    .arc_memo = arc_memo,
    .arc_memo_right = arc_memo_right,
    .arc_memo_left = arc_memo_left,
    .ftype = inp->ftype,
    .zmaxis = geo->zmaxis,
  };
  arc_ctx.ray_map = tok_init_ray_map(inp, geo, position_map);
  struct plate_ctx pctx = {.geo = geo};

  int cidx[3] = {0};
  for (int ia = nrange->lower[AL_IDX]; ia < nrange->lower[AL_IDX] + 1; ++ia) {
    cidx[AL_IDX] = ia;
    double alpha_curr = gk_geometry_node_coord_world(
      up->world_dim, &up->grid, &up->local, &up->global, nrange, 1, ia, up->basis.poly_order, false
    );

    for (int ip = nrange->lower[PSI_IDX]; ip <= nrange->upper[PSI_IDX]; ++ip) {
      double psi_curr = gk_geometry_node_coord_world(
        up->world_dim, &up->grid, &up->local, &up->global, nrange, 0, ip, up->basis.poly_order,
        false
      );

      // Non-uniform psi. Finite differences are calculated in calc_metric.c
      psi_curr = tok_node_flux(&arc_ctx, position_map, psi_curr);

      double arcL_curr;

      // For double null blocks this should set arc_ctx :
      // zmin, zmax, rclose, arcL_tot for all blocks. No left and right
      // For a full core case:
      // also set phi_right and arcL_right
      // For a single null case:
      // also set zmin_left and zmin_right
      tok_find_endpoints(
        inp, geo, &arc_ctx, &pctx, psi_curr, alpha_curr, arc_memo, arc_memo_left, arc_memo_right
      );
      if (!arc_ctx.ray_map) {
        tok_verify_contour_orientation(inp, &arc_ctx);
      }
      bool on_trace = tok_prepare_node_trace(inp, geo, &arc_ctx);

      // At the beginning of each theta loop we need to reset things.
      cidx[PSI_IDX] = ip;
      arcL_curr = 0.0;

      // Set node coordinates.
      for (int it = nrange->lower[TH_IDX]; it <= nrange->upper[TH_IDX]; ++it) {
        int it_delta = 0;

        double theta_curr = gk_geometry_node_coord_world(
          up->world_dim, &up->grid, &up->local, &up->global, nrange, 2, it, up->basis.poly_order,
          false
        );

        // Calculate derivatives using finite difference for ddtheta,
        // as well as transform the computational coordiante to the non-uniform field-aligned value

        // We cannot do non-uniform alpha because we are modeling axisymmetric systems
        // Non-uniform theta
        double Theta_curr;
        position_map->maps[2](0.0, &theta_curr, &Theta_curr, position_map->ctxs[2]);
        theta_curr = tok_contour_theta(&arc_ctx.theta_map, Theta_curr);
        arcL_curr = (geo->theta_orientation * theta_curr + M_PI) / (2 * M_PI / arc_ctx.arcL_tot);

        double r_curr = 0.0, trace_dcoord = 0.0;
        double z_curr = tok_node_height(
          inp, geo, &arc_ctx, on_trace, theta_curr, arcL_curr, &rclose, &r_curr, &trace_dcoord
        );

        bool at_lower = it == nrange->lower[TH_IDX] &&
                        up->local.lower[TH_IDX] == up->global.lower[TH_IDX];
        bool at_upper = it == nrange->upper[TH_IDX] &&
                        up->local.upper[TH_IDX] == up->global.upper[TH_IDX];
        bool at_ref_lower = geo->theta_orientation > 0 ? at_lower : at_upper;
        bool at_ref_upper = geo->theta_orientation > 0 ? at_upper : at_lower;

        if (inp->half_domain) { //Alternative for half domain
          if (!on_trace && psi_curr == geo->psisep) {
            if (at_ref_upper) {
              if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_LO_R ||
                  inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_L ||
                  inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO ||
                  inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID) {
                z_curr = zxpt[0];
              } else if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO ||
                         inp->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID ||
                         inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE) {
                z_curr = zxpt[0];
              }
            }
            if (at_ref_lower) {
              if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_LO_L ||
                  inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_R ||
                  inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID ||
                  inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO) {
                z_curr = zxpt[0];
              } else if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP ||
                         inp->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID ||
                         inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE) {
                z_curr = zxpt[0];
              }
            }
          }
        } else { // For full domain
          if (!on_trace && psi_curr == geo->psisep) {
            if (at_ref_upper) {
              if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_UP_L ||
                  (num_xpts > 1 && inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_R) ||
                  inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID ||
                  inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_UP) {
                z_curr = zxpt[1];
              } else if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_LO_R ||
                         inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_L ||
                         inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_LO ||
                         inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID) {
                z_curr = zxpt[0];
              } else if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO ||
                         inp->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID ||
                         inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE) {
                z_curr = zxpt[0];
              }
            }
            if (at_ref_lower) {
              if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_UP_R ||
                  (num_xpts > 1 && inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_L) ||
                  inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_UP ||
                  inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_MID) {
                z_curr = zxpt[1];
              } else if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_PF_LO_L ||
                         inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_R ||
                         inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_OUT_MID ||
                         inp->ftype == GKYL_GEOMETRY_TOKAMAK_DN_SOL_IN_LO) {
                z_curr = zxpt[0];
              } else if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP ||
                         inp->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_MID ||
                         inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE) {
                z_curr = zxpt[0];
              }
            }
          }
        }

        // Pin only the physical X-point cut, including when the grid is cropped or the flux is reversed.
        if (!on_trace && psi_curr != geo->psisep &&
            tok_at_core_xptcut(inp->ftype, geo->theta_orientation, theta_curr)) {
          z_curr = arc_ctx.zmin;
        }

        double dr_curr = 0, dz_curr = 0;
        if (!on_trace) {
          tok_node_radius(geo, psi_curr, z_curr, rclose, true, &r_curr, &dr_curr, &dz_curr);
        }

        cidx[TH_IDX] = it;
        int lidx = 0;

        double phi_curr = tok_node_phi(alpha_curr, r_curr, z_curr, theta_curr, &arc_ctx);
        double *mc2p_n = gkyl_array_fetch(up->geo_corn.mc2p_nodal, gkyl_range_idx(nrange, cidx));
        double *mc2nu_n =
          gkyl_array_fetch(up->geo_corn.mc2nu_pos_nodal, gkyl_range_idx(nrange, cidx));
        double *bmag_n = gkyl_array_fetch(up->geo_corn.bmag_nodal, gkyl_range_idx(nrange, cidx));

        mc2p_n[X_IDX] = r_curr;
        mc2p_n[Y_IDX] = z_curr;
        mc2p_n[Z_IDX] = phi_curr;
        mc2nu_n[X_IDX] = psi_curr;
        mc2nu_n[Y_IDX] = alpha_curr;
        mc2nu_n[Z_IDX] = Theta_curr;
        bmag_n[0] = tok_bmag_func(r_curr, z_curr, &arc_ctx);
      }
    }
  }

  // Populate other alpha indices by using axisymmetry
  for (int ia = nrange->lower[AL_IDX] + 1; ia <= nrange->upper[AL_IDX]; ++ia) {
    cidx[AL_IDX] = ia;
    double alpha_curr = gk_geometry_node_coord_world(
      up->world_dim, &up->grid, &up->local, &up->global, nrange, 1, ia, up->basis.poly_order, false
    );
    double alpha_donor = gk_geometry_node_coord_world(
      up->world_dim, &up->grid, &up->local, &up->global, nrange, 1, nrange->lower[AL_IDX],
      up->basis.poly_order, false
    );
    double alpha_diff = alpha_curr - alpha_donor;
    for (int ip = nrange->lower[PSI_IDX]; ip <= nrange->upper[PSI_IDX]; ++ip) {
      cidx[PSI_IDX] = ip;
      for (int it = nrange->lower[TH_IDX]; it <= nrange->upper[TH_IDX]; ++it) {
        cidx[TH_IDX] = it;

        double *mc2p_n = gkyl_array_fetch(up->geo_corn.mc2p_nodal, gkyl_range_idx(nrange, cidx));
        double *mc2nu_n =
          gkyl_array_fetch(up->geo_corn.mc2nu_pos_nodal, gkyl_range_idx(nrange, cidx));
        double *bmag_n = gkyl_array_fetch(up->geo_corn.bmag_nodal, gkyl_range_idx(nrange, cidx));

        int donor_cidx[3];
        donor_cidx[AL_IDX] = nrange->lower[AL_IDX];
        donor_cidx[PSI_IDX] = ip;
        donor_cidx[TH_IDX] = it;

        double *donor_mc2p_n =
          gkyl_array_fetch(up->geo_corn.mc2p_nodal, gkyl_range_idx(nrange, donor_cidx));
        double *donor_mc2nu_n =
          gkyl_array_fetch(up->geo_corn.mc2nu_pos_nodal, gkyl_range_idx(nrange, donor_cidx));
        double *donor_bmag_n =
          gkyl_array_fetch(up->geo_corn.bmag_nodal, gkyl_range_idx(nrange, donor_cidx));

        mc2p_n[X_IDX] = donor_mc2p_n[X_IDX];
        mc2p_n[Y_IDX] = donor_mc2p_n[Y_IDX];
        mc2p_n[Z_IDX] = donor_mc2p_n[Z_IDX] + alpha_diff;
        mc2nu_n[X_IDX] = donor_mc2nu_n[X_IDX];
        mc2nu_n[Y_IDX] = donor_mc2nu_n[AL_IDX] + alpha_diff;
        mc2nu_n[Z_IDX] = donor_mc2nu_n[Z_IDX];
        bmag_n[0] = donor_bmag_n[0];
      }
    }
  }

  struct gkyl_nodal_ops *n2m = gkyl_nodal_ops_new(&inp->cbasis, &inp->cgrid, false);
  gkyl_nodal_ops_n2m(
    n2m, &inp->cbasis, &inp->cgrid, nrange, &up->local, 3, up->geo_corn.mc2p_nodal,
    up->geo_corn.mc2p, false
  );
  gkyl_nodal_ops_n2m(
    n2m, &inp->cbasis, &inp->cgrid, nrange, &up->local, 3, up->geo_corn.mc2nu_pos_nodal,
    up->geo_corn.mc2nu_pos, false
  );
  gkyl_nodal_ops_n2m(
    n2m, &inp->cbasis, &inp->cgrid, nrange, &up->local, 1, up->geo_corn.bmag_nodal,
    up->geo_corn.bmag, false
  );
  gkyl_nodal_ops_release(n2m);

  // Need 1/B for LBO collisions, computed weakly.
  gkyl_dg_inv_op_range(&inp->cbasis, 0, up->geo_corn.bmag_inv, 0, up->geo_corn.bmag, &up->local);

  tok_release_node_traces(&arc_ctx);
  gkyl_free(arc_memo);
  gkyl_free(arc_memo_left);
  gkyl_free(arc_memo_right);
}

/**
 * Evaluate the position-map slope using a positive stencil width and ordered grid bounds.
 *
 * @param gpm Position map for the computational grid.
 * @param ix_map Index of the coordinate map to differentiate.
 * @param x Computational coordinate at which to evaluate the slope.
 * @param delta Finite-difference step in that coordinate. Its magnitude sets the stencil width.
 * @param bound_a First computational grid endpoint.
 * @param bound_b Opposite computational grid endpoint, which may be smaller than bound_a.
 * @return Signed derivative of the mapped coordinate with respect to x.
 */
double
tok_position_map_slope(
  const struct gkyl_position_map *gpm, int ix_map, double x, double delta, double bound_a,
  double bound_b
)
{
  return gkyl_position_map_slope(
    gpm, ix_map, x, fabs(delta), fmin(bound_a, bound_b), fmax(bound_a, bound_b)
  );
}

void
gkyl_tok_geo_calc_interior(
  struct gk_geometry *up, struct gkyl_range *nrange, double dzc[3], struct gkyl_tok_geo *geo,
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_position_map *position_map
)
{
  if (tok_optional_requested(inp)) {
    struct tok_optional_workspace *work = tok_optional_workspace_new(geo->wall_trial);
    tok_optional_calc_interior(up, nrange, dzc, geo, inp, position_map, work);
    tok_optional_workspace_release(work);
    return;
  }
  geo->rleft = inp->rleft;
  geo->rright = inp->rright;

  geo->inexact_roots = inp->inexact_roots;

  geo->rmax = inp->rmax;
  geo->rmin = inp->rmin;

  enum { PSI_IDX, AL_IDX, TH_IDX }; // arrangement of computational coordinates
  enum { X_IDX, Y_IDX, Z_IDX }; // arrangement of cartesian coordinates

  double dtheta = inp->cgrid.dx[TH_IDX], dpsi = inp->cgrid.dx[PSI_IDX],
         dalpha = inp->cgrid.dx[AL_IDX];

  // used for finite differences
  double delta_alpha = dalpha * 1e-2;
  double delta_psi = dpsi * 1e-2;
  double delta_theta = dtheta * 1e-2;
  dzc[0] = delta_psi;
  dzc[1] = delta_alpha;
  dzc[2] = delta_theta;
  int modifiers[5] = {0, -1, 1, -2, 2};

  double rclose = inp->rclose;
  double rright = inp->rright;
  double rleft = inp->rleft;

  int nzcells;
  if (geo->use_cubics) {
    nzcells = geo->rzgrid_cubic.cells[1];
  } else {
    nzcells = geo->rzgrid.cells[1];
  }
  double *arc_memo = gkyl_malloc(sizeof(double[nzcells]));
  double *arc_memo_left = gkyl_malloc(sizeof(double[nzcells]));
  double *arc_memo_right = gkyl_malloc(sizeof(double[nzcells]));

  struct arc_length_ctx arc_ctx = {
    .geo = geo,
    .theta_map = tok_block_theta_map(inp, geo->theta_orientation),
    .arc_memo = arc_memo,
    .arc_memo_right = arc_memo_right,
    .arc_memo_left = arc_memo_left,
    .ftype = inp->ftype,
    .zmaxis = geo->zmaxis,
  };
  arc_ctx.ray_map = tok_init_ray_map(inp, geo, position_map);
  struct plate_ctx pctx = {.geo = geo};

  // Temporary array to store nodal q profile.
  struct gkyl_array *qprofile_nodal =
    gkyl_array_new(GKYL_DOUBLE, up->geo_int.bmag_nodal->ncomp, up->geo_int.bmag_nodal->size);

  int cidx[3] = {0};
  for (int ia = nrange->lower[AL_IDX]; ia < nrange->lower[AL_IDX] + 1; ++ia) {
    cidx[AL_IDX] = ia;
    double alpha_curr = gk_geometry_node_coord_world(
      up->world_dim, &up->grid, &up->local, &up->global, nrange, 1, ia, up->basis.poly_order + 1,
      true
    );

    for (int ip = nrange->lower[PSI_IDX]; ip <= nrange->upper[PSI_IDX]; ++ip) {
      int ip_delta_max = 3;
      for (int ip_delta = 0; ip_delta < ip_delta_max; ip_delta++) {
        double psi_curr = gk_geometry_node_coord_world(
                            up->world_dim, &up->grid, &up->local, &up->global, nrange, 0, ip,
                            up->basis.poly_order + 1, true
                          ) +
                          modifiers[ip_delta] * delta_psi;

        // Non-uniform psi. Finite differences are calculated in calc_metric.c
        double Psi_curr = tok_node_flux(&arc_ctx, position_map, psi_curr);
        double dPsi_dpsi = tok_position_map_slope(
          position_map, 0, psi_curr, delta_psi, up->grid.lower[0], up->grid.upper[0]
        );
        psi_curr = Psi_curr;

        double arcL_curr;

        // For double null blocks this should set arc_ctx :
        // zmin, zmax, rclose, arcL_tot for all blocks. No left and right
        // For a full core case:
        // also set phi_right and arcL_right
        // For a single null case:
        // also set zmin_left and zmin_right
        tok_find_endpoints(
          inp, geo, &arc_ctx, &pctx, psi_curr, alpha_curr, arc_memo, arc_memo_left, arc_memo_right
        );
        if (!arc_ctx.ray_map) {
          tok_verify_contour_orientation(inp, &arc_ctx);
        }
        bool on_trace = tok_prepare_node_trace(inp, geo, &arc_ctx);

        // Diagnostic signed safety factor; independent of the theta subdomain.
        double qprofile = ip_delta == 0 ? tok_qprofile_func(&arc_ctx) : 0.0;

        // at the beginning of each theta loop we need to reset things
        cidx[PSI_IDX] = ip;
        arcL_curr = 0.0;

        for (int it = nrange->lower[TH_IDX]; it <= nrange->upper[TH_IDX]; ++it) {
          double theta_curr = gk_geometry_node_coord_world(
            up->world_dim, &up->grid, &up->local, &up->global, nrange, 2, it,
            up->basis.poly_order + 1, true
          );

          // Calculate derivatives using finite difference for ddtheta,
          // as well as transform the computational coordiante to the non-uniform field-aligned value

          // We cannot do non-uniform alpha because we are modeling axisymmetric systems
          // Non-uniform theta
          double Theta_curr;
          position_map->maps[2](0.0, &theta_curr, &Theta_curr, position_map->ctxs[2]);
          double dTheta_dtheta = tok_position_map_slope(
            position_map, 2, theta_curr, delta_theta, up->grid.lower[2], up->grid.upper[2]
          );
          dTheta_dtheta *= arc_ctx.theta_map.slope;
          theta_curr = tok_contour_theta(&arc_ctx.theta_map, Theta_curr);
          arcL_curr = (geo->theta_orientation * theta_curr + M_PI) / (2 * M_PI / arc_ctx.arcL_tot);

          double r_curr = 0.0, trace_dcoord = 0.0;
          double z_curr = tok_node_height(
            inp, geo, &arc_ctx, on_trace, theta_curr, arcL_curr, &rclose, &r_curr, &trace_dcoord
          );

          double dr_curr = 0, dz_curr = 0;
          if (!on_trace) {
            tok_node_radius(
              geo, psi_curr, z_curr, rclose, ip_delta == 0, &r_curr, &dr_curr, &dz_curr
            );
          }

          cidx[TH_IDX] = it;
          int lidx = 0;
          if (ip_delta != 0) {
            lidx = 3 + 3 * (ip_delta - 1);
          }

          double phi_curr = tok_node_phi(alpha_curr, r_curr, z_curr, theta_curr, &arc_ctx);
          double *mc2p_fd_n =
            gkyl_array_fetch(up->geo_int.mc2p_nodal_fd, gkyl_range_idx(nrange, cidx));
          double *ddtheta_n =
            gkyl_array_fetch(up->geo_int.ddtheta_nodal, gkyl_range_idx(nrange, cidx));
          double *ddpsi_n = gkyl_array_fetch(up->geo_int.ddpsi_nodal, gkyl_range_idx(nrange, cidx));
          double *mc2p_n = gkyl_array_fetch(up->geo_int.mc2p_nodal, gkyl_range_idx(nrange, cidx));
          double *bmag_n = gkyl_array_fetch(up->geo_int.bmag_nodal, gkyl_range_idx(nrange, cidx));
          double *curlbhat_n =
            gkyl_array_fetch(up->geo_int.curlbhat_nodal, gkyl_range_idx(nrange, cidx));
          double *qprofile_n = gkyl_array_fetch(qprofile_nodal, gkyl_range_idx(nrange, cidx));

          mc2p_fd_n[lidx + X_IDX] = r_curr;
          mc2p_fd_n[lidx + Y_IDX] = z_curr;
          mc2p_fd_n[lidx + Z_IDX] = phi_curr;

          if (ip_delta == 0) {
            if (on_trace) {
              tok_trace_derivatives(
                &arc_ctx, r_curr, z_curr, trace_dcoord * dTheta_dtheta, dTheta_dtheta, ddtheta_n
              );
            } else {
              tok_contour_derivatives(z_curr, dr_curr, dz_curr, dTheta_dtheta, &arc_ctx, ddtheta_n);
            }
            ddpsi_n[0] = dPsi_dpsi;
            mc2p_n[lidx + X_IDX] = r_curr;
            mc2p_n[lidx + Y_IDX] = z_curr;
            mc2p_n[lidx + Z_IDX] = phi_curr;
            bmag_n[0] = tok_bmag_func(r_curr, z_curr, &arc_ctx);
            qprofile_n[0] = qprofile;
            tok_curlbhat_func(psi_curr, r_curr, z_curr, phi_curr, curlbhat_n, &arc_ctx);
          }
        }
      }
    }
  }

  // Populate other alpha indices by using axisymmetry
  for (int ia = nrange->lower[AL_IDX] + 1; ia <= nrange->upper[AL_IDX]; ++ia) {
    cidx[AL_IDX] = ia;
    double alpha_curr = gk_geometry_node_coord_world(
      up->world_dim, &up->grid, &up->local, &up->global, nrange, 1, ia, up->basis.poly_order + 1,
      true
    );
    double alpha_donor = gk_geometry_node_coord_world(
      up->world_dim, &up->grid, &up->local, &up->global, nrange, 1, nrange->lower[AL_IDX],
      up->basis.poly_order + 1, true
    );
    double alpha_diff = alpha_curr - alpha_donor;
    for (int ip = nrange->lower[PSI_IDX]; ip <= nrange->upper[PSI_IDX]; ++ip) {
      cidx[PSI_IDX] = ip;
      int ip_delta_max = 3;
      for (int ip_delta = 0; ip_delta < ip_delta_max; ip_delta++) {
        double psi_comp = gk_geometry_node_coord_world(
                            up->world_dim, &up->grid, &up->local, &up->global, nrange, 0, ip,
                            up->basis.poly_order + 1, true
                          ) +
                          modifiers[ip_delta] * delta_psi;
        double psi_curr;
        position_map->maps[0](0.0, &psi_comp, &psi_curr, position_map->ctxs[0]);
        for (int it = nrange->lower[TH_IDX]; it <= nrange->upper[TH_IDX]; ++it) {
          cidx[TH_IDX] = it;
          int lidx = 0;
          if (ip_delta != 0) {
            lidx = 3 + 3 * (ip_delta - 1);
          }

          double *mc2p_fd_n =
            gkyl_array_fetch(up->geo_int.mc2p_nodal_fd, gkyl_range_idx(nrange, cidx));
          double *ddtheta_n =
            gkyl_array_fetch(up->geo_int.ddtheta_nodal, gkyl_range_idx(nrange, cidx));
          double *ddpsi_n = gkyl_array_fetch(up->geo_int.ddpsi_nodal, gkyl_range_idx(nrange, cidx));
          double *mc2p_n = gkyl_array_fetch(up->geo_int.mc2p_nodal, gkyl_range_idx(nrange, cidx));
          double *bmag_n = gkyl_array_fetch(up->geo_int.bmag_nodal, gkyl_range_idx(nrange, cidx));
          double *curlbhat_n =
            gkyl_array_fetch(up->geo_int.curlbhat_nodal, gkyl_range_idx(nrange, cidx));

          int donor_cidx[3];
          donor_cidx[AL_IDX] = nrange->lower[AL_IDX];
          donor_cidx[PSI_IDX] = ip;
          donor_cidx[TH_IDX] = it;

          double *donor_mc2p_fd_n =
            gkyl_array_fetch(up->geo_int.mc2p_nodal_fd, gkyl_range_idx(nrange, donor_cidx));
          double *donor_ddtheta_n =
            gkyl_array_fetch(up->geo_int.ddtheta_nodal, gkyl_range_idx(nrange, donor_cidx));
          double *donor_ddpsi_n =
            gkyl_array_fetch(up->geo_int.ddpsi_nodal, gkyl_range_idx(nrange, donor_cidx));
          double *donor_mc2p_n =
            gkyl_array_fetch(up->geo_int.mc2p_nodal, gkyl_range_idx(nrange, donor_cidx));
          double *donor_bmag_n =
            gkyl_array_fetch(up->geo_int.bmag_nodal, gkyl_range_idx(nrange, donor_cidx));
          double *donor_curlbhat_n =
            gkyl_array_fetch(up->geo_int.curlbhat_nodal, gkyl_range_idx(nrange, donor_cidx));

          mc2p_fd_n[lidx + X_IDX] = donor_mc2p_fd_n[lidx + X_IDX];
          mc2p_fd_n[lidx + Y_IDX] = donor_mc2p_fd_n[lidx + Y_IDX];
          mc2p_fd_n[lidx + Z_IDX] = donor_mc2p_fd_n[lidx + Z_IDX] + alpha_diff;
          if (ip_delta == 0) {
            ddtheta_n[0] = donor_ddtheta_n[0];
            ddtheta_n[1] = donor_ddtheta_n[1];
            ddtheta_n[2] = donor_ddtheta_n[2];
            ddpsi_n[0] = donor_ddpsi_n[0];
            mc2p_n[lidx + X_IDX] = donor_mc2p_n[lidx + X_IDX];
            mc2p_n[lidx + Y_IDX] = donor_mc2p_n[lidx + Y_IDX];
            mc2p_n[lidx + Z_IDX] = donor_mc2p_n[lidx + Z_IDX] + alpha_diff;
            bmag_n[0] = donor_bmag_n[0];
            double *qprofile_n = gkyl_array_fetch(qprofile_nodal, gkyl_range_idx(nrange, cidx));
            const double *donor_qprofile_n =
              gkyl_array_cfetch(qprofile_nodal, gkyl_range_idx(nrange, donor_cidx));
            qprofile_n[0] = donor_qprofile_n[0];
            tok_curlbhat_func(
              psi_curr, mc2p_n[lidx + X_IDX], mc2p_n[lidx + Y_IDX], mc2p_n[lidx + Z_IDX],
              curlbhat_n, &arc_ctx
            );
          }
        }
      }
    }
  }

  struct gkyl_nodal_ops *n2m = gkyl_nodal_ops_new(&inp->cbasis, &inp->cgrid, false);
  gkyl_nodal_ops_n2m(
    n2m, &inp->cbasis, &inp->cgrid, nrange, &up->local, 3, up->geo_int.mc2p_nodal, up->geo_int.mc2p,
    true
  );
  gkyl_nodal_ops_n2m(
    n2m, &inp->cbasis, &inp->cgrid, nrange, &up->local, 1, up->geo_int.bmag_nodal, up->geo_int.bmag,
    true
  );
  gkyl_nodal_ops_n2m(
    n2m, &inp->cbasis, &inp->cgrid, nrange, &up->local, 1, qprofile_nodal, up->geo_int.qprofile,
    true
  );
  gkyl_nodal_ops_release(n2m);
  gkyl_array_release(qprofile_nodal);

  tok_release_node_traces(&arc_ctx);
  gkyl_free(arc_memo);
  gkyl_free(arc_memo_left);
  gkyl_free(arc_memo_right);
}

void
gkyl_tok_geo_calc_surface(
  struct gk_geometry *up, int dir, struct gkyl_range *nrange, double dzc[3],
  struct gkyl_tok_geo *geo, struct gkyl_tok_geo_grid_inp *inp,
  struct gkyl_position_map *position_map
)
{
  if (tok_optional_requested(inp)) {
    struct tok_optional_workspace *work = tok_optional_workspace_new(geo->wall_trial);
    tok_optional_calc_surface(up, dir, nrange, dzc, geo, inp, position_map, work);
    tok_optional_workspace_release(work);
    return;
  }
  geo->rleft = inp->rleft;
  geo->rright = inp->rright;

  geo->inexact_roots = inp->inexact_roots;

  geo->rmax = inp->rmax;
  geo->rmin = inp->rmin;

  enum { PSI_IDX, AL_IDX, TH_IDX }; // Arrangement of computational coordinates.
  enum { X_IDX, Y_IDX, Z_IDX }; // Arrangement of cartesian coordinates.

  double dtheta = inp->cgrid.dx[TH_IDX], dpsi = inp->cgrid.dx[PSI_IDX],
         dalpha = inp->cgrid.dx[AL_IDX];

  // Used for finite differences.
  double delta_alpha = dalpha * 1e-2;
  double delta_psi = dpsi * 1e-2;
  double delta_theta = dtheta * 1e-2;
  dzc[0] = delta_psi;
  dzc[1] = delta_alpha;
  dzc[2] = delta_theta;
  int modifiers[5] = {0, -1, 1, -2, 2};

  double rclose = inp->rclose;
  double rright = inp->rright;
  double rleft = inp->rleft;

  int nzcells;
  if (geo->use_cubics) {
    nzcells = geo->rzgrid_cubic.cells[1];
  } else {
    nzcells = geo->rzgrid.cells[1];
  }
  double *arc_memo = gkyl_malloc(sizeof(double[nzcells]));
  double *arc_memo_left = gkyl_malloc(sizeof(double[nzcells]));
  double *arc_memo_right = gkyl_malloc(sizeof(double[nzcells]));

  struct arc_length_ctx arc_ctx = {
    .geo = geo,
    .theta_map = tok_block_theta_map(inp, geo->theta_orientation),
    .arc_memo = arc_memo,
    .arc_memo_right = arc_memo_right,
    .arc_memo_left = arc_memo_left,
    .ftype = inp->ftype,
    .zmaxis = geo->zmaxis,
  };
  arc_ctx.ray_map = tok_init_ray_map(inp, geo, position_map);
  struct plate_ctx pctx = {.geo = geo};

  int cidx[3] = {0};
  for (int ia = nrange->lower[AL_IDX]; ia < nrange->lower[AL_IDX] + 1; ++ia) {
    cidx[AL_IDX] = ia;
    double alpha_curr = gk_geometry_node_coord_world(
      up->world_dim, &up->grid, &up->local, &up->global, nrange, 1, ia,
      dir == 1 ? 1 : up->basis.poly_order + 1, dir != 1
    );

    for (int ip = nrange->lower[PSI_IDX]; ip <= nrange->upper[PSI_IDX]; ++ip) {
      int ip_delta_max = 5;
      for (int ip_delta = 0; ip_delta < ip_delta_max; ip_delta++) {
        if ((ip == nrange->lower[PSI_IDX]) &&
            (up->local.lower[PSI_IDX] == up->global.lower[PSI_IDX]) && dir == 0) {
          if (ip_delta == 1 || ip_delta == 3) {
            continue; // one sided stencils at edge
          }
        } else if ((ip == nrange->upper[PSI_IDX]) &&
                   (up->local.upper[PSI_IDX] == up->global.upper[PSI_IDX]) && dir == 0) {
          if (ip_delta == 2 || ip_delta == 4) {
            continue; // one sided stencils at edge
          }
        } else { // interior
          if (ip_delta == 3 || ip_delta == 4) {
            continue;
          }
        }

        double psi_curr = gk_geometry_node_coord_world(
          up->world_dim, &up->grid, &up->local, &up->global, nrange, 0, ip,
          dir == 0 ? 1 : up->basis.poly_order + 1, dir != 0
        );
        psi_curr += modifiers[ip_delta] * delta_psi;
        // Non-uniform psi. Finite differences are calculated in calc_metric.c
        double Psi_curr = tok_node_flux(&arc_ctx, position_map, psi_curr);
        double dPsi_dpsi = tok_position_map_slope(
          position_map, 0, psi_curr, delta_psi, up->grid.lower[0], up->grid.upper[0]
        );
        psi_curr = Psi_curr;

        double arcL_curr;

        // For double null blocks this should set arc_ctx :
        // zmin, zmax, rclose, arcL_tot for all blocks. No left and right
        // For a full core case:
        // also set phi_right and arcL_right
        // For a single null case:
        // also set zmin_left and zmin_right
        tok_find_endpoints(
          inp, geo, &arc_ctx, &pctx, psi_curr, alpha_curr, arc_memo, arc_memo_left, arc_memo_right
        );
        if (!arc_ctx.ray_map) {
          tok_verify_contour_orientation(inp, &arc_ctx);
        }
        bool on_trace = tok_prepare_node_trace(inp, geo, &arc_ctx);

        // at the beginning of each theta loop we need to reset things
        cidx[PSI_IDX] = ip;
        arcL_curr = 0.0;

        for (int it = nrange->lower[TH_IDX]; it <= nrange->upper[TH_IDX]; ++it) {
          double theta_curr = gk_geometry_node_coord_world(
            up->world_dim, &up->grid, &up->local, &up->global, nrange, 2, it,
            dir == 2 ? 1 : up->basis.poly_order + 1, dir != 2
          );

          // Calculate derivatives using finite difference for ddtheta,
          // as well as transform the computational coordiante to the non-uniform field-aligned value

          // We cannot do non-uniform alpha because we are modeling axisymmetric systems
          // Non-uniform theta
          double Theta_curr;
          position_map->maps[2](0.0, &theta_curr, &Theta_curr, position_map->ctxs[2]);
          double dTheta_dtheta = tok_position_map_slope(
            position_map, 2, theta_curr, delta_theta, up->grid.lower[2], up->grid.upper[2]
          );
          dTheta_dtheta *= arc_ctx.theta_map.slope;
          theta_curr = tok_contour_theta(&arc_ctx.theta_map, Theta_curr);
          arcL_curr = (geo->theta_orientation * theta_curr + M_PI) / (2 * M_PI / arc_ctx.arcL_tot);

          double r_curr = 0.0, trace_dcoord = 0.0;
          double z_curr = tok_node_height(
            inp, geo, &arc_ctx, on_trace, theta_curr, arcL_curr, &rclose, &r_curr, &trace_dcoord
          );

          // Face Gauss nodes and cropped endpoints can share the X-point cut's index without its location.
          if (!on_trace && psi_curr != geo->psisep &&
              tok_at_core_xptcut(inp->ftype, geo->theta_orientation, theta_curr)) {
            z_curr = arc_ctx.zmin;
          }

          double dr_curr = 0, dz_curr = 0;
          if (!on_trace) {
            tok_node_radius(
              geo, psi_curr, z_curr, rclose, ip_delta == 0, &r_curr, &dr_curr, &dz_curr
            );
          }

          cidx[TH_IDX] = it;
          int lidx = 0;
          if (ip_delta != 0) {
            lidx = 3 + 3 * (ip_delta - 1);
          }

          double phi_curr = tok_node_phi(alpha_curr, r_curr, z_curr, theta_curr, &arc_ctx);
          double *mc2p_fd_n =
            gkyl_array_fetch(up->geo_surf[dir].mc2p_nodal_fd, gkyl_range_idx(nrange, cidx));
          double *ddtheta_n =
            gkyl_array_fetch(up->geo_surf[dir].ddtheta_nodal, gkyl_range_idx(nrange, cidx));
          double *ddpsi_n =
            gkyl_array_fetch(up->geo_surf[dir].ddpsi_nodal, gkyl_range_idx(nrange, cidx));
          double *bmag_n =
            gkyl_array_fetch(up->geo_surf[dir].bmag_nodal, gkyl_range_idx(nrange, cidx));
          double *curlbhat_n =
            gkyl_array_fetch(up->geo_surf[dir].curlbhat_nodal, gkyl_range_idx(nrange, cidx));
          double *deltats_n =
            gkyl_array_fetch(up->geo_surf[dir].deltats_nodal, gkyl_range_idx(nrange, cidx));

          mc2p_fd_n[lidx + X_IDX] = r_curr;
          mc2p_fd_n[lidx + Y_IDX] = z_curr;
          mc2p_fd_n[lidx + Z_IDX] = phi_curr;

          if (ip_delta == 0) {
            if (on_trace) {
              tok_trace_derivatives(
                &arc_ctx, r_curr, z_curr, trace_dcoord * dTheta_dtheta, dTheta_dtheta, ddtheta_n
              );
            } else {
              tok_contour_derivatives(z_curr, dr_curr, dz_curr, dTheta_dtheta, &arc_ctx, ddtheta_n);
            }
            ddpsi_n[0] = dPsi_dpsi;
            bmag_n[0] = tok_bmag_func(r_curr, z_curr, &arc_ctx);
            tok_curlbhat_func(psi_curr, r_curr, z_curr, phi_curr, curlbhat_n, &arc_ctx);
            deltats_n[0] = phi_curr - alpha_curr;
          }
        }
      }
    }
  }

  // Populate other alpha indices by using axisymmetry
  for (int ia = nrange->lower[AL_IDX] + 1; ia <= nrange->upper[AL_IDX]; ++ia) {
    cidx[AL_IDX] = ia;
    double alpha_curr = gk_geometry_node_coord_world(
      up->world_dim, &up->grid, &up->local, &up->global, nrange, 1, ia,
      dir == 1 ? 1 : up->basis.poly_order + 1, dir != 1
    );
    double alpha_donor = gk_geometry_node_coord_world(
      up->world_dim, &up->grid, &up->local, &up->global, nrange, 1, nrange->lower[AL_IDX],
      dir == 1 ? 1 : up->basis.poly_order + 1, dir != 1
    );
    double alpha_diff = alpha_curr - alpha_donor;

    for (int ip = nrange->lower[PSI_IDX]; ip <= nrange->upper[PSI_IDX]; ++ip) {
      cidx[PSI_IDX] = ip;
      int ip_delta_max = 5;
      for (int ip_delta = 0; ip_delta < ip_delta_max; ip_delta++) {
        if ((ip == nrange->lower[PSI_IDX]) &&
            (up->local.lower[PSI_IDX] == up->global.lower[PSI_IDX]) && dir == 0) {
          if (ip_delta == 1 || ip_delta == 3) {
            continue; // one sided stencils at edge
          }
        } else if ((ip == nrange->upper[PSI_IDX]) &&
                   (up->local.upper[PSI_IDX] == up->global.upper[PSI_IDX]) && dir == 0) {
          if (ip_delta == 2 || ip_delta == 4) {
            continue; // one sided stencils at edge
          }
        } else { // interior
          if (ip_delta == 3 || ip_delta == 4) {
            continue;
          }
        }
        double psi_comp = gk_geometry_node_coord_world(
          up->world_dim, &up->grid, &up->local, &up->global, nrange, 0, ip,
          dir == 0 ? 1 : up->basis.poly_order + 1, dir != 0
        );
        psi_comp += modifiers[ip_delta] * delta_psi;

        double psi_curr;
        position_map->maps[0](0.0, &psi_comp, &psi_curr, position_map->ctxs[0]);
        for (int it = nrange->lower[TH_IDX]; it <= nrange->upper[TH_IDX]; ++it) {
          cidx[TH_IDX] = it;
          int lidx = 0;
          if (ip_delta != 0) {
            lidx = 3 + 3 * (ip_delta - 1);
          }

          double *mc2p_fd_n =
            gkyl_array_fetch(up->geo_surf[dir].mc2p_nodal_fd, gkyl_range_idx(nrange, cidx));
          double *ddtheta_n =
            gkyl_array_fetch(up->geo_surf[dir].ddtheta_nodal, gkyl_range_idx(nrange, cidx));
          double *ddpsi_n =
            gkyl_array_fetch(up->geo_surf[dir].ddpsi_nodal, gkyl_range_idx(nrange, cidx));
          double *bmag_n =
            gkyl_array_fetch(up->geo_surf[dir].bmag_nodal, gkyl_range_idx(nrange, cidx));
          double *curlbhat_n =
            gkyl_array_fetch(up->geo_surf[dir].curlbhat_nodal, gkyl_range_idx(nrange, cidx));
          double *deltats_n =
            gkyl_array_fetch(up->geo_surf[dir].deltats_nodal, gkyl_range_idx(nrange, cidx));

          int donor_cidx[3];
          donor_cidx[AL_IDX] = nrange->lower[AL_IDX];
          donor_cidx[PSI_IDX] = ip;
          donor_cidx[TH_IDX] = it;

          double *donor_mc2p_fd_n =
            gkyl_array_fetch(up->geo_surf[dir].mc2p_nodal_fd, gkyl_range_idx(nrange, donor_cidx));
          double *donor_ddtheta_n =
            gkyl_array_fetch(up->geo_surf[dir].ddtheta_nodal, gkyl_range_idx(nrange, donor_cidx));
          double *donor_ddpsi_n =
            gkyl_array_fetch(up->geo_surf[dir].ddpsi_nodal, gkyl_range_idx(nrange, donor_cidx));
          double *donor_bmag_n =
            gkyl_array_fetch(up->geo_surf[dir].bmag_nodal, gkyl_range_idx(nrange, donor_cidx));

          mc2p_fd_n[lidx + X_IDX] = donor_mc2p_fd_n[lidx + X_IDX];
          mc2p_fd_n[lidx + Y_IDX] = donor_mc2p_fd_n[lidx + Y_IDX];
          mc2p_fd_n[lidx + Z_IDX] = donor_mc2p_fd_n[lidx + Z_IDX] + alpha_diff;
          if (ip_delta == 0) {
            ddtheta_n[0] = donor_ddtheta_n[0];
            ddtheta_n[1] = donor_ddtheta_n[1];
            ddtheta_n[2] = donor_ddtheta_n[2];
            ddpsi_n[0] = donor_ddpsi_n[0];
            bmag_n[0] = donor_bmag_n[0];
            tok_curlbhat_func(
              psi_curr, mc2p_fd_n[X_IDX], mc2p_fd_n[Y_IDX], mc2p_fd_n[Z_IDX], curlbhat_n, &arc_ctx
            );
            deltats_n[0] = mc2p_fd_n[Z_IDX] - alpha_curr;
          }
        }
      }
    }
  }

  tok_release_node_traces(&arc_ctx);
  gkyl_free(arc_memo);
  gkyl_free(arc_memo_left);
  gkyl_free(arc_memo_right);
}

/**
 * Measure a block on the single-null separatrix through the upper turning point.
 *
 * @param inp Closed core or one of the three lower-single-null SOL blocks.
 * @param geo Equilibrium with the block's radial bounds.
 * @param row Reusable trace storage.
 * @return Block arc length [m], or -1 if the contour cannot be traced.
 */
static double
tok_lsn_sep_arc(
  const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, struct tok_flux_trace *row
)
{
  bool core = inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE;
  const double *rx, *zx;
  int nx = tok_geo_xpts(geo, &rx, &zx);
  if (nx < 1 || (core && nx != 1) || !(zx[0] < geo->zmaxis)) {
    return -1;
  }
  struct arc_length_ctx ctx = {
    .geo = geo,
    .ftype = inp->ftype,
    .psi = geo->psisep,
    .rleft = inp->rleft,
    .rright = inp->rright,
    .zmax = inp->zmax,
  };
  if (!core) {
    struct plate_ctx pctx = {.geo = geo};
    if (!tok_try_set_pf_plates(inp, &ctx, &pctx, ctx.psi, false)) {
      return -1;
    }
  }

  // Start the turning-point search at a known crossing and require the traced branches to meet.
  double rin, rout;
  if (!gkyl_is_dfinite(ctx.zmax) || !(ctx.zmax > geo->zmaxis) ||
      !tok_nearest_contour_crossing(geo, ctx.psi, false, geo->zmaxis, ctx.rright, &rout) ||
      !tok_nearest_contour_crossing(geo, ctx.psi, false, geo->zmaxis, ctx.rleft, &rin) ||
      !(rin < geo->efit->rmaxis && geo->efit->rmaxis < rout)) {
    return -1;
  }
  ctx.zmax = fmin(ctx.zmax, geo->rzgrid.upper[1]);
  find_upper_turning_point(geo, ctx.psi, geo->zmaxis, &ctx.zmax, 0);
  if (!tok_lsn_exact_row(&ctx, row)) {
    return -1;
  }
  double total = row->s[row->n - 1];
  if (core) {
    return total;
  }
  double first = row->s[1], second = row->s[row->n - 2];
  if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_LO) {
    return first;
  }
  if (inp->ftype == GKYL_GEOMETRY_TOKAMAK_LSN_SOL_UP) {
    return total - second;
  }
  return second - first;
}

double
gkyl_tok_geo_separatrix_arc(const struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo)
{
  if (tok_optional_requested(inp)) {
    struct tok_optional_workspace *work = tok_optional_workspace_new(geo->wall_trial);
    double length = tok_optional_separatrix_arc(inp, geo, work);
    tok_optional_workspace_release(work);
    return length;
  }
  bool split_core = inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_R ||
                    inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE_L;
  if (!inp->straight_xpt_ray && !(split_core && inp->straight_core_xpt_ray)) {
    return -1;
  }

  if (!tok_check_xpts(inp, geo, false)) {
    return -1;
  }

  // Reuse the equilibrium arrays while keeping block-specific search bounds and plates local.
  struct gkyl_tok_geo block = *geo;
  block.rmin = inp->rmin;
  block.rmax = inp->rmax;
  block.rleft = inp->rleft;
  block.rright = inp->rright;
  block.inexact_roots = inp->inexact_roots;
  block.plate_spec = inp->plate_spec;
  block.plate_func_lower = inp->plate_func_lower;
  block.plate_func_upper = inp->plate_func_upper;

  struct tok_flux_trace row = {0};
  double arc = -1, extent[2];
  if (tok_dn_sol_segment(inp) >= 0) {
    double lower_fraction;
    arc = tok_sol_sep_arc(inp, &block, &row, extent, &lower_fraction);
  } else if (tok_pf_segment(inp->ftype) >= 0) {
    arc = tok_pf_extent(inp, &block, &row, extent);
  } else if (split_core) {
    arc = tok_split_core_sep_arc(inp, &block, &row, NULL);
  } else if ((!inp->half_domain && inp->ftype == GKYL_GEOMETRY_TOKAMAK_CORE) ||
             (tok_is_lsn_sol(inp->ftype) && inp->ftype != GKYL_GEOMETRY_TOKAMAK_LSN_SOL)) {
    arc = tok_lsn_sep_arc(inp, &block, &row);
  }
  gkyl_free(row.points);
  return gkyl_is_dfinite(arc) && arc > 0 ? arc : -1;
}

void
gkyl_tok_geo_set_extent(
  struct gkyl_tok_geo_grid_inp *inp, struct gkyl_tok_geo *geo, double *theta_lo, double *theta_up
)
{
  if (tok_optional_requested(inp)) {
    struct tok_optional_workspace *work = tok_optional_workspace_new(geo->wall_trial);
    tok_optional_set_extent(inp, geo, theta_lo, theta_up, work);
    // Shared consumers, including compression, need the measured block labels.
    inp->block_theta_lo = *theta_lo;
    inp->block_theta_up = *theta_up;
    tok_optional_workspace_release(work);
    return;
  }
  tok_geo_set_extent(inp, geo, theta_lo, theta_up);
  // Reversing B_p exchanges the computational endpoints of the same physical segment.
  inp->block_theta_lo = *theta_lo;
  inp->block_theta_up = *theta_up;
  double ref_lo = geo->theta_orientation > 0 ? *theta_lo : -*theta_up;
  double ref_hi = geo->theta_orientation > 0 ? *theta_up : -*theta_lo;
  inp->arc_frac_lo = (ref_lo + M_PI) / (2.0 * M_PI);
  inp->arc_frac_hi = (ref_hi + M_PI) / (2.0 * M_PI);
  inp->arc_frac_valid = gkyl_is_dfinite(inp->arc_frac_lo) && gkyl_is_dfinite(inp->arc_frac_hi) &&
                        inp->arc_frac_hi > inp->arc_frac_lo;
}

struct gkyl_tok_geo_stat
gkyl_tok_geo_get_stat(const struct gkyl_tok_geo *geo)
{
  return geo->stat;
}

void
gkyl_tok_geo_release(struct gkyl_tok_geo *geo)
{
  gkyl_array_release(geo->psiRZ);
  gkyl_array_release(geo->psiRZ_cubic);
  if (geo->psi_cell_bounds) {
    gkyl_array_release(geo->psi_cell_bounds);
  }
  if (geo->psi_block_bounds) {
    gkyl_free(geo->psi_block_bounds);
  }
  if (geo->psi_cell_bounds_cubic) {
    gkyl_array_release(geo->psi_cell_bounds_cubic);
    gkyl_free(geo->psi_block_bounds_cubic);
  }
  gkyl_array_release(geo->fpoldg);
  gkyl_array_release(geo->fpolprimedg);
  gkyl_array_release(geo->qdg);
  for (int slot = 0; slot < 2; ++slot) {
    gkyl_free((void *)geo->divertor_wall[slot].segments);
  }
  gkyl_efit_release(geo->efit);
  gkyl_free(geo);
}

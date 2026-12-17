#include <gkyl_efit_priv.h>
#include <float.h>
#include <math.h>
#include <string.h>

static bool newton_raphson_seed(
  struct gkyl_efit *up, const double *coeffs, const double *xinit, double *xsol, bool cubics
);

static inline double
efit_sq(double x)
{
  return x * x;
}

static inline double
efit_dist2(double R0, double Z0, double R1, double Z1)
{
  return efit_sq(R0 - R1) + efit_sq(Z0 - Z1);
}

static inline double
efit_clamp(double x, double lo, double hi)
{
  return x < lo ? lo : (x > hi ? hi : x);
}

/**
 * Test a finite segment, including its endpoints, to coordinate roundoff.
 *
 * @param R Query radius [m].
 * @param Z Query height [m].
 * @param ra First endpoint radius [m].
 * @param za First endpoint height [m].
 * @param rb Second endpoint radius [m].
 * @param zb Second endpoint height [m].
 * @param rtol Radius roundoff allowance [m].
 * @param ztol Height roundoff allowance [m].
 * @return True on the segment, including a zero-length segment.
 */
static bool
efit_on_segment(
  double R, double Z, double ra, double za, double rb, double zb, double rtol, double ztol
)
{
  double dr = rb - ra, dz = zb - za;
  return R >= fmin(ra, rb) - rtol && R <= fmax(ra, rb) + rtol && Z >= fmin(za, zb) - ztol &&
         Z <= fmax(za, zb) + ztol &&
         fabs(dr * (Z - za) - dz * (R - ra)) <= fabs(dr) * ztol + fabs(dz) * rtol;
}

bool
efit_outline_contains(
  int n, const double *r, const double *z, double R, double Z, double rtol, double ztol
)
{
  bool inside = false;
  for (int i = 0, j = n - 1; i < n; j = i++) {
    if ((r[i] != r[j] || z[i] != z[j]) &&
        efit_on_segment(R, Z, r[i], z[i], r[j], z[j], rtol, ztol)) {
      return true;
    }
    if ((z[i] > Z) != (z[j] > Z) && R < r[i] + (Z - z[i]) / (z[j] - z[i]) * (r[j] - r[i])) {
      inside = !inside;
    }
  }
  return inside;
}

const char *
efit_limiter_filter_reason(const struct gkyl_efit *up)
{
  if (up->limiter_status == 0) {
    return "missing_outline";
  }
  if (up->limiter_status < 0) {
    return "malformed_outline";
  }
  if (up->limiter_status != 1 || up->limiter_n < 3 || !up->limiter_R || !up->limiter_Z) {
    return "degenerate_outline";
  }

  // Normalize only an index list: preserve the original vessel and segment IDs.
  const double *r = up->limiter_R, *z = up->limiter_Z;
  int *vertices = gkyl_malloc(up->limiter_n * sizeof(int));
  int n = 0;
  double rscale = 0.0, zscale = 0.0;
  const char *reason = NULL;
  for (int i = 0; i < up->limiter_n; ++i) {
    if (!gkyl_is_dfinite(r[i]) || !gkyl_is_dfinite(z[i])) {
      reason = "nonfinite_outline";
      goto done;
    }
    rscale = fmax(rscale, fabs(r[i]));
    zscale = fmax(zscale, fabs(z[i]));
    if (n == 0 || r[i] != r[vertices[n - 1]] || z[i] != z[vertices[n - 1]]) {
      vertices[n++] = i;
    }
  }
  if (n > 1 && r[vertices[n - 1]] == r[vertices[0]] && z[vertices[n - 1]] == z[vertices[0]]) {
    --n;
  }
  if (n < 3) {
    reason = "degenerate_outline";
    goto done;
  }

  double rtol = 8 * DBL_EPSILON * rscale, ztol = 8 * DBL_EPSILON * zscale;
  double area = 0.0, area_scale = 0.0;
  for (int i = 0; i < n; ++i) {
    int a = vertices[i], b = vertices[(i + 1) % n], c = vertices[(i + 2) % n];
    // Adjacent edges may meet, but must not retrace each other.
    if (efit_on_segment(r[c], z[c], r[a], z[a], r[b], z[b], rtol, ztol) ||
        efit_on_segment(r[a], z[a], r[b], z[b], r[c], z[c], rtol, ztol)) {
      reason = "self_intersecting_outline";
      goto done;
    }
    // Use a local origin so a translation does not cause area cancellation.
    double cross = (r[a] - r[vertices[0]]) * (z[b] - z[vertices[0]]) -
                   (r[b] - r[vertices[0]]) * (z[a] - z[vertices[0]]);
    area += cross;
    area_scale += fabs(cross);
    for (int j = i + 2; j < n; ++j) {
      if (i == 0 && j == n - 1) {
        continue;
      }
      int c = vertices[j], d = vertices[(j + 1) % n];
      double ac = (r[b] - r[a]) * (z[c] - z[a]) - (z[b] - z[a]) * (r[c] - r[a]);
      double ad = (r[b] - r[a]) * (z[d] - z[a]) - (z[b] - z[a]) * (r[d] - r[a]);
      double ca = (r[d] - r[c]) * (z[a] - z[c]) - (z[d] - z[c]) * (r[a] - r[c]);
      double cb = (r[d] - r[c]) * (z[b] - z[c]) - (z[d] - z[c]) * (r[b] - r[c]);
      // Nonadjacent crossings, touches and overlaps all make the outline nonsimple.
      if (((ac > 0 && ad < 0) || (ac < 0 && ad > 0)) &&
          ((ca > 0 && cb < 0) || (ca < 0 && cb > 0))) {
        reason = "self_intersecting_outline";
        goto done;
      }
      if (efit_on_segment(r[c], z[c], r[a], z[a], r[b], z[b], rtol, ztol) ||
          efit_on_segment(r[d], z[d], r[a], z[a], r[b], z[b], rtol, ztol) ||
          efit_on_segment(r[a], z[a], r[c], z[c], r[d], z[d], rtol, ztol) ||
          efit_on_segment(r[b], z[b], r[c], z[c], r[d], z[d], rtol, ztol)) {
        reason = "self_intersecting_outline";
        goto done;
      }
    }
  }
  if (!gkyl_is_dfinite(area) || fabs(area) <= 16 * DBL_EPSILON * area_scale) {
    reason = "degenerate_outline";
  }

done:
  gkyl_free(vertices);
  return reason;
}

// Check the reflected-pair and optional outline constraints before ranking candidates.
static bool
efit_xpt_in_bounds(const struct gkyl_efit *up, double R, double Z)
{
  if (up->reflect && fabs(Z) <= 8 * DBL_EPSILON * up->zdim) {
    return false;
  }

  double rtol = 8 * DBL_EPSILON * fmax(fabs(up->rmin), fabs(up->rmax));
  double ztol = 8 * DBL_EPSILON * fmax(fabs(up->zmin), fabs(up->zmax));
  // Both reflected candidates originate in the oriented lower source half.
  double source_Z = up->reflect ? -fabs(Z) : Z;
  if (up->limiter_xpt_filter &&
      !efit_outline_contains(up->limiter_n, up->limiter_R, up->limiter_Z, R, source_Z, rtol, ztol)) {
    return false;
  }

  if (up->xpt_bound_n <= 0 || !up->xpt_bound_R || !up->xpt_bound_Z) {
    return true;
  }
  if (up->xpt_bound_n < 3) {
    return false;
  }
  // Preserve the existing lower-half convention of the explicit search polygon.
  return efit_outline_contains(
    up->xpt_bound_n, up->xpt_bound_R, up->xpt_bound_Z, R, -fabs(Z), rtol, ztol
  );
}

// Evaluate psi from the quadratic DG representation at (R,Z).  This mirrors
// tok_eval_psi_rz()'s use_cubics==false branch exactly -- same cell lookup, same
// clamping, same logical coordinates -- so a psisep produced here is bit-identical
// to what the geometry code will later evaluate at the same point.
static double
efit_eval_psi_quad(const struct gkyl_efit *up, double R, double Z)
{
  int rzidx[2];
  rzidx[0] = fmin(
    up->rzlocal.lower[0] + (int)floor((R - up->rzgrid.lower[0]) / up->rzgrid.dx[0]),
    up->rzlocal.upper[0]
  );
  rzidx[1] = fmin(
    up->rzlocal.lower[1] + (int)floor((Z - up->rzgrid.lower[1]) / up->rzgrid.dx[1]),
    up->rzlocal.upper[1]
  );
  rzidx[0] = fmax(rzidx[0], up->rzlocal.lower[0]);
  rzidx[1] = fmax(rzidx[1], up->rzlocal.lower[1]);

  long loc = gkyl_range_idx(&up->rzlocal, rzidx);
  const double *coeffs = gkyl_array_cfetch(up->psizr, loc);
  double xc[2], xy[2];
  gkyl_rect_grid_cell_center(&up->rzgrid, rzidx, xc);
  xy[0] = (R - xc[0]) / (0.5 * up->rzgrid.dx[0]);
  xy[1] = (Z - xc[1]) / (0.5 * up->rzgrid.dx[1]);
  return up->rzbasis.eval_expand(xy, coeffs);
}

/**
 * Evaluate one diagonal entry of the flux Hessian in a tensor P2 reference cell.
 *
 * @param dir Reference direction (0 for R, 1 for Z).
 * @param z Reference coordinates of the evaluation point.
 * @param f Modal flux coefficients.
 * @return Second derivative along dir.
 */
static double
eval_laplacian_expand_2d_tensor_p2(int dir, const double *z, const double *f)
{
  const double z0 = z[0];
  const double z1 = z[1];
  if (dir == 0) {
    return 11.25 * f[8] * z1 * z1 + 5.809475019311125 * f[6] * z1 - 3.75 * f[8] +
           3.354101966249685 * f[4];
  }
  if (dir == 1) {
    return 11.25 * f[8] * z0 * z0 + 5.809475019311125 * f[7] * z0 - 3.75 * f[8] +
           3.354101966249685 * f[5];
  }

  return 0.0; // can't happen, suppresses warning
}

/**
 * Evaluate the off-diagonal entry of the flux Hessian in a tensor P2 reference cell.
 *
 * @param z Reference coordinates of the evaluation point.
 * @param f Modal flux coefficients.
 * @return Mixed second derivative with respect to the two reference coordinates.
 */
static double
eval_mixedpartial_expand_2d_tensor_p2(const double *z, const double *f)
{
  const double z0 = z[0];
  const double z1 = z[1];
  return 22.5 * f[8] * z0 * z1 + 5.809475019311125 * f[7] * z1 + 5.809475019311125 * f[6] * z0 +
         1.5 * f[3];
}

// Return the Hessian determinant in reference coordinates. Its sign is invariant
// under the diagonal scaling from a reference cell to physical (R,Z).
static double
efit_flux_hessian(
  const struct gkyl_efit *up, const double *coeffs, const double *x, bool cubics, double hess[2][2]
)
{
  if (cubics) {
    hess[0][0] = up->evf->eval_cubic_laplacian(0, x, coeffs);
    hess[0][1] = up->evf->eval_cubic_mixedpartial(x, coeffs);
    hess[1][1] = up->evf->eval_cubic_laplacian(1, x, coeffs);
  } else if (up->rzbasis.poly_order == 1) {
    // A bilinear cell has only a mixed second derivative.
    hess[0][0] = hess[1][1] = 0.0;
    hess[0][1] = 1.5 * coeffs[3];
  } else {
    hess[0][0] = eval_laplacian_expand_2d_tensor_p2(0, x, coeffs);
    hess[0][1] = eval_mixedpartial_expand_2d_tensor_p2(x, coeffs);
    hess[1][1] = eval_laplacian_expand_2d_tensor_p2(1, x, coeffs);
  }
  hess[1][0] = hess[0][1];
  return hess[0][0] * hess[1][1] - hess[0][1] * hess[1][0];
}

/**
 * Estimate reference-gradient roundoff from the local modal flux scale.
 * Include the constant mode because a flux offset can leak into higher modes
 * during reconstruction. Reference derivatives of the tensor modes reach 21 at P3.
 *
 * @param coeffs Modal flux coefficients in one cell.
 * @param num_basis Number of modal coefficients.
 * @return Estimated absolute error in each reference-gradient component.
 */
static double
efit_grad_roundoff(const double *coeffs, int num_basis)
{
  double flux_scale = 0.0;
  for (int k = 0; k < num_basis; ++k) {
    flux_scale += fabs(coeffs[k]);
  }
  return 32 * DBL_EPSILON * flux_scale;
}

/**
 * Check whether a converged cubic root lies in the reference cell, accounting
 * for reconstruction roundoff at shared faces and vertices.
 *
 * @param up EFIT equilibrium.
 * @param coeffs Cubic modal flux coefficients.
 * @param x Newton root in reference coordinates, snapped to the cell on success if outside.
 * @return True for an interior root or a boundary point consistent with stationarity.
 */
static bool
efit_cubic_root_in_cell(const struct gkyl_efit *up, const double *coeffs, double *x)
{
  if (fabs(x[0]) <= 1.0 && fabs(x[1]) <= 1.0) {
    return true;
  }
  // Keep the Hessian estimate local even for an ill-conditioned root. At this
  // displacement the squared reference-coordinate correction is at most epsilon.
  const double limit = 1.0 + sqrt(DBL_EPSILON);
  if (!(fabs(x[0]) <= limit && fabs(x[1]) <= limit)) {
    return false;
  }

  double face[] = {efit_clamp(x[0], -1.0, 1.0), efit_clamp(x[1], -1.0, 1.0)};
  double hess[2][2];
  double det = efit_flux_hessian(up, coeffs, face, true, hess);
  if (!(det < 0.0)) {
    return false;
  }
  const struct gkyl_basis *basis = &up->rzbasis_cubic;
  double grad_error = efit_grad_roundoff(coeffs, basis->num_basis);
  for (int d = 0; d < 2; ++d) {
    // The absolute row sum of the inverse Hessian maps gradient error to
    // position error in this direction. Also test the actual gradient at the face.
    double inv_row = (fabs(hess[1 - d][1 - d]) + fabs(hess[0][1])) / fabs(det);
    if (!(fabs(x[d] - face[d]) <= 8 * DBL_EPSILON + grad_error * inv_row &&
          fabs(basis->eval_grad_expand(d, face, coeffs)) <= grad_error)) {
      return false;
    }
  }
  x[0] = face[0];
  x[1] = face[1];
  return true;
}

/**
 * Classify a stationary point by its Hessian and check whether reflection
 * would give it a numerically distinguishable partner.
 *
 * @param up EFIT equilibrium.
 * @param coeffs Modal flux coefficients in the candidate cell.
 * @param x Reference coordinates of the stationary point.
 * @param iz Vertical cell index on the selected grid.
 * @param cubics True for cubic flux, false for DG flux.
 * @return True for a saddle that passes the reflection-plane check when applicable.
 */
static bool
efit_is_resolved_saddle(
  const struct gkyl_efit *up, const double *coeffs, const double *x, int iz, bool cubics
)
{
  double hess[2][2];
  double det = efit_flux_hessian(up, coeffs, x, cubics, hess);
  if (!(det < 0.0)) {
    return false;
  }
  if (!up->reflect) {
    return true;
  }

  // The reflected box is centered at Z=0. Express distance in reference coordinates
  // so the cell center and the Newton solution use the same units as the Hessian.
  int nz = cubics ? up->rzgrid_cubic.cells[1] : up->rzgrid.cells[1];
  int zcenter_ref = 2 * iz - 1 - nz;
  if (zcenter_ref < -1 || zcenter_ref > 1) {
    return true; // This cell does not touch the reflection plane.
  }

  // The Z row of the inverse Hessian converts gradient roundoff into
  // uncertainty in the vertical location of the root.
  int num_basis = cubics ? up->rzbasis_cubic.num_basis : up->rzbasis.num_basis;
  double grad_error = efit_grad_roundoff(coeffs, num_basis);
  double z_error = grad_error * (fabs(hess[0][0]) + fabs(hess[0][1])) / fabs(det);
  return fabs(zcenter_ref + x[1]) > z_error;
}

static void
print_result(int n, double x[], double dx[], double errx, double errf, int niter)
{
  double x0 = x[0];
  double y0 = x[1];
  if (x0 >= -1 && x0 <= 1 && y0 >= -1 && y0 <= 1) {
    printf("x = ");
    for (int i = 0; i < n; i++) {
      printf(" %g ", x[i]);
    }
    printf("\n");
    printf("dx = ");
    for (int i = 0; i < n; i++) {
      printf("= %g ", dx[i]);
    }
    printf("\n");
    printf("errx = %g\n", errx);
    printf("errf = %g\n", errf);
  }
}

bool
newton_raphson(struct gkyl_efit *up, const double *coeffs, double *xsol, bool cubics)
{
  return newton_raphson_seed(up, coeffs, (double[2]){0.0, 0.0}, xsol, cubics);
}

/**
 * Solve for a zero of the local flux gradient starting at the supplied seed.
 *
 * @param up EFIT equilibrium.
 * @param coeffs Modal flux coefficients in the candidate cell.
 * @param xinit Initial guess in reference coordinates.
 * @param xsol On success, stationary point in reference coordinates, possibly outside the cell.
 * @param cubics True for cubic flux, false for DG flux.
 * @return True when the gradient norm or Newton step meets its tolerance.
 */
static bool
newton_raphson_seed(
  struct gkyl_efit *up, const double *coeffs, const double *xinit, double *xsol, bool cubics
)
{
  int n = 2;
  double x[2] = {xinit[0], xinit[1]};
  double dx[2] = {0.0, 0.0};
  double fjac[2][2];
  double fjac_inv[2][2];
  double fvec[2];
  double p[2];
  int ntrial = 100;
  double errx = 0.0;
  double errf = 0.0;
  for (int i = 0; i < n; i++) {
    xsol[i] = 0.0;
  }

  const struct gkyl_basis *basis = cubics ? &up->rzbasis_cubic : &up->rzbasis;
  for (int niter = 0; niter < ntrial; niter++) {
    for (int i = 0; i < n; i++) {
      fvec[i] = basis->eval_grad_expand(i, x, coeffs);
    }
    errf = 0.0;
    for (int i = 0; i < n; i++) {
      errf += fvec[i] * fvec[i];
    }
    errf = sqrt(errf);
    if (errf <= 1e-18) {
      for (int i = 0; i < n; i++) {
        xsol[i] = x[i];
      }
      return true;
    }
    for (int i = 0; i < n; i++) {
      p[i] = -fvec[i];
    }

    // The Hessian is the Jacobian of the flux gradient. Solve H dx = -grad(psi).
    double det = efit_flux_hessian(up, coeffs, x, cubics, fjac);
    if (det == 0.0) {
      return false;
    }
    fjac_inv[0][0] = fjac[1][1] / det;
    fjac_inv[1][1] = fjac[0][0] / det;
    fjac_inv[0][1] = -fjac[0][1] / det;
    fjac_inv[1][0] = -fjac[1][0] / det;

    dx[0] = fjac_inv[0][0] * p[0] + fjac_inv[0][1] * p[1];
    dx[1] = fjac_inv[1][0] * p[0] + fjac_inv[1][1] * p[1];

    errx = 0.0;
    for (int i = 0; i < n; i++) {
      errx += fabs(dx[i]);
      x[i] += dx[i];
    }

    // At a stationary point, roundoff can leave a step of a few epsilons in reference coordinates.
    if (errx <= 8 * DBL_EPSILON) {
      for (int i = 0; i < n; i++) {
        xsol[i] = x[i];
      }
      return true;
    }
  }
  return false;
}

/**
 * Check the search bounds and, where mirroring can alter the flux stencil,
 * look for a nearby saddle in the original flux on the retained side.
 *
 * @param up EFIT equilibrium.
 * @param source Original cubic flux near the reflection plane. May be NULL for unreflected input.
 * @param R Candidate radius in meters.
 * @param Z Candidate height in meters on the equilibrium grid.
 * @return True if the candidate can enter the X-point ranking.
 */
static bool
efit_xpt_is_admissible(
  struct gkyl_efit *up, const struct efit_source_strip *source, double R, double Z
)
{
  if (!efit_xpt_in_bounds(up, R, Z)) {
    return false;
  }
  const struct gkyl_rect_grid *grid = &up->rzgrid_cubic;
  // Only cells whose derivative stencil touches a replaced node can acquire
  // a saddle from the mirror. For even node counts the plane bisects a cell.
  if (!up->reflect || fabs(Z) > (up->nz % 2 ? 1.0 : 1.5) * grid->dx[1]) {
    return true;
  }

  // Both members of a pair come from the retained (oriented lower) half.
  // Seed the source solve at the reflected candidate. Allow it to cross a cell
  // face, but require a saddle on the same half within one nodal spacing.
  double point[] = {R, -fabs(Z)};
  int cell[2];
  gkyl_rect_grid_coord_idx(grid, point, cell);
  for (int ir = cell[0] - 1; ir <= cell[0] + 1; ++ir) {
    for (int iz = cell[1] - 1; iz <= cell[1] + 1; ++iz) {
      int idx[] = {ir, iz};
      if (!gkyl_range_contains_idx(&source->cells, idx)) {
        continue;
      }
      const double *psi = gkyl_array_cfetch(source->flux, gkyl_range_idx(&source->cells, idx));
      double xc[2], seed[2], root[2];
      gkyl_rect_grid_cell_center(grid, idx, xc);
      for (int d = 0; d < 2; ++d) {
        seed[d] = efit_clamp(2.0 * (point[d] - xc[d]) / grid->dx[d], -1.0, 1.0);
      }
      if (!newton_raphson_seed(up, psi, seed, root, true) ||
          !efit_cubic_root_in_cell(up, psi, root) ||
          !efit_is_resolved_saddle(up, psi, root, iz, true)) {
        continue;
      }
      double r = xc[0] + 0.5 * grid->dx[0] * root[0];
      double z = xc[1] + 0.5 * grid->dx[1] * root[1];
      if (z < 0.0 && fabs(r - R) <= grid->dx[0] && fabs(z - point[1]) <= grid->dx[1] &&
          efit_xpt_in_bounds(up, r, z)) {
        return true;
      }
    }
  }
  return false;
}

/**
 * Search a 5-by-5 neighborhood of DG cells around a cubic X-point. Prefer
 * candidates inside their own cell, then rank by distance to the target.
 *
 * @param up EFIT equilibrium.
 * @param source Original cubic flux near the reflection plane. May be NULL for unreflected input.
 * @param Rtar Target radius in meters.
 * @param Ztar Target height in meters.
 * @param Rout Selected radius in meters on success.
 * @param Zout Selected height in meters on success.
 * @param psiout DG flux at the selected point on success.
 * @param metric_out Squared distance to the target in square meters on success.
 * @return True if the neighborhood contains an admissible candidate.
 */
static bool
find_quadratic_xpt_near_target(
  gkyl_efit *up, const struct efit_source_strip *source, double Rtar, double Ztar, double *Rout,
  double *Zout, double *psiout, double *metric_out
)
{
  // A true X-point often sits within rounding of a cell interface, in which case the
  // piecewise-quadratic patch on *each* side places the critical point just outside
  // itself (e.g. z=+1.026 from one cell, z=-1.101 from its neighbour).  With a
  // rejection tolerance of 1e-10 every candidate is thrown away and the caller falls
  // through to a global scan that picks a spurious saddle several cells away.  Accept
  // solutions slightly outside the reference cell and let the distance-to-target
  // metric below choose; the clamp keeps the evaluation point inside the cell.
  const double eps_ref = 0.25;

  double point[2] = {Rtar, Ztar};
  bool pick_lower[2] = {true, true};
  int base_idx[2] = {0, 0};
  gkyl_rect_grid_find_cell(&up->rzgrid, point, pick_lower, (int[2]){-1, -1}, base_idx);

  // Two selections are tracked at once: bd_* is the historical nearest-to-target
  // rule and bu_* additionally outranks clamped candidates. bu_* is returned;
  // bd_* is kept to report every equilibrium where the two disagree.
  bool found = false;
  bool bd_clamped = false, bu_clamped = false;
  double bd_m = DBL_MAX, bu_m = DBL_MAX;
  double bd_R = 0.0, bd_Z = 0.0, bd_psi = DBL_MAX;
  double bu_R = 0.0, bu_Z = 0.0, bu_psi = DBL_MAX;

  for (int dR = -2; dR <= 2; dR++) {
    for (int dZ = -2; dZ <= 2; dZ++) {
      int idx[2] = {base_idx[0] + dR, base_idx[1] + dZ};
      if (!gkyl_range_contains_idx(&up->rzlocal, idx)) {
        continue;
      }

      const double *psi = gkyl_array_cfetch(up->psizr, gkyl_range_idx(&up->rzlocal, idx));

      double xc[2];
      gkyl_rect_grid_cell_center(&up->rzgrid, idx, xc);

      // Start Newton's iteration inside each cell, toward the cubic target.
      double xinit[2] = {
        2.0 * (Rtar - xc[0]) / up->rzgrid.dx[0], 2.0 * (Ztar - xc[1]) / up->rzgrid.dx[1]
      };
      xinit[0] = efit_clamp(xinit[0], -0.9, 0.9);
      xinit[1] = efit_clamp(xinit[1], -0.9, 0.9);

      double xsol[2];
      bool status = newton_raphson_seed(up, psi, xinit, xsol, false);
      double xr = xsol[0];
      double zr = xsol[1];
      if (!(status && xr >= -1.0 - eps_ref && xr <= 1.0 + eps_ref && zr >= -1.0 - eps_ref &&
            zr <= 1.0 + eps_ref && efit_is_resolved_saddle(up, psi, xsol, idx[1], false))) {
        continue;
      }

      // Whether this candidate had to be pulled onto its cell boundary.  A
      // clamped candidate is a critical point of no polynomial at all: it is
      // the point on the face nearest one patch's critical point, and grad psi
      // there is not small.  Measured on 204502, whose selected X point sits
      // exactly on Z = -7*dZ = -0.9625 with |grad psi| = 4.4e-3, while a
      // genuine interior saddle of the neighbouring patch (|grad psi| = 2.6e-5,
      // Hessian eigenvalues -0.46/+0.18) sits 16.3 mm away at (0.703675,-0.947)
      // and loses only because it is further from the cubic target.
      bool clamped = (xr < -1.0 || xr > 1.0 || zr < -1.0 || zr > 1.0);

      xr = efit_clamp(xr, -1.0, 1.0);
      zr = efit_clamp(zr, -1.0, 1.0);
      double R0 = up->rzgrid.dx[0] * xr / 2.0 + xc[0];
      double Z0 = up->rzgrid.dx[1] * zr / 2.0 + xc[1];
      if (!efit_xpt_is_admissible(up, source, R0, Z0)) {
        continue;
      }
      // Evaluate through the same lookup the geometry uses, so psi(Rxpt,Zxpt)==psisep
      // holds exactly even when the clamp puts (R0,Z0) on a cell interface and the
      // floor() lookup resolves to the neighbouring cell.
      double psi0 = efit_eval_psi_quad(up, R0, Z0);
      double m = efit_dist2(R0, Z0, Rtar, Ztar);

      if (!found || m < bd_m) {
        bd_m = m;
        bd_R = R0;
        bd_Z = Z0;
        bd_psi = psi0;
        bd_clamped = clamped;
      }
      // Rank unclamped candidates ahead of clamped ones, and only fall back to
      // distance within the same class.  Where the X point genuinely straddles
      // a cell interface -- the case eps_ref above was widened for -- every
      // candidate is clamped and this is exactly the old distance rule.
      if (!found || (clamped != bu_clamped ? !clamped : m < bu_m)) {
        bu_m = m;
        bu_R = R0;
        bu_Z = Z0;
        bu_psi = psi0;
        bu_clamped = clamped;
      }
      found = true;
    }
  }

  if (found) {
    // A genuine critical point interior to its own cell is preferred over one
    // that had to be clamped onto a cell face. The distance-only pick is
    // reported where it differs.
    if (bd_R != bu_R || bd_Z != bu_Z) {
      if (up->is_verbose) {
        fprintf(
          stderr,
          "EFIT_XPT_CLAMP_PREF target=(%.17g,%.17g) "
          "dist_pick=(%.17g,%.17g) dist_clamped=%d dist_psi=%.17g "
          "unclamped_pick=(%.17g,%.17g) unclamped_psi=%.17g "
          "separation=%.17g dpsi=%.17g active=unclamped\n",
          Rtar, Ztar, bd_R, bd_Z, (int)bd_clamped, bd_psi, bu_R, bu_Z, bu_psi,
          sqrt(efit_dist2(bd_R, bd_Z, bu_R, bu_Z)), bu_psi - bd_psi
        );
      }
    }

    *Rout = bu_R;
    *Zout = bu_Z;
    *psiout = bu_psi;
    *metric_out = bu_m;
  }
  return found;
}

int
find_xpts(
  gkyl_efit *up, const struct efit_source_strip *source, int num_cubic_xpts,
  const double *Rxpt_cubic, const double *Zxpt_cubic, double *Rxpt, double *Zxpt
)
{
  up->xpt_diag_quadratic_found = false;
  up->xpt_diag_fallback_to_cubic = false;
  up->xpt_diag_quad_R = 0.0;
  up->xpt_diag_quad_Z = 0.0;
  up->xpt_diag_quad_psi = DBL_MAX;
  up->xpt_diag_quad_dist_cell = DBL_MAX;

  bool have_cubic = num_cubic_xpts > 0;
  double Rtarget_top = 0.0, Ztarget_top = 0.0;
  double Rtarget_bot = 0.0, Ztarget_bot = 0.0;

  if (have_cubic) {
    Rtarget_top = Rxpt_cubic[0];
    Ztarget_top = up->reflect ? fabs(Zxpt_cubic[0]) : Zxpt_cubic[0];
    Rtarget_bot = Rtarget_top;
    Ztarget_bot = -Ztarget_top;
  }

  bool found_any = false;
  bool found_top = false, found_bot = false;
  double Rbest = 0.0, Zbest = 0.0, psibest = DBL_MAX, metric_best = DBL_MAX;
  double Rtop = 0.0, Ztop = 0.0, psitop = DBL_MAX, metric_top = DBL_MAX;
  double Rbot = 0.0, Zbot = 0.0, psibot = DBL_MAX, metric_bot = DBL_MAX;

  if (have_cubic) {
    if (up->reflect) {
      found_top = find_quadratic_xpt_near_target(
        up, source, Rtarget_top, Ztarget_top, &Rtop, &Ztop, &psitop, &metric_top
      );
      found_bot = find_quadratic_xpt_near_target(
        up, source, Rtarget_bot, Ztarget_bot, &Rbot, &Zbot, &psibot, &metric_bot
      );
      found_any = found_top || found_bot;
    } else {
      found_any = find_quadratic_xpt_near_target(
        up, source, Rtarget_top, Ztarget_top, &Rbest, &Zbest, &psibest, &metric_best
      );
    }
  }

  if (!found_any) {
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &up->rzlocal);
    while (gkyl_range_iter_next(&iter)) {
      const double *psi = gkyl_array_cfetch(up->psizr, gkyl_range_idx(&up->rzlocal, iter.idx));
      double xsol[2];
      bool status = newton_raphson(up, psi, xsol, false);
      double x0 = xsol[0];
      double y0 = xsol[1];
      if (!(status && x0 >= -1 && x0 <= 1 && y0 >= -1 && y0 <= 1 &&
            efit_is_resolved_saddle(up, psi, xsol, iter.idx[1], false))) {
        continue;
      }

      double psi0 = up->rzbasis.eval_expand(xsol, psi);
      double xc[2];
      gkyl_rect_grid_cell_center(&up->rzgrid, iter.idx, xc);
      double R0 = up->rzgrid.dx[0] * x0 / 2.0 + xc[0];
      double Z0 = up->rzgrid.dx[1] * y0 / 2.0 + xc[1];
      if (!efit_xpt_is_admissible(up, source, R0, Z0)) {
        continue;
      }

      double metric = fabs(psi0 - up->sibry);
      if (have_cubic) {
        if (up->reflect) {
          metric = Z0 >= 0.0 ? efit_dist2(R0, Z0, Rtarget_top, Ztarget_top) :
                               efit_dist2(R0, Z0, Rtarget_bot, Ztarget_bot);
        } else {
          metric = efit_dist2(R0, Z0, Rtarget_top, Ztarget_top);
        }
      }

      found_any = true;
      if (!up->reflect) {
        if (metric < metric_best) {
          Rbest = R0;
          Zbest = Z0;
          psibest = psi0;
          metric_best = metric;
        }
      } else if (Z0 >= 0.0) {
        if (metric < metric_top) {
          Rtop = R0;
          Ztop = Z0;
          psitop = psi0;
          metric_top = metric;
          found_top = true;
        }
      } else {
        if (metric < metric_bot) {
          Rbot = R0;
          Zbot = Z0;
          psibot = psi0;
          metric_bot = metric;
          found_bot = true;
        }
      }
    }
  }

  // The quadratic representation can have no critical point inside the vessel even
  // when the cubic one does (the two reps resolve a shallow saddle differently).
  // Rather than report no X-point at all -- which leaves Rxpt/Zxpt unwritten for
  // callers to read -- fall back to the in-bounds cubic location, taking psi through
  // the same lookup the geometry uses so psi(Rxpt,Zxpt)==psisep still holds.
  if (!found_any && have_cubic && efit_xpt_is_admissible(up, source, Rtarget_top, Ztarget_top)) {
    up->xpt_diag_fallback_to_cubic = true;
    Rxpt[0] = Rtarget_top;
    Zxpt[0] = up->reflect ? Ztarget_bot : Ztarget_top;
    up->psisep = efit_eval_psi_quad(up, Rxpt[0], Zxpt[0]);
    if (up->reflect) {
      Rxpt[1] = Rtarget_top;
      Zxpt[1] = Ztarget_top;
      return 2;
    }
    return 1;
  }

  int num_xpts = 0;
  if (found_any) {
    if (up->reflect) {
      if (found_top || found_bot) {
        double Rsel = 0.0, Zsel = 0.0, psisel = DBL_MAX, msel = DBL_MAX;
        if (found_top) {
          Rsel = Rtop;
          Zsel = Ztop;
          psisel = psitop;
          msel = metric_top;
        }
        if (found_bot && (!found_top || metric_bot < msel)) {
          Rsel = Rbot;
          Zsel = Zbot;
          psisel = psibot;
          msel = metric_bot;
        }

        double absZ = fabs(Zsel);
        if (have_cubic) {
          up->xpt_diag_quadratic_found = true;
          up->xpt_diag_quad_R = Rsel;
          up->xpt_diag_quad_Z = Zsel;
          up->xpt_diag_quad_psi = psisel;
          up->xpt_diag_quad_dist_cell = sqrt(
            efit_sq((Rsel - Rtarget_top) / up->rzgrid.dx[0]) +
            efit_sq((absZ - Ztarget_top) / up->rzgrid.dx[1])
          );

          double tol2 = efit_sq(0.25 * up->rzgrid.dx[0]) + efit_sq(0.25 * up->rzgrid.dx[1]);
          double d2 = efit_dist2(Rsel, absZ, Rtarget_top, Ztarget_top);
          if (d2 > tol2) {
            Rsel = Rtarget_top;
            absZ = Ztarget_top;
            // psisep must be the separatrix flux *of this (quadratic) DG
            // representation*, so evaluate it at the substituted cubic X-point
            // rather than copying psisep_cubic.  Copying the cubic value leaves
            // psi(Rxpt,Zxpt) != psisep by ~1e-5, which is a larger fraction of a
            // flux-thin block's span than the first radial surface's offset and
            // makes the X-point ray anchor search start past its own target.
            psisel = efit_eval_psi_quad(up, Rtarget_top, -Ztarget_top);
            up->xpt_diag_fallback_to_cubic = true;
          }
        } else {
          up->xpt_diag_quadratic_found = true;
          up->xpt_diag_quad_R = Rsel;
          up->xpt_diag_quad_Z = Zsel;
          up->xpt_diag_quad_psi = psisel;
          up->xpt_diag_quad_dist_cell = -1.0;
        }

        num_xpts = 2;
        Rxpt[0] = Rsel;
        Rxpt[1] = Rsel;
        Zxpt[0] = -absZ;
        Zxpt[1] = absZ;
        up->psisep = psisel;
      }
    } else {
      if (have_cubic) {
        up->xpt_diag_quadratic_found = true;
        up->xpt_diag_quad_R = Rbest;
        up->xpt_diag_quad_Z = Zbest;
        up->xpt_diag_quad_psi = psibest;
        up->xpt_diag_quad_dist_cell = sqrt(
          efit_sq((Rbest - Rtarget_top) / up->rzgrid.dx[0]) +
          efit_sq((Zbest - Ztarget_top) / up->rzgrid.dx[1])
        );

        double tol2 = efit_sq(0.25 * up->rzgrid.dx[0]) + efit_sq(0.25 * up->rzgrid.dx[1]);
        double d2 = efit_dist2(Rbest, Zbest, Rtarget_top, Ztarget_top);
        if (d2 > tol2) {
          Rbest = Rtarget_top;
          Zbest = Ztarget_top;
          // See the reflect branch above: keep psisep consistent with the
          // quadratic representation the geometry actually evaluates.
          psibest = efit_eval_psi_quad(up, Rtarget_top, Ztarget_top);
          up->xpt_diag_fallback_to_cubic = true;
        }
      } else {
        up->xpt_diag_quadratic_found = true;
        up->xpt_diag_quad_R = Rbest;
        up->xpt_diag_quad_Z = Zbest;
        up->xpt_diag_quad_psi = psibest;
        up->xpt_diag_quad_dist_cell = -1.0;
      }

      num_xpts = 1;
      Rxpt[0] = Rbest;
      Zxpt[0] = Zbest;
      up->psisep = psibest;
    }
  }
  return num_xpts;
}

int
find_xpts_cubic(gkyl_efit *up, const struct efit_source_strip *source, double *Rxpt, double *Zxpt)
{
  bool found_xpt = false;
  double Rsep, Zsep;
  double psisep = DBL_MAX;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->rzlocal_cubic);
  while (gkyl_range_iter_next(&iter)) {
    if ((iter.idx[1] < gkyl_range_shape(&up->rzlocal_cubic, 1) / 2 + 1) || (!up->reflect)) {
      const double *psi =
        gkyl_array_cfetch(up->psizr_cubic, gkyl_range_idx(&up->rzlocal_cubic, iter.idx));
      double xsol[2];
      if (!newton_raphson(up, psi, xsol, true) || !efit_cubic_root_in_cell(up, psi, xsol)) {
        continue;
      }
      if (efit_is_resolved_saddle(up, psi, xsol, iter.idx[1], true)) {
        double xc[2];
        gkyl_rect_grid_cell_center(&up->rzgrid_cubic, iter.idx, xc);
        double R0 = up->rzgrid_cubic.dx[0] * xsol[0] / 2.0 + xc[0];
        double Z0 = up->rzgrid_cubic.dx[1] * xsol[1] / 2.0 + xc[1];
        if (!efit_xpt_is_admissible(up, source, R0, Z0)) {
          continue;
        }
        // Only count a candidate as found once it is actually selectable, so an
        // all-rejected sweep cannot report success with unset Rsep/Zsep.
        double psi0 = up->rzbasis_cubic.eval_expand(xsol, psi);
        if (fabs(psi0 - up->sibry) <= fabs(psisep - up->sibry)) {
          found_xpt = true;
          Rsep = R0;
          Zsep = Z0;
          psisep = psi0;
        }
      }
    }
  }

  int num_xpts = 0;
  if (found_xpt) {
    if (up->reflect) {
      num_xpts = 2;
      Rxpt[0] = Rsep;
      Rxpt[1] = Rsep;
      Zxpt[0] = Zsep;
      Zxpt[1] = -Zsep;
      up->psisep_cubic = psisep;
    } else {
      num_xpts = 1;
      Rxpt[0] = Rsep;
      Zxpt[0] = Zsep;
      up->psisep_cubic = psisep;
    }
  }
  return num_xpts;
}

// Every critical point of the flux (grad psi = 0), from the cubic
// representation, classified by the sign of the Hessian determinant: negative
// is a saddle (an X point), positive an extremum (an O point).
//
// The cubic array is built from the nodal data as supplied and is never
// reflected (only the quadratic copy is). With reflect the geometry uses the
// lower half mirrored, so only that half is searched, exactly as
// find_xpts_cubic does: a critical point in the other half is not in any
// domain the grid can cover (204554: an extremum near the upper X point
// refused a shot whose grid never touches that half). The cubic is C1, so a
// critical point on a cell interface is a genuine zero of the patch on either
// side and is found from both; duplicates are dropped.
// Twenty-five Newton seeds per cell rather than one, because an O point and an
// X point 25-50 mm apart share a 33 mm cell on NSTX-U (204502) and a single
// seed at the cell centre converges to only one of them.
//
// Returns the number found; fills the first nmax.
int
gkyl_efit_critical_points(
  gkyl_efit *up, int nmax, double *Rc, double *Zc, double *psic, int *is_opoint
)
{
  const double seeds[5] = {-0.8, -0.4, 0.0, 0.4, 0.8};
  const double dmin = 1e-6 * fmin(up->rzgrid_cubic.dx[0], up->rzgrid_cubic.dx[1]);
  int n = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->rzlocal_cubic);
  while (gkyl_range_iter_next(&iter)) {
    if (up->reflect && iter.idx[1] >= gkyl_range_shape(&up->rzlocal_cubic, 1) / 2 + 1) {
      continue;
    }
    const double *psi =
      gkyl_array_cfetch(up->psizr_cubic, gkyl_range_idx(&up->rzlocal_cubic, iter.idx));
    double xc[2];
    gkyl_rect_grid_cell_center(&up->rzgrid_cubic, iter.idx, xc);
    for (int a = 0; a < 5; ++a) {
      for (int b = 0; b < 5; ++b) {
        double xinit[2] = {seeds[a], seeds[b]}, xsol[2];
        if (!newton_raphson_seed(up, psi, xinit, xsol, true)) {
          continue;
        }
        if (xsol[0] < -1.0 || xsol[0] > 1.0 || xsol[1] < -1.0 || xsol[1] > 1.0) {
          continue;
        }
        double R0 = xc[0] + 0.5 * up->rzgrid_cubic.dx[0] * xsol[0];
        double Z0 = xc[1] + 0.5 * up->rzgrid_cubic.dx[1] * xsol[1];
        bool dup = false;
        for (int k = 0; k < n && k < nmax && !dup; ++k) {
          dup = efit_dist2(R0, Z0, Rc[k], Zc[k]) <= dmin * dmin;
        }
        if (dup) {
          continue;
        }
        if (n < nmax) {
          double hrr = up->evf->eval_cubic_laplacian(0, xsol, psi);
          double hzz = up->evf->eval_cubic_laplacian(1, xsol, psi);
          double hrz = up->evf->eval_cubic_mixedpartial(xsol, psi);
          Rc[n] = R0;
          Zc[n] = Z0;
          psic[n] = up->rzbasis_cubic.eval_expand(xsol, psi);
          is_opoint[n] = hrr * hzz - hrz * hrz > 0.0;
        }
        ++n;
      }
    }
  }
  return n;
}

void
get_stripped_filename(const char *filepath, char *out_buffer)
{
  const char *last_slash = strrchr(filepath, '/');
  const char *filename_start = (last_slash) ? last_slash + 1 : filepath;

  const char *last_dot = strrchr(filename_start, '.');

  if (!last_dot || last_dot == filename_start) {
    strcpy(out_buffer, filename_start);
  } else {
    size_t len = last_dot - filename_start;
    strncpy(out_buffer, filename_start, len);
    out_buffer[len] = '\0';
  }
}

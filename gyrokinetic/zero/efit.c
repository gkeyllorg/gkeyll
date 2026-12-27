#include <stdio.h>
#include <math.h>
#include <string.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdlib.h>
#include <gkyl_rect_grid.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_efit.h>
#include <gkyl_efit_priv.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_range.h>
#include <gkyl_nodal_ops.h>
#include <assert.h>
#include <ctype.h>
#include <float.h>
#include <gkyl_util.h>

// SI equilibrium transformation to the fixed internal COCOS 3 convention.
static bool
efit_cocos_factors(int index, double *psi_factor, double *f_factor, double *q_factor)
{
  *f_factor = 1.0;
  *q_factor = -1.0;
  switch (index) {
    case 1:
      *psi_factor = -1.0;
      break;
    case 2:
      *psi_factor = 1.0;
      *f_factor = -1.0;
      break;
    case 3:
      *psi_factor = 1.0;
      *q_factor = 1.0;
      break;
    case 7:
      *psi_factor = 1.0;
      break;
    case 11:
      *psi_factor = -1.0 / (2.0 * M_PI);
      break;
    case 17:
      *psi_factor = 1.0 / (2.0 * M_PI);
      break;
    default:
      return false;
  }
  return true;
}

/**
 * Read an X-point coordinate for diagnostic output.
 *
 * @param arr Array of R or Z coordinates.
 * @param n Number of X-points found.
 * @param idx Nonnegative index to report.
 * @return Coordinate at idx, or DBL_MAX if that X-point is absent.
 */
static double
efit_xpt_value(const double *arr, int n, int idx)
{
  return idx < n ? arr[idx] : DBL_MAX;
}

/**
 * In verbose mode, report the selected X-points to stdout.
 *
 * @param up Equilibrium selected for use by the geometry.
 */
static void
efit_print_xpt_diagnostic(const struct gkyl_efit *up)
{
  if (!up->is_verbose) {
    return;
  }

  double cubic_R0 = efit_xpt_value(up->Rxpt_cubic, up->num_xpts_cubic, 0);
  double cubic_Z0 = efit_xpt_value(up->Zxpt_cubic, up->num_xpts_cubic, 0);
  double cubic_R1 = efit_xpt_value(up->Rxpt_cubic, up->num_xpts_cubic, 1);
  double cubic_Z1 = efit_xpt_value(up->Zxpt_cubic, up->num_xpts_cubic, 1);
  double quad_R0 = efit_xpt_value(up->Rxpt, up->num_xpts, 0);
  double quad_Z0 = efit_xpt_value(up->Zxpt, up->num_xpts, 0);
  double quad_R1 = efit_xpt_value(up->Rxpt, up->num_xpts, 1);
  double quad_Z1 = efit_xpt_value(up->Zxpt, up->num_xpts, 1);

  fprintf(
    stdout,
    "XPT_DIAG name=%s filepath=%s reflect=%d cubic_n=%d cubic_psisep=%.16e "
    "cubic0=(%.16e,%.16e) cubic1=(%.16e,%.16e) quad_n=%d quad_psisep=%.16e "
    "quad0=(%.16e,%.16e) quad1=(%.16e,%.16e) raw_quad_found=%d "
    "raw_quad=(%.16e,%.16e) raw_quad_psi=%.16e raw_quad_dist_cell=%.16e "
    "fallback_to_cubic=%d\n",
    up->name, up->filepath, up->reflect, up->num_xpts_cubic, up->psisep_cubic, cubic_R0, cubic_Z0,
    cubic_R1, cubic_Z1, up->num_xpts, up->psisep, quad_R0, quad_Z0, quad_R1, quad_Z1,
    up->xpt_diag_quadratic_found, up->xpt_diag_quad_R, up->xpt_diag_quad_Z, up->xpt_diag_quad_psi,
    up->xpt_diag_quad_dist_cell, up->xpt_diag_fallback_to_cubic
  );
}

// Do any two non-adjacent edges of the closed outline properly cross?
//
// O(n^2) over n = 31..87 vertices, run once when an equilibrium is read, so the
// quadratic cost is irrelevant. Adjacent edges share an endpoint by
// construction and are skipped; zero-length edges (a repeated vertex, which is
// common and benign -- all 450 NSTX-U outlines have two) are skipped as well,
// since they cannot cross anything.
//
// A properly crossing pair means the crossing-number interior test is being
// asked a question that has no single right answer.
int
gkyl_efit_limiter_self_intersections(const struct gkyl_efit *e)
{
  if (!e || e->limiter_status != 1 || e->limiter_n < 4) {
    return 0;
  }
  const int n = e->limiter_n;
  int crossings = 0, overlaps = 0;
  for (int i = 0; i < n; ++i) {
    double ax = e->limiter_R[i], ay = e->limiter_Z[i];
    double bx = e->limiter_R[(i + 1) % n], by = e->limiter_Z[(i + 1) % n];
    if (ax == bx && ay == by) {
      continue; // zero-length edge
    }
    for (int j = i + 1; j < n; ++j) {
      // Skip the two edges that share a vertex with edge i, including the
      // wrap-around pair (i=0, j=n-1).
      if (j == i + 1 || (i == 0 && j == n - 1)) {
        continue;
      }
      double cx = e->limiter_R[j], cy = e->limiter_Z[j];
      double dx = e->limiter_R[(j + 1) % n], dy = e->limiter_Z[(j + 1) % n];
      if (cx == dx && cy == dy) {
        continue;
      }
      double r1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
      double r2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax);
      double r3 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx);
      double r4 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx);
      // A proper crossing: strict sign changes on both tests. The interior is
      // genuinely ambiguous here.
      if (((r1 > 0) != (r2 > 0)) && ((r3 > 0) != (r4 > 0))) {
        crossings++;
        continue;
      }
      // Collinear edges that OVERLAP over a positive length: the outline
      // retraces part of itself. This does not change the crossing-number
      // interior (retracing a line preserves parity), which is why the one
      // real instance measures as zero area and zero containment difference --
      // but it is still malformed input worth naming. Touching at a single
      // point is NOT counted: that is what a duplicate vertex produces, and
      // every one of the 450 NSTX-U outlines has two of those.
      if (r1 == 0.0 && r2 == 0.0 && r3 == 0.0 && r4 == 0.0) {
        double ux = bx - ax, uy = by - ay, uu = ux * ux + uy * uy;
        if (uu > 0.0) {
          double tc = ((cx - ax) * ux + (cy - ay) * uy) / uu;
          double td = ((dx - ax) * ux + (dy - ay) * uy) / uu;
          double t0 = tc < td ? tc : td, t1 = tc < td ? td : tc;
          double lo = t0 > 0.0 ? t0 : 0.0, hi = t1 < 1.0 ? t1 : 1.0;
          if (hi - lo > 0.0) {
            overlaps++;
          }
        }
      }
    }
  }
  return crossings + overlaps;
}

// Reconstruct just the source cells needed to check near-plane saddles.
static struct efit_source_strip
efit_source_strip_new(gkyl_efit *up, const struct gkyl_range *nodes, const struct gkyl_array *psi)
{
  int mid = (up->nz - 1) / 2;
  // Cover the affected cells on the retained side, their immediate neighbors,
  // and one more node for the cubic's centered derivative stencil.
  int lo[] = {0, GKYL_MAX2(0, mid - 4)}, hi[] = {up->nr - 1, GKYL_MIN2(up->nz - 1, mid + 2)};
  struct gkyl_range strip_nodes;
  gkyl_sub_range_init(&strip_nodes, nodes, lo, hi);
  struct gkyl_array *values = gkyl_array_new(GKYL_DOUBLE, 1, strip_nodes.volume);
  gkyl_array_copy_to_buffer(values->data, psi, &strip_nodes);

  struct efit_source_strip strip;
  gkyl_range_init(&strip.cells, 2, (int[]){1, lo[1] + 1}, hi);
  strip.flux = gkyl_array_new(GKYL_DOUBLE, up->rzbasis_cubic.num_basis, strip.cells.volume);
  int cells[] = {hi[0], hi[1] - lo[1]};
  gkyl_dg_basis_op_mem *mem = gkyl_dg_alloc_cubic_2d(cells);
  gkyl_dg_calc_cubic_2d_from_nodal_vals(mem, cells, up->rzgrid_cubic.dx, values, strip.flux);
  gkyl_dg_basis_op_mem_release(mem);
  gkyl_array_release(values);
  return strip;
}

// Read a standalone vessel outline before allocating the equilibrium's other resources.
static bool
efit_read_wall_file(const char *path, int *count, double **wall_R, double **wall_Z)
{
  FILE *file = fopen(path, "r");
  if (!file) {
    fprintf(stderr, "efit.c: Failed to open wall file: %s\n", path);
    return false;
  }
  int capacity = 128, num = 0, line_number = 0;
  double *radius = gkyl_malloc(capacity * sizeof(double));
  double *height = gkyl_malloc(capacity * sizeof(double));
  char line[1024];
  bool valid = true;
  while (fgets(line, sizeof line, file)) {
    ++line_number;
    if (!strchr(line, '\n') && !feof(file)) {
      valid = false;
      break;
    }
    char *cursor = line, *end;
    while (isspace((unsigned char)*cursor)) {
      ++cursor;
    }
    if (!*cursor || *cursor == '#') {
      continue;
    }
    double R = strtod(cursor, &end);
    if (end == cursor || !isspace((unsigned char)*end) || !gkyl_is_dfinite(R)) {
      valid = false;
      break;
    }
    cursor = end;
    double Z = strtod(cursor, &end);
    if (end == cursor || !gkyl_is_dfinite(Z)) {
      valid = false;
      break;
    }
    while (isspace((unsigned char)*end)) {
      ++end;
    }
    if ((*end && *end != '#') || num == 1000000) {
      valid = false;
      break;
    }
    if (num == capacity) {
      capacity *= 2;
      radius = gkyl_realloc(radius, capacity * sizeof(double));
      height = gkyl_realloc(height, capacity * sizeof(double));
    }
    radius[num] = R;
    height[num++] = Z;
  }
  valid = valid && !ferror(file);
  fclose(file);
  if (num > 1 && radius[num - 1] == radius[0] && height[num - 1] == height[0]) {
    --num;
  }
  if (!valid || num < 3) {
    fprintf(
      stderr,
      "efit.c: Invalid wall file %s near line %d (expected at least three vertices, R Z in metres).\n",
      path, line_number
    );
    gkyl_free(radius);
    gkyl_free(height);
    return false;
  }
  *count = num;
  *wall_R = radius;
  *wall_Z = height;
  return true;
}

/**
 * Read one orientation of a GEQDSK file, reconstruct the equilibrium fields,
 * and find the cubic and DG X-points for that orientation.
 *
 * @param inp File path and equilibrium reconstruction settings.
 * @param flip_z Reverse the nodal rows in Z to try the file's upper half for reflection.
 * @return Newly allocated equilibrium, or NULL for an invalid wall override or unsupported COCOS index.
 */
static gkyl_efit *
efit_new_impl(const struct gkyl_efit_inp *inp, bool flip_z)
{
  int cocos_index = inp->eqdsk_cocos_index ? inp->eqdsk_cocos_index : 3;
  double psi_factor, f_factor, q_factor;
  if (!efit_cocos_factors(cocos_index, &psi_factor, &f_factor, &q_factor)) {
    fprintf(
      stderr, "efit.c: Unsupported EQDSK COCOS index %d (supported: 1, 2, 3, 7, 11, 17)\n",
      cocos_index
    );
    return NULL;
  }
  gkyl_efit *up = gkyl_calloc(1, sizeof(struct gkyl_efit));
  if (inp->wall_filepath[0]) {
    if (!efit_read_wall_file(inp->wall_filepath, &up->limiter_n, &up->limiter_R, &up->limiter_Z)) {
      gkyl_free(up);
      return NULL;
    }
    up->limiter_status = 1;
  }

  up->eqdsk_cocos_index = cocos_index;
  up->reflect = inp->reflect;
  up->use_gpu = inp->use_gpu;
  up->is_verbose = inp->is_verbose;
  up->filepath = inp->filepath;

  // Copy the optional X-point search outline; the caller's arrays need not outlive us.
  up->xpt_bound_n = 0;
  up->xpt_bound_R = 0;
  up->xpt_bound_Z = 0;
  if (inp->xpt_bound_n > 0 && inp->xpt_bound_R && inp->xpt_bound_Z) {
    up->xpt_bound_n = inp->xpt_bound_n;
    up->xpt_bound_R = gkyl_malloc(sizeof(double) * inp->xpt_bound_n);
    up->xpt_bound_Z = gkyl_malloc(sizeof(double) * inp->xpt_bound_n);
    for (int i = 0; i < inp->xpt_bound_n; ++i) {
      up->xpt_bound_R[i] = inp->xpt_bound_R[i];
      up->xpt_bound_Z[i] = inp->xpt_bound_Z[i];
    }
  }
  get_stripped_filename(up->filepath, up->name);

  gkyl_cart_modal_tensor(&up->rzbasis_cubic, 2, 3);
  gkyl_cart_modal_serendip(&up->fluxbasis, 1, inp->flux_poly_order);
  gkyl_cart_modal_tensor(&up->rzbasis, 2, inp->rz_poly_order);

  // Check if file exists using gkyl_check_file_exists and handle error only on rank 0.
  if (!gkyl_check_file_exists(up->filepath)) {
    fprintf(stderr, "efit.c: Failed to open the eqdsk file: %s\n", up->filepath);
    assert(false);
  }

  FILE *ptr = fopen(up->filepath, "r");

  // Read the last two ints in the first line, assuming they are N_R and N_Z.
  int MAX_LINE_LENGTH = 256;
  char first_line[MAX_LINE_LENGTH];
  char *token;
  if (fgets(first_line, sizeof(first_line), ptr) != NULL) {
    // Remove potential newline character from the end of the line.
    first_line[strcspn(first_line, "\n")] = 0;

    // Tokenize the string based on whitespace.
    char temp_line[MAX_LINE_LENGTH];
    strcpy(temp_line, first_line);
    token = strtok(temp_line, " \t\r\n");
    while (token != NULL) {
      // Check if the token is a number.
      int is_number = 1;
      for (int i = 0; i < strlen(token); i++) {
        if (!isdigit((unsigned char)token[i])) {
          is_number = 0;
          break;
        }
      }

      if (is_number) {
        // Store the last two integers.
        up->nr = up->nz;
        up->nz = atoi(token);
      }

      // Get the next token.
      token = strtok(NULL, " \t\r\n");
    }
  }

  // Read the non-array parameters, all are doubles:
  // rdim,zdim,rcentr,rleft,zmid;
  // rmaxis,zmaxis,simag,sibry,bcentr;
  // current,simag,xdum,rmaxis,xdum;
  // zmaxis,xdum,sibry,xdum,xdum;
  size_t status = fscanf(
    ptr, "%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf", &up->rdim, &up->zdim,
    &up->rcentr, &up->rleft, &up->zmid, &up->rmaxis, &up->zmaxis, &up->simag, &up->sibry,
    &up->bcentr, &up->current, &up->simag, &up->xdum, &up->rmaxis, &up->xdum, &up->zmaxis,
    &up->xdum, &up->sibry, &up->xdum, &up->xdum
  );
  up->simag *= psi_factor;
  up->sibry *= psi_factor;
  up->bcentr *= f_factor;
  up->current *= f_factor;

  const double zmid_file = up->zmid;
  // Preserve the physical axis independently of the artificial geometry midplane.
  up->zmaxis_source = up->reflect ? (flip_z ? -1.0 : 1.0) * (up->zmaxis - zmid_file) : up->zmaxis;
  // Each reconstruction keeps the file boundary flux until its search finds an X-point.
  up->psisep = up->sibry;
  up->psisep_cubic = up->sibry;

  // Reflection pairs rows about the file's box center (zmid) and labels that
  // plane Z=0. The input magnetic axis (zmaxis) can be at a different height.
  if (up->reflect) {
    up->zmid = 0.0;
    up->zmaxis = 0.0;
  }

  // Now we need to make the grid
  up->zmin = up->zmid - up->zdim / 2;
  up->zmax = up->zmid + up->zdim / 2;
  up->rmin = up->rleft;
  up->rmax = up->rleft + up->rdim;

  double rzlower[2] = {up->rmin, up->zmin};
  double rzupper[2] = {up->rmax, up->zmax};
  int rzcells[2] = {0};
  int rzghost[2] = {1, 1};
  if (up->rzbasis.poly_order == 1) {
    rzcells[0] = up->nr - 1;
    rzcells[1] = up->nz - 1;
  }
  if (up->rzbasis.poly_order == 2) {
    rzcells[0] = (up->nr - 1) / 2;
    rzcells[1] = (up->nz - 1) / 2;
  }
  gkyl_rect_grid_init(&up->rzgrid, 2, rzlower, rzupper, rzcells);
  gkyl_create_grid_ranges(&up->rzgrid, rzghost, &up->rzlocal_ext, &up->rzlocal);

  int cells_cubic[2] = {up->nr - 1, up->nz - 1};
  int rzghost_cubic[2] = {0, 0};
  gkyl_rect_grid_init(&up->rzgrid_cubic, 2, rzlower, rzupper, cells_cubic);
  gkyl_create_grid_ranges(
    &up->rzgrid_cubic, rzghost_cubic, &up->rzlocal_cubic_ext, &up->rzlocal_cubic
  );

  double fluxlower[1];
  double fluxupper[1];
  bool step_convention; // True if psi increases toward magnetic axis
  if (up->simag > up->sibry) {
    step_convention = true;
    fluxlower[0] = up->sibry;
    fluxupper[0] = up->simag;
  } else {
    step_convention = false;
    fluxlower[0] = up->simag;
    fluxupper[0] = up->sibry;
  }

  int fluxcells[1] = {0};
  int fluxghost[2] = {1, 1};
  if (up->fluxbasis.poly_order == 1) {
    fluxcells[0] = up->nr - 1;
  }
  if (up->fluxbasis.poly_order == 2) {
    fluxcells[0] = (up->nr - 1) / 2;
  }

  gkyl_rect_grid_init(&up->fluxgrid, 1, fluxlower, fluxupper, fluxcells);
  gkyl_create_grid_ranges(&up->fluxgrid, fluxghost, &up->fluxlocal_ext, &up->fluxlocal);

  // allocate the necessary arrays
  up->psizr = gkyl_array_new(GKYL_DOUBLE, up->rzbasis.num_basis, up->rzlocal_ext.volume);
  up->psizr_cubic =
    gkyl_array_new(GKYL_DOUBLE, up->rzbasis_cubic.num_basis, up->rzlocal_cubic_ext.volume);
  up->bmagzr = gkyl_array_new(GKYL_DOUBLE, up->rzbasis.num_basis, up->rzlocal_ext.volume);
  up->fpolflux = gkyl_array_new(GKYL_DOUBLE, up->fluxbasis.num_basis, up->fluxlocal_ext.volume);
  up->fpolprimeflux =
    gkyl_array_new(GKYL_DOUBLE, up->fluxbasis.num_basis, up->fluxlocal_ext.volume);
  up->qflux = gkyl_array_new(GKYL_DOUBLE, up->fluxbasis.num_basis, up->fluxlocal_ext.volume);

  // Read fpol because we do want that
  int flux_node_nums[1] = {up->nr};
  struct gkyl_range flux_nrange;
  gkyl_range_init_from_shape(&flux_nrange, 1, flux_node_nums);
  struct gkyl_array *fpolflux_n = gkyl_array_new(GKYL_DOUBLE, 1, flux_nrange.volume);
  int fidx[1];
  // fpol is given on a uniform flux grid from the magnetic axis to plasma boundary
  if (step_convention) {
    for (int i = up->nr - 1; i >= 0; i--) {
      fidx[0] = i;
      double *fpol_n = gkyl_array_fetch(fpolflux_n, gkyl_range_idx(&flux_nrange, fidx));
      status = fscanf(ptr, "%lf", fpol_n);
      fpol_n[0] *= f_factor;
    }
  } else {
    for (int i = 0; i < up->nr; i++) {
      fidx[0] = i;
      double *fpol_n = gkyl_array_fetch(fpolflux_n, gkyl_range_idx(&flux_nrange, fidx));
      status = fscanf(ptr, "%lf", fpol_n);
      fpol_n[0] *= f_factor;
    }
  }

  struct gkyl_nodal_ops *n2m_flux = gkyl_nodal_ops_new(&up->fluxbasis, &up->fluxgrid, false);
  gkyl_nodal_ops_n2m(
    n2m_flux, &up->fluxbasis, &up->fluxgrid, &flux_nrange, &up->fluxlocal, 1, fpolflux_n,
    up->fpolflux, false
  );

  // Now we have 3 of the 1d arrays, all of length nr :
  // pres, ffprim, pprime
  // I don't actually care about pres or pprime, so skip those

  //skip pres
  for (int i = 0; i < up->nr; i++) {
    status = fscanf(ptr, "%lf", &up->xdum);
  }

  // read ffprime and divide out f
  struct gkyl_array *fpolprimeflux_n = gkyl_array_new(GKYL_DOUBLE, 1, flux_nrange.volume);
  // fpol*fpolprime is given on a uniform flux grid from the magnetic axis to plasma boundary
  if (step_convention) {
    for (int i = up->nr - 1; i >= 0; i--) {
      fidx[0] = i;
      double *fpolprime_n = gkyl_array_fetch(fpolprimeflux_n, gkyl_range_idx(&flux_nrange, fidx));
      status = fscanf(ptr, "%lf", fpolprime_n);
      fpolprime_n[0] /= psi_factor;
    }
  } else {
    for (int i = 0; i < up->nr; i++) {
      fidx[0] = i;
      double *fpolprime_n = gkyl_array_fetch(fpolprimeflux_n, gkyl_range_idx(&flux_nrange, fidx));
      status = fscanf(ptr, "%lf", fpolprime_n);
      fpolprime_n[0] /= psi_factor;
    }
  }
  // FF'/F is undefined where F vanishes (including a purely poloidal
  // field). There use the derivative of the tabulated F itself.
  // These nodal arrays contain the full, unpartitioned EQDSK flux profile,
  // independent of the simulation's domain decomposition. flux_nrange is
  // initialized from shape {nr}, so its indices and flat array offsets both
  // run from 0 to nr-1.
  double dpsi_node = (fluxupper[0] - fluxlower[0]) / (up->nr - 1);
  for (int i = 0; i < up->nr; ++i) {
    const double *fpol_n = gkyl_array_cfetch(fpolflux_n, i);
    double *fpolprime_n = gkyl_array_fetch(fpolprimeflux_n, i);
    if (fpol_n[0] != 0.0) {
      fpolprime_n[0] /= fpol_n[0];
    } else {
      int left = i == 0 ? 0 : i - 1, right = i == up->nr - 1 ? i : i + 1;
      const double *fleft = gkyl_array_cfetch(fpolflux_n, left);
      const double *fright = gkyl_array_cfetch(fpolflux_n, right);
      fpolprime_n[0] = (fright[0] - fleft[0]) / ((right - left) * dpsi_node);
    }
  }
  gkyl_nodal_ops_n2m(
    n2m_flux, &up->fluxbasis, &up->fluxgrid, &flux_nrange, &up->fluxlocal, 1, fpolprimeflux_n,
    up->fpolprimeflux, false
  );

  // skip pprime
  for (int i = 0; i < up->nr; i++) {
    status = fscanf(ptr, "%lf", &up->xdum);
  }

  // Now we are gonna wanna read psi
  int node_nums[2] = {up->nr, up->nz};
  struct gkyl_range nrange;
  gkyl_range_init_from_shape(&nrange, up->rzgrid.ndim, node_nums);
  struct gkyl_array *psizr_n = gkyl_array_new(GKYL_DOUBLE, 1, nrange.volume);

  // Now lets loop through
  // Not only do we want psi at the nodes, we also want psi/R and psi/R^2 so we can use them for the magnetc field
  double R = up->rmin;
  double dR = up->rdim / (up->nr - 1);
  int idx[2];
  for (int iz = 0; iz < up->nz; iz++) {
    idx[1] = iz;
    for (int ir = 0; ir < up->nr; ir++) {
      R = up->rmin + ir * dR;
      idx[0] = ir;
      // set psi
      double *psi_n = gkyl_array_fetch(psizr_n, gkyl_range_idx(&nrange, idx));
      status = fscanf(ptr, "%lf", psi_n);
      psi_n[0] *= psi_factor;
    }
  }

  if (flip_z) {
    // Mirror the nodal flux in Z about the middle of the file's box, BEFORE
    // anything is derived from it, so the DG and cubic representations, the
    // field and the X-point search all see one consistent equilibrium.
    for (int iz = 0; iz < up->nz / 2; iz++) {
      for (int ir = 0; ir < up->nr; ir++) {
        int ia[2] = {ir, iz}, ib[2] = {ir, up->nz - 1 - iz};
        double *a = gkyl_array_fetch(psizr_n, gkyl_range_idx(&nrange, ia));
        double *b = gkyl_array_fetch(psizr_n, gkyl_range_idx(&nrange, ib));
        double t = a[0];
        a[0] = b[0];
        b[0] = t;
      }
    }
  }
  struct efit_source_strip source = {0};
  if (up->reflect) {
    source = efit_source_strip_new(up, &nrange, psizr_n);
    // The reflected (double-null) equilibrium: the LOWER half is the
    // equilibrium, the upper half is its mirror image.  The quadratic DG
    // coefficients get that mirroring below (the flip_odd_sign block), but
    // until 2026-10-02 the cubic interpolator and psizr_cubic were fitted to
    // this nodal array as read, i.e. to the file's REAL upper half, whose
    // separatrix is a different flux.  Measured on NSTX-U 204046: on the
    // cubic psi the inboard upper leg of the separatrix integrated to zero
    // arc (0.178 m on the lower leg) and the outboard legs differed by 16%,
    // where the quadratic's are mirror-equal; DN_SOL_IN_LO's theta range
    // then collapsed to zero.  Mirror the nodal values the same way, so
    // both representations describe the same equilibrium.
    for (int iz = 0; iz < up->nz / 2; iz++) {
      for (int ir = 0; ir < up->nr; ir++) {
        int ia[2] = {ir, iz}, ib[2] = {ir, up->nz - 1 - iz};
        const double *a = gkyl_array_cfetch(psizr_n, gkyl_range_idx(&nrange, ia));
        double *b = gkyl_array_fetch(psizr_n, gkyl_range_idx(&nrange, ib));
        b[0] = a[0];
      }
    }
  }

  // We filled psizr_nodal
  struct gkyl_nodal_ops *n2m_rz = gkyl_nodal_ops_new(&up->rzbasis, &up->rzgrid, false);
  gkyl_nodal_ops_n2m(
    n2m_rz, &up->rzbasis, &up->rzgrid, &nrange, &up->rzlocal, 1, psizr_n, up->psizr, false
  );

  // Reflect psi for double null
  // Reflect DG coeffs rather than nodal data to avoid symmetry errors in n2m conversion
  if (up->reflect) {
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &up->rzlocal);
    while (gkyl_range_iter_next(&iter)) {
      if (iter.idx[1] < gkyl_range_shape(&up->rzlocal, 1) / 2 + 1) {
        int idx_change[2] = {iter.idx[0], gkyl_range_shape(&up->rzlocal, 1) - iter.idx[1] + 1};
        const double *coeffs_ref =
          gkyl_array_cfetch(up->psizr, gkyl_range_idx(&up->rzlocal, iter.idx));
        double *coeffs = gkyl_array_fetch(up->psizr, gkyl_range_idx(&up->rzlocal, idx_change));
        up->rzbasis.flip_odd_sign(1, coeffs_ref, coeffs);
      }
    }
  }

  // Now lets read the q profile
  struct gkyl_array *qflux_n = gkyl_array_new(GKYL_DOUBLE, 1, flux_nrange.volume);
  int geqdsk_sign_convention = up->sibry > up->simag ? 0 : 1;
  if (geqdsk_sign_convention) {
    // psi increases toward magnetic axis.
    for (int i = up->nr - 1; i >= 0; i--) {
      fidx[0] = i;
      double *q_n = gkyl_array_fetch(qflux_n, gkyl_range_idx(&flux_nrange, fidx));
      status = fscanf(ptr, "%lf", q_n);
      q_n[0] *= q_factor;
    }
  } else {
    // psi increases away from magnetic axis.
    for (int i = 0; i < up->nr; i++) {
      fidx[0] = i;
      double *q_n = gkyl_array_fetch(qflux_n, gkyl_range_idx(&flux_nrange, fidx));
      status = fscanf(ptr, "%lf", q_n);
      q_n[0] *= q_factor;
    }
  }
  gkyl_nodal_ops_n2m(
    n2m_flux, &up->fluxbasis, &up->fluxgrid, &flux_nrange, &up->fluxlocal, 1, qflux_n, up->qflux,
    false
  );

  // Standard EQDSK tail: plasma boundary count, limiter count, then R,Z pairs.
  // Older equilibrium files can omit the tail; only a requested extension
  // requires it. Never expose a partially read wall as usable geometry.
  int nboundary = 0, nlimiter = 0;
  int counts = inp->wall_filepath[0] ? EOF : fscanf(ptr, "%d %d", &nboundary, &nlimiter);
  if (counts != EOF) {
    up->limiter_status = -1;
    if (counts == 2 && nboundary >= 0 && nboundary <= 1000000 && nlimiter >= 0 &&
        nlimiter <= 1000000) {
      bool valid = true;
      double R, Z;
      for (int i = 0; i < nboundary && valid; ++i) {
        valid = fscanf(ptr, "%lf %lf", &R, &Z) == 2 && gkyl_is_dfinite(R) && gkyl_is_dfinite(Z);
      }
      // Classify by vertex count exhaustively. Previously nlimiter==1 matched
      // neither branch and kept the pessimistic -1, so a readable record was
      // reported as corrupt (this is why step.geqdsk read as malformed); and
      // nlimiter==2 was accepted as status 1 even though every consumer
      // requires >=3, so the reader and its consumers disagreed.
      if (valid && nlimiter >= 1) {
        double *wall_R = gkyl_malloc(nlimiter * sizeof(double));
        double *wall_Z = gkyl_malloc(nlimiter * sizeof(double));
        for (int i = 0; i < nlimiter && valid; ++i) {
          valid = fscanf(ptr, "%lf %lf", &wall_R[i], &wall_Z[i]) == 2 &&
                  gkyl_is_dfinite(wall_R[i]) && gkyl_is_dfinite(wall_Z[i]);
        }
        if (valid && nlimiter >= 3) {
          up->limiter_n = nlimiter;
          up->limiter_R = wall_R;
          up->limiter_Z = wall_Z;
          up->limiter_status = 1;
        } else if (valid) {
          // Readable, but too few vertices to bound a region. Keep the count
          // for diagnostics; do not expose an unusable outline as geometry.
          up->limiter_n = nlimiter;
          gkyl_free(wall_R);
          gkyl_free(wall_Z);
          up->limiter_status = 2;
        } else {
          gkyl_free(wall_R);
          gkyl_free(wall_Z);
        }
      } else if (valid && nlimiter == 0) {
        up->limiter_status = 0;
      }
    }
  }

  // Both wall sources use the same frame as the flux and the same shape checks.
  if (up->limiter_status == 1) {
    if (up->reflect) {
      for (int i = 0; i < up->limiter_n; ++i) {
        up->limiter_Z[i] = (flip_z ? -1.0 : 1.0) * (up->limiter_Z[i] - zmid_file);
      }
    }
    up->limiter_self_intersections = gkyl_efit_limiter_self_intersections(up);
    if (up->limiter_self_intersections > 0 && up->is_verbose) {
      fprintf(
        stdout, "TOK_GEO_WALL_MALFORMED_SHAPE name=%s vertices=%d self_intersections=%d\n",
        up->name, up->limiter_n, up->limiter_self_intersections
      );
    }
  }

  // Only a simple vessel can restrict critical points unambiguously. This is
  // independent of wall enforcement and does not modify the stored outline.
  const char *filter_reason = efit_limiter_filter_reason(up);
  up->limiter_xpt_filter = filter_reason == NULL;
  if (up->is_verbose) {
    fprintf(
      stdout, "EFIT_XPT_VESSEL_FILTER name=%s status=%s reason=%s\n", up->name,
      up->limiter_xpt_filter ? "enabled" : "unavailable",
      filter_reason ? filter_reason : "simple_outline"
    );
  }

  // Make the cubic interpolator
  up->evf = gkyl_dg_basis_ops_evalf_new(&up->rzgrid_cubic, psizr_n);
  gkyl_dg_basis_op_mem *mem = 0;
  mem = gkyl_dg_alloc_cubic_2d(cells_cubic);
  gkyl_dg_calc_cubic_2d_from_nodal_vals(
    mem, cells_cubic, up->rzgrid_cubic.dx, psizr_n, up->psizr_cubic
  );
  gkyl_dg_basis_op_mem_release(mem);

  // Calculate B.
  struct gkyl_array *bpolzr_n = gkyl_array_new(GKYL_DOUBLE, 1, nrange.volume);
  struct gkyl_array *bphizr_n = gkyl_array_new(GKYL_DOUBLE, 1, nrange.volume);
  struct gkyl_array *bmagzr_n = gkyl_array_new(GKYL_DOUBLE, 1, nrange.volume);
  double dZ = up->zdim / (up->nz - 1);
  double scale_factorR = 2.0 / (up->rzgrid_cubic.dx[0]);
  double scale_factorZ = 2.0 / (up->rzgrid_cubic.dx[1]);
  for (int iz = 0; iz < up->nz; iz++) {
    idx[1] = iz;
    double Z = up->zmin + iz * dZ;
    for (int ir = 0; ir < up->nr; ir++) {
      R = up->rmin + ir * dR;
      idx[0] = ir;

      // Calculate Bpol.
      double xn[2] = {R, Z};
      double psi_curr, br, bz;
      if (R == 0.0) {
        double fout[4];
        up->evf->eval_cubic_wgrad2(0.0, xn, fout, up->evf->ctx);
        psi_curr = fout[0];
        br = fout[3];
        bz = -fout[1];
      } else {
        double fout[3];
        up->evf->eval_cubic_wgrad(0.0, xn, fout, up->evf->ctx);
        psi_curr = fout[0];
        br = 1.0 / R * fout[2];
        bz = -1.0 / R * fout[1];
      }
      double *bpol_n = gkyl_array_fetch(bpolzr_n, gkyl_range_idx(&nrange, idx));
      bpol_n[0] = sqrt(br * br + bz * bz);

      // Calculate Bphi.
      if (psi_curr < up->fluxgrid.lower[0] || psi_curr > up->fluxgrid.upper[0]) {
        psi_curr = up->sibry;
      }
      fidx[0] = up->fluxlocal.lower[0] +
                (int)floor((psi_curr - up->fluxgrid.lower[0]) / up->fluxgrid.dx[0]);
      fidx[0] = GKYL_MIN2(fidx[0], up->fluxlocal.upper[0]);
      fidx[0] = GKYL_MAX2(fidx[0], up->fluxlocal.lower[0]);
      long flux_loc = gkyl_range_idx(&up->fluxlocal, fidx);
      const double *coeffs = gkyl_array_cfetch(up->fpolflux, flux_loc);
      double fxc;
      gkyl_rect_grid_cell_center(&up->fluxgrid, fidx, &fxc);
      double fx = (psi_curr - fxc) / (up->fluxgrid.dx[0] * 0.5);
      double fpol = up->fluxbasis.eval_expand(&fx, coeffs);
      double *bphi_n = gkyl_array_fetch(bphizr_n, gkyl_range_idx(&nrange, idx));
      if (fpol == 0.0 && R == 0.0) {
        bphi_n[0] = 0.0;
      } else {
        bphi_n[0] = fpol / R;
      }

      // Calculate Bmag.
      double *bmag_n = gkyl_array_fetch(bmagzr_n, gkyl_range_idx(&nrange, idx));
      bmag_n[0] = sqrt(bpol_n[0] * bpol_n[0] + bphi_n[0] * bphi_n[0]);
    }
  }
  gkyl_nodal_ops_n2m(
    n2m_rz, &up->rzbasis, &up->rzgrid, &nrange, &up->rzlocal, 1, bmagzr_n, up->bmagzr, false
  );

  // Reflect B for double null.
  // Reflect DG coeffs rather than nodal data to avoid symmetry errors in n2m conversion.
  if (up->reflect) {
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &up->rzlocal);
    while (gkyl_range_iter_next(&iter)) {
      if (iter.idx[1] < gkyl_range_shape(&up->rzlocal, 1) / 2 + 1) {
        int idx_change[2] = {iter.idx[0], gkyl_range_shape(&up->rzlocal, 1) - iter.idx[1] + 1};
        const double *coeffs_ref =
          gkyl_array_cfetch(up->bmagzr, gkyl_range_idx(&up->rzlocal, iter.idx));
        double *coeffs = gkyl_array_fetch(up->bmagzr, gkyl_range_idx(&up->rzlocal, idx_change));
        up->rzbasis.flip_odd_sign(1, coeffs_ref, coeffs);
      }
    }
  }

  // Free n2m operators
  gkyl_nodal_ops_release(n2m_flux);
  gkyl_nodal_ops_release(n2m_rz);
  // Free nodal arrays
  gkyl_array_release(fpolflux_n);
  gkyl_array_release(fpolprimeflux_n);
  gkyl_array_release(psizr_n);
  gkyl_array_release(qflux_n);
  gkyl_array_release(bpolzr_n);
  gkyl_array_release(bphizr_n);
  gkyl_array_release(bmagzr_n);
  // Done reading the equilibrium and its optional material boundary.

  fclose(ptr);

  int num_max_xpts = 10;
  double Rxpt[num_max_xpts];
  double Zxpt[num_max_xpts];

  // Search the cubic flux first so its X-points can guide the local DG search.
  up->num_xpts_cubic = find_xpts_cubic(up, &source, Rxpt, Zxpt);
  up->Rxpt_cubic = gkyl_malloc(sizeof(double) * fmax(2, up->num_xpts_cubic));
  up->Zxpt_cubic = gkyl_malloc(sizeof(double) * fmax(2, up->num_xpts_cubic));
  // Use the same missing-value sentinel as the cubic coordinate diagnostics.
  for (int i = up->num_xpts_cubic; i < 2; ++i) {
    up->Rxpt_cubic[i] = DBL_MAX;
    up->Zxpt_cubic[i] = DBL_MAX;
  }
  for (int i = 0; i < up->num_xpts_cubic; i++) {
    up->Rxpt_cubic[i] = Rxpt[i];
    up->Zxpt_cubic[i] = Zxpt[i];
    // AS 9/24/24 This commented print statement is useful for checking the X-point Locations
    //  printf("cubic: Rxpt[%d] = %1.16f, Zxpt[%d] = %1.16f | psisep = %1.16f\n", i, up->Rxpt_cubic[i], i, up->Zxpt_cubic[i], up->psisep_cubic);
  }

  up->num_xpts =
    find_xpts(up, &source, up->num_xpts_cubic, up->Rxpt_cubic, up->Zxpt_cubic, Rxpt, Zxpt);
  if (up->reflect) {
    gkyl_array_release(source.flux);
  }
  up->Rxpt = gkyl_malloc(sizeof(double) * fmax(2, up->num_xpts));
  up->Zxpt = gkyl_malloc(sizeof(double) * fmax(2, up->num_xpts));
  // Callers index Rxpt[0]/Zxpt[0] unconditionally.  If no X-point was found (possible
  // once an X-point search region is supplied), leave NaN rather than whatever the
  // allocation happened to contain, so the failure surfaces instead of propagating
  // silently as a garbage position.
  for (int i = 0; i < (int)fmax(2, up->num_xpts); ++i) {
    up->Rxpt[i] = gkyl_get_dnan();
    up->Zxpt[i] = gkyl_get_dnan();
  }
  if (up->num_xpts == 0 && up->is_verbose) {
    fprintf(
      stdout,
      "EFIT_XPT no X-point found inside the supplied search region name=%s bound_n=%d cubic_n=%d\n",
      up->name, up->xpt_bound_n, up->num_xpts_cubic
    );
  }
  for (int i = 0; i < up->num_xpts; i++) {
    up->Rxpt[i] = Rxpt[i];
    up->Zxpt[i] = Zxpt[i];
    // AS 9/24/24 This commented print statement is useful for checking the X-point Locations
    //  printf("Rxpt[%d] = %1.16f, Zxpt[%d] = %1.16f | psisep = %1.16f\n", i, up->Rxpt[i], i, up->Zxpt[i], up->psisep);
  }

  return up;
}

gkyl_efit *
gkyl_efit_new(const struct gkyl_efit_inp *inp)
{
  gkyl_efit *lo = efit_new_impl(inp, false);
  if (!lo) {
    return NULL;
  }
  if (!inp->reflect) {
    efit_print_xpt_diagnostic(lo);
    return lo;
  }

  gkyl_efit *hi = efit_new_impl(inp, true);
  if (!hi) {
    gkyl_efit_release(lo);
    return NULL;
  }

  bool lo_cubic = lo->num_xpts_cubic > 0, hi_cubic = hi->num_xpts_cubic > 0;
  bool lo_ok = lo_cubic || lo->num_xpts > 0;
  bool hi_ok = hi_cubic || hi->num_xpts > 0;
  double psi_lo = lo_cubic ? lo->psisep_cubic : lo->psisep;
  double psi_hi = hi_cubic ? hi->psisep_cubic : hi->psisep;
  // A DG interpolant can have a saddle between monotone flux samples. If only
  // one half has a cubic X-point, keep it so cubic tracing can use that null.
  // Otherwise prefer the flux nearer the axis, keeping the lower half on a tie.
  //
  // What counts as a tie (2026-10-05, user decision): a difference the data do
  // not resolve.  Each half's X-point flux is known only as well as the two
  // representations of the same flux agree on it -- |psisep_cubic - psisep|,
  // quadratic against cubic -- so halves whose fluxes differ by no more than
  // the larger of those disagreements are a tie.  Before this, "strictly
  // nearer" let roundoff choose: STEP's reflected double null differs by
  // 4.9e-6 against a representation disagreement of 1.1e-5, and kept the
  // upper half; 9 NSTX-U shots are near-balanced double nulls the same way.
  // No threshold is set by hand; a half missing either X point has no
  // measured uncertainty and contributes none.
  double unc_lo = lo_cubic && lo->num_xpts > 0 ? fabs(lo->psisep_cubic - lo->psisep) : 0.0;
  double unc_hi = hi_cubic && hi->num_xpts > 0 ? fabs(hi->psisep_cubic - hi->psisep) : 0.0;
  bool tie = false, use_hi = hi_cubic;
  if (lo_cubic == hi_cubic) {
    double dist_lo = fabs(psi_lo - lo->simag), dist_hi = fabs(psi_hi - hi->simag);
    tie = lo_ok && hi_ok && fabs(dist_hi - dist_lo) <= fmax(unc_lo, unc_hi);
    use_hi = hi_ok && !tie && (!lo_ok || dist_hi < dist_lo);
  }

  static char last_filepath[1024] = {0};
  if (inp->is_verbose && strncmp(last_filepath, inp->filepath, sizeof(last_filepath)) != 0) {
    strncpy(last_filepath, inp->filepath, sizeof(last_filepath) - 1);
    last_filepath[sizeof(last_filepath) - 1] = '\0';
    fprintf(
      stdout,
      "EFIT_ACTIVE_HALF name=%s kept=%s mirrored_in_z=%d psi_axis=%.16e "
      "psi_xpt_lower=%.16e psi_xpt_upper=%.16e psi_boundary_file=%.16e "
      "xpt_found_lower=%d xpt_found_upper=%d unc_lower=%.3e unc_upper=%.3e tie=%d\n",
      lo->name, use_hi ? "upper" : "lower", use_hi ? 1 : 0, lo->simag, psi_lo, psi_hi, lo->sibry,
      lo_ok ? 1 : 0, hi_ok ? 1 : 0, unc_lo, unc_hi, tie ? 1 : 0
    );
    fflush(stdout);
  }

  gkyl_efit *keep = use_hi ? hi : lo;
  gkyl_efit_release(use_hi ? lo : hi);
  efit_print_xpt_diagnostic(keep);
  return keep;
}

void
gkyl_efit_get_psi_bounds(const gkyl_efit *up, double *simag, double *psisep)
{
  if (simag) {
    *simag = up->simag;
  }
  if (psisep) {
    *psisep = up->psisep;
  }
}

void
gkyl_efit_release(gkyl_efit *up)
{
  gkyl_free(up->Rxpt);
  gkyl_free(up->Zxpt);
  gkyl_free(up->Rxpt_cubic);
  gkyl_free(up->Zxpt_cubic);
  gkyl_free(up->limiter_R);
  gkyl_free(up->limiter_Z);
  gkyl_free(up->xpt_bound_R);
  gkyl_free(up->xpt_bound_Z);
  gkyl_array_release(up->psizr);
  gkyl_array_release(up->psizr_cubic);
  gkyl_array_release(up->bmagzr);
  gkyl_dg_basis_ops_evalf_release(up->evf);
  gkyl_array_release(up->fpolflux);
  gkyl_array_release(up->fpolprimeflux);
  gkyl_array_release(up->qflux);
  gkyl_free(up);
}

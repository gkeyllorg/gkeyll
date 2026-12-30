#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_evalf_def.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

// Object type.
typedef struct gkyl_binormal_shift gkyl_binormal_shift;

// Shift a 3D conf-space DG field along the binormal (shift_dir) coordinate by
// an amount that varies with the shear_dir and par_dir coordinates:
//   fout(x,y,z) = P[ fin(x, y - S(x,z), z) ],
// where P is the L2 projection onto the DG basis and y is periodic. For a
// tokamak with field-line label y = alpha and toroidal angle phi = alpha + nu(x,z),
// S = +nu maps a field from the alpha grid to the phi grid, and S = -nu maps it
// back.
//
// At each Gauss-Legendre node in par_dir the field is shifted with the exact
// subcell integrals of gkyl_twistshift_dg, and the shifted slices are projected
// back onto the par_dir basis. The operator is linear, conserves the integral
// of the field over the local range exactly, and is exact for fields that do not
// depend on shift_dir and for S = 0. The quadrature error from the variation of
// S within a par_dir cell decreases with num_quad. The resulting linear map is
// composed once at creation, so each advance is a single sweep over the cells.
struct gkyl_binormal_shift_inp {
  int shift_dir; // Direction of the shift (periodic).
  int shear_dir; // First direction the shift varies in.
  int par_dir; // Second direction the shift varies in.
  const struct gkyl_rect_grid *grid; // Conf-space grid.
  const struct gkyl_basis *basis; // Conf-space basis (3x, serendipity, p=1).
  const struct gkyl_range *local; // Range to shift (no ghosts in shift_dir and shear_dir).
  const struct gkyl_range *local_ext; // Range the arrays are defined on.
  evalf_t shift_func; // Shift S(xn), with xn = {shear_dir coord, par_dir coord}.
  void *shift_func_ctx; // Context for shift_func.
  int num_quad; // Gauss nodes per cell along par_dir (0 = default).
  bool use_gpu; // Whether to apply the shift on the GPU.
};

/**
 * Create a new binormal shift updater.
 *
 * @param inp Input parameters.
 * @return New updater pointer.
 */
struct gkyl_binormal_shift *gkyl_binormal_shift_inew(const struct gkyl_binormal_shift_inp *inp);

/**
 * Shift fin along the binormal direction and store the result in fout, over
 * the local range. Not in-place: fin and fout must be different arrays. Both
 * must have the same number of components, a multiple of basis->num_basis;
 * each block of num_basis components is shifted independently.
 *
 * @param up Binormal shift updater.
 * @param fin Input field.
 * @param fout Output (shifted) field.
 */
void gkyl_binormal_shift_advance(
  struct gkyl_binormal_shift *up, const struct gkyl_array *fin, struct gkyl_array *fout
);

/**
 * Free memory associated with the binormal shift updater.
 *
 * @param up Binormal shift updater.
 */
void gkyl_binormal_shift_release(struct gkyl_binormal_shift *up);

#pragma once

#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_basis.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_wave_geom.h>

// Object type
typedef struct gkyl_dg_calc_em_vars gkyl_dg_calc_em_vars;

// Input parameters of the EM variables updater.
struct gkyl_dg_calc_em_vars_inp {
  const struct gkyl_rect_grid
    *conf_grid; // Configuration space grid (for getting cell spacing and cell center)
  const struct gkyl_basis *cbasis; // Configuration space basis functions
  // Configuration space range to compute variables over
  // Note: This range sets the size of the bin_op memory and thus sets the
  // range over which the updater loops for the batched linear solves
  const struct gkyl_range *mem_range;
  double c; // Speed of light.
  // Orthonormal frames of the cell centers, one per direction (cdim struct gkyl_gr_face_frame per
  // cell of mem_range), in which the limiter decomposes the field: in flat space the triples of the
  // faces (gkyl_dg_calc_em_vars_flat_center_frame), in a curved spacetime the frames of the spatial
  // metric. NULL without the limiter.
  const struct gkyl_array *center_frame;
  // Volume element of the evolved field at the interior Gauss-Legendre nodes (2^cdim values per
  // cell of mem_range, positive, x slowest), or NULL. With it the limiter limits the field divided
  // by the volume element (see gkyl_dg_calc_em_vars_limiter).
  const struct gkyl_array *vol_nodal;
  // Optional parameter for changing diffusion in sloper limiter
  // by changing relationship between slopes and cell average differences.
  // By default, this factor is 1/sqrt(3) because cell_avg(f) = f0/sqrt(2^cdim)
  // and a cell slope estimate from two adjacent cells is (for the x variation):
  // integral(psi_1 [cell_avg(f_{i+1}) - cell_avg(f_{i})]*x) = sqrt(2^cdim)/sqrt(3)*[cell_avg(f_{i+1}) - cell_avg(f_{i})]
  // where psi_1 is the x cell slope basis in our orthonormal expansion psi_1 = sqrt(3)/sqrt(2^cdim)*x
  // This factor can be made smaller (larger) to increase (decrease) the diffusion from the slope limiter
  double limiter_fac;
  bool is_ExB; // bool to determine if updater is for computing E x B velocity
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create new updater to compute EM variables needed in 
 * updates and used for diagnostics. Supports:
 * 1. bvar = [b_i (3 components), b_i b_j (6 components)],
 * the magnetic field unit vector and unit tensor, b_i = B_i/|B|
 * 2. ExB = E x B/|B|^2, the E x B velocity 
 * 3. div(b)
 * 4. Slope limiter for EM variables using characteristic limiting of Maxwell's equations
 *    (polynomial order 1)
 * Free using gkyl_dg_calc_em_vars_release.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_em_vars_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_em_vars *gkyl_dg_calc_em_vars_inew(const struct gkyl_dg_calc_em_vars_inp *inp);

/**
 * Create new updater to compute EM variables on
 * NV-GPU. See inew() method for documentation.
 */
struct gkyl_dg_calc_em_vars *gkyl_dg_calc_em_vars_cu_dev_inew(
  const struct gkyl_dg_calc_em_vars_inp *inp
);

/**
 * Orthonormal frames of the cell centers in flat space, for the limiter: in each cell of the
 * range, the triples of its faces (gkyl_wave_cell_geom), with lapse and lenr 1 and zero shift.
 *
 * @param geom Wave geometry over the range.
 * @param range Range of the cells.
 * @param cdim Number of directions.
 * @param center_frame On output, cdim frames (struct gkyl_gr_face_frame) per cell (host array).
 */
void gkyl_dg_calc_em_vars_flat_center_frame(
  const struct gkyl_wave_geom *geom, const struct gkyl_range *range, int cdim,
  struct gkyl_array *center_frame
);

/**
 * Compute either
 * 1. The magnetic field unit vector (b_i = B_i/|B|, three components) and unit tensor (b_i b_j = B_i B_j/|B|^2, 6 components) 
 * 2. The ExB velocity (E x B/|B|^2, three components)
 * Note order of operations is designed to minimize aliasing errors
 * 1. Compute B_i B_j or numerator (E x B)_i and denominator (|B|^2) using weak multiplication 
 * 2. Compute unit tensor (b_i b_j = B_i B_j/|B|^2, 6 components) or (E x B/|B|^2) using either
 *    basis_inv operator (for p=1) or weak division (p>1)
 * 3. For bvar, project diagonal components of bb onto quadrature points, evaluate square root point wise, 
 *    and project back onto modal basis using basis_sqrt to obtain b_i (see gkyl_basis_*_sqrt.h in kernels/basis/)
 *
 * @param up             Updater for computing EM variables (contains range, pre-allocated memory, and pointers to kernels)
 * @param em             Input array which contain EM fields (Ex, Ey, Ez, Bx, By, Bz)
 * @param cell_avg_magB2 Array for storing boolean value of whether |B|^2 uses *only* cell averages 
 *                       to minimize positivity violations (default: false)
 * @param out            Output array of volume expansion of either magnetic field unit vector and unit tensor or E x B velocity
 * @param out_surf       Output array of surface expansion of EM variable
 */
void gkyl_dg_calc_em_vars_advance(
  struct gkyl_dg_calc_em_vars *up, const struct gkyl_array *em, struct gkyl_array *cell_avg_magB2,
  struct gkyl_array *out, struct gkyl_array *out_surf
);

/**
 * Compute div(b) and max(|b_i|) penalization
 *
 * @param up Updater for computing em variables 
 * @param conf_range Configuration space range
 * @param bvar_surf Input array of surface expansions of bvar
 * @param bvar Input array of volume expansion of bvar
 * @param max_b Output array of max(|b_i|) penalization
 * @param div_b Output array of div(b)
 */
void gkyl_dg_calc_em_vars_div_b(
  struct gkyl_dg_calc_em_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *bvar_surf, const struct gkyl_array *bvar, struct gkyl_array *max_b,
  struct gkyl_array *div_b
);

/**
 * Limit slopes for EM variables: the characteristic limiter of each direction, in the frame of the
 * cell center for the direction (center_frame). Polynomial order 1 only.
 *
 * With vol_nodal the limiter limits q = W/vol, the field W divided by the volume element at the
 * nodes, and adds to W the change vol (q_lim - q - beta) at the nodes, where the constant beta of
 * each component keeps its cell average: only the coefficients above the cell average of W change.
 * The ghost cells of em must hold their boundary values.
 *
 * @param up         Updater for computing em variables (created with center_frame)
 * @param conf_range Configuration space range
 * @param em         Input (and Output after limiting) array of em variables [Ex, Ey, Ez, Bx, By, Bz, phi, psi]
 */
void gkyl_dg_calc_em_vars_limiter(
  struct gkyl_dg_calc_em_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *em
);

/**
 * Delete pointer to updater to compute EM variables.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_calc_em_vars_release(struct gkyl_dg_calc_em_vars *up);

/**
 * Host-side wrappers for em vars operations on device
 */

void gkyl_dg_calc_em_vars_advance_cu(
  struct gkyl_dg_calc_em_vars *up, const struct gkyl_array *em, struct gkyl_array *cell_avg_magB2,
  struct gkyl_array *out, struct gkyl_array *out_surf
);

void gkyl_dg_calc_em_vars_div_b_cu(
  struct gkyl_dg_calc_em_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *bvar_surf, const struct gkyl_array *bvar, struct gkyl_array *max_b,
  struct gkyl_array *div_b
);

void gkyl_dg_calc_em_vars_limiter_cu(
  struct gkyl_dg_calc_em_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *em
);

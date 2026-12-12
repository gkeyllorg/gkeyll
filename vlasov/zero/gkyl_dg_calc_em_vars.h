#pragma once

#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_basis.h>
#include <gkyl_dg_metric_records.h>

// Object type
typedef struct gkyl_dg_calc_em_vars gkyl_dg_calc_em_vars;

// Input parameters of the EM limiter updater.
struct gkyl_dg_calc_em_vars_inp {
  const struct gkyl_basis *cbasis; // Configuration space basis functions (polynomial order 1).
  // Range of the field arrays: the limited cells and their neighbors.
  const struct gkyl_range *mem_range;
  double c; // Speed of light.
  // Records of the geometry over mem_range with the frames of the cell centers (with_center), in
  // which the limiter decomposes the field: in flat space the triples of the faces, in a curved
  // spacetime the frames of the spatial metric.
  const struct gkyl_dg_metric_records *records;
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
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create new updater to limit the slopes of the EM field with the characteristic limiter of
 * Maxwell's equations (polynomial order 1).
 * Free using gkyl_dg_calc_em_vars_release.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_em_vars_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_em_vars *gkyl_dg_calc_em_vars_inew(const struct gkyl_dg_calc_em_vars_inp *inp);

/**
 * Create new updater to limit the slopes of the EM field on NV-GPU. See inew() method for
 * documentation.
 */
struct gkyl_dg_calc_em_vars *gkyl_dg_calc_em_vars_cu_dev_inew(
  const struct gkyl_dg_calc_em_vars_inp *inp
);

/**
 * Limit slopes for EM variables: the characteristic limiter of each direction, in the frame of the
 * cell center for the direction (the records).
 *
 * With vol_nodal the limiter limits q = W/vol, the field W divided by the volume element at the
 * nodes, and adds to W the change vol (q_lim - q - beta) at the nodes, where the constant beta of
 * each component keeps its cell average: only the coefficients above the cell average of W change.
 * The ghost cells of em must hold their boundary values.
 *
 * @param up         Updater for limiting the EM field
 * @param conf_range Configuration space range
 * @param em         Input (and Output after limiting) array of em variables [Ex, Ey, Ez, Bx, By, Bz, phi, psi]
 */
void gkyl_dg_calc_em_vars_limiter(
  struct gkyl_dg_calc_em_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *em
);

/**
 * Delete pointer to updater to limit the EM field.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_calc_em_vars_release(struct gkyl_dg_calc_em_vars *up);

/**
 * Host-side wrapper for the limiter on device
 */
void gkyl_dg_calc_em_vars_limiter_cu(
  struct gkyl_dg_calc_em_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *em
);

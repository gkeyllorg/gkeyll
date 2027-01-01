#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

// Object type
typedef struct gkyl_dg_calc_pkpm_bvar gkyl_dg_calc_pkpm_bvar;

// Input packaged as a struct
struct gkyl_dg_calc_pkpm_bvar_inp {
  const struct gkyl_rect_grid *conf_grid; // Configuration-space grid.
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions (p=1 serendipity).
  // Records of the geometry of the configuration-space grid, with 2 nodes per direction in the
  // volume (the terms of the map at the volume nodes), which gkyl_dg_calc_pkpm_bvar_grad reads.
  const struct gkyl_dg_metric_records *records;
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create new updater to compute the magnetic field unit vector b = B/|B| for the
 * PKPM model by direct normalization at the 2^cdim Gauss-Legendre nodes of each cell,
 * interpolated to the p=1 modal basis.
 *
 * Policy for a vanishing field: at a node where |B| = 0 the unit vector is set to
 * zero; the number of such nodes encountered in the last advance is available through
 * gkyl_dg_calc_pkpm_bvar_num_null_b. Only p=1 serendipity bases are supported.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_pkpm_bvar_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_pkpm_bvar *gkyl_dg_calc_pkpm_bvar_inew(
  const struct gkyl_dg_calc_pkpm_bvar_inp *inp
);

/**
 * Create new updater to compute the magnetic field unit vector on NV-GPU.
 * See new() method for documentation.
 */
struct gkyl_dg_calc_pkpm_bvar *gkyl_dg_calc_pkpm_bvar_cu_dev_inew(
  const struct gkyl_dg_calc_pkpm_bvar_inp *inp
);

/**
 * Compute the magnetic field unit vector b = B/|B| (three p=1 components).
 *
 * @param up         Updater for computing the magnetic field unit vector.
 * @param conf_range Configuration space range to compute b over (the caller passes
 *                   the extended range when b is needed in ghost cells).
 * @param em         Input total electromagnetic field [Ex, Ey, Ez, Bx, By, Bz, phi, psi].
 * @param bvar       Output magnetic field unit vector [bx, by, bz].
 */
void gkyl_dg_calc_pkpm_bvar_advance(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, struct gkyl_array *bvar
);

/**
 * Compute d_t B/|B| at the 2^cdim Gauss-Legendre nodes where b = B/|B| is defined,
 * interpolated to p=1 with the same rule (the division by |B| is done at those nodes, as for b).
 * The first-harmonic force kernels form d_t b = (I - b b) . (d_t B/|B|) from it as a product
 * with the p=1 b at their own points. Zero at nodes where |B| = 0.
 *
 * @param up         Updater for computing the magnetic field unit vector.
 * @param conf_range Configuration space range.
 * @param em         Input physical electromagnetic field [Ex, Ey, Ez, Bx, By, Bz, phi, psi].
 * @param dt_em      Input time derivative of the physical field (the Maxwell right-hand side).
 * @param dtB_over_magB Output d_t B/|B| [x, y, z].
 * @return Number of null-field nodes.
 */
int gkyl_dg_calc_pkpm_bvar_dtB_over_magB(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, const struct gkyl_array *dt_em, struct gkyl_array *dtB_over_magB
);

/**
 * Host-side wrapper for computing d_t B/|B| on device.
 */
int gkyl_dg_calc_pkpm_bvar_dtB_over_magB_cu(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, const struct gkyl_array *dt_em, struct gkyl_array *dtB_over_magB
);

/**
 * Number of Gauss-Legendre nodes at which |B| vanished in the last advance
 * (b was set to zero there).
 *
 * @param up Updater for computing the magnetic field unit vector.
 * @return Number of null-field nodes in the last advance.
 */
int gkyl_dg_calc_pkpm_bvar_num_null_b(const struct gkyl_dg_calc_pkpm_bvar *up);

/**
 * Compute the weak (surface-averaged) gradient of b, the p=1 expansions of d b_j / d x_i for
 * each of the first cdim Cartesian directions i and each component j, stored per cell as
 * [direction][component][mode] (cdim * 3 * num_basis entries): the weak gradient along each
 * coordinate a of the grid with the average of the two traces at each face, d_a b_j, and at the
 * 2^cdim Gauss-Legendre nodes of the cell d b_j / d x_i = sum_a e^a_i d_a b_j with the dual
 * vectors e^a of the records, interpolated to p=1. The gradients of u, xi and rho are computed by
 * gkyl_dg_calc_pkpm_vars_in_cell_grad. It needs b in the neighbors of every cell of
 * conf_range. The kinetic mirror terms form div b from it.
 *
 * @param up         Updater for computing the magnetic field unit vector.
 * @param conf_range Configuration space range (interior cells).
 * @param bvar       Input magnetic field unit vector, defined on the extended range.
 * @param grad_b     Output weak gradient of b.
 */
void gkyl_dg_calc_pkpm_bvar_grad(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *bvar, struct gkyl_array *grad_b
);

/**
 * Host-side wrapper for computing the weak gradient of b on device.
 */
void gkyl_dg_calc_pkpm_bvar_grad_cu(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *bvar, struct gkyl_array *grad_b
);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_calc_pkpm_bvar_release(struct gkyl_dg_calc_pkpm_bvar *up);

/**
 * Host-side wrapper for computing the magnetic field unit vector on device.
 */
void gkyl_dg_calc_pkpm_bvar_advance_cu(
  struct gkyl_dg_calc_pkpm_bvar *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, struct gkyl_array *bvar
);

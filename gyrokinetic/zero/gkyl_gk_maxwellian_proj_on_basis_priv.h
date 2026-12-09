// Private header: not for direct use
#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_gk_maxwellian_moments.h>
#include <gkyl_gk_maxwellian_proj_on_basis.h>
#include <gkyl_mat.h>
#include <gkyl_mat_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <assert.h>

GKYL_CU_DH static inline void
comp_to_phys(
  int ndim, const double *eta, const double *GKYL_RESTRICT dx, const double *GKYL_RESTRICT xc,
  double *GKYL_RESTRICT xout
)
{
  for (int d = 0; d < ndim; ++d) {
    xout[d] = 0.5 * dx[d] * eta[d] + xc[d];
  }
}

static inline void
copy_idx_arrays(int cdim, int pdim, const int *cidx, const int *vidx, int *out)
{
  for (int i = 0; i < cdim; ++i) {
    out[i] = cidx[i];
  }
  for (int i = cdim; i < pdim; ++i) {
    out[i] = vidx[i - cdim];
  }
}

// GPU projection specialized for 3x2v p1 (gk_maxwellian_proj_on_basis_3x2v_cu.cu),
// 2x2v p1 (gk_max_proj_2x2v_cu.cu) and 1x2v p1
// (gk_maxwellian_proj_on_basis_1x2v_cu.cu).
struct gk_max_proj_3x2v;
struct gk_max_proj_2x2v;
#ifdef GKYL_HAVE_CUDA
#include <gkyl_gk_maxwellian_proj_on_basis_1x2v_priv.h>
#endif

struct gkyl_gk_maxwellian_proj_on_basis {
  struct gkyl_rect_grid phase_grid;
  int cdim; // Configuration-space dimension
  int pdim; // Phase-space dimension
  int vdim; // Velocity-space dimension

  struct gkyl_basis conf_basis; // Configuration-space basis
  struct gkyl_basis phase_basis; // Phase-space basis
  int num_conf_basis; // number of Configuration-space basis functions
  int num_phase_basis; // number of Phase-space basis functions

  const struct gkyl_velocity_map *vel_map; // Velocity space mapping object.

  int num_comp; // Number of moments needed in Maxwellian projection
  double mass; // Species mass
  bool bimaxwellian; // Boolean for whether we are projecting a bi-Maxwellian.
  bool use_gpu; // Boolean if we are performing projection on device.

  struct gkyl_range conf_qrange; // Range of Configuration-space ordinates.
  struct gkyl_range phase_qrange; // Range of Phase-space ordinates.

  // for quadrature in Phase-space
  int tot_quad; // total number of Phase-space quadrature points
  struct gkyl_array *ordinates; // Phase-space ordinates for quadrature
  struct gkyl_array *weights; // Phase-space weights for quadrature
  struct gkyl_array *basis_at_ords; // Phase-space basis functions at ordinates

  // for quadrature in Configuration-space
  int tot_conf_quad; // total number of Configuration-space quadrature points
  struct gkyl_array *conf_ordinates; // Configuration-space ordinates for quadrature
  struct gkyl_array *conf_weights; // weights for Configuration-space quadrature
  struct gkyl_array *conf_basis_at_ords; // Configuration-space basis functions at ordinates

  struct gkyl_array *fun_at_ords; // function LTE distribution evaluated at
  // ordinates in a cell.

  int *p2c_qidx; // Mapping between Configuration-space and Phase-space ordinates.
  struct gkyl_array *f_maxwellian_quad; // Array keeping f_lte at phase-space quadrature nodes
  struct gkyl_array *moms_maxwellian_quad; // Array keeping moms_lte (n, V_drift, T/m)
  // at configuration-space quadrature nodes
  struct gkyl_array *expamp_quad; // Array keeping exponential pre-factor
  // at configuration-space quadrature nodes
  struct gkyl_array *bmag_quad; // magnetic field magnitude at configuration-space quadrature nodes
  struct gkyl_array *jacobtot_quad; // total Jacobian at configuration-space quadrature nodes

  struct gkyl_gk_maxwellian_moments
    *moments_up; // LTE moment calculation routine for computing density
  struct gkyl_array *num_ratio; // Number density ratio: num_ratio = n_target/n0
  struct gkyl_dg_bin_op_mem *mem; // bin_op memory to compute ratio and rescale distribution function

  struct gkyl_mat_mm_array_mem *phase_nodal_to_modal_mem; // structure of data which converts
  // stores the info to convert phase
  // space nodal to modal gkyl arrays

  struct gk_max_proj_3x2v *proj_3x2v; // GPU projection specialized for 3x2v p1, or NULL (then
  // the GPU projection uses the generic kernels and the arrays above).
#ifdef GKYL_HAVE_CUDA
  struct gk_max_proj_2x2v *proj_2x2v; // GPU projection specialized for 2x2v p1, or NULL.
  struct gk_max_proj_1x2v *proj_1x2v; // GPU projection specialized for 1x2v p1, or NULL.
#endif
};

#ifdef GKYL_HAVE_CUDA
/**
 * True iff up's GPU projection is the specialized 2x2v p1 path. Positive activation probe.
 *
 * @param up Projection updater.
 * @return true if the specialized 2x2v p1 projection is active.
 */
bool gkyl_gk_maxwellian_proj_on_basis_is_fast_cu(const struct gkyl_gk_maxwellian_proj_on_basis *up);

/**
 * Create the GPU projection of a Maxwellian specialized for 3x2v p1 (serendipity configuration
 * basis, GK hybrid phase basis, Gauss-Legendre nodes), which computes in one kernel what
 * gkyl_gk_maxwellian_proj_on_basis_advance_cu computes with the generic kernels. Returns NULL for
 * any other basis, quadrature or node numbering, for a bi-Maxwellian and with divide_jacobgeo.
 *
 * @param inp Input of the projection updater
 * @param ordinates_ho Phase-space quadrature ordinates (host array)
 * @param conf_ordinates_ho Configuration-space quadrature ordinates (host array)
 * @param conf_basis_at_ords_ho Configuration basis functions at the ordinates (host array)
 * @param nodal_to_modal_ho Nodal-to-modal matrix of the phase-space quadrature (host matrix)
 * @return New specialized projection, or NULL
 */
struct gk_max_proj_3x2v *gk_max_proj_3x2v_cu_dev_new(
  const struct gkyl_gk_maxwellian_proj_on_basis_inp *inp, const struct gkyl_array *ordinates_ho,
  const struct gkyl_array *conf_ordinates_ho, const struct gkyl_array *conf_basis_at_ords_ho,
  const struct gkyl_mat *nodal_to_modal_ho
);

/**
 * Project the Maxwellian of moms_maxwellian and correct its density with up's specialized
 * projection (up->proj_3x2v): the contract of gkyl_gk_maxwellian_proj_on_basis_advance on the
 * cells of phase_range, whose configuration cells must be in conf_range.
 *
 * @param up Projection updater with a specialized projection
 * @param phase_range Phase-space range
 * @param conf_range Configuration-space range
 * @param moms_maxwellian Moments (n, upar, T/m) (device array)
 * @param use_jacobtot Weight the exponential by the total Jacobian instead of bmag
 * @param f_maxwellian Output distribution function (device array)
 */
void gk_max_proj_3x2v_advance_cu(
  const struct gkyl_gk_maxwellian_proj_on_basis *up, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *moms_maxwellian, bool use_jacobtot,
  struct gkyl_array *f_maxwellian
);

/**
 * Delete a specialized projection.
 *
 * @param proj Specialized projection to delete
 */
void gk_max_proj_3x2v_release(struct gk_max_proj_3x2v *proj);

/**
 * Create the GPU projection of a Maxwellian specialized for 2x2v p1 (serendipity configuration
 * basis, GK hybrid phase basis, Gauss-Legendre or positivity nodes), which computes in one kernel
 * what gkyl_gk_maxwellian_proj_on_basis_advance_cu computes with the generic kernels. Returns
 * NULL for any other basis, quadrature or node numbering.
 *
 * @param inp Input of the projection updater
 * @param ordinates_ho Phase-space quadrature ordinates (host array)
 * @param conf_ordinates_ho Configuration-space quadrature ordinates (host array)
 * @param conf_basis_at_ords_ho Configuration basis functions at the ordinates (host array)
 * @param nodal_to_modal_ho Nodal-to-modal matrix of the phase-space quadrature (host matrix)
 * @return New specialized projection, or NULL
 */
struct gk_max_proj_2x2v *gk_max_proj_2x2v_cu_dev_new(
  const struct gkyl_gk_maxwellian_proj_on_basis_inp *inp, const struct gkyl_array *ordinates_ho,
  const struct gkyl_array *conf_ordinates_ho, const struct gkyl_array *conf_basis_at_ords_ho,
  const struct gkyl_mat *nodal_to_modal_ho
);

/**
 * Project the Maxwellian of moms_maxwellian and correct its density with up's specialized
 * projection (up->proj_2x2v).
 *
 * @param up Projection updater with a specialized projection
 * @param phase_range Phase-space range
 * @param conf_range Configuration-space range
 * @param moms_maxwellian Moments (n, upar, T/m) (device array)
 * @param use_jacobtot Weight the exponential by the total Jacobian instead of bmag
 * @param f_maxwellian Output distribution function (device array)
 */
void gk_max_proj_2x2v_advance_cu(
  const struct gkyl_gk_maxwellian_proj_on_basis *up, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *moms_maxwellian, bool use_jacobtot,
  struct gkyl_array *f_maxwellian
);

/**
 * Delete a specialized projection.
 *
 * @param proj Specialized projection to delete
 */
void gk_max_proj_2x2v_release(struct gk_max_proj_2x2v *proj);

/**
 * Evaluate geometry variables at configuration-space quadrature points on the GPU.
 *
 * @param up Projection updater storing the quadrature-point values.
 * @param conf_range Configuration-space range over which to evaluate geometry.
 * @param bmag Magnetic-field magnitude in configuration-space DG representation.
 * @param jacobtot Total Jacobian in configuration-space DG representation.
 */
void gkyl_gk_maxwellian_proj_on_basis_geom_quad_vars_cu(
  gkyl_gk_maxwellian_proj_on_basis *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *bmag, const struct gkyl_array *jacobtot
);

/**
 * Project a Maxwellian or bi-Maxwellian distribution on the GPU and correct its density.
 *
 * @param up Projection updater to run.
 * @param phase_range Phase-space range over which to project.
 * @param conf_range Configuration-space range for the primitive moments.
 * @param moms_maxwellian Primitive moments (n, upar, T/m) or (n, upar, Tpar/m, Tperp/m).
 * @param use_jacobtot Whether to use the total Jacobian instead of only the
 *   velocity-space Jacobian in the exponential weighting.
 * @param f_maxwellian Output Maxwellian or bi-Maxwellian distribution.
 */
void gkyl_gk_maxwellian_proj_on_basis_advance_cu(
  gkyl_gk_maxwellian_proj_on_basis *up, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *moms_maxwellian, bool use_jacobtot,
  struct gkyl_array *f_maxwellian
);
#endif

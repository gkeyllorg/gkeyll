#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_eqn_type.h>
#include <gkyl_evalf_def.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

// Object type
typedef struct gkyl_proj_on_basis gkyl_proj_on_basis;

// Types for various kernels.
typedef void (*proj_on_basis_c2p_t)(const double *xcomp, double *xphys, void *ctx);

// input packaged as a struct
struct gkyl_proj_on_basis_inp {
  const struct gkyl_rect_grid *grid; // grid on which to project
  const struct gkyl_basis *basis; // basis functions

  enum gkyl_quad_type qtype; // quadrature to use

  int num_quad; // number of quadrature points
  int num_ret_vals; // number of return values in eval function
  evalf_t eval; // function to project
  void *ctx; // function context

  proj_on_basis_c2p_t c2p_func; // Function that transforms a set of ndim
  // computational coordinates to physical ones.
  void *c2p_func_ctx; // Context for c2p_func.

  // True if eval and c2p_func (with their contexts) may run concurrently on
  // several host threads, each call with its own output buffer. When true,
  // gkyl_proj_on_basis_advance_staged projects device outputs across host
  // worker threads. Default false runs every call sequentially on the caller.
  bool eval_thread_safe;
};

/**
 * Create new updater to project function on basis functions on a
 * grid. Free using gkyl_proj_on_basis_release method.
 *
 * @param inp Input parameters
 * @return New updater pointer.
 */
gkyl_proj_on_basis *gkyl_proj_on_basis_inew(const struct gkyl_proj_on_basis_inp *inp);

/**
 * Create new updater to project function on basis functions on a
 * grid, passing inputs separately. Free using gkyl_proj_on_basis_release method.
 *
 * @param grid Grid object
 * @param basis Basis functions to project on
 * @param num_quad Number of quadrature nodes
 * @param num_ret_vals Number of values 'eval' sets
 * @param eval Function to project.
 * @param ctx Context for function evaluation. Can be NULL.
 * @return New updater pointer.
 */
gkyl_proj_on_basis *gkyl_proj_on_basis_new(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *basis, int num_quad, int num_ret_vals,
  evalf_t eval, void *ctx
);

/**
 * Compute projection on basis. The update_rng MUST be a sub-range of
 * the range on which the array is defined. That is, it must be either
 * the same range as the array range, or one created using the
 * gkyl_sub_range_init method.
 *
 * @param pob Project on basis updater to run
 * @param tm Time at which projection must be computed
 * @param update_rng Range on which to run projection.
 * @param out Output array
 */
void gkyl_proj_on_basis_advance(
  const gkyl_proj_on_basis *pob, double tm, const struct gkyl_range *update_rng,
  struct gkyl_array *out
);

/**
 * Compute projection on basis into either a host or device output array.
 * For host outputs, this forwards directly to gkyl_proj_on_basis_advance.
 * For device outputs, cells are projected on the host in row-major chunks
 * bounded by max(8 MiB, one cell of out), copied to the device, and scattered
 * into out so only owned cells of update_rng and their leading projected
 * components are modified. Every other element of out is preserved, including
 * writes made during eval.
 *
 * When pob was created with eval_thread_safe set to true, each chunk's owned
 * cells are split across host worker threads with the calling thread's
 * floating-point environment (rounding mode and x86 MXCSR FTZ/DAZ) propagated
 * so results match host projection bit for bit while eval runs concurrently.
 * When eval_thread_safe is false, eval runs sequentially in the same count and
 * order as gkyl_proj_on_basis_advance. Because device staging allocates
 * temporary buffers and performs synchronous H2D copies, calling this on a
 * device output during CUDA Graph capture marks the capture aborted and
 * returns without modifying out.
 *
 * @param pob Project on basis updater to run
 * @param tm Time at which projection must be computed
 * @param update_rng Range on which to run projection (same contract as gkyl_proj_on_basis_advance).
 * @param out Output array (host or device)
 */
void gkyl_proj_on_basis_advance_staged(
  const gkyl_proj_on_basis *pob, double tm, const struct gkyl_range *update_rng,
  struct gkyl_array *out
);

/**
 * Perform the quadrature in the proj_on_basis procedure.
 * Intended for systems that can't perform the whole procedure in _advance.
 *
 * @param up Project on basis updater.
 * @param fun_at_ords Function evaluated at ordinates in one cell.
 * @param f Output projected function in one cell.
 */
void gkyl_proj_on_basis_quad(
  const gkyl_proj_on_basis *up, const struct gkyl_array *fun_at_ords, double *f
);

/**
 * Return the total number of quadrature points/ordinates.
 *
 * @param up Project on basis updater.
 * @return Number of ordinates.
 */
int gkyl_proj_on_basis_get_tot_quad(const gkyl_proj_on_basis *up);

/**
 * Get the coordinates of a given ordinate.
 *
 * @param up Project on basis updater.
 * @param node Index indicate the desired node.
 * @return Node coordinates.
 */
double *gkyl_proj_on_basis_fetch_ordinate(const gkyl_proj_on_basis *up, long node);

/**
 * Delete updater.
 *
 * @param pob Updater to delete.
 */
void gkyl_proj_on_basis_release(gkyl_proj_on_basis *pob);

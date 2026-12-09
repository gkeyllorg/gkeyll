#pragma once

#include <gkyl_range.h>
#include <gkyl_basis.h>
#include <gkyl_array.h>
#include <gkyl_rect_grid.h>
#include <gkyl_evalf_def.h>
#include <gkyl_mat.h>
#include <assert.h>

// Object type
typedef struct gkyl_twistshift_dg gkyl_twistshift_dg;

// Workspace shared by twist-shift updaters that are advanced one after another on
// one stream (see gkyl_twistshift_dg_ws_new).
typedef struct gkyl_twistshift_dg_ws gkyl_twistshift_dg_ws;

struct gkyl_twistshift_dg_inp {
  int bc_dir; // Direction in which to apply this BC.
  int shift_dir; // Direction of the shift.
  int shear_dir; // Direction in which the shift varies (shear).
  enum gkyl_edge_loc edge; // Edge of to apply this BC at (lower/upper).
  int cdim; // Configuration space dimensions.
  const struct gkyl_range *bcdir_ext_update_r; // Local range where to apply BC, extended in bc_dir.
  const int *num_ghost; // Number of ghost cells in each direction.
  const struct gkyl_basis *basis; // Basis of the field shifted.
  const struct gkyl_rect_grid *grid; // Grid the field shifted is defined on.
  evalf_t shift_func; // Function defining the shift.
  void *shift_func_ctx; // Context for shift_func.
  struct gkyl_array *shift_dg; // Discretized shift.
  bool use_gpu; // Whether to apply the BC using the GPU.
  // Optional inputs:
  int shift_poly_order; // Basis order for the DG representation of the shift.
  gkyl_mat_mm_mem *mm_mem; // Optional shared mat-mat multiply memory (created locally if NULL).
  gkyl_twistshift_dg_ws *workspace; // Optional shared workspace (matrices owned if NULL).
};

/**
 * Create a workspace for twist-shift updaters that are advanced one after another on
 * one stream (never concurrently). Updaters created with it lay their transient
 * distribution and contribution matrices over two buffers sized for the largest of
 * them, and share the (immutable) subcell integral matrices when they compute them from
 * identical inputs (twist-shift grid and ranges, DG shift, basis, directions and edge).
 * Updaters and workspace are reference counted and may be released in any order.
 *
 * @param use_gpu Whether the updaters run on the GPU.
 * @return New workspace.
 */
gkyl_twistshift_dg_ws *gkyl_twistshift_dg_ws_new(bool use_gpu);

/**
 * Acquire a reference to the workspace.
 *
 * @param ws Workspace.
 * @return ws
 */
gkyl_twistshift_dg_ws *gkyl_twistshift_dg_ws_acquire(gkyl_twistshift_dg_ws *ws);

/**
 * Release a reference to the workspace (NULL is ignored).
 *
 * @param ws Workspace.
 */
void gkyl_twistshift_dg_ws_release(gkyl_twistshift_dg_ws *ws);

/**
 * Number of elements in each shared buffer (0 until an updater is first advanced).
 *
 * @param ws Workspace.
 * @return Buffer capacity.
 */
size_t gkyl_twistshift_dg_ws_capacity(const gkyl_twistshift_dg_ws *ws);

/**
 * Number of distinct subcell integral matrix sets held for sharing.
 *
 * @param ws Workspace.
 * @return Number of shared matrix sets.
 */
int gkyl_twistshift_dg_ws_num_shared_mats(const gkyl_twistshift_dg_ws *ws);

/**
 * Whether two updaters use the same subcell integral matrices (object).
 *
 * @param a Updater.
 * @param b Updater.
 * @return True if the matrices are shared.
 */
bool gkyl_twistshift_dg_shares_mats(const gkyl_twistshift_dg *a, const gkyl_twistshift_dg *b);

/**
 * Create a new updater to apply twist-shift BCs.
 *
 * @param inp twistshift_dg_inp struct containing the inputs to the updater.
 * @return New updater pointer.
 */
struct gkyl_twistshift_dg *gkyl_twistshift_dg_inew(const struct gkyl_twistshift_dg_inp *inp);

/**
 * Create a new updater to apply twist-shift BCs, passing each argument separately.
 *
 * @param bc_dir Direction in which to apply this BC.
 * @param shift_dir Direction of the shift.
 * @param shear_dir Direction in which the shift varies (shear).
 * @param edge Edge to apply this BC at (lower/upper).
 * @param cdim Configuration space dimensions.
 * @param bcdir_ext_update_r Local range where to apply BC, extended in bc_dir.
 * @param num_ghost Number of ghost cells in each direction.
 * @param basis Basis of the field shifted.
 * @param grid Grid the field shifted is defined on.
 * @param shift_func Function defining the shift.
 * @param shift_func_ctx Context for shift_func.
 * @param shift_dg Discretized shift.
 * @param shift_poly_order Basis order for the DG representation of the shift (optional).
 * @param use_gpu Whether to apply the BC using the GPU.
 * @return New updater pointer.
 */
struct gkyl_twistshift_dg *gkyl_twistshift_dg_new(
  int bc_dir, int shift_dir, int shear_dir, enum gkyl_edge_loc edge, int cdim,
  const struct gkyl_range *bcdir_ext_update_r, const int *num_ghost, const struct gkyl_basis *basis,
  const struct gkyl_rect_grid *grid, evalf_t shift_func, void *shift_func_ctx,
  struct gkyl_array *shift_dg, int shift_poly_order, bool use_gpu
);

/**
 * Apply the twist-shift. It assumes that periodicity along bc_dir has been
 * applied to the donor field. Can be used in-place.
 *
 * @param up Twist-shift BC updater object.
 * @param fdo Donor field.
 * @param ftar Target field.
 */
void gkyl_twistshift_dg_advance(
  struct gkyl_twistshift_dg *up, struct gkyl_array *fdo, struct gkyl_array *ftar
);

/**
 * Return pointers to the discretized shift, its range, and grid and basis.
 *
 * Pointer to shift_dg needs to be released with gkyl_array_release.
 *
 * @param up Twist-shift BC updater object.
 * @param shear_grid Grid on which shift is defined.
 * @param shear_r Range for the shift.
 * @param shift_b Basis shift_dg coefficients are expanded on.
 * @return Discretized shift.
 */
struct gkyl_array *gkyl_twistshift_dg_get_shift_objects(
  struct gkyl_twistshift_dg *up, struct gkyl_rect_grid *shear_grid, struct gkyl_range *shear_r,
  struct gkyl_basis *shift_b
);

/**
 * Free memory associated with twistshift_dg updater.
 *
 * @param up BC updater.
 */
void gkyl_twistshift_dg_release(struct gkyl_twistshift_dg *up);

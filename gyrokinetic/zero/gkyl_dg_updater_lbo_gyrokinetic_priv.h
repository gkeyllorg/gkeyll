#pragma once

// Private header, not for direct use in user code.

#include <gkyl_basis.h>
#include <gkyl_dg_lbo_gyrokinetic_diff.h>
#include <gkyl_dg_lbo_gyrokinetic_drag.h>
#include <gkyl_dg_updater_collisions_priv.h>
#include <gkyl_dg_updater_lbo_gyrokinetic.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_velocity_map.h>

struct dg_updater_lbo_gyrokinetic;

// Computes the LBO RHS and CFL rate on update_rng (the contract of
// gkyl_dg_updater_lbo_gyrokinetic_advance) and adds the time it takes to the timers.
typedef void (*dg_updater_lbo_gyrokinetic_advance_t)(
  struct dg_updater_lbo_gyrokinetic *up, const struct gkyl_range *update_rng,
  const struct gkyl_array *fin, struct gkyl_array *cflrate, struct gkyl_array *rhs
);

// What the device kernel specialized for 3x2v p1 reads: the fields and constants the drag ([0])
// and diffusion ([1]) equations hold, with the device arrays.
struct dg_updater_lbo_gyrokinetic_3x2v_inp {
  struct gkyl_range conf_range; // Range indexing the configuration-space fields.
  struct gkyl_range vel_range; // Velocity-space range of the velocity map (vmap, vmap_prime).
  struct gkyl_range jacobvel_range; // Phase-space range of the velocity map (jacobvel).
  const struct gkyl_array *vmap, *vmap_prime, *jacobvel; // Velocity map.
  const struct gkyl_array *bmag_inv; // 1/|B|.
  // Sum of collision frequencies, sum of nu-weighted primitive moments and M2 of the species.
  const struct gkyl_array *nu_sum[2], *nu_prim_moms_sum[2], *m2self[2];
  double mass; // Species mass.
  double vpar_max, vpar_max_sq; // Largest |vpar| of the grid and its square (cell admission).
  int num_cbasis; // Number of configuration-space basis functions.
};

// The gyrokinetic LBO updater: the collision-updater object the API hands out (drag and diffusion
// equations, their hyper-DG solvers and the timers) and the advance chosen at creation, either the
// two hyper-DG passes or a device kernel that adds both terms (whose time counts as drag time).
struct dg_updater_lbo_gyrokinetic {
  struct gkyl_dg_updater_collisions coll;
  struct gkyl_rect_grid grid; // Phase-space grid.
  dg_updater_lbo_gyrokinetic_advance_t advance;
  struct dg_updater_lbo_gyrokinetic_3x2v_inp inp_3x2v; // Inputs of the 3x2v device kernel.
};

#ifdef GKYL_HAVE_CUDA
/**
 * Select the device LBO RHS specialized for 3x2v p1 (serendipity configuration basis, hybrid phase
 * basis): one kernel that adds, cell by cell, the drag volume and vpar and mu surface terms and then
 * the diffusion ones, as the two hyper-DG passes do (zero-flux vpar and mu faces), with the generated
 * kernels called directly and inlined, so no array lives in local memory; the RHS equals that of the
 * two passes to roundoff, not bit for bit (see dg_updater_lbo_gyrokinetic_3x2v_cu.cu). Returns NULL
 * (use the hyper-DG passes) for any other dimensionality or basis.
 *
 * @param cbasis Configuration-space basis
 * @param pbasis Phase-space basis
 * @param conf_range Configuration-space range given to the equations
 * @param drag_inp Auxiliary fields of the drag equation
 * @param diff_inp Auxiliary fields of the diffusion equation
 * @param mass Species mass
 * @param gk_geom Geometry object
 * @param vel_map Velocity map (identity or not decides the diffusion kernels)
 * @param inp On output (if selected), the inputs of the specialized kernel
 * @return Specialized advance, or NULL
 */
dg_updater_lbo_gyrokinetic_advance_t gkyl_dg_updater_lbo_gyrokinetic_3x2v_select_cu(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis,
  const struct gkyl_range *conf_range,
  const struct gkyl_dg_lbo_gyrokinetic_drag_auxfields *drag_inp,
  const struct gkyl_dg_lbo_gyrokinetic_diff_auxfields *diff_inp, double mass,
  const struct gk_geometry *gk_geom, const struct gkyl_velocity_map *vel_map,
  struct dg_updater_lbo_gyrokinetic_3x2v_inp *inp
);
#endif

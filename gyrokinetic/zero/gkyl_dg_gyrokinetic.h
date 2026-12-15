#pragma once

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_eqn_type.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_velocity_map.h>
#include <gkyl_range.h>

// Struct containing the pointers to auxiliary fields.
struct gkyl_dg_gyrokinetic_auxfields {
  const struct gkyl_array *flux_surf; // Pointer to surface expansion of phase space flux.
  const struct gkyl_array *phi; // Pointer to electrostatic potential.
  // Number of mu cells phi depends on (0 or 1 if it does not depend on mu). If greater than 1,
  // phi has num_mu*num_basis components, the coefficients in the j-th mu cell starting at
  // j*num_basis (num_basis being the number of configuration space basis functions).
  int num_mu;
  const struct gkyl_array *apar; // Pointer to A_\parallel.
  const struct gkyl_array *apardot; // Pointer to d(A_parallel)/dt.
  // Pointer to the background distribution (only used by, and required for, the delta-f model).
  const struct gkyl_array *f0;
};

/**
 * Create a new Gyrokinetic equation object.
 *
 * @param cbasis Configuration space basis functions
 * @param pbasis Phase-space basis functions
 * @param conf_range Configuration space range for use in indexing EM field
 * @param phase_range Phase space range for use in indexing surface expansion of flx
 * @param charge Species charge
 * @param mass Species mass
 * @param collless_type Type of collisionless terms.
 * @param no_by Whether to neglect the toroidal field (set b_y=0).
 * @param complete_em Whether to compute RHS star (i.e. ES + Apardot) RHS for electromagnetic simulations.
 * @param deltaf Whether to evolve the full distribution or its perturbation around a static
 *   background (delta-f), with or without the nonlinear terms.
 * @param gk_geom Geometry struct
 * @param vel_map Velocity space mapping object.
 * @param use_gpu Boolean to determine if gyrokinetic equation object is on device
 * @return Pointer to Gyrokinetic equation object
 */
struct gkyl_dg_eqn *gkyl_dg_gyrokinetic_new(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis,
  const struct gkyl_range *conf_range, const struct gkyl_range *phase_range, const double charge,
  const double mass, enum gkyl_gk_collisionless_type collless_type, const bool no_by,
  const bool complete_em, enum gkyl_gk_deltaf_type deltaf, const struct gk_geometry *gk_geom,
  const struct gkyl_velocity_map *vel_map, bool use_gpu
);

/**
 * Set the auxiliary fields (e.g. EM fields) needed in computing
 * gyrokinetic updates.
 *
 * @param eqn Equation pointer.
 * @param auxfields Pointer to struct of aux fields.
 */
void gkyl_gyrokinetic_set_auxfields(
  const struct gkyl_dg_eqn *eqn, struct gkyl_dg_gyrokinetic_auxfields auxin
);

#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_range.h>
#include <gkyl_vlasov_velocity_map.h>

// Input packaged as a struct
struct gkyl_dg_lbo_pkpm_nodal_inp {
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions (p=1 serendipity).
  const struct gkyl_basis *phase_basis; // Phase-space basis functions (p=1 serendipity hybrid).
  const struct gkyl_range *conf_range; // Configuration-space range for indexing nu and prim_moms.
  const struct gkyl_range *vel_range; // Velocity-space range of the velocity map.
  const struct gkyl_vlasov_velocity_map
    *vel_map; // Velocity map of the normalized velocity (the identity map on a uniform grid).
  const struct gkyl_array *nu; // Collision frequency at the configuration-space nodes.
  const struct gkyl_array *prim_moms; // Nodal drift and thermal speed squared [u, vtsq] in w units.
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create a new equation object for the Lenard-Bernstein (Dougherty) operator of the PKPM
 * distributions in the configuration-nodal, velocity-modal form (gkyl_dg_conf_nodal):
 *
 *   d_w[(nu w - nu u) h + nu vtsq d_w h]
 *
 * on each of the 8 blocks h = [F, G, M0_perp (3), N_perp (3)], with zero flux at the ends of the
 * velocity grid, plus the couplings 2 (nu vtsq F - nu G) on G, -nu M0_perp on M0_perp and
 * 4 nu vtsq M0_perp - 3 nu N_perp on N_perp. Drag and diffusion are one equation. Its kernels
 * act in the velocity alone and are applied at each node of a configuration-space cell with the
 * node's nu, u and vtsq, which at p=1 equals the Galerkin form of the operator. A node whose
 * vtsq is not between 0 and the square of the largest velocity of the grid is skipped.
 *
 * The velocity grid is the image of the computational one under the velocity map, linear in each
 * cell, and the blocks are stored with its Jacobian (a constant of the cell). The terms of one
 * cell act on the stored blocks with the physical center w_c and width dw of the cell; at a
 * velocity face each of the two cells is divided by its Jacobian, and the value and slope of the
 * diffusion come from the polynomial recovered on the two physical cells.
 *
 * The CFL rate of a phase-space cell is the largest over its nodes of
 * 2.5 (2/dw) nu |u - w_c| + 3 nu + 9 (2/dw)^2 nu vtsq.
 *
 * @param inp Input parameters defined in gkyl_dg_lbo_pkpm_nodal_inp struct.
 * @return Pointer to the equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_lbo_pkpm_nodal_inew(const struct gkyl_dg_lbo_pkpm_nodal_inp *inp);

/**
 * Create the equation object on NV-GPU. See the inew method for documentation.
 *
 * @param inp Input parameters defined in gkyl_dg_lbo_pkpm_nodal_inp struct.
 * @return Pointer to the equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_lbo_pkpm_nodal_cu_dev_inew(const struct gkyl_dg_lbo_pkpm_nodal_inp *inp
);

#pragma once

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_eqn_type.h>
#include <gkyl_range.h>

// Input packaged as a struct
struct gkyl_dg_pkpm_fluid_inp {
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions.
  const struct gkyl_range *conf_range; // Configuration-space range for indexing the configuration-space arrays.
  const struct gkyl_array *dual; // Dual vectors of the grid, [e^d_x, e^d_y, e^d_z] per direction d.
  const struct gkyl_array *vlasov_pkpm_moms; // Kinetic coupling moments [p_par, p_perp, q_par, q_perp, s (3), r (3)].
  const struct gkyl_array *bvar; // Magnetic field unit vector [bx, by, bz].
  const struct gkyl_array *b_contra; // Components of b along the dual vectors of the grid, e^d . b (cdim).
  const struct gkyl_array *u; // Flow velocity [ux, uy, uz].
  const struct gkyl_array *u_contra; // Components of u along the dual vectors of the grid, e^d . u (cdim).
  const struct gkyl_array *fluid_flux_surf; // Modal expansion of the fluid fluxes on the faces.
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create a new equation object for the fluid system [rho, rho ux, rho uy, rho uz, E] of the
 * PKPM solver on the computational grid. The volume terms are integral(d_d phi e^d . M),
 * integral(d_d phi (M_i u^d + (P . e^d)_i)) and integral(d_d phi (u^d E + u . P . e^d + q . e^d)),
 * integrated exactly: d_d is the derivative along the coordinates of the grid, e^d the dual
 * vector of direction d, and u^d = e^d . u, b^d = e^d . b the components of the flow and of the
 * field direction along it. The pressure tensor and the heat flux, formed from the
 * Jacobian-weighted kinetic coupling moments and b, are contracted as
 * P . e^d = p_perp e^d + (p_par - p_perp) b b^d + s b^d + b (e^d . s) and
 * q . e^d = b^d (q_par + 2 q_perp)/2 + e^d . r. The surface term scatters the stored fluxes
 * [F_rho, F_x, F_y, F_z, F_E].
 *
 * @param inp Input parameters defined in gkyl_dg_pkpm_fluid_inp struct.
 * @return Pointer to the equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_pkpm_fluid_inew(const struct gkyl_dg_pkpm_fluid_inp *inp);

/**
 * Create a new equation object for the fluid system on NV-GPU.
 * See new() method for documentation.
 */
struct gkyl_dg_eqn *gkyl_dg_pkpm_fluid_cu_dev_inew(const struct gkyl_dg_pkpm_fluid_inp *inp);

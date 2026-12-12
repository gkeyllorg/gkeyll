#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_range.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Auxiliary arrays of the special relativistic Euler equations of an ultra-relativistic gas as
// passed through the fluid updater (aux_inp of gkyl_dg_updater_fluid_inp).
struct gkyl_dg_sr_ultra_rel_euler_auxfields {
  const struct gkyl_array *prim; // Node primitive variables (see gkyl_dg_sr_ultra_rel_euler_inp).
};

// Input packaged as a struct
struct gkyl_dg_sr_ultra_rel_euler_inp {
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  const struct gkyl_range
    *conf_range; // Configuration-space range for indexing prim and the position-map Jacobian.
  const struct gkyl_wv_eqn *wv_eqn; // Ultra-relativistic SR Euler wave equation object.
  // Wave geometry of the faces, on the range of the arrays (required).
  const struct gkyl_wave_geom *geom;
  // Configuration-space position map (required). On a non-identity map the state is the physical
  // one and each cell has its physical size J_d dx_d (constant J_d per cell), so the update is the
  // rate of the physical state.
  const struct gkyl_vlasov_position_map *pos_map;
  // Primitive variables at the 2^cdim interior Gauss-Legendre nodes of each cell, in the node order
  // of gkyl_dg_conf_nodal and in blocks [v_x, v_y, v_z, p, 1/W^2], as computed by
  // gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance (required).
  const struct gkyl_array *prim;
  // Numerical fluxes on the lower faces of each cell, filled by gkyl_dg_conf_flux_surf before the
  // surface terms are evaluated (required).
  const struct gkyl_array *conf_flux_surf;
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create a new equation object of the special relativistic Euler equations of an
 * ultra-relativistic gas, [E, S_x, S_y, S_z] (gkyl_wv_sr_ultra_rel_euler.h), at polynomial order
 * 1. The volume term is the Gauss-Legendre quadrature of the flux at the interior nodes, with the
 * primitive variables recovered there; the surface term reads the numerical fluxes stored on the
 * faces, which gkyl_dg_conf_flux_surf fills with the face-flux term of the object: the Riemann
 * solver of the wave equation object at each surface node, with the CFL rate
 * (2p+1) s max(1/J_l, 1/J_r)/dx of the face (J the position-map Jacobian of its two cells, s the
 * largest speed of the solver over the nodes). There is no boundary surface term (absorbing walls
 * are not supported).
 *
 * @param inp Input parameters defined in gkyl_dg_sr_ultra_rel_euler_inp struct.
 * @return Pointer to the equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_sr_ultra_rel_euler_inew(const struct gkyl_dg_sr_ultra_rel_euler_inp *inp
);

/**
 * Create a new equation object of the special relativistic Euler equations of an
 * ultra-relativistic gas that lives on NV-GPU: the arrays and the position map of the input are on
 * the device.
 *
 * @param inp Input parameters defined in gkyl_dg_sr_ultra_rel_euler_inp struct.
 * @return Pointer to the equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_sr_ultra_rel_euler_cu_dev_inew(
  const struct gkyl_dg_sr_ultra_rel_euler_inp *inp
);

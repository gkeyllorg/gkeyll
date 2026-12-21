#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_range.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Input packaged as a struct
struct gkyl_dg_mhd_inp {
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  const struct gkyl_range *conf_range; // Configuration-space range for indexing the arrays.
  // Newtonian (gkyl_wv_mhd) or special relativistic (gkyl_wv_sr_mhd) MHD wave equation object,
  // with the GLM correction or no divergence scheme (the eight-wave scheme is finite-volume only).
  const struct gkyl_wv_eqn *wv_eqn;
  // Wave geometry of the faces, on the range of the arrays (required).
  const struct gkyl_wave_geom *geom;
  // Configuration-space position map (required). On a non-identity map the state is the physical
  // one and each cell has its physical size J_d dx_d (constant J_d per cell), so the update is the
  // rate of the physical state.
  const struct gkyl_vlasov_position_map *pos_map;
  // Numerical fluxes on the lower faces of each cell, filled by gkyl_dg_conf_flux_surf before the
  // surface terms are evaluated (required).
  const struct gkyl_array *conf_flux_surf;
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create a new ideal MHD equation object at polynomial order 1, for the Newtonian state
 * [rho, rho u_i, E, B_i, psi] (gkyl_wv_mhd.h, E with psi^2/2) or the special relativistic one
 * [D, S_i, tau, B_i, psi] (gkyl_wv_sr_mhd.h). The volume term is the Gauss-Legendre quadrature of
 * the flux at the interior nodes (in SR with one primitive recovery per node); the surface term
 * reads the numerical fluxes stored on the faces, which gkyl_dg_conf_flux_surf fills with the
 * face-flux term of the object: the Riemann solver of the wave equation object (Lax, HLL, Roe,
 * and in Newtonian MHD HLLD) at each surface node, with the GLM waves of speed c_h, and the CFL
 * rate (2p+1) s max(1/J_l, 1/J_r)/dx of the face (J the position-map Jacobian of its two cells, s
 * the largest speed of the solver over the nodes, at least c_h with GLM). The speed c_h of the GLM
 * correction is that of gkyl_dg_mhd_set_glm_ch (initially that of the wave equation object). The
 * damping of psi is a source of the app (gkyl_dg_calc_mhd_vars_eqn_source). There is no boundary
 * surface term.
 *
 * @param inp Input parameters defined in gkyl_dg_mhd_inp struct.
 * @return Pointer to the MHD equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_mhd_inew(const struct gkyl_dg_mhd_inp *inp);

/**
 * Create a new ideal MHD equation object that lives on NV-GPU: the arrays and the position map of
 * the input are on the device.
 *
 * @param inp Input parameters defined in gkyl_dg_mhd_inp struct.
 * @return Pointer to the MHD equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_mhd_cu_dev_inew(const struct gkyl_dg_mhd_inp *inp);

/**
 * Set the speed of the GLM correction of the volume and face-flux terms (on the host object and on
 * its device copy). It must stay the same over the stages of a time step.
 *
 * @param eqn MHD equation object.
 * @param glm_ch Speed c_h (ignored without GLM).
 */
void gkyl_dg_mhd_set_glm_ch(struct gkyl_dg_eqn *eqn, double glm_ch);

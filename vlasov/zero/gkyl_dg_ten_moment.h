#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_range.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Input packaged as a struct
struct gkyl_dg_ten_moment_inp {
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  const struct gkyl_range *conf_range; // Configuration-space range for indexing the arrays.
  const struct gkyl_wv_eqn *wv_eqn; // Ten-moment wave equation object (gkyl_wv_ten_moment).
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
 * Create a new ten-moment equation object at polynomial order 1, for the state
 * [rho, rho u_i, P_ij] (gkyl_wv_ten_moment.h, P = p + rho u u in the order 11, 12, 13, 22, 23, 33).
 * The volume term is the Gauss-Legendre quadrature of the flux at the interior nodes; the surface
 * term reads the numerical fluxes stored on the faces, which gkyl_dg_conf_flux_surf fills with the
 * face-flux term of the object: the Riemann solver of the wave equation object (Roe or Lax) at
 * each surface node, and the CFL rate (2p+1) s max(1/J_l, 1/J_r)/dx of the face (J the
 * position-map Jacobian of its two cells, s the largest speed of the solver and of the states over
 * the nodes). The closure (the relaxation of p to isotropy) and the rotation of p in a magnetic
 * field are sources of the app (gkyl_dg_calc_ten_moment_vars_pressure_source). There is no
 * boundary surface term.
 *
 * @param inp Input parameters defined in gkyl_dg_ten_moment_inp struct.
 * @return Pointer to the ten-moment equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_ten_moment_inew(const struct gkyl_dg_ten_moment_inp *inp);

/**
 * Create a new ten-moment equation object that lives on NV-GPU: the arrays and the position map of
 * the input are on the device.
 *
 * @param inp Input parameters defined in gkyl_dg_ten_moment_inp struct.
 * @return Pointer to the ten-moment equation object.
 */
struct gkyl_dg_eqn *gkyl_dg_ten_moment_cu_dev_inew(const struct gkyl_dg_ten_moment_inp *inp);

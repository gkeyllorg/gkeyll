#include <gkyl_advection_kernels.h> 
#include <gkyl_basis_tensor_3x_p2_surfx2_eval_quad.h> 
#include <gkyl_basis_tensor_3x_p2_upwind_quad_to_modal.h> 
GKYL_CU_DH double advection_flux_surfy_3x_tensor_p2(const double *dx, const double *u_l, const double *u_r, const double *f_l, const double *f_r, double* GKYL_RESTRICT flux) 
{ 
  // dx[NDIM]: Cell spacing.
  // u_l/r:  Advection velocity in the cells left/right of the interface.
  // f_l/r:  Advected function in the cells left/right of the interface.
  // flux:   Output surface expansion of the upwind flux (9 modes).
  // Returns the CFL rate of the interface.

  const double *u_l_dir = &u_l[27]; 
  const double *u_r_dir = &u_r[27]; 
  double u_face = 0.0, f_face_l = 0.0, f_face_r = 0.0, amax = 0.0; 
  double flux_quad[9] = {0.0}; 

  u_face = 0.5*(tensor_3x_p2_surfx2_eval_quad_node_0_r(u_l_dir) + tensor_3x_p2_surfx2_eval_quad_node_0_l(u_r_dir)); 
  f_face_l = tensor_3x_p2_surfx2_eval_quad_node_0_r(f_l); 
  f_face_r = tensor_3x_p2_surfx2_eval_quad_node_0_l(f_r); 
  amax = fmax(amax, fabs(u_face)); 
  flux_quad[0] = 0.5*u_face*(f_face_r + f_face_l) - 0.5*fabs(u_face)*(f_face_r - f_face_l); 

  u_face = 0.5*(tensor_3x_p2_surfx2_eval_quad_node_1_r(u_l_dir) + tensor_3x_p2_surfx2_eval_quad_node_1_l(u_r_dir)); 
  f_face_l = tensor_3x_p2_surfx2_eval_quad_node_1_r(f_l); 
  f_face_r = tensor_3x_p2_surfx2_eval_quad_node_1_l(f_r); 
  amax = fmax(amax, fabs(u_face)); 
  flux_quad[1] = 0.5*u_face*(f_face_r + f_face_l) - 0.5*fabs(u_face)*(f_face_r - f_face_l); 

  u_face = 0.5*(tensor_3x_p2_surfx2_eval_quad_node_2_r(u_l_dir) + tensor_3x_p2_surfx2_eval_quad_node_2_l(u_r_dir)); 
  f_face_l = tensor_3x_p2_surfx2_eval_quad_node_2_r(f_l); 
  f_face_r = tensor_3x_p2_surfx2_eval_quad_node_2_l(f_r); 
  amax = fmax(amax, fabs(u_face)); 
  flux_quad[2] = 0.5*u_face*(f_face_r + f_face_l) - 0.5*fabs(u_face)*(f_face_r - f_face_l); 

  u_face = 0.5*(tensor_3x_p2_surfx2_eval_quad_node_3_r(u_l_dir) + tensor_3x_p2_surfx2_eval_quad_node_3_l(u_r_dir)); 
  f_face_l = tensor_3x_p2_surfx2_eval_quad_node_3_r(f_l); 
  f_face_r = tensor_3x_p2_surfx2_eval_quad_node_3_l(f_r); 
  amax = fmax(amax, fabs(u_face)); 
  flux_quad[3] = 0.5*u_face*(f_face_r + f_face_l) - 0.5*fabs(u_face)*(f_face_r - f_face_l); 

  u_face = 0.5*(tensor_3x_p2_surfx2_eval_quad_node_4_r(u_l_dir) + tensor_3x_p2_surfx2_eval_quad_node_4_l(u_r_dir)); 
  f_face_l = tensor_3x_p2_surfx2_eval_quad_node_4_r(f_l); 
  f_face_r = tensor_3x_p2_surfx2_eval_quad_node_4_l(f_r); 
  amax = fmax(amax, fabs(u_face)); 
  flux_quad[4] = 0.5*u_face*(f_face_r + f_face_l) - 0.5*fabs(u_face)*(f_face_r - f_face_l); 

  u_face = 0.5*(tensor_3x_p2_surfx2_eval_quad_node_5_r(u_l_dir) + tensor_3x_p2_surfx2_eval_quad_node_5_l(u_r_dir)); 
  f_face_l = tensor_3x_p2_surfx2_eval_quad_node_5_r(f_l); 
  f_face_r = tensor_3x_p2_surfx2_eval_quad_node_5_l(f_r); 
  amax = fmax(amax, fabs(u_face)); 
  flux_quad[5] = 0.5*u_face*(f_face_r + f_face_l) - 0.5*fabs(u_face)*(f_face_r - f_face_l); 

  u_face = 0.5*(tensor_3x_p2_surfx2_eval_quad_node_6_r(u_l_dir) + tensor_3x_p2_surfx2_eval_quad_node_6_l(u_r_dir)); 
  f_face_l = tensor_3x_p2_surfx2_eval_quad_node_6_r(f_l); 
  f_face_r = tensor_3x_p2_surfx2_eval_quad_node_6_l(f_r); 
  amax = fmax(amax, fabs(u_face)); 
  flux_quad[6] = 0.5*u_face*(f_face_r + f_face_l) - 0.5*fabs(u_face)*(f_face_r - f_face_l); 

  u_face = 0.5*(tensor_3x_p2_surfx2_eval_quad_node_7_r(u_l_dir) + tensor_3x_p2_surfx2_eval_quad_node_7_l(u_r_dir)); 
  f_face_l = tensor_3x_p2_surfx2_eval_quad_node_7_r(f_l); 
  f_face_r = tensor_3x_p2_surfx2_eval_quad_node_7_l(f_r); 
  amax = fmax(amax, fabs(u_face)); 
  flux_quad[7] = 0.5*u_face*(f_face_r + f_face_l) - 0.5*fabs(u_face)*(f_face_r - f_face_l); 

  u_face = 0.5*(tensor_3x_p2_surfx2_eval_quad_node_8_r(u_l_dir) + tensor_3x_p2_surfx2_eval_quad_node_8_l(u_r_dir)); 
  f_face_l = tensor_3x_p2_surfx2_eval_quad_node_8_r(f_l); 
  f_face_r = tensor_3x_p2_surfx2_eval_quad_node_8_l(f_r); 
  amax = fmax(amax, fabs(u_face)); 
  flux_quad[8] = 0.5*u_face*(f_face_r + f_face_l) - 0.5*fabs(u_face)*(f_face_r - f_face_l); 

  tensor_3x_p2_upwind_quad_to_modal(flux_quad, flux); 

  return 5.0*amax/dx[1]; 
} 

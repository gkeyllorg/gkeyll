#include <gkyl_advection_kernels.h> 
#include <gkyl_basis_ser_1x_p3_surfx1_eval_quad.h> 
GKYL_CU_DH double advection_flux_surfx_1x_ser_p3(const double *dx, const double *u_l, const double *u_r, const double *f_l, const double *f_r, double* GKYL_RESTRICT flux) 
{ 
  // dx[NDIM]: Cell spacing.
  // u_l/r:  Advection velocity in the cells left/right of the interface.
  // f_l/r:  Advected function in the cells left/right of the interface.
  // flux:   Output surface expansion of the upwind flux (1 modes).
  // Returns the CFL rate of the interface.

  const double *u_l_dir = &u_l[0]; 
  const double *u_r_dir = &u_r[0]; 
  double u_face = 0.0, f_face_l = 0.0, f_face_r = 0.0, amax = 0.0; 

  u_face = 0.5*(ser_1x_p3_surfx1_eval_quad_node_0_r(u_l_dir) + ser_1x_p3_surfx1_eval_quad_node_0_l(u_r_dir)); 
  f_face_l = ser_1x_p3_surfx1_eval_quad_node_0_r(f_l); 
  f_face_r = ser_1x_p3_surfx1_eval_quad_node_0_l(f_r); 
  amax = fmax(amax, fabs(u_face)); 
  flux[0] = 0.5*u_face*(f_face_r + f_face_l) - 0.5*fabs(u_face)*(f_face_r - f_face_l); 

  return 7.0*amax/dx[0]; 
} 

#include <gkyl_dg_gr_maxwell_kernels.h> 
GKYL_CU_DH double gr_maxwell_pole_flux_x_2x_tensor_p1(const double *dxv, const double *jacob_pos_l, 
  const double *jacob_pos_r, const double *flux_l, const double *flux_r, const double *max_alpha_quad, 
  const double *field_no_J_con_l, const double *field_no_J_con_r, double* GKYL_RESTRICT conf_flux_surf) 
{ 
  // dxv:                Cell spacing.
  // jacob_pos_l/r:      Position-map Jacobians of the cells left/right of the face.
  // flux_l/r:           Coordinate fluxes of the two sides at the 2 surface nodes (8 components).
  // max_alpha_quad:     Largest speed at each surface node.
  // field_no_J_con_l/r: [D^x, D^y, D^z, B^x, B^y, B^z, phi, psi] times the position-map Jacobian,
  //                     without sqrt(gamma), on the two sides.
  // conf_flux_surf:     Output surface expansion of the numerical flux, along the coordinate
  //                     direction (8 components, 2 modes each).
  // Returns the CFL rate of the face.

  double dx10 = 2.0/dxv[0]; 
  const double jacob_pos_l_inv = 1.0/jacob_pos_l[0]; 
  const double jacob_pos_r_inv = 1.0/jacob_pos_r[0]; 

  double flux_n[16]; 
  double alpha_max = 0.0; 
  for (int i=0; i<8; ++i) {
    const double *em_no_J_l = &field_no_J_con_l[i*4]; 
    const double *em_no_J_r = &field_no_J_con_r[i*4]; 
    const double *flux_l_quad = &flux_l[i*2]; 
    const double *flux_r_quad = &flux_r[i*2]; 
    double U_l_quad = 0.0; 
    double U_r_quad = 0.0; 
    alpha_max = fmax(alpha_max, fabs(max_alpha_quad[0])); 
    U_l_quad = jacob_pos_l_inv*(-(0.8660254037844386*em_no_J_l[3])-0.5*em_no_J_l[2]+0.8660254037844386*em_no_J_l[1]+0.5*em_no_J_l[0]); 
    U_r_quad = jacob_pos_r_inv*(0.8660254037844386*em_no_J_r[3]-0.5*em_no_J_r[2]-0.8660254037844386*em_no_J_r[1]+0.5*em_no_J_r[0]); 
    flux_n[0+i*2] = 0.5*((flux_r_quad[0] + flux_l_quad[0]) - fabs(max_alpha_quad[0])*(U_r_quad - U_l_quad)); 
    alpha_max = fmax(alpha_max, fabs(max_alpha_quad[1])); 
    U_l_quad = jacob_pos_l_inv*(0.8660254037844386*em_no_J_l[3]+0.5*em_no_J_l[2]+0.8660254037844386*em_no_J_l[1]+0.5*em_no_J_l[0]); 
    U_r_quad = jacob_pos_r_inv*(-(0.8660254037844386*em_no_J_r[3])+0.5*em_no_J_r[2]-0.8660254037844386*em_no_J_r[1]+0.5*em_no_J_r[0]); 
    flux_n[1+i*2] = 0.5*((flux_r_quad[1] + flux_l_quad[1]) - fabs(max_alpha_quad[1])*(U_r_quad - U_l_quad)); 
  }

  conf_flux_surf[0] = 0.7071067811865475*flux_n[1]+0.7071067811865475*flux_n[0]; 
  conf_flux_surf[1] = 0.7071067811865475*flux_n[1]-0.7071067811865475*flux_n[0]; 
  conf_flux_surf[2] = 0.7071067811865475*flux_n[3]+0.7071067811865475*flux_n[2]; 
  conf_flux_surf[3] = 0.7071067811865475*flux_n[3]-0.7071067811865475*flux_n[2]; 
  conf_flux_surf[4] = 0.7071067811865475*flux_n[5]+0.7071067811865475*flux_n[4]; 
  conf_flux_surf[5] = 0.7071067811865475*flux_n[5]-0.7071067811865475*flux_n[4]; 
  conf_flux_surf[6] = 0.7071067811865475*flux_n[7]+0.7071067811865475*flux_n[6]; 
  conf_flux_surf[7] = 0.7071067811865475*flux_n[7]-0.7071067811865475*flux_n[6]; 
  conf_flux_surf[8] = 0.7071067811865475*flux_n[9]+0.7071067811865475*flux_n[8]; 
  conf_flux_surf[9] = 0.7071067811865475*flux_n[9]-0.7071067811865475*flux_n[8]; 
  conf_flux_surf[10] = 0.7071067811865475*flux_n[11]+0.7071067811865475*flux_n[10]; 
  conf_flux_surf[11] = 0.7071067811865475*flux_n[11]-0.7071067811865475*flux_n[10]; 
  conf_flux_surf[12] = 0.7071067811865475*flux_n[13]+0.7071067811865475*flux_n[12]; 
  conf_flux_surf[13] = 0.7071067811865475*flux_n[13]-0.7071067811865475*flux_n[12]; 
  conf_flux_surf[14] = 0.7071067811865475*flux_n[15]+0.7071067811865475*flux_n[14]; 
  conf_flux_surf[15] = 0.7071067811865475*flux_n[15]-0.7071067811865475*flux_n[14]; 

  return 1.5*dx10*fmax(jacob_pos_l_inv,jacob_pos_r_inv)*alpha_max;
} 

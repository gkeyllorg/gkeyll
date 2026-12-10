#include <gkyl_dg_gr_maxwell_kernels.h> 
GKYL_CU_DH double gr_maxwell_pole_flux_z_3x_tensor_p1(const double *dxv, const double *jacob_pos_l, 
  const double *jacob_pos_r, const double *flux_l, const double *flux_r, const double *max_alpha_quad, 
  const double *field_no_J_con_l, const double *field_no_J_con_r, double* GKYL_RESTRICT conf_flux_surf) 
{ 
  // dxv:                Cell spacing.
  // jacob_pos_l/r:      Position-map Jacobians of the cells left/right of the face.
  // flux_l/r:           Coordinate fluxes of the two sides at the 4 surface nodes (8 components).
  // max_alpha_quad:     Largest speed at each surface node.
  // field_no_J_con_l/r: [D^x, D^y, D^z, B^x, B^y, B^z, phi, psi] times the position-map Jacobian,
  //                     without sqrt(gamma), on the two sides.
  // conf_flux_surf:     Output surface expansion of the numerical flux, along the coordinate
  //                     direction (8 components, 4 modes each).
  // Returns the CFL rate of the face.

  double dx12 = 2.0/dxv[2]; 
  const double jacob_pos_l_inv = 1.0/jacob_pos_l[4]; 
  const double jacob_pos_r_inv = 1.0/jacob_pos_r[4]; 

  double flux_n[32]; 
  double alpha_max = 0.0; 
  for (int i=0; i<8; ++i) {
    const double *em_no_J_l = &field_no_J_con_l[i*8]; 
    const double *em_no_J_r = &field_no_J_con_r[i*8]; 
    const double *flux_l_quad = &flux_l[i*4]; 
    const double *flux_r_quad = &flux_r[i*4]; 
    double U_l_quad = 0.0; 
    double U_r_quad = 0.0; 
    alpha_max = fmax(alpha_max, fabs(max_alpha_quad[0])); 
    U_l_quad = jacob_pos_l_inv*(0.6123724356957944*em_no_J_l[7]-0.6123724356957944*em_no_J_l[6]-0.6123724356957944*em_no_J_l[5]+0.3535533905932737*em_no_J_l[4]+0.6123724356957944*em_no_J_l[3]-0.3535533905932737*em_no_J_l[2]-0.3535533905932737*em_no_J_l[1]+0.3535533905932737*em_no_J_l[0]); 
    U_r_quad = jacob_pos_r_inv*(-(0.6123724356957944*em_no_J_r[7])+0.6123724356957944*em_no_J_r[6]+0.6123724356957944*em_no_J_r[5]+0.3535533905932737*em_no_J_r[4]-0.6123724356957944*em_no_J_r[3]-0.3535533905932737*em_no_J_r[2]-0.3535533905932737*em_no_J_r[1]+0.3535533905932737*em_no_J_r[0]); 
    flux_n[0+i*4] = 0.5*((flux_r_quad[0] + flux_l_quad[0]) - fabs(max_alpha_quad[0])*(U_r_quad - U_l_quad)); 
    alpha_max = fmax(alpha_max, fabs(max_alpha_quad[1])); 
    U_l_quad = jacob_pos_l_inv*(-(0.6123724356957944*em_no_J_l[7])+0.6123724356957944*em_no_J_l[6]-0.6123724356957944*em_no_J_l[5]-0.3535533905932737*em_no_J_l[4]+0.6123724356957944*em_no_J_l[3]+0.3535533905932737*em_no_J_l[2]-0.3535533905932737*em_no_J_l[1]+0.3535533905932737*em_no_J_l[0]); 
    U_r_quad = jacob_pos_r_inv*(0.6123724356957944*em_no_J_r[7]-0.6123724356957944*em_no_J_r[6]+0.6123724356957944*em_no_J_r[5]-0.3535533905932737*em_no_J_r[4]-0.6123724356957944*em_no_J_r[3]+0.3535533905932737*em_no_J_r[2]-0.3535533905932737*em_no_J_r[1]+0.3535533905932737*em_no_J_r[0]); 
    flux_n[1+i*4] = 0.5*((flux_r_quad[1] + flux_l_quad[1]) - fabs(max_alpha_quad[1])*(U_r_quad - U_l_quad)); 
    alpha_max = fmax(alpha_max, fabs(max_alpha_quad[2])); 
    U_l_quad = jacob_pos_l_inv*(-(0.6123724356957944*em_no_J_l[7])-0.6123724356957944*em_no_J_l[6]+0.6123724356957944*em_no_J_l[5]-0.3535533905932737*em_no_J_l[4]+0.6123724356957944*em_no_J_l[3]-0.3535533905932737*em_no_J_l[2]+0.3535533905932737*em_no_J_l[1]+0.3535533905932737*em_no_J_l[0]); 
    U_r_quad = jacob_pos_r_inv*(0.6123724356957944*em_no_J_r[7]+0.6123724356957944*em_no_J_r[6]-0.6123724356957944*em_no_J_r[5]-0.3535533905932737*em_no_J_r[4]-0.6123724356957944*em_no_J_r[3]-0.3535533905932737*em_no_J_r[2]+0.3535533905932737*em_no_J_r[1]+0.3535533905932737*em_no_J_r[0]); 
    flux_n[2+i*4] = 0.5*((flux_r_quad[2] + flux_l_quad[2]) - fabs(max_alpha_quad[2])*(U_r_quad - U_l_quad)); 
    alpha_max = fmax(alpha_max, fabs(max_alpha_quad[3])); 
    U_l_quad = jacob_pos_l_inv*(0.6123724356957944*em_no_J_l[7]+0.6123724356957944*em_no_J_l[6]+0.6123724356957944*em_no_J_l[5]+0.3535533905932737*em_no_J_l[4]+0.6123724356957944*em_no_J_l[3]+0.3535533905932737*em_no_J_l[2]+0.3535533905932737*em_no_J_l[1]+0.3535533905932737*em_no_J_l[0]); 
    U_r_quad = jacob_pos_r_inv*(-(0.6123724356957944*em_no_J_r[7])-0.6123724356957944*em_no_J_r[6]-0.6123724356957944*em_no_J_r[5]+0.3535533905932737*em_no_J_r[4]-0.6123724356957944*em_no_J_r[3]+0.3535533905932737*em_no_J_r[2]+0.3535533905932737*em_no_J_r[1]+0.3535533905932737*em_no_J_r[0]); 
    flux_n[3+i*4] = 0.5*((flux_r_quad[3] + flux_l_quad[3]) - fabs(max_alpha_quad[3])*(U_r_quad - U_l_quad)); 
  }

  conf_flux_surf[0] = 0.5*flux_n[3]+0.5*flux_n[2]+0.5*flux_n[1]+0.5*flux_n[0]; 
  conf_flux_surf[1] = 0.5*flux_n[3]+0.5*flux_n[2]-0.5*flux_n[1]-0.5*flux_n[0]; 
  conf_flux_surf[2] = 0.5*flux_n[3]-0.5*flux_n[2]+0.5*flux_n[1]-0.5*flux_n[0]; 
  conf_flux_surf[3] = 0.5*flux_n[3]-0.5*flux_n[2]-0.5*flux_n[1]+0.5*flux_n[0]; 
  conf_flux_surf[4] = 0.5*flux_n[7]+0.5*flux_n[6]+0.5*flux_n[5]+0.5*flux_n[4]; 
  conf_flux_surf[5] = 0.5*flux_n[7]+0.5*flux_n[6]-0.5*flux_n[5]-0.5*flux_n[4]; 
  conf_flux_surf[6] = 0.5*flux_n[7]-0.5*flux_n[6]+0.5*flux_n[5]-0.5*flux_n[4]; 
  conf_flux_surf[7] = 0.5*flux_n[7]-0.5*flux_n[6]-0.5*flux_n[5]+0.5*flux_n[4]; 
  conf_flux_surf[8] = 0.5*flux_n[11]+0.5*flux_n[10]+0.5*flux_n[9]+0.5*flux_n[8]; 
  conf_flux_surf[9] = 0.5*flux_n[11]+0.5*flux_n[10]-0.5*flux_n[9]-0.5*flux_n[8]; 
  conf_flux_surf[10] = 0.5*flux_n[11]-0.5*flux_n[10]+0.5*flux_n[9]-0.5*flux_n[8]; 
  conf_flux_surf[11] = 0.5*flux_n[11]-0.5*flux_n[10]-0.5*flux_n[9]+0.5*flux_n[8]; 
  conf_flux_surf[12] = 0.5*flux_n[15]+0.5*flux_n[14]+0.5*flux_n[13]+0.5*flux_n[12]; 
  conf_flux_surf[13] = 0.5*flux_n[15]+0.5*flux_n[14]-0.5*flux_n[13]-0.5*flux_n[12]; 
  conf_flux_surf[14] = 0.5*flux_n[15]-0.5*flux_n[14]+0.5*flux_n[13]-0.5*flux_n[12]; 
  conf_flux_surf[15] = 0.5*flux_n[15]-0.5*flux_n[14]-0.5*flux_n[13]+0.5*flux_n[12]; 
  conf_flux_surf[16] = 0.5*flux_n[19]+0.5*flux_n[18]+0.5*flux_n[17]+0.5*flux_n[16]; 
  conf_flux_surf[17] = 0.5*flux_n[19]+0.5*flux_n[18]-0.5*flux_n[17]-0.5*flux_n[16]; 
  conf_flux_surf[18] = 0.5*flux_n[19]-0.5*flux_n[18]+0.5*flux_n[17]-0.5*flux_n[16]; 
  conf_flux_surf[19] = 0.5*flux_n[19]-0.5*flux_n[18]-0.5*flux_n[17]+0.5*flux_n[16]; 
  conf_flux_surf[20] = 0.5*flux_n[23]+0.5*flux_n[22]+0.5*flux_n[21]+0.5*flux_n[20]; 
  conf_flux_surf[21] = 0.5*flux_n[23]+0.5*flux_n[22]-0.5*flux_n[21]-0.5*flux_n[20]; 
  conf_flux_surf[22] = 0.5*flux_n[23]-0.5*flux_n[22]+0.5*flux_n[21]-0.5*flux_n[20]; 
  conf_flux_surf[23] = 0.5*flux_n[23]-0.5*flux_n[22]-0.5*flux_n[21]+0.5*flux_n[20]; 
  conf_flux_surf[24] = 0.5*flux_n[27]+0.5*flux_n[26]+0.5*flux_n[25]+0.5*flux_n[24]; 
  conf_flux_surf[25] = 0.5*flux_n[27]+0.5*flux_n[26]-0.5*flux_n[25]-0.5*flux_n[24]; 
  conf_flux_surf[26] = 0.5*flux_n[27]-0.5*flux_n[26]+0.5*flux_n[25]-0.5*flux_n[24]; 
  conf_flux_surf[27] = 0.5*flux_n[27]-0.5*flux_n[26]-0.5*flux_n[25]+0.5*flux_n[24]; 
  conf_flux_surf[28] = 0.5*flux_n[31]+0.5*flux_n[30]+0.5*flux_n[29]+0.5*flux_n[28]; 
  conf_flux_surf[29] = 0.5*flux_n[31]+0.5*flux_n[30]-0.5*flux_n[29]-0.5*flux_n[28]; 
  conf_flux_surf[30] = 0.5*flux_n[31]-0.5*flux_n[30]+0.5*flux_n[29]-0.5*flux_n[28]; 
  conf_flux_surf[31] = 0.5*flux_n[31]-0.5*flux_n[30]-0.5*flux_n[29]+0.5*flux_n[28]; 

  return 1.5*dx12*fmax(jacob_pos_l_inv,jacob_pos_r_inv)*alpha_max;
} 

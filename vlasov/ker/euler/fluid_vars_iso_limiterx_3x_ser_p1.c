#include <float.h> 
#include <gkyl_iso_euler_kernels.h> 
GKYL_CU_DH void fluid_vars_iso_limiterx_3x_ser_p1(double limiter_fac, double vt, 
  const struct gkyl_wave_cell_geom *geom, 
  double *fluid_l, double *fluid_c, double *fluid_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // vt:                     Thermal speed.
  // geom:                   Geometry on the left (*only works with Cartesian components*).
  // fluid_l/c/r: [rho, rho ux, rho uy, rho uz], Fluid input state vector in left/center/right cells.

  const double *norm = geom->norm[0]; 
  const double *tau1 = geom->tau1[0]; 
  const double *tau2 = geom->tau2[0]; 

  double *rho_l = &fluid_l[0]; 
  double *rhoux_l = &fluid_l[8]; 
  double *rhouy_l = &fluid_l[16]; 
  double *rhouz_l = &fluid_l[24]; 

  double *rho_c = &fluid_c[0]; 
  double *rhoux_c = &fluid_c[8]; 
  double *rhouy_c = &fluid_c[16]; 
  double *rhouz_c = &fluid_c[24]; 

  double *rho_r = &fluid_r[0]; 
  double *rhoux_r = &fluid_r[8]; 
  double *rhouy_r = &fluid_r[16]; 
  double *rhouz_r = &fluid_r[24]; 

  double q_avg_l[4] = {0.0}; 
  q_avg_l[0] = rho_l[0]; 
  q_avg_l[1] = rhoux_l[0]; 
  q_avg_l[2] = rhouy_l[0]; 
  q_avg_l[3] = rhouz_l[0]; 
  double q_avg_c[4] = {0.0}; 
  q_avg_c[0] = rho_c[0]; 
  q_avg_c[1] = rhoux_c[0]; 
  q_avg_c[2] = rhouy_c[0]; 
  q_avg_c[3] = rhouz_c[0]; 
  double q_avg_r[4] = {0.0}; 
  q_avg_r[0] = rho_r[0]; 
  q_avg_r[1] = rhoux_r[0]; 
  q_avg_r[2] = rhouy_r[0]; 
  q_avg_r[3] = rhouz_r[0]; 
  double q_l_local[4] = {0.0}; 
  double q_c_local[4] = {0.0}; 
  double q_r_local[4] = {0.0}; 
  gkyl_iso_euler_frame_rot_to_local(tau1, tau2, norm, q_avg_l, q_l_local); 
  gkyl_iso_euler_frame_rot_to_local(tau1, tau2, norm, q_avg_c, q_c_local); 
  gkyl_iso_euler_frame_rot_to_local(tau1, tau2, norm, q_avg_r, q_r_local); 

  double delta_l[4] = {0.0}; 
  double delta_c[4] = {0.0}; 
  double delta_r[4] = {0.0}; 
  delta_l[0] = limiter_fac*(q_c_local[0] - q_l_local[0]); 
  delta_l[1] = limiter_fac*(q_c_local[1] - q_l_local[1]); 
  delta_l[2] = limiter_fac*(q_c_local[2] - q_l_local[2]); 
  delta_l[3] = limiter_fac*(q_c_local[3] - q_l_local[3]); 
  delta_c[0] = rho_c[1]; 
  delta_c[1] = rhoux_c[1]; 
  delta_c[2] = rhouy_c[1]; 
  delta_c[3] = rhouz_c[1]; 
  delta_r[0] = limiter_fac*(q_r_local[0] - q_c_local[0]); 
  delta_r[1] = limiter_fac*(q_r_local[1] - q_c_local[1]); 
  delta_r[2] = limiter_fac*(q_r_local[2] - q_c_local[2]); 
  delta_r[3] = limiter_fac*(q_r_local[3] - q_c_local[3]); 
  double delta_c_local[4] = {0.0}; 
  gkyl_iso_euler_frame_rot_to_local(tau1, tau2, norm, delta_c, delta_c_local); 

  // Eigensystem of the flux Jacobian at the cell average.
  struct gkyl_iso_euler_frame_eig eig; 
  gkyl_iso_euler_frame_eig_state(vt, q_c_local, &eig); 

  // Amplitudes of the three slopes. 
  double amp_l[4]; 
  gkyl_iso_euler_frame_char_amp(&eig, delta_l, amp_l); 
  double amp_c[4]; 
  gkyl_iso_euler_frame_char_amp(&eig, delta_c_local, amp_c); 
  double amp_r[4]; 
  gkyl_iso_euler_frame_char_amp(&eig, delta_r, amp_r); 

  // minmod of the three slopes of each amplitude (min + max form: no branch on the data) 
  // and the part of the amplitude of the cell it removes. 
  double da[4]; 
  for (int i = 0; i < 4; ++i) { 
    const double amp_min = fmin(fmin(amp_c[i], amp_l[i]), amp_r[i]); 
    const double amp_max = fmax(fmax(amp_c[i], amp_l[i]), amp_r[i]); 
    da[i] = amp_c[i] - (fmax(amp_min, 0.0) + fmin(amp_max, 0.0)); 
  } 

  // The cell loses the eigenvectors times the removed amplitudes. 
  double dslope[4]; 
  gkyl_iso_euler_frame_char_recomp(&eig, da, dslope); 
  rho_c[1] -= dslope[0]; 
  rhoux_c[1] -= dslope[1]*norm[0] + dslope[2]*tau1[0] + dslope[3]*tau2[0]; 
  rhouy_c[1] -= dslope[1]*norm[1] + dslope[2]*tau1[1] + dslope[3]*tau2[1]; 
  rhouz_c[1] -= dslope[1]*norm[2] + dslope[2]*tau1[2] + dslope[3]*tau2[2]; 

  // Amplitudes of the higher coefficients on the same eigenvectors. 
  double hi4[4] = {rho_c[4], rhoux_c[4], rhouy_c[4], rhouz_c[4]}; 
  double hi4_local[4] = {0.0}; 
  gkyl_iso_euler_frame_rot_to_local(tau1, tau2, norm, hi4, hi4_local); 
  double beta4[4]; 
  gkyl_iso_euler_frame_char_amp(&eig, hi4_local, beta4); 
  double hi5[4] = {rho_c[5], rhoux_c[5], rhouy_c[5], rhouz_c[5]}; 
  double hi5_local[4] = {0.0}; 
  gkyl_iso_euler_frame_rot_to_local(tau1, tau2, norm, hi5, hi5_local); 
  double beta5[4]; 
  gkyl_iso_euler_frame_char_amp(&eig, hi5_local, beta5); 
  double hi6[4] = {rho_c[6], rhoux_c[6], rhouy_c[6], rhouz_c[6]}; 
  double hi6_local[4] = {0.0}; 
  gkyl_iso_euler_frame_rot_to_local(tau1, tau2, norm, hi6, hi6_local); 
  double beta6[4]; 
  gkyl_iso_euler_frame_char_amp(&eig, hi6_local, beta6); 
  double hi7[4] = {rho_c[7], rhoux_c[7], rhouy_c[7], rhouz_c[7]}; 
  double hi7_local[4] = {0.0}; 
  gkyl_iso_euler_frame_rot_to_local(tau1, tau2, norm, hi7, hi7_local); 
  double beta7[4]; 
  gkyl_iso_euler_frame_char_amp(&eig, hi7_local, beta7); 

  // The mixed and transverse higher amplitudes of each wave lose the fraction 
  // |da| / (|amp_c| + sum |beta|) of them. 
  double frac[4]; 
  for (int i = 0; i < 4; ++i) 
    frac[i] = fabs(da[i])/fmax(fabs(amp_c[i]) + fabs(beta4[i]) + fabs(beta5[i]) + fabs(beta6[i]) + fabs(beta7[i]), DBL_MIN); 
  double dbeta4[4]; 
  for (int i = 0; i < 4; ++i) dbeta4[i] = frac[i]*beta4[i]; 
  double dhi4[4]; 
  gkyl_iso_euler_frame_char_recomp(&eig, dbeta4, dhi4); 
  rho_c[4] -= dhi4[0]; 
  rhoux_c[4] -= dhi4[1]*norm[0] + dhi4[2]*tau1[0] + dhi4[3]*tau2[0]; 
  rhouy_c[4] -= dhi4[1]*norm[1] + dhi4[2]*tau1[1] + dhi4[3]*tau2[1]; 
  rhouz_c[4] -= dhi4[1]*norm[2] + dhi4[2]*tau1[2] + dhi4[3]*tau2[2]; 
  double dbeta5[4]; 
  for (int i = 0; i < 4; ++i) dbeta5[i] = frac[i]*beta5[i]; 
  double dhi5[4]; 
  gkyl_iso_euler_frame_char_recomp(&eig, dbeta5, dhi5); 
  rho_c[5] -= dhi5[0]; 
  rhoux_c[5] -= dhi5[1]*norm[0] + dhi5[2]*tau1[0] + dhi5[3]*tau2[0]; 
  rhouy_c[5] -= dhi5[1]*norm[1] + dhi5[2]*tau1[1] + dhi5[3]*tau2[1]; 
  rhouz_c[5] -= dhi5[1]*norm[2] + dhi5[2]*tau1[2] + dhi5[3]*tau2[2]; 
  double dbeta6[4]; 
  for (int i = 0; i < 4; ++i) dbeta6[i] = frac[i]*beta6[i]; 
  double dhi6[4]; 
  gkyl_iso_euler_frame_char_recomp(&eig, dbeta6, dhi6); 
  rho_c[6] -= dhi6[0]; 
  rhoux_c[6] -= dhi6[1]*norm[0] + dhi6[2]*tau1[0] + dhi6[3]*tau2[0]; 
  rhouy_c[6] -= dhi6[1]*norm[1] + dhi6[2]*tau1[1] + dhi6[3]*tau2[1]; 
  rhouz_c[6] -= dhi6[1]*norm[2] + dhi6[2]*tau1[2] + dhi6[3]*tau2[2]; 
  double dbeta7[4]; 
  for (int i = 0; i < 4; ++i) dbeta7[i] = frac[i]*beta7[i]; 
  double dhi7[4]; 
  gkyl_iso_euler_frame_char_recomp(&eig, dbeta7, dhi7); 
  rho_c[7] -= dhi7[0]; 
  rhoux_c[7] -= dhi7[1]*norm[0] + dhi7[2]*tau1[0] + dhi7[3]*tau2[0]; 
  rhouy_c[7] -= dhi7[1]*norm[1] + dhi7[2]*tau1[1] + dhi7[3]*tau2[1]; 
  rhouz_c[7] -= dhi7[1]*norm[2] + dhi7[2]*tau1[2] + dhi7[3]*tau2[2]; 
} 

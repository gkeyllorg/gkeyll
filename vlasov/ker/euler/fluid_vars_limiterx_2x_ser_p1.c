#include <float.h> 
#include <gkyl_euler_kernels.h> 
GKYL_CU_DH void fluid_vars_limiterx_2x_ser_p1(double limiter_fac, double gas_gamma, 
  const struct gkyl_wave_cell_geom *geom, 
  double *fluid_l, double *fluid_c, double *fluid_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // gas_gamma:              Adiabatic index.
  // geom:                   Geometry on the left (*only works with Cartesian components*).
  // fluid_l/c/r: [rho, rho ux, rho uy, rho uz, energy], Fluid input state vector in left/center/right cells.

  const double *norm = geom->norm[0]; 
  const double *tau1 = geom->tau1[0]; 
  const double *tau2 = geom->tau2[0]; 

  double *rho_l = &fluid_l[0]; 
  double *rhoux_l = &fluid_l[4]; 
  double *rhouy_l = &fluid_l[8]; 
  double *rhouz_l = &fluid_l[12]; 
  double *energy_l = &fluid_l[16]; 

  double *rho_c = &fluid_c[0]; 
  double *rhoux_c = &fluid_c[4]; 
  double *rhouy_c = &fluid_c[8]; 
  double *rhouz_c = &fluid_c[12]; 
  double *energy_c = &fluid_c[16]; 

  double *rho_r = &fluid_r[0]; 
  double *rhoux_r = &fluid_r[4]; 
  double *rhouy_r = &fluid_r[8]; 
  double *rhouz_r = &fluid_r[12]; 
  double *energy_r = &fluid_r[16]; 

  double q_avg_l[5] = {0.0}; 
  q_avg_l[0] = rho_l[0]; 
  q_avg_l[1] = rhoux_l[0]; 
  q_avg_l[2] = rhouy_l[0]; 
  q_avg_l[3] = rhouz_l[0]; 
  q_avg_l[4] = energy_l[0]; 
  double q_avg_c[5] = {0.0}; 
  q_avg_c[0] = rho_c[0]; 
  q_avg_c[1] = rhoux_c[0]; 
  q_avg_c[2] = rhouy_c[0]; 
  q_avg_c[3] = rhouz_c[0]; 
  q_avg_c[4] = energy_c[0]; 
  double q_avg_r[5] = {0.0}; 
  q_avg_r[0] = rho_r[0]; 
  q_avg_r[1] = rhoux_r[0]; 
  q_avg_r[2] = rhouy_r[0]; 
  q_avg_r[3] = rhouz_r[0]; 
  q_avg_r[4] = energy_r[0]; 
  double q_l_local[5] = {0.0}; 
  double q_c_local[5] = {0.0}; 
  double q_r_local[5] = {0.0}; 
  gkyl_euler_frame_rot_to_local(tau1, tau2, norm, q_avg_l, q_l_local); 
  gkyl_euler_frame_rot_to_local(tau1, tau2, norm, q_avg_c, q_c_local); 
  gkyl_euler_frame_rot_to_local(tau1, tau2, norm, q_avg_r, q_r_local); 

  double delta_l[5] = {0.0}; 
  double delta_c[5] = {0.0}; 
  double delta_r[5] = {0.0}; 
  delta_l[0] = limiter_fac*(q_c_local[0] - q_l_local[0]); 
  delta_l[1] = limiter_fac*(q_c_local[1] - q_l_local[1]); 
  delta_l[2] = limiter_fac*(q_c_local[2] - q_l_local[2]); 
  delta_l[3] = limiter_fac*(q_c_local[3] - q_l_local[3]); 
  delta_l[4] = limiter_fac*(q_c_local[4] - q_l_local[4]); 
  delta_c[0] = rho_c[1]; 
  delta_c[1] = rhoux_c[1]; 
  delta_c[2] = rhouy_c[1]; 
  delta_c[3] = rhouz_c[1]; 
  delta_c[4] = energy_c[1]; 
  delta_r[0] = limiter_fac*(q_r_local[0] - q_c_local[0]); 
  delta_r[1] = limiter_fac*(q_r_local[1] - q_c_local[1]); 
  delta_r[2] = limiter_fac*(q_r_local[2] - q_c_local[2]); 
  delta_r[3] = limiter_fac*(q_r_local[3] - q_c_local[3]); 
  delta_r[4] = limiter_fac*(q_r_local[4] - q_c_local[4]); 
  double delta_c_local[5] = {0.0}; 
  gkyl_euler_frame_rot_to_local(tau1, tau2, norm, delta_c, delta_c_local); 

  // Eigensystem of the flux Jacobian at the cell average.
  struct gkyl_euler_frame_eig eig; 
  gkyl_euler_frame_eig_state(gas_gamma, q_c_local, &eig); 

  // Amplitudes of the three slopes. 
  double amp_l[5]; 
  gkyl_euler_frame_char_amp(&eig, delta_l, amp_l); 
  double amp_c[5]; 
  gkyl_euler_frame_char_amp(&eig, delta_c_local, amp_c); 
  double amp_r[5]; 
  gkyl_euler_frame_char_amp(&eig, delta_r, amp_r); 

  // minmod of the three slopes of each amplitude (min + max form: no branch on the data) 
  // and the part of the amplitude of the cell it removes. 
  double da[5]; 
  for (int i = 0; i < 5; ++i) { 
    const double amp_min = fmin(fmin(amp_c[i], amp_l[i]), amp_r[i]); 
    const double amp_max = fmax(fmax(amp_c[i], amp_l[i]), amp_r[i]); 
    da[i] = amp_c[i] - (fmax(amp_min, 0.0) + fmin(amp_max, 0.0)); 
  } 

  // The cell loses the eigenvectors times the removed amplitudes. 
  double dslope[5]; 
  gkyl_euler_frame_char_recomp(&eig, da, dslope); 
  rho_c[1] -= dslope[0]; 
  rhoux_c[1] -= dslope[1]*norm[0] + dslope[2]*tau1[0] + dslope[3]*tau2[0]; 
  rhouy_c[1] -= dslope[1]*norm[1] + dslope[2]*tau1[1] + dslope[3]*tau2[1]; 
  rhouz_c[1] -= dslope[1]*norm[2] + dslope[2]*tau1[2] + dslope[3]*tau2[2]; 
  energy_c[1] -= dslope[4]; 

  // Amplitudes of the higher coefficients on the same eigenvectors. 
  double hi3[5] = {rho_c[3], rhoux_c[3], rhouy_c[3], rhouz_c[3], energy_c[3]}; 
  double hi3_local[5] = {0.0}; 
  gkyl_euler_frame_rot_to_local(tau1, tau2, norm, hi3, hi3_local); 
  double beta3[5]; 
  gkyl_euler_frame_char_amp(&eig, hi3_local, beta3); 

  // The mixed and transverse higher amplitudes of each wave lose the fraction 
  // |da| / (|amp_c| + sum |beta|) of them. 
  double frac[5]; 
  for (int i = 0; i < 5; ++i) 
    frac[i] = fabs(da[i])/fmax(fabs(amp_c[i]) + fabs(beta3[i]), DBL_MIN); 
  double dbeta3[5]; 
  for (int i = 0; i < 5; ++i) dbeta3[i] = frac[i]*beta3[i]; 
  double dhi3[5]; 
  gkyl_euler_frame_char_recomp(&eig, dbeta3, dhi3); 
  rho_c[3] -= dhi3[0]; 
  rhoux_c[3] -= dhi3[1]*norm[0] + dhi3[2]*tau1[0] + dhi3[3]*tau2[0]; 
  rhouy_c[3] -= dhi3[1]*norm[1] + dhi3[2]*tau1[1] + dhi3[3]*tau2[1]; 
  rhouz_c[3] -= dhi3[1]*norm[2] + dhi3[2]*tau1[2] + dhi3[3]*tau2[2]; 
  energy_c[3] -= dhi3[4]; 
} 

#include <float.h> 
#include <gkyl_sr_ultra_rel_euler_kernels.h> 
GKYL_CU_DH void fluid_vars_sr_ultra_rel_limiterx_2x_ser_p1(double limiter_fac, double gas_gamma, 
  const struct gkyl_wave_cell_geom *geom, 
  double *fluid_l, double *fluid_c, double *fluid_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // gas_gamma:              Adiabatic index.
  // geom:                   Geometry on the left (*only works with Cartesian components*).
  // fluid_l/c/r: [E, S_x, S_y, S_z], Fluid input state vector in left/center/right cells.

  const double *norm = geom->norm[0]; 
  const double *tau1 = geom->tau1[0]; 
  const double *tau2 = geom->tau2[0]; 

  double *E_l = &fluid_l[0]; 
  double *Sx_l = &fluid_l[4]; 
  double *Sy_l = &fluid_l[8]; 
  double *Sz_l = &fluid_l[12]; 

  double *E_c = &fluid_c[0]; 
  double *Sx_c = &fluid_c[4]; 
  double *Sy_c = &fluid_c[8]; 
  double *Sz_c = &fluid_c[12]; 

  double *E_r = &fluid_r[0]; 
  double *Sx_r = &fluid_r[4]; 
  double *Sy_r = &fluid_r[8]; 
  double *Sz_r = &fluid_r[12]; 

  double q_avg_l[4] = {0.0}; 
  q_avg_l[0] = E_l[0]; 
  q_avg_l[1] = Sx_l[0]; 
  q_avg_l[2] = Sy_l[0]; 
  q_avg_l[3] = Sz_l[0]; 
  double q_avg_c[4] = {0.0}; 
  q_avg_c[0] = E_c[0]; 
  q_avg_c[1] = Sx_c[0]; 
  q_avg_c[2] = Sy_c[0]; 
  q_avg_c[3] = Sz_c[0]; 
  double q_avg_r[4] = {0.0}; 
  q_avg_r[0] = E_r[0]; 
  q_avg_r[1] = Sx_r[0]; 
  q_avg_r[2] = Sy_r[0]; 
  q_avg_r[3] = Sz_r[0]; 
  double q_l_local[4] = {0.0}; 
  double q_c_local[4] = {0.0}; 
  double q_r_local[4] = {0.0}; 
  sr_ultra_rel_euler_frame_rot_to_local(tau1, tau2, norm, q_avg_l, q_l_local); 
  sr_ultra_rel_euler_frame_rot_to_local(tau1, tau2, norm, q_avg_c, q_c_local); 
  sr_ultra_rel_euler_frame_rot_to_local(tau1, tau2, norm, q_avg_r, q_r_local); 

  double delta_l[4] = {0.0}; 
  double delta_c[4] = {0.0}; 
  double delta_r[4] = {0.0}; 
  delta_l[0] = limiter_fac*(q_c_local[0] - q_l_local[0]); 
  delta_l[1] = limiter_fac*(q_c_local[1] - q_l_local[1]); 
  delta_l[2] = limiter_fac*(q_c_local[2] - q_l_local[2]); 
  delta_l[3] = limiter_fac*(q_c_local[3] - q_l_local[3]); 
  delta_c[0] = E_c[1]; 
  delta_c[1] = Sx_c[1]; 
  delta_c[2] = Sy_c[1]; 
  delta_c[3] = Sz_c[1]; 
  delta_r[0] = limiter_fac*(q_r_local[0] - q_c_local[0]); 
  delta_r[1] = limiter_fac*(q_r_local[1] - q_c_local[1]); 
  delta_r[2] = limiter_fac*(q_r_local[2] - q_c_local[2]); 
  delta_r[3] = limiter_fac*(q_r_local[3] - q_c_local[3]); 
  double delta_c_local[4] = {0.0}; 
  sr_ultra_rel_euler_frame_rot_to_local(tau1, tau2, norm, delta_c, delta_c_local); 

  // Eigensystem of the flux Jacobian at the primitive variables of the cell average.
  struct sr_ultra_rel_euler_eig eig; 
  sr_ultra_rel_euler_eig_state(gas_gamma, q_c_local, &eig); 

  // Amplitudes of the three slopes. 
  double amp_l[4]; 
  sr_ultra_rel_euler_char_amp(&eig, delta_l, amp_l); 
  double amp_c[4]; 
  sr_ultra_rel_euler_char_amp(&eig, delta_c_local, amp_c); 
  double amp_r[4]; 
  sr_ultra_rel_euler_char_amp(&eig, delta_r, amp_r); 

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
  sr_ultra_rel_euler_char_recomp(&eig, da, dslope); 
  E_c[1] -= dslope[0]; 
  Sx_c[1] -= dslope[1]*norm[0] + dslope[2]*tau1[0] + dslope[3]*tau2[0]; 
  Sy_c[1] -= dslope[1]*norm[1] + dslope[2]*tau1[1] + dslope[3]*tau2[1]; 
  Sz_c[1] -= dslope[1]*norm[2] + dslope[2]*tau1[2] + dslope[3]*tau2[2]; 

  // Amplitudes of the higher coefficients on the same eigenvectors. 
  double hi3[4] = {E_c[3], Sx_c[3], Sy_c[3], Sz_c[3]}; 
  double hi3_local[4] = {0.0}; 
  sr_ultra_rel_euler_frame_rot_to_local(tau1, tau2, norm, hi3, hi3_local); 
  double beta3[4]; 
  sr_ultra_rel_euler_char_amp(&eig, hi3_local, beta3); 

  // The mixed and transverse higher amplitudes of each wave lose the fraction 
  // |da| / (|amp_c| + sum |beta|) of them. 
  double frac[4]; 
  for (int i = 0; i < 4; ++i) 
    frac[i] = fabs(da[i])/fmax(fabs(amp_c[i]) + fabs(beta3[i]), DBL_MIN); 
  double dbeta3[4]; 
  for (int i = 0; i < 4; ++i) dbeta3[i] = frac[i]*beta3[i]; 
  double dhi3[4]; 
  sr_ultra_rel_euler_char_recomp(&eig, dbeta3, dhi3); 
  E_c[3] -= dhi3[0]; 
  Sx_c[3] -= dhi3[1]*norm[0] + dhi3[2]*tau1[0] + dhi3[3]*tau2[0]; 
  Sy_c[3] -= dhi3[1]*norm[1] + dhi3[2]*tau1[1] + dhi3[3]*tau2[1]; 
  Sz_c[3] -= dhi3[1]*norm[2] + dhi3[2]*tau1[2] + dhi3[3]*tau2[2]; 
} 

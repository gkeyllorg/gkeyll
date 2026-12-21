#include <float.h> 
#include <gkyl_ten_moment_kernels.h> 
GKYL_CU_DH void fluid_vars_ten_moment_limiterz_3x_ser_p1(double limiter_fac, const gkyl_ten_moment_inp *par, 
  const struct gkyl_wave_cell_geom *geom, 
  double *fluid_l, double *fluid_c, double *fluid_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // par:                    Riemann solver (not used by the limiter).
  // geom:                   Geometry on the left (*only works with Cartesian components*).
  // fluid_l/c/r: [rho, rho u_x, rho u_y, rho u_z, P_xx, P_xy, P_xz, P_yy, P_yz, P_zz], Fluid input state vector in left/center/right cells.

  const double *norm = geom->norm[2]; 
  const double *tau1 = geom->tau1[2]; 
  const double *tau2 = geom->tau2[2]; 

  double *rho_l = &fluid_l[0]; 
  double *rhoux_l = &fluid_l[8]; 
  double *rhouy_l = &fluid_l[16]; 
  double *rhouz_l = &fluid_l[24]; 
  double *Pxx_l = &fluid_l[32]; 
  double *Pxy_l = &fluid_l[40]; 
  double *Pxz_l = &fluid_l[48]; 
  double *Pyy_l = &fluid_l[56]; 
  double *Pyz_l = &fluid_l[64]; 
  double *Pzz_l = &fluid_l[72]; 

  double *rho_c = &fluid_c[0]; 
  double *rhoux_c = &fluid_c[8]; 
  double *rhouy_c = &fluid_c[16]; 
  double *rhouz_c = &fluid_c[24]; 
  double *Pxx_c = &fluid_c[32]; 
  double *Pxy_c = &fluid_c[40]; 
  double *Pxz_c = &fluid_c[48]; 
  double *Pyy_c = &fluid_c[56]; 
  double *Pyz_c = &fluid_c[64]; 
  double *Pzz_c = &fluid_c[72]; 

  double *rho_r = &fluid_r[0]; 
  double *rhoux_r = &fluid_r[8]; 
  double *rhouy_r = &fluid_r[16]; 
  double *rhouz_r = &fluid_r[24]; 
  double *Pxx_r = &fluid_r[32]; 
  double *Pxy_r = &fluid_r[40]; 
  double *Pxz_r = &fluid_r[48]; 
  double *Pyy_r = &fluid_r[56]; 
  double *Pyz_r = &fluid_r[64]; 
  double *Pzz_r = &fluid_r[72]; 

  double q_avg_l[10] = {0.0}; 
  q_avg_l[0] = rho_l[0]; 
  q_avg_l[1] = rhoux_l[0]; 
  q_avg_l[2] = rhouy_l[0]; 
  q_avg_l[3] = rhouz_l[0]; 
  q_avg_l[4] = Pxx_l[0]; 
  q_avg_l[5] = Pxy_l[0]; 
  q_avg_l[6] = Pxz_l[0]; 
  q_avg_l[7] = Pyy_l[0]; 
  q_avg_l[8] = Pyz_l[0]; 
  q_avg_l[9] = Pzz_l[0]; 
  double q_avg_c[10] = {0.0}; 
  q_avg_c[0] = rho_c[0]; 
  q_avg_c[1] = rhoux_c[0]; 
  q_avg_c[2] = rhouy_c[0]; 
  q_avg_c[3] = rhouz_c[0]; 
  q_avg_c[4] = Pxx_c[0]; 
  q_avg_c[5] = Pxy_c[0]; 
  q_avg_c[6] = Pxz_c[0]; 
  q_avg_c[7] = Pyy_c[0]; 
  q_avg_c[8] = Pyz_c[0]; 
  q_avg_c[9] = Pzz_c[0]; 
  double q_avg_r[10] = {0.0}; 
  q_avg_r[0] = rho_r[0]; 
  q_avg_r[1] = rhoux_r[0]; 
  q_avg_r[2] = rhouy_r[0]; 
  q_avg_r[3] = rhouz_r[0]; 
  q_avg_r[4] = Pxx_r[0]; 
  q_avg_r[5] = Pxy_r[0]; 
  q_avg_r[6] = Pxz_r[0]; 
  q_avg_r[7] = Pyy_r[0]; 
  q_avg_r[8] = Pyz_r[0]; 
  q_avg_r[9] = Pzz_r[0]; 
  double q_l_local[10] = {0.0}; 
  double q_c_local[10] = {0.0}; 
  double q_r_local[10] = {0.0}; 
  gkyl_ten_moment_frame_rot_to_local(tau1, tau2, norm, q_avg_l, q_l_local); 
  gkyl_ten_moment_frame_rot_to_local(tau1, tau2, norm, q_avg_c, q_c_local); 
  gkyl_ten_moment_frame_rot_to_local(tau1, tau2, norm, q_avg_r, q_r_local); 

  double delta_l[10] = {0.0}; 
  double delta_c[10] = {0.0}; 
  double delta_r[10] = {0.0}; 
  delta_l[0] = limiter_fac*(q_c_local[0] - q_l_local[0]); 
  delta_l[1] = limiter_fac*(q_c_local[1] - q_l_local[1]); 
  delta_l[2] = limiter_fac*(q_c_local[2] - q_l_local[2]); 
  delta_l[3] = limiter_fac*(q_c_local[3] - q_l_local[3]); 
  delta_l[4] = limiter_fac*(q_c_local[4] - q_l_local[4]); 
  delta_l[5] = limiter_fac*(q_c_local[5] - q_l_local[5]); 
  delta_l[6] = limiter_fac*(q_c_local[6] - q_l_local[6]); 
  delta_l[7] = limiter_fac*(q_c_local[7] - q_l_local[7]); 
  delta_l[8] = limiter_fac*(q_c_local[8] - q_l_local[8]); 
  delta_l[9] = limiter_fac*(q_c_local[9] - q_l_local[9]); 
  delta_c[0] = rho_c[3]; 
  delta_c[1] = rhoux_c[3]; 
  delta_c[2] = rhouy_c[3]; 
  delta_c[3] = rhouz_c[3]; 
  delta_c[4] = Pxx_c[3]; 
  delta_c[5] = Pxy_c[3]; 
  delta_c[6] = Pxz_c[3]; 
  delta_c[7] = Pyy_c[3]; 
  delta_c[8] = Pyz_c[3]; 
  delta_c[9] = Pzz_c[3]; 
  delta_r[0] = limiter_fac*(q_r_local[0] - q_c_local[0]); 
  delta_r[1] = limiter_fac*(q_r_local[1] - q_c_local[1]); 
  delta_r[2] = limiter_fac*(q_r_local[2] - q_c_local[2]); 
  delta_r[3] = limiter_fac*(q_r_local[3] - q_c_local[3]); 
  delta_r[4] = limiter_fac*(q_r_local[4] - q_c_local[4]); 
  delta_r[5] = limiter_fac*(q_r_local[5] - q_c_local[5]); 
  delta_r[6] = limiter_fac*(q_r_local[6] - q_c_local[6]); 
  delta_r[7] = limiter_fac*(q_r_local[7] - q_c_local[7]); 
  delta_r[8] = limiter_fac*(q_r_local[8] - q_c_local[8]); 
  delta_r[9] = limiter_fac*(q_r_local[9] - q_c_local[9]); 
  double delta_c_local[10] = {0.0}; 
  gkyl_ten_moment_frame_rot_to_local(tau1, tau2, norm, delta_c, delta_c_local); 

  // Cell average of the center cell (q_c_local holds 2^(cdim/2) times it).
  double q_c_avg[10]; 
  for (int i = 0; i < 10; ++i) q_c_avg[i] = 0.3535533905932738*q_c_local[i]; 
  // Eigensystem of the flux Jacobian at the cell average.
  struct gkyl_ten_moment_frame_eig eig; 
  gkyl_ten_moment_frame_eig_state(q_c_avg, &eig); 

  // Amplitudes of the three slopes. 
  double amp_l[10]; 
  gkyl_ten_moment_frame_char_amp(&eig, delta_l, amp_l); 
  double amp_c[10]; 
  gkyl_ten_moment_frame_char_amp(&eig, delta_c_local, amp_c); 
  double amp_r[10]; 
  gkyl_ten_moment_frame_char_amp(&eig, delta_r, amp_r); 

  // minmod of the three slopes of each amplitude (min + max form: no branch on the data) 
  // and the part of the amplitude of the cell it removes. 
  double da[10]; 
  for (int i = 0; i < 10; ++i) { 
    const double amp_min = fmin(fmin(amp_c[i], amp_l[i]), amp_r[i]); 
    const double amp_max = fmax(fmax(amp_c[i], amp_l[i]), amp_r[i]); 
    da[i] = amp_c[i] - (fmax(amp_min, 0.0) + fmin(amp_max, 0.0)); 
  } 

  // The cell loses the eigenvectors times the removed amplitudes. 
  double dslope[10]; 
  gkyl_ten_moment_frame_char_recomp(&eig, da, dslope); 
  double dslope_global[10]; 
  gkyl_ten_moment_frame_rot_to_global(tau1, tau2, norm, dslope, dslope_global); 
  rho_c[3] -= dslope_global[0]; 
  rhoux_c[3] -= dslope_global[1]; 
  rhouy_c[3] -= dslope_global[2]; 
  rhouz_c[3] -= dslope_global[3]; 
  Pxx_c[3] -= dslope_global[4]; 
  Pxy_c[3] -= dslope_global[5]; 
  Pxz_c[3] -= dslope_global[6]; 
  Pyy_c[3] -= dslope_global[7]; 
  Pyz_c[3] -= dslope_global[8]; 
  Pzz_c[3] -= dslope_global[9]; 

  // Amplitudes of the higher coefficients on the same eigenvectors. 
  double hi4[10] = {rho_c[4], rhoux_c[4], rhouy_c[4], rhouz_c[4], Pxx_c[4], Pxy_c[4], Pxz_c[4], Pyy_c[4], Pyz_c[4], Pzz_c[4]}; 
  double hi4_local[10] = {0.0}; 
  gkyl_ten_moment_frame_rot_to_local(tau1, tau2, norm, hi4, hi4_local); 
  double beta4[10]; 
  gkyl_ten_moment_frame_char_amp(&eig, hi4_local, beta4); 
  double hi5[10] = {rho_c[5], rhoux_c[5], rhouy_c[5], rhouz_c[5], Pxx_c[5], Pxy_c[5], Pxz_c[5], Pyy_c[5], Pyz_c[5], Pzz_c[5]}; 
  double hi5_local[10] = {0.0}; 
  gkyl_ten_moment_frame_rot_to_local(tau1, tau2, norm, hi5, hi5_local); 
  double beta5[10]; 
  gkyl_ten_moment_frame_char_amp(&eig, hi5_local, beta5); 
  double hi6[10] = {rho_c[6], rhoux_c[6], rhouy_c[6], rhouz_c[6], Pxx_c[6], Pxy_c[6], Pxz_c[6], Pyy_c[6], Pyz_c[6], Pzz_c[6]}; 
  double hi6_local[10] = {0.0}; 
  gkyl_ten_moment_frame_rot_to_local(tau1, tau2, norm, hi6, hi6_local); 
  double beta6[10]; 
  gkyl_ten_moment_frame_char_amp(&eig, hi6_local, beta6); 
  double hi7[10] = {rho_c[7], rhoux_c[7], rhouy_c[7], rhouz_c[7], Pxx_c[7], Pxy_c[7], Pxz_c[7], Pyy_c[7], Pyz_c[7], Pzz_c[7]}; 
  double hi7_local[10] = {0.0}; 
  gkyl_ten_moment_frame_rot_to_local(tau1, tau2, norm, hi7, hi7_local); 
  double beta7[10]; 
  gkyl_ten_moment_frame_char_amp(&eig, hi7_local, beta7); 

  // The mixed and transverse higher amplitudes of each wave lose the fraction 
  // |da| / (|amp_c| + sum |beta|) of them. 
  double frac[10]; 
  for (int i = 0; i < 10; ++i) 
    frac[i] = fabs(da[i])/fmax(fabs(amp_c[i]) + fabs(beta4[i]) + fabs(beta5[i]) + fabs(beta6[i]) + fabs(beta7[i]), DBL_MIN); 
  double dbeta4[10]; 
  for (int i = 0; i < 10; ++i) dbeta4[i] = frac[i]*beta4[i]; 
  double dhi4[10]; 
  gkyl_ten_moment_frame_char_recomp(&eig, dbeta4, dhi4); 
  double dhi4_global[10]; 
  gkyl_ten_moment_frame_rot_to_global(tau1, tau2, norm, dhi4, dhi4_global); 
  rho_c[4] -= dhi4_global[0]; 
  rhoux_c[4] -= dhi4_global[1]; 
  rhouy_c[4] -= dhi4_global[2]; 
  rhouz_c[4] -= dhi4_global[3]; 
  Pxx_c[4] -= dhi4_global[4]; 
  Pxy_c[4] -= dhi4_global[5]; 
  Pxz_c[4] -= dhi4_global[6]; 
  Pyy_c[4] -= dhi4_global[7]; 
  Pyz_c[4] -= dhi4_global[8]; 
  Pzz_c[4] -= dhi4_global[9]; 
  double dbeta5[10]; 
  for (int i = 0; i < 10; ++i) dbeta5[i] = frac[i]*beta5[i]; 
  double dhi5[10]; 
  gkyl_ten_moment_frame_char_recomp(&eig, dbeta5, dhi5); 
  double dhi5_global[10]; 
  gkyl_ten_moment_frame_rot_to_global(tau1, tau2, norm, dhi5, dhi5_global); 
  rho_c[5] -= dhi5_global[0]; 
  rhoux_c[5] -= dhi5_global[1]; 
  rhouy_c[5] -= dhi5_global[2]; 
  rhouz_c[5] -= dhi5_global[3]; 
  Pxx_c[5] -= dhi5_global[4]; 
  Pxy_c[5] -= dhi5_global[5]; 
  Pxz_c[5] -= dhi5_global[6]; 
  Pyy_c[5] -= dhi5_global[7]; 
  Pyz_c[5] -= dhi5_global[8]; 
  Pzz_c[5] -= dhi5_global[9]; 
  double dbeta6[10]; 
  for (int i = 0; i < 10; ++i) dbeta6[i] = frac[i]*beta6[i]; 
  double dhi6[10]; 
  gkyl_ten_moment_frame_char_recomp(&eig, dbeta6, dhi6); 
  double dhi6_global[10]; 
  gkyl_ten_moment_frame_rot_to_global(tau1, tau2, norm, dhi6, dhi6_global); 
  rho_c[6] -= dhi6_global[0]; 
  rhoux_c[6] -= dhi6_global[1]; 
  rhouy_c[6] -= dhi6_global[2]; 
  rhouz_c[6] -= dhi6_global[3]; 
  Pxx_c[6] -= dhi6_global[4]; 
  Pxy_c[6] -= dhi6_global[5]; 
  Pxz_c[6] -= dhi6_global[6]; 
  Pyy_c[6] -= dhi6_global[7]; 
  Pyz_c[6] -= dhi6_global[8]; 
  Pzz_c[6] -= dhi6_global[9]; 
  double dbeta7[10]; 
  for (int i = 0; i < 10; ++i) dbeta7[i] = frac[i]*beta7[i]; 
  double dhi7[10]; 
  gkyl_ten_moment_frame_char_recomp(&eig, dbeta7, dhi7); 
  double dhi7_global[10]; 
  gkyl_ten_moment_frame_rot_to_global(tau1, tau2, norm, dhi7, dhi7_global); 
  rho_c[7] -= dhi7_global[0]; 
  rhoux_c[7] -= dhi7_global[1]; 
  rhouy_c[7] -= dhi7_global[2]; 
  rhouz_c[7] -= dhi7_global[3]; 
  Pxx_c[7] -= dhi7_global[4]; 
  Pxy_c[7] -= dhi7_global[5]; 
  Pxz_c[7] -= dhi7_global[6]; 
  Pyy_c[7] -= dhi7_global[7]; 
  Pyz_c[7] -= dhi7_global[8]; 
  Pzz_c[7] -= dhi7_global[9]; 
} 

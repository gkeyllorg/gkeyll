#include <float.h> 
#include <gkyl_mhd_kernels.h> 
GKYL_CU_DH void fluid_vars_mhd_limiterx_2x_ser_p1(double limiter_fac, const gkyl_mhd_inp *par, 
  const struct gkyl_wave_cell_geom *geom, 
  double *fluid_l, double *fluid_c, double *fluid_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // par:                    Equation of state and divergence scheme.
  // geom:                   Geometry on the left (*only works with Cartesian components*).
  // fluid_l/c/r: [rho, rho u_x, rho u_y, rho u_z, E, B_x, B_y, B_z, psi], Fluid input state vector in left/center/right cells.

  const double *norm = geom->norm[0]; 
  const double *tau1 = geom->tau1[0]; 
  const double *tau2 = geom->tau2[0]; 

  double *rho_l = &fluid_l[0]; 
  double *rhoux_l = &fluid_l[4]; 
  double *rhouy_l = &fluid_l[8]; 
  double *rhouz_l = &fluid_l[12]; 
  double *E_l = &fluid_l[16]; 
  double *Bx_l = &fluid_l[20]; 
  double *By_l = &fluid_l[24]; 
  double *Bz_l = &fluid_l[28]; 
  double *psi_l = &fluid_l[32]; 

  double *rho_c = &fluid_c[0]; 
  double *rhoux_c = &fluid_c[4]; 
  double *rhouy_c = &fluid_c[8]; 
  double *rhouz_c = &fluid_c[12]; 
  double *E_c = &fluid_c[16]; 
  double *Bx_c = &fluid_c[20]; 
  double *By_c = &fluid_c[24]; 
  double *Bz_c = &fluid_c[28]; 
  double *psi_c = &fluid_c[32]; 

  double *rho_r = &fluid_r[0]; 
  double *rhoux_r = &fluid_r[4]; 
  double *rhouy_r = &fluid_r[8]; 
  double *rhouz_r = &fluid_r[12]; 
  double *E_r = &fluid_r[16]; 
  double *Bx_r = &fluid_r[20]; 
  double *By_r = &fluid_r[24]; 
  double *Bz_r = &fluid_r[28]; 
  double *psi_r = &fluid_r[32]; 

  double q_avg_l[9] = {0.0}; 
  q_avg_l[0] = rho_l[0]; 
  q_avg_l[1] = rhoux_l[0]; 
  q_avg_l[2] = rhouy_l[0]; 
  q_avg_l[3] = rhouz_l[0]; 
  q_avg_l[4] = E_l[0]; 
  q_avg_l[5] = Bx_l[0]; 
  q_avg_l[6] = By_l[0]; 
  q_avg_l[7] = Bz_l[0]; 
  q_avg_l[8] = psi_l[0]; 
  double q_avg_c[9] = {0.0}; 
  q_avg_c[0] = rho_c[0]; 
  q_avg_c[1] = rhoux_c[0]; 
  q_avg_c[2] = rhouy_c[0]; 
  q_avg_c[3] = rhouz_c[0]; 
  q_avg_c[4] = E_c[0]; 
  q_avg_c[5] = Bx_c[0]; 
  q_avg_c[6] = By_c[0]; 
  q_avg_c[7] = Bz_c[0]; 
  q_avg_c[8] = psi_c[0]; 
  double q_avg_r[9] = {0.0}; 
  q_avg_r[0] = rho_r[0]; 
  q_avg_r[1] = rhoux_r[0]; 
  q_avg_r[2] = rhouy_r[0]; 
  q_avg_r[3] = rhouz_r[0]; 
  q_avg_r[4] = E_r[0]; 
  q_avg_r[5] = Bx_r[0]; 
  q_avg_r[6] = By_r[0]; 
  q_avg_r[7] = Bz_r[0]; 
  q_avg_r[8] = psi_r[0]; 
  double q_l_local[9] = {0.0}; 
  double q_c_local[9] = {0.0}; 
  double q_r_local[9] = {0.0}; 
  gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, q_avg_l, q_l_local); gkyl_mhd_frame_scale_field(par->rsqrt_mu0, q_l_local, q_l_local); 
  gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, q_avg_c, q_c_local); gkyl_mhd_frame_scale_field(par->rsqrt_mu0, q_c_local, q_c_local); 
  gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, q_avg_r, q_r_local); gkyl_mhd_frame_scale_field(par->rsqrt_mu0, q_r_local, q_r_local); 

  double delta_l[9] = {0.0}; 
  double delta_c[9] = {0.0}; 
  double delta_r[9] = {0.0}; 
  delta_l[0] = limiter_fac*(q_c_local[0] - q_l_local[0]); 
  delta_l[1] = limiter_fac*(q_c_local[1] - q_l_local[1]); 
  delta_l[2] = limiter_fac*(q_c_local[2] - q_l_local[2]); 
  delta_l[3] = limiter_fac*(q_c_local[3] - q_l_local[3]); 
  delta_l[4] = limiter_fac*(q_c_local[4] - q_l_local[4]); 
  delta_l[5] = limiter_fac*(q_c_local[5] - q_l_local[5]); 
  delta_l[6] = limiter_fac*(q_c_local[6] - q_l_local[6]); 
  delta_l[7] = limiter_fac*(q_c_local[7] - q_l_local[7]); 
  delta_l[8] = limiter_fac*(q_c_local[8] - q_l_local[8]); 
  delta_c[0] = rho_c[1]; 
  delta_c[1] = rhoux_c[1]; 
  delta_c[2] = rhouy_c[1]; 
  delta_c[3] = rhouz_c[1]; 
  delta_c[4] = E_c[1]; 
  delta_c[5] = Bx_c[1]; 
  delta_c[6] = By_c[1]; 
  delta_c[7] = Bz_c[1]; 
  delta_c[8] = psi_c[1]; 
  delta_r[0] = limiter_fac*(q_r_local[0] - q_c_local[0]); 
  delta_r[1] = limiter_fac*(q_r_local[1] - q_c_local[1]); 
  delta_r[2] = limiter_fac*(q_r_local[2] - q_c_local[2]); 
  delta_r[3] = limiter_fac*(q_r_local[3] - q_c_local[3]); 
  delta_r[4] = limiter_fac*(q_r_local[4] - q_c_local[4]); 
  delta_r[5] = limiter_fac*(q_r_local[5] - q_c_local[5]); 
  delta_r[6] = limiter_fac*(q_r_local[6] - q_c_local[6]); 
  delta_r[7] = limiter_fac*(q_r_local[7] - q_c_local[7]); 
  delta_r[8] = limiter_fac*(q_r_local[8] - q_c_local[8]); 
  double delta_c_local[9] = {0.0}; 
  gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, delta_c, delta_c_local); gkyl_mhd_frame_scale_field(par->rsqrt_mu0, delta_c_local, delta_c_local); 

  // Cell average of the center cell (q_c_local holds 2^(cdim/2) times it).
  double q_c_avg[9]; 
  for (int i = 0; i < 9; ++i) q_c_avg[i] = 0.5*q_c_local[i]; 
  // Eigensystem of the flux Jacobian at the cell average (B_n fixed), with the two waves of
  // the normal field of the divergence scheme.
  struct gkyl_mhd_frame_eig eig; 
  gkyl_mhd_frame_eig_state(par->gas_gamma, q_c_avg, &eig); 

  // Amplitudes of the three slopes. 
  double amp_l[9]; 
  gkyl_mhd_frame_char_amp(par->divb, &eig, delta_l, amp_l); 
  double amp_c[9]; 
  gkyl_mhd_frame_char_amp(par->divb, &eig, delta_c_local, amp_c); 
  double amp_r[9]; 
  gkyl_mhd_frame_char_amp(par->divb, &eig, delta_r, amp_r); 

  // minmod of the three slopes of each amplitude (min + max form: no branch on the data) 
  // and the part of the amplitude of the cell it removes. 
  double da[9]; 
  for (int i = 0; i < 9; ++i) { 
    const double amp_min = fmin(fmin(amp_c[i], amp_l[i]), amp_r[i]); 
    const double amp_max = fmax(fmax(amp_c[i], amp_l[i]), amp_r[i]); 
    da[i] = amp_c[i] - (fmax(amp_min, 0.0) + fmin(amp_max, 0.0)); 
  } 

  // The cell loses the eigenvectors times the removed amplitudes. 
  double dslope[9]; 
  gkyl_mhd_frame_char_recomp(par->divb, &eig, da, dslope); 
  gkyl_mhd_frame_scale_field(par->sqrt_mu0, dslope, dslope); 
  rho_c[1] -= dslope[0]; 
  rhoux_c[1] -= dslope[1]*norm[0] + dslope[2]*tau1[0] + dslope[3]*tau2[0]; 
  rhouy_c[1] -= dslope[1]*norm[1] + dslope[2]*tau1[1] + dslope[3]*tau2[1]; 
  rhouz_c[1] -= dslope[1]*norm[2] + dslope[2]*tau1[2] + dslope[3]*tau2[2]; 
  E_c[1] -= dslope[4]; 
  Bx_c[1] -= dslope[5]*norm[0] + dslope[6]*tau1[0] + dslope[7]*tau2[0]; 
  By_c[1] -= dslope[5]*norm[1] + dslope[6]*tau1[1] + dslope[7]*tau2[1]; 
  Bz_c[1] -= dslope[5]*norm[2] + dslope[6]*tau1[2] + dslope[7]*tau2[2]; 
  psi_c[1] -= dslope[8]; 

  // Amplitudes of the higher coefficients on the same eigenvectors. 
  double hi3[9] = {rho_c[3], rhoux_c[3], rhouy_c[3], rhouz_c[3], E_c[3], Bx_c[3], By_c[3], Bz_c[3], psi_c[3]}; 
  double hi3_local[9] = {0.0}; 
  gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, hi3, hi3_local); gkyl_mhd_frame_scale_field(par->rsqrt_mu0, hi3_local, hi3_local); 
  double beta3[9]; 
  gkyl_mhd_frame_char_amp(par->divb, &eig, hi3_local, beta3); 

  // The mixed and transverse higher amplitudes of each wave lose the fraction 
  // |da| / (|amp_c| + sum |beta|) of them. 
  double frac[9]; 
  for (int i = 0; i < 9; ++i) 
    frac[i] = fabs(da[i])/fmax(fabs(amp_c[i]) + fabs(beta3[i]), DBL_MIN); 
  double dbeta3[9]; 
  for (int i = 0; i < 9; ++i) dbeta3[i] = frac[i]*beta3[i]; 
  double dhi3[9]; 
  gkyl_mhd_frame_char_recomp(par->divb, &eig, dbeta3, dhi3); 
  gkyl_mhd_frame_scale_field(par->sqrt_mu0, dhi3, dhi3); 
  rho_c[3] -= dhi3[0]; 
  rhoux_c[3] -= dhi3[1]*norm[0] + dhi3[2]*tau1[0] + dhi3[3]*tau2[0]; 
  rhouy_c[3] -= dhi3[1]*norm[1] + dhi3[2]*tau1[1] + dhi3[3]*tau2[1]; 
  rhouz_c[3] -= dhi3[1]*norm[2] + dhi3[2]*tau1[2] + dhi3[3]*tau2[2]; 
  E_c[3] -= dhi3[4]; 
  Bx_c[3] -= dhi3[5]*norm[0] + dhi3[6]*tau1[0] + dhi3[7]*tau2[0]; 
  By_c[3] -= dhi3[5]*norm[1] + dhi3[6]*tau1[1] + dhi3[7]*tau2[1]; 
  Bz_c[3] -= dhi3[5]*norm[2] + dhi3[6]*tau1[2] + dhi3[7]*tau2[2]; 
  psi_c[3] -= dhi3[8]; 
} 

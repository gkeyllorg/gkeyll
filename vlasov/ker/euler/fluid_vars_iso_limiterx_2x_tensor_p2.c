#include <float.h> 
#include <gkyl_iso_euler_kernels.h> 
#include <gkyl_wv_iso_euler_priv.h> 
GKYL_CU_DH void fluid_vars_iso_limiterx_2x_tensor_p2(double limiter_fac, const struct gkyl_wv_eqn *wv_eqn, 
  const struct gkyl_wave_cell_geom *geom, 
  double *fluid_l, double *fluid_c, double *fluid_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // wv_eqn:                 Wave equation for computing waves for limiting characteristics.
  // geom:                   Geometry on the left (*only works with Cartesian components*).
  // fluid_l/c/r: [rho, rho ux, rho uy, rho uz], Fluid input state vector in left/center/right cells.

  const double *norm = geom->norm[0]; 
  const double *tau1 = geom->tau1[0]; 
  const double *tau2 = geom->tau2[0]; 

  double *rho_l = &fluid_l[0]; 
  double *rhoux_l = &fluid_l[9]; 
  double *rhouy_l = &fluid_l[18]; 
  double *rhouz_l = &fluid_l[27]; 

  double *rho_c = &fluid_c[0]; 
  double *rhoux_c = &fluid_c[9]; 
  double *rhouy_c = &fluid_c[18]; 
  double *rhouz_c = &fluid_c[27]; 

  double *rho_r = &fluid_r[0]; 
  double *rhoux_r = &fluid_r[9]; 
  double *rhouy_r = &fluid_r[18]; 
  double *rhouz_r = &fluid_r[27]; 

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
  iso_euler_rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_l, q_l_local); 
  iso_euler_rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_c, q_c_local); 
  iso_euler_rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_r, q_r_local); 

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
  iso_euler_rot_to_local(wv_eqn, tau1, tau2, norm, delta_c, delta_c_local); 

  // Flux Jacobian of the isothermal equations at the cell average: the sound waves (u -+ vt),
  // by their amplitudes, and the shear wave (u), by its components.
  const double vt = container_of(wv_eqn, struct wv_iso_euler, eqn)->vt; 
  const double rrho = 1.0/q_c_local[0]; 
  const double rvt = 1.0/vt; 
  const double u = q_c_local[1]*rrho; 
  const double v = q_c_local[2]*rrho; 
  const double w = q_c_local[3]*rrho; 
  const double evec_m[4] = {1.0, u - vt, v, w}; 
  const double evec_p[4] = {1.0, u + vt, v, w}; 

  // Amplitudes of the three slopes. 
  const double amp_l[4] = {0.5*(delta_l[0]*(vt + u) - delta_l[1])*rvt, 0.5*(delta_l[0]*(vt - u) + delta_l[1])*rvt, 
    delta_l[2] - delta_l[0]*v, delta_l[3] - delta_l[0]*w}; 
  const double amp_c[4] = {0.5*(delta_c_local[0]*(vt + u) - delta_c_local[1])*rvt, 0.5*(delta_c_local[0]*(vt - u) + delta_c_local[1])*rvt, 
    delta_c_local[2] - delta_c_local[0]*v, delta_c_local[3] - delta_c_local[0]*w}; 
  const double amp_r[4] = {0.5*(delta_r[0]*(vt + u) - delta_r[1])*rvt, 0.5*(delta_r[0]*(vt - u) + delta_r[1])*rvt, 
    delta_r[2] - delta_r[0]*v, delta_r[3] - delta_r[0]*w}; 

  // minmod of the three slopes of each amplitude (min + max form: no branch on the data) 
  // and the part of the amplitude of the cell it removes. 
  double da[4]; 
  for (int i = 0; i < 4; ++i) { 
    const double amp_min = fmin(fmin(amp_c[i], amp_l[i]), amp_r[i]); 
    const double amp_max = fmax(fmax(amp_c[i], amp_l[i]), amp_r[i]); 
    da[i] = amp_c[i] - (fmax(amp_min, 0.0) + fmin(amp_max, 0.0)); 
  } 

  // The cell loses the eigenvectors times the removed amplitudes. 
  const double dslope[4] = {da[0]*evec_m[0] + da[1]*evec_p[0], da[0]*evec_m[1] + da[1]*evec_p[1], da[0]*evec_m[2] + da[2] + da[1]*evec_p[2], da[0]*evec_m[3] + da[3] + da[1]*evec_p[3]}; 
  rho_c[1] -= dslope[0]; 
  rhoux_c[1] -= dslope[1]*norm[0] + dslope[2]*tau1[0] + dslope[3]*tau2[0]; 
  rhouy_c[1] -= dslope[1]*norm[1] + dslope[2]*tau1[1] + dslope[3]*tau2[1]; 
  rhouz_c[1] -= dslope[1]*norm[2] + dslope[2]*tau1[2] + dslope[3]*tau2[2]; 

  // Amplitudes of the higher coefficients on the same eigenvectors. 
  double hi3[4] = {rho_c[3], rhoux_c[3], rhouy_c[3], rhouz_c[3]}; 
  double hi3_local[4] = {0.0}; 
  iso_euler_rot_to_local(wv_eqn, tau1, tau2, norm, hi3, hi3_local); 
  const double beta3[4] = {0.5*(hi3_local[0]*(vt + u) - hi3_local[1])*rvt, 0.5*(hi3_local[0]*(vt - u) + hi3_local[1])*rvt, 
    hi3_local[2] - hi3_local[0]*v, hi3_local[3] - hi3_local[0]*w}; 
  double hi4[4] = {rho_c[4], rhoux_c[4], rhouy_c[4], rhouz_c[4]}; 
  double hi4_local[4] = {0.0}; 
  iso_euler_rot_to_local(wv_eqn, tau1, tau2, norm, hi4, hi4_local); 
  const double beta4[4] = {0.5*(hi4_local[0]*(vt + u) - hi4_local[1])*rvt, 0.5*(hi4_local[0]*(vt - u) + hi4_local[1])*rvt, 
    hi4_local[2] - hi4_local[0]*v, hi4_local[3] - hi4_local[0]*w}; 
  double hi5[4] = {rho_c[5], rhoux_c[5], rhouy_c[5], rhouz_c[5]}; 
  double hi5_local[4] = {0.0}; 
  iso_euler_rot_to_local(wv_eqn, tau1, tau2, norm, hi5, hi5_local); 
  const double beta5[4] = {0.5*(hi5_local[0]*(vt + u) - hi5_local[1])*rvt, 0.5*(hi5_local[0]*(vt - u) + hi5_local[1])*rvt, 
    hi5_local[2] - hi5_local[0]*v, hi5_local[3] - hi5_local[0]*w}; 
  double hi6[4] = {rho_c[6], rhoux_c[6], rhouy_c[6], rhouz_c[6]}; 
  double hi6_local[4] = {0.0}; 
  iso_euler_rot_to_local(wv_eqn, tau1, tau2, norm, hi6, hi6_local); 
  const double beta6[4] = {0.5*(hi6_local[0]*(vt + u) - hi6_local[1])*rvt, 0.5*(hi6_local[0]*(vt - u) + hi6_local[1])*rvt, 
    hi6_local[2] - hi6_local[0]*v, hi6_local[3] - hi6_local[0]*w}; 
  double hi7[4] = {rho_c[7], rhoux_c[7], rhouy_c[7], rhouz_c[7]}; 
  double hi7_local[4] = {0.0}; 
  iso_euler_rot_to_local(wv_eqn, tau1, tau2, norm, hi7, hi7_local); 
  const double beta7[4] = {0.5*(hi7_local[0]*(vt + u) - hi7_local[1])*rvt, 0.5*(hi7_local[0]*(vt - u) + hi7_local[1])*rvt, 
    hi7_local[2] - hi7_local[0]*v, hi7_local[3] - hi7_local[0]*w}; 
  double hi8[4] = {rho_c[8], rhoux_c[8], rhouy_c[8], rhouz_c[8]}; 
  double hi8_local[4] = {0.0}; 
  iso_euler_rot_to_local(wv_eqn, tau1, tau2, norm, hi8, hi8_local); 
  const double beta8[4] = {0.5*(hi8_local[0]*(vt + u) - hi8_local[1])*rvt, 0.5*(hi8_local[0]*(vt - u) + hi8_local[1])*rvt, 
    hi8_local[2] - hi8_local[0]*v, hi8_local[3] - hi8_local[0]*w}; 

  // Each pure higher amplitude (coordinate x alone) loses min(|beta|, 2.0 |da|). 
  // The mixed and transverse higher amplitudes of each wave lose the fraction 
  // |da| / (|amp_c| + sum |beta|) of them. 
  double frac[4]; 
  for (int i = 0; i < 4; ++i) 
    frac[i] = fabs(da[i])/fmax(fabs(amp_c[i]) + fabs(beta3[i]) + fabs(beta5[i]) + fabs(beta6[i]) + fabs(beta7[i]) + fabs(beta8[i]), DBL_MIN); 
  double dbeta3[4]; 
  for (int i = 0; i < 4; ++i) dbeta3[i] = frac[i]*beta3[i]; 
  const double dhi3[4] = {dbeta3[0]*evec_m[0] + dbeta3[1]*evec_p[0], dbeta3[0]*evec_m[1] + dbeta3[1]*evec_p[1], dbeta3[0]*evec_m[2] + dbeta3[2] + dbeta3[1]*evec_p[2], dbeta3[0]*evec_m[3] + dbeta3[3] + dbeta3[1]*evec_p[3]}; 
  rho_c[3] -= dhi3[0]; 
  rhoux_c[3] -= dhi3[1]*norm[0] + dhi3[2]*tau1[0] + dhi3[3]*tau2[0]; 
  rhouy_c[3] -= dhi3[1]*norm[1] + dhi3[2]*tau1[1] + dhi3[3]*tau2[1]; 
  rhouz_c[3] -= dhi3[1]*norm[2] + dhi3[2]*tau1[2] + dhi3[3]*tau2[2]; 
  double dbeta4[4]; 
  for (int i = 0; i < 4; ++i) 
    dbeta4[i] = fmax(fmin(beta4[i], 2.0*fabs(da[i])), -2.0*fabs(da[i])); 
  const double dhi4[4] = {dbeta4[0]*evec_m[0] + dbeta4[1]*evec_p[0], dbeta4[0]*evec_m[1] + dbeta4[1]*evec_p[1], dbeta4[0]*evec_m[2] + dbeta4[2] + dbeta4[1]*evec_p[2], dbeta4[0]*evec_m[3] + dbeta4[3] + dbeta4[1]*evec_p[3]}; 
  rho_c[4] -= dhi4[0]; 
  rhoux_c[4] -= dhi4[1]*norm[0] + dhi4[2]*tau1[0] + dhi4[3]*tau2[0]; 
  rhouy_c[4] -= dhi4[1]*norm[1] + dhi4[2]*tau1[1] + dhi4[3]*tau2[1]; 
  rhouz_c[4] -= dhi4[1]*norm[2] + dhi4[2]*tau1[2] + dhi4[3]*tau2[2]; 
  double dbeta5[4]; 
  for (int i = 0; i < 4; ++i) dbeta5[i] = frac[i]*beta5[i]; 
  const double dhi5[4] = {dbeta5[0]*evec_m[0] + dbeta5[1]*evec_p[0], dbeta5[0]*evec_m[1] + dbeta5[1]*evec_p[1], dbeta5[0]*evec_m[2] + dbeta5[2] + dbeta5[1]*evec_p[2], dbeta5[0]*evec_m[3] + dbeta5[3] + dbeta5[1]*evec_p[3]}; 
  rho_c[5] -= dhi5[0]; 
  rhoux_c[5] -= dhi5[1]*norm[0] + dhi5[2]*tau1[0] + dhi5[3]*tau2[0]; 
  rhouy_c[5] -= dhi5[1]*norm[1] + dhi5[2]*tau1[1] + dhi5[3]*tau2[1]; 
  rhouz_c[5] -= dhi5[1]*norm[2] + dhi5[2]*tau1[2] + dhi5[3]*tau2[2]; 
  double dbeta6[4]; 
  for (int i = 0; i < 4; ++i) dbeta6[i] = frac[i]*beta6[i]; 
  const double dhi6[4] = {dbeta6[0]*evec_m[0] + dbeta6[1]*evec_p[0], dbeta6[0]*evec_m[1] + dbeta6[1]*evec_p[1], dbeta6[0]*evec_m[2] + dbeta6[2] + dbeta6[1]*evec_p[2], dbeta6[0]*evec_m[3] + dbeta6[3] + dbeta6[1]*evec_p[3]}; 
  rho_c[6] -= dhi6[0]; 
  rhoux_c[6] -= dhi6[1]*norm[0] + dhi6[2]*tau1[0] + dhi6[3]*tau2[0]; 
  rhouy_c[6] -= dhi6[1]*norm[1] + dhi6[2]*tau1[1] + dhi6[3]*tau2[1]; 
  rhouz_c[6] -= dhi6[1]*norm[2] + dhi6[2]*tau1[2] + dhi6[3]*tau2[2]; 
  double dbeta7[4]; 
  for (int i = 0; i < 4; ++i) dbeta7[i] = frac[i]*beta7[i]; 
  const double dhi7[4] = {dbeta7[0]*evec_m[0] + dbeta7[1]*evec_p[0], dbeta7[0]*evec_m[1] + dbeta7[1]*evec_p[1], dbeta7[0]*evec_m[2] + dbeta7[2] + dbeta7[1]*evec_p[2], dbeta7[0]*evec_m[3] + dbeta7[3] + dbeta7[1]*evec_p[3]}; 
  rho_c[7] -= dhi7[0]; 
  rhoux_c[7] -= dhi7[1]*norm[0] + dhi7[2]*tau1[0] + dhi7[3]*tau2[0]; 
  rhouy_c[7] -= dhi7[1]*norm[1] + dhi7[2]*tau1[1] + dhi7[3]*tau2[1]; 
  rhouz_c[7] -= dhi7[1]*norm[2] + dhi7[2]*tau1[2] + dhi7[3]*tau2[2]; 
  double dbeta8[4]; 
  for (int i = 0; i < 4; ++i) dbeta8[i] = frac[i]*beta8[i]; 
  const double dhi8[4] = {dbeta8[0]*evec_m[0] + dbeta8[1]*evec_p[0], dbeta8[0]*evec_m[1] + dbeta8[1]*evec_p[1], dbeta8[0]*evec_m[2] + dbeta8[2] + dbeta8[1]*evec_p[2], dbeta8[0]*evec_m[3] + dbeta8[3] + dbeta8[1]*evec_p[3]}; 
  rho_c[8] -= dhi8[0]; 
  rhoux_c[8] -= dhi8[1]*norm[0] + dhi8[2]*tau1[0] + dhi8[3]*tau2[0]; 
  rhouy_c[8] -= dhi8[1]*norm[1] + dhi8[2]*tau1[1] + dhi8[3]*tau2[1]; 
  rhouz_c[8] -= dhi8[1]*norm[2] + dhi8[2]*tau1[2] + dhi8[3]*tau2[2]; 
} 

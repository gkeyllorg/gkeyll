#include <float.h> 
#include <gkyl_euler_kernels.h> 
GKYL_CU_DH void fluid_vars_limitery_2x_tensor_p2(double limiter_fac, const struct gkyl_wv_eqn *wv_eqn, 
  const struct gkyl_wave_cell_geom *geom, 
  double *fluid_l, double *fluid_c, double *fluid_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // wv_eqn:                 Wave equation for computing waves for limiting characteristics.
  // geom:                   Geometry on the left (*only works with Cartesian components*).
  // fluid_l/c/r: [rho, rho ux, rho uy, rho uz, energy], Fluid input state vector in left/center/right cells.

  const double *norm = geom->norm[1]; 
  const double *tau1 = geom->tau1[1]; 
  const double *tau2 = geom->tau2[1]; 

  double *rho_l = &fluid_l[0]; 
  double *rhoux_l = &fluid_l[9]; 
  double *rhouy_l = &fluid_l[18]; 
  double *rhouz_l = &fluid_l[27]; 
  double *energy_l = &fluid_l[36]; 

  double *rho_c = &fluid_c[0]; 
  double *rhoux_c = &fluid_c[9]; 
  double *rhouy_c = &fluid_c[18]; 
  double *rhouz_c = &fluid_c[27]; 
  double *energy_c = &fluid_c[36]; 

  double *rho_r = &fluid_r[0]; 
  double *rhoux_r = &fluid_r[9]; 
  double *rhouy_r = &fluid_r[18]; 
  double *rhouz_r = &fluid_r[27]; 
  double *energy_r = &fluid_r[36]; 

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
  rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_l, q_l_local); 
  rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_c, q_c_local); 
  rot_to_local(wv_eqn, tau1, tau2, norm, q_avg_r, q_r_local); 

  double delta_l[5] = {0.0}; 
  double delta_c[5] = {0.0}; 
  double delta_r[5] = {0.0}; 
  delta_l[0] = limiter_fac*(q_c_local[0] - q_l_local[0]); 
  delta_l[1] = limiter_fac*(q_c_local[1] - q_l_local[1]); 
  delta_l[2] = limiter_fac*(q_c_local[2] - q_l_local[2]); 
  delta_l[3] = limiter_fac*(q_c_local[3] - q_l_local[3]); 
  delta_l[4] = limiter_fac*(q_c_local[4] - q_l_local[4]); 
  delta_c[0] = rho_c[2]; 
  delta_c[1] = rhoux_c[2]; 
  delta_c[2] = rhouy_c[2]; 
  delta_c[3] = rhouz_c[2]; 
  delta_c[4] = energy_c[2]; 
  delta_r[0] = limiter_fac*(q_r_local[0] - q_c_local[0]); 
  delta_r[1] = limiter_fac*(q_r_local[1] - q_c_local[1]); 
  delta_r[2] = limiter_fac*(q_r_local[2] - q_c_local[2]); 
  delta_r[3] = limiter_fac*(q_r_local[3] - q_c_local[3]); 
  delta_r[4] = limiter_fac*(q_r_local[4] - q_c_local[4]); 
  double delta_c_local[5] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, delta_c, delta_c_local); 

  // Flux Jacobian of the Euler equations at the cell average (the Roe average of two equal
  // states): the sound waves (u -+ a), by their amplitudes, and the middle wave (u: entropy and
  // shear), by its components.
  const double g1 = container_of(wv_eqn, struct wv_euler, eqn)->gas_gamma - 1.0; 
  const double rrho = 1.0/q_c_local[0]; 
  const double u = q_c_local[1]*rrho; 
  const double v = q_c_local[2]*rrho; 
  const double w = q_c_local[3]*rrho; 
  const double q2 = u*u + v*v + w*w; 
  const double enth = (q_c_local[4] + g1*(q_c_local[4] - 0.5*q_c_local[0]*q2))*rrho; 
  const double aa2 = g1*(enth - 0.5*q2); 
  const double a = sqrt(aa2); 
  const double ra = 1.0/a; 
  const double g1a2 = g1/aa2; 
  const double euv = enth - q2; 
  const double evec_m[5] = {1.0, u - a, v, w, enth - u*a}; 
  const double evec_p[5] = {1.0, u + a, v, w, enth + u*a}; 

  // Amplitudes of the three slopes. 
  double amp_l[7]; 
  { 
    const double a4 = g1a2*(euv*delta_l[0] + u*delta_l[1] + v*delta_l[2] + w*delta_l[3] - delta_l[4]); 
    const double a2 = delta_l[2] - v*delta_l[0]; 
    const double a3 = delta_l[3] - w*delta_l[0]; 
    amp_l[0] = 0.5*((a + u)*delta_l[0] - delta_l[1] - a*a4)*ra; 
    amp_l[1] = 0.5*((a - u)*delta_l[0] + delta_l[1] - a*a4)*ra; 
    amp_l[2] = a4; 
    amp_l[3] = a4*u; 
    amp_l[4] = a4*v + a2; 
    amp_l[5] = a4*w + a3; 
    amp_l[6] = 0.5*a4*q2 + a2*v + a3*w; 
  } 
  double amp_c[7]; 
  { 
    const double a4 = g1a2*(euv*delta_c_local[0] + u*delta_c_local[1] + v*delta_c_local[2] + w*delta_c_local[3] - delta_c_local[4]); 
    const double a2 = delta_c_local[2] - v*delta_c_local[0]; 
    const double a3 = delta_c_local[3] - w*delta_c_local[0]; 
    amp_c[0] = 0.5*((a + u)*delta_c_local[0] - delta_c_local[1] - a*a4)*ra; 
    amp_c[1] = 0.5*((a - u)*delta_c_local[0] + delta_c_local[1] - a*a4)*ra; 
    amp_c[2] = a4; 
    amp_c[3] = a4*u; 
    amp_c[4] = a4*v + a2; 
    amp_c[5] = a4*w + a3; 
    amp_c[6] = 0.5*a4*q2 + a2*v + a3*w; 
  } 
  double amp_r[7]; 
  { 
    const double a4 = g1a2*(euv*delta_r[0] + u*delta_r[1] + v*delta_r[2] + w*delta_r[3] - delta_r[4]); 
    const double a2 = delta_r[2] - v*delta_r[0]; 
    const double a3 = delta_r[3] - w*delta_r[0]; 
    amp_r[0] = 0.5*((a + u)*delta_r[0] - delta_r[1] - a*a4)*ra; 
    amp_r[1] = 0.5*((a - u)*delta_r[0] + delta_r[1] - a*a4)*ra; 
    amp_r[2] = a4; 
    amp_r[3] = a4*u; 
    amp_r[4] = a4*v + a2; 
    amp_r[5] = a4*w + a3; 
    amp_r[6] = 0.5*a4*q2 + a2*v + a3*w; 
  } 

  // minmod of the three slopes of each amplitude (min + max form: no branch on the data) 
  // and the part of the amplitude of the cell it removes. 
  double da[7]; 
  for (int i = 0; i < 7; ++i) { 
    const double amp_min = fmin(fmin(amp_c[i], amp_l[i]), amp_r[i]); 
    const double amp_max = fmax(fmax(amp_c[i], amp_l[i]), amp_r[i]); 
    da[i] = amp_c[i] - (fmax(amp_min, 0.0) + fmin(amp_max, 0.0)); 
  } 

  // The cell loses the eigenvectors times the removed amplitudes. 
  const double dslope[5] = {da[0]*evec_m[0] + da[2] + da[1]*evec_p[0], da[0]*evec_m[1] + da[3] + da[1]*evec_p[1], da[0]*evec_m[2] + da[4] + da[1]*evec_p[2], da[0]*evec_m[3] + da[5] + da[1]*evec_p[3], da[0]*evec_m[4] + da[6] + da[1]*evec_p[4]}; 
  rho_c[2] -= dslope[0]; 
  rhoux_c[2] -= dslope[1]*norm[0] + dslope[2]*tau1[0] + dslope[3]*tau2[0]; 
  rhouy_c[2] -= dslope[1]*norm[1] + dslope[2]*tau1[1] + dslope[3]*tau2[1]; 
  rhouz_c[2] -= dslope[1]*norm[2] + dslope[2]*tau1[2] + dslope[3]*tau2[2]; 
  energy_c[2] -= dslope[4]; 

  // Amplitudes of the higher coefficients on the same eigenvectors. 
  double hi3[5] = {rho_c[3], rhoux_c[3], rhouy_c[3], rhouz_c[3], energy_c[3]}; 
  double hi3_local[5] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, hi3, hi3_local); 
  double beta3[7]; 
  { 
    const double a4 = g1a2*(euv*hi3_local[0] + u*hi3_local[1] + v*hi3_local[2] + w*hi3_local[3] - hi3_local[4]); 
    const double a2 = hi3_local[2] - v*hi3_local[0]; 
    const double a3 = hi3_local[3] - w*hi3_local[0]; 
    beta3[0] = 0.5*((a + u)*hi3_local[0] - hi3_local[1] - a*a4)*ra; 
    beta3[1] = 0.5*((a - u)*hi3_local[0] + hi3_local[1] - a*a4)*ra; 
    beta3[2] = a4; 
    beta3[3] = a4*u; 
    beta3[4] = a4*v + a2; 
    beta3[5] = a4*w + a3; 
    beta3[6] = 0.5*a4*q2 + a2*v + a3*w; 
  } 
  double hi4[5] = {rho_c[4], rhoux_c[4], rhouy_c[4], rhouz_c[4], energy_c[4]}; 
  double hi4_local[5] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, hi4, hi4_local); 
  double beta4[7]; 
  { 
    const double a4 = g1a2*(euv*hi4_local[0] + u*hi4_local[1] + v*hi4_local[2] + w*hi4_local[3] - hi4_local[4]); 
    const double a2 = hi4_local[2] - v*hi4_local[0]; 
    const double a3 = hi4_local[3] - w*hi4_local[0]; 
    beta4[0] = 0.5*((a + u)*hi4_local[0] - hi4_local[1] - a*a4)*ra; 
    beta4[1] = 0.5*((a - u)*hi4_local[0] + hi4_local[1] - a*a4)*ra; 
    beta4[2] = a4; 
    beta4[3] = a4*u; 
    beta4[4] = a4*v + a2; 
    beta4[5] = a4*w + a3; 
    beta4[6] = 0.5*a4*q2 + a2*v + a3*w; 
  } 
  double hi5[5] = {rho_c[5], rhoux_c[5], rhouy_c[5], rhouz_c[5], energy_c[5]}; 
  double hi5_local[5] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, hi5, hi5_local); 
  double beta5[7]; 
  { 
    const double a4 = g1a2*(euv*hi5_local[0] + u*hi5_local[1] + v*hi5_local[2] + w*hi5_local[3] - hi5_local[4]); 
    const double a2 = hi5_local[2] - v*hi5_local[0]; 
    const double a3 = hi5_local[3] - w*hi5_local[0]; 
    beta5[0] = 0.5*((a + u)*hi5_local[0] - hi5_local[1] - a*a4)*ra; 
    beta5[1] = 0.5*((a - u)*hi5_local[0] + hi5_local[1] - a*a4)*ra; 
    beta5[2] = a4; 
    beta5[3] = a4*u; 
    beta5[4] = a4*v + a2; 
    beta5[5] = a4*w + a3; 
    beta5[6] = 0.5*a4*q2 + a2*v + a3*w; 
  } 
  double hi6[5] = {rho_c[6], rhoux_c[6], rhouy_c[6], rhouz_c[6], energy_c[6]}; 
  double hi6_local[5] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, hi6, hi6_local); 
  double beta6[7]; 
  { 
    const double a4 = g1a2*(euv*hi6_local[0] + u*hi6_local[1] + v*hi6_local[2] + w*hi6_local[3] - hi6_local[4]); 
    const double a2 = hi6_local[2] - v*hi6_local[0]; 
    const double a3 = hi6_local[3] - w*hi6_local[0]; 
    beta6[0] = 0.5*((a + u)*hi6_local[0] - hi6_local[1] - a*a4)*ra; 
    beta6[1] = 0.5*((a - u)*hi6_local[0] + hi6_local[1] - a*a4)*ra; 
    beta6[2] = a4; 
    beta6[3] = a4*u; 
    beta6[4] = a4*v + a2; 
    beta6[5] = a4*w + a3; 
    beta6[6] = 0.5*a4*q2 + a2*v + a3*w; 
  } 
  double hi7[5] = {rho_c[7], rhoux_c[7], rhouy_c[7], rhouz_c[7], energy_c[7]}; 
  double hi7_local[5] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, hi7, hi7_local); 
  double beta7[7]; 
  { 
    const double a4 = g1a2*(euv*hi7_local[0] + u*hi7_local[1] + v*hi7_local[2] + w*hi7_local[3] - hi7_local[4]); 
    const double a2 = hi7_local[2] - v*hi7_local[0]; 
    const double a3 = hi7_local[3] - w*hi7_local[0]; 
    beta7[0] = 0.5*((a + u)*hi7_local[0] - hi7_local[1] - a*a4)*ra; 
    beta7[1] = 0.5*((a - u)*hi7_local[0] + hi7_local[1] - a*a4)*ra; 
    beta7[2] = a4; 
    beta7[3] = a4*u; 
    beta7[4] = a4*v + a2; 
    beta7[5] = a4*w + a3; 
    beta7[6] = 0.5*a4*q2 + a2*v + a3*w; 
  } 
  double hi8[5] = {rho_c[8], rhoux_c[8], rhouy_c[8], rhouz_c[8], energy_c[8]}; 
  double hi8_local[5] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, hi8, hi8_local); 
  double beta8[7]; 
  { 
    const double a4 = g1a2*(euv*hi8_local[0] + u*hi8_local[1] + v*hi8_local[2] + w*hi8_local[3] - hi8_local[4]); 
    const double a2 = hi8_local[2] - v*hi8_local[0]; 
    const double a3 = hi8_local[3] - w*hi8_local[0]; 
    beta8[0] = 0.5*((a + u)*hi8_local[0] - hi8_local[1] - a*a4)*ra; 
    beta8[1] = 0.5*((a - u)*hi8_local[0] + hi8_local[1] - a*a4)*ra; 
    beta8[2] = a4; 
    beta8[3] = a4*u; 
    beta8[4] = a4*v + a2; 
    beta8[5] = a4*w + a3; 
    beta8[6] = 0.5*a4*q2 + a2*v + a3*w; 
  } 

  // Each pure higher amplitude (coordinate y alone) loses min(|beta|, 2.0 |da|). 
  // The mixed and transverse higher amplitudes of each wave lose the fraction 
  // |da| / (|amp_c| + sum |beta|) of them. 
  double frac[7]; 
  for (int i = 0; i < 7; ++i) 
    frac[i] = fabs(da[i])/fmax(fabs(amp_c[i]) + fabs(beta3[i]) + fabs(beta4[i]) + fabs(beta6[i]) + fabs(beta7[i]) + fabs(beta8[i]), DBL_MIN); 
  double dbeta3[7]; 
  for (int i = 0; i < 7; ++i) dbeta3[i] = frac[i]*beta3[i]; 
  const double dhi3[5] = {dbeta3[0]*evec_m[0] + dbeta3[2] + dbeta3[1]*evec_p[0], dbeta3[0]*evec_m[1] + dbeta3[3] + dbeta3[1]*evec_p[1], dbeta3[0]*evec_m[2] + dbeta3[4] + dbeta3[1]*evec_p[2], dbeta3[0]*evec_m[3] + dbeta3[5] + dbeta3[1]*evec_p[3], dbeta3[0]*evec_m[4] + dbeta3[6] + dbeta3[1]*evec_p[4]}; 
  rho_c[3] -= dhi3[0]; 
  rhoux_c[3] -= dhi3[1]*norm[0] + dhi3[2]*tau1[0] + dhi3[3]*tau2[0]; 
  rhouy_c[3] -= dhi3[1]*norm[1] + dhi3[2]*tau1[1] + dhi3[3]*tau2[1]; 
  rhouz_c[3] -= dhi3[1]*norm[2] + dhi3[2]*tau1[2] + dhi3[3]*tau2[2]; 
  energy_c[3] -= dhi3[4]; 
  double dbeta4[7]; 
  for (int i = 0; i < 7; ++i) dbeta4[i] = frac[i]*beta4[i]; 
  const double dhi4[5] = {dbeta4[0]*evec_m[0] + dbeta4[2] + dbeta4[1]*evec_p[0], dbeta4[0]*evec_m[1] + dbeta4[3] + dbeta4[1]*evec_p[1], dbeta4[0]*evec_m[2] + dbeta4[4] + dbeta4[1]*evec_p[2], dbeta4[0]*evec_m[3] + dbeta4[5] + dbeta4[1]*evec_p[3], dbeta4[0]*evec_m[4] + dbeta4[6] + dbeta4[1]*evec_p[4]}; 
  rho_c[4] -= dhi4[0]; 
  rhoux_c[4] -= dhi4[1]*norm[0] + dhi4[2]*tau1[0] + dhi4[3]*tau2[0]; 
  rhouy_c[4] -= dhi4[1]*norm[1] + dhi4[2]*tau1[1] + dhi4[3]*tau2[1]; 
  rhouz_c[4] -= dhi4[1]*norm[2] + dhi4[2]*tau1[2] + dhi4[3]*tau2[2]; 
  energy_c[4] -= dhi4[4]; 
  double dbeta5[7]; 
  for (int i = 0; i < 7; ++i) 
    dbeta5[i] = fmax(fmin(beta5[i], 2.0*fabs(da[i])), -2.0*fabs(da[i])); 
  const double dhi5[5] = {dbeta5[0]*evec_m[0] + dbeta5[2] + dbeta5[1]*evec_p[0], dbeta5[0]*evec_m[1] + dbeta5[3] + dbeta5[1]*evec_p[1], dbeta5[0]*evec_m[2] + dbeta5[4] + dbeta5[1]*evec_p[2], dbeta5[0]*evec_m[3] + dbeta5[5] + dbeta5[1]*evec_p[3], dbeta5[0]*evec_m[4] + dbeta5[6] + dbeta5[1]*evec_p[4]}; 
  rho_c[5] -= dhi5[0]; 
  rhoux_c[5] -= dhi5[1]*norm[0] + dhi5[2]*tau1[0] + dhi5[3]*tau2[0]; 
  rhouy_c[5] -= dhi5[1]*norm[1] + dhi5[2]*tau1[1] + dhi5[3]*tau2[1]; 
  rhouz_c[5] -= dhi5[1]*norm[2] + dhi5[2]*tau1[2] + dhi5[3]*tau2[2]; 
  energy_c[5] -= dhi5[4]; 
  double dbeta6[7]; 
  for (int i = 0; i < 7; ++i) dbeta6[i] = frac[i]*beta6[i]; 
  const double dhi6[5] = {dbeta6[0]*evec_m[0] + dbeta6[2] + dbeta6[1]*evec_p[0], dbeta6[0]*evec_m[1] + dbeta6[3] + dbeta6[1]*evec_p[1], dbeta6[0]*evec_m[2] + dbeta6[4] + dbeta6[1]*evec_p[2], dbeta6[0]*evec_m[3] + dbeta6[5] + dbeta6[1]*evec_p[3], dbeta6[0]*evec_m[4] + dbeta6[6] + dbeta6[1]*evec_p[4]}; 
  rho_c[6] -= dhi6[0]; 
  rhoux_c[6] -= dhi6[1]*norm[0] + dhi6[2]*tau1[0] + dhi6[3]*tau2[0]; 
  rhouy_c[6] -= dhi6[1]*norm[1] + dhi6[2]*tau1[1] + dhi6[3]*tau2[1]; 
  rhouz_c[6] -= dhi6[1]*norm[2] + dhi6[2]*tau1[2] + dhi6[3]*tau2[2]; 
  energy_c[6] -= dhi6[4]; 
  double dbeta7[7]; 
  for (int i = 0; i < 7; ++i) dbeta7[i] = frac[i]*beta7[i]; 
  const double dhi7[5] = {dbeta7[0]*evec_m[0] + dbeta7[2] + dbeta7[1]*evec_p[0], dbeta7[0]*evec_m[1] + dbeta7[3] + dbeta7[1]*evec_p[1], dbeta7[0]*evec_m[2] + dbeta7[4] + dbeta7[1]*evec_p[2], dbeta7[0]*evec_m[3] + dbeta7[5] + dbeta7[1]*evec_p[3], dbeta7[0]*evec_m[4] + dbeta7[6] + dbeta7[1]*evec_p[4]}; 
  rho_c[7] -= dhi7[0]; 
  rhoux_c[7] -= dhi7[1]*norm[0] + dhi7[2]*tau1[0] + dhi7[3]*tau2[0]; 
  rhouy_c[7] -= dhi7[1]*norm[1] + dhi7[2]*tau1[1] + dhi7[3]*tau2[1]; 
  rhouz_c[7] -= dhi7[1]*norm[2] + dhi7[2]*tau1[2] + dhi7[3]*tau2[2]; 
  energy_c[7] -= dhi7[4]; 
  double dbeta8[7]; 
  for (int i = 0; i < 7; ++i) dbeta8[i] = frac[i]*beta8[i]; 
  const double dhi8[5] = {dbeta8[0]*evec_m[0] + dbeta8[2] + dbeta8[1]*evec_p[0], dbeta8[0]*evec_m[1] + dbeta8[3] + dbeta8[1]*evec_p[1], dbeta8[0]*evec_m[2] + dbeta8[4] + dbeta8[1]*evec_p[2], dbeta8[0]*evec_m[3] + dbeta8[5] + dbeta8[1]*evec_p[3], dbeta8[0]*evec_m[4] + dbeta8[6] + dbeta8[1]*evec_p[4]}; 
  rho_c[8] -= dhi8[0]; 
  rhoux_c[8] -= dhi8[1]*norm[0] + dhi8[2]*tau1[0] + dhi8[3]*tau2[0]; 
  rhouy_c[8] -= dhi8[1]*norm[1] + dhi8[2]*tau1[1] + dhi8[3]*tau2[1]; 
  rhouz_c[8] -= dhi8[1]*norm[2] + dhi8[2]*tau1[2] + dhi8[3]*tau2[2]; 
  energy_c[8] -= dhi8[4]; 
} 

#include <float.h> 
#include <gkyl_euler_kernels.h> 
GKYL_CU_DH void fluid_vars_limiterx_1x_ser_p3(double limiter_fac, const struct gkyl_wv_eqn *wv_eqn, 
  const struct gkyl_wave_cell_geom *geom, 
  double *fluid_l, double *fluid_c, double *fluid_r)
{ 
  // limiter_fac:            Factor for relationship between cell slopes and cell average differences (by default: 1/sqrt(3)).
  // wv_eqn:                 Wave equation for computing waves for limiting characteristics.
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
  rho_c[1] -= dslope[0]; 
  rhoux_c[1] -= dslope[1]*norm[0] + dslope[2]*tau1[0] + dslope[3]*tau2[0]; 
  rhouy_c[1] -= dslope[1]*norm[1] + dslope[2]*tau1[1] + dslope[3]*tau2[1]; 
  rhouz_c[1] -= dslope[1]*norm[2] + dslope[2]*tau1[2] + dslope[3]*tau2[2]; 
  energy_c[1] -= dslope[4]; 

  // Amplitudes of the higher coefficients on the same eigenvectors. 
  double hi2[5] = {rho_c[2], rhoux_c[2], rhouy_c[2], rhouz_c[2], energy_c[2]}; 
  double hi2_local[5] = {0.0}; 
  rot_to_local(wv_eqn, tau1, tau2, norm, hi2, hi2_local); 
  double beta2[7]; 
  { 
    const double a4 = g1a2*(euv*hi2_local[0] + u*hi2_local[1] + v*hi2_local[2] + w*hi2_local[3] - hi2_local[4]); 
    const double a2 = hi2_local[2] - v*hi2_local[0]; 
    const double a3 = hi2_local[3] - w*hi2_local[0]; 
    beta2[0] = 0.5*((a + u)*hi2_local[0] - hi2_local[1] - a*a4)*ra; 
    beta2[1] = 0.5*((a - u)*hi2_local[0] + hi2_local[1] - a*a4)*ra; 
    beta2[2] = a4; 
    beta2[3] = a4*u; 
    beta2[4] = a4*v + a2; 
    beta2[5] = a4*w + a3; 
    beta2[6] = 0.5*a4*q2 + a2*v + a3*w; 
  } 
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

  // Each pure higher amplitude (coordinate x alone) loses min(|beta|, 2.0 |da|). 
  double dbeta2[7]; 
  for (int i = 0; i < 7; ++i) 
    dbeta2[i] = fmax(fmin(beta2[i], 2.0*fabs(da[i])), -2.0*fabs(da[i])); 
  const double dhi2[5] = {dbeta2[0]*evec_m[0] + dbeta2[2] + dbeta2[1]*evec_p[0], dbeta2[0]*evec_m[1] + dbeta2[3] + dbeta2[1]*evec_p[1], dbeta2[0]*evec_m[2] + dbeta2[4] + dbeta2[1]*evec_p[2], dbeta2[0]*evec_m[3] + dbeta2[5] + dbeta2[1]*evec_p[3], dbeta2[0]*evec_m[4] + dbeta2[6] + dbeta2[1]*evec_p[4]}; 
  rho_c[2] -= dhi2[0]; 
  rhoux_c[2] -= dhi2[1]*norm[0] + dhi2[2]*tau1[0] + dhi2[3]*tau2[0]; 
  rhouy_c[2] -= dhi2[1]*norm[1] + dhi2[2]*tau1[1] + dhi2[3]*tau2[1]; 
  rhouz_c[2] -= dhi2[1]*norm[2] + dhi2[2]*tau1[2] + dhi2[3]*tau2[2]; 
  energy_c[2] -= dhi2[4]; 
  double dbeta3[7]; 
  for (int i = 0; i < 7; ++i) 
    dbeta3[i] = fmax(fmin(beta3[i], 2.0*fabs(da[i])), -2.0*fabs(da[i])); 
  const double dhi3[5] = {dbeta3[0]*evec_m[0] + dbeta3[2] + dbeta3[1]*evec_p[0], dbeta3[0]*evec_m[1] + dbeta3[3] + dbeta3[1]*evec_p[1], dbeta3[0]*evec_m[2] + dbeta3[4] + dbeta3[1]*evec_p[2], dbeta3[0]*evec_m[3] + dbeta3[5] + dbeta3[1]*evec_p[3], dbeta3[0]*evec_m[4] + dbeta3[6] + dbeta3[1]*evec_p[4]}; 
  rho_c[3] -= dhi3[0]; 
  rhoux_c[3] -= dhi3[1]*norm[0] + dhi3[2]*tau1[0] + dhi3[3]*tau2[0]; 
  rhouy_c[3] -= dhi3[1]*norm[1] + dhi3[2]*tau1[1] + dhi3[3]*tau2[1]; 
  rhouz_c[3] -= dhi3[1]*norm[2] + dhi3[2]*tau1[2] + dhi3[3]*tau2[2]; 
  energy_c[3] -= dhi3[4]; 
} 

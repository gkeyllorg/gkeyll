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

  // Flux Jacobian of the Euler equations at the cell average (the Roe average of two 
  // equal states): the sound waves (u -+ a), by their amplitudes, and the middle wave 
  // (u: entropy and shear), by its components. 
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
  const double a4_l = g1a2*(euv*delta_l[0] + u*delta_l[1] + v*delta_l[2] + w*delta_l[3] - delta_l[4]); 
  const double a2_l = delta_l[2] - v*delta_l[0]; 
  const double a3_l = delta_l[3] - w*delta_l[0]; 
  const double a5_l = 0.5*(delta_l[1] + (a - u)*delta_l[0] - a*a4_l)*ra; 
  const double a1_l = delta_l[0] - a4_l - a5_l; 
  const double amp_l[7] = {a1_l, a5_l, a4_l, a4_l*u, a4_l*v + a2_l, a4_l*w + a3_l, 
    0.5*a4_l*q2 + a2_l*v + a3_l*w}; 
  const double a4_c = g1a2*(euv*delta_c_local[0] + u*delta_c_local[1] + v*delta_c_local[2] + w*delta_c_local[3] - delta_c_local[4]); 
  const double a2_c = delta_c_local[2] - v*delta_c_local[0]; 
  const double a3_c = delta_c_local[3] - w*delta_c_local[0]; 
  const double a5_c = 0.5*(delta_c_local[1] + (a - u)*delta_c_local[0] - a*a4_c)*ra; 
  const double a1_c = delta_c_local[0] - a4_c - a5_c; 
  const double amp_c[7] = {a1_c, a5_c, a4_c, a4_c*u, a4_c*v + a2_c, a4_c*w + a3_c, 
    0.5*a4_c*q2 + a2_c*v + a3_c*w}; 
  const double a4_r = g1a2*(euv*delta_r[0] + u*delta_r[1] + v*delta_r[2] + w*delta_r[3] - delta_r[4]); 
  const double a2_r = delta_r[2] - v*delta_r[0]; 
  const double a3_r = delta_r[3] - w*delta_r[0]; 
  const double a5_r = 0.5*(delta_r[1] + (a - u)*delta_r[0] - a*a4_r)*ra; 
  const double a1_r = delta_r[0] - a4_r - a5_r; 
  const double amp_r[7] = {a1_r, a5_r, a4_r, a4_r*u, a4_r*v + a2_r, a4_r*w + a3_r, 
    0.5*a4_r*q2 + a2_r*v + a3_r*w}; 

  // minmod of the three slopes of each amplitude (min + max form: no branch on the data), 
  // its change of the slope of the cell and the size of the three slopes. 
  double mm[7], amp_change[7], amp_size[7]; 
  for (int i = 0; i < 7; ++i) { 
    const double amp_min = fmin(fmin(amp_c[i], amp_l[i]), amp_r[i]); 
    const double amp_max = fmax(fmax(amp_c[i], amp_l[i]), amp_r[i]); 
    mm[i] = fmax(amp_min, 0.0) + fmin(amp_max, 0.0); 
    amp_change[i] = fabs(mm[i] - amp_c[i]); 
    amp_size[i] = fabs(amp_c[i]) + fabs(amp_l[i]) + fabs(amp_r[i]); 
  } 

  double slope[5]; 
  slope[0] = mm[0]*evec_m[0] + mm[2] + mm[1]*evec_p[0]; 
  slope[1] = mm[0]*evec_m[1] + mm[3] + mm[1]*evec_p[1]; 
  slope[2] = mm[0]*evec_m[2] + mm[4] + mm[1]*evec_p[2]; 
  slope[3] = mm[0]*evec_m[3] + mm[5] + mm[1]*evec_p[3]; 
  slope[4] = mm[0]*evec_m[4] + mm[6] + mm[1]*evec_p[4]; 

  // Rotate limited slope back to global coordinates 
  rho_c[2] = slope[0]; 
  rhoux_c[2] = slope[1]*norm[0] + slope[2]*tau1[0] + slope[3]*tau2[0]; 
  rhouy_c[2] = slope[1]*norm[1] + slope[2]*tau1[1] + slope[3]*tau2[1]; 
  rhouz_c[2] = slope[1]*norm[2] + slope[2]*tau1[2] + slope[3]*tau2[2]; 
  energy_c[2] = slope[4]; 
  // Components (in the local frame) whose slope the limiter changed by more than round-off: 
  // the change summed over the waves against the size of the component and of its slopes in 
  // the three cells. 
  int is_limited[5]; 
  is_limited[0] = amp_change[0]*fabs(evec_m[0]) + amp_change[1]*fabs(evec_p[0]) + amp_change[2] 
    > 1.0e-12*(fabs(q_l_local[0]) + fabs(q_c_local[0]) + fabs(q_r_local[0]) 
    + amp_size[0]*fabs(evec_m[0]) + amp_size[1]*fabs(evec_p[0]) + amp_size[2]); 
  is_limited[1] = amp_change[0]*fabs(evec_m[1]) + amp_change[1]*fabs(evec_p[1]) + amp_change[3] 
    > 1.0e-12*(fabs(q_l_local[1]) + fabs(q_c_local[1]) + fabs(q_r_local[1]) 
    + amp_size[0]*fabs(evec_m[1]) + amp_size[1]*fabs(evec_p[1]) + amp_size[3]); 
  is_limited[2] = amp_change[0]*fabs(evec_m[2]) + amp_change[1]*fabs(evec_p[2]) + amp_change[4] 
    > 1.0e-12*(fabs(q_l_local[2]) + fabs(q_c_local[2]) + fabs(q_r_local[2]) 
    + amp_size[0]*fabs(evec_m[2]) + amp_size[1]*fabs(evec_p[2]) + amp_size[4]); 
  is_limited[3] = amp_change[0]*fabs(evec_m[3]) + amp_change[1]*fabs(evec_p[3]) + amp_change[5] 
    > 1.0e-12*(fabs(q_l_local[3]) + fabs(q_c_local[3]) + fabs(q_r_local[3]) 
    + amp_size[0]*fabs(evec_m[3]) + amp_size[1]*fabs(evec_p[3]) + amp_size[5]); 
  is_limited[4] = amp_change[0]*fabs(evec_m[4]) + amp_change[1]*fabs(evec_p[4]) + amp_change[6] 
    > 1.0e-12*(fabs(q_l_local[4]) + fabs(q_c_local[4]) + fabs(q_r_local[4]) 
    + amp_size[0]*fabs(evec_m[4]) + amp_size[1]*fabs(evec_p[4]) + amp_size[6]); 
  // A limited local momentum component drops the higher coefficients of the global 
  // momentum components it projects onto. 
  int is_limited_ux = (is_limited[1] && norm[0] != 0.0) || (is_limited[2] && tau1[0] != 0.0) || (is_limited[3] && tau2[0] != 0.0); 
  int is_limited_uy = (is_limited[1] && norm[1] != 0.0) || (is_limited[2] && tau1[1] != 0.0) || (is_limited[3] && tau2[1] != 0.0); 
  int is_limited_uz = (is_limited[1] && norm[2] != 0.0) || (is_limited[2] && tau1[2] != 0.0) || (is_limited[3] && tau2[2] != 0.0); 
  rho_c[3] = is_limited[0] ? 0.0 : rho_c[3]; 
  rho_c[4] = is_limited[0] ? 0.0 : rho_c[4]; 
  rho_c[5] = is_limited[0] ? 0.0 : rho_c[5]; 
  rho_c[6] = is_limited[0] ? 0.0 : rho_c[6]; 
  rho_c[7] = is_limited[0] ? 0.0 : rho_c[7]; 
  rho_c[8] = is_limited[0] ? 0.0 : rho_c[8]; 
  rhoux_c[3] = is_limited_ux ? 0.0 : rhoux_c[3]; 
  rhoux_c[4] = is_limited_ux ? 0.0 : rhoux_c[4]; 
  rhoux_c[5] = is_limited_ux ? 0.0 : rhoux_c[5]; 
  rhoux_c[6] = is_limited_ux ? 0.0 : rhoux_c[6]; 
  rhoux_c[7] = is_limited_ux ? 0.0 : rhoux_c[7]; 
  rhoux_c[8] = is_limited_ux ? 0.0 : rhoux_c[8]; 
  rhouy_c[3] = is_limited_uy ? 0.0 : rhouy_c[3]; 
  rhouy_c[4] = is_limited_uy ? 0.0 : rhouy_c[4]; 
  rhouy_c[5] = is_limited_uy ? 0.0 : rhouy_c[5]; 
  rhouy_c[6] = is_limited_uy ? 0.0 : rhouy_c[6]; 
  rhouy_c[7] = is_limited_uy ? 0.0 : rhouy_c[7]; 
  rhouy_c[8] = is_limited_uy ? 0.0 : rhouy_c[8]; 
  rhouz_c[3] = is_limited_uz ? 0.0 : rhouz_c[3]; 
  rhouz_c[4] = is_limited_uz ? 0.0 : rhouz_c[4]; 
  rhouz_c[5] = is_limited_uz ? 0.0 : rhouz_c[5]; 
  rhouz_c[6] = is_limited_uz ? 0.0 : rhouz_c[6]; 
  rhouz_c[7] = is_limited_uz ? 0.0 : rhouz_c[7]; 
  rhouz_c[8] = is_limited_uz ? 0.0 : rhouz_c[8]; 
  energy_c[3] = is_limited[4] ? 0.0 : energy_c[3]; 
  energy_c[4] = is_limited[4] ? 0.0 : energy_c[4]; 
  energy_c[5] = is_limited[4] ? 0.0 : energy_c[5]; 
  energy_c[6] = is_limited[4] ? 0.0 : energy_c[6]; 
  energy_c[7] = is_limited[4] ? 0.0 : energy_c[7]; 
  energy_c[8] = is_limited[4] ? 0.0 : energy_c[8]; 
} 

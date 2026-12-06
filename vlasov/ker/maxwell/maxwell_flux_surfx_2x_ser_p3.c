#include <gkyl_maxwell_kernels.h> 
GKYL_CU_DH void maxwell_flux_surfx_2x_ser_p3(const struct gkyl_wv_eqn *wv_eqn, const struct gkyl_wave_cell_geom *geom,
    double tau, const double *jacob_pos_l, const double *jacob_pos_r, const double *em_l, const double *em_r,
    double* GKYL_RESTRICT flux) 
{ 
  // wv_eqn:       Wave equation of Maxwell's equations: the waves of the interface.
  // geom:         Geometry of the interface (the lower face of the right cell).
  // tau:          Fraction of the upwind penalty (0: central flux, 1: upwind flux).
  // jacob_pos_l/r: Position-map Jacobian of the cells left/right of the interface.
  // em_l/r:       [Ex, Ey, Ez, Bx, By, Bz, phi, psi] times the Jacobian, in the cells left/right
  //               of the interface.
  // flux:         Output surface expansion of the numerical flux, along the coordinate
  //               direction (8 components, 4 modes each).

  const struct wv_maxwell *maxwell = container_of(wv_eqn, struct wv_maxwell, eqn); 
  const double c = maxwell->c, e_fact = maxwell->e_fact, b_fact = maxwell->b_fact; 
  const double rjac_l = 1.0/jacob_pos_l[0]; 
  const double rjac_r = 1.0/jacob_pos_r[0]; 
  const double lenr = geom->lenr[0]; 
  const double *tau1 = geom->tau1[0], *tau2 = geom->tau2[0], *norm = geom->norm[0]; 

  const double *ex_l = &em_l[0]; 
  const double *ey_l = &em_l[12]; 
  const double *ez_l = &em_l[24]; 
  const double *bx_l = &em_l[36]; 
  const double *by_l = &em_l[48]; 
  const double *bz_l = &em_l[60]; 
  const double *phi_l = &em_l[72]; 
  const double *psi_l = &em_l[84]; 

  const double *ex_r = &em_r[0]; 
  const double *ey_r = &em_r[12]; 
  const double *ez_r = &em_r[24]; 
  const double *bx_r = &em_r[36]; 
  const double *by_r = &em_r[48]; 
  const double *bz_r = &em_r[60]; 
  const double *phi_r = &em_r[72]; 
  const double *psi_r = &em_r[84]; 

  double q_l[4][8]; 
  double q_r[4][8]; 
  q_l[0][0] = rjac_l*(1.8708286933869707*ex_l[8]+1.5811388300841895*ex_l[4]+1.224744871391589*ex_l[1]+0.7071067811865475*ex_l[0]); 
  q_l[1][0] = rjac_l*(1.8708286933869707*ex_l[10]+1.5811388300841898*ex_l[6]+1.224744871391589*ex_l[3]+0.7071067811865475*ex_l[2]); 
  q_l[2][0] = rjac_l*(1.224744871391589*ex_l[7]+0.7071067811865475*ex_l[5]); 
  q_l[3][0] = rjac_l*(1.2247448713915887*ex_l[11]+0.7071067811865475*ex_l[9]); 
  q_l[0][1] = rjac_l*(1.8708286933869707*ey_l[8]+1.5811388300841895*ey_l[4]+1.224744871391589*ey_l[1]+0.7071067811865475*ey_l[0]); 
  q_l[1][1] = rjac_l*(1.8708286933869707*ey_l[10]+1.5811388300841898*ey_l[6]+1.224744871391589*ey_l[3]+0.7071067811865475*ey_l[2]); 
  q_l[2][1] = rjac_l*(1.224744871391589*ey_l[7]+0.7071067811865475*ey_l[5]); 
  q_l[3][1] = rjac_l*(1.2247448713915887*ey_l[11]+0.7071067811865475*ey_l[9]); 
  q_l[0][2] = rjac_l*(1.8708286933869707*ez_l[8]+1.5811388300841895*ez_l[4]+1.224744871391589*ez_l[1]+0.7071067811865475*ez_l[0]); 
  q_l[1][2] = rjac_l*(1.8708286933869707*ez_l[10]+1.5811388300841898*ez_l[6]+1.224744871391589*ez_l[3]+0.7071067811865475*ez_l[2]); 
  q_l[2][2] = rjac_l*(1.224744871391589*ez_l[7]+0.7071067811865475*ez_l[5]); 
  q_l[3][2] = rjac_l*(1.2247448713915887*ez_l[11]+0.7071067811865475*ez_l[9]); 
  q_l[0][3] = rjac_l*(1.8708286933869707*bx_l[8]+1.5811388300841895*bx_l[4]+1.224744871391589*bx_l[1]+0.7071067811865475*bx_l[0]); 
  q_l[1][3] = rjac_l*(1.8708286933869707*bx_l[10]+1.5811388300841898*bx_l[6]+1.224744871391589*bx_l[3]+0.7071067811865475*bx_l[2]); 
  q_l[2][3] = rjac_l*(1.224744871391589*bx_l[7]+0.7071067811865475*bx_l[5]); 
  q_l[3][3] = rjac_l*(1.2247448713915887*bx_l[11]+0.7071067811865475*bx_l[9]); 
  q_l[0][4] = rjac_l*(1.8708286933869707*by_l[8]+1.5811388300841895*by_l[4]+1.224744871391589*by_l[1]+0.7071067811865475*by_l[0]); 
  q_l[1][4] = rjac_l*(1.8708286933869707*by_l[10]+1.5811388300841898*by_l[6]+1.224744871391589*by_l[3]+0.7071067811865475*by_l[2]); 
  q_l[2][4] = rjac_l*(1.224744871391589*by_l[7]+0.7071067811865475*by_l[5]); 
  q_l[3][4] = rjac_l*(1.2247448713915887*by_l[11]+0.7071067811865475*by_l[9]); 
  q_l[0][5] = rjac_l*(1.8708286933869707*bz_l[8]+1.5811388300841895*bz_l[4]+1.224744871391589*bz_l[1]+0.7071067811865475*bz_l[0]); 
  q_l[1][5] = rjac_l*(1.8708286933869707*bz_l[10]+1.5811388300841898*bz_l[6]+1.224744871391589*bz_l[3]+0.7071067811865475*bz_l[2]); 
  q_l[2][5] = rjac_l*(1.224744871391589*bz_l[7]+0.7071067811865475*bz_l[5]); 
  q_l[3][5] = rjac_l*(1.2247448713915887*bz_l[11]+0.7071067811865475*bz_l[9]); 
  q_l[0][6] = rjac_l*(1.8708286933869707*phi_l[8]+1.5811388300841895*phi_l[4]+1.224744871391589*phi_l[1]+0.7071067811865475*phi_l[0]); 
  q_l[1][6] = rjac_l*(1.8708286933869707*phi_l[10]+1.5811388300841898*phi_l[6]+1.224744871391589*phi_l[3]+0.7071067811865475*phi_l[2]); 
  q_l[2][6] = rjac_l*(1.224744871391589*phi_l[7]+0.7071067811865475*phi_l[5]); 
  q_l[3][6] = rjac_l*(1.2247448713915887*phi_l[11]+0.7071067811865475*phi_l[9]); 
  q_l[0][7] = rjac_l*(1.8708286933869707*psi_l[8]+1.5811388300841895*psi_l[4]+1.224744871391589*psi_l[1]+0.7071067811865475*psi_l[0]); 
  q_l[1][7] = rjac_l*(1.8708286933869707*psi_l[10]+1.5811388300841898*psi_l[6]+1.224744871391589*psi_l[3]+0.7071067811865475*psi_l[2]); 
  q_l[2][7] = rjac_l*(1.224744871391589*psi_l[7]+0.7071067811865475*psi_l[5]); 
  q_l[3][7] = rjac_l*(1.2247448713915887*psi_l[11]+0.7071067811865475*psi_l[9]); 

  q_r[0][0] = rjac_r*(-(1.8708286933869707*ex_r[8])+1.5811388300841895*ex_r[4]-1.224744871391589*ex_r[1]+0.7071067811865475*ex_r[0]); 
  q_r[1][0] = rjac_r*(-(1.8708286933869707*ex_r[10])+1.5811388300841898*ex_r[6]-1.224744871391589*ex_r[3]+0.7071067811865475*ex_r[2]); 
  q_r[2][0] = rjac_r*(0.7071067811865475*ex_r[5]-1.224744871391589*ex_r[7]); 
  q_r[3][0] = rjac_r*(0.7071067811865475*ex_r[9]-1.2247448713915887*ex_r[11]); 
  q_r[0][1] = rjac_r*(-(1.8708286933869707*ey_r[8])+1.5811388300841895*ey_r[4]-1.224744871391589*ey_r[1]+0.7071067811865475*ey_r[0]); 
  q_r[1][1] = rjac_r*(-(1.8708286933869707*ey_r[10])+1.5811388300841898*ey_r[6]-1.224744871391589*ey_r[3]+0.7071067811865475*ey_r[2]); 
  q_r[2][1] = rjac_r*(0.7071067811865475*ey_r[5]-1.224744871391589*ey_r[7]); 
  q_r[3][1] = rjac_r*(0.7071067811865475*ey_r[9]-1.2247448713915887*ey_r[11]); 
  q_r[0][2] = rjac_r*(-(1.8708286933869707*ez_r[8])+1.5811388300841895*ez_r[4]-1.224744871391589*ez_r[1]+0.7071067811865475*ez_r[0]); 
  q_r[1][2] = rjac_r*(-(1.8708286933869707*ez_r[10])+1.5811388300841898*ez_r[6]-1.224744871391589*ez_r[3]+0.7071067811865475*ez_r[2]); 
  q_r[2][2] = rjac_r*(0.7071067811865475*ez_r[5]-1.224744871391589*ez_r[7]); 
  q_r[3][2] = rjac_r*(0.7071067811865475*ez_r[9]-1.2247448713915887*ez_r[11]); 
  q_r[0][3] = rjac_r*(-(1.8708286933869707*bx_r[8])+1.5811388300841895*bx_r[4]-1.224744871391589*bx_r[1]+0.7071067811865475*bx_r[0]); 
  q_r[1][3] = rjac_r*(-(1.8708286933869707*bx_r[10])+1.5811388300841898*bx_r[6]-1.224744871391589*bx_r[3]+0.7071067811865475*bx_r[2]); 
  q_r[2][3] = rjac_r*(0.7071067811865475*bx_r[5]-1.224744871391589*bx_r[7]); 
  q_r[3][3] = rjac_r*(0.7071067811865475*bx_r[9]-1.2247448713915887*bx_r[11]); 
  q_r[0][4] = rjac_r*(-(1.8708286933869707*by_r[8])+1.5811388300841895*by_r[4]-1.224744871391589*by_r[1]+0.7071067811865475*by_r[0]); 
  q_r[1][4] = rjac_r*(-(1.8708286933869707*by_r[10])+1.5811388300841898*by_r[6]-1.224744871391589*by_r[3]+0.7071067811865475*by_r[2]); 
  q_r[2][4] = rjac_r*(0.7071067811865475*by_r[5]-1.224744871391589*by_r[7]); 
  q_r[3][4] = rjac_r*(0.7071067811865475*by_r[9]-1.2247448713915887*by_r[11]); 
  q_r[0][5] = rjac_r*(-(1.8708286933869707*bz_r[8])+1.5811388300841895*bz_r[4]-1.224744871391589*bz_r[1]+0.7071067811865475*bz_r[0]); 
  q_r[1][5] = rjac_r*(-(1.8708286933869707*bz_r[10])+1.5811388300841898*bz_r[6]-1.224744871391589*bz_r[3]+0.7071067811865475*bz_r[2]); 
  q_r[2][5] = rjac_r*(0.7071067811865475*bz_r[5]-1.224744871391589*bz_r[7]); 
  q_r[3][5] = rjac_r*(0.7071067811865475*bz_r[9]-1.2247448713915887*bz_r[11]); 
  q_r[0][6] = rjac_r*(-(1.8708286933869707*phi_r[8])+1.5811388300841895*phi_r[4]-1.224744871391589*phi_r[1]+0.7071067811865475*phi_r[0]); 
  q_r[1][6] = rjac_r*(-(1.8708286933869707*phi_r[10])+1.5811388300841898*phi_r[6]-1.224744871391589*phi_r[3]+0.7071067811865475*phi_r[2]); 
  q_r[2][6] = rjac_r*(0.7071067811865475*phi_r[5]-1.224744871391589*phi_r[7]); 
  q_r[3][6] = rjac_r*(0.7071067811865475*phi_r[9]-1.2247448713915887*phi_r[11]); 
  q_r[0][7] = rjac_r*(-(1.8708286933869707*psi_r[8])+1.5811388300841895*psi_r[4]-1.224744871391589*psi_r[1]+0.7071067811865475*psi_r[0]); 
  q_r[1][7] = rjac_r*(-(1.8708286933869707*psi_r[10])+1.5811388300841898*psi_r[6]-1.224744871391589*psi_r[3]+0.7071067811865475*psi_r[2]); 
  q_r[2][7] = rjac_r*(0.7071067811865475*psi_r[5]-1.224744871391589*psi_r[7]); 
  q_r[3][7] = rjac_r*(0.7071067811865475*psi_r[9]-1.2247448713915887*psi_r[11]); 

  for (int m = 0; m < 4; ++m) { 
    double q_l_local[8], q_r_local[8], delta[8], waves[48], speeds[6]; 
    double amdq_local[8], apdq_local[8], flux_l_local[8], flux_r_local[8]; 
    double fhat_local[8], fhat[8]; 
    rot_to_local(wv_eqn, tau1, tau2, norm, q_l[m], q_l_local); 
    rot_to_local(wv_eqn, tau1, tau2, norm, q_r[m], q_r_local); 
    for (int i = 0; i < 8; ++i) { 
      delta[i] = q_r_local[i] - q_l_local[i]; 
    } 
    wave_roe(wv_eqn, delta, q_l_local, q_r_local, waves, speeds); 
    for (int i = 0; i < 6; ++i) { 
      speeds[i] *= lenr; 
    } 
    qfluct_roe(wv_eqn, q_l_local, q_r_local, waves, speeds, amdq_local, apdq_local); 
    gkyl_maxwell_flux(c, e_fact, b_fact, q_l_local, flux_l_local); 
    gkyl_maxwell_flux(c, e_fact, b_fact, q_r_local, flux_r_local); 
    for (int i = 0; i < 8; ++i) { 
      fhat_local[i] = 0.5*lenr*(flux_l_local[i] + flux_r_local[i]) - 0.5*tau*(apdq_local[i] - amdq_local[i]); 
    } 
    rot_to_global(wv_eqn, tau1, tau2, norm, fhat_local, fhat); 
    for (int k = 0; k < 8; ++k) { 
      flux[k*4 + m] = fhat[k]; 
    } 
  } 
} 

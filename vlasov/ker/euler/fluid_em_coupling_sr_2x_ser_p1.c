#include <gkyl_fluid_em_coupling_sr_kernels.h> 
GKYL_CU_DH void fluid_em_coupling_sr_2x_ser_p1(int num_species, const double qbym[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt,
  const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em, const double *app_current,
  const double *curl_current, const double *sigma, const double *jacob, const double *jacob_em,
  double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double* GKYL_RESTRICT em) 
{ 
  // num_species:       number of species (momentum equations). 
  // qbym:              charge/mass ratio of each species. 
  // has_energy:        whether the state of each species carries an energy (not isothermal Euler). 
  // is_sr, sr_eos:     whether each species is special relativistic, and its equation of state. 
  // epsilon0:          permittivity of free space. 
  // is_field_static:   true if the self-consistent electric field takes no fluid current. 
  // dt:                time step. 
  // app_accel:         applied accelerations [ax, ay, az] per species. 
  // ext_em:            external fields [Ex, Ey, Ez, Bx, By, Bz] at each of the 4 nodes (node n: ext_em[6*n + c]). 
  // app_current:       applied current [Jx, Jy, Jz] at each of the 4 nodes (node n: app_current[3*n + c]). 
  // curl_current:      expansions of the other known currents of the step [Jx, Jy, Jz] (the effective 
  //                    current of the curl of B and the currents of species outside the solve). 
  // sigma:             resistive layer, the damping rate of E at the 4 nodes (NULL: none). 
  // jacob:             Jacobian of the grid at the 4 nodes, carried by the fluid states (NULL: 1). 
  // jacob_em:          Jacobian of the grid at the 4 nodes, carried by em and curl_current (NULL: 1). 
  // fluid:             fluid state per species, [rho, rho ux, rho uy, rho uz, E] or, relativistic, 
  //                    [D, S_x, S_y, S_z, tau]: old time in, new time out. The density is unchanged; 
  //                    the energy, where the state has one, gains the work of the field node by node 
  //                    (fluid_em_coupling_sr_node_solve). 
  // em:                [Ex, Ey, Ez, Bx, By, Bz]: E at the old time in, new time out. 
  double Eq[3][4], Bq[3][4], Jq[3][4]; 
  double rhoq[GKYL_MAX_SPECIES][4], Mq[GKYL_MAX_SPECIES][3][4], aq[GKYL_MAX_SPECIES][3][4]; 
  double enq[GKYL_MAX_SPECIES][4]; 
  for (int c = 0; c < 3; ++c) { 
    fluid_em_coupling_2x_ser_p1_nodal(&em[c*4], Eq[c]); 
    fluid_em_coupling_2x_ser_p1_nodal(&em[(3 + c)*4], Bq[c]); 
    fluid_em_coupling_2x_ser_p1_nodal(&curl_current[c*4], Jq[c]); 
  } 
  for (int s = 0; s < num_species; ++s) { 
    fluid_em_coupling_2x_ser_p1_nodal(fluid[s], rhoq[s]); 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_2x_ser_p1_nodal(&fluid[s][(1 + c)*4], Mq[s][c]); 
      fluid_em_coupling_2x_ser_p1_nodal(&app_accel[s][c*4], aq[s][c]); 
    } 
    if (has_energy[s]) fluid_em_coupling_2x_ser_p1_nodal(&fluid[s][4*4], enq[s]); 
    else for (int n = 0; n < 4; ++n) enq[s][n] = 0.0; 
  } 
  // the solve of each node 
  for (int n = 0; n < 4; ++n) { 
    double g2, phi, phi2; 
    fluid_em_coupling_layer_coeffs((sigma ? sigma[n] : 0.0)*dt, &g2, &phi, &phi2); 
    // the states of the grid carry the Jacobian at the node; the solve takes the physical values 
    const double jac = jacob ? jacob[n] : 1.0, rjac = 1.0/jac; 
    const double jac_em = jacob_em ? jacob_em[n] : 1.0, rjac_em = 1.0/jac_em; 
    double rho_n[GKYL_MAX_SPECIES], en_n[GKYL_MAX_SPECIES], den_n[GKYL_MAX_SPECIES]; 
    double M_n[3*GKYL_MAX_SPECIES], a_n[3*GKYL_MAX_SPECIES]; 
    double E_n[3] = {rjac_em*Eq[0][n], rjac_em*Eq[1][n], rjac_em*Eq[2][n]}; 
    // the functions given at the nodes enter as they are (no projection) 
    const double *ext_n = &ext_em[6*n], *app_n = &app_current[3*n]; 
    const double extE_n[3] = {ext_n[0], ext_n[1], ext_n[2]}; 
    const double B_n[3] = {rjac_em*Bq[0][n] + ext_n[3], rjac_em*Bq[1][n] + ext_n[4], rjac_em*Bq[2][n] + ext_n[5]}; 
    const double J_n[3] = {rjac_em*Jq[0][n] + app_n[0], rjac_em*Jq[1][n] + app_n[1], rjac_em*Jq[2][n] + app_n[2]}; 
    for (int s = 0; s < num_species; ++s) { 
      rho_n[s] = rjac*rhoq[s][n]; 
      en_n[s] = rjac*enq[s][n]; 
      for (int c = 0; c < 3; ++c) { 
        M_n[3*s + c] = rjac*Mq[s][c][n]; 
        a_n[3*s + c] = aq[s][c][n]; 
      } 
    } 
    fluid_em_coupling_sr_node_solve(num_species, qbym, is_sr, sr_eos, epsilon0, is_field_static, dt, 
      g2, phi, phi2, rho_n, en_n, a_n, extE_n, B_n, J_n, M_n, E_n, den_n); 
    for (int c = 0; c < 3; ++c) Eq[c][n] = jac_em*E_n[c]; 
    for (int s = 0; s < num_species; ++s) { 
      enq[s][n] += jac*den_n[s]; 
      for (int c = 0; c < 3; ++c) Mq[s][c][n] = jac*M_n[3*s + c]; 
    } 
  } 
  for (int c = 0; c < 3; ++c) fluid_em_coupling_2x_ser_p1_modal(Eq[c], &em[c*4]); 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 0; c < 3; ++c) fluid_em_coupling_2x_ser_p1_modal(Mq[s][c], &fluid[s][(1 + c)*4]); 
    // the nodes hold admissible states: the vertex positivity limiter acts on every state that 
    // enters the solve 
    if (has_energy[s]) fluid_em_coupling_2x_ser_p1_modal(enq[s], &fluid[s][4*4]); 
  } 
} 

#include <gkyl_fluid_em_coupling_kernels.h> 
GKYL_CU_DH void fluid_em_coupling_2x_ser_p1(int num_species, const double qbym[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt,
  const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em, const double *app_current,
  const double *curl_current, const double *sigma, const double *jacob, const double *jacob_em,
  double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double* GKYL_RESTRICT em) 
{ 
  // num_species:       number of species (momentum equations). 
  // qbym:              charge/mass ratio of each species. 
  // has_energy:        whether the state of each species carries an energy (Euler; not isothermal Euler). 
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
  // fluid:             fluid state [rho, rho ux, rho uy, rho uz, E] per species: old time in, new time out 
  //                    (M^{n+1} = 2 Mbar - M^n; E, where the state has one, gains the change of the bulk 
  //                    kinetic energy |M|^2/(2 rho) node by node, the work of the field on the fluid; rho 
  //                    is unchanged). 
  // em:                [Ex, Ey, Ez, Bx, By, Bz]: E at the old time in, new time out 
  //                    (E^{n+1} = (phi/phi2) Ebar - (phi^2/phi2 - g2) E^n, 2 Ebar - E^n without a layer). 
  double Eq[3][4], Bq[3][4], Jq[3][4]; 
  double rhoq[GKYL_MAX_SPECIES][4], Mq[GKYL_MAX_SPECIES][3][4], aq[GKYL_MAX_SPECIES][3][4]; 
  double dke[GKYL_MAX_SPECIES][4]; 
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
  } 
  // the solve of each node 
  for (int n = 0; n < 4; ++n) { 
    double g2, phi, phi2; 
    fluid_em_coupling_layer_coeffs((sigma ? sigma[n] : 0.0)*dt, &g2, &phi, &phi2); 
    // the states of the grid carry the Jacobian at the node; the solve takes the physical values 
    const double jac = jacob ? jacob[n] : 1.0, rjac = 1.0/jac; 
    const double jac_em = jacob_em ? jacob_em[n] : 1.0, rjac_em = 1.0/jac_em; 
    double rho_n[GKYL_MAX_SPECIES], M_n[3*GKYL_MAX_SPECIES], a_n[3*GKYL_MAX_SPECIES]; 
    double E_n[3] = {rjac_em*Eq[0][n], rjac_em*Eq[1][n], rjac_em*Eq[2][n]}; 
    // the functions given at the nodes enter as they are (no projection) 
    const double *ext_n = &ext_em[6*n], *app_n = &app_current[3*n]; 
    const double extE_n[3] = {ext_n[0], ext_n[1], ext_n[2]}; 
    const double B_n[3] = {rjac_em*Bq[0][n] + ext_n[3], rjac_em*Bq[1][n] + ext_n[4], rjac_em*Bq[2][n] + ext_n[5]}; 
    const double J_n[3] = {rjac_em*Jq[0][n] + app_n[0], rjac_em*Jq[1][n] + app_n[1], rjac_em*Jq[2][n] + app_n[2]}; 
    for (int s = 0; s < num_species; ++s) { 
      rho_n[s] = rjac*rhoq[s][n]; 
      for (int c = 0; c < 3; ++c) { 
        M_n[3*s + c] = rjac*Mq[s][c][n]; 
        a_n[3*s + c] = aq[s][c][n]; 
      } 
    } 
    fluid_em_coupling_node_solve(num_species, qbym, epsilon0, is_field_static, dt, g2, phi, phi2, 
      rho_n, a_n, extE_n, B_n, J_n, M_n, E_n); 
    for (int c = 0; c < 3; ++c) Eq[c][n] = jac_em*E_n[c]; 
    // the change of |M|^2 of the states with the Jacobian: over rho with the Jacobian it is the 
    // physical change times the Jacobian 
    for (int s = 0; s < num_species; ++s) { 
      dke[s][n] = 0.0; 
      for (int c = 0; c < 3; ++c) { 
        const double Mnew = jac*M_n[3*s + c]; 
        dke[s][n] += Mnew*Mnew - Mq[s][c][n]*Mq[s][c][n]; 
        Mq[s][c][n] = Mnew; 
      } 
    } 
  } 
  for (int c = 0; c < 3; ++c) fluid_em_coupling_2x_ser_p1_modal(Eq[c], &em[c*4]); 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 0; c < 3; ++c) fluid_em_coupling_2x_ser_p1_modal(Mq[s][c], &fluid[s][(1 + c)*4]); 
    // the work of the field on the fluid is the change of its bulk kinetic energy (rho > 0 at 
    // the nodes: the vertex positivity limiter acts on every state that enters the solve) 
    if (has_energy[s]) { 
      double q[4], qnew[4]; 
      fluid_em_coupling_2x_ser_p1_nodal(&fluid[s][4*4], q); 
      for (int n = 0; n < 4; ++n) qnew[n] = q[n] + 0.5*dke[s][n]/rhoq[s][n]; 
      fluid_em_coupling_2x_ser_p1_modal(qnew, &fluid[s][4*4]); 
    } 
  } 
} 

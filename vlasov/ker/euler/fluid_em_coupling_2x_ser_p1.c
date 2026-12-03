#include <gkyl_fluid_em_coupling_kernels.h> 
GKYL_CU_DH void fluid_em_coupling_2x_ser_p1(int num_species, const double qbym[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt,
  const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em, const double *app_current,
  const double *sigma, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double* GKYL_RESTRICT em) 
{ 
  // num_species:       number of species (momentum equations). 
  // qbym:              charge/mass ratio of each species. 
  // has_energy:        whether the state of each species carries an energy (Euler; not isothermal Euler). 
  // epsilon0:          permittivity of free space. 
  // is_field_static:   true if the self-consistent electric field takes no fluid current. 
  // dt:                time step. 
  // app_accel:         applied accelerations [ax, ay, az] per species. 
  // ext_em:            external fields [Ex, Ey, Ez, Bx, By, Bz]. 
  // app_current:       applied current [Jx, Jy, Jz]. 
  // sigma:             resistive layer, the damping rate of E at the 4 nodes (NULL: none). 
  // fluid:             fluid state [rho, rho ux, rho uy, rho uz, E] per species: old time in, new time out 
  //                    (M^{n+1} = 2 Mbar - M^n; E, where the state has one, gains the change of the bulk 
  //                    kinetic energy |M|^2/(2 rho) node by node, the work of the field on the fluid; rho 
  //                    is unchanged). 
  // em:                [Ex, Ey, Ez, Bx, By, Bz]: E at the old time in, new time out 
  //                    (E^{n+1} = (phi/phi2) Ebar - (phi^2/phi2 - g2) E^n, 2 Ebar - E^n without a layer). 
  double Eq[3][4], Bq[3][4], extEq[3][4], Jq[3][4], tmp[4]; 
  double rhoq[GKYL_MAX_SPECIES][4], Mq[GKYL_MAX_SPECIES][3][4], aq[GKYL_MAX_SPECIES][3][4]; 
  double dke[GKYL_MAX_SPECIES][4]; 
  for (int c = 0; c < 3; ++c) { 
    fluid_em_coupling_2x_ser_p1_nodal(&em[c*4], Eq[c]); 
    fluid_em_coupling_2x_ser_p1_nodal(&em[(3 + c)*4], Bq[c]); 
    fluid_em_coupling_2x_ser_p1_nodal(&ext_em[(3 + c)*4], tmp); 
    for (int n = 0; n < 4; ++n) Bq[c][n] += tmp[n]; 
    fluid_em_coupling_2x_ser_p1_nodal(&ext_em[c*4], extEq[c]); 
    fluid_em_coupling_2x_ser_p1_nodal(&app_current[c*4], Jq[c]); 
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
    double rho_n[GKYL_MAX_SPECIES], M_n[3*GKYL_MAX_SPECIES], a_n[3*GKYL_MAX_SPECIES]; 
    double E_n[3] = {Eq[0][n], Eq[1][n], Eq[2][n]}; 
    const double extE_n[3] = {extEq[0][n], extEq[1][n], extEq[2][n]}; 
    const double B_n[3] = {Bq[0][n], Bq[1][n], Bq[2][n]}; 
    const double J_n[3] = {Jq[0][n], Jq[1][n], Jq[2][n]}; 
    for (int s = 0; s < num_species; ++s) { 
      rho_n[s] = rhoq[s][n]; 
      for (int c = 0; c < 3; ++c) { 
        M_n[3*s + c] = Mq[s][c][n]; 
        a_n[3*s + c] = aq[s][c][n]; 
      } 
    } 
    fluid_em_coupling_node_solve(num_species, qbym, epsilon0, is_field_static, dt, g2, phi, phi2, 
      rho_n, a_n, extE_n, B_n, J_n, M_n, E_n); 
    for (int c = 0; c < 3; ++c) Eq[c][n] = E_n[c]; 
    for (int s = 0; s < num_species; ++s) { 
      dke[s][n] = 0.0; 
      for (int c = 0; c < 3; ++c) { 
        dke[s][n] += M_n[3*s + c]*M_n[3*s + c] - Mq[s][c][n]*Mq[s][c][n]; 
        Mq[s][c][n] = M_n[3*s + c]; 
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

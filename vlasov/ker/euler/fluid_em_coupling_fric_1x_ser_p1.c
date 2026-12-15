#include <gkyl_fluid_em_coupling_kernels.h> 
GKYL_CU_DH void fluid_em_coupling_fric_1x_ser_p1(int num_species, const double qbym[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt,
  const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em, const double *app_current,
  const double *curl_current, const double *sigma, const double *jacob, const double *jacob_em,
  const double *fric[GKYL_MAX_SPECIES], double* GKYL_RESTRICT fric_avg[GKYL_MAX_SPECIES],
  double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double* GKYL_RESTRICT em) 
{ 
  // num_species:       number of species (momentum equations). 
  // qbym:              charge/mass ratio of each species. 
  // has_energy:        whether the state of each species carries an energy (Euler; not isothermal Euler). 
  // epsilon0:          permittivity of free space. 
  // is_field_static:   true if the self-consistent electric field takes no fluid current. 
  // dt:                time step. 
  // app_accel:         applied accelerations [ax, ay, az] per species. 
  // ext_em:            external fields [Ex, Ey, Ez, Bx, By, Bz] at each of the 2 nodes (node n: ext_em[6*n + c]). 
  // app_current:       applied current [Jx, Jy, Jz] at each of the 2 nodes (node n: app_current[3*n + c]). 
  // curl_current:      expansions of the other known currents of the step [Jx, Jy, Jz] (the effective 
  //                    current of the curl of B and the currents of species outside the solve). 
  // sigma:             resistive layer, the damping rate of E at the 2 nodes (NULL: none). 
  // jacob:             Jacobian of the grid at the 2 nodes, carried by the fluid states (NULL: 1). 
  // jacob_em:          Jacobian of the grid at the 2 nodes, carried by em and curl_current (NULL: 1). 
  // fric:              collisions of each species with static species at the 2 nodes (node n: 
  //                    fric[s][11*n + c]), [nu, V (3), lam, C, W_0, u_c (3), sum_n W_n |u_n - u_c|^2]; zeros 
  //                    for a species without static partners (see fluid_em_coupling_fric_node_solve). 
  // fric_avg:          output, the time averages of each species over the step at the 2 nodes (node n: 
  //                    fric_avg[s][5*n + c]), [ubar (3), psi |u^n - ubar|^2, ebar]. 
  // fluid:             fluid state [rho, rho ux, rho uy, rho uz, E] per species: old time in, new time out 
  //                    (M^{n+1} = (phi_s/phi2_s) Mbar - (phi_s^2/phi2_s - g_s) M^n; E, where the state has 
  //                    one, gains the change of the bulk kinetic energy |M|^2/(2 rho) and that of the 
  //                    internal energy by the collisions, node by node; rho is unchanged). 
  // em:                [Ex, Ey, Ez, Bx, By, Bz]: E at the old time in, new time out 
  //                    (E^{n+1} = (phi/phi2) Ebar - (phi^2/phi2 - g2) E^n, 2 Ebar - E^n without a layer). 
  double Eq[3][2], Bq[3][2], Jq[3][2]; 
  double rhoq[GKYL_MAX_SPECIES][2], Mq[GKYL_MAX_SPECIES][3][2], aq[GKYL_MAX_SPECIES][3][2]; 
  double enq[GKYL_MAX_SPECIES][2]; 
  for (int c = 0; c < 3; ++c) { 
    fluid_em_coupling_1x_ser_p1_nodal(&em[c*2], Eq[c]); 
    fluid_em_coupling_1x_ser_p1_nodal(&em[(3 + c)*2], Bq[c]); 
    fluid_em_coupling_1x_ser_p1_nodal(&curl_current[c*2], Jq[c]); 
  } 
  for (int s = 0; s < num_species; ++s) { 
    fluid_em_coupling_1x_ser_p1_nodal(fluid[s], rhoq[s]); 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_1x_ser_p1_nodal(&fluid[s][(1 + c)*2], Mq[s][c]); 
      fluid_em_coupling_1x_ser_p1_nodal(&app_accel[s][c*2], aq[s][c]); 
    } 
    if (has_energy[s]) fluid_em_coupling_1x_ser_p1_nodal(&fluid[s][4*2], enq[s]); 
    else for (int n = 0; n < 2; ++n) enq[s][n] = 0.0; 
  } 
  // the solve of each node 
  for (int n = 0; n < 2; ++n) { 
    double g2, phi, phi2; 
    fluid_em_coupling_layer_coeffs((sigma ? sigma[n] : 0.0)*dt, &g2, &phi, &phi2); 
    // the states of the grid carry the Jacobian at the node; the solve takes the physical values 
    const double jac = jacob ? jacob[n] : 1.0, rjac = 1.0/jac; 
    const double jac_em = jacob_em ? jacob_em[n] : 1.0, rjac_em = 1.0/jac_em; 
    double rho_n[GKYL_MAX_SPECIES], R0_n[3*GKYL_MAX_SPECIES], Mbar_n[3*GKYL_MAX_SPECIES]; 
    double gf[GKYL_MAX_SPECIES], pf[GKYL_MAX_SPECIES], p2f[GKYL_MAX_SPECIES]; 
    double E_n[3] = {rjac_em*Eq[0][n], rjac_em*Eq[1][n], rjac_em*Eq[2][n]}; 
    // the functions given at the nodes enter as they are (no projection) 
    const double *ext_n = &ext_em[6*n], *app_n = &app_current[3*n]; 
    const double extE_n[3] = {ext_n[0], ext_n[1], ext_n[2]}; 
    const double B_n[3] = {rjac_em*Bq[0][n] + ext_n[3], rjac_em*Bq[1][n] + ext_n[4], rjac_em*Bq[2][n] + ext_n[5]}; 
    const double J_n[3] = {rjac_em*Jq[0][n] + app_n[0], rjac_em*Jq[1][n] + app_n[1], rjac_em*Jq[2][n] + app_n[2]}; 
    for (int s = 0; s < num_species; ++s) { 
      const double *fr = &fric[s][FLUID_EM_COUPLING_NUM_FRIC*n]; 
      fluid_em_coupling_layer_coeffs(fr[0]*dt, &gf[s], &pf[s], &p2f[s]); 
      rho_n[s] = rjac*rhoq[s][n]; 
      const double kh = dt*p2f[s]; 
      for (int c = 0; c < 3; ++c) 
        R0_n[3*s + c] = pf[s]*(rjac*Mq[s][c][n]) + kh*(rho_n[s]*aq[s][c][n] + fr[1 + c]); 
    } 
    fluid_em_coupling_fric_node_solve(num_species, qbym, epsilon0, is_field_static, dt, g2, phi, phi2, 
      p2f, rho_n, R0_n, extE_n, B_n, J_n, Mbar_n, E_n); 
    for (int c = 0; c < 3; ++c) Eq[c][n] = jac_em*E_n[c]; 
    for (int s = 0; s < num_species; ++s) { 
      const double *fr = &fric[s][FLUID_EM_COUPLING_NUM_FRIC*n]; 
      double *avg = &fric_avg[s][FLUID_EM_COUPLING_NUM_FRIC_AVG*n]; 
      const double cbar = pf[s]/p2f[s], cold = pf[s]*pf[s]/p2f[s] - gf[s], rinv = 1.0/rho_n[s]; 
      // change of |M|^2 (as a product: no difference of squares), |M^n|^2, |u^n - ubar|^2 and 
      // |ubar - u_c|^2 
      double dm2 = 0.0, m2 = 0.0, dev2 = 0.0, rel2 = 0.0; 
      for (int c = 0; c < 3; ++c) { 
        const double Mold = rjac*Mq[s][c][n], Mbar = Mbar_n[3*s + c]; 
        const double Mnew = cbar*Mbar - cold*Mold; 
        const double ubar = Mbar*rinv, dev = (Mold - Mbar)*rinv, rel = ubar - fr[7 + c]; 
        dm2 += (Mnew - Mold)*(Mnew + Mold); 
        m2 += Mold*Mold; 
        dev2 += dev*dev; 
        rel2 += rel*rel; 
        avg[c] = ubar; 
        Mq[s][c][n] = jac*Mnew; 
      } 
      // internal energy: relaxation to the static species and the share of the frictional heating 
      // (rho > 0 at the nodes: the vertex positivity limiter acts on every state that enters the solve) 
      const double var = fluid_em_coupling_fric_psi(fr[0]*dt, gf[s], pf[s], p2f[s])*dev2; 
      double gl, pl, p2l; 
      fluid_em_coupling_layer_coeffs(fr[4]*dt, &gl, &pl, &p2l); 
      const double e_old = rjac*enq[s][n] - 0.5*m2*rinv; 
      const double src = dt*(fr[5] + fr[6]*(rel2 + var) + fr[10]); 
      avg[3] = var; 
      avg[4] = pl*e_old + p2l*src; 
      enq[s][n] += jac*(0.5*dm2*rinv + pl*(src - fr[4]*dt*e_old)); 
    } 
  } 
  for (int c = 0; c < 3; ++c) fluid_em_coupling_1x_ser_p1_modal(Eq[c], &em[c*2]); 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 0; c < 3; ++c) fluid_em_coupling_1x_ser_p1_modal(Mq[s][c], &fluid[s][(1 + c)*2]); 
    if (has_energy[s]) fluid_em_coupling_1x_ser_p1_modal(enq[s], &fluid[s][4*2]); 
  } 
} 

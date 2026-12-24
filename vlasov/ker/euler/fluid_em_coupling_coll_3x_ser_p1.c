#include <gkyl_fluid_em_coupling_coll_kernels.h> 
GKYL_CU_DH void fluid_em_coupling_coll_3x_ser_p1(int num_species, const double mass[GKYL_MAX_SPECIES],
  const double *cv, const double qbym[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt, double dt_share,
  const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em, const double *app_current,
  const double *curl_current, const double *sigma, const double *jacob, const double *jacob_em,
  int num_pairs, const int (*pair)[2], const double *const *coef, const double *const *fric,
  const double *const *force, double *const *avg, double *const *share,
  double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double* GKYL_RESTRICT em) 
{ 
  // num_species:       number of species (momentum equations). 
  // mass:              mass of each species. 
  // cv:                heat capacity per particle c of each species, e = c n T (NULL: 3/2). 
  // qbym:              charge/mass ratio of each species. 
  // epsilon0:          permittivity of free space. 
  // is_field_static:   true if the self-consistent electric field takes no fluid current. 
  // dt:                time step. 
  // dt_share:          step of the weights of the share of the force of the transport step. 
  // app_accel:         applied accelerations [ax, ay, az] per species. 
  // ext_em:            external fields [Ex, Ey, Ez, Bx, By, Bz] at each of the 8 nodes (node n: ext_em[6*n + c]). 
  // app_current:       applied current [Jx, Jy, Jz] at each of the 8 nodes (node n: app_current[3*n + c]). 
  // curl_current:      expansions of the other known currents of the step [Jx, Jy, Jz] (the effective 
  //                    current of the curl of B and the currents of species outside the solve). 
  // sigma:             resistive layer, the damping rate of E at the 8 nodes (NULL: none). 
  // jacob:             Jacobian of the grid at the 8 nodes, carried by the fluid states (NULL: 1). 
  // jacob_em:          Jacobian of the grid at the 8 nodes, carried by em and curl_current (NULL: 1). 
  // num_pairs, pair:   number of pairs of colliding species, and the two species of each. 
  // coef:              exchange coefficient K of each pair at the 8 nodes (node n: coef[p][n]). 
  // fric:              collisions of each species with static species at the 8 nodes (node n: 
  //                    fric[s][FLUID_EM_COUPLING_COLL_NUM_STATIC*n + c]; NULL, or NULL for a species: none). 
  // force:             force of the transport step on each species, expansions [Fx, Fy, Fz] times the 
  //                    Jacobian of the grid. 
  // avg:               output, the time averages [u_th (3), var, e_th] of each species at the 8 nodes 
  //                    (node n: avg[s][FLUID_EM_COUPLING_COLL_NUM_AVG*n + c]; NULL: not written). 
  // share:             output, the shared force and its work over the step, expansions [Px, Py, Pz, W] 
  //                    times the Jacobian of the grid; the transport step takes them back. 
  // fluid:             Euler state [rho, rho ux, rho uy, rho uz, E] per species: old time in, new time out 
  //                    (rho is unchanged; E gains the change of |M|^2/(2 rho) and of the internal energy). 
  // em:                [Ex, Ey, Ez, Bx, By, Bz]: E at the old time in, new time out. 
  double emq[6][8], Jq[3][8]; 
  double flq[GKYL_MAX_SPECIES][5][8], aq[GKYL_MAX_SPECIES][3][8], Fq[GKYL_MAX_SPECIES][3][8]; 
  double shq[GKYL_MAX_SPECIES][4][8]; 
  for (int c = 0; c < 6; ++c) { 
    fluid_em_coupling_3x_ser_p1_nodal(&em[c * 8], emq[c]); 
  } 
  for (int c = 0; c < 3; ++c) { 
    fluid_em_coupling_3x_ser_p1_nodal(&curl_current[c * 8], Jq[c]); 
  } 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 0; c < 5; ++c) { 
      fluid_em_coupling_3x_ser_p1_nodal(&fluid[s][c * 8], flq[s][c]); 
    } 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_3x_ser_p1_nodal(&app_accel[s][c * 8], aq[s][c]); 
      fluid_em_coupling_3x_ser_p1_nodal(&force[s][c * 8], Fq[s][c]); 
    } 
  } 
 
  for (int n = 0; n < 8; ++n) { 
    double g2, phi, phi2; 
    fluid_em_coupling_layer_coeffs((sigma ? sigma[n] : 0.0) * dt, &g2, &phi, &phi2); 
    // the states of the grid carry the Jacobian at the node; the solve takes the physical values 
    const double jac = jacob ? jacob[n] : 1.0, rjac = 1.0 / jac; 
    const double jac_em = jacob_em ? jacob_em[n] : 1.0, rjac_em = 1.0 / jac_em; 
    double E_n[3], extE_n[3], B_n[3], J_n[3]; 
    for (int c = 0; c < 3; ++c) { 
      E_n[c] = rjac_em * emq[c][n]; 
      extE_n[c] = ext_em[6 * n + c]; 
      B_n[c] = rjac_em * emq[3 + c][n] + ext_em[6 * n + 3 + c]; 
      J_n[c] = rjac_em * Jq[c][n] + app_current[3 * n + c]; 
    } 
    double K_n[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES]; 
    for (int s = 0; s < num_species; ++s) { 
      for (int r = 0; r < num_species; ++r) { 
        K_n[s][r] = 0.0; 
      } 
    } 
    for (int p = 0; p < num_pairs; ++p) { 
      K_n[pair[p][0]][pair[p][1]] = coef[p][n]; 
      K_n[pair[p][1]][pair[p][0]] = coef[p][n]; 
    } 
    double rho_n[GKYL_MAX_SPECIES], eint_n[GKYL_MAX_SPECIES], eint_old[GKYL_MAX_SPECIES]; 
    double M_n[3 * GKYL_MAX_SPECIES], a_n[3 * GKYL_MAX_SPECIES], F_n[3 * GKYL_MAX_SPECIES]; 
    double avg_n[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_AVG]; 
    double share_n[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SHARE]; 
    const double *fric_n[GKYL_MAX_SPECIES]; 
    for (int s = 0; s < num_species; ++s) { 
      double m2 = 0.0; 
      for (int c = 0; c < 3; ++c) { 
        M_n[3 * s + c] = rjac * flq[s][1 + c][n]; 
        a_n[3 * s + c] = aq[s][c][n]; 
        F_n[3 * s + c] = rjac * Fq[s][c][n]; 
        m2 += M_n[3 * s + c] * M_n[3 * s + c]; 
      } 
      // rho > 0 and eint > 0 at the nodes: the vertex positivity limiter acts on every state that 
      // enters the solve 
      rho_n[s] = rjac * flq[s][0][n]; 
      eint_n[s] = rjac * flq[s][4][n] - 0.5 * m2 / rho_n[s]; 
      eint_old[s] = eint_n[s]; 
      fric_n[s] = fric && fric[s] ? &fric[s][FLUID_EM_COUPLING_COLL_NUM_STATIC * n] : 0; 
    } 
 
    fluid_em_coupling_coll_node_solve( 
      num_species, mass, cv, qbym, epsilon0, is_field_static, dt, dt_share, g2, phi, phi2, rho_n, a_n, 
      fric_n, 
      (const double (*)[GKYL_MAX_SPECIES])K_n, F_n, extE_n, B_n, J_n, M_n, eint_n, E_n, avg_n, 
      share_n 
    ); 
 
    for (int c = 0; c < 3; ++c) { 
      emq[c][n] = jac_em * E_n[c]; 
    } 
    for (int s = 0; s < num_species; ++s) { 
      // change of |M|^2 as a product: no difference of squares 
      double dm2 = 0.0; 
      for (int c = 0; c < 3; ++c) { 
        const double Mold = rjac * flq[s][1 + c][n]; 
        dm2 += (M_n[3 * s + c] - Mold) * (M_n[3 * s + c] + Mold); 
        flq[s][1 + c][n] = jac * M_n[3 * s + c]; 
      } 
      flq[s][4][n] += jac * (0.5 * dm2 / rho_n[s] + (eint_n[s] - eint_old[s])); 
      for (int c = 0; c < 4; ++c) { 
        shq[s][c][n] = jac * share_n[s][c]; 
      } 
      for (int c = 0; avg && avg[s] && c < FLUID_EM_COUPLING_COLL_NUM_AVG; ++c) { 
        avg[s][FLUID_EM_COUPLING_COLL_NUM_AVG * n + c] = avg_n[s][c]; 
      } 
    } 
  } 
 
  for (int c = 0; c < 3; ++c) { 
    fluid_em_coupling_3x_ser_p1_modal(emq[c], &em[c * 8]); 
  } 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 0; c < 4; ++c) { 
      fluid_em_coupling_3x_ser_p1_modal(flq[s][1 + c], &fluid[s][(1 + c) * 8]); 
      fluid_em_coupling_3x_ser_p1_modal(shq[s][c], &share[s][c * 8]); 
    } 
  } 
} 

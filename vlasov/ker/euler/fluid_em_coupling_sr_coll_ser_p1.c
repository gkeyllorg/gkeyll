#include <gkyl_fluid_em_coupling_sr_coll_kernels.h> 
#include <gkyl_fluid_em_coupling_sr_coll_node.h> 

GKYL_CU_DH int fluid_em_coupling_sr_coll_1x_ser_p1(int num_species, const double mass[GKYL_MAX_SPECIES],
  const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt,
  double dt_share, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em, const double *app_current,
  const double *curl_current, const double *sigma, const double *jacob, const double *jacob_em,
  int num_pairs, const int (*pair)[2], const double *const *coef, const double *const *force,
  double *const *share, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double* GKYL_RESTRICT em) 
{ 
  // num_species:       number of species (momentum equations; at most 
  //                    FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES). 
  // mass:              mass of each species. 
  // qbym:              charge/mass ratio of each species. 
  // has_energy:        whether the state of each species carries an energy (not isothermal Euler). 
  // is_sr, sr_eos:     whether each species is special relativistic, and its equation of state. The pairs 
  //                    are of relativistic species; a Newtonian species is in the solve without them. 
  // epsilon0:          permittivity of free space. 
  // is_field_static:   true if the self-consistent electric field takes no fluid current. 
  // dt:                time step. 
  // dt_share:          step of the weights of the share of the force of the transport step. 
  // app_accel:         applied accelerations [ax, ay, az] per species. 
  // ext_em:            external fields [Ex, Ey, Ez, Bx, By, Bz] at each of the 2 nodes (node n: ext_em[6*n + c]). 
  // app_current:       applied current [Jx, Jy, Jz] at each of the 2 nodes (node n: app_current[3*n + c]). 
  // curl_current:      expansions of the other known currents of the step [Jx, Jy, Jz] (the effective 
  //                    current of the curl of B and the currents of species outside the solve). 
  // sigma:             resistive layer, the damping rate of E at the 2 nodes (NULL: none). 
  // jacob:             Jacobian of the grid at the 2 nodes, carried by the fluid states (NULL: 1). 
  // jacob_em:          Jacobian of the grid at the 2 nodes, carried by em and curl_current (NULL: 1). 
  // num_pairs, pair:   number of pairs of colliding species, and the two species of each. 
  // coef:              coefficient kappa of the Coulomb collisions of each pair at the 2 nodes (node n: 
  //                    coef[p][n]). 
  // force:             force of the transport step on each species, expansions [Fx, Fy, Fz] times the 
  //                    Jacobian of the grid. 
  // share:             output, the shared force and its work per unit time, expansions [Px, Py, Pz, 
  //                    W] times the Jacobian of the grid; the transport step takes them back. 
  // fluid:             fluid state per species, [rho, rho ux, rho uy, rho uz, E] or, relativistic, 
  //                    [D, S_x, S_y, S_z, tau]: old time in, new time out (the density is unchanged). 
  // em:                [Ex, Ey, Ez, Bx, By, Bz]: E at the old time in, new time out. 
  double emq[6][2], Jq[3][2]; 
  double flq[GKYL_MAX_SPECIES][5][2], aq[GKYL_MAX_SPECIES][3][2], Fq[GKYL_MAX_SPECIES][3][2]; 
  for (int c = 0; c < 6; ++c) { 
    fluid_em_coupling_1x_ser_p1_nodal(&em[c * 2], emq[c]); 
  } 
  for (int c = 0; c < 3; ++c) { 
    fluid_em_coupling_1x_ser_p1_nodal(&curl_current[c * 2], Jq[c]); 
  } 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 0; c < 5; ++c) { 
      if (c < 4 || has_energy[s]) { 
        fluid_em_coupling_1x_ser_p1_nodal(&fluid[s][c * 2], flq[s][c]); 
      } else { 
        for (int n = 0; n < 2; ++n) { 
          flq[s][c][n] = 0.0; 
        } 
      } 
    } 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_1x_ser_p1_nodal(&app_accel[s][c * 2], aq[s][c]); 
      fluid_em_coupling_1x_ser_p1_nodal(&force[s][c * 2], Fq[s][c]); 
    } 
  } 
  double shq[GKYL_MAX_SPECIES][4][2]; 
  int num_failed = 0; 
 
  for (int n = 0; n < 2; ++n) { 
    const double jac = jacob ? jacob[n] : 1.0, rjac = 1.0 / jac; 
    const double jac_em = jacob_em ? jacob_em[n] : 1.0, rjac_em = 1.0 / jac_em; 
    double E_n[3], extE_n[3], B_n[3], J_n[3]; 
    for (int c = 0; c < 3; ++c) { 
      E_n[c] = rjac_em * emq[c][n]; 
      extE_n[c] = ext_em[6 * n + c]; 
      B_n[c] = rjac_em * emq[3 + c][n] + ext_em[6 * n + 3 + c]; 
      J_n[c] = rjac_em * Jq[c][n] + app_current[3 * n + c]; 
    } 
    double rho_n[GKYL_MAX_SPECIES], en_n[GKYL_MAX_SPECIES], den_n[GKYL_MAX_SPECIES]; 
    double M_n[3 * GKYL_MAX_SPECIES], a_n[3 * GKYL_MAX_SPECIES], F_n[3 * GKYL_MAX_SPECIES]; 
    double coef_n[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES]; 
    for (int s = 0; s < num_species; ++s) { 
      // admissible states at the nodes: the vertex positivity limiter acts on every state that 
      // enters the solve 
      rho_n[s] = rjac * flq[s][0][n]; 
      en_n[s] = rjac * flq[s][4][n]; 
      for (int c = 0; c < 3; ++c) { 
        M_n[3 * s + c] = rjac * flq[s][1 + c][n]; 
        a_n[3 * s + c] = aq[s][c][n]; 
        F_n[3 * s + c] = rjac * Fq[s][c][n]; 
      } 
    } 
    for (int p = 0; p < num_pairs; ++p) { 
      coef_n[p] = coef[p][n]; 
    } 
    const double sigma_dt = (sigma ? sigma[n] : 0.0) * dt; 
    double share_n[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SHARE]; 
 
    num_failed += fluid_em_coupling_sr_coll_node_solve( 
      num_species, mass, qbym, is_sr, sr_eos, epsilon0, is_field_static, dt, dt_share, sigma_dt, 
      rho_n, en_n, a_n, num_pairs, pair, coef_n, F_n, extE_n, B_n, J_n, M_n, E_n, den_n, share_n 
    ) < 0; 
 
    for (int c = 0; c < 3; ++c) { 
      emq[c][n] = jac_em * E_n[c]; 
    } 
    for (int s = 0; s < num_species; ++s) { 
      for (int c = 0; c < 3; ++c) { 
        flq[s][1 + c][n] = jac * M_n[3 * s + c]; 
      } 
      flq[s][4][n] += jac * den_n[s]; 
      for (int c = 0; c < 4; ++c) { 
        shq[s][c][n] = jac * share_n[s][c]; 
      } 
    } 
  } 
 
  for (int c = 0; c < 3; ++c) { 
    fluid_em_coupling_1x_ser_p1_modal(emq[c], &em[c * 2]); 
  } 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 1; c < (has_energy[s] ? 5 : 4); ++c) { 
      fluid_em_coupling_1x_ser_p1_modal(flq[s][c], &fluid[s][c * 2]); 
    } 
    for (int c = 0; c < 4; ++c) { 
      fluid_em_coupling_1x_ser_p1_modal(shq[s][c], &share[s][c * 2]); 
    } 
  } 
  return num_failed; 
} 
 
GKYL_CU_DH int fluid_em_coupling_sr_coll_step_1x_ser_p1(int num_species, const double mass[GKYL_MAX_SPECIES],
  const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt_old,
  double dt_new, bool is_sync, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em,
  const double *app_current, const double *curl_current, const double *sigma, const double *jacob,
  const double *jacob_em, int num_pairs, const int (*pair)[2], const double *const *coef,
  const double *const *force, const double *const *share_old, double *const *proj, double *rep,
  double *wshare, double *em_mean, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES],
  double* GKYL_RESTRICT em) 
{ 
  // num_species:       number of species (momentum equations; at most 
  //                    FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES). 
  // mass:              mass of each species. 
  // qbym:              charge/mass ratio of each species. 
  // has_energy:        whether the state of each species carries an energy (not isothermal Euler). 
  // is_sr, sr_eos:     whether each species is special relativistic, and its equation of state. The pairs 
  //                    are of relativistic species; a Newtonian species is in the solve without them. 
  // epsilon0:          permittivity of free space. 
  // is_field_static:   true if the self-consistent electric field takes no fluid current. 
  // dt_old, dt_new:    the transport steps before (0 at the start of a run) and after the source step, 
  //                    whose solve is over (dt_old + dt_new)/2. 
  // is_sync:           the source step of the output (dt_old = dt_new, the share that of the step before). 
  // app_accel:         applied accelerations [ax, ay, az] per species. 
  // ext_em:            external fields [Ex, Ey, Ez, Bx, By, Bz] at each of the 2 nodes (node n: ext_em[6*n + c]). 
  // app_current:       applied current [Jx, Jy, Jz] at each of the 2 nodes (node n: app_current[3*n + c]). 
  // curl_current:      expansions of the other known currents of the step [Jx, Jy, Jz] (the effective 
  //                    current of the curl of B and the currents of species outside the solve). 
  // sigma:             resistive layer, the damping rate of E at the 2 nodes (NULL: none). 
  // jacob:             Jacobian of the grid at the 2 nodes, carried by the fluid states (NULL: 1). 
  // jacob_em:          Jacobian of the grid at the 2 nodes, carried by em and curl_current (NULL: 1). 
  // num_pairs, pair:   number of pairs of colliding species, and the two species of each. 
  // coef:              coefficient kappa of the Coulomb collisions of each pair at the 2 nodes (node n: 
  //                    coef[p][n]). 
  // force:             force of the transport step on each species, expansions [Fx, Fy, Fz] times the 
  //                    Jacobian of the grid. 
  // share_old:         the share of the force the transport step before took back, its work per unit 
  //                    time at the flows of its stages and the share of its second stage less that of 
  //                    its first, expansions [Px, Py, Pz, W, Dx, Dy, Dz] times the Jacobian of the grid 
  //                    (FLUID_EM_COUPLING_COLL_NUM_SPLIT; NULL, or NULL for a species: none). 
  // proj:              output, the projector of the share of the force of the transport step after at 
  //                    the 2 nodes: proj[s][num_species*n + r] the weight of the force of species r in the 
  //                    share of species s at node n, which that step takes back stage by stage (not written 
  //                    for the output; NULL, or NULL for a species: not written). 
  // rep:               output, the work of the kicks of the momenta less that of the offsets at the 
  //                    time-centred flows, summed over the species, the expansion times the Jacobian of 
  //                    the grid (NULL: not written). 
  // wshare:            output, the work of the impulse of the share in the solve at its flows, summed 
  //                    over the species, the expansion times the Jacobian of the grid (NULL: not 
  //                    written). 
  // em_mean:           output, the time mean of E over the solve (over its parts), at which the known 
  //                    currents do work, expansions [Ex, Ey, Ez] times the Jacobian of the grid of em 
  //                    (NULL: not written). 
  // fluid, em:         the staggered state in, the next one out (the density is unchanged; 
  //                    fluid_em_coupling_sr_coll_node_split_step). 
  const double dt = 0.5 * (dt_old + dt_new); 
  double emq[6][2], Jq[3][2]; 
  double flq[GKYL_MAX_SPECIES][5][2], aq[GKYL_MAX_SPECIES][3][2], Fq[GKYL_MAX_SPECIES][3][2]; 
  for (int c = 0; c < 6; ++c) { 
    fluid_em_coupling_1x_ser_p1_nodal(&em[c * 2], emq[c]); 
  } 
  for (int c = 0; c < 3; ++c) { 
    fluid_em_coupling_1x_ser_p1_nodal(&curl_current[c * 2], Jq[c]); 
  } 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 0; c < 5; ++c) { 
      if (c < 4 || has_energy[s]) { 
        fluid_em_coupling_1x_ser_p1_nodal(&fluid[s][c * 2], flq[s][c]); 
      } else { 
        for (int n = 0; n < 2; ++n) { 
          flq[s][c][n] = 0.0; 
        } 
      } 
    } 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_1x_ser_p1_nodal(&app_accel[s][c * 2], aq[s][c]); 
      fluid_em_coupling_1x_ser_p1_nodal(&force[s][c * 2], Fq[s][c]); 
    } 
  } 
  double shoq[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SPLIT][2], repq[2], wshq[2]; 
  double emmq[3][2]; 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) { 
      if (share_old && share_old[s]) { 
        fluid_em_coupling_1x_ser_p1_nodal(&share_old[s][c * 2], shoq[s][c]); 
      } else { 
        for (int n = 0; n < 2; ++n) { 
          shoq[s][c][n] = 0.0; 
        } 
      } 
    } 
  } 
  int num_failed = 0; 
 
  for (int n = 0; n < 2; ++n) { 
    const double jac = jacob ? jacob[n] : 1.0, rjac = 1.0 / jac; 
    const double jac_em = jacob_em ? jacob_em[n] : 1.0, rjac_em = 1.0 / jac_em; 
    double E_n[3], extE_n[3], B_n[3], J_n[3]; 
    for (int c = 0; c < 3; ++c) { 
      E_n[c] = rjac_em * emq[c][n]; 
      extE_n[c] = ext_em[6 * n + c]; 
      B_n[c] = rjac_em * emq[3 + c][n] + ext_em[6 * n + 3 + c]; 
      J_n[c] = rjac_em * Jq[c][n] + app_current[3 * n + c]; 
    } 
    double rho_n[GKYL_MAX_SPECIES], en_n[GKYL_MAX_SPECIES], den_n[GKYL_MAX_SPECIES]; 
    double M_n[3 * GKYL_MAX_SPECIES], a_n[3 * GKYL_MAX_SPECIES], F_n[3 * GKYL_MAX_SPECIES]; 
    double coef_n[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES]; 
    for (int s = 0; s < num_species; ++s) { 
      // admissible states at the nodes: the vertex positivity limiter acts on every state that 
      // enters the solve 
      rho_n[s] = rjac * flq[s][0][n]; 
      en_n[s] = rjac * flq[s][4][n]; 
      for (int c = 0; c < 3; ++c) { 
        M_n[3 * s + c] = rjac * flq[s][1 + c][n]; 
        a_n[3 * s + c] = aq[s][c][n]; 
        F_n[3 * s + c] = rjac * Fq[s][c][n]; 
      } 
    } 
    for (int p = 0; p < num_pairs; ++p) { 
      coef_n[p] = coef[p][n]; 
    } 
    const double sigma_dt = (sigma ? sigma[n] : 0.0) * dt; 
    double sho_n[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SPLIT]; 
    double proj_n[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES], rep_n, wsh_n, Emean_n[3]; 
    for (int s = 0; s < num_species; ++s) { 
      for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) { 
        sho_n[s][c] = rjac * shoq[s][c][n]; 
      } 
    } 
 
    num_failed += fluid_em_coupling_sr_coll_node_split_step( 
      num_species, mass, qbym, is_sr, sr_eos, epsilon0, is_field_static, dt_old, dt_new, is_sync, 
      sigma_dt, rho_n, en_n, a_n, num_pairs, pair, coef_n, F_n, 
      share_old ? (const double (*)[FLUID_EM_COUPLING_COLL_NUM_SPLIT])sho_n : 0, extE_n, B_n, J_n, 
      M_n, E_n, den_n, proj_n, &rep_n, &wsh_n, Emean_n 
    ) < 0; 
 
    repq[n] = jac * rep_n; 
    wshq[n] = jac * wsh_n; 
    for (int c = 0; c < 3; ++c) { 
      emq[c][n] = jac_em * E_n[c]; 
      emmq[c][n] = jac_em * Emean_n[c]; 
    } 
    for (int s = 0; s < num_species; ++s) { 
      for (int c = 0; c < 3; ++c) { 
        flq[s][1 + c][n] = jac * M_n[3 * s + c]; 
      } 
      flq[s][4][n] += jac * den_n[s]; 
      for (int r = 0; !is_sync && proj && proj[s] && r < num_species; ++r) { 
        proj[s][num_species * n + r] = proj_n[s][r]; 
      } 
    } 
  } 
 
  if (!is_field_static) { 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_1x_ser_p1_modal(emq[c], &em[c * 2]); 
    } 
  } 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 1; c < (has_energy[s] ? 5 : 4); ++c) { 
      fluid_em_coupling_1x_ser_p1_modal(flq[s][c], &fluid[s][c * 2]); 
    } 
  } 
  if (rep) { 
    fluid_em_coupling_1x_ser_p1_modal(repq, rep); 
  } 
  if (wshare) { 
    fluid_em_coupling_1x_ser_p1_modal(wshq, wshare); 
  } 
  for (int c = 0; em_mean && c < 3; ++c) { 
    fluid_em_coupling_1x_ser_p1_modal(emmq[c], &em_mean[c * 2]); 
  } 
  return num_failed; 
} 
 
GKYL_CU_DH int fluid_em_coupling_sr_coll_2x_ser_p1(int num_species, const double mass[GKYL_MAX_SPECIES],
  const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt,
  double dt_share, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em, const double *app_current,
  const double *curl_current, const double *sigma, const double *jacob, const double *jacob_em,
  int num_pairs, const int (*pair)[2], const double *const *coef, const double *const *force,
  double *const *share, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double* GKYL_RESTRICT em) 
{ 
  // num_species:       number of species (momentum equations; at most 
  //                    FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES). 
  // mass:              mass of each species. 
  // qbym:              charge/mass ratio of each species. 
  // has_energy:        whether the state of each species carries an energy (not isothermal Euler). 
  // is_sr, sr_eos:     whether each species is special relativistic, and its equation of state. The pairs 
  //                    are of relativistic species; a Newtonian species is in the solve without them. 
  // epsilon0:          permittivity of free space. 
  // is_field_static:   true if the self-consistent electric field takes no fluid current. 
  // dt:                time step. 
  // dt_share:          step of the weights of the share of the force of the transport step. 
  // app_accel:         applied accelerations [ax, ay, az] per species. 
  // ext_em:            external fields [Ex, Ey, Ez, Bx, By, Bz] at each of the 4 nodes (node n: ext_em[6*n + c]). 
  // app_current:       applied current [Jx, Jy, Jz] at each of the 4 nodes (node n: app_current[3*n + c]). 
  // curl_current:      expansions of the other known currents of the step [Jx, Jy, Jz] (the effective 
  //                    current of the curl of B and the currents of species outside the solve). 
  // sigma:             resistive layer, the damping rate of E at the 4 nodes (NULL: none). 
  // jacob:             Jacobian of the grid at the 4 nodes, carried by the fluid states (NULL: 1). 
  // jacob_em:          Jacobian of the grid at the 4 nodes, carried by em and curl_current (NULL: 1). 
  // num_pairs, pair:   number of pairs of colliding species, and the two species of each. 
  // coef:              coefficient kappa of the Coulomb collisions of each pair at the 4 nodes (node n: 
  //                    coef[p][n]). 
  // force:             force of the transport step on each species, expansions [Fx, Fy, Fz] times the 
  //                    Jacobian of the grid. 
  // share:             output, the shared force and its work per unit time, expansions [Px, Py, Pz, 
  //                    W] times the Jacobian of the grid; the transport step takes them back. 
  // fluid:             fluid state per species, [rho, rho ux, rho uy, rho uz, E] or, relativistic, 
  //                    [D, S_x, S_y, S_z, tau]: old time in, new time out (the density is unchanged). 
  // em:                [Ex, Ey, Ez, Bx, By, Bz]: E at the old time in, new time out. 
  double emq[6][4], Jq[3][4]; 
  double flq[GKYL_MAX_SPECIES][5][4], aq[GKYL_MAX_SPECIES][3][4], Fq[GKYL_MAX_SPECIES][3][4]; 
  for (int c = 0; c < 6; ++c) { 
    fluid_em_coupling_2x_ser_p1_nodal(&em[c * 4], emq[c]); 
  } 
  for (int c = 0; c < 3; ++c) { 
    fluid_em_coupling_2x_ser_p1_nodal(&curl_current[c * 4], Jq[c]); 
  } 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 0; c < 5; ++c) { 
      if (c < 4 || has_energy[s]) { 
        fluid_em_coupling_2x_ser_p1_nodal(&fluid[s][c * 4], flq[s][c]); 
      } else { 
        for (int n = 0; n < 4; ++n) { 
          flq[s][c][n] = 0.0; 
        } 
      } 
    } 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_2x_ser_p1_nodal(&app_accel[s][c * 4], aq[s][c]); 
      fluid_em_coupling_2x_ser_p1_nodal(&force[s][c * 4], Fq[s][c]); 
    } 
  } 
  double shq[GKYL_MAX_SPECIES][4][4]; 
  int num_failed = 0; 
 
  for (int n = 0; n < 4; ++n) { 
    const double jac = jacob ? jacob[n] : 1.0, rjac = 1.0 / jac; 
    const double jac_em = jacob_em ? jacob_em[n] : 1.0, rjac_em = 1.0 / jac_em; 
    double E_n[3], extE_n[3], B_n[3], J_n[3]; 
    for (int c = 0; c < 3; ++c) { 
      E_n[c] = rjac_em * emq[c][n]; 
      extE_n[c] = ext_em[6 * n + c]; 
      B_n[c] = rjac_em * emq[3 + c][n] + ext_em[6 * n + 3 + c]; 
      J_n[c] = rjac_em * Jq[c][n] + app_current[3 * n + c]; 
    } 
    double rho_n[GKYL_MAX_SPECIES], en_n[GKYL_MAX_SPECIES], den_n[GKYL_MAX_SPECIES]; 
    double M_n[3 * GKYL_MAX_SPECIES], a_n[3 * GKYL_MAX_SPECIES], F_n[3 * GKYL_MAX_SPECIES]; 
    double coef_n[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES]; 
    for (int s = 0; s < num_species; ++s) { 
      // admissible states at the nodes: the vertex positivity limiter acts on every state that 
      // enters the solve 
      rho_n[s] = rjac * flq[s][0][n]; 
      en_n[s] = rjac * flq[s][4][n]; 
      for (int c = 0; c < 3; ++c) { 
        M_n[3 * s + c] = rjac * flq[s][1 + c][n]; 
        a_n[3 * s + c] = aq[s][c][n]; 
        F_n[3 * s + c] = rjac * Fq[s][c][n]; 
      } 
    } 
    for (int p = 0; p < num_pairs; ++p) { 
      coef_n[p] = coef[p][n]; 
    } 
    const double sigma_dt = (sigma ? sigma[n] : 0.0) * dt; 
    double share_n[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SHARE]; 
 
    num_failed += fluid_em_coupling_sr_coll_node_solve( 
      num_species, mass, qbym, is_sr, sr_eos, epsilon0, is_field_static, dt, dt_share, sigma_dt, 
      rho_n, en_n, a_n, num_pairs, pair, coef_n, F_n, extE_n, B_n, J_n, M_n, E_n, den_n, share_n 
    ) < 0; 
 
    for (int c = 0; c < 3; ++c) { 
      emq[c][n] = jac_em * E_n[c]; 
    } 
    for (int s = 0; s < num_species; ++s) { 
      for (int c = 0; c < 3; ++c) { 
        flq[s][1 + c][n] = jac * M_n[3 * s + c]; 
      } 
      flq[s][4][n] += jac * den_n[s]; 
      for (int c = 0; c < 4; ++c) { 
        shq[s][c][n] = jac * share_n[s][c]; 
      } 
    } 
  } 
 
  for (int c = 0; c < 3; ++c) { 
    fluid_em_coupling_2x_ser_p1_modal(emq[c], &em[c * 4]); 
  } 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 1; c < (has_energy[s] ? 5 : 4); ++c) { 
      fluid_em_coupling_2x_ser_p1_modal(flq[s][c], &fluid[s][c * 4]); 
    } 
    for (int c = 0; c < 4; ++c) { 
      fluid_em_coupling_2x_ser_p1_modal(shq[s][c], &share[s][c * 4]); 
    } 
  } 
  return num_failed; 
} 
 
GKYL_CU_DH int fluid_em_coupling_sr_coll_step_2x_ser_p1(int num_species, const double mass[GKYL_MAX_SPECIES],
  const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt_old,
  double dt_new, bool is_sync, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em,
  const double *app_current, const double *curl_current, const double *sigma, const double *jacob,
  const double *jacob_em, int num_pairs, const int (*pair)[2], const double *const *coef,
  const double *const *force, const double *const *share_old, double *const *proj, double *rep,
  double *wshare, double *em_mean, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES],
  double* GKYL_RESTRICT em) 
{ 
  // num_species:       number of species (momentum equations; at most 
  //                    FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES). 
  // mass:              mass of each species. 
  // qbym:              charge/mass ratio of each species. 
  // has_energy:        whether the state of each species carries an energy (not isothermal Euler). 
  // is_sr, sr_eos:     whether each species is special relativistic, and its equation of state. The pairs 
  //                    are of relativistic species; a Newtonian species is in the solve without them. 
  // epsilon0:          permittivity of free space. 
  // is_field_static:   true if the self-consistent electric field takes no fluid current. 
  // dt_old, dt_new:    the transport steps before (0 at the start of a run) and after the source step, 
  //                    whose solve is over (dt_old + dt_new)/2. 
  // is_sync:           the source step of the output (dt_old = dt_new, the share that of the step before). 
  // app_accel:         applied accelerations [ax, ay, az] per species. 
  // ext_em:            external fields [Ex, Ey, Ez, Bx, By, Bz] at each of the 4 nodes (node n: ext_em[6*n + c]). 
  // app_current:       applied current [Jx, Jy, Jz] at each of the 4 nodes (node n: app_current[3*n + c]). 
  // curl_current:      expansions of the other known currents of the step [Jx, Jy, Jz] (the effective 
  //                    current of the curl of B and the currents of species outside the solve). 
  // sigma:             resistive layer, the damping rate of E at the 4 nodes (NULL: none). 
  // jacob:             Jacobian of the grid at the 4 nodes, carried by the fluid states (NULL: 1). 
  // jacob_em:          Jacobian of the grid at the 4 nodes, carried by em and curl_current (NULL: 1). 
  // num_pairs, pair:   number of pairs of colliding species, and the two species of each. 
  // coef:              coefficient kappa of the Coulomb collisions of each pair at the 4 nodes (node n: 
  //                    coef[p][n]). 
  // force:             force of the transport step on each species, expansions [Fx, Fy, Fz] times the 
  //                    Jacobian of the grid. 
  // share_old:         the share of the force the transport step before took back, its work per unit 
  //                    time at the flows of its stages and the share of its second stage less that of 
  //                    its first, expansions [Px, Py, Pz, W, Dx, Dy, Dz] times the Jacobian of the grid 
  //                    (FLUID_EM_COUPLING_COLL_NUM_SPLIT; NULL, or NULL for a species: none). 
  // proj:              output, the projector of the share of the force of the transport step after at 
  //                    the 4 nodes: proj[s][num_species*n + r] the weight of the force of species r in the 
  //                    share of species s at node n, which that step takes back stage by stage (not written 
  //                    for the output; NULL, or NULL for a species: not written). 
  // rep:               output, the work of the kicks of the momenta less that of the offsets at the 
  //                    time-centred flows, summed over the species, the expansion times the Jacobian of 
  //                    the grid (NULL: not written). 
  // wshare:            output, the work of the impulse of the share in the solve at its flows, summed 
  //                    over the species, the expansion times the Jacobian of the grid (NULL: not 
  //                    written). 
  // em_mean:           output, the time mean of E over the solve (over its parts), at which the known 
  //                    currents do work, expansions [Ex, Ey, Ez] times the Jacobian of the grid of em 
  //                    (NULL: not written). 
  // fluid, em:         the staggered state in, the next one out (the density is unchanged; 
  //                    fluid_em_coupling_sr_coll_node_split_step). 
  const double dt = 0.5 * (dt_old + dt_new); 
  double emq[6][4], Jq[3][4]; 
  double flq[GKYL_MAX_SPECIES][5][4], aq[GKYL_MAX_SPECIES][3][4], Fq[GKYL_MAX_SPECIES][3][4]; 
  for (int c = 0; c < 6; ++c) { 
    fluid_em_coupling_2x_ser_p1_nodal(&em[c * 4], emq[c]); 
  } 
  for (int c = 0; c < 3; ++c) { 
    fluid_em_coupling_2x_ser_p1_nodal(&curl_current[c * 4], Jq[c]); 
  } 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 0; c < 5; ++c) { 
      if (c < 4 || has_energy[s]) { 
        fluid_em_coupling_2x_ser_p1_nodal(&fluid[s][c * 4], flq[s][c]); 
      } else { 
        for (int n = 0; n < 4; ++n) { 
          flq[s][c][n] = 0.0; 
        } 
      } 
    } 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_2x_ser_p1_nodal(&app_accel[s][c * 4], aq[s][c]); 
      fluid_em_coupling_2x_ser_p1_nodal(&force[s][c * 4], Fq[s][c]); 
    } 
  } 
  double shoq[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SPLIT][4], repq[4], wshq[4]; 
  double emmq[3][4]; 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) { 
      if (share_old && share_old[s]) { 
        fluid_em_coupling_2x_ser_p1_nodal(&share_old[s][c * 4], shoq[s][c]); 
      } else { 
        for (int n = 0; n < 4; ++n) { 
          shoq[s][c][n] = 0.0; 
        } 
      } 
    } 
  } 
  int num_failed = 0; 
 
  for (int n = 0; n < 4; ++n) { 
    const double jac = jacob ? jacob[n] : 1.0, rjac = 1.0 / jac; 
    const double jac_em = jacob_em ? jacob_em[n] : 1.0, rjac_em = 1.0 / jac_em; 
    double E_n[3], extE_n[3], B_n[3], J_n[3]; 
    for (int c = 0; c < 3; ++c) { 
      E_n[c] = rjac_em * emq[c][n]; 
      extE_n[c] = ext_em[6 * n + c]; 
      B_n[c] = rjac_em * emq[3 + c][n] + ext_em[6 * n + 3 + c]; 
      J_n[c] = rjac_em * Jq[c][n] + app_current[3 * n + c]; 
    } 
    double rho_n[GKYL_MAX_SPECIES], en_n[GKYL_MAX_SPECIES], den_n[GKYL_MAX_SPECIES]; 
    double M_n[3 * GKYL_MAX_SPECIES], a_n[3 * GKYL_MAX_SPECIES], F_n[3 * GKYL_MAX_SPECIES]; 
    double coef_n[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES]; 
    for (int s = 0; s < num_species; ++s) { 
      // admissible states at the nodes: the vertex positivity limiter acts on every state that 
      // enters the solve 
      rho_n[s] = rjac * flq[s][0][n]; 
      en_n[s] = rjac * flq[s][4][n]; 
      for (int c = 0; c < 3; ++c) { 
        M_n[3 * s + c] = rjac * flq[s][1 + c][n]; 
        a_n[3 * s + c] = aq[s][c][n]; 
        F_n[3 * s + c] = rjac * Fq[s][c][n]; 
      } 
    } 
    for (int p = 0; p < num_pairs; ++p) { 
      coef_n[p] = coef[p][n]; 
    } 
    const double sigma_dt = (sigma ? sigma[n] : 0.0) * dt; 
    double sho_n[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SPLIT]; 
    double proj_n[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES], rep_n, wsh_n, Emean_n[3]; 
    for (int s = 0; s < num_species; ++s) { 
      for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) { 
        sho_n[s][c] = rjac * shoq[s][c][n]; 
      } 
    } 
 
    num_failed += fluid_em_coupling_sr_coll_node_split_step( 
      num_species, mass, qbym, is_sr, sr_eos, epsilon0, is_field_static, dt_old, dt_new, is_sync, 
      sigma_dt, rho_n, en_n, a_n, num_pairs, pair, coef_n, F_n, 
      share_old ? (const double (*)[FLUID_EM_COUPLING_COLL_NUM_SPLIT])sho_n : 0, extE_n, B_n, J_n, 
      M_n, E_n, den_n, proj_n, &rep_n, &wsh_n, Emean_n 
    ) < 0; 
 
    repq[n] = jac * rep_n; 
    wshq[n] = jac * wsh_n; 
    for (int c = 0; c < 3; ++c) { 
      emq[c][n] = jac_em * E_n[c]; 
      emmq[c][n] = jac_em * Emean_n[c]; 
    } 
    for (int s = 0; s < num_species; ++s) { 
      for (int c = 0; c < 3; ++c) { 
        flq[s][1 + c][n] = jac * M_n[3 * s + c]; 
      } 
      flq[s][4][n] += jac * den_n[s]; 
      for (int r = 0; !is_sync && proj && proj[s] && r < num_species; ++r) { 
        proj[s][num_species * n + r] = proj_n[s][r]; 
      } 
    } 
  } 
 
  if (!is_field_static) { 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_2x_ser_p1_modal(emq[c], &em[c * 4]); 
    } 
  } 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 1; c < (has_energy[s] ? 5 : 4); ++c) { 
      fluid_em_coupling_2x_ser_p1_modal(flq[s][c], &fluid[s][c * 4]); 
    } 
  } 
  if (rep) { 
    fluid_em_coupling_2x_ser_p1_modal(repq, rep); 
  } 
  if (wshare) { 
    fluid_em_coupling_2x_ser_p1_modal(wshq, wshare); 
  } 
  for (int c = 0; em_mean && c < 3; ++c) { 
    fluid_em_coupling_2x_ser_p1_modal(emmq[c], &em_mean[c * 4]); 
  } 
  return num_failed; 
} 
 
GKYL_CU_DH int fluid_em_coupling_sr_coll_3x_ser_p1(int num_species, const double mass[GKYL_MAX_SPECIES],
  const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt,
  double dt_share, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em, const double *app_current,
  const double *curl_current, const double *sigma, const double *jacob, const double *jacob_em,
  int num_pairs, const int (*pair)[2], const double *const *coef, const double *const *force,
  double *const *share, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double* GKYL_RESTRICT em) 
{ 
  // num_species:       number of species (momentum equations; at most 
  //                    FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES). 
  // mass:              mass of each species. 
  // qbym:              charge/mass ratio of each species. 
  // has_energy:        whether the state of each species carries an energy (not isothermal Euler). 
  // is_sr, sr_eos:     whether each species is special relativistic, and its equation of state. The pairs 
  //                    are of relativistic species; a Newtonian species is in the solve without them. 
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
  // coef:              coefficient kappa of the Coulomb collisions of each pair at the 8 nodes (node n: 
  //                    coef[p][n]). 
  // force:             force of the transport step on each species, expansions [Fx, Fy, Fz] times the 
  //                    Jacobian of the grid. 
  // share:             output, the shared force and its work per unit time, expansions [Px, Py, Pz, 
  //                    W] times the Jacobian of the grid; the transport step takes them back. 
  // fluid:             fluid state per species, [rho, rho ux, rho uy, rho uz, E] or, relativistic, 
  //                    [D, S_x, S_y, S_z, tau]: old time in, new time out (the density is unchanged). 
  // em:                [Ex, Ey, Ez, Bx, By, Bz]: E at the old time in, new time out. 
  double emq[6][8], Jq[3][8]; 
  double flq[GKYL_MAX_SPECIES][5][8], aq[GKYL_MAX_SPECIES][3][8], Fq[GKYL_MAX_SPECIES][3][8]; 
  for (int c = 0; c < 6; ++c) { 
    fluid_em_coupling_3x_ser_p1_nodal(&em[c * 8], emq[c]); 
  } 
  for (int c = 0; c < 3; ++c) { 
    fluid_em_coupling_3x_ser_p1_nodal(&curl_current[c * 8], Jq[c]); 
  } 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 0; c < 5; ++c) { 
      if (c < 4 || has_energy[s]) { 
        fluid_em_coupling_3x_ser_p1_nodal(&fluid[s][c * 8], flq[s][c]); 
      } else { 
        for (int n = 0; n < 8; ++n) { 
          flq[s][c][n] = 0.0; 
        } 
      } 
    } 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_3x_ser_p1_nodal(&app_accel[s][c * 8], aq[s][c]); 
      fluid_em_coupling_3x_ser_p1_nodal(&force[s][c * 8], Fq[s][c]); 
    } 
  } 
  double shq[GKYL_MAX_SPECIES][4][8]; 
  int num_failed = 0; 
 
  for (int n = 0; n < 8; ++n) { 
    const double jac = jacob ? jacob[n] : 1.0, rjac = 1.0 / jac; 
    const double jac_em = jacob_em ? jacob_em[n] : 1.0, rjac_em = 1.0 / jac_em; 
    double E_n[3], extE_n[3], B_n[3], J_n[3]; 
    for (int c = 0; c < 3; ++c) { 
      E_n[c] = rjac_em * emq[c][n]; 
      extE_n[c] = ext_em[6 * n + c]; 
      B_n[c] = rjac_em * emq[3 + c][n] + ext_em[6 * n + 3 + c]; 
      J_n[c] = rjac_em * Jq[c][n] + app_current[3 * n + c]; 
    } 
    double rho_n[GKYL_MAX_SPECIES], en_n[GKYL_MAX_SPECIES], den_n[GKYL_MAX_SPECIES]; 
    double M_n[3 * GKYL_MAX_SPECIES], a_n[3 * GKYL_MAX_SPECIES], F_n[3 * GKYL_MAX_SPECIES]; 
    double coef_n[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES]; 
    for (int s = 0; s < num_species; ++s) { 
      // admissible states at the nodes: the vertex positivity limiter acts on every state that 
      // enters the solve 
      rho_n[s] = rjac * flq[s][0][n]; 
      en_n[s] = rjac * flq[s][4][n]; 
      for (int c = 0; c < 3; ++c) { 
        M_n[3 * s + c] = rjac * flq[s][1 + c][n]; 
        a_n[3 * s + c] = aq[s][c][n]; 
        F_n[3 * s + c] = rjac * Fq[s][c][n]; 
      } 
    } 
    for (int p = 0; p < num_pairs; ++p) { 
      coef_n[p] = coef[p][n]; 
    } 
    const double sigma_dt = (sigma ? sigma[n] : 0.0) * dt; 
    double share_n[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SHARE]; 
 
    num_failed += fluid_em_coupling_sr_coll_node_solve( 
      num_species, mass, qbym, is_sr, sr_eos, epsilon0, is_field_static, dt, dt_share, sigma_dt, 
      rho_n, en_n, a_n, num_pairs, pair, coef_n, F_n, extE_n, B_n, J_n, M_n, E_n, den_n, share_n 
    ) < 0; 
 
    for (int c = 0; c < 3; ++c) { 
      emq[c][n] = jac_em * E_n[c]; 
    } 
    for (int s = 0; s < num_species; ++s) { 
      for (int c = 0; c < 3; ++c) { 
        flq[s][1 + c][n] = jac * M_n[3 * s + c]; 
      } 
      flq[s][4][n] += jac * den_n[s]; 
      for (int c = 0; c < 4; ++c) { 
        shq[s][c][n] = jac * share_n[s][c]; 
      } 
    } 
  } 
 
  for (int c = 0; c < 3; ++c) { 
    fluid_em_coupling_3x_ser_p1_modal(emq[c], &em[c * 8]); 
  } 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 1; c < (has_energy[s] ? 5 : 4); ++c) { 
      fluid_em_coupling_3x_ser_p1_modal(flq[s][c], &fluid[s][c * 8]); 
    } 
    for (int c = 0; c < 4; ++c) { 
      fluid_em_coupling_3x_ser_p1_modal(shq[s][c], &share[s][c * 8]); 
    } 
  } 
  return num_failed; 
} 
 
GKYL_CU_DH int fluid_em_coupling_sr_coll_step_3x_ser_p1(int num_species, const double mass[GKYL_MAX_SPECIES],
  const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt_old,
  double dt_new, bool is_sync, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em,
  const double *app_current, const double *curl_current, const double *sigma, const double *jacob,
  const double *jacob_em, int num_pairs, const int (*pair)[2], const double *const *coef,
  const double *const *force, const double *const *share_old, double *const *proj, double *rep,
  double *wshare, double *em_mean, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES],
  double* GKYL_RESTRICT em) 
{ 
  // num_species:       number of species (momentum equations; at most 
  //                    FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES). 
  // mass:              mass of each species. 
  // qbym:              charge/mass ratio of each species. 
  // has_energy:        whether the state of each species carries an energy (not isothermal Euler). 
  // is_sr, sr_eos:     whether each species is special relativistic, and its equation of state. The pairs 
  //                    are of relativistic species; a Newtonian species is in the solve without them. 
  // epsilon0:          permittivity of free space. 
  // is_field_static:   true if the self-consistent electric field takes no fluid current. 
  // dt_old, dt_new:    the transport steps before (0 at the start of a run) and after the source step, 
  //                    whose solve is over (dt_old + dt_new)/2. 
  // is_sync:           the source step of the output (dt_old = dt_new, the share that of the step before). 
  // app_accel:         applied accelerations [ax, ay, az] per species. 
  // ext_em:            external fields [Ex, Ey, Ez, Bx, By, Bz] at each of the 8 nodes (node n: ext_em[6*n + c]). 
  // app_current:       applied current [Jx, Jy, Jz] at each of the 8 nodes (node n: app_current[3*n + c]). 
  // curl_current:      expansions of the other known currents of the step [Jx, Jy, Jz] (the effective 
  //                    current of the curl of B and the currents of species outside the solve). 
  // sigma:             resistive layer, the damping rate of E at the 8 nodes (NULL: none). 
  // jacob:             Jacobian of the grid at the 8 nodes, carried by the fluid states (NULL: 1). 
  // jacob_em:          Jacobian of the grid at the 8 nodes, carried by em and curl_current (NULL: 1). 
  // num_pairs, pair:   number of pairs of colliding species, and the two species of each. 
  // coef:              coefficient kappa of the Coulomb collisions of each pair at the 8 nodes (node n: 
  //                    coef[p][n]). 
  // force:             force of the transport step on each species, expansions [Fx, Fy, Fz] times the 
  //                    Jacobian of the grid. 
  // share_old:         the share of the force the transport step before took back, its work per unit 
  //                    time at the flows of its stages and the share of its second stage less that of 
  //                    its first, expansions [Px, Py, Pz, W, Dx, Dy, Dz] times the Jacobian of the grid 
  //                    (FLUID_EM_COUPLING_COLL_NUM_SPLIT; NULL, or NULL for a species: none). 
  // proj:              output, the projector of the share of the force of the transport step after at 
  //                    the 8 nodes: proj[s][num_species*n + r] the weight of the force of species r in the 
  //                    share of species s at node n, which that step takes back stage by stage (not written 
  //                    for the output; NULL, or NULL for a species: not written). 
  // rep:               output, the work of the kicks of the momenta less that of the offsets at the 
  //                    time-centred flows, summed over the species, the expansion times the Jacobian of 
  //                    the grid (NULL: not written). 
  // wshare:            output, the work of the impulse of the share in the solve at its flows, summed 
  //                    over the species, the expansion times the Jacobian of the grid (NULL: not 
  //                    written). 
  // em_mean:           output, the time mean of E over the solve (over its parts), at which the known 
  //                    currents do work, expansions [Ex, Ey, Ez] times the Jacobian of the grid of em 
  //                    (NULL: not written). 
  // fluid, em:         the staggered state in, the next one out (the density is unchanged; 
  //                    fluid_em_coupling_sr_coll_node_split_step). 
  const double dt = 0.5 * (dt_old + dt_new); 
  double emq[6][8], Jq[3][8]; 
  double flq[GKYL_MAX_SPECIES][5][8], aq[GKYL_MAX_SPECIES][3][8], Fq[GKYL_MAX_SPECIES][3][8]; 
  for (int c = 0; c < 6; ++c) { 
    fluid_em_coupling_3x_ser_p1_nodal(&em[c * 8], emq[c]); 
  } 
  for (int c = 0; c < 3; ++c) { 
    fluid_em_coupling_3x_ser_p1_nodal(&curl_current[c * 8], Jq[c]); 
  } 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 0; c < 5; ++c) { 
      if (c < 4 || has_energy[s]) { 
        fluid_em_coupling_3x_ser_p1_nodal(&fluid[s][c * 8], flq[s][c]); 
      } else { 
        for (int n = 0; n < 8; ++n) { 
          flq[s][c][n] = 0.0; 
        } 
      } 
    } 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_3x_ser_p1_nodal(&app_accel[s][c * 8], aq[s][c]); 
      fluid_em_coupling_3x_ser_p1_nodal(&force[s][c * 8], Fq[s][c]); 
    } 
  } 
  double shoq[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SPLIT][8], repq[8], wshq[8]; 
  double emmq[3][8]; 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) { 
      if (share_old && share_old[s]) { 
        fluid_em_coupling_3x_ser_p1_nodal(&share_old[s][c * 8], shoq[s][c]); 
      } else { 
        for (int n = 0; n < 8; ++n) { 
          shoq[s][c][n] = 0.0; 
        } 
      } 
    } 
  } 
  int num_failed = 0; 
 
  for (int n = 0; n < 8; ++n) { 
    const double jac = jacob ? jacob[n] : 1.0, rjac = 1.0 / jac; 
    const double jac_em = jacob_em ? jacob_em[n] : 1.0, rjac_em = 1.0 / jac_em; 
    double E_n[3], extE_n[3], B_n[3], J_n[3]; 
    for (int c = 0; c < 3; ++c) { 
      E_n[c] = rjac_em * emq[c][n]; 
      extE_n[c] = ext_em[6 * n + c]; 
      B_n[c] = rjac_em * emq[3 + c][n] + ext_em[6 * n + 3 + c]; 
      J_n[c] = rjac_em * Jq[c][n] + app_current[3 * n + c]; 
    } 
    double rho_n[GKYL_MAX_SPECIES], en_n[GKYL_MAX_SPECIES], den_n[GKYL_MAX_SPECIES]; 
    double M_n[3 * GKYL_MAX_SPECIES], a_n[3 * GKYL_MAX_SPECIES], F_n[3 * GKYL_MAX_SPECIES]; 
    double coef_n[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES]; 
    for (int s = 0; s < num_species; ++s) { 
      // admissible states at the nodes: the vertex positivity limiter acts on every state that 
      // enters the solve 
      rho_n[s] = rjac * flq[s][0][n]; 
      en_n[s] = rjac * flq[s][4][n]; 
      for (int c = 0; c < 3; ++c) { 
        M_n[3 * s + c] = rjac * flq[s][1 + c][n]; 
        a_n[3 * s + c] = aq[s][c][n]; 
        F_n[3 * s + c] = rjac * Fq[s][c][n]; 
      } 
    } 
    for (int p = 0; p < num_pairs; ++p) { 
      coef_n[p] = coef[p][n]; 
    } 
    const double sigma_dt = (sigma ? sigma[n] : 0.0) * dt; 
    double sho_n[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SPLIT]; 
    double proj_n[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES], rep_n, wsh_n, Emean_n[3]; 
    for (int s = 0; s < num_species; ++s) { 
      for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) { 
        sho_n[s][c] = rjac * shoq[s][c][n]; 
      } 
    } 
 
    num_failed += fluid_em_coupling_sr_coll_node_split_step( 
      num_species, mass, qbym, is_sr, sr_eos, epsilon0, is_field_static, dt_old, dt_new, is_sync, 
      sigma_dt, rho_n, en_n, a_n, num_pairs, pair, coef_n, F_n, 
      share_old ? (const double (*)[FLUID_EM_COUPLING_COLL_NUM_SPLIT])sho_n : 0, extE_n, B_n, J_n, 
      M_n, E_n, den_n, proj_n, &rep_n, &wsh_n, Emean_n 
    ) < 0; 
 
    repq[n] = jac * rep_n; 
    wshq[n] = jac * wsh_n; 
    for (int c = 0; c < 3; ++c) { 
      emq[c][n] = jac_em * E_n[c]; 
      emmq[c][n] = jac_em * Emean_n[c]; 
    } 
    for (int s = 0; s < num_species; ++s) { 
      for (int c = 0; c < 3; ++c) { 
        flq[s][1 + c][n] = jac * M_n[3 * s + c]; 
      } 
      flq[s][4][n] += jac * den_n[s]; 
      for (int r = 0; !is_sync && proj && proj[s] && r < num_species; ++r) { 
        proj[s][num_species * n + r] = proj_n[s][r]; 
      } 
    } 
  } 
 
  if (!is_field_static) { 
    for (int c = 0; c < 3; ++c) { 
      fluid_em_coupling_3x_ser_p1_modal(emq[c], &em[c * 8]); 
    } 
  } 
  for (int s = 0; s < num_species; ++s) { 
    for (int c = 1; c < (has_energy[s] ? 5 : 4); ++c) { 
      fluid_em_coupling_3x_ser_p1_modal(flq[s][c], &fluid[s][c * 8]); 
    } 
  } 
  if (rep) { 
    fluid_em_coupling_3x_ser_p1_modal(repq, rep); 
  } 
  if (wshare) { 
    fluid_em_coupling_3x_ser_p1_modal(wshq, wshare); 
  } 
  for (int c = 0; em_mean && c < 3; ++c) { 
    fluid_em_coupling_3x_ser_p1_modal(emmq[c], &em_mean[c * 8]); 
  } 
  return num_failed; 
} 
 
